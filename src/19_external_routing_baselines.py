#!/usr/bin/env python3
"""
[Exp 19] 외부 블랙박스 라우팅 베이스라인 비교 (Zero-Leakage k=20 LOTO, 5-seed, Llama-8B Judge)
- 비교 대상:
  1) Random, R0_final_entropy
  2) Route_Length_Heuristic (0-shot, log(context_len))
  3) Route_BlackBox_Text (외부 텍스트 임베딩 인코더 BAAI/bge-base-en-v1.5 또는 microsoft/deberta-v3-base + k=20 LOTO)
     + 추가 인코더 지연(ms), 추가 VRAM(GB), 파라미터 수 실측
  4) Route_SelfVerify_Prefill (Qwen2.5-3B 1-step forward: SelfVerify_Pre & SelfVerify_Post AutoMix 프록시)
     -> data/external_routing_features/qwen2.5-3b_selfverify.pt 저장
  5) 우리 화이트박스: probe_full (m=0), C_capF+output (m=8), C_capF+output (m=64)
- 산출물:
  * results/external_baselines/routing_baselines_5seed.csv (AUROC, AUPRC, ErrCap@30%, E2 Unseen Task Spearman, overhead)
  * results/external_baselines/routing_baselines_e2e.csv (30% 오프로딩, Full_Context & midlate:c_topk4 k=30% E2E 유효 Acc)
"""
import argparse
import glob
import importlib.util
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_here)


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ra08 = _load("ra08", "08_reverse_signal_analysis.py")
b13 = _load("b13", "13b_zero_decode_ablation.py")
p14 = _load("p14", "14b_pareto_frontier_eval.py")


def extract_blackbox_text_embeddings(df, head_db, slm_tok, out_path):
    if os.path.exists(out_path):
        saved = torch.load(out_path, weights_only=False)
        print(f"[Cache] BlackBox Text 임베딩 로드 ({saved['model']}, {len(saved['embs'])}건)")
        return saved

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    enc_tok, enc_model, used_model = None, None, None
    for mname in ["BAAI/bge-base-en-v1.5", "sentence-transformers/all-mpnet-base-v2", "microsoft/deberta-v3-base"]:
        try:
            print(f"[BlackBox Encoder] Loading {mname}...")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            enc_tok = AutoTokenizer.from_pretrained(mname)
            enc_model = AutoModel.from_pretrained(mname, dtype=torch.bfloat16).to("cuda").eval()
            used_model = mname
            break
        except Exception as e:
            print(f"[BlackBox Encoder] Failed {mname}: {e}")
    if enc_model is None:
        raise RuntimeError("No blackbox text encoder could be loaded")

    n_params_m = sum(p.numel() for p in enc_model.parameters()) / 1e6

    # Query + Context 앞 256토큰 + 뒤 256토큰 구성
    texts = []
    for sid in df.id:
        crec = head_db[sid]
        cids = crec["context_ids"]
        if len(cids) > 512:
            sub_ids = cids[:256] + cids[-256:]
        else:
            sub_ids = cids
        ctx_snip = slm_tok.decode(sub_ids, skip_special_tokens=True)
        texts.append(f"{crec['query_text']}\n\n{ctx_snip}")

    # warmup 5건
    with torch.no_grad():
        for txt in texts[:5]:
            inp = enc_tok(txt, return_tensors="pt", truncation=True, max_length=512).to("cuda")
            _ = enc_model(**inp)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        embs = {}
        times_ms = []
        for sid, txt in tqdm(zip(df.id, texts), total=len(texts), desc=f"BlackBox Emb ({used_model.split('/')[-1]})"):
            inp = enc_tok(txt, return_tensors="pt", truncation=True, max_length=512).to("cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = enc_model(**inp)
            # mean pooling with attention mask
            mask = inp["attention_mask"].unsqueeze(-1).float()
            vec = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            embs[sid] = vec[0].cpu().numpy().astype(np.float32)

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    saved = {
        "model": used_model,
        "params_M": round(n_params_m, 1),
        "extra_vram_GB": round(peak_gb, 3),
        "latency_ms_mean": round(float(np.mean(times_ms)), 2),
        "embs": embs,
    }
    torch.save(saved, out_path)
    del enc_model
    torch.cuda.empty_cache()
    print(f"[Saved] {out_path} | model={used_model} | params={n_params_m:.1f}M | VRAM={peak_gb:.3f}GB | lat={saved['latency_ms_mean']}ms")
    return saved


def extract_selfverify_scores(df, head_db, slm_raw, slm_model_name, out_path):
    if os.path.exists(out_path):
        saved = torch.load(out_path, weights_only=False)
        print(f"[Cache] SelfVerify 로드 ({len(saved['scores'])}건)")
        return saved

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tok = AutoTokenizer.from_pretrained(slm_model_name)
    model = AutoModelForCausalLM.from_pretrained(
        slm_model_name, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto"
    ).eval()

    yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ["yes", "Yes"]]
    no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ["no", "No"]]
    sys_prompt = "Answer the user's question concisely based strictly on the provided context."

    pre_q = "\n\nBased strictly on the context above, is the question clearly answerable without guessing? Answer Yes or No only."
    post_q = "Based strictly on the context above, is your previous answer completely correct and supported without guessing? Answer Yes or No only."

    scores = {}
    pre_ms, post_ms = [], []
    with torch.no_grad():
        for i, sid in enumerate(tqdm(df.id, desc="SelfVerify Pre & Post")):
            crec = head_db[sid]
            ctx = tok.decode(crec["context_ids"], skip_special_tokens=True)
            qtxt = crec["query_text"]
            pred = slm_raw[sid]["local_pred"]

            # 1) SelfVerify_Pre (Zero-Decode)
            msgs_pre = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Context:\n{ctx}\n\n{qtxt}{pre_q}"},
            ]
            ids_pre = tok.apply_chat_template(msgs_pre, add_generation_prompt=True, return_tensors="pt").to(model.device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits_pre = model(input_ids=ids_pre, logits_to_keep=1).logits[0, -1].float()
            torch.cuda.synchronize()
            dt_pre = (time.perf_counter() - t0) * 1000.0
            p_pre = F.softmax(logits_pre, dim=-1)
            py, pn = p_pre[yes_ids].sum().item(), p_pre[no_ids].sum().item()
            p_no_pre = pn / (py + pn + 1e-12)

            # 2) SelfVerify_Post (AutoMix Post-Decode)
            msgs_post = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Context:\n{ctx}\n\n{qtxt}"},
                {"role": "assistant", "content": pred},
                {"role": "user", "content": post_q},
            ]
            ids_post = tok.apply_chat_template(msgs_post, add_generation_prompt=True, return_tensors="pt").to(model.device)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            logits_post = model(input_ids=ids_post, logits_to_keep=1).logits[0, -1].float()
            torch.cuda.synchronize()
            dt_post = (time.perf_counter() - t1) * 1000.0
            p_post = F.softmax(logits_post, dim=-1)
            py2, pn2 = p_post[yes_ids].sum().item(), p_post[no_ids].sum().item()
            p_no_post = pn2 / (py2 + pn2 + 1e-12)

            scores[sid] = {"pre": float(p_no_pre), "post": float(p_no_post)}
            if i >= 5:
                pre_ms.append(dt_pre)
                post_ms.append(dt_post)

    saved = {
        "model": slm_model_name,
        "pre_ms_mean": round(float(np.mean(pre_ms)), 2),
        "post_ms_mean": round(float(np.mean(post_ms)), 2),
        "scores": scores,
    }
    torch.save(saved, out_path)
    del model
    torch.cuda.empty_cache()
    print(f"[Saved] {out_path} | pre={saved['pre_ms_mean']}ms | post={saved['post_ms_mean']}ms")
    return saved


def compute_blackbox_loto(df, X_emb, k=20, seed=0):
    """probe_full과 완전히 동일한 RNG/split 및 StandardScaler+LogisticRegression(C=0.01) LOTO."""
    rng = np.random.default_rng(seed)
    y = df.error.to_numpy(dtype=int)
    groups = df.task.to_numpy(dtype=object)
    tasks = sorted(df.task.unique())
    probe_fn = lambda C=0.01: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))

    scores = np.zeros(len(df), dtype=np.float64)
    probs = np.zeros(len(df), dtype=np.float64)
    for t in tasks:
        te = np.where(groups == t)[0]
        tr_groups = [np.where(groups == u)[0] for u in tasks if u != t]
        tr = np.concatenate([g if k is None else rng.choice(g, min(k, len(g)), replace=False) for g in tr_groups])
        clf = probe_fn().fit(X_emb[tr], y[tr])
        scores[te] = clf.decision_function(X_emb[te])
        probs[te] = clf.predict_proba(X_emb[te])[:, 1]
    return scores, probs


def task_spearman(df_sub, sc_sub):
    tasks = sorted(df_sub.task.unique())
    t_true, t_pred = [], []
    for t in tasks:
        m = (df_sub.task.to_numpy() == t)
        t_true.append(df_sub.error.to_numpy()[m].mean())
        t_pred.append(sc_sub[m].mean())
    return float(spearmanr(t_true, t_pred)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slm_model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--server_model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--judge_model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--k_labels", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--out_dir", default="results/external_baselines")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs("data/external_routing_features", exist_ok=True)

    df, hid_full = ra08.load("data/features_ext/qwen2.5-3b/[!jq]*.pt", "data/features_ext/qwen2.5-3b/judge_labels_llama3.1-8b.json")
    H_full = np.stack([hid_full[s] for s in df.id])
    ee_db = torch.load("data/features_ext/qwen2.5-3b/q_early_exit_16.pt", weights_only=False)
    ee_feats = p14.build_early_exit_features(df, ee_db)
    head_db = torch.load("data/compression_scores/qwen2.5-3b_head_v3.pt", weights_only=False)

    slm_raw = {}
    for p in sorted(glob.glob("data/features_ext/qwen2.5-3b/[!jq]*.pt")):
        slm_raw.update(torch.load(p, weights_only=False))
    srv_full_raw = {}
    for p in sorted(glob.glob("data/features_ext/qwen2.5-7b/[!jq]*.pt")):
        srv_full_raw.update(torch.load(p, weights_only=False))
    srv_full_judge = json.load(open("data/features_ext/qwen2.5-7b/judge_labels_llama3.1-8b.json"))

    slm_tok = AutoTokenizer.from_pretrained(args.slm_model)

    # 1) 외부 피처 추출 (BlackBox Text Encoder + SelfVerify Pre/Post)
    bb = extract_blackbox_text_embeddings(df, head_db, slm_tok, "data/external_routing_features/blackbox_text_embs.pt")
    sv = extract_selfverify_scores(df, head_db, slm_raw, args.slm_model, "data/external_routing_features/qwen2.5-3b_selfverify.pt")

    X_bb = np.stack([bb["embs"][s] for s in df.id])
    sc_len = np.log(np.maximum(np.array([head_db[s]["context_len"] for s in df.id], dtype=float), 1.0))
    sc_r0 = df["R0_final_entropy"].to_numpy(dtype=float)
    sc_sv_pre = np.array([sv["scores"][s]["pre"] for s in df.id], dtype=float)
    sc_sv_post = np.array([sv["scores"][s]["post"] for s in df.id], dtype=float)

    valid_m = ~df.evidence_lost.to_numpy()
    df_v = df[valid_m].reset_index(drop=True)
    y = df.error.to_numpy(dtype=int)
    yv = y[valid_m]

    # 2) 5-seed LOTO 라우팅 성능 비교
    rows_5 = []
    seed0_routers = {}
    for sd in range(5):
        rng_r = np.random.default_rng(42 + sd)
        sc_rand = rng_r.random(len(df))
        sc_bb, _ = compute_blackbox_loto(df, X_bb, k=args.k_labels, seed=sd)
        ee_sc = p14.compute_early_exit_loto_scores(df, H_full, ee_feats, k=args.k_labels, seed=sd)

        cur_map = {
            "Random": sc_rand,
            "R0_final_entropy": sc_r0,
            "Route_Length_Heuristic": sc_len,
            "Route_BlackBox_Text": sc_bb,
            "SelfVerify_Pre": sc_sv_pre,
            "SelfVerify_Post": sc_sv_post,
            "probe_full (m=0)": ee_sc["m0_ZeroDecode"],
            "C_capF+output (m=8)": ee_sc["m8_EarlyExit"],
            "C_capF+output (m=64)": ee_sc["m64_FullCascade"],
        }
        if sd == 0:
            seed0_routers = cur_map
        for rname, sc in cur_map.items():
            mask = sc >= np.quantile(sc, 0.70)
            rows_5.append({
                "seed": sd, "Router": rname,
                "AUROC_valid": roc_auc_score(yv, sc[valid_m]),
                "AUPRC_valid": average_precision_score(yv, sc[valid_m]),
                "ErrCap30_valid": float((((mask & valid_m) & (y == 1)).sum() / yv.sum())),
                "E2_Spearman": task_spearman(df_v, sc[valid_m]),
            })

    df_5raw = pd.DataFrame(rows_5)
    df_5agg = df_5raw.groupby("Router", sort=False)[
        ["AUROC_valid", "AUPRC_valid", "ErrCap30_valid", "E2_Spearman"]
    ].agg(["mean", "std"]).round(4)

    # 오버헤드 메타 병기
    overhead_info = {
        "Random": ("0M", "0.0 GB", "0.0 ms"),
        "R0_final_entropy": ("0M", "0.0 GB", "0.0 ms"),
        "Route_Length_Heuristic": ("0M", "0.0 GB", "0.0 ms"),
        "Route_BlackBox_Text": (f"{bb['params_M']}M ({bb['model'].split('/')[-1]})", f"+{bb['extra_vram_GB']} GB", f"+{bb['latency_ms_mean']} ms"),
        "SelfVerify_Pre": ("0M (2nd prefill)", "0.0 GB", f"+{sv['pre_ms_mean']} ms (full re-prefill)"),
        "SelfVerify_Post": ("0M (2nd prefill)", "0.0 GB", f"+{sv['post_ms_mean']} ms (full re-prefill)"),
        "probe_full (m=0)": ("0.002M (linear)", "0.0 GB", "+0.1 ms (shared prefill)"),
        "C_capF+output (m=8)": ("0.002M (linear)", "0.0 GB", "Early-Exit 8tok (shared KV)"),
        "C_capF+output (m=64)": ("0.002M (linear)", "0.0 GB", "Full decode (shared KV)"),
    }
    flat_rows = []
    for rname in overhead_info:
        ep, ev, el = overhead_info[rname]
        flat_rows.append({
            "Router": rname,
            "AUROC_mean": df_5agg.loc[rname, ("AUROC_valid", "mean")],
            "AUROC_std": df_5agg.loc[rname, ("AUROC_valid", "std")],
            "AUPRC_mean": df_5agg.loc[rname, ("AUPRC_valid", "mean")],
            "ErrCap30_mean": df_5agg.loc[rname, ("ErrCap30_valid", "mean")],
            "ErrCap30_std": df_5agg.loc[rname, ("ErrCap30_valid", "std")],
            "E2_Spearman_mean": df_5agg.loc[rname, ("E2_Spearman", "mean")],
            "Extra_Params": ep,
            "Extra_VRAM": ev,
            "Extra_Latency": el,
        })
    df_r5 = pd.DataFrame(flat_rows)
    out_r5 = os.path.join(args.out_dir, "routing_baselines_5seed.csv")
    df_r5.to_csv(out_r5, index=False)
    print("\n=== [Exp 19-1] External vs White-Box Routing Baselines (Valid N=974, 5-seed k=20 LOTO) ===")
    print(df_r5.to_string(index=False))

    # 3) 종단간 E2E 평가 (30% offload, Full_Context & midlate:c_topk4 k=30%, seed=0)
    engine = b13.EvalEngine(args, df, head_db, slm_raw, srv_full_raw, srv_full_judge)
    plans = []
    for rname, sc in seed0_routers.items():
        m30 = sc >= np.quantile(sc, 0.70)
        plans.append({
            "name": f"{rname}__Full", "router": rname, "mask": m30,
            "score_spec": "Full_Context", "ratios": 1.0, "budget_desc": "Full",
        })
        plans.append({
            "name": f"{rname}__topk4_k30", "router": rname, "mask": m30,
            "score_spec": "midlate:c_topk4", "ratios": 0.30, "budget_desc": "keep=0.30",
        })

    comp = engine.build_compressed_plans(plans)
    df_e2e, _, _ = engine.evaluate_plans(plans, comp)
    out_e2e = os.path.join(args.out_dir, "routing_baselines_e2e.csv")
    df_e2e.to_csv(out_e2e, index=False)

    print("\n=== [Exp 19-2] End-to-End Accuracy (30% Offload, Qwen-7B Server, Llama-8B Judge) ===")
    cols_show = ["Router", "Score", "Server_Tok_Pct", "Sys_JudgeAcc_all", "Sys_JudgeAcc_valid", "Routed_LocalAcc", "Routed_ServerAcc", "Acc_longmem"]
    print(df_e2e[cols_show].to_string(index=False))
    print(f"\n[Saved] {out_r5}\n[Saved] {out_e2e}")


if __name__ == "__main__":
    main()
