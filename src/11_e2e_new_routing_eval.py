#!/usr/bin/env python3
"""
[Step 2-B/C/D] 새 라우팅 규칙(조합 신호, 과제당 라벨 k=20, LOTO) -> C0~C3 압축 -> 서버 LLM -> 독립 Judge 전체 파이프라인
- Local SLM: Qwen/Qwen2.5-3B-Instruct (data/features_ext/qwen2.5-3b + data/compression_scores/qwen2.5-3b.pt)
- Server LLM: Qwen/Qwen2.5-7B-Instruct (또는 --server_model 지정)
- Independent Judge: meta-llama/Llama-3.1-8B-Instruct (Local/Server 모두 동일 교차 계열 judge로 평가)
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_here)
from metrics import compute_token_f1  # noqa: E402


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


c03 = _load("c03", "03_ablation_and_compress.py")
j07 = _load("j07", "07_judge_labels.py")
ra08 = _load("ra08", "08_reverse_signal_analysis.py")

SYSTEM_PROMPT = "Answer the user's question concisely based strictly on the provided context."
FIXED_DEPTH_IDX = 6  # L28 on Qwen2.5-3B (depth 7/9)


def load_jsonl_cache(path):
    cache = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    cache[row["key"]] = row["val"]
    return cache


def append_jsonl_cache(path, key, val):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "val": val}, ensure_ascii=False) + "\n")


def compute_loto_k20_scores(df, H_full, k=20, seed=0):
    """
    Zero-leakage Leave-One-Task-Out 라우팅 점수 산출:
    - 각 held-out 과제 t에 대해 나머지 12개 학습 과제에서 과제당 k개 라벨만 추출 (총 240건)
    - 사전 고정 레이어(FIXED_DEPTH_IDX=6, L28)에서 probe 학습 + 내부 4-fold GroupKFold OOF로 조합기 학습
    - 출력: log-odds (decision_function) 및 probability 둘 다 반환
    """
    rng = np.random.default_rng(seed)
    y = df.error.to_numpy(dtype=int)
    groups = df.task.to_numpy(dtype=object)
    tasks = sorted(df.task.unique())
    X_hid = H_full[:, FIXED_DEPTH_IDX]

    scal = {
        c: df[c].to_numpy(dtype=float)
        for c in ["out_mean_ent", "out_abstain", "R1_d_conflict", "R0_final_entropy"]
    }

    probe_fn = lambda C=0.01: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    comb_fn = lambda C=1.0: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))

    combos = {
        "C_capF+output+R1_k20": ["probe_full", "out_mean_ent", "out_abstain", "R1_d_conflict"],
        "C_capF+R0+R1_prefill_k20": ["probe_full", "R0_final_entropy", "R1_d_conflict"],
    }
    scores_logit = {name: np.zeros(len(df), dtype=np.float64) for name in ["probe_full_k20", *combos]}

    for t in tasks:
        te = np.where(groups == t)[0]
        tr_groups = [np.where(groups == u)[0] for u in tasks if u != t]
        tr = np.concatenate([
            g if k is None else rng.choice(g, min(k, len(g)), replace=False)
            for g in tr_groups
        ])

        # 내부 4-fold GroupKFold OOF probe 확률 (누출 방지)
        gkf = GroupKFold(n_splits=4)
        oof_p = np.zeros(len(tr), dtype=np.float64)
        for a, b in gkf.split(tr, groups=groups[tr]):
            oof_p[b] = probe_fn().fit(X_hid[tr[a]], y[tr[a]]).predict_proba(X_hid[tr[b]])[:, 1]

        clf_p = probe_fn().fit(X_hid[tr], y[tr])
        te_p = clf_p.predict_proba(X_hid[te])[:, 1]
        scores_logit["probe_full_k20"][te] = clf_p.decision_function(X_hid[te])

        ftr = {"probe_full": oof_p, **{c: scal[c][tr] for c in scal}}
        fte = {"probe_full": te_p, **{c: scal[c][te] for c in scal}}

        for cname, cols in combos.items():
            X_tr_c = np.column_stack([ftr[c] for c in cols])
            X_te_c = np.column_stack([fte[c] for c in cols])
            clf_c = comb_fn().fit(X_tr_c, y[tr])
            scores_logit[cname][te] = clf_c.decision_function(X_te_c)

    return scores_logit


def compress_sample(comp_rec, score_1d, keep_ratio, tokenizer, granularity="turn", pool_mode="max"):
    if granularity == "turn" and comp_rec["task_type"] == "multi_turn":
        return c03.compress_turn_level_doc_protected(
            comp_rec["context_ids"], comp_rec["turn_spans"], score_1d, keep_ratio, tokenizer, pool_mode
        )
    return c03.compress_token_level_with_header_protection(
        comp_rec["context_ids"], comp_rec["turn_spans"], score_1d, keep_ratio, tokenizer
    )


def generate_server_responses(server_model, jobs, cache, cache_path, batch_size=6, max_new_tokens=64):
    """
    jobs: list of (cache_key, compressed_context, query)
    Uncached jobs만 길이순 정렬 후 left-padded greedy 배치 생성.
    """
    todo = []
    seen = set()
    for key, ctx, q in jobs:
        if key not in cache and key not in seen:
            seen.add(key)
            todo.append((key, ctx, q))
    print(f"[Server] 총 요청 {len(jobs)}건 중 미캐시 {len(todo)}건 생성 (model={server_model}, bs={batch_size})")
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(server_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        server_model, dtype=torch.bfloat16, device_map="auto"
    ).eval()

    # 프롬프트 렌더링 및 길이순 정렬 (패딩 최소화)
    rendered = []
    for key, ctx, q in todo:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{ctx}\n\n{q}"},
        ]
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            msgs_fb = [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\nContext:\n{ctx}\n\n{q}"}]
            txt = tok.apply_chat_template(msgs_fb, tokenize=False, add_generation_prompt=True)
        rendered.append((len(txt), key, txt))
    rendered.sort(key=lambda x: x[0])

    stop_ids = {tok.eos_token_id}
    gen_eos = model.generation_config.eos_token_id
    stop_ids |= set(gen_eos if isinstance(gen_eos, list) else [gen_eos])
    for t in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>"]:
        if t in tok.get_vocab():
            stop_ids.add(tok.convert_tokens_to_ids(t))
    stop_ids.discard(None)

    pbar = tqdm(total=len(rendered), desc=f"Server Gen ({server_model.split('/')[-1]})")
    i = 0
    while i < len(rendered):
        # 긴 프롬프트는 배치 크기 자동 축소 (OOM 방지)
        cur_bs = batch_size if rendered[min(i + batch_size - 1, len(rendered) - 1)][0] < 12000 else max(1, batch_size // 2)
        chunk = rendered[i:i + cur_bs]
        texts = [x[2] for x in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        in_len = enc["input_ids"].shape[1]
        try:
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=list(stop_ids),
                )
            for bi, (_, key, _) in enumerate(chunk):
                resp = tok.decode(out[bi, in_len:], skip_special_tokens=True).strip()
                cache[key] = resp
                append_jsonl_cache(cache_path, key, resp)
            i += cur_bs
            pbar.update(len(chunk))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_bs == 1:
                raise
            batch_size = max(1, cur_bs // 2)
            print(f"[OOM] batch_size -> {batch_size} 로 축소")
    pbar.close()
    del model
    torch.cuda.empty_cache()


def judge_responses(judge_model, judge_jobs, jcache, jcache_path):
    """
    judge_jobs: list of (jkey, rec_dict_with_local_pred)
    """
    todo = []
    seen = set()
    for jkey, rec in judge_jobs:
        if jkey not in jcache and jkey not in seen:
            seen.add(jkey)
            todo.append((jkey, rec))
    print(f"[Judge] 총 {len(judge_jobs)}건 중 미캐시 {len(todo)}건 채점 (judge={judge_model})")
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(judge_model)
    model = AutoModelForCausalLM.from_pretrained(
        judge_model, dtype=torch.bfloat16, device_map="auto"
    ).eval()
    yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ["yes", "Yes"]]
    no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ["no", "No"]]

    with torch.no_grad():
        for jkey, rec in tqdm(todo, desc=f"Judge ({judge_model.split('/')[-1]})"):
            msgs = [{"role": "user", "content": j07.build_prompt(rec)}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
            p = F.softmax(model(input_ids=ids, logits_to_keep=1).logits[0, -1].float(), -1)
            py, pn = p[yes_ids].sum().item(), p[no_ids].sum().item()
            val = {"judge": int(py > pn), "p_yes": py / (py + pn + 1e-12)}
            jcache[jkey] = val
            append_jsonl_cache(jcache_path, jkey, val)

    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slm_feat_dir", default="data/features_ext/qwen2.5-3b")
    ap.add_argument("--slm_model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--comp_scores", default="data/compression_scores/qwen2.5-3b.pt")
    ap.add_argument("--server_model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--server_full_dir", default="data/features_ext/qwen2.5-7b")
    ap.add_argument("--judge_model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--slm_judge_json", default="data/features_ext/qwen2.5-3b/judge_labels_llama3.1-8b.json")
    ap.add_argument("--server_full_judge_json", default="data/features_ext/qwen2.5-7b/judge_labels_llama3.1-8b.json")
    ap.add_argument("--k_labels", type=int, default=20)
    ap.add_argument("--server_ratio", type=float, default=0.30)
    ap.add_argument("--keep_ratio", type=float, default=0.30)
    ap.add_argument("--alpha", type=float, default=0.30)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--batch_size", type=int, default=6)
    ap.add_argument("--out_dir", default="results/e2e_new_routing")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs("data/api_cache", exist_ok=True)

    # 1) Local SLM 피처 + 독립 Judge 라벨 + 압축 점수 로드
    df, hid_full = ra08.load(os.path.join(args.slm_feat_dir, "[!jq]*.pt"), args.slm_judge_json)
    H_full = np.stack([hid_full[s] for s in df.id])
    comp_db = torch.load(args.comp_scores, weights_only=False)

    # 원본 레코드(query, answers, dataset, subtype, local_f1)도 보관
    slm_raw = {}
    for p in sorted(glob.glob(os.path.join(args.slm_feat_dir, "[!jq]*.pt"))):
        slm_raw.update(torch.load(p, weights_only=False))

    # Server Full-Context 기존 결과 로드 (있으면)
    srv_full_raw = {}
    srv_full_judge = {}
    if args.server_full_dir and os.path.exists(args.server_full_dir):
        for p in sorted(glob.glob(os.path.join(args.server_full_dir, "[!jq]*.pt"))):
            srv_full_raw.update(torch.load(p, weights_only=False))
    if args.server_full_judge_json and os.path.exists(args.server_full_judge_json):
        srv_full_judge = json.load(open(args.server_full_judge_json))

    print(f"[Load] N={len(df)}건 (valid={int((~df.evidence_lost).sum())}건) | Local SLM err={df.error.mean():.3f} (valid={df[~df.evidence_lost].error.mean():.3f})")

    # 2) 라우팅 점수 계산 (k=20 LOTO 5-seed 확인 + seed=0 배포 점수)
    seed_aucs = []
    for sd in range(5):
        sc_sd = compute_loto_k20_scores(df, H_full, k=args.k_labels, seed=sd)
        valid_m = ~df.evidence_lost.to_numpy()
        seed_aucs.append({
            "seed": sd,
            "C_capF+output+R1_all": roc_auc_score(df.error, sc_sd["C_capF+output+R1_k20"]),
            "C_capF+output+R1_valid": roc_auc_score(df.error[valid_m], sc_sd["C_capF+output+R1_k20"][valid_m]),
            "C_prefill_all": roc_auc_score(df.error, sc_sd["C_capF+R0+R1_prefill_k20"]),
            "C_prefill_valid": roc_auc_score(df.error[valid_m], sc_sd["C_capF+R0+R1_prefill_k20"][valid_m]),
        })
    df_seeds = pd.DataFrame(seed_aucs)
    print("\n=== [Routing Check] k=20 LOTO 5-seed AUROC ===")
    print(df_seeds.round(4).to_string(index=False))
    print("Mean:", df_seeds.drop(columns=["seed"]).mean().round(4).to_dict())
    df_seeds.to_csv(os.path.join(args.out_dir, "routing_k20_5seed_auroc.csv"), index=False)

    # seed=0 점수로 실제 파이프라인 라우팅 실행
    scores_k20 = compute_loto_k20_scores(df, H_full, k=args.k_labels, seed=0)
    rng_rand = np.random.default_rng(42)
    routers = {
        "Random": rng_rand.random(len(df)),
        "R0_final_entropy": df["R0_final_entropy"].to_numpy(dtype=float),
        "C_capF+R0+R1_prefill_k20": scores_k20["C_capF+R0+R1_prefill_k20"],
        "C_capF+output+R1_k20": scores_k20["C_capF+output+R1_k20"],
        "Oracle_local_err": df.error.to_numpy(dtype=float) + 1e-4 * rng_rand.random(len(df)),
    }

    # 라우팅 지표 출력
    r_rows = []
    valid_m = ~df.evidence_lost.to_numpy()
    routed_masks = {}
    router_taus = {}
    router_stds = {}
    for rname, sc in routers.items():
        tau = float(np.quantile(sc, 1.0 - args.server_ratio))
        mask = sc >= tau
        routed_masks[rname] = mask
        router_taus[rname] = tau
        router_stds[rname] = float(np.std(sc)) + 1e-8
        r_rows.append({
            "Router": rname,
            "AUROC_all": round(roc_auc_score(df.error, sc), 4),
            "AUROC_valid": round(roc_auc_score(df.error[valid_m], sc[valid_m]), 4),
            "Routed_N": int(mask.sum()),
            "Routed_Ratio": round(mask.mean(), 4),
            "ErrCap@30%_all": round(((mask & (df.error.to_numpy() == 1)).sum() / df.error.sum()), 4),
            "ErrCap@30%_valid": round((((mask & valid_m) & (df.error.to_numpy() == 1)).sum() / df.error[valid_m].sum()), 4),
            "LocalResidAcc_all": round(1.0 - df.error[~mask].mean(), 4),
            "LocalResidAcc_valid": round(1.0 - df.error[(~mask) & valid_m].mean(), 4),
        })
    df_r = pd.DataFrame(r_rows)
    print("\n=== [Step 2-1] 라우터별 선별 성능 (30% 서버 오프로딩) ===")
    print(df_r.to_string(index=False))
    df_r.to_csv(os.path.join(args.out_dir, "routing_summary.csv"), index=False)

    # 3) 압축 페이로드 생성 (C0~C3)
    slm_tok = AutoTokenizer.from_pretrained(args.slm_model)
    srv_tag = args.server_model.split("/")[-1]
    srv_cache_path = f"data/api_cache/e2e_server_{srv_tag}.jsonl"
    srv_cache = load_jsonl_cache(srv_cache_path)

    # 라우터별 × 압축기법별 (sid -> (cache_key, kept_len, orig_len)) 매핑 생성
    # C0/C1/C2는 라우터 무관 (union에만 계산), C3는 라우터별 alpha_dyn 의존
    union_indices = sorted(set(np.where(np.logical_or.reduce(list(routed_masks.values())))[0]))
    print(f"\n[Compress] 전체 5개 라우터 합집합 대상: {len(union_indices)}건")

    static_comp = {}  # (sid, method) -> (cache_key, comp_text, kept_len, orig_len)
    server_jobs = []  # (cache_key, comp_text, query)

    def make_srv_key(ctx, query):
        prompt = f"Context:\n{ctx}\n\n{query}"
        return hashlib.sha256(f"local::{args.server_model}::{prompt}".encode("utf-8")).hexdigest()

    for idx in tqdm(union_indices, desc="Compress C0/C1/C2"):
        sid = df.iloc[idx]["id"]
        crec = comp_db[sid]
        w_base = c03.minmax_norm(crec["w_base"].float())
        c_seq = c03.minmax_norm(crec["c_seq"].float())
        c_topdown = c03.minmax_norm(crec["c_topdown"].float())
        m_scores = {
            "C0_base": w_base,
            "C1_decoupled": (1.0 - args.alpha) * w_base + args.alpha * c_seq,
            "C2_topdown": (1.0 - args.alpha) * w_base + args.alpha * c_topdown,
        }
        for mname, msc in m_scores.items():
            txt, kept_len = compress_sample(crec, msc, args.keep_ratio, slm_tok)
            ckey = make_srv_key(txt, crec["query_text"])
            static_comp[(sid, mname)] = (ckey, kept_len, crec["context_len"])
            server_jobs.append((ckey, txt, crec["query_text"]))

    # C3_adaptive: 라우터별로 s_route 기반 alpha_dyn 계산
    c3_comp = {}  # (rname, sid) -> (cache_key, kept_len, orig_len, alpha_dyn)
    for rname, mask in routed_masks.items():
        sc = routers[rname]
        tau = router_taus[rname]
        std_s = router_stds[rname]
        for idx in np.where(mask)[0]:
            sid = df.iloc[idx]["id"]
            crec = comp_db[sid]
            w_base = c03.minmax_norm(crec["w_base"].float())
            c_topdown = c03.minmax_norm(crec["c_topdown"].float())
            # R0는 원 정의 그대로, 기타 신호는 표준화 스케일로 동일 범위 [0.5, 0.7] 보장
            diff = (sc[idx] - tau) if rname == "R0_final_entropy" else (sc[idx] - tau) / std_s
            alpha_dyn = min(max(1.0 / (1.0 + math.exp(-args.gamma * diff)), 0.1), 0.7)
            msc = (1.0 - alpha_dyn) * w_base + alpha_dyn * c_topdown
            txt, kept_len = compress_sample(crec, msc, args.keep_ratio, slm_tok)
            ckey = make_srv_key(txt, crec["query_text"])
            c3_comp[(rname, sid)] = (ckey, kept_len, crec["context_len"], alpha_dyn)
            server_jobs.append((ckey, txt, crec["query_text"]))

    # 4) Server LLM 배치 추론
    generate_server_responses(
        args.server_model, server_jobs, srv_cache, srv_cache_path,
        batch_size=args.batch_size, max_new_tokens=64
    )

    # 5) 독립 Judge (Llama-3.1-8B-Instruct)로 모든 서버 응답 채점
    j_tag = args.judge_model.split("/")[-1]
    jcache_path = f"data/api_cache/e2e_judge_{j_tag}.jsonl"
    jcache = load_jsonl_cache(jcache_path)

    judge_jobs = []
    # static C0/C1/C2 + dynamic C3 응답을 judge_jobs에 등록
    all_pairs = set()
    for (sid, mname), (ckey, _, _) in static_comp.items():
        all_pairs.add((sid, srv_cache[ckey]))
    for (rname, sid), (ckey, _, _, _) in c3_comp.items():
        all_pairs.add((sid, srv_cache[ckey]))

    for sid, resp in sorted(all_pairs):
        jkey = hashlib.sha256(f"{args.judge_model}::{sid}::{resp}".encode("utf-8")).hexdigest()
        raw_r = slm_raw[sid]
        rec_j = {
            "id": sid,
            "dataset": raw_r["dataset"],
            "subtype": raw_r["subtype"],
            "query": raw_r["query"],
            "answers": raw_r["answers"],
            "local_pred": resp,
        }
        judge_jobs.append((jkey, rec_j))

    judge_responses(args.judge_model, judge_jobs, jcache, jcache_path)

    # 6) 최종 시스템 표 산출 (All N=1030 및 Valid N=974 + Family별)
    def eval_pred(sid, resp):
        jkey = hashlib.sha256(f"{args.judge_model}::{sid}::{resp}".encode("utf-8")).hexdigest()
        j_acc = jcache[jkey]["judge"]
        f1 = compute_token_f1(resp, slm_raw[sid]["answers"])
        return j_acc, f1

    local_j = df.judge.to_numpy(dtype=float)
    local_f1 = np.array([slm_raw[s]["local_f1"] for s in df.id], dtype=float)
    orig_lens = np.array([comp_db[s]["context_len"] for s in df.id], dtype=float)

    summary_rows = []
    fam_rows = []

    def record_system(router_name, comp_name, sys_j, sys_f1, routed_mask, kept_lens_routed):
        routed_n = int(routed_mask.sum())
        avg_kept = float(np.mean(kept_lens_routed)) if routed_n > 0 else 0.0
        avg_orig_r = float(orig_lens[routed_mask].mean()) if routed_n > 0 else 0.0
        tot_sent_ratio = float(np.sum(kept_lens_routed) / orig_lens.sum()) if routed_n > 0 else 0.0
        rec_local = float(local_j[routed_mask].mean()) if routed_n > 0 else float("nan")
        rec_srv = float(sys_j[routed_mask].mean()) if routed_n > 0 else float("nan")
        summary_rows.append({
            "Router": router_name,
            "Compression": comp_name,
            "Server_Ratio": round(routed_n / len(df), 3),
            "Avg_Routed_OrigTok": round(avg_orig_r, 1),
            "Avg_Routed_KeptTok": round(avg_kept, 1),
            "Server_Tok_vs_Full100%": round(tot_sent_ratio, 4),
            "Sys_JudgeAcc_all": round(float(sys_j.mean()), 4),
            "Sys_JudgeAcc_valid": round(float(sys_j[valid_m].mean()), 4),
            "Sys_F1_all": round(float(sys_f1.mean()), 4),
            "Sys_F1_valid": round(float(sys_f1[valid_m].mean()), 4),
            "Routed_LocalAcc": round(rec_local, 4) if routed_n > 0 else np.nan,
            "Routed_ServerAcc": round(rec_srv, 4) if routed_n > 0 else np.nan,
        })
        for fam in sorted(df.family.unique()):
            fm = (df.family.to_numpy() == fam) & valid_m
            fam_rows.append({
                "Router": router_name,
                "Compression": comp_name,
                "Family": fam,
                "N_valid": int(fm.sum()),
                "Routed_Rate": round(float(routed_mask[fm].mean()), 3),
                "Sys_JudgeAcc": round(float(sys_j[fm].mean()), 4),
                "Sys_F1": round(float(sys_f1[fm].mean()), 4),
            })

    # Baseline 1: Local SLM Only (0% Server)
    record_system("Local_SLM_Only", "None", local_j.copy(), local_f1.copy(), np.zeros(len(df), dtype=bool), [])

    # Baseline 2: Server Only (100% Full Context)
    if srv_full_raw and srv_full_judge:
        srv_all_j = np.array([srv_full_judge[s]["judge"] for s in df.id], dtype=float)
        srv_all_f1 = np.array([srv_full_raw[s]["local_f1"] for s in df.id], dtype=float)
        record_system("Server_Only_100%", "Full_Context", srv_all_j, srv_all_f1, np.ones(len(df), dtype=bool), orig_lens)

    # All Routers × (Full_Context, C0_base, C1_decoupled, C2_topdown, C3_adaptive)
    for rname, mask in routed_masks.items():
        r_idx = np.where(mask)[0]
        # Full_Context on routed subset
        if srv_full_raw and srv_full_judge:
            sys_j = local_j.copy()
            sys_f1 = local_f1.copy()
            for idx in r_idx:
                sid = df.iloc[idx]["id"]
                sys_j[idx] = srv_full_judge[sid]["judge"]
                sys_f1[idx] = srv_full_raw[sid]["local_f1"]
            record_system(rname, "Full_Context", sys_j, sys_f1, mask, orig_lens[mask])

        # C0 / C1 / C2
        for mname in ["C0_base", "C1_decoupled", "C2_topdown"]:
            sys_j = local_j.copy()
            sys_f1 = local_f1.copy()
            kept_l = []
            for idx in r_idx:
                sid = df.iloc[idx]["id"]
                ckey, kl, _ = static_comp[(sid, mname)]
                j_a, f1 = eval_pred(sid, srv_cache[ckey])
                sys_j[idx] = j_a
                sys_f1[idx] = f1
                kept_l.append(kl)
            record_system(rname, mname, sys_j, sys_f1, mask, kept_l)

        # C3_adaptive
        sys_j = local_j.copy()
        sys_f1 = local_f1.copy()
        kept_l = []
        for idx in r_idx:
            sid = df.iloc[idx]["id"]
            ckey, kl, _, _ = c3_comp[(rname, sid)]
            j_a, f1 = eval_pred(sid, srv_cache[ckey])
            sys_j[idx] = j_a
            sys_f1[idx] = f1
            kept_l.append(kl)
        record_system(rname, "C3_adaptive", sys_j, sys_f1, mask, kept_l)

    df_sum = pd.DataFrame(summary_rows)
    df_fam = pd.DataFrame(fam_rows)

    out_sum = os.path.join(args.out_dir, f"e2e_system_summary_{srv_tag}_judge_{j_tag}.csv")
    out_fam = os.path.join(args.out_dir, f"e2e_family_breakdown_{srv_tag}_judge_{j_tag}.csv")
    df_sum.to_csv(out_sum, index=False)
    df_fam.to_csv(out_fam, index=False)

    print(f"\n=== [Final End-to-End System Evaluation] Server={args.server_model} | Judge={args.judge_model} ===")
    print(df_sum.to_string(index=False))

    print("\n=== [Family Breakdown (Valid N=974, C3_adaptive & Full_Context)] ===")
    sub_f = df_fam[df_fam["Compression"].isin(["None", "Full_Context", "C3_adaptive"])]
    piv = sub_f.pivot(index=["Router", "Compression"], columns="Family", values="Sys_JudgeAcc")
    print(piv.round(4).to_string())
    print(f"\n[Saved] {out_sum}\n[Saved] {out_fam}")


if __name__ == "__main__":
    main()
