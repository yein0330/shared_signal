#!/usr/bin/env python3
"""
[Exp 16] CPU-Only Mechanism Analysis (기존 저장 파일만 재사용, GPU 추론 0)
- Task A: k-shot 라벨 효율성 스윕 (k in {5, 10, 20, 50, all}, 5-seed LOTO, Llama-8B Judge, N=974 valid)
          5 routers: R0_final_entropy, probe_full(m=0), C_capF+output(m=8, 16, 64)
          -> results/mechanism_analysis/kshot_sweep_5seed.csv
- Task B: Evidence Recall & Noise Ratio 정량화 (m=64 및 m=8, 30% 오프로딩)
          C0_base(30%), late5:c_uniform(30%), midlate:c_topk4(20/30/40/50%), Full_Context(100%)
          - Answer-String Recall (1~2글자/불용어형 정답 분리 보고)
          - LongMemEval has_answer Evidence-Turn Recall (원본 longmemeval_oracle.json 매핑)
          - Noise Ratio (근거 턴/정답 문장 밖 토큰 비율) + 기존 캐시 기반 실제 Server Judge Acc 병기
          -> results/mechanism_analysis/evidence_recall_by_family.csv
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoTokenizer

warnings.filterwarnings("ignore")
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_here)
from metrics import normalize_answer  # noqa: E402


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


c03 = _load("c03", "03_ablation_and_compress.py")
ra08 = _load("ra08", "08_reverse_signal_analysis.py")
e11 = _load("e11", "11_e2e_new_routing_eval.py")
p14 = _load("p14", "14b_pareto_frontier_eval.py")

TRIVIAL_ANS = {"yes", "no", "unknown", "true", "false", "none", "na", "n a"}


def is_trivial_answer_list(answers):
    norms = [normalize_answer(str(a)) for a in answers if normalize_answer(str(a))]
    if not norms:
        return True
    # 모든 정답 후보가 1~2글자이거나 yes/no 등 불용어형이면 trivial로 분류
    return all((len(g) <= 2 or g in TRIVIAL_ANS) for g in norms)


def answer_in_text(answers, text):
    tnorm = normalize_answer(text)
    if not tnorm:
        return False
    for a in answers:
        g = normalize_answer(str(a))
        if not g:
            continue
        # 단어 경계 매칭으로 짧은 단어 오탐 최소화
        if re.search(r"(?:^|\s)" + re.escape(g) + r"(?:$|\s)", tnorm):
            return True
    return False


def load_lme_has_answer_map():
    cands = glob.glob("/home/yein38/.cache/huggingface/hub/datasets--xiaowu0162--longmemeval-cleaned/snapshots/*/longmemeval_oracle.json")
    if not cands:
        return {}
    raw = json.load(open(cands[0], encoding="utf-8"))
    evid_map = {}
    for i, item in enumerate(raw):
        sid = f"lme_{item.get('question_id', i)}"
        flags = []
        for sess in item.get("haystack_sessions", []):
            for msg in sess:
                flags.append(bool(msg.get("has_answer", False)))
        evid_map[sid] = flags
    return evid_map


def compress_and_trace_turns(crec, score_1d, keep_ratio, tokenizer, pool_mode="max"):
    """
    03_ablation_and_compress.py와 완전히 동일한 압축 결과를 반환하되,
    멀티턴(LongMemEval)의 경우 선택된 turn_idx 집합도 정확히 함께 반환한다.
    """
    if keep_ratio >= 0.999:
        full_txt = tokenizer.decode(crec["context_ids"], skip_special_tokens=True)
        return full_txt, len(crec["context_ids"]), set(range(len(crec["turn_spans"])))

    turn_spans = crec["turn_spans"]
    if crec["task_type"] == "multi_turn":
        doc_idx = [i for i, sp in enumerate(turn_spans) if sp["role"] in c03.DOC_ROLES]
        if not doc_idx:
            # LongMemEval: exact mirror of c03.compress_turn_level
            if len(turn_spans) <= 1:
                return "\n".join(sp["text"] for sp in turn_spans), len(score_1d), set(range(len(turn_spans)))
            target_budget = max(1, int(len(score_1d) * keep_ratio))
            turn_scores = []
            for idx, sp in enumerate(turn_spans):
                seg = score_1d[sp["start"]:sp["end"]]
                val = 0.0 if len(seg) == 0 else (seg.max().item() if pool_mode == "max" else seg.mean().item())
                turn_scores.append((idx, val, sp["end"] - sp["start"]))
            turn_scores.sort(key=lambda x: x[1], reverse=True)
            sel, used = [], 0
            for idx, val, t_len in turn_scores:
                if used + t_len <= target_budget or len(sel) == 0:
                    sel.append(idx)
                    used += t_len
                if used >= target_budget:
                    break
            sel.sort()
            txt = "\n".join(turn_spans[i]["text"] for i in sel)
            return txt, used, set(sel)
        else:
            txt, used = c03.compress_turn_level_doc_protected(
                crec["context_ids"], turn_spans, score_1d, keep_ratio, tokenizer, pool_mode
            )
            return txt, used, None
    else:
        txt, used = c03.compress_token_level_with_header_protection(
            crec["context_ids"], turn_spans, score_1d, keep_ratio, tokenizer
        )
        return txt, used, None


def sentence_noise_ratio(text, answers, tokenizer):
    """
    텍스트를 문장/줄 단위로 분할해 정답 문자열을 포함하지 않는 문장의 토큰 비율을 산출.
    (triv/non-triv 구분은 상위 집계에서 처리)
    """
    segs = [s.strip() for s in re.split(r"(?:\n+|(?<=[.!?])\s+)", text) if s.strip()]
    if not segs:
        return 1.0, 0, 0
    evid_tok, tot_tok = 0, 0
    for s in segs:
        nt = len(tokenizer.encode(s, add_special_tokens=False))
        tot_tok += nt
        if answer_in_text(answers, s):
            evid_tok += nt
    if tot_tok == 0:
        return 1.0, 0, 0
    return 1.0 - (evid_tok / tot_tok), evid_tok, tot_tok - evid_tok


def run_task_a(df, H_full, ee_feats, out_dir):
    valid_m = ~df.evidence_lost.to_numpy()
    y = df.error.to_numpy(dtype=int)
    yv = y[valid_m]
    r0 = df["R0_final_entropy"].to_numpy(dtype=float)

    target_map = {
        "m0_ZeroDecode": "probe_full (m=0)",
        "m8_EarlyExit": "C_capF+output (m=8)",
        "m16_EarlyExit": "C_capF+output (m=16)",
        "m64_FullCascade": "C_capF+output (m=64)",
    }

    rows = []
    # R0_final_entropy (0-shot deterministic)
    mask_r0 = r0 >= np.quantile(r0, 0.70)
    r0_metrics = {
        "AUROC_valid": roc_auc_score(yv, r0[valid_m]),
        "AUPRC_valid": average_precision_score(yv, r0[valid_m]),
        "ErrCap30_valid": float((((mask_r0 & valid_m) & (y == 1)).sum() / yv.sum())),
    }

    for k in [5, 10, 20, 50, None]:
        k_tag = "all" if k is None else str(k)
        n_seeds = 1 if k is None else 5
        # R0 기준선도 비교 편의를 위해 k=0행에 1회 기록 (이후 표 병합)
        for sd in range(n_seeds):
            sc_map = p14.compute_early_exit_loto_scores(df, H_full, ee_feats, k=k, seed=sd)
            for mk, rlabel in target_map.items():
                sc = sc_map[mk]
                mask = sc >= np.quantile(sc, 0.70)
                rows.append({
                    "k": k_tag, "seed": sd, "Router": rlabel,
                    "AUROC_valid": roc_auc_score(yv, sc[valid_m]),
                    "AUPRC_valid": average_precision_score(yv, sc[valid_m]),
                    "ErrCap30_valid": float((((mask & valid_m) & (y == 1)).sum() / yv.sum())),
                })
    rows.append({"k": "0-shot", "seed": 0, "Router": "R0_final_entropy (0-shot)", **r0_metrics})

    df_raw = pd.DataFrame(rows)
    agg = df_raw.groupby(["Router", "k"], sort=False)[
        ["AUROC_valid", "AUPRC_valid", "ErrCap30_valid"]
    ].agg(["mean", "std"]).round(4)

    df_raw.to_csv(os.path.join(out_dir, "kshot_sweep_5seed_raw.csv"), index=False)
    agg.to_csv(os.path.join(out_dir, "kshot_sweep_5seed.csv"))

    # 보기 좋은 피벗 테이블 출력
    print("\n=== [Task A] k-shot Label Efficiency Sweep (Valid N=974, 5-seed LOTO, Llama-8B Judge) ===")
    print(f"0-shot Baseline | R0_final_entropy: AUROC={r0_metrics['AUROC_valid']:.4f} | "
          f"AUPRC={r0_metrics['AUPRC_valid']:.4f} | ErrCap@30%={r0_metrics['ErrCap30_valid']:.4f}")
    for metric in ["AUROC_valid", "AUPRC_valid", "ErrCap30_valid"]:
        sub = df_raw[df_raw["k"] != "0-shot"]
        pm = sub.pivot_table(index="Router", columns="k", values=metric, aggfunc="mean").reindex(columns=["5", "10", "20", "50", "all"])
        ps = sub.pivot_table(index="Router", columns="k", values=metric, aggfunc="std").reindex(columns=["5", "10", "20", "50", "all"])
        fmt = pd.DataFrame(index=pm.index, columns=pm.columns)
        for r in pm.index:
            for c in pm.columns:
                m_v, s_v = pm.loc[r, c], ps.loc[r, c]
                fmt.loc[r, c] = f"{m_v:.4f}" if pd.isna(s_v) else f"{m_v:.4f}±{s_v:.4f}"
        print(f"\n--- {metric} ---")
        print(fmt.to_string())


def run_task_b(df, H_full, ee_feats, head_db, c0_db, slm_raw, srv_full_judge, out_dir):
    lme_evid = load_lme_has_answer_map()
    print(f"\n[Task B] LongMemEval has_answer 맵 로드: {len(lme_evid)}건")

    slm_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
    srv_model = "Qwen/Qwen2.5-7B-Instruct"
    judge_model = "meta-llama/Llama-3.1-8B-Instruct"
    srv_cache = e11.load_jsonl_cache("data/api_cache/e2e_server_Qwen2.5-7B-Instruct.jsonl")
    jcache = e11.load_jsonl_cache("data/api_cache/e2e_judge_Llama-3.1-8B-Instruct.jsonl")

    def lookup_judge(sid, comp_txt, query_txt, is_full=False):
        if is_full:
            return float(srv_full_judge[sid]["judge"])
        prompt = f"Context:\n{comp_txt}\n\n{query_txt}"
        ckey = hashlib.sha256(f"local::{srv_model}::{prompt}".encode("utf-8")).hexdigest()
        if ckey not in srv_cache:
            return np.nan
        resp = srv_cache[ckey]
        jkey = hashlib.sha256(f"{judge_model}::{sid}::{resp}".encode("utf-8")).hexdigest()
        if jkey not in jcache:
            return np.nan
        return float(jcache[jkey]["judge"])

    sc_map = p14.compute_early_exit_loto_scores(df, H_full, ee_feats, k=20, seed=0)
    valid_m = ~df.evidence_lost.to_numpy()
    local_j = df.judge.to_numpy(dtype=float)

    conditions = [
        ("C0_base_k30", "c0_base", 0.30),
        ("late5_uniform_k30", "late5:c_uniform", 0.30),
        ("midlate_topk4_k20", "midlate:c_topk4", 0.20),
        ("midlate_topk4_k30", "midlate:c_topk4", 0.30),
        ("midlate_topk4_k40", "midlate:c_topk4", 0.40),
        ("midlate_topk4_k50", "midlate:c_topk4", 0.50),
        ("Full_Context_100", "full", 1.00),
    ]

    all_rows = []
    for rkey, rlabel in [("m64_FullCascade", "C_capF+output_m64"), ("m8_EarlyExit", "C_capF+output_m8")]:
        sc = sc_map[rkey]
        mask = sc >= np.quantile(sc, 0.70)
        r_idx = np.where(mask)[0]

        for cname, spec, kr in conditions:
            per_sample = []
            for idx in r_idx:
                sid = df.iloc[idx]["id"]
                fam = df.iloc[idx]["family"]
                is_val = bool(valid_m[idx])
                crec = head_db[sid]
                ans = crec["answers"]
                triv = is_trivial_answer_list(ans)

                if spec == "full":
                    comp_txt = slm_tok.decode(crec["context_ids"], skip_special_tokens=True)
                    kept_len = crec["context_len"]
                    sel_turns = set(range(len(crec["turn_spans"])))
                else:
                    if spec == "c0_base":
                        sc1d = c03.minmax_norm(c0_db[sid]["w_base"].float())
                    else:
                        band, sname = spec.split(":")
                        sc1d = c03.minmax_norm(crec[band][sname].float())
                    comp_txt, kept_len, sel_turns = compress_and_trace_turns(crec, sc1d, kr, slm_tok)

                ans_rec = float(answer_in_text(ans, comp_txt))
                txt_noise, txt_evid_tok, txt_noise_tok = sentence_noise_ratio(comp_txt, ans, slm_tok)
                srv_acc = lookup_judge(sid, comp_txt, crec["query_text"], is_full=(spec == "full"))

                # LongMemEval has_answer turn recall & turn-level noise ratio
                lme_turn_rec = np.nan
                lme_any_rec = np.nan
                lme_turn_noise = np.nan
                lme_evid_tok = np.nan
                lme_noise_tok = np.nan
                if fam == "longmem" and sid in lme_evid and sel_turns is not None:
                    flags = lme_evid[sid]
                    n_kept_spans = len(crec["turn_spans"])
                    evid_indices = {ti for ti in range(min(len(flags), n_kept_spans)) if flags[ti]}
                    if evid_indices:
                        hit = sel_turns & evid_indices
                        lme_turn_rec = len(hit) / len(evid_indices)
                        lme_any_rec = float(len(hit) >= 1)
                        evid_t = sum(crec["turn_spans"][ti]["end"] - crec["turn_spans"][ti]["start"] for ti in hit)
                        lme_evid_tok = float(evid_t)
                        lme_noise_tok = float(max(0, kept_len - evid_t))
                        lme_turn_noise = lme_noise_tok / max(1.0, float(kept_len))

                per_sample.append({
                    "id": sid, "family": fam, "valid": is_val, "trivial_ans": triv,
                    "kept_len": kept_len, "orig_len": crec["context_len"],
                    "ans_rec": ans_rec, "txt_noise": txt_noise,
                    "txt_evid_tok": txt_evid_tok, "txt_noise_tok": txt_noise_tok,
                    "lme_turn_rec": lme_turn_rec, "lme_any_rec": lme_any_rec,
                    "lme_turn_noise": lme_turn_noise, "lme_evid_tok": lme_evid_tok, "lme_noise_tok": lme_noise_tok,
                    "srv_acc": srv_acc, "local_acc": float(local_j[idx]),
                })

            sdf = pd.DataFrame(per_sample)
            # 가족별 + ALL_routed (valid 기준) 집계
            for fam_key in ["ALL_valid", "dialog", "multihop", "singledoc", "longmem"]:
                sub = sdf[sdf.valid] if fam_key == "ALL_valid" else sdf[sdf.valid & (sdf.family == fam_key)]
                nontriv = sub[~sub.trivial_ans]
                triv_sub = sub[sub.trivial_ans]
                cached_sub = sub[sub.srv_acc.notna()]
                row = {
                    "Router": rlabel,
                    "Condition": cname,
                    "Keep": kr,
                    "Family": fam_key,
                    "N_routed_valid": len(sub),
                    "N_nontriv": len(nontriv),
                    "N_triv": len(triv_sub),
                    "Avg_KeptTok": round(float(sub.kept_len.mean()), 1),
                    "AnsStrRecall_nontriv": round(float(nontriv.ans_rec.mean()), 4) if len(nontriv) else np.nan,
                    "AnsStrRecall_triv": round(float(triv_sub.ans_rec.mean()), 4) if len(triv_sub) else np.nan,
                    "AnsStrRecall_all": round(float(sub.ans_rec.mean()), 4) if len(sub) else np.nan,
                    "LME_EvidTurn_Recall": round(float(sub.lme_turn_rec.mean()), 4) if sub.lme_turn_rec.notna().any() else np.nan,
                    "LME_AnyEvid_Recall": round(float(sub.lme_any_rec.mean()), 4) if sub.lme_any_rec.notna().any() else np.nan,
                    "LME_EvidTok_Avg": round(float(sub.lme_evid_tok.mean()), 1) if sub.lme_evid_tok.notna().any() else np.nan,
                    "LME_NoiseTok_Avg": round(float(sub.lme_noise_tok.mean()), 1) if sub.lme_noise_tok.notna().any() else np.nan,
                    "LME_TurnNoise_Ratio": round(float(sub.lme_turn_noise.mean()), 4) if sub.lme_turn_noise.notna().any() else np.nan,
                    "Sent_Noise_Ratio_nontriv": round(float(nontriv.txt_noise.mean()), 4) if len(nontriv) else np.nan,
                    "Sent_EvidTok_nontriv": round(float(nontriv.txt_evid_tok.mean()), 1) if len(nontriv) else np.nan,
                    "Sent_NoiseTok_nontriv": round(float(nontriv.txt_noise_tok.mean()), 1) if len(nontriv) else np.nan,
                    "Routed_ServerAcc_valid": round(float(cached_sub.srv_acc.mean()), 4) if len(cached_sub) == len(sub) and len(sub) > 0 else np.nan,
                    "Cached_Coverage": f"{len(cached_sub)}/{len(sub)}",
                }
                all_rows.append(row)

    df_b = pd.DataFrame(all_rows)
    out_csv = os.path.join(out_dir, "evidence_recall_by_family.csv")
    df_b.to_csv(out_csv, index=False)

    print("\n=== [Task B] Evidence Recall & Noise Ratio (C_capF+output_m64, Valid Routed Subset) ===")
    m64_df = df_b[df_b.Router == "C_capF+output_m64"]
    cols_all = ["Family", "Condition", "Avg_KeptTok", "AnsStrRecall_nontriv", "LME_EvidTurn_Recall",
                "LME_TurnNoise_Ratio", "Sent_Noise_Ratio_nontriv", "Sent_NoiseTok_nontriv", "Routed_ServerAcc_valid"]
    print(m64_df[cols_all].to_string(index=False))
    print(f"\n[Saved] {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results/mechanism_analysis")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df, hid_full = ra08.load("data/features_ext/qwen2.5-3b/[!jq]*.pt", "data/features_ext/qwen2.5-3b/judge_labels_llama3.1-8b.json")
    H_full = np.stack([hid_full[s] for s in df.id])
    ee_db = torch.load("data/features_ext/qwen2.5-3b/q_early_exit_16.pt", weights_only=False)
    ee_feats = p14.build_early_exit_features(df, ee_db)
    head_db = torch.load("data/compression_scores/qwen2.5-3b_head_v3.pt", weights_only=False)
    c0_db = torch.load("data/compression_scores/qwen2.5-3b.pt", weights_only=False)

    slm_raw = {}
    for p in sorted(glob.glob("data/features_ext/qwen2.5-3b/[!jq]*.pt")):
        slm_raw.update(torch.load(p, weights_only=False))
    srv_full_judge = json.load(open("data/features_ext/qwen2.5-7b/judge_labels_llama3.1-8b.json"))

    run_task_a(df, H_full, ee_feats, args.out_dir)
    run_task_b(df, H_full, ee_feats, head_db, c0_db, slm_raw, srv_full_judge, args.out_dir)


if __name__ == "__main__":
    main()
