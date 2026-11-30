#!/usr/bin/env python3
"""
[Control Experiments] Ctrl-A (R1 라우팅 기여도), Ctrl-B (동적 alpha vs 고정/셔플), Ctrl-C (충돌 가중 vs 후반 균등 평균)
- --phase ctrl_a : CPU ~10초. R1 유무 5-seed LOTO 비교 + 메인 라우터 309건 ID 저장
- --phase ctrl_bc : GPU ~3-5분. 메인 라우터(C_capF+output+R1_k20) 309건 대상 Ctrl-B/C 서버 추론 + Llama-8B judge 평가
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoTokenizer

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
ra08 = _load("ra08", "08_reverse_signal_analysis.py")
e11 = _load("e11", "11_e2e_new_routing_eval.py")

FIXED_DEPTH_IDX = 6  # L28 on Qwen2.5-3B


def compute_loto_scores_with_no_r1(df, H_full, k=20, seed=0):
    """기존 11_e2e_new_routing_eval과 동일한 RNG/split 순서 유지하면서 no-R1 조합을 함께 계산."""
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
        "C_capF+output+R1": ["probe_full", "out_mean_ent", "out_abstain", "R1_d_conflict"],
        "C_capF+output":    ["probe_full", "out_mean_ent", "out_abstain"],
        "C_capF+R0+R1":     ["probe_full", "R0_final_entropy", "R1_d_conflict"],
        "C_capF+R0":        ["probe_full", "R0_final_entropy"],
    }
    scores = {name: np.zeros(len(df), dtype=np.float64) for name in ["probe_full", *combos]}

    for t in tasks:
        te = np.where(groups == t)[0]
        tr_groups = [np.where(groups == u)[0] for u in tasks if u != t]
        tr = np.concatenate([
            g if k is None else rng.choice(g, min(k, len(g)), replace=False)
            for g in tr_groups
        ])

        gkf = GroupKFold(n_splits=4)
        oof_p = np.zeros(len(tr), dtype=np.float64)
        for a, b in gkf.split(tr, groups=groups[tr]):
            oof_p[b] = probe_fn().fit(X_hid[tr[a]], y[tr[a]]).predict_proba(X_hid[tr[b]])[:, 1]

        clf_p = probe_fn().fit(X_hid[tr], y[tr])
        te_p = clf_p.predict_proba(X_hid[te])[:, 1]
        scores["probe_full"][te] = clf_p.decision_function(X_hid[te])

        ftr = {"probe_full": oof_p, **{c: scal[c][tr] for c in scal}}
        fte = {"probe_full": te_p, **{c: scal[c][te] for c in scal}}

        for cname, cols in combos.items():
            clf_c = comb_fn().fit(
                np.column_stack([ftr[c] for c in cols]), y[tr]
            )
            scores[cname][te] = clf_c.decision_function(
                np.column_stack([fte[c] for c in cols])
            )

    return scores


def run_ctrl_a(args):
    os.makedirs(args.out_dir, exist_ok=True)
    df, hid_full = ra08.load(os.path.join(args.slm_feat_dir, "[!jq]*.pt"), args.slm_judge_json)
    H_full = np.stack([hid_full[s] for s in df.id])
    valid_m = ~df.evidence_lost.to_numpy()
    y = df.error.to_numpy(dtype=int)

    rows = []
    seed0_scores = None
    for k_label in [args.k_labels, None]:
        n_seeds = 5 if k_label is not None else 1
        k_tag = f"k={k_label}" if k_label is not None else "all"
        for sd in range(n_seeds):
            sc_map = compute_loto_scores_with_no_r1(df, H_full, k=k_label, seed=sd)
            if k_label == args.k_labels and sd == 0:
                seed0_scores = sc_map
            for name, sc in sc_map.items():
                tau = float(np.quantile(sc, 1.0 - args.server_ratio))
                mask = sc >= tau
                rows.append({
                    "k": k_tag,
                    "seed": sd,
                    "Router": name,
                    "AUROC_all": roc_auc_score(y, sc),
                    "AUROC_valid": roc_auc_score(y[valid_m], sc[valid_m]),
                    "ErrCap30_all": float(((mask & (y == 1)).sum() / y.sum())),
                    "ErrCap30_valid": float((((mask & valid_m) & (y == 1)).sum() / y[valid_m].sum())),
                })

    df_raw = pd.DataFrame(rows)
    df_raw.to_csv(os.path.join(args.out_dir, "ctrl_a_raw.csv"), index=False)

    agg = df_raw.groupby(["k", "Router"], sort=False)[
        ["AUROC_all", "AUROC_valid", "ErrCap30_all", "ErrCap30_valid"]
    ].agg(["mean", "std"]).round(4)
    agg.to_csv(os.path.join(args.out_dir, "ctrl_a_summary.csv"))

    print("=== [Ctrl-A] 라우팅 R1 순수 기여도 (Llama-8B Judge, Qwen2.5-3B L28 LOTO) ===")
    print(agg.to_string())

    # 쌍별 차이(Δ = with R1 - without R1) seed별 paired diff 계산
    print("\n=== [Ctrl-A] Paired Δ (with R1 - without R1) ===")
    delta_rows = []
    for k_tag in [f"k={args.k_labels}", "all"]:
        sub = df_raw[df_raw["k"] == k_tag]
        for with_r1, no_r1 in [("C_capF+output+R1", "C_capF+output"), ("C_capF+R0+R1", "C_capF+R0")]:
            a = sub[sub["Router"] == with_r1].sort_values("seed").reset_index(drop=True)
            b = sub[sub["Router"] == no_r1].sort_values("seed").reset_index(drop=True)
            delta_rows.append({
                "k": k_tag,
                "Comparison": f"{with_r1} - {no_r1}",
                "dAUROC_all_mean": round(float((a.AUROC_all - b.AUROC_all).mean()), 4),
                "dAUROC_valid_mean": round(float((a.AUROC_valid - b.AUROC_valid).mean()), 4),
                "dErrCap30_all_mean": round(float((a.ErrCap30_all - b.ErrCap30_all).mean()), 4),
                "dErrCap30_valid_mean": round(float((a.ErrCap30_valid - b.ErrCap30_valid).mean()), 4),
            })
    df_delta = pd.DataFrame(delta_rows)
    print(df_delta.to_string(index=False))
    df_delta.to_csv(os.path.join(args.out_dir, "ctrl_a_deltas.csv"), index=False)

    # 메인 라우터(seed=0, C_capF+output+R1) 309건 ID 저장 -> 10_extract_compression_scores.py --only_ids 용
    main_sc = seed0_scores["C_capF+output+R1"]
    tau = float(np.quantile(main_sc, 1.0 - args.server_ratio))
    mask = main_sc >= tau
    routed_ids = df.loc[mask, "id"].tolist()
    routed_path = os.path.join(args.out_dir, "main_router_routed_ids.json")
    json.dump(routed_ids, open(routed_path, "w", encoding="utf-8"), indent=1)
    print(f"\n[Saved] 메인 라우터 오프로딩 ID {len(routed_ids)}건 -> {routed_path}")


def run_ctrl_bc(args):
    os.makedirs(args.out_dir, exist_ok=True)
    df, hid_full = ra08.load(os.path.join(args.slm_feat_dir, "[!jq]*.pt"), args.slm_judge_json)
    H_full = np.stack([hid_full[s] for s in df.id])
    valid_m = ~df.evidence_lost.to_numpy()

    slm_raw = {}
    for p in sorted(glob.glob(os.path.join(args.slm_feat_dir, "[!jq]*.pt"))):
        slm_raw.update(torch.load(p, weights_only=False))

    srv_full_raw = {}
    for p in sorted(glob.glob(os.path.join(args.server_full_dir, "[!jq]*.pt"))):
        srv_full_raw.update(torch.load(p, weights_only=False))
    srv_full_judge = json.load(open(args.server_full_judge_json))

    # c_uniform 포함 압축 점수 로드
    comp_db = torch.load(args.comp_scores_uniform, weights_only=False)

    # 메인 라우터 점수 복원 (11_e2e_new_routing_eval.py의 seed=0와 정확히 동일)
    sc_map = compute_loto_scores_with_no_r1(df, H_full, k=args.k_labels, seed=0)
    sc = sc_map["C_capF+output+R1"]
    tau = float(np.quantile(sc, 1.0 - args.server_ratio))
    std_s = float(np.std(sc)) + 1e-8
    mask = sc >= tau
    r_idx = np.where(mask)[0]
    print(f"[Ctrl-B/C] 메인 라우터(C_capF+output+R1_k20) 오프로딩 {len(r_idx)}건")

    # 오프로딩 구간의 alpha_dyn 분포 계산
    routed_alphas = []
    for idx in r_idx:
        diff = (sc[idx] - tau) / std_s
        a_dyn = min(max(1.0 / (1.0 + math.exp(-args.gamma * diff)), 0.1), 0.7)
        routed_alphas.append(a_dyn)
    routed_alphas = np.array(routed_alphas, dtype=np.float64)
    mean_alpha = float(np.mean(routed_alphas))
    rng_shuf = np.random.default_rng(42)
    shuf_alphas = rng_shuf.permutation(routed_alphas)
    print(f"[alpha_dyn stats] mean={mean_alpha:.4f} | std={routed_alphas.std():.4f} | "
          f"min={routed_alphas.min():.4f} | median={np.median(routed_alphas):.4f} | max={routed_alphas.max():.4f}")

    # c_topdown 일치 검증 (기존 qwen2.5-3b.pt가 있으면 diff 확인)
    if os.path.exists("data/compression_scores/qwen2.5-3b.pt"):
        orig_db = torch.load("data/compression_scores/qwen2.5-3b.pt", weights_only=False)
        sample_sid = df.iloc[r_idx[0]]["id"]
        max_diff = (comp_db[sample_sid]["c_topdown"].float() - orig_db[sample_sid]["c_topdown"].float()).abs().max().item()
        print(f"[Sanity] c_topdown 재현 오차 ({sample_sid}): max_abs_diff={max_diff:.2e}")
        del orig_db

    slm_tok = AutoTokenizer.from_pretrained(args.slm_model)
    srv_tag = args.server_model.split("/")[-1]
    srv_cache_path = f"data/api_cache/e2e_server_{srv_tag}.jsonl"
    srv_cache = e11.load_jsonl_cache(srv_cache_path)

    def make_srv_key(ctx, query):
        prompt = f"Context:\n{ctx}\n\n{query}"
        return hashlib.sha256(f"local::{args.server_model}::{prompt}".encode("utf-8")).hexdigest()

    method_order = [
        "C0_base",
        "C2_topdown",       # alpha=0.3 (reference)
        "C3_adaptive",      # dynamic alpha_dyn (reference)
        # [Ctrl-B] dynamic alpha vs large fixed alpha / shuffled
        "C2_fixed_mean",    # fixed alpha = mean_alpha
        "C2_pure_topdown",  # alpha = 1.0
        "C3_shuffled",      # shuffled alpha_dyn
        # [Ctrl-C] conflict-weighted (c_topdown) vs uniform late-layer avg (c_uniform)
        "C2_uniform_0.3",   # 0.7 w_base + 0.3 c_uniform
        "C2_uniform_mean",  # (1 - mean_alpha) w_base + mean_alpha c_uniform
        "C2_pure_uniform",  # alpha = 1.0 c_uniform
    ]

    comp_map = {}  # (mname, sid) -> (ckey, kept_len)
    server_jobs = []

    for pos, idx in enumerate(tqdm(r_idx, desc="Build Ctrl-B/C payloads")):
        sid = df.iloc[idx]["id"]
        crec = comp_db[sid]
        w_base = c03.minmax_norm(crec["w_base"].float())
        c_topdown = c03.minmax_norm(crec["c_topdown"].float())
        c_uniform = c03.minmax_norm(crec["c_uniform"].float())
        a_dyn = float(routed_alphas[pos])
        a_shuf = float(shuf_alphas[pos])

        m_scores = {
            "C0_base":         w_base,
            "C2_topdown":      0.7 * w_base + 0.3 * c_topdown,
            "C3_adaptive":     (1.0 - a_dyn) * w_base + a_dyn * c_topdown,
            "C2_fixed_mean":   (1.0 - mean_alpha) * w_base + mean_alpha * c_topdown,
            "C2_pure_topdown": c_topdown,
            "C3_shuffled":     (1.0 - a_shuf) * w_base + a_shuf * c_topdown,
            "C2_uniform_0.3":  0.7 * w_base + 0.3 * c_uniform,
            "C2_uniform_mean": (1.0 - mean_alpha) * w_base + mean_alpha * c_uniform,
            "C2_pure_uniform": c_uniform,
        }
        for mname in method_order:
            txt, kept_len = e11.compress_sample(crec, m_scores[mname], args.keep_ratio, slm_tok)
            ckey = make_srv_key(txt, crec["query_text"])
            comp_map[(mname, sid)] = (ckey, kept_len)
            server_jobs.append((ckey, txt, crec["query_text"]))

    # 서버 추론 (기존 캐시 재사용)
    e11.generate_server_responses(
        args.server_model, server_jobs, srv_cache, srv_cache_path,
        batch_size=args.batch_size, max_new_tokens=64
    )

    # Llama-3.1-8B 독립 Judge 채점 (기존 캐시 재사용)
    j_tag = args.judge_model.split("/")[-1]
    jcache_path = f"data/api_cache/e2e_judge_{j_tag}.jsonl"
    jcache = e11.load_jsonl_cache(jcache_path)

    all_pairs = set()
    for (mname, sid), (ckey, _) in comp_map.items():
        all_pairs.add((sid, srv_cache[ckey]))

    judge_jobs = []
    for sid, resp in sorted(all_pairs):
        jkey = hashlib.sha256(f"{args.judge_model}::{sid}::{resp}".encode("utf-8")).hexdigest()
        raw_r = slm_raw[sid]
        judge_jobs.append((jkey, {
            "id": sid, "dataset": raw_r["dataset"], "subtype": raw_r["subtype"],
            "query": raw_r["query"], "answers": raw_r["answers"], "local_pred": resp,
        }))
    e11.judge_responses(args.judge_model, judge_jobs, jcache, jcache_path)

    # 최종 결과 집계
    local_j = df.judge.to_numpy(dtype=float)
    local_f1 = np.array([slm_raw[s]["local_f1"] for s in df.id], dtype=float)
    orig_lens = np.array([comp_db[s]["context_len"] if s in comp_db else 0 for s in df.id], dtype=float)

    rows = []
    fam_rows = []

    def add_row(group, name, sys_j, sys_f1, kept_lens):
        rows.append({
            "Group": group,
            "Compression": name,
            "Avg_KeptTok": round(float(np.mean(kept_lens)), 1) if len(kept_lens) else 0.0,
            "Sys_JudgeAcc_all": round(float(sys_j.mean()), 4),
            "Sys_JudgeAcc_valid": round(float(sys_j[valid_m].mean()), 4),
            "Sys_F1_valid": round(float(sys_f1[valid_m].mean()), 4),
            "Routed_LocalAcc": round(float(local_j[mask].mean()), 4),
            "Routed_ServerAcc": round(float(sys_j[mask].mean()), 4),
            "Routed_ServerAcc_valid": round(float(sys_j[mask & valid_m].mean()), 4),
            "Routed_ExactCorrect_N": int(sys_j[mask].sum()),
        })
        for fam in sorted(df.family.unique()):
            fm = (df.family.to_numpy() == fam) & valid_m
            fam_rows.append({
                "Compression": name, "Family": fam,
                "Sys_JudgeAcc": round(float(sys_j[fm].mean()), 4),
                "Routed_ServerAcc": round(float(sys_j[fm & mask].mean()), 4),
            })

    # Reference: Local_Only & Full_Context
    add_row("Ref", "Local_SLM_Only", local_j.copy(), local_f1.copy(), [])
    sys_j_full = local_j.copy()
    sys_f1_full = local_f1.copy()
    for idx in r_idx:
        sid = df.iloc[idx]["id"]
        sys_j_full[idx] = srv_full_judge[sid]["judge"]
        sys_f1_full[idx] = srv_full_raw[sid]["local_f1"]
    add_row("Ref", "Full_Context", sys_j_full, sys_f1_full, orig_lens[mask])

    group_map = {
        "C0_base": "Ref", "C2_topdown": "Ref", "C3_adaptive": "Ref",
        "C2_fixed_mean": "Ctrl-B", "C2_pure_topdown": "Ctrl-B", "C3_shuffled": "Ctrl-B",
        "C2_uniform_0.3": "Ctrl-C", "C2_uniform_mean": "Ctrl-C", "C2_pure_uniform": "Ctrl-C",
    }

    for mname in method_order:
        sys_j = local_j.copy()
        sys_f1 = local_f1.copy()
        kept_l = []
        for idx in r_idx:
            sid = df.iloc[idx]["id"]
            ckey, kl = comp_map[(mname, sid)]
            resp = srv_cache[ckey]
            jkey = hashlib.sha256(f"{args.judge_model}::{sid}::{resp}".encode("utf-8")).hexdigest()
            sys_j[idx] = jcache[jkey]["judge"]
            sys_f1[idx] = compute_token_f1(resp, slm_raw[sid]["answers"])
            kept_l.append(kl)
        add_row(group_map[mname], mname, sys_j, sys_f1, kept_l)

    df_res = pd.DataFrame(rows)
    df_fam = pd.DataFrame(fam_rows)
    out_csv = os.path.join(args.out_dir, "ctrl_bc_summary.csv")
    out_fam = os.path.join(args.out_dir, "ctrl_bc_family.csv")
    df_res.to_csv(out_csv, index=False)
    df_fam.to_csv(out_fam, index=False)

    print(f"\n=== [Ctrl-B & Ctrl-C] 메인 라우터(C_capF+output+R1_k20, N_routed={len(r_idx)}, mean_alpha={mean_alpha:.4f}) ===")
    print(df_res.to_string(index=False))

    print("\n=== [Family Breakdown: Valid Sys_JudgeAcc] ===")
    piv = df_fam.pivot(index="Compression", columns="Family", values="Sys_JudgeAcc").reindex(
        ["Local_SLM_Only", "Full_Context", *method_order]
    )
    print(piv.round(4).to_string())

    # 페어 비교 요약 (McNemar-style 승/패 건수도 함께 출력)
    print("\n=== [Key Pairwise Comparisons on 309 Routed Samples] ===")
    preds_j = {}
    for mname in method_order:
        preds_j[mname] = np.array([
            jcache[hashlib.sha256(f"{args.judge_model}::{df.iloc[idx]['id']}::{srv_cache[comp_map[(mname, df.iloc[idx]['id'])][0]]}".encode("utf-8")).hexdigest()]["judge"]
            for idx in r_idx
        ])
    pairs = [
        ("C3_adaptive", "C2_fixed_mean", "Ctrl-B: 적응형 vs 평균 고정 alpha"),
        ("C3_adaptive", "C3_shuffled", "Ctrl-B: 적응형 vs 셔플 alpha"),
        ("C3_adaptive", "C2_pure_topdown", "Ctrl-B: 적응형 vs alpha=1.0"),
        ("C2_topdown", "C2_uniform_0.3", "Ctrl-C: 충돌가중 vs 균등평균 (alpha=0.3)"),
        ("C2_fixed_mean", "C2_uniform_mean", "Ctrl-C: 충돌가중 vs 균등평균 (alpha=mean)"),
        ("C2_pure_topdown", "C2_pure_uniform", "Ctrl-C: 충돌가중 vs 균등평균 (alpha=1.0)"),
        ("C3_adaptive", "C2_pure_uniform", "Ctrl-B+C: 최종 C3 vs 단순 후반평균(alpha=1.0)"),
    ]
    for a, b, desc in pairs:
        ja, jb = preds_j[a], preds_j[b]
        wins = int(((ja == 1) & (jb == 0)).sum())
        losses = int(((ja == 0) & (jb == 1)).sum())
        diff_pp = (ja.mean() - jb.mean()) * 100
        print(f"  {desc:44s} | {a:15s}={ja.mean():.4f} vs {b:15s}={jb.mean():.4f} | Δ={diff_pp:+.2f}%p (win/loss={wins}/{losses})")

    print(f"\n[Saved] {out_csv}\n[Saved] {out_fam}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["ctrl_a", "ctrl_bc"])
    ap.add_argument("--slm_feat_dir", default="data/features_ext/qwen2.5-3b")
    ap.add_argument("--slm_model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--comp_scores_uniform", default="data/compression_scores/qwen2.5-3b_routed_with_uniform.pt")
    ap.add_argument("--server_model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--server_full_dir", default="data/features_ext/qwen2.5-7b")
    ap.add_argument("--judge_model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--slm_judge_json", default="data/features_ext/qwen2.5-3b/judge_labels_llama3.1-8b.json")
    ap.add_argument("--server_full_judge_json", default="data/features_ext/qwen2.5-7b/judge_labels_llama3.1-8b.json")
    ap.add_argument("--k_labels", type=int, default=20)
    ap.add_argument("--server_ratio", type=float, default=0.30)
    ap.add_argument("--keep_ratio", type=float, default=0.30)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--batch_size", type=int, default=6)
    ap.add_argument("--out_dir", default="results/control_experiments")
    args = ap.parse_args()
    if args.phase == "ctrl_a":
        run_ctrl_a(args)
    else:
        run_ctrl_bc(args)


if __name__ == "__main__":
    main()
