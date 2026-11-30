#!/usr/bin/env python3
"""
[Cost-Efficiency Pareto Frontier Evaluation]
1) 2D Server-Token Pareto Sweep:
   - C_capF+output_k20 + midlate:c_topk4 over offload in {0.15, 0.20, 0.30, 0.40} x keep in {0.20, 0.30, 0.40, 0.50}
   - probe_full_k20 (Zero-Decode) + midlate:c_topk4 over offload in {0.20, 0.30, 0.40} x keep in {0.30, 0.50}
   - Exact Iso-Token comparison against Full_Context curve & Token Savings Ratio at matched accuracy
2) Edge Local-Decode Latency Pareto Sweep (Early-Exit m in {0, 1, 2, 4, 8, 16, 64}):
   - Zero-leakage k=20 LOTO (5-seed routing AUROC/ErrCap + seed=0 real E2E accuracy)
   - Both Full_Context and midlate:c_topk4 (keep=0.30) at 30% offload
   - Exact local decoded token cost & wasted decode savings on routed queries

기존 캐시(e2e_server_Qwen2.5-7B-Instruct.jsonl, e2e_judge_Llama-3.1-8B-Instruct.jsonl) 재사용.
"""
import argparse
import glob
import importlib.util
import json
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

FIXED_DEPTH_IDX = 6  # L28 on Qwen2.5-3B


def build_early_exit_features(df, ee_db):
    """
    m in {1, 2, 4, 8, 16} 시점에서 알 수 있는 로컬 출력 피처만 추출 (미래 토큰 누출 0).
    """
    feats = {}
    for m in [1, 2, 4, 8, 16]:
        ent_mean, ent_max, abst, stopped, dec_toks = [], [], [], [], []
        for sid, full_len in zip(df.id, df.out_len):
            r = ee_db[sid]
            be = r["body_ents"][:m] or [0.0]
            ent_mean.append(float(np.mean(be)))
            ent_max.append(float(np.max(be)))
            txt = r["prefix_texts"][m]
            abst.append(float(bool(ra08.ABST.search(txt))))
            # m 토큰 이내에 이미 종료(EOS 도달)했는지 여부
            did_stop = bool(r["stopped_within_16"] and r["n_body_tokens"] <= m)
            stopped.append(float(did_stop))
            # m=1은 prefill 로짓에서 바로 첫 토큰을 얻으므로 추가 decode step = 0, 생성된 토큰 수는 min(1, full_len)
            dec_toks.append(min(m, int(r["n_steps_decoded"]) if r["stopped_within_16"] else m))
        feats[m] = {
            "ent_mean": np.array(ent_mean, dtype=np.float64),
            "ent_max": np.array(ent_max, dtype=np.float64),
            "abstain": np.array(abst, dtype=np.float64),
            "stopped": np.array(stopped, dtype=np.float64),
            "dec_toks": np.array(dec_toks, dtype=np.float64),
        }
    return feats


def compute_early_exit_loto_scores(df, H_full, ee_feats, k=20, seed=0):
    """
    m in {0, 1, 2, 4, 8, 16, 64} 각각에 대해 Zero-leakage k=20 LOTO 라우팅 점수 산출.
    (11/12/13b와 동일한 RNG/split 순서 유지!)
    """
    rng = np.random.default_rng(seed)
    y = df.error.to_numpy(dtype=int)
    groups = df.task.to_numpy(dtype=object)
    tasks = sorted(df.task.unique())
    X_hid = H_full[:, FIXED_DEPTH_IDX]

    full_ent = df["out_mean_ent"].to_numpy(dtype=float)
    full_abst = df["out_abstain"].to_numpy(dtype=float)

    probe_fn = lambda C=0.01: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    comb_fn = lambda C=1.0: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))

    m_keys = ["m0_ZeroDecode", "m1_Prefill1Tok", "m2_EarlyExit", "m4_EarlyExit", "m8_EarlyExit", "m16_EarlyExit", "m64_FullCascade"]
    scores = {mk: np.zeros(len(df), dtype=np.float64) for mk in m_keys}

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
        scores["m0_ZeroDecode"][te] = clf_p.decision_function(X_hid[te])

        # m = 1, 2, 4, 8, 16
        for m, mk in [(1, "m1_Prefill1Tok"), (2, "m2_EarlyExit"), (4, "m4_EarlyExit"), (8, "m8_EarlyExit"), (16, "m16_EarlyExit")]:
            ef = ee_feats[m]
            if m == 1:
                # 1토큰에서는 abstain 매칭이 거의 0이므로 ent_mean + stopped 사용
                X_tr = np.column_stack([oof_p, ef["ent_mean"][tr], ef["stopped"][tr]])
                X_te = np.column_stack([te_p, ef["ent_mean"][te], ef["stopped"][te]])
            else:
                X_tr = np.column_stack([oof_p, ef["ent_mean"][tr], ef["abstain"][tr], ef["stopped"][tr]])
                X_te = np.column_stack([te_p, ef["ent_mean"][te], ef["abstain"][te], ef["stopped"][te]])
            scores[mk][te] = comb_fn().fit(X_tr, y[tr]).decision_function(X_te)

        # m = 64 (Full Cascade, 기존 C_capF+output_k20과 동일)
        X_tr_64 = np.column_stack([oof_p, full_ent[tr], full_abst[tr]])
        X_te_64 = np.column_stack([te_p, full_ent[te], full_abst[te]])
        scores["m64_FullCascade"][te] = comb_fn().fit(X_tr_64, y[tr]).decision_function(X_te_64)

    return scores


def build_full_context_curve(df, sc, local_j, srv_j, orig_lens, valid_m):
    """오프로딩 비율을 0%..100%까지 촘촘하게 스윕한 무압축 Full_Context Pareto 곡선."""
    tot_tok = float(orig_lens.sum())
    rows = []
    # 0.00부터 1.00까지 1% 단위로 촘촘히 평가해 Iso-Token / Iso-Acc 보간을 정확하게 수행
    for pct in range(0, 101):
        rat = pct / 100.0
        if pct == 0:
            mask = np.zeros(len(df), dtype=bool)
        elif pct == 100:
            mask = np.ones(len(df), dtype=bool)
        else:
            mask = sc >= np.quantile(sc, 1.0 - rat)
        sys_j = np.where(mask, srv_j, local_j)
        rows.append({
            "Offload_Ratio": rat,
            "Routed_N": int(mask.sum()),
            "Server_Tok_Pct": 100.0 * float(orig_lens[mask].sum()) / tot_tok,
            "Sys_JudgeAcc_all": float(sys_j.mean()),
            "Sys_JudgeAcc_valid": float(sys_j[valid_m].mean()),
        })
    return pd.DataFrame(rows)


def interp_iso_metrics(tok_pct, val_acc, full_curve):
    """
    주어진 (tok_pct, val_acc)에 대해:
      1) 동일 토큰(tok_pct)에서 Full_Context의 유효 정확도
      2) 동일 정확도(val_acc)를 달성하는 데 Full_Context가 필요한 최소 서버 토큰(%)과 절감 배수
    """
    x_tok = full_curve["Server_Tok_Pct"].to_numpy()
    y_acc = full_curve["Sys_JudgeAcc_valid"].to_numpy()
    iso_tok_full_acc = float(np.interp(tok_pct, x_tok, y_acc))

    # val_acc 이상을 달성하는 최초 지점 선형 보간
    above = np.where(y_acc >= val_acc)[0]
    if len(above) == 0:
        iso_acc_full_tok = 100.0
    elif above[0] == 0:
        iso_acc_full_tok = 0.0
    else:
        j = above[0]
        x0, x1 = x_tok[j - 1], x_tok[j]
        y0, y1 = y_acc[j - 1], y_acc[j]
        t = (val_acc - y0) / max(y1 - y0, 1e-12)
        iso_acc_full_tok = float(x0 + t * (x1 - x0))
    savings_x = iso_acc_full_tok / max(tok_pct, 1e-6)
    return iso_tok_full_acc, iso_acc_full_tok, savings_x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slm_feat_dir", default="data/features_ext/qwen2.5-3b")
    ap.add_argument("--slm_model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--head_scores", default="data/compression_scores/qwen2.5-3b_head_v3.pt")
    ap.add_argument("--early_exit_pt", default="data/features_ext/qwen2.5-3b/q_early_exit_16.pt")
    ap.add_argument("--server_model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--server_full_dir", default="data/features_ext/qwen2.5-7b")
    ap.add_argument("--judge_model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--slm_judge_json", default="data/features_ext/qwen2.5-3b/judge_labels_llama3.1-8b.json")
    ap.add_argument("--server_full_judge_json", default="data/features_ext/qwen2.5-7b/judge_labels_llama3.1-8b.json")
    ap.add_argument("--k_labels", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--out_dir", default="results/pareto_frontier")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df, hid_full = ra08.load(os.path.join(args.slm_feat_dir, "[!jq]*.pt"), args.slm_judge_json)
    H_full = np.stack([hid_full[s] for s in df.id])
    head_db = torch.load(args.head_scores, weights_only=False)
    ee_db = torch.load(args.early_exit_pt, weights_only=False)
    ee_feats = build_early_exit_features(df, ee_db)

    slm_raw = {}
    for p in sorted(glob.glob(os.path.join(args.slm_feat_dir, "[!jq]*.pt"))):
        slm_raw.update(torch.load(p, weights_only=False))
    srv_full_raw = {}
    for p in sorted(glob.glob(os.path.join(args.server_full_dir, "[!jq]*.pt"))):
        srv_full_raw.update(torch.load(p, weights_only=False))
    srv_full_judge = json.load(open(args.server_full_judge_json))

    valid_m = ~df.evidence_lost.to_numpy()
    y = df.error.to_numpy(dtype=int)
    local_j = df.judge.to_numpy(dtype=float)
    srv_j = np.array([srv_full_judge[s]["judge"] for s in df.id], dtype=float)
    orig_lens = np.array([head_db[s]["context_len"] for s in df.id], dtype=float)
    full_dec_lens = df["out_len"].to_numpy(dtype=float)

    # =========================================================================
    # PART 2-A: Early-Exit 5-seed 라우팅 AUROC / ErrCap@30% (CPU)
    # =========================================================================
    ee_seed_rows = []
    ee_scores_seed0 = None
    for sd in range(5):
        sc_map = compute_early_exit_loto_scores(df, H_full, ee_feats, k=args.k_labels, seed=sd)
        if sd == 0:
            ee_scores_seed0 = sc_map
        for mk, sc in sc_map.items():
            mask = sc >= np.quantile(sc, 0.70)
            ee_seed_rows.append({
                "seed": sd, "Mode": mk,
                "AUROC_all": roc_auc_score(y, sc),
                "AUROC_valid": roc_auc_score(y[valid_m], sc[valid_m]),
                "ErrCap30_all": float(((mask & (y == 1)).sum() / y.sum())),
                "ErrCap30_valid": float((((mask & valid_m) & (y == 1)).sum() / y[valid_m].sum())),
            })
    df_ee_seeds = pd.DataFrame(ee_seed_rows)
    df_ee_agg = df_ee_seeds.groupby("Mode", sort=False)[
        ["AUROC_all", "AUROC_valid", "ErrCap30_all", "ErrCap30_valid"]
    ].agg(["mean", "std"]).round(4)
    df_ee_seeds.to_csv(os.path.join(args.out_dir, "early_exit_5seed_raw.csv"), index=False)
    df_ee_agg.to_csv(os.path.join(args.out_dir, "early_exit_5seed_routing.csv"))
    print("=== [Early-Exit 5-seed Routing AUROC & ErrCap@30% (k=20 LOTO, Llama-8B Judge)] ===")
    print(df_ee_agg.to_string())

    # Full_Context Pareto 곡선 (Cascade & Zero-Decode)
    sc_cas = ee_scores_seed0["m64_FullCascade"]
    sc_zd = ee_scores_seed0["m0_ZeroDecode"]
    fc_cas = build_full_context_curve(df, sc_cas, local_j, srv_j, orig_lens, valid_m)
    fc_zd = build_full_context_curve(df, sc_zd, local_j, srv_j, orig_lens, valid_m)
    fc_cas.to_csv(os.path.join(args.out_dir, "full_context_curve_cascade.csv"), index=False)
    fc_zd.to_csv(os.path.join(args.out_dir, "full_context_curve_zd.csv"), index=False)

    # =========================================================================
    # PART 1 + PART 2-B: 전체 압축 플랜 통합 생성 후 1회 배치 서버 추론 & Judge
    # =========================================================================
    engine = b13.EvalEngine(args, df, head_db, slm_raw, srv_full_raw, srv_full_judge)

    plans_2d = []
    # (1) Cascade 2D grid: offload in {0.15, 0.20, 0.30, 0.40} x keep in {0.20, 0.30, 0.40, 0.50, 1.00}
    for off in [0.15, 0.20, 0.30, 0.40]:
        m_off = sc_cas >= np.quantile(sc_cas, 1.0 - off)
        plans_2d.append({
            "name": f"Cas_off{int(off*100)}_Full", "router": "C_capF+output_k20",
            "mask": m_off, "score_spec": "Full_Context", "ratios": 1.0,
            "budget_desc": f"off={off:.2f},keep=1.00", "offload": off, "keep": 1.0,
        })
        for kr in [0.20, 0.30, 0.40, 0.50]:
            plans_2d.append({
                "name": f"Cas_off{int(off*100)}_k{int(kr*100)}", "router": "C_capF+output_k20",
                "mask": m_off, "score_spec": "midlate:c_topk4", "ratios": kr,
                "budget_desc": f"off={off:.2f},keep={kr:.2f}", "offload": off, "keep": kr,
            })

    # (2) Zero-Decode compressed points: offload in {0.20, 0.30, 0.40} x keep in {0.30, 0.50, 1.00}
    for off in [0.20, 0.30, 0.40]:
        m_off = sc_zd >= np.quantile(sc_zd, 1.0 - off)
        plans_2d.append({
            "name": f"ZD_off{int(off*100)}_Full", "router": "probe_full_k20",
            "mask": m_off, "score_spec": "Full_Context", "ratios": 1.0,
            "budget_desc": f"off={off:.2f},keep=1.00", "offload": off, "keep": 1.0,
        })
        for kr in [0.30, 0.50]:
            plans_2d.append({
                "name": f"ZD_off{int(off*100)}_k{int(kr*100)}", "router": "probe_full_k20",
                "mask": m_off, "score_spec": "midlate:c_topk4", "ratios": kr,
                "budget_desc": f"off={off:.2f},keep={kr:.2f}", "offload": off, "keep": kr,
            })

    # (3) Early-Exit E2E (30% offload, Full_Context & midlate:c_topk4 keep=0.30)
    plans_ee = []
    m_to_limit = {
        "m0_ZeroDecode": 0, "m1_Prefill1Tok": 1, "m2_EarlyExit": 2,
        "m4_EarlyExit": 4, "m8_EarlyExit": 8, "m16_EarlyExit": 16, "m64_FullCascade": 64,
    }
    for mk, sc in ee_scores_seed0.items():
        m_30 = sc >= np.quantile(sc, 0.70)
        plans_ee.append({
            "name": f"EE_{mk}_Full", "router": mk, "mask": m_30,
            "score_spec": "Full_Context", "ratios": 1.0, "budget_desc": "Full", "m_lim": m_to_limit[mk],
        })
        plans_ee.append({
            "name": f"EE_{mk}_topk4_k30", "router": mk, "mask": m_30,
            "score_spec": "midlate:c_topk4", "ratios": 0.30, "budget_desc": "keep=0.30", "m_lim": m_to_limit[mk],
        })

    all_plans = plans_2d + plans_ee
    print(f"\n--- [Running Unified Server Eval & Judge for {len(all_plans)} Pareto Points] ---")
    comp_all = engine.build_compressed_plans(all_plans)
    df_all, _, _ = engine.evaluate_plans(all_plans, comp_all)

    # =========================================================================
    # 결과 정리 1: 2D Server-Token Pareto 표 + Iso-Token/Iso-Acc 이득 계산
    # =========================================================================
    n_2d = len(plans_2d)
    df_2d = df_all.iloc[:n_2d].copy().reset_index(drop=True)
    df_2d["Offload"] = [p["offload"] for p in plans_2d]
    df_2d["Keep"] = [p["keep"] for p in plans_2d]

    iso_full_accs, d_vs_iso, iso_acc_toks, tok_savings = [], [], [], []
    for _, r in df_2d.iterrows():
        fc = fc_cas if r["Router"] == "C_capF+output_k20" else fc_zd
        fa, itok, sav = interp_iso_metrics(r["Server_Tok_Pct"], r["Sys_JudgeAcc_valid"], fc)
        iso_full_accs.append(round(fa, 4))
        d_vs_iso.append(round((r["Sys_JudgeAcc_valid"] - fa) * 100.0, 2))
        iso_acc_toks.append(round(itok, 2))
        tok_savings.append(round(sav, 2))
    df_2d["IsoTok_FullAcc"] = iso_full_accs
    df_2d["dValAcc_pp_vs_IsoFull"] = d_vs_iso
    df_2d["FullTok_ForSameAcc_Pct"] = iso_acc_toks
    df_2d["Token_Savings_x"] = tok_savings
    df_2d.to_csv(os.path.join(args.out_dir, "server_token_pareto_2d.csv"), index=False)

    print("\n=== [Experiment 1] 2D Server-Token Pareto Frontier (midlate:c_topk4 vs Full_Context) ===")
    cols_2d = [
        "Experiment", "Offload", "Keep", "Server_Tok_Pct",
        "Sys_JudgeAcc_all", "Sys_JudgeAcc_valid", "IsoTok_FullAcc",
        "dValAcc_pp_vs_IsoFull", "FullTok_ForSameAcc_Pct", "Token_Savings_x",
        "Acc_dialog", "Acc_multihop", "Acc_singledoc", "Acc_longmem",
    ]
    print(df_2d[cols_2d].to_string(index=False))

    # =========================================================================
    # 결과 정리 2: Early-Exit 로컬 디코딩 지연-정확도 Pareto 표
    # =========================================================================
    df_ee = df_all.iloc[n_2d:].copy().reset_index(drop=True)
    avg_routed_dec, wasted_saved_pct, total_dec_pct = [], [], []
    base_total_dec = float(full_dec_lens.sum())
    for pl in plans_ee:
        mask = pl["mask"]
        mlim = pl["m_lim"]
        # 오프로딩된 30%의 실제 로컬 디코딩 스텝 수 (m=0,1은 추가 decode step 0)
        if mlim == 0:
            routed_dec = np.zeros(mask.sum(), dtype=float)
            routed_extra_steps = np.zeros(mask.sum(), dtype=float)
        elif mlim == 64:
            routed_dec = full_dec_lens[mask]
            routed_extra_steps = np.maximum(0.0, full_dec_lens[mask] - 1.0)
        else:
            routed_dec = np.minimum(mlim, full_dec_lens[mask])
            routed_extra_steps = np.maximum(0.0, routed_dec - 1.0)
        full_routed_dec = full_dec_lens[mask]
        avg_routed_dec.append(round(float(routed_dec.mean()), 2))
        wasted_saved = 100.0 * (1.0 - float(routed_dec.sum()) / max(float(full_routed_dec.sum()), 1.0))
        wasted_saved_pct.append(round(wasted_saved, 1))
        # 전체 1,030건 총 로컬 디코딩 토큰 비율 (로컬 잔류 70%는 전체 디코딩, 오프로딩 30%는 조기 중단)
        tot_dec = float(full_dec_lens[~mask].sum()) + float(routed_dec.sum())
        total_dec_pct.append(round(100.0 * tot_dec / base_total_dec, 1))

    df_ee["m_limit"] = [p["m_lim"] for p in plans_ee]
    df_ee["Avg_Routed_LocalTok"] = avg_routed_dec
    df_ee["Wasted_Decode_Saved_Pct"] = wasted_saved_pct
    df_ee["Total_LocalDec_Pct"] = total_dec_pct
    df_ee.to_csv(os.path.join(args.out_dir, "early_exit_e2e_pareto.csv"), index=False)

    print("\n=== [Experiment 2] Edge Local-Decode Early-Exit Pareto (30% Offload) ===")
    cols_ee = [
        "Experiment", "m_limit", "Avg_Routed_LocalTok", "Wasted_Decode_Saved_Pct",
        "Total_LocalDec_Pct", "Server_Tok_Pct", "Sys_JudgeAcc_all", "Sys_JudgeAcc_valid",
        "Routed_LocalAcc", "Routed_ServerAcc", "Acc_longmem",
    ]
    print(df_ee[cols_ee].to_string(index=False))
    print(f"\n[Done] 모든 Pareto 결과 저장 완료 -> {args.out_dir}/")


if __name__ == "__main__":
    main()
