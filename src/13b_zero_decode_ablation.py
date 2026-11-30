#!/usr/bin/env python3
"""
[Zero-Decode Shared Prefill + Axis A (Iso-Token Dynamic Budget) + Axis B (Head-Selective Compression)]
- Part 0 : probe_full_k20 (Zero-Decode) vs C_capF+output_k20 (Full-Decode Cascade) 기준선 비교
- Part B : late5 / midlate x {c_uniform, c_topk2, c_topk4, c_sharp} 8개 헤드 선별 압축 Ablation
- Part A : 엄격한 Iso-Token(실제 sum(kept_len) 직접 이분 탐색) 동적 예산 배분 + 통제 2종 + Online LOTO 검증
- Part AB: B_Best + A_Best 결합 검증 (probe_full_k20 + C_capF+output_k20 재현성 확인)

기존 데이터/결과 덮어쓰지 않음. 기존 서버 추론 및 Llama-8B Judge SHA-256 캐시 재사용.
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

FIXED_DEPTH_IDX = 6  # L28 on Qwen2.5-3B (depth 7/9)


def compute_loto_routers_v3(df, H_full, k=20, seed=0):
    """
    Zero-leakage k=20 LOTO 분할 (11/12 스크립트와 완전히 동일한 RNG/split 순서 유지).
    반환:
      scores: dict[router_name -> np.ndarray(N)]
      probe_prob: np.ndarray(N) (held-out LOTO p_fail 확률)
      loto_folds: list of dicts (task, tr, te, oof_p) -> Online LOTO 파라미터 동결용
    """
    rng = np.random.default_rng(seed)
    y = df.error.to_numpy(dtype=int)
    groups = df.task.to_numpy(dtype=object)
    tasks = sorted(df.task.unique())
    X_hid = H_full[:, FIXED_DEPTH_IDX]

    scal = {
        c: df[c].to_numpy(dtype=float)
        for c in ["out_mean_ent", "out_abstain"]
    }

    probe_fn = lambda C=0.01: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    comb_fn = lambda C=1.0: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))

    scores = {
        "probe_full_k20": np.zeros(len(df), dtype=np.float64),
        "C_capF+output_k20": np.zeros(len(df), dtype=np.float64),
    }
    probe_prob = np.zeros(len(df), dtype=np.float64)
    loto_folds = []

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
        probe_prob[te] = te_p
        scores["probe_full_k20"][te] = clf_p.decision_function(X_hid[te])

        X_tr_c = np.column_stack([oof_p, scal["out_mean_ent"][tr], scal["out_abstain"][tr]])
        X_te_c = np.column_stack([te_p, scal["out_mean_ent"][te], scal["out_abstain"][te]])
        clf_c = comb_fn().fit(X_tr_c, y[tr])
        scores["C_capF+output_k20"][te] = clf_c.decision_function(X_te_c)

        loto_folds.append({"task": t, "tr": tr, "te": te, "oof_p": oof_p})

    return scores, probe_prob, loto_folds


def fast_kept_len(crec, score_1d, keep_ratio, granularity="turn", pool_mode="max"):
    """
    실제 compress_sample과 완전히 동일한 kept_len(토큰 수)만 디코딩 없이 고속 계산 (이분 탐색용).
    """
    turn_spans = crec["turn_spans"]
    if granularity == "turn" and crec["task_type"] == "multi_turn":
        doc_idx = [i for i, sp in enumerate(turn_spans) if sp["role"] in c03.DOC_ROLES]
        if not doc_idx:
            if len(turn_spans) <= 1:
                return len(score_1d)
            target_budget = max(1, int(len(score_1d) * keep_ratio))
            turn_scores = []
            for idx, sp in enumerate(turn_spans):
                seg = score_1d[sp["start"]:sp["end"]]
                val = 0.0 if len(seg) == 0 else (seg.max().item() if pool_mode == "max" else seg.mean().item())
                turn_scores.append((idx, val, sp["end"] - sp["start"]))
            turn_scores.sort(key=lambda x: x[1], reverse=True)
            used = 0
            selected = 0
            for _, _, t_len in turn_scores:
                if used + t_len <= target_budget or selected == 0:
                    selected += 1
                    used += t_len
                if used >= target_budget:
                    break
            return used
        else:
            used_doc = 0
            for i in doc_idx:
                sp = turn_spans[i]
                s, h, e = sp["start"], sp["header_end"], sp["end"]
                body_len = e - h
                k = max(1, int(body_len * keep_ratio)) if body_len > 0 else 0
                used_doc += (h - s) + min(k, body_len)
            dlg = [i for i in range(len(turn_spans)) if i not in doc_idx]
            dlg_tokens = sum(turn_spans[i]["end"] - turn_spans[i]["start"] for i in dlg)
            budget = max(1, int(dlg_tokens * keep_ratio))
            scored = []
            for i in dlg:
                sp = turn_spans[i]
                seg = score_1d[sp["start"]:sp["end"]]
                val = 0.0 if len(seg) == 0 else (seg.max().item() if pool_mode == "max" else seg.mean().item())
                scored.append((i, val, sp["end"] - sp["start"]))
            scored.sort(key=lambda x: x[1], reverse=True)
            dlg_used = 0
            for _, _, t_len in scored:
                if dlg_used + t_len <= budget:
                    dlg_used += t_len
                if dlg_used >= budget:
                    break
            return used_doc + dlg_used
    else:
        n = len(crec["context_ids"])
        return min(n, max(1, int(n * keep_ratio)))


def bisection_iso_token_delta(crecs, scores_1d, z_tilde, target_total_tokens, base_r=0.30, eta=0.15, r_min=0.15, r_max=0.65):
    """
    실제 sum(kept_len(r(x))) == target_total_tokens가 되도록 delta를 이분 탐색한다.
    """
    def eval_sum(delta):
        rs = np.clip(base_r + eta * z_tilde + delta, r_min, r_max)
        return sum(fast_kept_len(crec, sc, float(r)) for crec, sc, r in zip(crecs, scores_1d, rs))

    lo, hi = -0.60, 0.60
    best_delta = 0.0
    best_err = abs(eval_sum(0.0) - target_total_tokens)
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        s = eval_sum(mid)
        err = abs(s - target_total_tokens)
        if err < best_err:
            best_err = err
            best_delta = mid
        if s < target_total_tokens:
            lo = mid
        else:
            hi = mid
    rs_best = np.clip(base_r + eta * z_tilde + best_delta, r_min, r_max)
    return best_delta, rs_best, eval_sum(best_delta)


class EvalEngine:
    def __init__(self, args, df, head_db, slm_raw, srv_full_raw, srv_full_judge):
        self.args = args
        self.df = df
        self.head_db = head_db
        self.slm_raw = slm_raw
        self.srv_full_raw = srv_full_raw
        self.srv_full_judge = srv_full_judge
        self.valid_m = ~df.evidence_lost.to_numpy()
        self.local_j = df.judge.to_numpy(dtype=float)
        self.local_f1 = np.array([slm_raw[s]["local_f1"] for s in df.id], dtype=float)
        self.orig_lens = np.array([head_db[s]["context_len"] for s in df.id], dtype=float)
        self.total_orig_tokens = float(self.orig_lens.sum())

        self.slm_tok = AutoTokenizer.from_pretrained(args.slm_model)
        srv_tag = args.server_model.split("/")[-1]
        j_tag = args.judge_model.split("/")[-1]
        self.srv_cache_path = f"data/api_cache/e2e_server_{srv_tag}.jsonl"
        self.jcache_path = f"data/api_cache/e2e_judge_{j_tag}.jsonl"
        self.srv_cache = e11.load_jsonl_cache(self.srv_cache_path)
        self.jcache = e11.load_jsonl_cache(self.jcache_path)

    def make_srv_key(self, ctx, query):
        prompt = f"Context:\n{ctx}\n\n{query}"
        return hashlib.sha256(f"local::{self.args.server_model}::{prompt}".encode("utf-8")).hexdigest()

    def make_jkey(self, sid, resp):
        return hashlib.sha256(f"{self.args.judge_model}::{sid}::{resp}".encode("utf-8")).hexdigest()

    def get_score_1d(self, sid, score_spec):
        band, sname = score_spec.split(":")
        return c03.minmax_norm(self.head_db[sid][band][sname].float())

    def build_compressed_plans(self, plans):
        """
        plans: list of dict {
          'name': str, 'router': str, 'mask': bool[N],
          'score_spec': str or None ('Full_Context'),
          'ratios': dict[idx -> float] or float
        }
        Returns:
          plan_comp: dict[plan_name -> dict[idx -> (ckey, kept_len)]]
        And runs server gen + judge on all uncached unique prompts.
        """
        plan_comp = {}
        server_jobs = []
        for pl in plans:
            pname = pl["name"]
            if pl["score_spec"] in (None, "Full_Context"):
                plan_comp[pname] = None
                continue
            r_idx = np.where(pl["mask"])[0]
            ratios = pl["ratios"]
            cmap = {}
            for idx in r_idx:
                sid = self.df.iloc[idx]["id"]
                crec = self.head_db[sid]
                sc1d = self.get_score_1d(sid, pl["score_spec"])
                kr = float(ratios[idx]) if isinstance(ratios, dict) else float(ratios)
                txt, kept_len = e11.compress_sample(crec, sc1d, kr, self.slm_tok)
                # sanity: fast_kept_len 일치 확인
                ckey = self.make_srv_key(txt, crec["query_text"])
                cmap[idx] = (ckey, kept_len)
                server_jobs.append((ckey, txt, crec["query_text"]))
            plan_comp[pname] = cmap

        e11.generate_server_responses(
            self.args.server_model, server_jobs, self.srv_cache, self.srv_cache_path,
            batch_size=self.args.batch_size, max_new_tokens=64
        )

        # Judge uncached responses
        all_pairs = set()
        for pl in plans:
            cmap = plan_comp[pl["name"]]
            if cmap is None:
                continue
            for idx, (ckey, _) in cmap.items():
                sid = self.df.iloc[idx]["id"]
                all_pairs.add((sid, self.srv_cache[ckey]))

        judge_jobs = []
        for sid, resp in sorted(all_pairs):
            jkey = self.make_jkey(sid, resp)
            raw_r = self.slm_raw[sid]
            judge_jobs.append((jkey, {
                "id": sid, "dataset": raw_r["dataset"], "subtype": raw_r["subtype"],
                "query": raw_r["query"], "answers": raw_r["answers"], "local_pred": resp,
            }))
        e11.judge_responses(self.args.judge_model, judge_jobs, self.jcache, self.jcache_path)
        return plan_comp

    def evaluate_plans(self, plans, plan_comp):
        sum_rows = []
        fam_rows = []
        routed_preds = {}  # plan_name -> np.array(N_routed) of 0/1 judge

        for pl in plans:
            pname = pl["name"]
            rname = pl["router"]
            mask = pl["mask"]
            r_idx = np.where(mask)[0]
            sys_j = self.local_j.copy()
            sys_f1 = self.local_f1.copy()
            kept_lens = []

            if pl["score_spec"] is None:
                # Local_SLM_Only
                pass
            elif pl["score_spec"] == "Full_Context":
                for idx in r_idx:
                    sid = self.df.iloc[idx]["id"]
                    sys_j[idx] = self.srv_full_judge[sid]["judge"]
                    sys_f1[idx] = self.srv_full_raw[sid]["local_f1"]
                    kept_lens.append(self.orig_lens[idx])
            else:
                cmap = plan_comp[pname]
                for idx in r_idx:
                    sid = self.df.iloc[idx]["id"]
                    ckey, kl = cmap[idx]
                    resp = self.srv_cache[ckey]
                    jkey = self.make_jkey(sid, resp)
                    sys_j[idx] = self.jcache[jkey]["judge"]
                    sys_f1[idx] = compute_token_f1(resp, self.slm_raw[sid]["answers"])
                    kept_lens.append(kl)

            routed_n = len(r_idx)
            sum_kept = float(np.sum(kept_lens)) if routed_n else 0.0
            sum_orig_r = float(self.orig_lens[mask].sum()) if routed_n else 0.0
            routed_preds[pname] = sys_j[mask].copy()

            row = {
                "Experiment": pname,
                "Router": rname,
                "Score": pl["score_spec"] or "None",
                "Budget": pl.get("budget_desc", "0.30"),
                "Routed_N": routed_n,
                "Sum_KeptTok": int(round(sum_kept)),
                "Eff_KeepRatio": round(sum_kept / sum_orig_r, 4) if sum_orig_r > 0 else 0.0,
                "Server_Tok_Pct": round(100.0 * sum_kept / self.total_orig_tokens, 3),
                "Sys_JudgeAcc_all": round(float(sys_j.mean()), 4),
                "Sys_JudgeAcc_valid": round(float(sys_j[self.valid_m].mean()), 4),
                "Sys_F1_valid": round(float(sys_f1[self.valid_m].mean()), 4),
                "Routed_LocalAcc": round(float(self.local_j[mask].mean()), 4) if routed_n else np.nan,
                "Routed_ServerAcc": round(float(sys_j[mask].mean()), 4) if routed_n else np.nan,
                "Routed_ServerAcc_valid": round(float(sys_j[mask & self.valid_m].mean()), 4) if routed_n else np.nan,
                "Routed_Correct_N": int(sys_j[mask].sum()) if routed_n else 0,
            }
            for fam in ["dialog", "multihop", "singledoc", "longmem"]:
                fm = (self.df.family.to_numpy() == fam) & self.valid_m
                row[f"Acc_{fam}"] = round(float(sys_j[fm].mean()), 4)
                fam_rows.append({
                    "Experiment": pname, "Router": rname, "Family": fam,
                    "Sys_JudgeAcc": round(float(sys_j[fm].mean()), 4),
                    "Routed_ServerAcc": round(float(sys_j[fm & mask].mean()), 4) if (fm & mask).sum() else np.nan,
                    "Routed_N": int((fm & mask).sum()),
                })
            sum_rows.append(row)

        return pd.DataFrame(sum_rows), pd.DataFrame(fam_rows), routed_preds


def build_iso_token_plan(name, router_name, mask, score_spec, z_routed, engine, base_sum_tokens, eta=0.15, budget_desc=None):
    r_idx = np.where(mask)[0]
    crecs = [engine.head_db[engine.df.iloc[i]["id"]] for i in r_idx]
    scs = [engine.get_score_1d(engine.df.iloc[i]["id"], score_spec) for i in r_idx]
    z_tilde = (z_routed - np.mean(z_routed)) / (np.std(z_routed) + 1e-8)
    delta, rs, achieved = bisection_iso_token_delta(crecs, scs, z_tilde, base_sum_tokens, base_r=0.30, eta=eta)
    rel_err = 100.0 * (achieved - base_sum_tokens) / base_sum_tokens
    print(f"  [IsoToken] {name:24s} | eta={eta:.2f} | delta={delta:+.4f} | "
          f"r=[{rs.min():.3f}, med={np.median(rs):.3f}, {rs.max():.3f}] | "
          f"sum_tok={achieved} vs base={base_sum_tokens} ({rel_err:+.3f}%)")
    assert abs(rel_err) <= 0.5, f"Iso-Token tolerance exceeded for {name}: {rel_err:.3f}%"
    ratios = {int(idx): float(r) for idx, r in zip(r_idx, rs)}
    return {
        "name": name, "router": router_name, "mask": mask,
        "score_spec": score_spec, "ratios": ratios,
        "budget_desc": budget_desc or f"iso(eta={eta})",
    }


def build_online_loto_plan(name, router_name, mask, score_spec, z_all, loto_folds, engine, eta=0.15, use_oof_p=False):
    """
    Zero-leakage Online LOTO 동적 예산 배분:
    각 held-out 과제 t에 대해, 학습 과제 12개 x k=20 (240건) 내부의 OOF 상위 30% 오프로딩 셋에서만
    (mu_z, sigma_z, delta)를 동결해 held-out 과제의 오프로딩 샘플에 적용한다.
    """
    r_idx_set = set(np.where(mask)[0].tolist())
    ratios = {}
    fold_deltas = []
    for f in loto_folds:
        tr = f["tr"]
        te = f["te"]
        oof_p = f["oof_p"]
        # 학습 셋 내부 상위 30% 오프로딩 구간에서만 정규화 및 delta 동결
        tau_tr = float(np.quantile(oof_p, 1.0 - engine.args.server_ratio))
        sel = oof_p >= tau_tr
        tr_r = tr[sel]
        z_tr = oof_p[sel] if use_oof_p else z_all[tr_r]
        mu, sd = float(np.mean(z_tr)), float(np.std(z_tr)) + 1e-8
        z_tr_tilde = (z_tr - mu) / sd

        crecs_tr = [engine.head_db[engine.df.iloc[i]["id"]] for i in tr_r]
        scs_tr = [engine.get_score_1d(engine.df.iloc[i]["id"], score_spec) for i in tr_r]
        base_tr_tok = sum(fast_kept_len(c, s, 0.30) for c, s in zip(crecs_tr, scs_tr))
        delta_tr, _, _ = bisection_iso_token_delta(crecs_tr, scs_tr, z_tr_tilde, base_tr_tok, base_r=0.30, eta=eta)
        fold_deltas.append(delta_tr)

        for idx in te:
            if int(idx) in r_idx_set:
                zt = (z_all[idx] - mu) / sd
                ratios[int(idx)] = float(np.clip(0.30 + eta * zt + delta_tr, 0.15, 0.65))

    print(f"  [Online LOTO] {name:21s} | mean_fold_delta={np.mean(fold_deltas):+.4f} (std={np.std(fold_deltas):.4f})")
    return {
        "name": name, "router": router_name, "mask": mask,
        "score_spec": score_spec, "ratios": ratios,
        "budget_desc": f"online_loto(eta={eta})",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slm_feat_dir", default="data/features_ext/qwen2.5-3b")
    ap.add_argument("--slm_model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--head_scores", default="data/compression_scores/qwen2.5-3b_head_v3.pt")
    ap.add_argument("--server_model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--server_full_dir", default="data/features_ext/qwen2.5-7b")
    ap.add_argument("--judge_model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--slm_judge_json", default="data/features_ext/qwen2.5-3b/judge_labels_llama3.1-8b.json")
    ap.add_argument("--server_full_judge_json", default="data/features_ext/qwen2.5-7b/judge_labels_llama3.1-8b.json")
    ap.add_argument("--k_labels", type=int, default=20)
    ap.add_argument("--server_ratio", type=float, default=0.30)
    ap.add_argument("--keep_ratio", type=float, default=0.30)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--out_dir", default="results/zero_decode_ablation")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1) 데이터 로드
    df, hid_full = ra08.load(os.path.join(args.slm_feat_dir, "[!jq]*.pt"), args.slm_judge_json)
    H_full = np.stack([hid_full[s] for s in df.id])
    head_db = torch.load(args.head_scores, weights_only=False)

    slm_raw = {}
    for p in sorted(glob.glob(os.path.join(args.slm_feat_dir, "[!jq]*.pt"))):
        slm_raw.update(torch.load(p, weights_only=False))
    srv_full_raw = {}
    for p in sorted(glob.glob(os.path.join(args.server_full_dir, "[!jq]*.pt"))):
        srv_full_raw.update(torch.load(p, weights_only=False))
    srv_full_judge = json.load(open(args.server_full_judge_json))

    # 2) k=20 LOTO 라우터 계산 (seed=0 배포, 5-seed 확인)
    valid_m = ~df.evidence_lost.to_numpy()
    y = df.error.to_numpy(dtype=int)
    routers, probe_prob, loto_folds = compute_loto_routers_v3(df, H_full, k=args.k_labels, seed=0)

    masks = {}
    r_info = []
    for rname, sc in routers.items():
        tau = float(np.quantile(sc, 1.0 - args.server_ratio))
        m = sc >= tau
        masks[rname] = m
        r_info.append({
            "Router": rname,
            "AUROC_all": round(roc_auc_score(y, sc), 4),
            "AUROC_valid": round(roc_auc_score(y[valid_m], sc[valid_m]), 4),
            "Routed_N": int(m.sum()),
            "ErrCap30_all": round(float(((m & (y == 1)).sum() / y.sum())), 4),
            "ErrCap30_valid": round(float((((m & valid_m) & (y == 1)).sum() / y[valid_m].sum())), 4),
            "LocalResidAcc_valid": round(float(1.0 - y[(~m) & valid_m].mean()), 4),
        })
    df_rinfo = pd.DataFrame(r_info)
    print("=== [Router Summary: seed=0, k=20 LOTO, Llama-8B Judge] ===")
    print(df_rinfo.to_string(index=False))
    df_rinfo.to_csv(os.path.join(args.out_dir, "router_summary.csv"), index=False)

    engine = EvalEngine(args, df, head_db, slm_raw, srv_full_raw, srv_full_judge)

    # fast_kept_len 무결성 검증 (샘플 20건)
    for sid in df.id.iloc[:20]:
        crec = head_db[sid]
        sc1d = engine.get_score_1d(sid, "late5:c_uniform")
        _, kl_real = e11.compress_sample(crec, sc1d, 0.30, engine.slm_tok)
        kl_fast = fast_kept_len(crec, sc1d, 0.30)
        assert kl_real == kl_fast, f"fast_kept_len mismatch on {sid}: {kl_fast} vs {kl_real}"
    print("[Sanity] fast_kept_len == compress_sample.kept_len (20/20 exact match)")

    m_zd = masks["probe_full_k20"]
    m_cas = masks["C_capF+output_k20"]
    r_zd = np.where(m_zd)[0]

    # =========================================================================
    # PART 0 + PART B: 기준선 + 축 B (8개 헤드 선별 압축)
    # =========================================================================
    plans_0b = [
        {"name": "Ref_Local_Only", "router": "Local_SLM_Only", "mask": np.zeros(len(df), dtype=bool), "score_spec": None, "ratios": 0.0, "budget_desc": "0.00"},
        {"name": "Ref_Server_100%", "router": "Server_Only_100%", "mask": np.ones(len(df), dtype=bool), "score_spec": "Full_Context", "ratios": 1.0, "budget_desc": "1.00"},
        # Part 0: Zero-Decode vs Cascade
        {"name": "P0_ZD_Full", "router": "probe_full_k20", "mask": m_zd, "score_spec": "Full_Context", "ratios": 1.0, "budget_desc": "Full"},
        {"name": "P0_Cascade_Full", "router": "C_capF+output_k20", "mask": m_cas, "score_spec": "Full_Context", "ratios": 1.0, "budget_desc": "Full"},
        {"name": "P0_Cascade_late5_uniform", "router": "C_capF+output_k20", "mask": m_cas, "score_spec": "late5:c_uniform", "ratios": 0.30, "budget_desc": "Fixed_0.30"},
    ]
    # Part B: 2 bands x 4 head methods on probe_full_k20
    b_names = []
    for band in ["late5", "midlate"]:
        for mth in ["c_uniform", "c_topk2", "c_topk4", "c_sharp"]:
            ename = f"B_{band}_{mth}"
            b_names.append(ename)
            plans_0b.append({
                "name": ename, "router": "probe_full_k20", "mask": m_zd,
                "score_spec": f"{band}:{mth}", "ratios": 0.30, "budget_desc": "Fixed_0.30",
            })

    print("\n--- [Running Part 0 & Part B] ---")
    comp_0b = engine.build_compressed_plans(plans_0b)
    df_0b, fam_0b, preds_0b = engine.evaluate_plans(plans_0b, comp_0b)

    # Part 0 테이블 저장 및 출력
    p0_names = ["Ref_Local_Only", "Ref_Server_100%", "P0_ZD_Full", "B_late5_c_uniform", "P0_Cascade_Full", "P0_Cascade_late5_uniform"]
    df_p0 = df_0b[df_0b.Experiment.isin(p0_names)].set_index("Experiment").loc[p0_names].reset_index()
    df_p0.to_csv(os.path.join(args.out_dir, "part0_zd_vs_cascade.csv"), index=False)
    print("\n=== [Part 0] Zero-Decode (probe_full_k20) vs Cascade (C_capF+output_k20) ===")
    print(df_p0.to_string(index=False))

    # Part B 테이블 + win/loss vs B_late5_c_uniform
    df_pb = df_0b[df_0b.Experiment.isin(b_names)].copy().reset_index(drop=True)
    base_b = preds_0b["B_late5_c_uniform"]
    wins, losses, d_pp = [], [], []
    for en in df_pb.Experiment:
        p = preds_0b[en]
        wins.append(int(((p == 1) & (base_b == 0)).sum()))
        losses.append(int(((p == 0) & (base_b == 1)).sum()))
        d_pp.append(round(float((p.mean() - base_b.mean()) * 100.0), 2))
    df_pb["dRouted_pp_vs_base"] = d_pp
    df_pb["Win_vs_base"] = wins
    df_pb["Loss_vs_base"] = losses
    df_pb.to_csv(os.path.join(args.out_dir, "partB_head_ablation.csv"), index=False)
    print("\n=== [Part B] Axis B: Head-Selective Compression (probe_full_k20, keep_ratio=0.30) ===")
    print(df_pb.to_string(index=False))

    # Part B 1위 선정
    b_best_row = df_pb.sort_values(
        by=["Routed_ServerAcc", "Sys_JudgeAcc_valid", "Sys_F1_valid"], ascending=False
    ).iloc[0]
    b_best_name = b_best_row["Experiment"]
    b_best_spec = b_best_row["Score"]
    print(f"\n[Part B Winner] {b_best_name} ({b_best_spec}) | RoutedAcc={b_best_row['Routed_ServerAcc']:.4f} | ValidAcc={b_best_row['Sys_JudgeAcc_valid']:.4f}")

    # =========================================================================
    # PART A: 엄격한 Iso-Token 동적 예산 배분 (late5:c_uniform 위에서)
    # =========================================================================
    print("\n--- [Running Part A: Strict Iso-Token Dynamic Budget] ---")
    disp_ent_all = np.array([head_db[s]["attn_stats"]["late5"]["disp_entropy"] for s in df.id], dtype=np.float64)
    disp_tail_all = np.array([head_db[s]["attn_stats"]["late5"]["disp_tail_mass"] for s in df.id], dtype=np.float64)
    p_fail_all = probe_prob.astype(np.float64)
    log_len_all = np.log(np.maximum(engine.orig_lens, 1.0))

    # A3_Combined는 routed 구간 표준화 합 (그리고 online LOTO용 전체 z도 표준화 기준 통일)
    def std_vec(v):
        return (v - np.mean(v)) / (np.std(v) + 1e-8)

    z_a3_routed = std_vec(disp_ent_all[m_zd]) + std_vec(p_fail_all[m_zd])
    rng_shuf = np.random.default_rng(42)
    z_shuf_routed = rng_shuf.permutation(z_a3_routed)

    # Fixed 0.30 실제 전송 토큰 합계 (late5:c_uniform on probe_full_k20)
    base_sum_tok_a = int(df_0b.loc[df_0b.Experiment == "B_late5_c_uniform", "Sum_KeptTok"].iloc[0])
    print(f"[Part A Target] Fixed_0.30 (late5:c_uniform) Sum_KeptTok = {base_sum_tok_a}")

    plans_a = [
        build_iso_token_plan("A1_Dispersion", "probe_full_k20", m_zd, "late5:c_uniform", disp_ent_all[m_zd], engine, base_sum_tok_a, eta=0.15),
        build_iso_token_plan("A1_TailMass", "probe_full_k20", m_zd, "late5:c_uniform", disp_tail_all[m_zd], engine, base_sum_tok_a, eta=0.15),
        build_iso_token_plan("A2_ProbeFail", "probe_full_k20", m_zd, "late5:c_uniform", p_fail_all[m_zd], engine, base_sum_tok_a, eta=0.15),
        build_iso_token_plan("A3_Combined", "probe_full_k20", m_zd, "late5:c_uniform", z_a3_routed, engine, base_sum_tok_a, eta=0.15),
        build_iso_token_plan("A3_Combined_eta010", "probe_full_k20", m_zd, "late5:c_uniform", z_a3_routed, engine, base_sum_tok_a, eta=0.10),
        build_iso_token_plan("A_Ctrl_Shuf", "probe_full_k20", m_zd, "late5:c_uniform", z_shuf_routed, engine, base_sum_tok_a, eta=0.15),
        build_iso_token_plan("A_Ctrl_Len", "probe_full_k20", m_zd, "late5:c_uniform", log_len_all[m_zd], engine, base_sum_tok_a, eta=0.15),
    ]

    comp_a = engine.build_compressed_plans(plans_a)
    df_a, fam_a, preds_a = engine.evaluate_plans(plans_a, comp_a)

    # Part A 승자 선정 (A1_Dispersion, A1_TailMass, A2_ProbeFail, A3_Combined, A3_Combined_eta010 중)
    a_cands = ["A1_Dispersion", "A1_TailMass", "A2_ProbeFail", "A3_Combined", "A3_Combined_eta010"]
    df_a_cands = df_a[df_a.Experiment.isin(a_cands)].sort_values(
        by=["Routed_ServerAcc", "Sys_JudgeAcc_valid", "Sys_F1_valid"], ascending=False
    )
    a_best_row = df_a_cands.iloc[0]
    a_best_name = a_best_row["Experiment"]
    a_best_eta = 0.10 if "eta010" in a_best_name else 0.15
    print(f"\n[Part A Winner] {a_best_name} | ServerTok={a_best_row['Server_Tok_Pct']:.3f}% | "
          f"RoutedAcc={a_best_row['Routed_ServerAcc']:.4f} | ValidAcc={a_best_row['Sys_JudgeAcc_valid']:.4f}")

    # 승자 신호를 전체 배열 z_all로 매핑 (Online LOTO + Part AB용)
    def get_z_for_signal(sig_name, mask_for_std=None):
        if sig_name == "A1_Dispersion":
            return disp_ent_all.copy()
        if sig_name == "A1_TailMass":
            return disp_tail_all.copy()
        if sig_name == "A2_ProbeFail":
            return p_fail_all.copy()
        # A3_Combined: fold 내부 표준화를 정확히 하려면 online에서 별도 처리, offline은 mask 기준 표준화 합
        if mask_for_std is not None:
            out = np.zeros(len(df), dtype=np.float64)
            out[mask_for_std] = std_vec(disp_ent_all[mask_for_std]) + std_vec(p_fail_all[mask_for_std])
            return out
        return std_vec(disp_ent_all) + std_vec(p_fail_all)

    # Online Zero-Leakage LOTO (승자 신호로 fold 내부에서만 mu/sd/delta 동결)
    print("\n--- [Running A_Online_LOTO & Part AB (AB_Best)] ---")
    if a_best_name.startswith("A3_Combined"):
        # fold-local standardization of disp_entropy and oof_p inside each training fold!
        r_idx_set = set(np.where(m_zd)[0].tolist())
        ratios_online = {}
        fold_deltas = []
        for f in loto_folds:
            tr, te, oof_p = f["tr"], f["te"], f["oof_p"]
            tau_tr = float(np.quantile(oof_p, 1.0 - args.server_ratio))
            tr_r = tr[oof_p >= tau_tr]
            d_tr = disp_ent_all[tr_r]
            p_tr = oof_p[oof_p >= tau_tr]
            mu_d, sd_d = float(np.mean(d_tr)), float(np.std(d_tr)) + 1e-8
            mu_p, sd_p = float(np.mean(p_tr)), float(np.std(p_tr)) + 1e-8
            z_tr = (d_tr - mu_d) / sd_d + (p_tr - mu_p) / sd_p
            mu_z, sd_z = float(np.mean(z_tr)), float(np.std(z_tr)) + 1e-8
            z_tr_tilde = (z_tr - mu_z) / sd_z
            crecs_tr = [head_db[df.iloc[i]["id"]] for i in tr_r]
            scs_tr = [engine.get_score_1d(df.iloc[i]["id"], "late5:c_uniform") for i in tr_r]
            base_tr_tok = sum(fast_kept_len(c, s, 0.30) for c, s in zip(crecs_tr, scs_tr))
            delta_tr, _, _ = bisection_iso_token_delta(crecs_tr, scs_tr, z_tr_tilde, base_tr_tok, base_r=0.30, eta=a_best_eta)
            fold_deltas.append(delta_tr)
            for idx in te:
                if int(idx) in r_idx_set:
                    z_te = (disp_ent_all[idx] - mu_d) / sd_d + (p_fail_all[idx] - mu_p) / sd_p
                    zt = (z_te - mu_z) / sd_z
                    ratios_online[int(idx)] = float(np.clip(0.30 + a_best_eta * zt + delta_tr, 0.15, 0.65))
        print(f"  [Online LOTO] A_Online_LOTO ({a_best_name}) | mean_fold_delta={np.mean(fold_deltas):+.4f}")
        plan_online = {
            "name": "A_Online_LOTO", "router": "probe_full_k20", "mask": m_zd,
            "score_spec": "late5:c_uniform", "ratios": ratios_online,
            "budget_desc": f"online_loto({a_best_name})",
        }
    else:
        z_online_src = get_z_for_signal(a_best_name)
        plan_online = build_online_loto_plan(
            "A_Online_LOTO", "probe_full_k20", m_zd, "late5:c_uniform",
            z_online_src, loto_folds, engine, eta=a_best_eta,
            use_oof_p=(a_best_name == "A2_ProbeFail"),
        )

    # Part AB: B_Best + A_Best on probe_full_k20 AND C_capF+output_k20
    base_sum_tok_b_zd = int(df_0b.loc[df_0b.Experiment == b_best_name, "Sum_KeptTok"].iloc[0])
    z_ab_zd = get_z_for_signal(a_best_name, mask_for_std=m_zd)[m_zd]
    plan_ab_zd = build_iso_token_plan(
        "AB_Best_ZD", "probe_full_k20", m_zd, b_best_spec, z_ab_zd, engine,
        base_sum_tok_b_zd, eta=a_best_eta, budget_desc=f"{b_best_spec}+{a_best_name}"
    )

    # Cascade 상한 재현성: B_Best(Fixed 0.3) + AB_Best on C_capF+output_k20
    r_cas = np.where(m_cas)[0]
    base_sum_tok_b_cas = sum(
        fast_kept_len(head_db[df.iloc[i]["id"]], engine.get_score_1d(df.iloc[i]["id"], b_best_spec), 0.30)
        for i in r_cas
    )
    plan_b_cas = {
        "name": "Cascade_B_Best_Fixed030", "router": "C_capF+output_k20", "mask": m_cas,
        "score_spec": b_best_spec, "ratios": 0.30, "budget_desc": "Fixed_0.30",
    }
    z_ab_cas = get_z_for_signal(a_best_name, mask_for_std=m_cas)[m_cas]
    plan_ab_cas = build_iso_token_plan(
        "AB_Best_Cascade", "C_capF+output_k20", m_cas, b_best_spec, z_ab_cas, engine,
        base_sum_tok_b_cas, eta=a_best_eta, budget_desc=f"{b_best_spec}+{a_best_name}"
    )

    plans_ab = [plan_online, plan_ab_zd, plan_b_cas, plan_ab_cas]
    comp_ab = engine.build_compressed_plans(plans_ab)
    df_ab, fam_ab, preds_ab = engine.evaluate_plans(plans_ab, comp_ab)

    # Part A + AB 통합 테이블 (Fixed_0.3 기준선 포함)
    fixed_row = df_0b[df_0b.Experiment == "B_late5_c_uniform"].copy()
    fixed_row["Experiment"] = "Fixed_0.30"
    df_a_full = pd.concat([fixed_row, df_a, df_ab], ignore_index=True)

    # probe_full_k20 행들에 대해 Fixed_0.30 대비 승/패 건수 추가
    all_preds_zd = {"Fixed_0.30": base_b, **preds_a, "A_Online_LOTO": preds_ab["A_Online_LOTO"], "AB_Best_ZD": preds_ab["AB_Best_ZD"]}
    w_a, l_a, d_a = [], [], []
    for _, rr in df_a_full.iterrows():
        en = rr["Experiment"]
        if en in all_preds_zd:
            p = all_preds_zd[en]
            w_a.append(int(((p == 1) & (base_b == 0)).sum()))
            l_a.append(int(((p == 0) & (base_b == 1)).sum()))
            d_a.append(round(float((p.mean() - base_b.mean()) * 100.0), 2))
        else:
            w_a.append(np.nan)
            l_a.append(np.nan)
            d_a.append(np.nan)
    df_a_full["dRouted_pp_vs_Fixed"] = d_a
    df_a_full["Win_vs_Fixed"] = w_a
    df_a_full["Loss_vs_Fixed"] = l_a

    df_a_full.to_csv(os.path.join(args.out_dir, "partA_and_AB_summary.csv"), index=False)
    df_all = pd.concat([df_0b, df_a, df_ab], ignore_index=True)
    df_all.to_csv(os.path.join(args.out_dir, "all_experiments_summary.csv"), index=False)
    pd.concat([fam_0b, fam_a, fam_ab], ignore_index=True).to_csv(
        os.path.join(args.out_dir, "all_family_breakdown.csv"), index=False
    )

    print("\n=== [Part A + AB] Iso-Token Dynamic Budget & Combined Results ===")
    cols_show = [
        "Experiment", "Router", "Score", "Sum_KeptTok", "Server_Tok_Pct",
        "Sys_JudgeAcc_all", "Sys_JudgeAcc_valid", "Sys_F1_valid",
        "Routed_ServerAcc", "dRouted_pp_vs_Fixed", "Win_vs_Fixed", "Loss_vs_Fixed",
        "Acc_dialog", "Acc_multihop", "Acc_singledoc", "Acc_longmem"
    ]
    print(df_a_full[cols_show].to_string(index=False))
    print(f"\n[Done] 모든 결과 저장 완료 -> {args.out_dir}/")


if __name__ == "__main__":
    main()
