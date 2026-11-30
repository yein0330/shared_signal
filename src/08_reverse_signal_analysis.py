#!/usr/bin/env python3
"""
[Analysis-4] 오답 역분석: 과제·응답별로 어떤 신호가 로컬 SLM 오답을 가르는지, 과제 간 일반화되는 규칙이 있는지 확인
  1) 과제/응답 유형별 오답률
  2) 전 피처 × 과제별 AUROC (error=1), 방향 일관성
  3) 상위 피처의 bootstrap CI 및 길이 교란(confound) 점검
  4) Leave-One-Task-Out(LOTO): 단일 피처 규칙 / 로지스틱(스칼라) / hidden-state probe 일반화
"""
import argparse
import glob
import json
import os
import re
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
MIN_CLASS = 8
ABST = re.compile(r"(does not|doesn't|not) (provide|mention|specif|state|contain|include)|not (specified|mentioned|provided|clear)"
                  r"|no information|cannot (determine|be determined)|unable to|misunderstanding|confusion|unknown", re.I)
FAMILY = {"coqa": "dialog", "hotpotqa": "multihop", "2wikimqa": "multihop", "musique": "multihop",
          "qasper": "singledoc", "multifieldqa_en": "singledoc", "narrativeqa": "singledoc"}
ORIG = ["R0_final_entropy", "R1_d_conflict", "R2_h_late_x_conflict", "R3_bottom_up"]


def feat_group(f):
    if f in ORIG or f == "H_late":
        return "orig_R"
    if f.startswith("out_"):
        return "output"
    if f.startswith("in_"):
        return "input"
    if "attn" in f:
        return "attention"
    return "layer_lens/residual"


def auroc(y, s):
    m = ~np.isnan(s)
    y, s = y[m], s[m]
    if min(y.sum(), len(y) - y.sum()) < MIN_CLASS:
        return np.nan
    return roc_auc_score(y, s)


def load(features_glob, judge_path):
    judge = json.load(open(judge_path))
    rows, hid = [], {}
    for p in sorted(glob.glob(features_glob)):
        for sid, r in torch.load(p, weights_only=False).items():
            task = "coqa" if r["dataset"] == "coqa_val" else r["subtype"]
            fam = FAMILY.get(task, "longmem")
            d = dict(id=sid, task=task, family=fam, judge=judge[sid]["judge"], p_yes=judge[sid]["p_yes"],
                     f1_correct=r["slm_correct_f1"], pred=r["local_pred"],
                     evidence_lost=bool(r["meta"]["truncated"] and r["meta"]["gold_in_full"] and not r["meta"]["gold_in_kept"]),
                     truncated=r["meta"]["truncated"])
            d.update(r["feats"])
            d["out_abstain"] = float(bool(ABST.search(r["local_pred"])))
            d["out_words"] = len(r["local_pred"].split())
            d["out_has_digit"] = float(bool(re.search(r"\d", r["local_pred"])))
            rows.append(d)
            hid[sid] = r["hidden"].float().numpy()
    df = pd.DataFrame(rows)
    df["error"] = 1 - df["judge"]
    return df, hid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_glob", default="data/features_ext/[!jq]*.pt")
    ap.add_argument("--judge", default="data/features_ext/judge_labels.json")
    ap.add_argument("--out_dir", default="results/reverse_analysis")
    ap.add_argument("--n_boot", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(42)
    pd.set_option("display.width", 250)

    df_all, hid = load(args.features_glob, args.judge)
    print(f"[Load] {len(df_all)}건, 과제 {df_all.task.nunique()}개")

    # ---- 0) 라벨 품질: F1 라벨 vs judge 라벨 ----
    agree = (df_all.f1_correct == df_all.judge).mean()
    print(f"\n=== [0] 라벨 비교: F1>=0.5 vs judge 일치율 {agree:.3f} | judge 정답률 {df_all.judge.mean():.3f} vs F1 정답률 {df_all.f1_correct.mean():.3f}")

    # ---- 1) 과제별 / 응답 유형별 오답률 ----
    t1 = df_all.groupby(["family", "task"]).agg(N=("error", "size"), err_judge=("error", "mean"),
                                                 err_f1=("f1_correct", lambda x: 1 - x.mean()),
                                                 trunc=("truncated", "mean"), evid_lost=("evidence_lost", "sum"),
                                                 abstain=("out_abstain", "mean"), out_words=("out_words", "median")).round(3)
    print("\n=== [1a] 과제별 오답률 (judge 기준) ===\n" + t1.to_string())
    t1.to_csv(f"{args.out_dir}/1_task_error_rates.csv")

    df = df_all[~df_all.evidence_lost].copy()
    print(f"\n[Info] evidence_lost {df_all.evidence_lost.sum()}건 제외 -> 분석 {len(df)}건")
    df["resp_type"] = np.select([df.out_abstain == 1, df.out_hit_max == 1, df.out_words <= 5],
                                ["abstain", "hit_max_len", "short(<=5w)"], "long(>5w)")
    t1b = pd.crosstab([df.family, df.resp_type], df.error, margins=False)
    t1b.columns = ["correct", "error"]
    t1b["err_rate"] = (t1b.error / (t1b.correct + t1b.error)).round(3)
    print("\n=== [1b] 응답 유형별 오답률 ===\n" + t1b.to_string())
    t1b.to_csv(f"{args.out_dir}/1_response_type_error_rates.csv")

    # ---- 2) 전 피처 × 과제 AUROC ----
    meta_cols = {"id", "task", "family", "judge", "p_yes", "f1_correct", "pred", "evidence_lost", "truncated", "error", "resp_type"}
    feats = [c for c in df.columns if c not in meta_cols and pd.api.types.is_numeric_dtype(df[c])]
    tasks = [t for t in sorted(df.task.unique())
             if min(df[df.task == t].error.sum(), (1 - df[df.task == t].error).sum()) >= MIN_CLASS]
    print(f"\n[Info] 피처 {len(feats)}개 | AUROC 평가 가능 과제(클래스별 >= {MIN_CLASS}) {len(tasks)}개: {tasks}")
    skipped = sorted(set(df.task) - set(tasks))
    if skipped:
        print(f"[Info] 클래스 불균형으로 제외된 과제: {skipped}")

    A = pd.DataFrame({t: {f: auroc(df[df.task == t].error.values, df[df.task == t][f].values.astype(float)) for f in feats}
                      for t in tasks})
    direction = np.sign((A - 0.5).median(axis=1)).replace(0, 1).fillna(1)
    Ao = A.where(np.broadcast_to(direction.values[:, None] > 0, A.shape), 1 - A)  # 방향 정렬 AUROC
    summ = pd.DataFrame({
        "group": [feat_group(f) for f in A.index],
        "dir": direction.map({1: "+", -1: "-"}),
        "macro_auroc": Ao.mean(1), "min_auroc": Ao.min(1),
        "n_consistent": (Ao > 0.5).sum(1), "n_tasks": Ao.notna().sum(1),
    }).sort_values("macro_auroc", ascending=False)
    summ = pd.concat([summ, Ao.round(3)], axis=1)
    summ.to_csv(f"{args.out_dir}/2_feature_task_auroc.csv")
    show = ["group", "dir", "macro_auroc", "min_auroc", "n_consistent", "n_tasks"]
    print("\n=== [2a] 과제 평균 AUROC 상위 25 피처 (dir '+': 값이 클수록 오답) ===")
    print(summ[show].head(25).round(3).to_string())
    print("\n=== [2b] 그룹별 최고 피처 + 기존 R0~R3 ===")
    best_by_group = summ.groupby("group").head(3)
    print(pd.concat([best_by_group, summ.loc[ORIG]]).drop_duplicates()[show + tasks].round(3).to_string())

    # ---- 3) 상위 피처 bootstrap CI + 길이 교란 점검 ----
    top = list(summ.head(10).index) + [o for o in ORIG if o not in summ.head(10).index]
    ci_rows = []
    for f in top:
        boots = []
        for _ in range(args.n_boot):
            vals = []
            for t in tasks:
                sub = df[df.task == t]
                idx = rng.integers(0, len(sub), len(sub))
                a = auroc(sub.error.values[idx], sub[f].values[idx].astype(float))
                if not np.isnan(a):
                    vals.append(a if direction[f] > 0 else 1 - a)
            boots.append(np.mean(vals))
        rho_ctx = np.nanmean([spearmanr(df[df.task == t][f], df[df.task == t].in_ctx_len, nan_policy="omit")[0] for t in tasks])
        rho_out = np.nanmean([spearmanr(df[df.task == t][f], df[df.task == t].out_len, nan_policy="omit")[0] for t in tasks])
        ci_rows.append(dict(feature=f, macro_auroc=summ.loc[f, "macro_auroc"], ci_lo=np.percentile(boots, 2.5),
                            ci_hi=np.percentile(boots, 97.5), rho_ctx_len=rho_ctx, rho_out_len=rho_out))
    ci = pd.DataFrame(ci_rows).round(3)
    print("\n=== [3] 상위 피처 95% bootstrap CI (과제 macro) + 길이와의 Spearman 상관 ===\n" + ci.to_string(index=False))
    ci.to_csv(f"{args.out_dir}/3_top_feature_ci.csv", index=False)

    # ---- 4) Leave-One-Task-Out 일반화 ----
    dfe = df[df.task.isin(tasks)].reset_index(drop=True)
    X_all = dfe[feats].astype(float)
    X_all = X_all.fillna(X_all.median())
    Xz_task = X_all.groupby(dfe.task).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9)).fillna(0)  # 과제 내 표준화
    H = {li: np.stack([hid[s][li] for s in dfe.id]) for li in range(9)}
    hid_layers = [4, 8, 12, 16, 20, 24, 28, 32, 36]
    y = dfe.error.values
    loto = []
    for t in tasks:
        tr, te = (dfe.task != t).values, (dfe.task == t).values
        row = {"held_out": t, "N": int(te.sum()), "err_rate": round(y[te].mean(), 3)}
        for o in ORIG:
            row[o] = roc_auc_score(y[te], X_all[o].values[te])
        # (a) 단일 피처 규칙: 학습 과제들의 macro AUROC 최상위 피처와 방향을 그대로 이식
        tr_tasks = [u for u in tasks if u != t]
        Ao_tr = A[tr_tasks]
        dir_tr = np.sign((Ao_tr - 0.5).median(1)).replace(0, 1).fillna(1)
        best_f = Ao_tr.where(np.broadcast_to(dir_tr.values[:, None] > 0, Ao_tr.shape), 1 - Ao_tr).mean(1).idxmax()
        a = roc_auc_score(y[te], X_all[best_f].values[te])
        row["single_rule"] = a if dir_tr[best_f] > 0 else 1 - a
        row["single_rule_feat"] = f"{best_f}({'+' if dir_tr[best_f] > 0 else '-'})"
        # (b) 로지스틱: 스칼라 전체 (전역 표준화 / 과제 내 표준화)
        for name, X in [("logreg_all", X_all.values), ("logreg_all_taskz", Xz_task.values)]:
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
            row[name] = roc_auc_score(y[te], clf.predict_proba(sc.transform(X[te]))[:, 1])
        # (c) 출력 신호만 / 내부 신호만
        for name, cols in [("logreg_output_only", [f for f in feats if feat_group(f) == "output"]),
                           ("logreg_internal_only", [f for f in feats if feat_group(f) in ("layer_lens/residual", "attention", "orig_R")])]:
            X = Xz_task[cols].values
            clf = LogisticRegression(C=0.05, max_iter=3000).fit(X[tr], y[tr])
            row[name] = roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1])
        # (d) hidden-state probe (레이어별)
        for li, L in enumerate(hid_layers):
            sc = StandardScaler().fit(H[li][tr])
            clf = LogisticRegression(C=0.01, max_iter=2000).fit(sc.transform(H[li][tr]), y[tr])
            row[f"probe_L{L}"] = roc_auc_score(y[te], clf.predict_proba(sc.transform(H[li][te]))[:, 1])
        loto.append(row)
    loto = pd.DataFrame(loto)
    num_cols = [c for c in loto.columns if c not in ("held_out", "single_rule_feat", "N", "err_rate")]
    mean_row = {"held_out": "MEAN", **{c: loto[c].mean() for c in num_cols}}
    loto = pd.concat([loto, pd.DataFrame([mean_row])], ignore_index=True)
    loto.to_csv(f"{args.out_dir}/4_loto_generalization.csv", index=False)
    print("\n=== [4a] LOTO: 기존 신호 vs 단일 규칙 vs 로지스틱 ===")
    print(loto[["held_out", "N", "err_rate"] + ORIG + ["single_rule", "single_rule_feat", "logreg_all", "logreg_all_taskz",
                                                     "logreg_output_only", "logreg_internal_only"]].round(3).to_string(index=False))
    print("\n=== [4b] LOTO: hidden-state probe (레이어별) ===")
    print(loto[["held_out"] + [f"probe_L{L}" for L in hid_layers]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
