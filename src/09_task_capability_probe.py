#!/usr/bin/env python3
"""
[Analysis-5] 모델 내부 표현으로 '과제 수행 능력(capability prior)'을 뽑아낼 수 있는가 (모델별 실행)
  --extract : 질의만(컨텍스트 없이) prefill한 hidden state + closed-book 첫 토큰 분포 추출 (GPU)
  (기본)    : 분석 (CPU)
    E1  hidden state로 13개 과제 식별 가능 여부 (5-fold CV 정확도)
    E2  Leave-One-Task-Out probe: 처음 보는 과제의 '평균 오답률' 예측 (과제 수준, 13개 전부)
    E3  혼합 과제 라우팅(pooled) AUROC: 출력 불확실성 / R1 / capability probe / 조합
        - probe 레이어 선택·조합기 학습은 학습 과제 내부 GroupKFold로만 수행 (held-out 누출 없음)
    E4  라벨 효율: 사전 고정 레이어(깊이 7/9)에서 과제당 k개 라벨만으로 학습한 probe의 LOTO 성능
        + 라벨 없는 PCA 방향(부호 1bit만 학습 과제에서 결정)
"""
import argparse
import glob
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_here)
FIXED_DEPTH_IDX = 6  # hidden_layers의 7번째 = 깊이 7/9 (Qwen2.5-3B에서 L28) — 사전 고정


def _load_mod(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def extract(feat_dir, model_name):
    import torch.nn.functional as F
    fx02 = _load_mod("fx02", "02_extract_features.py")
    x6 = _load_mod("x6", "06_extract_extended_features.py")
    r = fx02.ConflictAwareSharedPrefillRunner(model_name, attn_impl="sdpa")
    layers = x6.hidden_save_layers(r.num_layers)
    out = {}
    for p in sorted(glob.glob(os.path.join(feat_dir, "[!jq]*.pt"))):
        for sid, rec in torch.load(p, weights_only=False).items():
            msgs = [{"role": "system", "content": r.SYSTEM_PROMPT}, {"role": "user", "content": rec["query"]}]
            ids = r.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(r.device)
            with torch.no_grad():
                o = r.model(input_ids=ids, output_hidden_states=True, logits_to_keep=1)
            lp = F.log_softmax(o.logits[0, -1].float(), -1)
            hid = torch.stack([o.hidden_states[l][0, -1] for l in layers]).half().cpu()
            out[sid] = {"hidden": hid, "qo_first_ent": -(lp.exp() * lp).sum().item(), "qo_first_top1": lp.max().exp().item()}
    qo_path = os.path.join(feat_dir, "query_only_hidden.pt")
    torch.save(out, qo_path)
    print(f"[Done] query-only {len(out)}건 -> {qo_path}")


def analyze(feat_dir, out_dir, seeds=5, judge_path=None):
    from scipy.stats import spearmanr
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ra = _load_mod("ra08", "08_reverse_signal_analysis.py")
    jpath = judge_path or os.path.join(feat_dir, "judge_labels.json")
    df, hid_full = ra.load(os.path.join(feat_dir, "[!jq]*.pt"), jpath)
    first = torch.load(sorted(glob.glob(os.path.join(feat_dir, "[!jq]*.pt")))[0], weights_only=False)
    rec0 = next(iter(first.values()))
    hid_layers = rec0.get("hidden_layers", [4, 8, 12, 16, 20, 24, 28, 32, 36])
    n_layers = rec0.get("num_layers", 36)
    lname = [f"L{l}" for l in hid_layers]
    print(f"[Model] {feat_dir} | layers={n_layers} | hidden 저장 레이어={hid_layers} | 사전고정 probe 레이어={lname[FIXED_DEPTH_IDX]}")

    df = df[~df.evidence_lost].reset_index(drop=True)
    qo = torch.load(os.path.join(feat_dir, "query_only_hidden.pt"), weights_only=False)
    df["qo_first_ent"] = [qo[s]["qo_first_ent"] for s in df.id]
    H = {"full": np.stack([hid_full[s] for s in df.id]),
         "query": np.stack([qo[s]["hidden"].float().numpy() for s in df.id])}
    y, tasks, groups = df.error.to_numpy(dtype=int), sorted(df.task.unique()), df.task.to_numpy(dtype=object)
    print(f"[Data] 분석 {len(df)}건 | judge 오답률 {y.mean():.3f}")
    os.makedirs(out_dir, exist_ok=True)
    probe = lambda C=0.01: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    summary = {"model_dir": feat_dir, "n": len(df), "err_rate": y.mean()}

    # ---- E1 ----
    rows = []
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    for src in ["query", "full"]:
        row = {"source": src}
        for li, ln in enumerate(lname):
            row[ln] = cross_val_score(probe(0.1), H[src][:, li], groups, cv=skf).mean()
        rows.append(row)
    e1 = pd.DataFrame(rows).round(3)
    print(f"\n=== [E1] 과제 식별 정확도 (5-fold, chance={1 / len(tasks):.3f}) ===\n" + e1.to_string(index=False))
    e1.to_csv(f"{out_dir}/E1_task_identification.csv", index=False)
    summary["E1_query_best"] = e1.iloc[0, 1:].max()
    summary["E1_full_best"] = e1.iloc[1, 1:].max()

    # ---- E2/E3 ----
    def inner_best_layer(src, tr_idx):
        gkf = GroupKFold(n_splits=4)
        best, best_auc = 0, -1
        for li in range(len(hid_layers)):
            oof = np.zeros(len(tr_idx))
            for a, b in gkf.split(tr_idx, groups=groups[tr_idx]):
                oof[b] = probe().fit(H[src][tr_idx[a], li], y[tr_idx[a]]).predict_proba(H[src][tr_idx[b], li])[:, 1]
            auc = roc_auc_score(y[tr_idx], oof)
            if auc > best_auc:
                best, best_auc = li, auc
        oof = np.zeros(len(tr_idx))
        for a, b in gkf.split(tr_idx, groups=groups[tr_idx]):
            oof[b] = probe().fit(H[src][tr_idx[a], best], y[tr_idx[a]]).predict_proba(H[src][tr_idx[b], best])[:, 1]
        return best, oof

    scal = {k: df[k].to_numpy(dtype=float) for k in ["out_mean_ent", "out_abstain", "R1_d_conflict", "R0_final_entropy", "qo_first_ent"]}
    combos = {
        "C_output(ent+abstain)": ["out_mean_ent", "out_abstain"],
        "C_output+R1": ["out_mean_ent", "out_abstain", "R1_d_conflict"],
        "C_capQ+output+R1": ["probe_query", "out_mean_ent", "out_abstain", "R1_d_conflict"],
        "C_capF+output+R1": ["probe_full", "out_mean_ent", "out_abstain", "R1_d_conflict"],
        "C_capF+R0+R1(prefill_only)": ["probe_full", "R0_final_entropy", "R1_d_conflict"],
    }
    pooled = {k: np.zeros(len(df)) for k in ["probe_query", "probe_full", *combos]}
    task_rows, layer_pick = [], []
    for t in tasks:
        te, tr = np.where(groups == t)[0], np.where(groups != t)[0]
        ftr, fte = {}, {}
        for src in ["query", "full"]:
            li, oof = inner_best_layer(src, tr)
            ftr[f"probe_{src}"] = oof
            fte[f"probe_{src}"] = probe().fit(H[src][tr, li], y[tr]).predict_proba(H[src][te, li])[:, 1]
            pooled[f"probe_{src}"][te] = fte[f"probe_{src}"]
            layer_pick.append({"held_out": t, "source": src, "layer": lname[li]})
        for k, v in scal.items():
            ftr[k], fte[k] = v[tr], v[te]
        for cname, cols in combos.items():
            pooled[cname][te] = probe(1.0).fit(np.column_stack([ftr[c] for c in cols]), y[tr]).predict_proba(
                np.column_stack([fte[c] for c in cols]))[:, 1]
        task_rows.append({"task": t, "N": len(te), "true_err": y[te].mean(),
                          "pred_err_query": fte["probe_query"].mean(), "pred_err_full": fte["probe_full"].mean(),
                          "train_mean_err": y[tr].mean()})

    e2 = pd.DataFrame(task_rows).sort_values("true_err").round(3)
    print("\n=== [E2] 처음 보는 과제의 평균 오답률 예측 ===\n" + e2.to_string(index=False))
    for c in ["pred_err_query", "pred_err_full"]:
        rho, mae = spearmanr(e2.true_err, e2[c])[0], (e2.true_err - e2[c]).abs().mean()
        print(f"  {c:15s}: Spearman={rho:.3f} | MAE={mae:.3f}")
        summary[f"E2_{c}_spearman"], summary[f"E2_{c}_mae"] = rho, mae
    summary["E2_baseline_mae"] = (e2.true_err - e2.train_mean_err).abs().mean()
    print(f"  (baseline MAE={summary['E2_baseline_mae']:.3f})")
    lp = pd.DataFrame(layer_pick).groupby("source").layer.agg(lambda x: dict(x.value_counts()))
    print("  [내부 CV 레이어 선택] " + lp.to_dict().__repr__())
    e2.to_csv(f"{out_dir}/E2_unseen_task_difficulty.csv", index=False)

    allsig = {**scal, **pooled}
    rows = []
    for k, s in allsig.items():
        within = [roc_auc_score(y[groups == t], s[groups == t]) for t in tasks
                  if 8 <= y[groups == t].sum() <= (groups == t).sum() - 8]
        rows.append({"signal": k, "pooled_AUROC": roc_auc_score(y, s), "within_task_AUROC": np.mean(within)})
    e3 = pd.DataFrame(rows).sort_values("pooled_AUROC", ascending=False).round(3)
    print("\n=== [E3] 혼합 과제 라우팅 AUROC ===\n" + e3.to_string(index=False))
    e3.to_csv(f"{out_dir}/E3_pooled_routing.csv", index=False)
    for _, r_ in e3.iterrows():
        summary[f"E3_{r_.signal}"] = r_.pooled_AUROC

    caps = []
    for k in ["out_mean_ent", "R0_final_entropy", "R1_d_conflict", "probe_full", "C_output(ent+abstain)",
              "C_capF+output+R1", "C_capF+R0+R1(prefill_only)"]:
        s = allsig[k]
        row = {"signal": k}
        for r_ in [0.2, 0.3, 0.5]:
            routed = s >= np.quantile(s, 1 - r_)
            row[f"ErrCap@{int(r_ * 100)}%"] = (routed & (y == 1)).sum() / y.sum()
            row[f"LocalAcc@{int(r_ * 100)}%"] = 1 - y[~routed].mean()
        caps.append(row)
    caps = pd.DataFrame(caps).round(3)
    print(f"\n=== [E3b] 서버 비율별 오답 포착률 / 로컬 잔류 정확도 (오답률 {y.mean():.3f}) ===\n" + caps.to_string(index=False))
    caps.to_csv(f"{out_dir}/E3b_errcap.csv", index=False)

    # ---- E4: 라벨 효율 (사전 고정 레이어) + 라벨 없는 PCA ----
    li = FIXED_DEPTH_IDX
    rng = np.random.default_rng(0)
    rows = []
    for k in [5, 10, 20, 40, None]:
        for seed in range(seeds if k else 1):
            s_pool = np.zeros(len(df))
            terr = []
            for t in tasks:
                te = np.where(groups == t)[0]
                tr_all = [np.where(groups == u)[0] for u in tasks if u != t]
                tr = np.concatenate([g if k is None else rng.choice(g, min(k, len(g)), replace=False) for g in tr_all])
                if len(np.unique(y[tr])) < 2:
                    s_pool[te] = 0.5
                    terr.append((y[te].mean(), 0.5))
                    continue
                s_pool[te] = probe().fit(H["full"][tr, li], y[tr]).predict_proba(H["full"][te, li])[:, 1]
                terr.append((y[te].mean(), s_pool[te].mean()))
            terr = np.array(terr)
            rows.append({"labels_per_task": "all" if k is None else k, "seed": seed,
                         "pooled_AUROC": roc_auc_score(y, s_pool), "task_spearman": spearmanr(terr[:, 0], terr[:, 1])[0]})
    lc = pd.DataFrame(rows).groupby("labels_per_task", sort=False)[["pooled_AUROC", "task_spearman"]].agg(["mean", "std"]).round(3)
    print(f"\n=== [E4a] 라벨 효율: 사전고정 레이어 {lname[li]}, 학습 과제당 라벨 k개 (LOTO, {seeds} seeds) ===\n" + lc.to_string())
    lc.to_csv(f"{out_dir}/E4a_label_efficiency.csv")
    for k_ in lc.index:
        summary[f"E4_k{k_}_pooled"] = lc.loc[k_, ("pooled_AUROC", "mean")]

    Z = PCA(n_components=10, random_state=0).fit_transform(StandardScaler().fit_transform(H["full"][:, li]))
    rows = []
    for pc in range(10):
        s_pool = np.zeros(len(df))
        for t in tasks:
            te, tr = groups == t, groups != t
            sgn = 1 if roc_auc_score(y[tr], Z[tr, pc]) >= 0.5 else -1  # 학습 과제에서 부호 1bit만 결정
            s_pool[te] = sgn * Z[te, pc]
        rows.append({"PC": pc + 1, "pooled_AUROC": roc_auc_score(y, s_pool)})
    pcs = pd.DataFrame(rows).round(3)
    print(f"\n=== [E4b] 라벨 없는 PCA 방향 (레이어 {lname[li]}, 부호만 LOTO로 결정) ===\n" + pcs.to_string(index=False))
    pcs.to_csv(f"{out_dir}/E4b_pca_labelfree.csv", index=False)
    summary["E4b_best_pc_pooled"] = pcs.pooled_AUROC.max()
    pd.Series(summary).to_csv(f"{out_dir}/summary.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--feat_dir", default="data/features_ext/qwen2.5-3b")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--judge", default=None)
    args = ap.parse_args()
    if args.extract:
        extract(args.feat_dir, args.model)
    else:
        analyze(args.feat_dir, args.out_dir or os.path.join("results/reverse_analysis", os.path.basename(args.feat_dir.rstrip("/"))), judge_path=args.judge)


if __name__ == "__main__":
    main()
