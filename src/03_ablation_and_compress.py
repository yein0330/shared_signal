#!/usr/bin/env python3
"""
[Step 3] 오프라인 R0~R3 라우팅 Ablation (CPU) 및 C0~C3 멀티턴/토큰 압축 페이로드 생성
- 저장된 .pt 피처만 읽어 GPU 없이 몇 초 만에 전체 AUROC, Subtype별 AUROC, 동결 임계값(tau)을 산출합니다.
- 멀티턴 대화에서는 역할 헤더(User:, Assistant:)를 보호하며 턴 단위(turn) 또는 토큰 단위(token) 압축을 수행합니다.
"""
import argparse
import json
import math
import os
import yaml
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from transformers import AutoTokenizer


def minmax_norm(t):
    return (t - t.min()) / (t.max() - t.min() + 1e-8)


def compress_turn_level(turn_spans, score_1d, keep_ratio, pool_mode="max"):
    if len(turn_spans) <= 1:
        return "\n".join(sp["text"] for sp in turn_spans), len(score_1d)

    total_tokens = len(score_1d)
    target_budget = max(1, int(total_tokens * keep_ratio))

    turn_scores = []
    for idx, sp in enumerate(turn_spans):
        seg = score_1d[sp["start"]:sp["end"]]
        val = 0.0 if len(seg) == 0 else (seg.max().item() if pool_mode == "max" else seg.mean().item())
        turn_scores.append((idx, val, sp["end"] - sp["start"]))

    turn_scores_sorted = sorted(turn_scores, key=lambda x: x[1], reverse=True)
    selected_indices = []
    used_tokens = 0
    for idx, val, t_len in turn_scores_sorted:
        if used_tokens + t_len <= target_budget or len(selected_indices) == 0:
            selected_indices.append(idx)
            used_tokens += t_len
        if used_tokens >= target_budget:
            break

    selected_indices.sort()
    compressed_text = "\n".join(turn_spans[i]["text"] for i in selected_indices)
    return compressed_text, used_tokens


DOC_ROLES = {"Passage", "Document"}


def compress_turn_level_doc_protected(context_ids, turn_spans, score_1d, keep_ratio, tokenizer, pool_mode="max"):
    """문서 턴(Passage/Document)은 턴 내부 토큰 단위 압축(헤더 보호), 대화 턴은 턴 단위 선택.
    각 부분에 keep_ratio를 적용해 전체 유지율을 keep_ratio에 맞춘다.
    문서 턴이 없으면 기존 compress_turn_level과 동일하게 동작한다."""
    doc_idx = [i for i, sp in enumerate(turn_spans) if sp["role"] in DOC_ROLES]
    if not doc_idx:
        return compress_turn_level(turn_spans, score_1d, keep_ratio, pool_mode)

    pieces = {}  # turn_idx -> text
    used_tokens = 0

    # 1) 문서 턴: 턴 내부 토큰 top-k (헤더 토큰은 항상 유지)
    for i in doc_idx:
        sp = turn_spans[i]
        s, h, e = sp["start"], sp["header_end"], sp["end"]
        body_len = e - h
        k = max(1, int(body_len * keep_ratio)) if body_len > 0 else 0
        kept = list(range(s, h))
        if k > 0:
            top = torch.topk(score_1d[h:e], k=min(k, body_len)).indices + h
            kept += sorted(top.tolist())
        pieces[i] = tokenizer.decode([context_ids[j] for j in kept], skip_special_tokens=True).strip()
        used_tokens += len(kept)

    # 2) 대화 턴: 점수 상위 턴부터 예산 내에서 통째로 선택
    dlg = [i for i in range(len(turn_spans)) if i not in doc_idx]
    dlg_tokens = sum(turn_spans[i]["end"] - turn_spans[i]["start"] for i in dlg)
    budget = max(1, int(dlg_tokens * keep_ratio))
    scored = []
    for i in dlg:
        sp = turn_spans[i]
        seg = score_1d[sp["start"]:sp["end"]]
        val = 0.0 if len(seg) == 0 else (seg.max().item() if pool_mode == "max" else seg.mean().item())
        scored.append((i, val, sp["end"] - sp["start"]))
    dlg_used = 0
    for i, val, t_len in sorted(scored, key=lambda x: x[1], reverse=True):
        if dlg_used + t_len <= budget:
            pieces[i] = turn_spans[i]["text"]
            dlg_used += t_len
        if dlg_used >= budget:
            break

    text = "\n".join(pieces[i] for i in sorted(pieces))
    return text, used_tokens + dlg_used


def compress_token_level_with_header_protection(context_ids, turn_spans, score_1d, keep_ratio, tokenizer):
    n = len(context_ids)
    k = max(1, int(n * keep_ratio))
    if k >= n:
        return tokenizer.decode(context_ids, skip_special_tokens=True), n

    protected_scores = score_1d.clone()
    for sp in turn_spans:
        protected_scores[sp["start"]:sp["header_end"]] = 1e6

    topk_idx = torch.topk(protected_scores, k=k, sorted=False).indices
    sorted_idx, _ = torch.sort(topk_idx)
    kept_ids = [context_ids[i] for i in sorted_idx.tolist()]
    return tokenizer.decode(kept_ids, skip_special_tokens=True), len(kept_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dataset", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dataset_path = args.dataset or cfg["slm"]["active_dataset"]
    ds_tag = os.path.splitext(os.path.basename(dataset_path))[0]
    feat_path = os.path.join(cfg["paths"]["features_dir"], f"features_{ds_tag}.pt")

    extracted_db = torch.load(feat_path, map_location="cpu", weights_only=False)
    ab_cfg = cfg["ablation"]
    res_dir = cfg["paths"]["results_dir"]
    pay_dir = cfg["paths"]["payloads_dir"]
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(pay_dir, exist_ok=True)

    # 1. R0 ~ R3 오프라인 라우팅 Ablation
    signal_names = ["R0_final_entropy", "R1_d_conflict", "R2_h_late_x_conflict", "R3_bottom_up"]
    ids = list(extracted_db.keys())
    y_need_server = np.array([1 - extracted_db[sid]["slm_correct"] for sid in ids])

    rows = []
    frozen_thresholds = {}

    for sig in signal_names:
        scores = np.array([extracted_db[sid]["routing_signals"][sig] for sid in ids], dtype=np.float64)
        auroc = roc_auc_score(y_need_server, scores) if len(np.unique(y_need_server)) > 1 else float("nan")
        auprc = average_precision_score(y_need_server, scores) if len(np.unique(y_need_server)) > 1 else float("nan")

        row = {"Signal": sig, "AUROC": round(auroc, 4), "AUPRC": round(auprc, 4)}
        frozen_thresholds[sig] = {}

        for ratio in ab_cfg["target_server_ratios"]:
            tau = float(np.quantile(scores, 1.0 - ratio))
            routed = (scores >= tau)
            total_err = y_need_server.sum()
            cap_rate = ((routed & (y_need_server == 1)).sum() / total_err) if total_err > 0 else 0.0
            row[f"ErrCap@{int(ratio*100)}%"] = round(cap_rate, 4)
            frozen_thresholds[sig][f"ratio_{int(ratio*100)}"] = tau

        rows.append(row)

    df_routing = pd.DataFrame(rows).sort_values(by="AUROC", ascending=False)
    print("\n=== [Overall Routing Ablation] ===")
    print(df_routing.to_string(index=False))

    df_routing.to_csv(os.path.join(res_dir, f"routing_ablation_{ds_tag}.csv"), index=False)
    with open(os.path.join(res_dir, f"frozen_thresholds_{ds_tag}.json"), "w", encoding="utf-8") as f:
        json.dump(frozen_thresholds, f, indent=2)

    # Subtype별 AUROC 분해
    subtypes = sorted(set(extracted_db[sid]["subtype"] for sid in ids))
    if len(subtypes) > 1:
        sub_rows = []
        for st in subtypes:
            sub_ids = [sid for sid in ids if extracted_db[sid]["subtype"] == st]
            y_sub = np.array([1 - extracted_db[sid]["slm_correct"] for sid in sub_ids])
            if len(np.unique(y_sub)) < 2:
                continue
            srow = {"Subtype": st, "N": len(sub_ids), "SLM_ErrRate": round(y_sub.mean(), 3)}
            for sig in signal_names:
                sc = np.array([extracted_db[sid]["routing_signals"][sig] for sid in sub_ids])
                srow[sig] = round(roc_auc_score(y_sub, sc), 4)
            sub_rows.append(srow)
        if sub_rows:
            df_sub = pd.DataFrame(sub_rows)
            print("\n=== [Subtype-wise AUROC Breakdown] ===")
            print(df_sub.to_string(index=False))
            df_sub.to_csv(os.path.join(res_dir, f"routing_subtype_{ds_tag}.csv"), index=False)

    # 2. C0 ~ C3 압축 페이로드 생성
    best_sig = ab_cfg["best_routing_signal"]
    ratio_key = ab_cfg["target_ratio_key"]
    keep_ratio = ab_cfg["keep_ratio"]
    alpha = ab_cfg["alpha"]
    gamma = ab_cfg["adaptive_gamma"]
    granularity = ab_cfg["compression_granularity"]
    pool_mode = ab_cfg["turn_pool_mode"]

    tau = frozen_thresholds[best_sig][ratio_key]
    tokenizer = AutoTokenizer.from_pretrained(cfg["slm"]["model_name"])
    payloads = {"C0_base": [], "C1_decoupled": [], "C2_topdown": [], "C3_adaptive": []}

    routed_cnt = 0
    for sid, feat in extracted_db.items():
        s_route = feat["routing_signals"][best_sig]
        if s_route < tau:
            continue

        routed_cnt += 1
        w_base = minmax_norm(feat["token_scores"]["w_base"])
        c_seq = minmax_norm(feat["token_scores"]["c_seq"])
        c_topdown = minmax_norm(feat["token_scores"]["c_topdown"])
        alpha_dyn = min(max(1.0 / (1.0 + math.exp(-gamma * (s_route - tau))), 0.1), 0.7)

        method_scores = {
            "C0_base": w_base,
            "C1_decoupled": (1.0 - alpha) * w_base + alpha * c_seq,
            "C2_topdown": (1.0 - alpha) * w_base + alpha * c_topdown,
            "C3_adaptive": (1.0 - alpha_dyn) * w_base + alpha_dyn * c_topdown,
        }

        for m_name, m_score in method_scores.items():
            if granularity == "turn" and feat["task_type"] == "multi_turn":
                comp_text, kept_len = compress_turn_level_doc_protected(
                    feat["context_ids"], feat["turn_spans"], m_score, keep_ratio, tokenizer, pool_mode
                )
            else:
                comp_text, kept_len = compress_token_level_with_header_protection(
                    feat["context_ids"], feat["turn_spans"], m_score, keep_ratio, tokenizer
                )

            payloads[m_name].append({
                "id": sid,
                "s_route": s_route,
                "orig_len": feat["context_len"],
                "kept_len": kept_len,
                "compressed_context": comp_text,
                "query": feat["query_text"],
                "answers": feat["answers"],
                "local_f1": feat["local_f1"],
                "slm_correct": feat["slm_correct"],
            })

    for m_name, recs in payloads.items():
        out_p = os.path.join(pay_dir, f"payload_{ds_tag}_{m_name}_{granularity}_keep{int(keep_ratio*100)}.jsonl")
        with open(out_p, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[Saved Payload] {m_name:14s}: {len(recs)}건 -> {out_p}")

    print(f"\n[Done] 총 {len(extracted_db)}건 중 {routed_cnt}건 서버행 선별 (signal={best_sig}, tau={tau:.4f})")


if __name__ == "__main__":
    main()
