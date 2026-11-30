#!/usr/bin/env python3
"""
[Exp 18] 외부 문맥 압축 베이스라인 공정 비교 (Ext_Random, Ext_Recency, Ext_LeadTail, Ext_LLMLingua2)
- 라우터 고정: C_capF+output (m=64 기준선 + m=8 2축 균형점, 30% 오프로딩, R1 제외, seed=0)
- 목표 압축률: keep=30% (실제 서버 전송 토큰 비율 %을 Qwen2.5 토크나이저 기준으로 동일 측정)
- 서버 LLM: Qwen/Qwen2.5-7B-Instruct, 독립 Judge: meta-llama/Llama-3.1-8B-Instruct (기존 SHA-256 캐시 재사용)
- 산출물:
  * results/external_baselines/compression_baselines_summary.csv
  * results/external_baselines/compression_baselines_family.csv
  * paired win/loss & McNemar exact two-sided p-value (midlate:c_topk4 vs Ext_LLMLingua2 / Ext_LeadTail)
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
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
p14 = _load("p14", "14b_pareto_frontier_eval.py")


def compress_lead_tail(crec, keep_ratio, tokenizer):
    """처음 15% + 끝 15% (총 keep_ratio=30%) 유지 — Lost-in-the-Middle 방어용 무학습 기준선."""
    ctx_ids = crec["context_ids"]
    turn_spans = crec["turn_spans"]
    half_r = 0.5 * keep_ratio

    if crec["task_type"] == "multi_turn":
        doc_idx = [i for i, sp in enumerate(turn_spans) if sp["role"] in c03.DOC_ROLES]
        if not doc_idx:
            # LongMemEval: 앞쪽 턴과 뒤쪽 턴을 번갈아 예산 내에서 선택
            if len(turn_spans) <= 1:
                return "\n".join(sp["text"] for sp in turn_spans), len(ctx_ids)
            budget = max(1, int(len(ctx_ids) * keep_ratio))
            selected = []
            used = 0
            lo, hi = 0, len(turn_spans) - 1
            take_head = True
            while lo <= hi:
                cand = lo if take_head else hi
                t_len = turn_spans[cand]["end"] - turn_spans[cand]["start"]
                if used + t_len <= budget or len(selected) == 0:
                    selected.append(cand)
                    used += t_len
                if take_head:
                    lo += 1
                else:
                    hi -= 1
                take_head = not take_head
                if used >= budget:
                    break
            selected.sort()
            return "\n".join(turn_spans[i]["text"] for i in selected), used
        else:
            # CoQA: Passage는 헤더 보호 + 앞 15% + 뒤 15% 토큰, 대화 턴은 앞/뒤 번갈아 30%
            pieces = {}
            used = 0
            for i in doc_idx:
                sp = turn_spans[i]
                s, h, e = sp["start"], sp["header_end"], sp["end"]
                body_len = e - h
                k = max(1, int(body_len * keep_ratio)) if body_len > 0 else 0
                k_lead = k // 2
                k_tail = k - k_lead
                kept = list(range(s, h))
                if k > 0:
                    if k >= body_len:
                        kept += list(range(h, e))
                    else:
                        kept += list(range(h, h + k_lead)) + list(range(e - k_tail, e))
                pieces[i] = tokenizer.decode([ctx_ids[j] for j in kept], skip_special_tokens=True).strip()
                used += len(kept)

            dlg = [i for i in range(len(turn_spans)) if i not in doc_idx]
            dlg_tokens = sum(turn_spans[i]["end"] - turn_spans[i]["start"] for i in dlg)
            budget = max(1, int(dlg_tokens * keep_ratio))
            dlg_used = 0
            lo, hi = 0, len(dlg) - 1
            take_head = True
            while lo <= hi:
                ci = dlg[lo if take_head else hi]
                t_len = turn_spans[ci]["end"] - turn_spans[ci]["start"]
                if dlg_used + t_len <= budget:
                    pieces[ci] = turn_spans[ci]["text"]
                    dlg_used += t_len
                if take_head:
                    lo += 1
                else:
                    hi -= 1
                take_head = not take_head
                if dlg_used >= budget:
                    break
            return "\n".join(pieces[i] for i in sorted(pieces)), used + dlg_used
    else:
        # single_turn (LongBench): 헤더 보호 + 앞 15% + 뒤 15%
        n = len(ctx_ids)
        k = max(1, int(n * keep_ratio))
        if k >= n:
            return tokenizer.decode(ctx_ids, skip_special_tokens=True), n
        hdr = set()
        for sp in turn_spans:
            hdr.update(range(sp["start"], sp["header_end"]))
        body = [i for i in range(n) if i not in hdr]
        k_body = max(1, k - len(hdr))
        if k_body >= len(body):
            kept_idx = list(range(n))
        else:
            k_lead = k_body // 2
            k_tail = k_body - k_lead
            kept_idx = sorted(list(hdr) + body[:k_lead] + (body[-k_tail:] if k_tail > 0 else []))
        return tokenizer.decode([ctx_ids[i] for i in kept_idx], skip_special_tokens=True), len(kept_idx)


def compress_heuristic(method, crec, keep_ratio, tokenizer, seed=42):
    t0 = time.perf_counter()
    n = len(crec["context_ids"])
    if method == "Ext_Random":
        rng = np.random.default_rng(seed)
        sc = torch.tensor(rng.random(n), dtype=torch.float32)
        if crec["task_type"] == "multi_turn":
            txt, kl = c03.compress_turn_level_doc_protected(crec["context_ids"], crec["turn_spans"], sc, keep_ratio, tokenizer)
        else:
            txt, kl = c03.compress_token_level_with_header_protection(crec["context_ids"], crec["turn_spans"], sc, keep_ratio, tokenizer)
    elif method == "Ext_Recency":
        sc = torch.linspace(0.0, 1.0, n, dtype=torch.float32)
        if crec["task_type"] == "multi_turn":
            txt, kl = c03.compress_turn_level_doc_protected(crec["context_ids"], crec["turn_spans"], sc, keep_ratio, tokenizer)
        else:
            txt, kl = c03.compress_token_level_with_header_protection(crec["context_ids"], crec["turn_spans"], sc, keep_ratio, tokenizer)
    elif method == "Ext_LeadTail":
        txt, kl = compress_lead_tail(crec, keep_ratio, tokenizer)
    else:
        raise ValueError(method)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return txt, kl, dt_ms


def run_llmlingua2_batch(union_sids, head_db, slm_tok, keep_ratio=0.30):
    cache_path = "data/api_cache/llmlingua2_compressed_r30.jsonl"
    cache = e11.load_jsonl_cache(cache_path)
    todo = [sid for sid in union_sids if sid not in cache]
    print(f"[LLMLingua-2] 대상 {len(union_sids)}건 중 미캐시 {len(todo)}건")

    if todo:
        from llmlingua import PromptCompressor
        # xlm-roberta-large 우선, 실패 시 bert-base-multilingual 폴백
        compressor = None
        used_model = None
        for mname in [
            "microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
            "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
        ]:
            try:
                print(f"[LLMLingua-2] Loading {mname}...")
                compressor = PromptCompressor(model_name=mname, use_llmlingua2=True, device_map="cuda")
                used_model = mname
                break
            except Exception as e:
                print(f"[LLMLingua-2] Load failed for {mname}: {e}")
        if compressor is None:
            raise RuntimeError("Failed to load any LLMLingua-2 model")

        # 2건 warmup
        for sid in todo[:2]:
            full_ctx = slm_tok.decode(head_db[sid]["context_ids"], skip_special_tokens=True)
            _ = compressor.compress_prompt(
                [full_ctx], rate=keep_ratio,
                force_tokens=["\n", "User:", "Assistant:", "Passage:", "Document:"],
                chunk_end_tokens=[".", "\n"],
            )
        torch.cuda.synchronize()

        for sid in tqdm(todo, desc=f"LLMLingua-2 ({used_model.split('/')[-1]})"):
            full_ctx = slm_tok.decode(head_db[sid]["context_ids"], skip_special_tokens=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = compressor.compress_prompt(
                [full_ctx], rate=keep_ratio,
                force_tokens=["\n", "User:", "Assistant:", "Passage:", "Document:"],
                chunk_end_tokens=[".", "\n"],
            )
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            comp_txt = res["compressed_prompt"].strip()
            qwen_kept = len(slm_tok.encode(comp_txt, add_special_tokens=False))
            val = {"text": comp_txt, "kept_len": qwen_kept, "ms": round(dt_ms, 2), "model": used_model}
            cache[sid] = val
            e11.append_jsonl_cache(cache_path, sid, val)

        del compressor
        torch.cuda.empty_cache()

    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep_ratio", type=float, default=0.30)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--out_dir", default="results/external_baselines")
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
    srv_full_raw = {}
    for p in sorted(glob.glob("data/features_ext/qwen2.5-7b/[!jq]*.pt")):
        srv_full_raw.update(torch.load(p, weights_only=False))
    srv_full_judge = json.load(open("data/features_ext/qwen2.5-7b/judge_labels_llama3.1-8b.json"))

    sc_map = p14.compute_early_exit_loto_scores(df, H_full, ee_feats, k=20, seed=0)
    router_masks = {
        "C_capF+output_m64": sc_map["m64_FullCascade"] >= np.quantile(sc_map["m64_FullCascade"], 0.70),
        "C_capF+output_m8": sc_map["m8_EarlyExit"] >= np.quantile(sc_map["m8_EarlyExit"], 0.70),
    }

    union_idx = sorted(set(np.where(router_masks["C_capF+output_m64"] | router_masks["C_capF+output_m8"])[0]))
    union_sids = [df.iloc[i]["id"] for i in union_idx]
    print(f"[Exp 18] m=64 & m=8 오프로딩 합집합: {len(union_sids)}건")

    slm_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")

    # 1) LLMLingua-2 압축 실행 (GPU)
    llml2_cache = run_llmlingua2_batch(union_sids, head_db, slm_tok, keep_ratio=args.keep_ratio)

    # 2) 모든 압축 방법 텍스트 및 오버헤드 준비
    srv_model = "Qwen/Qwen2.5-7B-Instruct"
    judge_model = "meta-llama/Llama-3.1-8B-Instruct"
    srv_cache_path = "data/api_cache/e2e_server_Qwen2.5-7B-Instruct.jsonl"
    jcache_path = "data/api_cache/e2e_judge_Llama-3.1-8B-Instruct.jsonl"
    srv_cache = e11.load_jsonl_cache(srv_cache_path)
    jcache = e11.load_jsonl_cache(jcache_path)

    def make_srv_key(ctx, query):
        prompt = f"Context:\n{ctx}\n\n{query}"
        return hashlib.sha256(f"local::{srv_model}::{prompt}".encode("utf-8")).hexdigest()

    def make_jkey(sid, resp):
        return hashlib.sha256(f"{judge_model}::{sid}::{resp}".encode("utf-8")).hexdigest()

    methods = [
        "Ext_Random",
        "Ext_Recency",
        "Ext_LeadTail",
        "Ext_LLMLingua2",
        "C0_base",
        "late5_c_uniform",
        "midlate_c_topk4",
        "Full_Context",
    ]

    comp_records = {}  # (method, sid) -> (ckey, kept_len, comp_ms)
    server_jobs = []

    for pos, sid in enumerate(tqdm(union_sids, desc="Build baseline payloads")):
        crec = head_db[sid]
        qtxt = crec["query_text"]
        for m in ["Ext_Random", "Ext_Recency", "Ext_LeadTail"]:
            txt, kl, dt_ms = compress_heuristic(m, crec, args.keep_ratio, slm_tok, seed=42 + pos)
            ckey = make_srv_key(txt, qtxt)
            comp_records[(m, sid)] = (ckey, kl, dt_ms)
            server_jobs.append((ckey, txt, qtxt))

        # LLMLingua-2
        l2 = llml2_cache[sid]
        ckey = make_srv_key(l2["text"], qtxt)
        comp_records[("Ext_LLMLingua2", sid)] = (ckey, l2["kept_len"], l2["ms"])
        server_jobs.append((ckey, l2["text"], qtxt))

        # Shared Prefill 내부 방법 (참고 비교용 — 대부분 이미 캐시됨!)
        for m, sc_raw in [
            ("C0_base", c0_db[sid]["w_base"].float()),
            ("late5_c_uniform", crec["late5"]["c_uniform"].float()),
            ("midlate_c_topk4", crec["midlate"]["c_topk4"].float()),
        ]:
            t0 = time.perf_counter()
            txt, kl = e11.compress_sample(crec, c03.minmax_norm(sc_raw), args.keep_ratio, slm_tok)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ckey = make_srv_key(txt, qtxt)
            comp_records[(m, sid)] = (ckey, kl, dt_ms)
            server_jobs.append((ckey, txt, qtxt))

    # 3) Qwen2.5-7B-Instruct 서버 추론 (기존 캐시 재사용)
    e11.generate_server_responses(srv_model, server_jobs, srv_cache, srv_cache_path, batch_size=args.batch_size, max_new_tokens=64)

    # 4) Llama-3.1-8B-Instruct Judge 채점 (기존 캐시 재사용)
    all_pairs = set()
    for (m, sid), (ckey, _, _) in comp_records.items():
        all_pairs.add((sid, srv_cache[ckey]))
    judge_jobs = []
    for sid, resp in sorted(all_pairs):
        jkey = make_jkey(sid, resp)
        rr = slm_raw[sid]
        judge_jobs.append((jkey, {
            "id": sid, "dataset": rr["dataset"], "subtype": rr["subtype"],
            "query": rr["query"], "answers": rr["answers"], "local_pred": resp,
        }))
    e11.judge_responses(judge_model, judge_jobs, jcache, jcache_path)

    # 5) 집계 및 McNemar 유의성 검정
    valid_m = ~df.evidence_lost.to_numpy()
    local_j = df.judge.to_numpy(dtype=float)
    local_f1 = np.array([slm_raw[s]["local_f1"] for s in df.id], dtype=float)
    orig_lens = np.array([head_db[s]["context_len"] for s in df.id], dtype=float)
    tot_orig = float(orig_lens.sum())

    sum_rows, fam_rows = [], []
    routed_preds = {}  # (rname, method) -> np.array(N_routed)

    for rname, mask in router_masks.items():
        r_idx = np.where(mask)[0]
        for m in methods:
            sys_j = local_j.copy()
            sys_f1 = local_f1.copy()
            kept_l, comp_ms_l = [], []
            for idx in r_idx:
                sid = df.iloc[idx]["id"]
                if m == "Full_Context":
                    sys_j[idx] = srv_full_judge[sid]["judge"]
                    sys_f1[idx] = srv_full_raw[sid]["local_f1"]
                    kept_l.append(orig_lens[idx])
                    comp_ms_l.append(0.0)
                else:
                    ckey, kl, cms = comp_records[(m, sid)]
                    resp = srv_cache[ckey]
                    sys_j[idx] = jcache[make_jkey(sid, resp)]["judge"]
                    sys_f1[idx] = compute_token_f1(resp, slm_raw[sid]["answers"])
                    kept_l.append(kl)
                    comp_ms_l.append(cms)

            routed_preds[(rname, m)] = sys_j[mask].copy()
            sum_kept = float(np.sum(kept_l))
            sum_orig_r = float(orig_lens[mask].sum())
            row = {
                "Router": rname,
                "Method": m,
                "Routed_N": len(r_idx),
                "Eff_KeepRatio": round(sum_kept / sum_orig_r, 4),
                "Server_Tok_Pct": round(100.0 * sum_kept / tot_orig, 3),
                "Comp_Overhead_ms": round(float(np.mean(comp_ms_l)), 2),
                "Sys_JudgeAcc_all": round(float(sys_j.mean()), 4),
                "Sys_JudgeAcc_valid": round(float(sys_j[valid_m].mean()), 4),
                "Sys_F1_valid": round(float(sys_f1[valid_m].mean()), 4),
                "Routed_ServerAcc": round(float(sys_j[mask].mean()), 4),
                "Routed_Correct_N": int(sys_j[mask].sum()),
            }
            for fam in ["dialog", "multihop", "singledoc", "longmem"]:
                fm = (df.family.to_numpy() == fam) & valid_m
                row[f"Acc_{fam}"] = round(float(sys_j[fm].mean()), 4)
                fam_rows.append({
                    "Router": rname, "Method": m, "Family": fam,
                    "Sys_JudgeAcc": round(float(sys_j[fm].mean()), 4),
                    "Routed_ServerAcc": round(float(sys_j[fm & mask].mean()), 4),
                })
            sum_rows.append(row)

    df_sum = pd.DataFrame(sum_rows)
    df_fam = pd.DataFrame(fam_rows)

    # Paired win/loss & McNemar exact p-value vs midlate_c_topk4
    pw, pl, pmc = [], [], []
    for _, rr in df_sum.iterrows():
        rn, m = rr["Router"], rr["Method"]
        ours = routed_preds[(rn, "midlate_c_topk4")]
        other = routed_preds[(rn, m)]
        w = int(((ours == 1) & (other == 0)).sum())
        l = int(((ours == 0) & (other == 1)).sum())
        pval = float(binomtest(w, w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
        pw.append(w)
        pl.append(l)
        pmc.append(round(pval, 4))
    df_sum["Ours_Win_vs_Method"] = pw
    df_sum["Ours_Loss_vs_Method"] = pl
    df_sum["McNemar_p"] = pmc

    out_s = os.path.join(args.out_dir, "compression_baselines_summary.csv")
    out_f = os.path.join(args.out_dir, "compression_baselines_family.csv")
    df_sum.to_csv(out_s, index=False)
    df_fam.to_csv(out_f, index=False)

    print("\n=== [Exp 18] External Compression Baselines vs midlate:c_topk4 (keep=30%) ===")
    print(df_sum.to_string(index=False))
    print(f"\n[Saved] {out_s}\n[Saved] {out_f}")


if __name__ == "__main__":
    main()
