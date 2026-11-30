#!/usr/bin/env python3
"""
[PRO 6000 70B Handoff Exporter]
현재 RTX 4090에서 추출 완료된 Qwen2.5-3B 피처/라우터/압축문맥(LLMLingua-2 포함)을
단일 경량 gzip 번들(data/handoff_70b/)로 내보낸다.
-> RTX PRO 6000에서는 1.1GB .pt 파일 없이 이 번들만으로 70B 서버 추론 + Judge 평가를 1커맨드로 바로 실행 가능!
"""
import argparse
import glob
import gzip
import hashlib
import importlib.util
import json
import os
import sys
import warnings

import numpy as np
import torch
from transformers import AutoTokenizer

warnings.filterwarnings("ignore")
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_here)


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


c03 = _load("c03", "03_ablation_and_compress.py")
ra08 = _load("ra08", "08_reverse_signal_analysis.py")
e11 = _load("e11", "11_e2e_new_routing_eval.py")
p14 = _load("p14", "14b_pareto_frontier_eval.py")
e18 = _load("e18", "18_external_compression_baselines.py")


def prompt_hash(ctx, query):
    return hashlib.sha256(f"{ctx}\n<<<Q>>>\n{query}".encode("utf-8")).hexdigest()[:24]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/handoff_70b")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df, hid_full = ra08.load("data/features_ext/qwen2.5-3b/[!jq]*.pt", "data/features_ext/qwen2.5-3b/judge_labels_llama3.1-8b.json")
    H_full = np.stack([hid_full[s] for s in df.id])
    ee_db = torch.load("data/features_ext/qwen2.5-3b/q_early_exit_16.pt", weights_only=False)
    ee_feats = p14.build_early_exit_features(df, ee_db)
    head_db = torch.load("data/compression_scores/qwen2.5-3b_head_v3.pt", weights_only=False)
    c0_db = torch.load("data/compression_scores/qwen2.5-3b.pt", weights_only=False)
    sv_db = torch.load("data/external_routing_features/qwen2.5-3b_selfverify.pt", weights_only=False)
    llml2_cache = e11.load_jsonl_cache("data/api_cache/llmlingua2_compressed_r30.jsonl")

    slm_raw = {}
    for p in sorted(glob.glob("data/features_ext/qwen2.5-3b/[!jq]*.pt")):
        slm_raw.update(torch.load(p, weights_only=False))

    slm_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")

    # 1) 주요 라우터 점수 산출 (기존 14b/18/19와 100% 동일한 seed=0, k=20 LOTO)
    ee_scores = p14.compute_early_exit_loto_scores(df, H_full, ee_feats, k=20, seed=0)
    rng_rand = np.random.default_rng(42)
    routers = {
        "Random": rng_rand.random(len(df)),
        "R0_final_entropy": df["R0_final_entropy"].to_numpy(dtype=float),
        "SelfVerify_Post": np.array([sv_db["scores"][s]["post"] for s in df.id], dtype=float),
        "probe_full_m0": ee_scores["m0_ZeroDecode"],
        "C_capF+output_m8": ee_scores["m8_EarlyExit"],
        "C_capF+output_m16": ee_scores["m16_EarlyExit"],
        "C_capF+output_m64": ee_scores["m64_FullCascade"],
    }

    # 2) 샘플 메타데이터 + 1,030건 전체 Full_Context 프롬프트 등록
    unique_prompts = {}  # pkey -> {pkey, sid, context, query, kept_len}
    samples_meta = []

    def reg_prompt(sid, ctx, query, kept_len):
        pk = prompt_hash(ctx, query)
        if pk not in unique_prompts:
            unique_prompts[pk] = {
                "pkey": pk, "sid": sid, "context": ctx, "query": query, "kept_len": int(kept_len)
            }
        return pk

    for i, row in df.iterrows():
        sid = row["id"]
        crec = head_db[sid]
        rr = slm_raw[sid]
        full_ctx = slm_tok.decode(crec["context_ids"], skip_special_tokens=True)
        pk_full = reg_prompt(sid, full_ctx, crec["query_text"], crec["context_len"])
        samples_meta.append({
            "idx": int(i),
            "id": sid,
            "dataset": rr["dataset"],
            "subtype": rr["subtype"],
            "task": row["task"],
            "family": row["family"],
            "valid": bool(not row["evidence_lost"]),
            "orig_len": int(crec["context_len"]),
            "local_out_len": int(row["out_len"]),
            "query": crec["query_text"],
            "answers": [str(a) for a in crec["answers"]],
            "local_pred": rr["local_pred"],
            "local_f1": float(rr["local_f1"]),
            "local_judge_llama8b": int(row["judge"]),
            "full_pkey": pk_full,
            "router_scores": {rn: float(sc[i]) for rn, sc in routers.items()},
        })

    # 3) 압축 플랜 정의 및 고유 압축 프롬프트 등록
    plans = []

    def add_plan(name, router_name, offload, method, keep_ratio):
        sc = routers[router_name]
        mask = sc >= np.quantile(sc, 1.0 - offload)
        r_idx = np.where(mask)[0].tolist()
        mapping = {}  # str(idx) -> [pkey, kept_len]
        for pos, idx in enumerate(r_idx):
            sid = df.iloc[idx]["id"]
            crec = head_db[sid]
            qtxt = crec["query_text"]
            if method == "Full_Context":
                pk = samples_meta[idx]["full_pkey"]
                kl = crec["context_len"]
            elif method == "midlate_c_topk4":
                sc1d = c03.minmax_norm(crec["midlate"]["c_topk4"].float())
                txt, kl = e11.compress_sample(crec, sc1d, keep_ratio, slm_tok)
                pk = reg_prompt(sid, txt, qtxt, kl)
            elif method == "late5_c_uniform":
                sc1d = c03.minmax_norm(crec["late5"]["c_uniform"].float())
                txt, kl = e11.compress_sample(crec, sc1d, keep_ratio, slm_tok)
                pk = reg_prompt(sid, txt, qtxt, kl)
            elif method == "C0_base":
                sc1d = c03.minmax_norm(c0_db[sid]["w_base"].float())
                txt, kl = e11.compress_sample(crec, sc1d, keep_ratio, slm_tok)
                pk = reg_prompt(sid, txt, qtxt, kl)
            elif method == "Ext_LeadTail":
                txt, kl = e18.compress_lead_tail(crec, keep_ratio, slm_tok)
                pk = reg_prompt(sid, txt, qtxt, kl)
            elif method == "Ext_LLMLingua2":
                if sid not in llml2_cache:
                    continue
                l2 = llml2_cache[sid]
                txt, kl = l2["text"], l2["kept_len"]
                pk = reg_prompt(sid, txt, qtxt, kl)
            else:
                raise ValueError(method)
            mapping[str(idx)] = [pk, int(kl)]
        plans.append({
            "name": name, "router": router_name, "offload": offload,
            "method": method, "keep_ratio": keep_ratio, "routed_map": mapping,
        })

    # (A) 2D Server-Token Pareto on Main Cascade (m=64): offload in {0.15, 0.20, 0.30, 0.40} x keep in {0.20, 0.30, 0.40}
    for off in [0.15, 0.20, 0.30, 0.40]:
        for kr in [0.20, 0.30, 0.40]:
            add_plan(f"Cas64_off{int(off*100)}_topk4_k{int(kr*100)}", "C_capF+output_m64", off, "midlate_c_topk4", kr)

    # (B) Early-Exit Pareto at 30% offload (m=0, 8, 16, 64) with midlate_c_topk4 k=30%
    for rn, tag in [
        ("probe_full_m0", "EE_m0"),
        ("C_capF+output_m8", "EE_m8"),
        ("C_capF+output_m16", "EE_m16"),
    ]:
        add_plan(f"{tag}_off30_topk4_k30", rn, 0.30, "midlate_c_topk4", 0.30)

    # (C) Compression Baselines at 30% offload on m=64 & m=8 (keep=30%)
    for rn, tag in [("C_capF+output_m64", "Cas64"), ("C_capF+output_m8", "EE_m8")]:
        for mth in ["C0_base", "late5_c_uniform", "Ext_LeadTail", "Ext_LLMLingua2"]:
            add_plan(f"{tag}_off30_{mth}_k30", rn, 0.30, mth, 0.30)

    # (D) External Routing Baselines at 30% offload (midlate_c_topk4 k=30%)
    for rn in ["Random", "R0_final_entropy", "SelfVerify_Post"]:
        add_plan(f"Route_{rn}_off30_topk4_k30", rn, 0.30, "midlate_c_topk4", 0.30)

    # 4) 저장 (gzip JSONL + manifest JSON)
    prompts_gz = os.path.join(args.out_dir, "unique_prompts_70b.jsonl.gz")
    with gzip.open(prompts_gz, "wt", encoding="utf-8") as f:
        for rec in unique_prompts.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest_gz = os.path.join(args.out_dir, "manifest_70b.json.gz")
    with gzip.open(manifest_gz, "wt", encoding="utf-8") as f:
        json.dump({"samples": samples_meta, "plans": plans}, f, ensure_ascii=False)

    sz_p = os.path.getsize(prompts_gz) / 1e6
    sz_m = os.path.getsize(manifest_gz) / 1e6
    print(f"[Export Done]")
    print(f"  Unique prompts (incl. all 1030 Full Context): {len(unique_prompts)} -> {prompts_gz} ({sz_p:.2f} MB)")
    print(f"  Manifest ({len(samples_meta)} samples, {len(plans)} plans) -> {manifest_gz} ({sz_m:.2f} MB)")


if __name__ == "__main__":
    main()
