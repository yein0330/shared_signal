#!/usr/bin/env python3
"""
[Axis A & B Feature Extraction]
전체 1,030건에 대해 prefill-only(lastrow 어텐션, bfloat16, 디코딩 생략)로
두 레이어 구간(late5, midlate)의 헤드 선별 압축 점수(c_uniform, c_topk2, c_topk4, c_sharp)와
문맥 분산도 통계(disp_entropy, disp_tail_mass, mean_ctx_mass)를 추출한다.
저장: data/compression_scores/qwen2.5-3b_head_v3.pt (기존 파일 절대 덮어쓰지 않음)
"""
import argparse
import importlib.util
import json
import math
import os
import sys

import torch
from tqdm import tqdm

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_here)


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


fx02 = _load("fx02", "02_extract_features.py")
x6 = _load("x6", "06_extract_extended_features.py")


class HeadScoreRunner(fx02.ConflictAwareSharedPrefillRunner):
    def _band_scores_and_stats(self, attn_list, n):
        """
        attn_list: list of [H, n] float32 GPU tensors (one per layer in band).
        Returns:
          scores: dict of [n] float32 CPU tensors (c_uniform, c_topk2, c_topk4, c_sharp)
          stats: dict of float scalars (disp_entropy, disp_tail_mass, mean_ctx_mass)
        """
        eps = 1e-12
        denom = math.log(max(n, 2))
        K_layers = len(attn_list)
        inv_k = 1.0 / K_layers

        c_uniform = torch.zeros(n, device=self.device, dtype=torch.float32)
        c_topk2 = torch.zeros(n, device=self.device, dtype=torch.float32)
        c_topk4 = torch.zeros(n, device=self.device, dtype=torch.float32)

        sharp_num = torch.zeros(n, device=self.device, dtype=torch.float32)
        sharp_den = 0.0
        mass_sum = 0.0
        head_count = 0

        for A in attn_list:
            # A: [H, n] float32
            H = A.shape[0]
            c_uniform += inv_k * A.mean(dim=0)
            c_topk2 += inv_k * torch.topk(A, k=min(2, H), dim=0).values.mean(dim=0)
            c_topk4 += inv_k * torch.topk(A, k=min(4, H), dim=0).values.mean(dim=0)

            m = A.sum(dim=-1)  # [H]
            p = A / (m.unsqueeze(-1) + eps)  # [H, n]
            ent_h = -(p * torch.log(p.clamp_min(eps))).sum(dim=-1)  # [H]
            s = torch.clamp(1.0 - ent_h / denom, min=0.0)  # [H]
            g = m * s  # [H]

            sharp_num += (g.unsqueeze(-1) * p).sum(dim=0)
            sharp_den += g.sum().item()
            mass_sum += m.sum().item()
            head_count += H

        c_sharp = sharp_num / (sharp_den + eps)

        # 분산도 스칼라 (c_uniform 정규화 분포 기준)
        p_u = c_uniform / (c_uniform.sum() + eps)
        disp_entropy = float(
            max(0.0, min(1.0, (-(p_u * torch.log(p_u.clamp_min(eps))).sum().item()) / denom))
        )
        k10 = max(1, int(math.ceil(0.10 * n)))
        top10_mass = torch.topk(p_u, k=min(k10, n)).values.sum().item()
        disp_tail_mass = float(max(0.0, min(1.0, 1.0 - top10_mass)))
        mean_ctx_mass = float(mass_sum / max(1, head_count))

        scores = {
            "c_uniform": c_uniform.cpu(),
            "c_topk2": c_topk2.cpu(),
            "c_topk4": c_topk4.cpu(),
            "c_sharp": c_sharp.cpu(),
        }
        stats = {
            "disp_entropy": disp_entropy,
            "disp_tail_mass": disp_tail_mass,
            "mean_ctx_mass": mean_ctx_mass,
        }
        return scores, stats

    @torch.no_grad()
    def run_head_scores(self, sample, max_ctx=8192):
        L = self.num_layers
        # 10_extract_compression_scores.py의 c_uniform과 완전히 동일한 5개 레이어 (0-indexed)
        late5_idx = [self.late_layers[k + 1] - 1 for k in range(len(self.late_layers) - 1)]
        # 중후반 구간 [int(0.5 * L) .. L - 2] (36층 기준 18..34, 마지막 출력 레이어 35 제외)
        midlate_idx = list(range(int(0.5 * L), L - 1))
        needed = sorted(set(late5_idx) | set(midlate_idx))

        ctx_ids, turn_spans = self._tokenize_turns_with_spans(sample["turns"], max_ctx)
        n = len(ctx_ids)
        prefix_ids, suffix_ids = self._chat_wrap_ids(sample["query"])
        P = len(prefix_ids)
        ctx_sl = slice(P, P + n)
        ids = torch.tensor([prefix_ids + ctx_ids + suffix_ids], device=self.device)

        attn_ctx = {}
        hooks = []
        for li in needed:
            def _h(m, i, o, li=li):
                attn_ctx[li] = o[1][0, :, -1, ctx_sl].float()  # [H, n]
            hooks.append(self.model.model.layers[li].self_attn.register_forward_hook(_h))

        try:
            _ = self.model(input_ids=ids, output_hidden_states=False, use_cache=False, logits_to_keep=1)
        finally:
            for h in hooks:
                h.remove()

        late5_scores, late5_stats = self._band_scores_and_stats([attn_ctx[li] for li in late5_idx], n)
        midlate_scores, midlate_stats = self._band_scores_and_stats([attn_ctx[li] for li in midlate_idx], n)
        del attn_ctx

        return {
            "id": sample["id"],
            "dataset": sample["dataset"],
            "task_type": sample["task_type"],
            "subtype": sample.get("subtype", ""),
            "context_len": n,
            "context_ids": ctx_ids,
            "turn_spans": turn_spans,
            "query_text": sample["query"],
            "answers": sample["answers"],
            "late5_layers": late5_idx,
            "midlate_layers": midlate_idx,
            "late5": late5_scores,
            "midlate": midlate_scores,
            "attn_stats": {
                "late5": late5_stats,
                "midlate": midlate_stats,
            },
        }


def verify_against_existing_uniform(new_db, ref_path):
    if not os.path.exists(ref_path):
        print(f"[Verify] 참고 파일 없음 ({ref_path}) -> 스킵")
        return
    ref_db = torch.load(ref_path, weights_only=False)
    common = [sid for sid in ref_db if sid in new_db]
    max_diff_fp16 = 0.0
    max_diff_fp32 = 0.0
    for sid in common:
        new_u = new_db[sid]["late5"]["c_uniform"]  # float32
        ref_u = ref_db[sid]["c_uniform"]           # saved as float16 in 10_extract_compression_scores.py
        d16 = (new_u.half().float() - ref_u.float()).abs().max().item()
        d32 = (new_u - ref_u.float()).abs().max().item()
        if d16 > max_diff_fp16:
            max_diff_fp16 = d16
        if d32 > max_diff_fp32:
            max_diff_fp32 = d32
    print(f"[Verify late5:c_uniform vs {ref_path}] N={len(common)} | "
          f"max_abs_diff(fp16-matched)={max_diff_fp16:.2e} | max_abs_diff(fp32 vs fp16-saved)={max_diff_fp32:.2e}")
    assert max_diff_fp16 < 1e-6, f"late5:c_uniform mismatch! max_diff_fp16={max_diff_fp16}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--datasets", nargs="+", default=[
        "data/datasets/div_coqa.jsonl",
        "data/datasets/div_longmemeval.jsonl",
        "data/datasets/div_longbench.jsonl",
    ])
    ap.add_argument("--out", default="data/compression_scores/qwen2.5-3b_head_v3.pt")
    ap.add_argument("--ref_uniform", default="data/compression_scores/qwen2.5-3b_routed_with_uniform.pt")
    ap.add_argument("--max_ctx", type=int, default=8192)
    args = ap.parse_args()

    samples = []
    for p in args.datasets:
        with open(p, encoding="utf-8") as f:
            samples.extend(json.loads(l) for l in f)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    db = torch.load(args.out, weights_only=False) if os.path.exists(args.out) else {}
    if db:
        print(f"[Resume] {len(db)}/{len(samples)}")

    x6.register_lastrow_attention()
    runner = HeadScoreRunner(args.model, attn_impl="lastrow")
    L = runner.num_layers
    late5_idx = [runner.late_layers[k + 1] - 1 for k in range(len(runner.late_layers) - 1)]
    midlate_idx = list(range(int(0.5 * L), L - 1))
    print(f"[Bands] L={L} | late5={late5_idx} ({len(late5_idx)}층) | midlate={midlate_idx[0]}..{midlate_idx[-1]} ({len(midlate_idx)}층)")

    cnt = 0
    for s in tqdm(samples, desc="Extract head v3 scores"):
        if s["id"] in db:
            continue
        db[s["id"]] = runner.run_head_scores(s, max_ctx=args.max_ctx)
        cnt += 1
        if cnt % 100 == 0:
            torch.save(db, args.out + ".tmp")
            os.replace(args.out + ".tmp", args.out)
            torch.cuda.empty_cache()

    torch.save(db, args.out + ".tmp")
    os.replace(args.out + ".tmp", args.out)
    print(f"[Done] {len(db)}건 저장 -> {args.out} | peak={torch.cuda.max_memory_allocated() / 1e9:.2f}GB")
    verify_against_existing_uniform(db, args.ref_uniform)


if __name__ == "__main__":
    main()
