#!/usr/bin/env python3
"""
[Step 2-A] 다양 과제 벤치마크(1,030건)용 C0~C3 토큰 압축 점수 추출 (prefill-only, lastrow 어텐션)
- data/features_ext/qwen2.5-3b/ 에 없는 context_ids, turn_spans, w_base, c_seq, c_topdown 만 빠르게 추출
- 디코딩 없이 1회 prefill만 수행하므로 RTX 4090에서 ~1-2분 소요
"""
import argparse
import importlib.util
import json
import os
import sys

import torch
import torch.nn.functional as F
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


class CompressionScoreRunner(fx02.ConflictAwareSharedPrefillRunner):
    @torch.no_grad()
    def run_scores(self, sample, max_ctx=8192):
        L = self.num_layers
        ctx_ids, turn_spans = self._tokenize_turns_with_spans(sample["turns"], max_ctx)
        n = len(ctx_ids)
        prefix_ids, suffix_ids = self._chat_wrap_ids(sample["query"])
        P = len(prefix_ids)
        ctx_sl = slice(P, P + n)
        ids = torch.tensor([prefix_ids + ctx_ids + suffix_ids], device=self.device)

        needed = {L - 1} | {self.late_layers[k] - 1 for k in range(1, len(self.late_layers))}
        attn_last = [None] * L
        raw = {}
        hooks = []
        for li in needed:
            def _h(m, i, o, li=li):
                attn_last[li] = o[1][0, :, -1, :].float()  # [H, T]
            hooks.append(self.model.model.layers[li].self_attn.register_forward_hook(_h))

        def _lh(m, i, o):
            hs_ = o[0] if isinstance(o, tuple) else o
            raw["h"] = hs_[0, -1, :].detach().clone()
        hooks.append(self.model.model.layers[L - 1].register_forward_hook(_lh))

        try:
            out = self.model(input_ids=ids, output_hidden_states=True, use_cache=False, logits_to_keep=1)
        finally:
            for h in hooks:
                h.remove()

        hs = out.hidden_states
        deltas = []
        for l in self.late_layers:
            is_last = (l == L)
            h_curr = raw["h"] if is_last else hs[l][0, -1, :]
            deltas.append((h_curr - hs[l - 1][0, -1, :]).float())
        d_layer_list = [
            1.0 - F.cosine_similarity(deltas[k], deltas[k - 1], dim=0).item()
            for k in range(1, len(deltas))
        ]

        w_base = attn_last[L - 1][:, ctx_sl].mean(dim=0)

        if n > 1:
            seq_perturb = []
            for l in self.mid_layers:
                ctx_h = hs[l][0, ctx_sl, :].float()
                diffs = ctx_h[1:] - ctx_h[:-1]
                mean_diff = diffs.mean(dim=0, keepdim=True)
                seq_perturb.append(1.0 - F.cosine_similarity(diffs, mean_diff, dim=-1))
            c_seq = F.pad(torch.stack(seq_perturb, dim=0).mean(dim=0), (1, 0), value=0.0)
        else:
            c_seq = torch.zeros(n, device=self.device)

        d_weights = torch.tensor(d_layer_list, device=self.device, dtype=torch.float32)
        d_weights_norm = d_weights / (d_weights.sum() + 1e-8)
        c_topdown = torch.zeros(n, device=self.device, dtype=torch.float32)
        c_uniform = torch.zeros(n, device=self.device, dtype=torch.float32)
        inv_k = 1.0 / len(d_weights_norm)
        for k, weight in enumerate(d_weights_norm):
            layer_idx = self.late_layers[k + 1] - 1
            attn_vec = attn_last[layer_idx][:, ctx_sl].mean(dim=0)
            c_topdown += weight * attn_vec
            c_uniform += inv_k * attn_vec

        del out, hs, attn_last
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
            "w_base": w_base.half().cpu(),
            "c_seq": c_seq.half().cpu(),
            "c_topdown": c_topdown.half().cpu(),
            "c_uniform": c_uniform.half().cpu(),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--datasets", nargs="+", default=[
        "data/datasets/div_coqa.jsonl",
        "data/datasets/div_longmemeval.jsonl",
        "data/datasets/div_longbench.jsonl",
    ])
    ap.add_argument("--out", default="data/features_ext/qwen2.5-3b/compression_scores.pt")
    ap.add_argument("--only_ids", default=None, help="JSON list of sample IDs to extract (subset)")
    ap.add_argument("--max_ctx", type=int, default=8192)
    args = ap.parse_args()

    samples = []
    for p in args.datasets:
        with open(p, encoding="utf-8") as f:
            samples.extend(json.loads(l) for l in f)
    if args.only_ids:
        keep_ids = set(json.load(open(args.only_ids, encoding="utf-8")))
        samples = [s for s in samples if s["id"] in keep_ids]
        print(f"[Filter] only_ids={len(keep_ids)} -> matched {len(samples)} samples")

    db = torch.load(args.out, weights_only=False) if os.path.exists(args.out) else {}
    if db:
        print(f"[Resume] {len(db)}/{len(samples)}")

    x6.register_lastrow_attention()
    runner = CompressionScoreRunner(args.model, attn_impl="lastrow")

    cnt = 0
    for s in tqdm(samples, desc="Extract C0-C3 scores"):
        if s["id"] in db:
            continue
        db[s["id"]] = runner.run_scores(s, max_ctx=args.max_ctx)
        cnt += 1
        if cnt % 100 == 0:
            torch.save(db, args.out + ".tmp")
            os.replace(args.out + ".tmp", args.out)
            torch.cuda.empty_cache()

    torch.save(db, args.out + ".tmp")
    os.replace(args.out + ".tmp", args.out)
    print(f"[Done] {len(db)}건 저장 -> {args.out} | peak={torch.cuda.max_memory_allocated() / 1e9:.2f}GB")


if __name__ == "__main__":
    main()
