#!/usr/bin/env python3
"""
[Early-Exit Feature Extraction]
전체 1,030건에 대해 Qwen2.5-3B-Instruct (SDPA, bfloat16, max_new_tokens=16)로
첫 16개 디코딩 토큰의 스텝별 엔트로피, 확률, 조기 종료 여부, 부분 디코딩 텍스트를 추출한다.
저장: data/features_ext/qwen2.5-3b/q_early_exit_16.pt (q_ 접두어로 [!jq]*.pt glob에 영향 없음)
"""
import argparse
import glob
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


class EarlyExitRunner(fx02.ConflictAwareSharedPrefillRunner):
    @torch.no_grad()
    def run_early(self, sample, max_ctx=8192, max_new=16):
        ctx_ids, _ = self._tokenize_turns_with_spans(sample["turns"], max_ctx)
        prefix_ids, suffix_ids = self._chat_wrap_ids(sample["query"])
        ids = torch.tensor([prefix_ids + ctx_ids + suffix_ids], device=self.device)

        stop_ids = {self.tokenizer.eos_token_id}
        gen_eos = self.model.generation_config.eos_token_id
        stop_ids |= set(gen_eos if isinstance(gen_eos, list) else [gen_eos])
        for t in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>"]:
            if t in self.tokenizer.get_vocab():
                stop_ids.add(self.tokenizer.convert_tokens_to_ids(t))
        stop_ids.discard(None)

        out = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
        pkv = out.past_key_values
        lp0 = F.log_softmax(out.logits[0, -1, :].float(), dim=-1)
        p0 = lp0.exp()
        nt0 = int(lp0.argmax())
        gen = [nt0]
        ents = [-(p0 * lp0).sum().item()]
        probs = [p0[nt0].item()]
        del out

        cur = torch.tensor([[nt0]], device=self.device)
        for _ in range(max_new - 1):
            if gen[-1] in stop_ids:
                break
            so = self.model(input_ids=cur, past_key_values=pkv, use_cache=True)
            pkv = so.past_key_values
            lp = F.log_softmax(so.logits[0, -1, :].float(), dim=-1)
            nt = int(lp.argmax())
            ents.append(-(lp.exp() * lp).sum().item())
            probs.append(lp[nt].exp().item())
            gen.append(nt)
            cur = torch.tensor([[nt]], device=self.device)
        del pkv

        hit_stop = gen[-1] in stop_ids
        body_idx = [i for i, t in enumerate(gen) if t not in stop_ids]
        body_ids = [gen[i] for i in body_idx]
        body_ents = [ents[i] for i in body_idx]
        body_probs = [probs[i] for i in body_idx]

        prefix_texts = {}
        for m in [1, 2, 4, 8, 16]:
            prefix_texts[m] = self.tokenizer.decode(body_ids[:m], skip_special_tokens=True).strip()

        return {
            "id": sample["id"],
            "body_ids": body_ids,
            "body_ents": body_ents,
            "body_probs": body_probs,
            "stopped_within_16": bool(hit_stop),
            "n_steps_decoded": len(gen),
            "n_body_tokens": len(body_ids),
            "prefix_texts": prefix_texts,
        }


def verify_against_full(ee_db, feat_dir):
    raw = {}
    for p in sorted(glob.glob(os.path.join(feat_dir, "[!jq]*.pt"))):
        raw.update(torch.load(p, weights_only=False))
    match = 0
    total = 0
    for sid, rec in ee_db.items():
        if sid not in raw:
            continue
        total += 1
        full_pred = raw[sid]["local_pred"].strip()
        p16 = rec["prefix_texts"][16].strip()
        if full_pred.startswith(p16[: min(20, len(p16))]) or p16 == full_pred:
            match += 1
    print(f"[Sanity] Early-Exit prefix vs stored local_pred 일치: {match}/{total} ({100.0 * match / max(1, total):.1f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--datasets", nargs="+", default=[
        "data/datasets/div_coqa.jsonl",
        "data/datasets/div_longmemeval.jsonl",
        "data/datasets/div_longbench.jsonl",
    ])
    ap.add_argument("--out", default="data/features_ext/qwen2.5-3b/q_early_exit_16.pt")
    ap.add_argument("--feat_dir", default="data/features_ext/qwen2.5-3b")
    ap.add_argument("--max_ctx", type=int, default=8192)
    ap.add_argument("--max_new", type=int, default=16)
    args = ap.parse_args()

    samples = []
    for p in args.datasets:
        with open(p, encoding="utf-8") as f:
            samples.extend(json.loads(l) for l in f)

    db = torch.load(args.out, weights_only=False) if os.path.exists(args.out) else {}
    if db:
        print(f"[Resume] {len(db)}/{len(samples)}")

    runner = EarlyExitRunner(args.model, attn_impl="sdpa")
    cnt = 0
    for s in tqdm(samples, desc="Extract Early-Exit (m<=16)"):
        if s["id"] in db:
            continue
        db[s["id"]] = runner.run_early(s, max_ctx=args.max_ctx, max_new=args.max_new)
        cnt += 1
        if cnt % 100 == 0:
            torch.save(db, args.out + ".tmp")
            os.replace(args.out + ".tmp", args.out)
            torch.cuda.empty_cache()

    torch.save(db, args.out + ".tmp")
    os.replace(args.out + ".tmp", args.out)
    print(f"[Done] {len(db)}건 저장 -> {args.out} | peak={torch.cuda.max_memory_allocated() / 1e9:.2f}GB")
    verify_against_full(db, args.feat_dir)


if __name__ == "__main__":
    main()
