#!/usr/bin/env python3
"""
[Analysis-2] 역분석용 확장 피처 추출 (1회 Shared Prefill + KV 디코딩)
기존 R0~R3 신호(02와 동일 정의)에 더해 다음을 함께 저장한다.
  - 내부/레이어: 전 레이어 logit-lens(entropy, top1, margin, KL(final||layer), final-top1 일치),
                 레이어별 delta norm / 연속 delta cosine, commit layer
  - 내부/어텐션: 전 레이어 마지막 위치 어텐션의 prefix/context/query 질량, context 내 정규화 엔트로피·peak,
                 후반 레이어 평균 기준 턴 단위 분포(엔트로피, 최대 턴의 상대 위치, 최근 25% 질량)
  - 출력: 생성 길이, 토큰별 확률/엔트로피 통계, 최대 길이 도달 여부
  - 입력: 컨텍스트/원문 토큰 길이, 잘림 비율, 턴 수, 질의 길이
  - hidden: 지정 레이어 마지막 위치 hidden state (fp16)
  - 분석용 메타(라우팅 피처 아님): 정답 문자열이 원문/유지된 컨텍스트에 존재하는지
"""
import argparse
import importlib.util
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from tqdm import tqdm

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_here)
from metrics import compute_em, compute_token_f1, normalize_answer  # noqa: E402

_spec = importlib.util.spec_from_file_location("fx02", os.path.join(_here, "02_extract_features.py"))
fx02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx02)

HIDDEN_FRACS = [k / 9 for k in range(1, 10)]  # 레이어 깊이 비율 (36층 모델에서 4,8,...,36)


def hidden_save_layers(num_layers):
    return [max(1, round(num_layers * f)) for f in HIDDEN_FRACS]


def register_lastrow_attention():
    """출력은 SDPA로 계산하고, 어텐션 가중치는 마지막 query 행만 계산해 반환하는 커스텀 어텐션.
    eager의 [B,H,T,T] 전체 행렬을 만들지 않으므로 7~8B 모델도 8192 토큰에서 24GB 내 동작한다.
    반환 가중치 shape: [B, H, 1, T] (마지막 행) -> hook의 out[1][0, :, -1, :] 인덱싱이 그대로 동작."""
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    def lastrow_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        attn_out, _ = sdpa_attention_forward(module, query, key, value, attention_mask,
                                             scaling=scaling, dropout=dropout, **kwargs)
        k = repeat_kv(key, module.num_key_value_groups)
        sc = scaling if scaling is not None else query.shape[-1] ** -0.5
        if os.environ.get("LASTROW_BF16_SCORES") == "1":  # eager와 동일한 bf16 점수 계산 (검증용)
            w = (torch.matmul(query[:, :, -1:, :], k.transpose(2, 3)) * sc).float()
        else:
            w = torch.matmul(query[:, :, -1:, :].float(), k.float().transpose(2, 3)) * sc
        if attention_mask is not None:
            m = attention_mask[..., -1:, :k.shape[-2]]
            w = w.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else w + m.float()
        return attn_out, torch.softmax(w, dim=-1)

    AttentionInterface.register("lastrow", lastrow_attention)
    AttentionMaskInterface.register("lastrow", sdpa_mask)


class ExtendedRunner(fx02.ConflictAwareSharedPrefillRunner):

    def _dist_feats(self, logits, final_logp, final_top1):
        logp = F.log_softmax(logits.float(), dim=-1)
        p = logp.exp()
        top = torch.topk(p, 2)
        return {
            "ent": -(p * logp).sum().item(),
            "top1": top.values[0].item(),
            "margin": (top.values[0] - top.values[1]).item(),
            "kl_final": (final_logp.exp() * (final_logp - logp)).sum().item(),
            "agree": float(top.indices[0].item() == final_top1),
        }

    @torch.no_grad()
    def run_ext(self, sample, max_ctx=8192, max_new=64, f1_threshold=0.5):
        L = self.num_layers
        ctx_ids, turn_spans = self._tokenize_turns_with_spans(sample["turns"], max_ctx)
        full_ids, _ = self._tokenize_turns_with_spans(sample["turns"], 10 ** 9)
        n = len(ctx_ids)
        prefix_ids, suffix_ids = self._chat_wrap_ids(sample["query"])
        P = len(prefix_ids)
        ctx_sl = slice(P, P + n)
        ids = torch.tensor([prefix_ids + ctx_ids + suffix_ids], device=self.device)

        attn_last = [None] * L
        raw = {}
        hooks = []
        for li in range(L):
            def _h(m, i, o, li=li):
                attn_last[li] = o[1][0, :, -1, :].float()  # [H, T]
            hooks.append(self.model.model.layers[li].self_attn.register_forward_hook(_h))

        def _lh(m, i, o):
            hs_ = o[0] if isinstance(o, tuple) else o
            raw["h"] = hs_[0, -1, :].detach().clone()
        hooks.append(self.model.model.layers[L - 1].register_forward_hook(_lh))
        try:
            out = self.model(input_ids=ids, output_hidden_states=True, use_cache=True, logits_to_keep=1)
        finally:
            for h in hooks:
                h.remove()

        hs = out.hidden_states
        pkv = out.past_key_values
        final_logits = out.logits[0, -1, :].float()
        final_logp = F.log_softmax(final_logits, dim=-1)
        final_top1 = int(final_logits.argmax())
        feats = {}

        # ---- (A) 기존 R0~R3 (02_extract_features.py와 동일 정의) ----
        h_final = self._entropy_from_logits(out.logits[0, -1, :])
        late_ent, deltas = [], []
        for l in self.late_layers:
            is_last = (l == L)
            h_curr = raw["h"] if is_last else hs[l][0, -1, :]
            deltas.append((h_curr - hs[l - 1][0, -1, :]).float())
            normed = hs[l][0, -1, :].unsqueeze(0) if is_last else self.final_norm(h_curr.unsqueeze(0))
            late_ent.append(self._entropy_from_logits(self.lm_head(normed).squeeze(0)))
        h_late = sum(late_ent) / len(late_ent)
        d_list = [1.0 - F.cosine_similarity(deltas[k], deltas[k - 1], dim=0).item() for k in range(1, len(deltas))]
        d_conflict = sum(d_list) / len(d_list)
        w_base = attn_last[L - 1][:, ctx_sl].mean(0)
        if n > 1:
            sp = []
            for l in self.mid_layers:
                ch = hs[l][0, ctx_sl, :].float()
                diffs = ch[1:] - ch[:-1]
                sp.append(1.0 - F.cosine_similarity(diffs, diffs.mean(0, keepdim=True), dim=-1))
            c_seq = F.pad(torch.stack(sp).mean(0), (1, 0), value=0.0)
        else:
            c_seq = torch.zeros(n, device=self.device)
        r3 = h_late * torch.dot(w_base / (w_base.sum() + 1e-8), c_seq).item()
        routing = {"R0_final_entropy": h_final, "R1_d_conflict": d_conflict,
                   "R2_h_late_x_conflict": h_late * d_conflict, "R3_bottom_up": r3}
        feats.update(routing)
        feats["H_late"] = h_late

        # ---- (B) 레이어별 logit-lens / residual dynamics ----
        prev_delta = None
        agree_seq = []
        for l in range(1, L + 1):
            is_last = (l == L)
            h_raw = raw["h"] if is_last else hs[l][0, -1, :]
            normed = hs[L][0, -1, :].unsqueeze(0) if is_last else self.final_norm(h_raw.unsqueeze(0))
            d = self._dist_feats(self.lm_head(normed).squeeze(0), final_logp, final_top1)
            for k, v in d.items():
                feats[f"L{l:02d}_{k}"] = v
            agree_seq.append(d["agree"])
            h_prev = hs[l - 1][0, -1, :].float()
            delta = h_raw.float() - h_prev
            feats[f"L{l:02d}_dnorm"] = (delta.norm() / (h_prev.norm() + 1e-6)).item()
            if prev_delta is not None:
                feats[f"L{l:02d}_dcos"] = 1.0 - F.cosine_similarity(delta, prev_delta, dim=0).item()
            prev_delta = delta
        commit = L
        for l in range(L, 0, -1):
            if agree_seq[l - 1] == 1.0:
                commit = l
            else:
                break
        feats["commit_layer"] = commit / L

        # ---- (C) 어텐션 분포 ----
        late_ctx = []
        for li in range(L):
            A = attn_last[li]
            l = li + 1
            feats[f"L{l:02d}_attn_prefix"] = A[:, :P].sum(-1).mean().item()
            feats[f"L{l:02d}_attn_ctx"] = A[:, ctx_sl].sum(-1).mean().item()
            feats[f"L{l:02d}_attn_query"] = A[:, P + n:].sum(-1).mean().item()
            if n > 1:
                Ac = A[:, ctx_sl]
                Acn = Ac / (Ac.sum(-1, keepdim=True) + 1e-9)
                feats[f"L{l:02d}_attn_ctx_ent"] = (-(Acn * torch.log(Acn + 1e-12)).sum(-1).mean() / math.log(n)).item()
                feats[f"L{l:02d}_attn_ctx_peak"] = Acn.max(-1).values.mean().item()
                if l in self.late_layers:
                    late_ctx.append(Acn.mean(0))
        if late_ctx and n > 1:
            tok_dist = torch.stack(late_ctx).mean(0)
            feats["attn_recent25_mass"] = tok_dist[int(n * 0.75):].sum().item()
            feats["attn_tok_ent_late"] = (-(tok_dist * torch.log(tok_dist + 1e-12)).sum() / math.log(n)).item()
            if len(turn_spans) > 1:
                tm = torch.stack([tok_dist[s["start"]:s["end"]].sum() for s in turn_spans])
                tm = tm / (tm.sum() + 1e-9)
                feats["attn_turn_ent"] = (-(tm * torch.log(tm + 1e-12)).sum() / math.log(len(turn_spans))).item()
                feats["attn_turn_argmax_pos"] = int(tm.argmax()) / (len(turn_spans) - 1)
                feats["attn_turn_max"] = tm.max().item()

        hidden = torch.stack([hs[l][0, -1, :] for l in hidden_save_layers(L)]).half().cpu()
        del out, hs, attn_last

        # ---- (D) KV 캐시 기반 greedy 디코딩 + 출력 신호 ----
        stop_ids = {self.tokenizer.eos_token_id}
        gen_eos = self.model.generation_config.eos_token_id
        stop_ids |= set(gen_eos if isinstance(gen_eos, list) else [gen_eos])
        for t in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>"]:
            if t in self.tokenizer.get_vocab():
                stop_ids.add(self.tokenizer.convert_tokens_to_ids(t))
        stop_ids.discard(None)
        p0 = final_logp.exp()
        gen, ents, probs = [final_top1], [-(p0 * final_logp).sum().item()], [p0[final_top1].item()]
        cur = torch.tensor([[final_top1]], device=self.device)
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
        torch.cuda.empty_cache()
        body = [i for i, t in enumerate(gen) if t not in stop_ids]
        bp = [probs[i] for i in body] or [1.0]
        be = [ents[i] for i in body] or [0.0]
        feats.update({
            "out_len": len(body),
            "out_hit_max": float(gen[-1] not in stop_ids),
            "out_mean_logprob": sum(math.log(max(p, 1e-12)) for p in bp) / len(bp),
            "out_min_prob": min(bp),
            "out_first_prob": bp[0],
            "out_mean_ent": sum(be) / len(be),
            "out_max_ent": max(be),
        })

        # ---- (E) 입력 신호 ----
        qlen = len(self.tokenizer.encode(sample["query"], add_special_tokens=False))
        feats.update({
            "in_ctx_len": n,
            "in_full_len": len(full_ids),
            "in_kept_frac": n / max(1, len(full_ids)),
            "in_n_turns": len(turn_spans),
            "in_query_len": qlen,
        })

        pred = self.tokenizer.decode([gen[i] for i in body], skip_special_tokens=True).strip()
        golds = [normalize_answer(g) for g in sample["answers"] if normalize_answer(g)]
        kept_norm = normalize_answer(self.tokenizer.decode(ctx_ids))
        full_norm = normalize_answer(sample["context"])
        f1 = compute_token_f1(pred, sample["answers"])
        return {
            "id": sample["id"], "dataset": sample["dataset"], "subtype": sample.get("subtype", ""),
            "task_type": sample["task_type"], "query": sample["query"], "answers": sample["answers"],
            "local_pred": pred, "local_f1": f1, "local_em": compute_em(pred, sample["answers"]),
            "slm_correct_f1": int(f1 >= f1_threshold),
            "meta": {"gold_in_full": any(g in full_norm for g in golds),
                     "gold_in_kept": any(g in kept_norm for g in golds),
                     "truncated": n < len(full_ids)},
            "feats": feats, "hidden": hidden, "hidden_layers": hidden_save_layers(L), "num_layers": L,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--max_ctx", type=int, default=8192)
    ap.add_argument("--max_new", type=int, default=64)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--attn", default="eager", choices=["eager", "lastrow"],
                    help="eager: 원 설계 / lastrow: SDPA + 마지막 행 가중치만 계산 (대형 모델용, 값 동일)")
    args = ap.parse_args()

    samples = [json.loads(l) for l in open(args.dataset, encoding="utf-8")]
    samples = samples[args.shard::args.num_shards][:args.limit]
    db = torch.load(args.out, weights_only=False) if os.path.exists(args.out) else {}
    if db:
        print(f"[Resume] {len(db)}건")

    if args.attn == "lastrow":
        register_lastrow_attention()
    r = ExtendedRunner(args.model, attn_impl=args.attn)
    cnt = 0
    for s in tqdm(samples, desc=os.path.basename(args.out)):
        if s["id"] in db:
            continue
        try:
            db[s["id"]] = r.run_ext(s, args.max_ctx, args.max_new)
        except torch.cuda.OutOfMemoryError:
            print(f"[OOM] {s['id']}")
            torch.cuda.empty_cache()
            continue
        cnt += 1
        if cnt % 25 == 0:
            torch.save(db, args.out + ".tmp")
            os.replace(args.out + ".tmp", args.out)
    torch.save(db, args.out + ".tmp")
    os.replace(args.out + ".tmp", args.out)
    print(f"[Done] {len(db)}건 -> {args.out} | peak={torch.cuda.max_memory_allocated() / 1e9:.1f}GB")


if __name__ == "__main__":
    main()
