#!/usr/bin/env python3
"""
[Exp 17] O(L) SDPA Hook 구현, 수치 정합성 검증, Latency & Peak VRAM 벤치마크
- 대상 모델: Qwen/Qwen2.5-3B-Instruct (bfloat16, sdpa 유지)
- O(L) Hook:
  * L18..L34 (17개 midlate 층)의 self_attn post-forward hook에서
    마지막 토큰 1개(h_T)만 q_proj + RoPE 적용 -> past_key_values에 이미 저장된 K (GQA 반영)와
    Q_T @ K^T / sqrt(d) (shape [H_q, L])만 계산해 L x L 행렬 없이 즉시 midlate:c_topk4 누적!
  * L28 (0-indexed layer 27) post-forward hook에서 capF hidden state h_T^(28) 동시 캡처 (output_hidden_states=False!)
- 검증 1: eager(output_attentions=True) 대비 20건 수치 정합성 (max_abs_diff, mean_abs_diff, Spearman, keep=30% Jaccard/ExactMatch)
- 검증 2: L in {1024, 2048, 4096, 8192} (3 warmup + 10 runs) SDPA_Vanilla vs SDPA_OL_Hook vs Eager_FullAttn
- 검증 3: 실제 벤치마크 50건 층화 추출로 m in {0, 2, 8, 16, 64} 실제 Edge Wall-Clock Latency(ms) 실측
"""
import argparse
import gc
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_here)


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


c03 = _load("c03", "03_ablation_and_compress.py")
fx02 = _load("fx02", "02_extract_features.py")


class SDPAOLMidlateHook:
    """
    SDPA / FlashAttention-2 백엔드를 그대로 유지한 채,
    midlate 레이어(18..34)의 마지막 토큰 어텐션 1행 O(H*L)만 계산해 c_topk4를 누적하고
    probe 레이어(L28, 0-indexed 27)의 마지막 토큰 hidden state를 캡처하는 경량 훅.
    """
    def __init__(self, model, midlate_layers=None, probe_layer_idx=27, topk=4):
        self.model = model
        L = model.config.num_hidden_layers
        self.midlate_layers = midlate_layers if midlate_layers is not None else list(range(int(0.5 * L), L - 1))
        self.probe_layer_idx = probe_layer_idx
        self.topk = topk
        self.inv_layers = 1.0 / len(self.midlate_layers)
        self.handles = []
        self.reset(None)

    def reset(self, ctx_sl=None):
        self.ctx_sl = ctx_sl
        self.c_topk4_acc = None
        self.capf_hidden = None

    def _make_attn_hook(self, layer_idx):
        def hook(module, args, kwargs, output):
            if self.ctx_sl is None:
                return
            # kwargs 또는 positional args에서 hidden_states, position_embeddings, past_key_values 획득
            hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
            if hidden_states is None or hidden_states.shape[1] <= 1:
                return
            pos_emb = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            pkv = kwargs.get("past_key_values", args[3] if len(args) > 3 else None)

            # 1) 마지막 토큰 1개만 q_proj -> [B, H_q, 1, d] (O(1) 연산!)
            h_last = hidden_states[:, -1:, :]  # [B, 1, D]
            B = h_last.shape[0]
            q_last = module.q_proj(h_last).view(B, 1, -1, module.head_dim).transpose(1, 2)  # [B, H_q, 1, d]
            cos, sin = pos_emb
            cos_last = cos[:, -1:, :]
            sin_last = sin[:, -1:, :]
            # apply_rotary_pos_emb는 (q, k)를 받으므로 k 자리에 dummy 없이 q만 회전
            q_last, _ = apply_rotary_pos_emb(q_last, q_last[:, :1], cos_last, sin_last)

            # 2) KV 캐시에 이미 RoPE 적용되어 저장된 K [B, H_kv, T, d] 재사용 (k_proj/RoPE 재연산 0!)
            if pkv is not None:
                # transformers 4.57 DynamicCache: pkv.layers[layer_idx].keys 또는 pkv.key_cache[layer_idx]
                if hasattr(pkv, "key_cache"):
                    k_states = pkv.key_cache[layer_idx]
                else:
                    k_states = pkv.layers[layer_idx].keys
            else:
                # fallback (use_cache=False 인 경우)
                k_states = module.k_proj(hidden_states).view(B, hidden_states.shape[1], -1, module.head_dim).transpose(1, 2)
                _, k_states = apply_rotary_pos_emb(k_states, k_states, cos, sin)

            # 3) GQA-aware O(H_q * T) matmul: K 복사 없이 [H_kv, G, 1, d] @ [H_kv, 1, d, T]
            H_q = q_last.shape[1]
            H_kv = k_states.shape[1]
            G = H_q // H_kv
            q_g = q_last[0].view(H_kv, G, 1, module.head_dim)         # [H_kv, G, 1, d]
            k_g = k_states[0].unsqueeze(1).transpose(-2, -1)          # [H_kv, 1, d, T]
            # bf16 matmul 후 fp32 softmax (eager_attention_forward와 동일 정밀도)
            logits = torch.matmul(q_g, k_g).squeeze(2).reshape(H_q, -1).float() * module.scaling  # [H_q, T]
            # causal mask에서 마지막 토큰 T는 모든 이전 위치 0..T-1을 볼 수 있으므로 mask 불필요 (단일 시퀀스 기준)
            probs = F.softmax(logits, dim=-1)  # [H_q, T]

            if self.ctx_sl is not None:
                probs = probs[:, self.ctx_sl]
            k_eff = min(self.topk, H_q)
            layer_score = torch.topk(probs, k=k_eff, dim=0).values.mean(dim=0)  # [n]
            if self.c_topk4_acc is None:
                self.c_topk4_acc = self.inv_layers * layer_score
            else:
                self.c_topk4_acc.add_(layer_score, alpha=self.inv_layers)
        return hook

    def _probe_hook(self, module, args, output):
        hs = output[0] if isinstance(output, tuple) else output
        self.capf_hidden = hs[0, -1, :].detach()

    def attach(self):
        self.detach()
        for li in self.midlate_layers:
            h = self.model.model.layers[li].self_attn.register_forward_hook(
                self._make_attn_hook(li), with_kwargs=True
            )
            self.handles.append(h)
        h_p = self.model.model.layers[self.probe_layer_idx].register_forward_hook(self._probe_hook)
        self.handles.append(h_p)

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def prepare_stratified_samples(n_total=50):
    ds_files = [
        ("data/datasets/div_coqa.jsonl", 12),
        ("data/datasets/div_longmemeval.jsonl", 14),
        ("data/datasets/div_longbench.jsonl", 24),
    ]
    out = []
    for path, cnt in ds_files:
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        step = max(1, len(recs) // cnt)
        out.extend(recs[::step][:cnt])
    return out[:n_total]


def build_prompt_ids(tokenizer, sample, max_ctx=8192):
    # 02_extract_features.py와 완전히 동일한 토크나이징
    dummy = object.__new__(fx02.ConflictAwareSharedPrefillRunner)
    dummy.tokenizer = tokenizer
    ctx_ids, turn_spans = dummy._tokenize_turns_with_spans(sample["turns"], max_ctx)
    prefix_ids, suffix_ids = dummy._chat_wrap_ids(sample["query"])
    P = len(prefix_ids)
    n = len(ctx_ids)
    ids = prefix_ids + ctx_ids + suffix_ids
    return ids, ctx_ids, turn_spans, slice(P, P + n)


def verify_equivalence(model_name, samples_20, out_dir):
    print("\n=== [Verify 1] Numerical Equivalence: Eager(output_attentions=True) vs SDPA + O(L) Hook (N=20) ===")
    tok = AutoTokenizer.from_pretrained(model_name)

    # 1) Eager (output_attentions=True) — 길이 제한 2048로 OOM 방지하며 정확한 참조값 획득
    # 동시에 동일 forward에서 SDPAOLMidlateHook의 수학적 일치성(RoPE/GQA/scaling)도 검증
    m_eager = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, attn_implementation="eager"
    ).to("cuda").eval()
    L = m_eager.config.num_hidden_layers
    midlate = list(range(int(0.5 * L), L - 1))
    same_hook = SDPAOLMidlateHook(m_eager, midlate_layers=midlate, probe_layer_idx=27, topk=4)
    same_hook.attach()

    eager_scores, eager_h28, meta_list = [], [], []
    same_fwd_max_diffs, same_fwd_exacts = [], []
    with torch.no_grad():
        for s in samples_20:
            ids, ctx_ids, turn_spans, ctx_sl = build_prompt_ids(tok, s, max_ctx=2048)
            inp = torch.tensor([ids], device=m_eager.device)
            same_hook.reset(ctx_sl=ctx_sl)
            out = m_eager(input_ids=inp, output_attentions=True, output_hidden_states=True, use_cache=True, logits_to_keep=1)
            acc = torch.zeros(len(ctx_ids), device=m_eager.device, dtype=torch.float32)
            for li in midlate:
                A = out.attentions[li][0, :, -1, ctx_sl].float()  # [H, n]
                acc += torch.topk(A, k=4, dim=0).values.mean(dim=0) / len(midlate)
            s_same = same_hook.c_topk4_acc.float().cpu()
            s_eag_c = acc.cpu()
            same_fwd_max_diffs.append((s_same - s_eag_c).abs().max().item())
            if s["task_type"] == "multi_turn":
                te1, _ = c03.compress_turn_level_doc_protected(ctx_ids, turn_spans, c03.minmax_norm(s_eag_c), 0.30, tok)
                te2, _ = c03.compress_turn_level_doc_protected(ctx_ids, turn_spans, c03.minmax_norm(s_same), 0.30, tok)
            else:
                te1, _ = c03.compress_token_level_with_header_protection(ctx_ids, turn_spans, c03.minmax_norm(s_eag_c), 0.30, tok)
                te2, _ = c03.compress_token_level_with_header_protection(ctx_ids, turn_spans, c03.minmax_norm(s_same), 0.30, tok)
            same_fwd_exacts.append(float(te1 == te2))
            eager_scores.append(s_eag_c)
            # hidden_states[28] = output of layer 27 (0-indexed)
            eager_h28.append(out.hidden_states[28][0, -1, :].float().cpu())
            meta_list.append((ids, ctx_ids, turn_spans, ctx_sl, s["task_type"], s["id"]))
            del out
            torch.cuda.empty_cache()
    same_hook.detach()
    del m_eager
    gc.collect()
    torch.cuda.empty_cache()

    # 2) SDPA + O(L) Hook
    m_sdpa = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    hook = SDPAOLMidlateHook(m_sdpa, midlate_layers=midlate, probe_layer_idx=27, topk=4)
    hook.attach()

    max_diffs, mean_diffs, rhos, jaccards, exact_matches, h_diffs = [], [], [], [], [], []
    with torch.no_grad():
        for idx, (ids, ctx_ids, turn_spans, ctx_sl, task_type, sid) in enumerate(meta_list):
            inp = torch.tensor([ids], device=m_sdpa.device)
            hook.reset(ctx_sl=ctx_sl)
            _ = m_sdpa(input_ids=inp, use_cache=True, output_hidden_states=False, logits_to_keep=1)
            s_hook = hook.c_topk4_acc.float().cpu()
            s_eag = eager_scores[idx]
            diff = (s_hook - s_eag).abs()
            max_diffs.append(diff.max().item())
            mean_diffs.append(diff.mean().item())
            rhos.append(float(spearmanr(s_hook.numpy(), s_eag.numpy())[0]))
            h_diffs.append((hook.capf_hidden.float().cpu() - eager_h28[idx]).abs().max().item())

            # keep=30% 선택 토큰 집합 비교
            n = len(ctx_ids)
            k30 = max(1, int(n * 0.30))
            set_e = set(torch.topk(s_eag, k=k30).indices.tolist())
            set_h = set(torch.topk(s_hook, k=k30).indices.tolist())
            jacc = len(set_e & set_h) / max(1, len(set_e | set_h))
            jaccards.append(jacc)
            # 실제 압축 텍스트 Exact Match
            crec = {"context_ids": ctx_ids, "turn_spans": turn_spans, "task_type": task_type}
            if task_type == "multi_turn":
                t_e, _ = c03.compress_turn_level_doc_protected(ctx_ids, turn_spans, c03.minmax_norm(s_eag), 0.30, tok)
                t_h, _ = c03.compress_turn_level_doc_protected(ctx_ids, turn_spans, c03.minmax_norm(s_hook), 0.30, tok)
            else:
                t_e, _ = c03.compress_token_level_with_header_protection(ctx_ids, turn_spans, c03.minmax_norm(s_eag), 0.30, tok)
                t_h, _ = c03.compress_token_level_with_header_protection(ctx_ids, turn_spans, c03.minmax_norm(s_hook), 0.30, tok)
            exact_matches.append(float(t_e == t_h))

    hook.detach()
    res = {
        "N_samples": len(samples_20),
        "same_forward_hook_max_abs_diff": float(np.max(same_fwd_max_diffs)),
        "same_forward_keep30_exact_match": float(np.mean(same_fwd_exacts)),
        "sdpa_vs_eager_c_topk4_max_abs_diff_max": float(np.max(max_diffs)),
        "sdpa_vs_eager_c_topk4_max_abs_diff_mean": float(np.mean(max_diffs)),
        "sdpa_vs_eager_c_topk4_mean_abs_diff": float(np.mean(mean_diffs)),
        "sdpa_vs_eager_spearman_mean": float(np.mean(rhos)),
        "sdpa_vs_eager_spearman_min": float(np.min(rhos)),
        "sdpa_vs_eager_keep30_token_jaccard_mean": float(np.mean(jaccards)),
        "sdpa_vs_eager_keep30_text_exact_match": float(np.mean(exact_matches)),
        "L28_hidden_max_abs_diff_max": float(np.max(h_diffs)),
        "L28_hidden_max_abs_diff_mean": float(np.mean(h_diffs)),
    }
    print(json.dumps(res, indent=2))
    json.dump(res, open(os.path.join(out_dir, "sdpa_hook_equivalence.json"), "w"), indent=2)
    return m_sdpa, tok, res


def benchmark_prefill_by_len(m_sdpa, model_name, out_dir):
    print("\n=== [Verify 2] Wall-Clock Latency & Peak VRAM by Length L in {1024, 2048, 4096, 8192} ===")
    lengths = [1024, 2048, 4096, 8192]
    rows = []

    def measure_mode(model, mode_name, hook_obj=None, eager_attn=False):
        for L_len in lengths:
            inp = torch.randint(100, 5000, (1, L_len), device=model.device)
            ctx_sl = slice(32, L_len - 32)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                with torch.no_grad():
                    # 3 warmup
                    for _ in range(3):
                        if hook_obj:
                            hook_obj.reset(ctx_sl=ctx_sl)
                        _ = model(input_ids=inp, use_cache=not eager_attn, output_attentions=eager_attn,
                                  output_hidden_states=eager_attn, logits_to_keep=1)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    times_ms = []
                    for _ in range(10):
                        if hook_obj:
                            hook_obj.reset(ctx_sl=ctx_sl)
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        _ = model(input_ids=inp, use_cache=not eager_attn, output_attentions=eager_attn,
                                  output_hidden_states=eager_attn, logits_to_keep=1)
                        torch.cuda.synchronize()
                        times_ms.append((time.perf_counter() - t0) * 1000.0)
                    peak_gb = torch.cuda.max_memory_allocated() / 1e9
                    rows.append({
                        "Length": L_len, "Mode": mode_name, "Status": "OK",
                        "Latency_ms_mean": round(float(np.mean(times_ms)), 2),
                        "Latency_ms_std": round(float(np.std(times_ms)), 2),
                        "Peak_VRAM_GB": round(peak_gb, 3),
                    })
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rows.append({
                    "Length": L_len, "Mode": mode_name, "Status": "OOM",
                    "Latency_ms_mean": np.nan, "Latency_ms_std": np.nan, "Peak_VRAM_GB": np.nan,
                })

    # 1) SDPA_Vanilla
    measure_mode(m_sdpa, "SDPA_Vanilla", hook_obj=None, eager_attn=False)
    # 2) SDPA_OL_Hook
    hook = SDPAOLMidlateHook(m_sdpa, topk=4)
    hook.attach()
    measure_mode(m_sdpa, "SDPA_OL_Hook", hook_obj=hook, eager_attn=False)
    hook.detach()

    # 3) Eager_FullAttn (release m_sdpa first? keep clean VRAM measurement!)
    del m_sdpa
    gc.collect()
    torch.cuda.empty_cache()
    m_eager = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, attn_implementation="eager"
    ).to("cuda").eval()
    measure_mode(m_eager, "Eager_FullAttn", hook_obj=None, eager_attn=True)
    del m_eager
    gc.collect()
    torch.cuda.empty_cache()

    df_lat = pd.DataFrame(rows)
    # Overhead % vs SDPA_Vanilla
    van = df_lat[df_lat.Mode == "SDPA_Vanilla"].set_index("Length")["Latency_ms_mean"]
    df_lat["Overhead_vs_SDPA_Pct"] = [
        round(100.0 * (r.Latency_ms_mean - van[r.Length]) / van[r.Length], 2)
        if r.Status == "OK" else np.nan
        for _, r in df_lat.iterrows()
    ]
    df_lat.to_csv(os.path.join(out_dir, "prefill_latency_vram_by_len.csv"), index=False)
    print(df_lat.to_string(index=False))
    return df_lat


def benchmark_edge_early_exit(model_name, samples_50, out_dir):
    print("\n=== [Verify 3] Real Edge Wall-Clock Latency for Early-Exit m in {0, 2, 8, 16, 64} (N=50 stratified) ===")
    tok = AutoTokenizer.from_pretrained(model_name)
    m_sdpa = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    hook = SDPAOLMidlateHook(m_sdpa, topk=4)
    hook.attach()

    # 더미 선형 프로브(L28, d=2048) CPU 추론 시간 측정용
    d_model = m_sdpa.config.hidden_size
    dummy_probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.01)).fit(
        np.random.randn(40, d_model), np.array([0, 1] * 20)
    )

    stop_ids = {tok.eos_token_id}
    gen_eos = m_sdpa.generation_config.eos_token_id
    stop_ids |= set(gen_eos if isinstance(gen_eos, list) else [gen_eos])
    for t in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>"]:
        if t in tok.get_vocab():
            stop_ids.add(tok.convert_tokens_to_ids(t))
    stop_ids.discard(None)

    prefill_ms_list, probe_ms_list, comp_ms_list = [], [], []
    step_ms_by_m = {m: [] for m in [0, 2, 8, 16, 64]}
    toks_by_m = {m: [] for m in [0, 2, 8, 16, 64]}
    per_tok_ms = []

    with torch.no_grad():
        for i, s in enumerate(samples_50):
            ids, ctx_ids, turn_spans, ctx_sl = build_prompt_ids(tok, s, max_ctx=8192)
            inp = torch.tensor([ids], device=m_sdpa.device)

            # 1) Prefill with SDPA_OL_Hook
            hook.reset(ctx_sl=ctx_sl)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = m_sdpa(input_ids=inp, use_cache=True, output_hidden_states=False, logits_to_keep=1)
            torch.cuda.synchronize()
            t_prefill = (time.perf_counter() - t0) * 1000.0
            pkv = out.past_key_values
            nt = int(out.logits[0, -1].argmax())
            h28_np = hook.capf_hidden.float().cpu().numpy().reshape(1, -1)
            sc_cpu = hook.c_topk4_acc.float().cpu()
            hook.reset(None)
            del out

            # 2) CPU Probe overhead
            tp0 = time.perf_counter()
            _ = dummy_probe.predict_proba(h28_np)
            t_probe = (time.perf_counter() - tp0) * 1000.0

            # 3) CPU Compress (keep=30%) overhead
            tc0 = time.perf_counter()
            if s["task_type"] == "multi_turn":
                _ = c03.compress_turn_level_doc_protected(ctx_ids, turn_spans, c03.minmax_norm(sc_cpu), 0.30, tok)
            else:
                _ = c03.compress_token_level_with_header_protection(ctx_ids, turn_spans, c03.minmax_norm(sc_cpu), 0.30, tok)
            t_comp = (time.perf_counter() - tc0) * 1000.0

            # 4) Greedy decode up to 64 steps, recording cumulative decode time at m=2, 8, 16, 64
            cum_ms = 0.0
            dec_tok = 1
            cur = torch.tensor([[nt]], device=m_sdpa.device)
            hit_stop = nt in stop_ids
            m_recorded = {0: (0.0, 0)}
            for step in range(2, 65):
                if not hit_stop:
                    torch.cuda.synchronize()
                    ts0 = time.perf_counter()
                    so = m_sdpa(input_ids=cur, past_key_values=pkv, use_cache=True)
                    torch.cuda.synchronize()
                    dt = (time.perf_counter() - ts0) * 1000.0
                    cum_ms += dt
                    per_tok_ms.append(dt)
                    pkv = so.past_key_values
                    nt = int(so.logits[0, -1].argmax())
                    dec_tok += 1
                    cur = torch.tensor([[nt]], device=m_sdpa.device)
                    if nt in stop_ids:
                        hit_stop = True
                if step in (2, 8, 16, 64):
                    m_recorded[step] = (cum_ms, dec_tok)
            del pkv

            # 첫 2건 warmup 제외
            if i >= 2:
                prefill_ms_list.append(t_prefill)
                probe_ms_list.append(t_probe)
                comp_ms_list.append(t_comp)
                for m in [0, 2, 8, 16, 64]:
                    step_ms_by_m[m].append(m_recorded[m][0])
                    toks_by_m[m].append(m_recorded[m][1])

    hook.detach()
    del m_sdpa
    torch.cuda.empty_cache()

    mean_pre = float(np.mean(prefill_ms_list))
    mean_probe = float(np.mean(probe_ms_list))
    mean_comp = float(np.mean(comp_ms_list))
    ms_per_tok = float(np.mean(per_tok_ms))

    rows = []
    tot_m64 = mean_pre + float(np.mean(step_ms_by_m[64])) + mean_probe + mean_comp
    for m in [0, 2, 8, 16, 64]:
        d_ms = float(np.mean(step_ms_by_m[m]))
        tot_ms = mean_pre + d_ms + mean_probe + mean_comp
        rows.append({
            "m_limit": m,
            "Avg_Decoded_Tok": round(float(np.mean(toks_by_m[m])), 2),
            "Prefill_SDPA_OL_ms": round(mean_pre, 2),
            "Decode_ms": round(d_ms, 2),
            "CPU_Probe_ms": round(mean_probe, 3),
            "CPU_Compress_ms": round(mean_comp, 2),
            "Total_Edge_Latency_ms": round(tot_ms, 2),
            "Decode_ms_per_tok": round(ms_per_tok, 2),
            "Edge_Latency_Saved_vs_m64_Pct": round(100.0 * (1.0 - tot_ms / tot_m64), 2),
            "Decode_Time_Saved_vs_m64_Pct": round(100.0 * (1.0 - d_ms / max(float(np.mean(step_ms_by_m[64])), 1e-6)), 2),
        })
    df_ee = pd.DataFrame(rows)
    df_ee.to_csv(os.path.join(out_dir, "edge_latency_early_exit_ms.csv"), index=False)
    print(df_ee.to_string(index=False))
    return df_ee


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out_dir", default="results/latency_benchmark")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    samples_50 = prepare_stratified_samples(50)
    m_sdpa, tok, eq = verify_equivalence(args.model, samples_50[:20], args.out_dir)
    if eq["same_forward_hook_max_abs_diff"] > 1e-4 or eq["same_forward_keep30_exact_match"] < 0.99:
        print(f"[WARN] Same-forward hook exactness check missed: max_diff={eq['same_forward_hook_max_abs_diff']}, exact={eq['same_forward_keep30_exact_match']}")
    benchmark_prefill_by_len(m_sdpa, args.model, args.out_dir)
    benchmark_edge_early_exit(args.model, samples_50, args.out_dir)
    print(f"\n[Done] Latency benchmark saved -> {args.out_dir}/")


if __name__ == "__main__":
    main()
