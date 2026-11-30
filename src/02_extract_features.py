#!/usr/bin/env python3
"""
[Step 2] RTX 4090 (24GB, BF16) 전용 1회 Shared Prefill 피처 추출 & 로컬 SLM 자동 채점
- 단 1회의 Forward Pass에서 R0~R3 전역 라우팅 신호와 C0~C3 토큰별 보정 점수를 동시에 추출합니다.
- 생성된 past_key_values(KV Cache)를 그대로 이어받아 로컬 SLM 답변을 Greedy 디코딩하고 Token-F1로 자동 채점합니다.
- 15문항마다 원자적(Atomic) 체크포인트를 저장하여 SSH 끊김이나 OOM 발생 시 이어서 실행할 수 있습니다.
"""
import argparse
import json
import os
import sys
import yaml
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from metrics import compute_token_f1, compute_em


class ConflictAwareSharedPrefillRunner:
    def __init__(self, model_name, dtype="bfloat16", attn_impl="eager",
                 num_late_layers=6, mid_layer_ratio=(0.33, 0.67)):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16

        print(f"[Loading SLM] {model_name} (dtype={dtype}, attn={attn_impl}, device={self.device})")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=self.torch_dtype,
            attn_implementation=attn_impl,
            device_map="auto"
        )
        self.model.eval()

        self.num_layers = self.model.config.num_hidden_layers
        self.late_layers = list(range(self.num_layers - num_late_layers + 1, self.num_layers + 1))
        mid_start = max(1, int(self.num_layers * mid_layer_ratio[0]))
        mid_end = min(self.num_layers, int(self.num_layers * mid_layer_ratio[1]))
        self.mid_layers = list(range(mid_start, mid_end + 1))

        self.final_norm = self.model.model.norm
        self.lm_head = self.model.lm_head
        print(f"[Ready] Layers={self.num_layers} | Late={self.late_layers} | Mid={self.mid_layers}")

    @staticmethod
    def _entropy_from_logits(logits_1d):
        logits_fp32 = logits_1d.float()
        log_probs = F.log_softmax(logits_fp32, dim=-1)
        probs = torch.exp(log_probs)
        return -(probs * log_probs).sum(dim=-1).item()

    SYSTEM_PROMPT = "Answer the user's question concisely based strictly on the provided context."
    _CTX_SENTINEL = "<<<__CONTEXT__>>>"

    def _chat_wrap_ids(self, query):
        """chat template을 렌더링한 뒤 context 자리를 기준으로 prefix/suffix 토큰을 분리한다."""
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{self._CTX_SENTINEL}\n\n{query}"},
        ]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prefix_str, suffix_str = rendered.split(self._CTX_SENTINEL)
        prefix_ids = self.tokenizer.encode(prefix_str, add_special_tokens=False)
        suffix_ids = self.tokenizer.encode(suffix_str, add_special_tokens=False)
        return prefix_ids, suffix_ids

    def _tokenize_turns_with_spans(self, turns, max_context_tokens):
        ctx_ids = []
        turn_spans = []

        for t_idx, turn in enumerate(turns):
            role = turn.get("role", "User")
            date_tag = turn.get("date", "")
            header_str = f"{role}{date_tag}: "
            body_str = turn.get("content", "").strip() + "\n"

            header_ids = self.tokenizer.encode(header_str, add_special_tokens=False)  # chat template prefix가 BOS를 포함하므로 중복 방지
            body_ids = self.tokenizer.encode(body_str, add_special_tokens=False)
            turn_ids = header_ids + body_ids

            if len(ctx_ids) + len(turn_ids) > max_context_tokens:
                remain = max_context_tokens - len(ctx_ids)
                if remain <= len(header_ids):
                    break
                turn_ids = turn_ids[:remain]

            start_idx = len(ctx_ids)
            header_end_idx = start_idx + len(header_ids)
            end_idx = start_idx + len(turn_ids)

            ctx_ids.extend(turn_ids)
            turn_spans.append({
                "turn_idx": t_idx,
                "role": role,
                "start": start_idx,
                "header_end": header_end_idx,
                "end": end_idx,
                "text": header_str + body_str.strip()
            })
            if len(ctx_ids) >= max_context_tokens:
                break

        return ctx_ids, turn_spans

    @torch.no_grad()
    def run_sample(self, sample, max_context_tokens=4096, max_new_tokens=64, f1_threshold=0.5):
        ctx_ids, turn_spans = self._tokenize_turns_with_spans(sample["turns"], max_context_tokens)
        context_len = len(ctx_ids)

        # Instruct 모델용 chat template 적용 (Step 4 서버 프롬프트와 동일한 system/user 구성).
        # [prefix | context(ctx_ids) | suffix(query + assistant 시작)] 구조이며,
        # context_ids / turn_spans는 context 기준 좌표를 유지하고 신호 추출 시 ctx_off만큼 보정한다.
        prefix_ids, suffix_ids = self._chat_wrap_ids(sample["query"])
        ctx_off = len(prefix_ids)
        ctx_sl = slice(ctx_off, ctx_off + context_len)
        input_ids = torch.tensor([prefix_ids + ctx_ids + suffix_ids], device=self.device)

        # 1. Shared Prefill (KV Cache + Hidden States + Attentions 동시 획득)
        # 메모리 최적화: 전 레이어 어텐션 맵(36 x H x N x N)을 보관하면 4096 토큰에서 24GB를 초과하므로,
        # 실제 사용되는 레이어(마지막 레이어 + c_topdown용 후반 레이어)의 "마지막 query 행"만 hook으로 캡처한다.
        # eager 백엔드는 그대로 유지하므로 값은 output_attentions=True와 동일하다.
        needed = {self.num_layers - 1} | {self.late_layers[k] - 1 for k in range(1, len(self.late_layers))}
        attentions = [None] * self.num_layers
        hooks = []
        for li in needed:
            def _hook(module, inp, out, li=li):
                attentions[li] = out[1][:, :, -1:, :].detach().clone()
            hooks.append(self.model.model.layers[li].self_attn.register_forward_hook(_hook))

        # transformers의 hidden_states[num_layers]는 final norm이 이미 적용된 값이므로,
        # 마지막 디코더 레이어의 norm 이전 출력(마지막 위치)을 별도로 캡처해 delta 계산에 사용한다.
        last_layer_raw = {}
        def _last_hook(module, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            last_layer_raw["h"] = hs[0, -1, :].detach().clone()
        hooks.append(self.model.model.layers[self.num_layers - 1].register_forward_hook(_last_hook))
        try:
            outputs = self.model(
                input_ids=input_ids,
                output_hidden_states=True,
                use_cache=True
            )
        finally:
            for h in hooks:
                h.remove()

        hidden_states = outputs.hidden_states
        past_key_values = outputs.past_key_values

        # 2. 전역 라우팅 신호 (R0 ~ R3)
        h_final = self._entropy_from_logits(outputs.logits[0, -1, :])

        late_entropies = []
        deltas = []
        for l in self.late_layers:
            is_last = (l == self.num_layers)
            h_curr = last_layer_raw["h"] if is_last else hidden_states[l][0, -1, :]
            h_prev = hidden_states[l - 1][0, -1, :]
            deltas.append((h_curr - h_prev).float())

            # 마지막 레이어는 hidden_states[-1]이 이미 norm 적용 상태이므로 그대로 사용
            normed_h = hidden_states[l][0, -1, :].unsqueeze(0) if is_last else self.final_norm(h_curr.unsqueeze(0))
            layer_logits = self.lm_head(normed_h).squeeze(0)
            late_entropies.append(self._entropy_from_logits(layer_logits))

        h_late = float(sum(late_entropies) / len(late_entropies))

        d_layer_list = [
            1.0 - F.cosine_similarity(deltas[k], deltas[k - 1], dim=0).item()
            for k in range(1, len(deltas))
        ]
        d_conflict = float(sum(d_layer_list) / len(d_layer_list))

        # 3. 토큰별 압축 보정 신호 (C0 ~ C3)
        w_base = attentions[-1][0, :, -1, ctx_sl].float().mean(dim=0)

        if context_len > 1:
            seq_perturb = []
            for l in self.mid_layers:
                ctx_h = hidden_states[l][0, ctx_sl, :].float()
                diffs = ctx_h[1:] - ctx_h[:-1]
                mean_diff = diffs.mean(dim=0, keepdim=True)
                seq_perturb.append(1.0 - F.cosine_similarity(diffs, mean_diff, dim=-1))
            c_seq = F.pad(torch.stack(seq_perturb, dim=0).mean(dim=0), (1, 0), value=0.0)
        else:
            c_seq = torch.zeros(context_len, device=self.device)

        d_weights = torch.tensor(d_layer_list, device=self.device, dtype=torch.float32)
        d_weights_norm = d_weights / (d_weights.sum() + 1e-8)
        c_topdown = torch.zeros(context_len, device=self.device, dtype=torch.float32)
        for k, weight in enumerate(d_weights_norm):
            layer_idx = self.late_layers[k + 1] - 1
            attn_vec = attentions[layer_idx][0, :, -1, ctx_sl].float().mean(dim=0)
            c_topdown += weight * attn_vec

        w_base_prob = w_base / (w_base.sum() + 1e-8)
        r3_bottom_up = h_late * torch.dot(w_base_prob, c_seq).item()

        first_next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        del outputs, hidden_states, attentions

        # 4. Shared KV Cache 기반 로컬 SLM 디코딩
        generated_ids = [first_next_token.item()]
        cur_input = first_next_token
        stop_ids = {self.tokenizer.eos_token_id,
                    self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
                    self.tokenizer.convert_tokens_to_ids("<|endoftext|>")}

        for _ in range(max_new_tokens - 1):
            if generated_ids[-1] in stop_ids:
                break
            step_out = self.model(
                input_ids=cur_input,
                past_key_values=past_key_values,
                use_cache=True
            )
            past_key_values = step_out.past_key_values
            next_tok = torch.argmax(step_out.logits[:, -1, :], dim=-1, keepdim=True)
            generated_ids.append(next_tok.item())
            cur_input = next_tok

        del past_key_values
        torch.cuda.empty_cache()

        local_pred = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        local_f1 = compute_token_f1(local_pred, sample["answers"])
        local_em = compute_em(local_pred, sample["answers"])
        slm_correct = 1 if local_f1 >= f1_threshold else 0

        return {
            "id": sample["id"],
            "dataset": sample["dataset"],
            "task_type": sample["task_type"],
            "subtype": sample.get("subtype", ""),
            "context_len": context_len,
            "context_ids": ctx_ids,
            "turn_spans": turn_spans,
            "query_text": sample["query"],
            "answers": sample["answers"],
            "local_pred": local_pred,
            "local_f1": local_f1,
            "local_em": local_em,
            "slm_correct": slm_correct,
            "routing_signals": {
                "R0_final_entropy": h_final,
                "R1_d_conflict": d_conflict,
                "R2_h_late_x_conflict": h_late * d_conflict,
                "R3_bottom_up": r3_bottom_up,
                "H_late": h_late,
                "d_layer_list": d_layer_list,
            },
            "token_scores": {
                "w_base": w_base.cpu(),
                "c_seq": c_seq.cpu(),
                "c_topdown": c_topdown.cpu(),
            }
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dataset", type=str, default=None, help="config의 active_dataset 덮어쓰기")
    parser.add_argument("--max_samples", type=int, default=None, help="디버깅용 최대 샘플 수 덮어쓰기")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    slm_cfg = cfg["slm"]
    sig_cfg = cfg["signals"]

    dataset_path = args.dataset or slm_cfg["active_dataset"]
    max_samples = args.max_samples or slm_cfg["max_samples_to_run"]

    with open(dataset_path, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f][:max_samples]

    ds_tag = os.path.splitext(os.path.basename(dataset_path))[0]
    save_path = os.path.join(cfg["paths"]["features_dir"], f"features_{ds_tag}.pt")
    os.makedirs(cfg["paths"]["features_dir"], exist_ok=True)

    if os.path.exists(save_path):
        extracted_db = torch.load(save_path, map_location="cpu", weights_only=False)
        print(f"[Resume] 기존 저장된 피처 {len(extracted_db)}개를 불러왔습니다.")
    else:
        extracted_db = {}

    runner = ConflictAwareSharedPrefillRunner(
        model_name=slm_cfg["model_name"],
        dtype=slm_cfg["dtype"],
        attn_impl=slm_cfg["attn_implementation"],
        num_late_layers=sig_cfg["num_late_layers"],
        mid_layer_ratio=tuple(sig_cfg["mid_layer_ratio"])
    )

    save_every = slm_cfg.get("save_every", 15)
    counter = 0

    for sample in tqdm(samples, desc=f"RTX4090 Shared Prefill ({ds_tag})"):
        sid = sample["id"]
        if sid in extracted_db:
            continue

        try:
            feat = runner.run_sample(
                sample=sample,
                max_context_tokens=slm_cfg["max_context_tokens"],
                max_new_tokens=slm_cfg["max_new_tokens"],
                f1_threshold=sig_cfg["local_f1_threshold"]
            )
            extracted_db[sid] = feat
            counter += 1
        except torch.cuda.OutOfMemoryError:
            print(f"[OOM Warning] sample={sid} 스킵 (max_context_tokens를 줄여주세요).")
            torch.cuda.empty_cache()
            continue

        if counter >= save_every:
            tmp_path = save_path + ".tmp"
            torch.save(extracted_db, tmp_path)
            os.replace(tmp_path, save_path)
            counter = 0

    tmp_path = save_path + ".tmp"
    torch.save(extracted_db, tmp_path)
    os.replace(tmp_path, save_path)

    avg_f1 = sum(v["local_f1"] for v in extracted_db.values()) / max(1, len(extracted_db))
    acc = sum(v["slm_correct"] for v in extracted_db.values()) / max(1, len(extracted_db))
    print(f"\n[Done] 총 {len(extracted_db)}건 저장 완료 -> {save_path}")
    print(f"[Local SLM Baseline] Avg Token-F1: {avg_f1:.4f} | Acc (>= {sig_cfg['local_f1_threshold']}): {acc:.4f}")


if __name__ == "__main__":
    main()
