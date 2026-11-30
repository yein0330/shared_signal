#!/usr/bin/env python3
"""
[Step 4] Stage 2 서버 LLM API 평가 및 최종 Accuracy vs. Cost 표 산출
- Hugging Face InferenceClient를 사용하여 70B급 대형 모델로 C0~C3 압축 페이로드를 평가합니다.
- (model_name, prompt_sha256) 키로 로컬 JSONL 캐시를 유지하여 중복 API 과금을 방지합니다.
"""
import argparse
import hashlib
import json
import os
import sys
import yaml
import pandas as pd
import torch
from tqdm import tqdm
from huggingface_hub import InferenceClient

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from metrics import compute_token_f1


def load_cache(cache_path):
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                cache[row["cache_key"]] = row["response"]
    return cache


class HFApiBackend:
    """Hugging Face Inference Providers (원격, 과금 발생)"""
    cache_prefix = ""  # 기존 API 캐시 키와 호환 유지

    def __init__(self, model_name, token=None):
        self.model_name = model_name
        self.client = InferenceClient(token=token)

    def chat(self, messages, max_tokens, temperature):
        completion = self.client.chat_completion(
            model=self.model_name, messages=messages,
            max_tokens=max_tokens, temperature=temperature
        )
        return completion.choices[0].message.content.strip()


class LocalHFBackend:
    """로컬 GPU transformers 추론 (과금 없음). device_map=auto로 70B급도 다중 GPU 분산 로드 가능."""
    cache_prefix = "local::"

    def __init__(self, model_name, dtype="bfloat16"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_name = model_name
        print(f"[Loading Local Server LLM] {model_name} (dtype={dtype}, device_map=auto)")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16 if dtype == "bfloat16" else torch.float16,
            device_map="auto",
        )
        self.model.eval()

    @torch.no_grad()
    def chat(self, messages, max_tokens, temperature):
        input_ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        gen_kwargs = dict(max_new_tokens=max_tokens, pad_token_id=self.tokenizer.eos_token_id)
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature)
        else:
            gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        out = self.model.generate(input_ids, attention_mask=torch.ones_like(input_ids), **gen_kwargs)
        return self.tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True).strip()


def query_server_cached(backend, compressed_context, query, cache, cache_path,
                        max_tokens=64, temperature=0.0):
    model_name = backend.model_name
    prompt = f"Context:\n{compressed_context}\n\n{query}"
    cache_key = hashlib.sha256(f"{backend.cache_prefix}{model_name}::{prompt}".encode("utf-8")).hexdigest()

    if cache_key in cache:
        return cache[cache_key]

    messages = [
        {"role": "system", "content": "Answer the user's question concisely based strictly on the provided context."},
        {"role": "user", "content": prompt}
    ]
    ans = backend.chat(messages, max_tokens=max_tokens, temperature=temperature)

    cache[cache_key] = ans
    with open(cache_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"cache_key": cache_key, "response": ans}, ensure_ascii=False) + "\n")
    return ans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--run", action="store_true", help="config의 enabled=false를 무시하고 즉시 API 평가 실행")
    parser.add_argument("--backend", type=str, default=None, choices=["local", "hf_api"], help="config의 server_eval.backend 덮어쓰기")
    parser.add_argument("--server_model", type=str, default=None, help="config의 server_eval.model_name 덮어쓰기")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    srv_cfg = cfg["server_eval"]
    if not (srv_cfg.get("enabled", False) or args.run):
        print("[Skip] server_eval.enabled=false 입니다. 실행하려면 --run 플래그를 추가하거나 config.yaml을 수정하세요.")
        return

    dataset_path = args.dataset or cfg["slm"]["active_dataset"]
    ds_tag = os.path.splitext(os.path.basename(dataset_path))[0]
    feat_path = os.path.join(cfg["paths"]["features_dir"], f"features_{ds_tag}.pt")
    extracted_db = torch.load(feat_path, map_location="cpu", weights_only=False)

    ab_cfg = cfg["ablation"]
    granularity = ab_cfg["compression_granularity"]
    keep_pct = int(ab_cfg["keep_ratio"] * 100)
    pay_dir = cfg["paths"]["payloads_dir"]
    res_dir = cfg["paths"]["results_dir"]
    cache_path = os.path.join(cfg["paths"]["api_cache_dir"], "server_api_cache.jsonl")
    os.makedirs(cfg["paths"]["api_cache_dir"], exist_ok=True)

    api_cache = load_cache(cache_path)
    print(f"[Cache] 기존 서버 API 캐시 {len(api_cache)}건 로드됨.")

    backend_name = args.backend or srv_cfg.get("backend", "hf_api")
    server_model = args.server_model or srv_cfg["model_name"]
    if backend_name == "local":
        backend = LocalHFBackend(server_model, dtype=srv_cfg.get("dtype", "bfloat16"))
    elif backend_name == "hf_api":
        backend = HFApiBackend(server_model, token=os.environ.get("HF_TOKEN"))
    else:
        raise ValueError(f"Unknown server_eval.backend: {backend_name}")
    print(f"[Server Backend] {backend_name} | model={server_model}")

    methods = ["C0_base", "C1_decoupled", "C2_topdown", "C3_adaptive"]
    payloads = {}
    for m in methods:
        p = os.path.join(pay_dir, f"payload_{ds_tag}_{m}_{granularity}_keep{keep_pct}.jsonl")
        with open(p, "r", encoding="utf-8") as f:
            payloads[m] = [json.loads(line) for line in f]

    routed_ids = {r["id"] for r in payloads["C0_base"]}
    local_only_f1s = [feat["local_f1"] for sid, feat in extracted_db.items() if sid not in routed_ids]
    all_local_avg_f1 = sum(v["local_f1"] for v in extracted_db.values()) / max(1, len(extracted_db))

    summary_rows = [{
        "Method": "Local_SLM_Only (0% Server)",
        "Server_Ratio": 0.0,
        "Avg_Kept_Tokens": 0.0,
        "System_Avg_F1": round(all_local_avg_f1, 4)
    }]

    for m_name, recs in payloads.items():
        server_f1s = []
        kept_lens = []
        for r in tqdm(recs, desc=f"Server Eval ({m_name})"):
            pred = query_server_cached(
                backend, r["compressed_context"], r["query"],
                api_cache, cache_path,
                max_tokens=srv_cfg["max_tokens"],
                temperature=srv_cfg["temperature"]
            )
            server_f1s.append(compute_token_f1(pred, r["answers"]))
            kept_lens.append(r["kept_len"])

        total_sys_f1 = (sum(local_only_f1s) + sum(server_f1s)) / max(1, len(extracted_db))
        summary_rows.append({
            "Method": f"{ab_cfg['best_routing_signal']} + {m_name}",
            "Server_Ratio": round(len(recs) / max(1, len(extracted_db)), 3),
            "Avg_Kept_Tokens": round(sum(kept_lens) / max(1, len(kept_lens)), 1),
            "System_Avg_F1": round(total_sys_f1, 4)
        })

    df_final = pd.DataFrame(summary_rows)
    print("\n=== [Final System Evaluation: Accuracy vs. Cost] ===")
    print(df_final.to_string(index=False))
    srv_tag = server_model.split("/")[-1]
    out_csv = os.path.join(res_dir, f"final_system_eval_{ds_tag}_{backend_name}_{srv_tag}_{ab_cfg['best_routing_signal']}.csv")
    df_final.to_csv(out_csv, index=False)
    print(f"[Saved] {out_csv}")


if __name__ == "__main__":
    main()
