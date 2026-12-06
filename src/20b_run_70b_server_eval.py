#!/usr/bin/env python3
"""
[RTX PRO 6000 (96GB) 70B Server Scale-Up Runner]
data/handoff_70b/{unique_prompts_70b.jsonl.gz, manifest_70b.json.gz} 만 있으면
로컬 SLM 재추출 없이 70B 서버 추론(vLLM 또는 transformers 4bit/bf16) + 독립 Judge 평가 +
전체 Pareto / Early-Exit / 외부 베이스라인 / McNemar 표를 한 번에 생성한다.

예시 실행 (RTX PRO 6000 96GB):
  # 1) vLLM (권장 — 가장 빠름, 72B AWQ ~41GB VRAM)
  python3 src/20b_run_70b_server_eval.py \
    --server_model Qwen/Qwen2.5-72B-Instruct-AWQ \
    --backend vllm \
    --judge_model meta-llama/Llama-3.1-8B-Instruct

  # 2) 교차 계열 70B (Llama-3.3-70B FP8/AWQ + Gemma-2-9B 독립 Judge)
  python3 src/20b_run_70b_server_eval.py \
    --server_model casperhansen/llama-3.3-70b-instruct-awq \
    --backend vllm \
    --judge_model google/gemma-2-9b-it
"""
import argparse
import gc
import glob
import gzip
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import binomtest
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_here)
from metrics import compute_token_f1  # noqa: E402


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


j07 = _load("j07", "07_judge_labels.py")
e11 = _load("e11", "11_e2e_new_routing_eval.py")

SYSTEM_PROMPT = "Answer the user's question concisely based strictly on the provided context."


def read_gpu_temp():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=3,
        ).decode().strip().splitlines()
        return float(out[0]) if out else None
    except Exception:
        return None


def read_cpu_temp():
    try:
        for name_path in sorted(glob.glob("/sys/class/hwmon/hwmon*/name")):
            with open(name_path, "r") as f:
                if f.read().strip() in ("k10temp", "coretemp", "zenpower"):
                    d = os.path.dirname(name_path)
                    vals = []
                    for tp in sorted(glob.glob(os.path.join(d, "temp*_input"))):
                        with open(tp, "r") as tf:
                            vals.append(float(tf.read().strip()) / 1000.0)
                    if vals:
                        return max(vals)
    except Exception:
        pass
    return None


def start_thermal_watchdog(max_gpu_temp=0.0, max_cpu_temp=0.0, interval=5.0, consecutive=3):
    if max_gpu_temp <= 0 and max_cpu_temp <= 0:
        return None
    stop_ev = threading.Event()

    def _watch():
        hot_streak = 0
        while not stop_ev.is_set():
            g = read_gpu_temp()
            c = read_cpu_temp()
            g_hot = (max_gpu_temp > 0 and g is not None and g >= max_gpu_temp)
            c_hot = (max_cpu_temp > 0 and c is not None and c >= max_cpu_temp)
            if g_hot or c_hot:
                hot_streak += 1
                print(f"\n[ThermalWatchdog] WARNING ({hot_streak}/{consecutive}): GPU={g}°C (limit {max_gpu_temp}°C) | CPU={c}°C (limit {max_cpu_temp}°C)", flush=True)
                if hot_streak >= consecutive:
                    print("[ThermalWatchdog] Thermal limit exceeded! Terminating safely (cache preserved).", flush=True)
                    try:
                        subprocess.run(["pkill", "-TERM", "-P", str(os.getpid())], stderr=subprocess.DEVNULL, timeout=3)
                        time.sleep(2.0)
                        subprocess.run(["pkill", "-KILL", "-P", str(os.getpid())], stderr=subprocess.DEVNULL, timeout=3)
                    except Exception:
                        pass
                    os._exit(2)
            else:
                hot_streak = 0
            stop_ev.wait(interval)

    t = threading.Thread(target=_watch, daemon=True)
    t.start()
    return stop_ev


def thermal_cooldown(cooldown_gpu_temp=0.0, cooldown_cpu_temp=0.0, max_wait=120.0):
    if cooldown_gpu_temp <= 0 and cooldown_cpu_temp <= 0:
        return
    g0, c0 = read_gpu_temp(), read_cpu_temp()
    need = ((cooldown_gpu_temp > 0 and g0 is not None and g0 > cooldown_gpu_temp) or
            (cooldown_cpu_temp > 0 and c0 is not None and c0 > cooldown_cpu_temp))
    if not need:
        return
    t0 = time.time()
    print(f"[Cooldown] Start: GPU={g0}°C (target<={cooldown_gpu_temp}°C) | CPU={c0}°C (target<={cooldown_cpu_temp}°C)", flush=True)
    while time.time() - t0 < max_wait:
        time.sleep(5.0)
        g, c = read_gpu_temp(), read_cpu_temp()
        g_ok = (cooldown_gpu_temp <= 0 or g is None or g <= cooldown_gpu_temp)
        c_ok = (cooldown_cpu_temp <= 0 or c is None or c <= cooldown_cpu_temp)
        if g_ok and c_ok:
            print(f"[Cooldown] Done in {time.time() - t0:.1f}s: GPU={g}°C | CPU={c}°C", flush=True)
            return
    g, c = read_gpu_temp(), read_cpu_temp()
    print(f"[Cooldown] Max wait {max_wait:.0f}s reached: GPU={g}°C | CPU={c}°C", flush=True)


def generate_vllm(model_name, todo_items, cache, cache_path, max_model_len=10240, gpu_mem_util=0.90,
                  quantization=None, chunk_sz=128, cooldown_gpu_temp=0.0, cooldown_cpu_temp=0.0):
    from vllm import LLM, SamplingParams
    print(f"[vLLM] Loading {model_name} (max_model_len={max_model_len}, gpu_mem={gpu_mem_util}, quant={quantization})")
    tok = AutoTokenizer.from_pretrained(model_name)
    llm_kwargs = dict(
        model=model_name,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
        trust_remote_code=True,
    )
    if quantization:
        llm_kwargs["quantization"] = quantization
    llm = LLM(**llm_kwargs)
    sp = SamplingParams(temperature=0.0, max_tokens=64)

    prompts = []
    for item in todo_items:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{item['context']}\n\n{item['query']}"},
        ]
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            msgs_fb = [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\nContext:\n{item['context']}\n\n{item['query']}"}]
            txt = tok.apply_chat_template(msgs_fb, tokenize=False, add_generation_prompt=True)
        prompts.append(txt)

    # 청크 단위로 생성 및 즉시 캐시 저장 (중단 복구 안전)
    for i in tqdm(range(0, len(todo_items), chunk_sz), desc=f"vLLM Gen ({model_name.split('/')[-1]})"):
        sub_items = todo_items[i:i + chunk_sz]
        sub_prompts = prompts[i:i + chunk_sz]
        outs = llm.generate(sub_prompts, sp, use_tqdm=False)
        for it, out in zip(sub_items, outs):
            resp = out.outputs[0].text.strip()
            cache[it["pkey"]] = resp
            e11.append_jsonl_cache(cache_path, it["pkey"], resp)
        g_now, c_now = read_gpu_temp(), read_cpu_temp()
        print(f"[Chunk {i // chunk_sz + 1}/{(len(todo_items) + chunk_sz - 1) // chunk_sz}] cached={len(cache)} | GPU={g_now}°C | CPU={c_now}°C", flush=True)
        if i + chunk_sz < len(todo_items):
            thermal_cooldown(cooldown_gpu_temp, cooldown_cpu_temp)

    del llm
    gc.collect()
    torch.cuda.empty_cache()


def generate_transformers(model_name, todo_items, cache, cache_path, load_in_4bit=False, batch_size=2):
    print(f"[Transformers] Loading {model_name} (4bit={load_in_4bit}, bs={batch_size})")
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    load_kwargs = dict(device_map="auto")
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )
    else:
        load_kwargs["dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs).eval()

    rendered = []
    for it in todo_items:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{it['context']}\n\n{it['query']}"},
        ]
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            msgs_fb = [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\nContext:\n{it['context']}\n\n{it['query']}"}]
            txt = tok.apply_chat_template(msgs_fb, tokenize=False, add_generation_prompt=True)
        rendered.append((len(txt), it["pkey"], txt))
    rendered.sort(key=lambda x: x[0])

    stop_ids = {tok.eos_token_id}
    gen_eos = model.generation_config.eos_token_id
    stop_ids |= set(gen_eos if isinstance(gen_eos, list) else [gen_eos])
    for t in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>"]:
        if t in tok.get_vocab():
            stop_ids.add(tok.convert_tokens_to_ids(t))
    stop_ids.discard(None)

    pbar = tqdm(total=len(rendered), desc=f"HF Gen ({model_name.split('/')[-1]})")
    i = 0
    while i < len(rendered):
        cur_bs = batch_size if rendered[min(i + batch_size - 1, len(rendered) - 1)][0] < 16000 else 1
        chunk = rendered[i:i + cur_bs]
        enc = tok([x[2] for x in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        in_len = enc["input_ids"].shape[1]
        try:
            with torch.no_grad():
                out = model.generate(
                    **enc, max_new_tokens=64, do_sample=False, temperature=None, top_p=None, top_k=None,
                    pad_token_id=tok.pad_token_id, eos_token_id=list(stop_ids),
                )
            for bi, (_, pk, _) in enumerate(chunk):
                resp = tok.decode(out[bi, in_len:], skip_special_tokens=True).strip()
                cache[pk] = resp
                e11.append_jsonl_cache(cache_path, pk, resp)
            i += cur_bs
            pbar.update(len(chunk))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_bs == 1:
                raise
            batch_size = max(1, cur_bs // 2)
    pbar.close()
    del model
    gc.collect()
    torch.cuda.empty_cache()


def build_full_curve(samples, rname, local_j, srv_full_j, orig_lens, valid_m):
    sc = np.array([s["router_scores"][rname] for s in samples], dtype=float)
    tot_tok = float(orig_lens.sum())
    rows = []
    for pct in range(0, 101):
        rat = pct / 100.0
        if pct == 0:
            mask = np.zeros(len(samples), dtype=bool)
        elif pct == 100:
            mask = np.ones(len(samples), dtype=bool)
        else:
            mask = sc >= np.quantile(sc, 1.0 - rat)
        sys_j = np.where(mask, srv_full_j, local_j)
        rows.append({
            "Offload_Ratio": rat,
            "Server_Tok_Pct": 100.0 * float(orig_lens[mask].sum()) / tot_tok,
            "Sys_JudgeAcc_all": float(sys_j.mean()),
            "Sys_JudgeAcc_valid": float(sys_j[valid_m].mean()),
        })
    return pd.DataFrame(rows)


def interp_iso(tok_pct, val_acc, fc):
    x = fc["Server_Tok_Pct"].to_numpy()
    y = fc["Sys_JudgeAcc_valid"].to_numpy()
    iso_acc = float(np.interp(tok_pct, x, y))
    above = np.where(y >= val_acc)[0]
    if len(above) == 0:
        iso_tok = 100.0
    elif above[0] == 0:
        iso_tok = 0.0
    else:
        j = above[0]
        t = (val_acc - y[j - 1]) / max(y[j] - y[j - 1], 1e-12)
        iso_tok = float(x[j - 1] + t * (x[j] - x[j - 1]))
    return iso_acc, iso_tok, iso_tok / max(tok_pct, 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handoff_dir", default="data/handoff_70b")
    ap.add_argument("--server_model", default="Qwen/Qwen2.5-72B-Instruct-AWQ")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "transformers"])
    ap.add_argument("--quantization", default=None, help="vLLM quantization (e.g., awq, fp8, None for auto)")
    ap.add_argument("--load_in_4bit", action="store_true", help="transformers backend 4-bit NF4")
    ap.add_argument("--max_model_len", type=int, default=10240)
    ap.add_argument("--gpu_mem_util", type=float, default=0.90)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--judge_model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--chunk_size", type=int, default=128)
    ap.add_argument("--cooldown_gpu_temp", type=float, default=0.0, help="Pause between chunks until GPU <= this °C (0=off)")
    ap.add_argument("--cooldown_cpu_temp", type=float, default=0.0, help="Pause between chunks until CPU <= this °C (0=off)")
    ap.add_argument("--max_gpu_temp", type=float, default=0.0, help="Abort safely if GPU >= this °C for 15s (0=off)")
    ap.add_argument("--max_cpu_temp", type=float, default=0.0, help="Abort safely if CPU >= this °C for 15s (0=off)")
    args = ap.parse_args()

    watchdog_stop = start_thermal_watchdog(args.max_gpu_temp, args.max_cpu_temp)

    srv_tag = args.server_model.split("/")[-1]
    j_tag = args.judge_model.split("/")[-1]
    out_dir = args.out_dir or os.path.join("results", f"scaleup_70b_{srv_tag}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("data/api_cache", exist_ok=True)

    # 1) 번들 로드
    with gzip.open(os.path.join(args.handoff_dir, "manifest_70b.json.gz"), "rt", encoding="utf-8") as f:
        manifest = json.load(f)
    samples = manifest["samples"]
    plans = manifest["plans"]
    prompts = []
    with gzip.open(os.path.join(args.handoff_dir, "unique_prompts_70b.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            prompts.append(json.loads(line))
    print(f"[Load] {len(samples)} samples | {len(plans)} plans | {len(prompts)} unique prompts")

    # 2) 70B 서버 추론 (SHA-256 캐시 재사용)
    srv_cache_path = f"data/api_cache/scaleup_server_{srv_tag}.jsonl"
    srv_cache = e11.load_jsonl_cache(srv_cache_path)
    todo = [p for p in prompts if p["pkey"] not in srv_cache]
    print(f"[Server] 총 {len(prompts)}건 중 미캐시 {len(todo)}건 추론")
    if todo:
        if args.backend == "vllm":
            generate_vllm(args.server_model, todo, srv_cache, srv_cache_path,
                          max_model_len=args.max_model_len, gpu_mem_util=args.gpu_mem_util,
                          quantization=args.quantization, chunk_sz=args.chunk_size,
                          cooldown_gpu_temp=args.cooldown_gpu_temp,
                          cooldown_cpu_temp=args.cooldown_cpu_temp)
        else:
            generate_transformers(args.server_model, todo, srv_cache, srv_cache_path,
                                  load_in_4bit=args.load_in_4bit, batch_size=args.batch_size)

    # 3) 독립 Judge 채점 (로컬 SLM 응답 + 모든 70B 서버 응답을 동일 Judge로 채점!)
    jcache_path = f"data/api_cache/e2e_judge_{j_tag}.jsonl"
    jcache = e11.load_jsonl_cache(jcache_path)
    s_by_id = {s["id"]: s for s in samples}

    def make_jkey(sid, resp):
        return hashlib.sha256(f"{args.judge_model}::{sid}::{resp}".encode("utf-8")).hexdigest()

    all_pairs = set()
    for s in samples:
        all_pairs.add((s["id"], s["local_pred"]))
        all_pairs.add((s["id"], srv_cache[s["full_pkey"]]))
    for p in prompts:
        all_pairs.add((p["sid"], srv_cache[p["pkey"]]))
    for pl in plans:
        for idx_s, (pk, _) in pl["routed_map"].items():
            all_pairs.add((samples[int(idx_s)]["id"], srv_cache[pk]))

    judge_jobs = []
    for sid, resp in sorted(all_pairs):
        jk = make_jkey(sid, resp)
        s = s_by_id[sid]
        judge_jobs.append((jk, {
            "id": sid, "dataset": s["dataset"], "subtype": s["subtype"],
            "query": s["query"], "answers": s["answers"], "local_pred": resp,
        }))
    e11.judge_responses(args.judge_model, judge_jobs, jcache, jcache_path)

    # 4) 집계
    valid_m = np.array([s["valid"] for s in samples], dtype=bool)
    fams = np.array([s["family"] for s in samples], dtype=object)
    orig_lens = np.array([s["orig_len"] for s in samples], dtype=float)
    tot_orig = float(orig_lens.sum())

    local_j = np.array([jcache[make_jkey(s["id"], s["local_pred"])]["judge"] for s in samples], dtype=float)
    local_f1 = np.array([s["local_f1"] for s in samples], dtype=float)
    srv_full_j = np.array([jcache[make_jkey(s["id"], srv_cache[s["full_pkey"]])]["judge"] for s in samples], dtype=float)
    srv_full_f1 = np.array([compute_token_f1(srv_cache[s["full_pkey"]], s["answers"]) for s in samples], dtype=float)

    fc_cas64 = build_full_curve(samples, "C_capF+output_m64", local_j, srv_full_j, orig_lens, valid_m)
    fc_cas64.to_csv(os.path.join(out_dir, "70b_full_context_curve_cas64.csv"), index=False)

    rows = []
    routed_preds = {}

    def record(name, router, method, offload, keep, sys_j, sys_f1, mask, sum_kept):
        tok_pct = 100.0 * sum_kept / tot_orig
        iso_acc, iso_tok, sav_x = interp_iso(tok_pct, float(sys_j[valid_m].mean()), fc_cas64)
        row = {
            "Experiment": name, "Router": router, "Method": method,
            "Offload": offload, "Keep": keep,
            "Server_Tok_Pct": round(tok_pct, 3),
            "Sys_JudgeAcc_all": round(float(sys_j.mean()), 4),
            "Sys_JudgeAcc_valid": round(float(sys_j[valid_m].mean()), 4),
            "Sys_F1_valid": round(float(sys_f1[valid_m].mean()), 4),
            "Routed_LocalAcc": round(float(local_j[mask].mean()), 4) if mask.any() else np.nan,
            "Routed_ServerAcc": round(float(sys_j[mask].mean()), 4) if mask.any() else np.nan,
            "IsoTok_FullAcc_Cas64": round(iso_acc, 4),
            "dValAcc_pp_vs_IsoFull": round((float(sys_j[valid_m].mean()) - iso_acc) * 100.0, 2),
            "Token_Savings_x": round(sav_x, 2),
        }
        for fam in ["dialog", "multihop", "singledoc", "longmem"]:
            fm = (fams == fam) & valid_m
            row[f"Acc_{fam}"] = round(float(sys_j[fm].mean()), 4)
        rows.append(row)

    # References
    record("Ref_Local_SLM_Only", "Local_3B", "None", 0.0, 0.0, local_j, local_f1, np.zeros(len(samples), dtype=bool), 0.0)
    record("Ref_Server_70B_100%", "Server_70B", "Full_Context", 1.0, 1.0, srv_full_j, srv_full_f1, np.ones(len(samples), dtype=bool), tot_orig)

    # Full_Context at 30% offload for every router
    for rname in ["Random", "R0_final_entropy", "SelfVerify_Post", "probe_full_m0", "C_capF+output_m8", "C_capF+output_m16", "C_capF+output_m64"]:
        sc = np.array([s["router_scores"][rname] for s in samples], dtype=float)
        mask = sc >= np.quantile(sc, 0.70)
        sys_j = np.where(mask, srv_full_j, local_j)
        sys_f1 = np.where(mask, srv_full_f1, local_f1)
        record(f"{rname}_off30_Full", rname, "Full_Context", 0.30, 1.0, sys_j, sys_f1, mask, float(orig_lens[mask].sum()))

    # All compressed plans
    for pl in plans:
        sys_j = local_j.copy()
        sys_f1 = local_f1.copy()
        mask = np.zeros(len(samples), dtype=bool)
        sum_kept = 0.0
        for idx_s, (pk, kl) in pl["routed_map"].items():
            idx = int(idx_s)
            mask[idx] = True
            resp = srv_cache[pk]
            sys_j[idx] = jcache[make_jkey(samples[idx]["id"], resp)]["judge"]
            sys_f1[idx] = compute_token_f1(resp, samples[idx]["answers"])
            sum_kept += kl
        routed_preds[pl["name"]] = sys_j[mask].copy()
        record(pl["name"], pl["router"], pl["method"], pl["offload"], pl["keep_ratio"], sys_j, sys_f1, mask, sum_kept)

    df_res = pd.DataFrame(rows)
    out_csv = os.path.join(out_dir, f"70b_all_results_{srv_tag}_judge_{j_tag}.csv")
    df_res.to_csv(out_csv, index=False)

    print(f"\n=== [RTX PRO 6000 70B Scale-Up Summary] Server={args.server_model} | Judge={args.judge_model} ===")
    print(df_res.to_string(index=False))

    # Key McNemar tests (midlate_c_topk4 vs LLMLingua-2 / LeadTail / C0_base)
    print("\n=== [Key McNemar Paired Tests (30% offload, keep=30%)] ===")
    for tag in ["Cas64", "EE_m8"]:
        ours_name = f"{tag}_off30_topk4_k30" if tag == "Cas64" else "EE_m8_off30_topk4_k30"
        if ours_name not in routed_preds:
            continue
        ours = routed_preds[ours_name]
        for other_m in ["C0_base", "late5_c_uniform", "Ext_LeadTail", "Ext_LLMLingua2"]:
            oname = f"{tag}_off30_{other_m}_k30"
            if oname not in routed_preds or len(routed_preds[oname]) != len(ours):
                continue
            oth = routed_preds[oname]
            w = int(((ours == 1) & (oth == 0)).sum())
            l = int(((ours == 0) & (oth == 1)).sum())
            p = float(binomtest(w, w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
            print(f"  [{tag}] midlate_c_topk4 vs {other_m:16s} | win/loss={w:2d}/{l:2d} | McNemar p={p:.4f}")

    print(f"\n[Saved] {out_csv}")


if __name__ == "__main__":
    main()
