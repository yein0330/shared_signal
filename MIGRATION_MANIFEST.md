# Migration Manifest — `shared_signal` (**CompRoute**, ACL 2027)

> **Audit Date:** 2026-12-09  
> **Source Machine:** Ubuntu Linux, NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB VRAM), Driver 570.181 / CUDA 12.8  
> **Repository Root:** `/home/yein43/shared_signal` (branch `main`, synced with `origin/main` at commit `e0ff163`)  
> **Purpose:** Complete inventory of files to transfer to the new GPU server so completed Edge 3B / Cloud 72B-AWQ / Llama-3.1-8B Judge inferences are preserved with zero wasted re-computation.

---

## 1. Must-Transfer Files & Directories

### 1.1 Git-Ignored Runtime Caches (**CRITICAL — NOT on GitHub**)
Because `.gitignore` excludes `data/*` (except `data/handoff_70b/*.gz`), these two JSONL caches exist **only on this server** and **must be transferred manually** to avoid re-running ~2.5 hours of 72B-AWQ inference and Llama-3.1-8B judging:

| Relative Path | Size | Lines / Records | Schema & Contents |
|---|---:|---:|---|
| `data/api_cache/scaleup_server_Qwen2.5-72B-Instruct-AWQ.jsonl` | `780 KB` | `4,129` | `{"key": "<prompt_sha256[:24]>", "val": "<72B_response_str>"}` — **100% of 1,030 Full-Context 72B-AWQ outputs + 3,099 deduplicated compressed 72B-AWQ outputs** (incl. `midlate:c_topk4`, `late5:c_uniform`, `C0_base`, `Ext_LeadTail`, `Ext_LLMLingua2`). |
| `data/api_cache/e2e_judge_Llama-3.1-8B-Instruct.jsonl` | `524 KB` | `4,223` | `{"key": "<sha256(judge::sid::resp)>", "val": {"judge": 0\|1, "p_yes": float}}` — **100% of Llama-3.1-8B-Instruct judgments** for all 1,030 Edge 3B outputs and all 4,129 Cloud 72B-AWQ outputs. |

### 1.2 Git-Tracked Bundles, Code, and Results (Included in `git clone`, Safe to Sync)

| Relative Path | Size | Contents |
|---|---:|---|
| `data/handoff_70b/manifest_70b.json.gz` | `344 KB` | 1,030 sample records (`974` valid: `dialog` 200, `longmem` 228, `multihop` 254, `singledoc` 292), ground-truth answers, Edge 3B greedy predictions (`local_pred`), `local_f1`, `local_judge_llama8b`, 7 pre-computed 13-task LOTO router scores, and 26 plan definitions. |
| `data/handoff_70b/unique_prompts_70b.jsonl.gz` | `17 MB` | `4,129` deduplicated prompt payloads (`pkey`, `sid`, `context`, `query`, `kept_len`), including all 1,030 full contexts (`max_ctx=8192`) and LLMLingua-2 compressed contexts for 30% routed queries. |
| `src/` | `520 KB` | All 24 experiment/analysis/plotting Python scripts (`01`..`21`, `metrics.py`). |
| `results/` | `2.2 MB` | All Phase 1–5 CSVs, JSONs, figures (`fig1`–`fig6` PNG/PDF), and reports (`EXPERIMENT_REPORT_FINAL_20261206.md`, `SCALEUP_70B_REPORT_20261206.md`). |
| `config.yaml`, `requirements.txt`, `PRO6000_70B_RUNBOOK.md` | `16 KB` | Central config, core Python requirements, and 70B runbook. |
| `MIGRATION_MANIFEST.md`, `EXPERIMENT_PLAN.md` | `~35 KB` | This migration manifest and the executable ACL 2027 experiment runbook (commit before migrating or sync directly). |

### 1.3 Important Notice — Artifacts **NOT Present** on This Server
This PRO 6000 machine was provisioned purely via `git clone` of the lightweight `data/handoff_70b/` bundle from the earlier RTX 4090 server. Consequently, the following `.pt` / raw JSONL artifacts are **not on this disk**:
- `data/datasets/div_{coqa,longmemeval,longbench}.jsonl` (raw benchmark JSONLs)
- `data/features_ext/qwen2.5-3b/[!jq]*.pt` (9-layer hidden states & extended prefill/decode features)
- `data/features_ext/qwen2.5-3b/q_early_exit_16.pt` (step-by-step `m<=16` early-exit entropies/prefixes)
- `data/compression_scores/qwen2.5-3b_head_v3.pt` & `qwen2.5-3b.pt` (saved attention scores)
- `data/external_routing_features/qwen2.5-3b_selfverify.pt` (AutoMix self-verify scores)
- `data/api_cache/llmlingua2_compressed_r30.jsonl` (standalone LLMLingua-2 cache — note that LLMLingua-2 compressed texts for the 13-task LOTO `m=64`/`m=8` routed sets *are* embedded inside `unique_prompts_70b.jsonl.gz`)

**Impact for the new server:**
1. **Do NOT wait on the old 4090 machine:** All 1,030 exact benchmark inputs (full contexts truncated to `max_ctx=8192`, queries, gold answers, task/family labels, `valid` masks, and Edge 3B predictions) are already preserved in `data/handoff_70b/`, and raw turn-structured JSONLs can be rebuilt deterministically via `src/05_build_diverse_benchmark.py` (or parsed from `unique_prompts_70b.jsonl.gz`).
2. **Re-extracting 3B signals on the new GPU is required anyway** because the old 4090 `.pt` dumps saved only 9 layers (`[4,8,...,36]`) and only two attention bands (`late5`, `midlate`), whereas ACL 2027 Module 3 requires **all 36 layers (`L0..L35`)** for the layer-wise probe sweep, nested validation auto-layer selection, and full attention-band / Top-$K$ / pooling ablations. Re-extracting all 1,030 instances on `Qwen2.5-3B-Instruct` takes ~10–15 minutes on a modern GPU.

---

## 2. Optional Cache Directories (Transfer Only on Fast LAN)

`$HF_HOME` is **unset** on this server; Hugging Face caches live under the default path `~/.cache/huggingface/hub/`:

| Source Path on This Server | Size | Notes |
|---|---:|---|
| `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-72B-Instruct-AWQ` | `39 GB` | Preserves relative symlinks in `snapshots/ -> ../../blobs/` when synced with `rsync -a`. |
| `~/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct` | `15 GB` | Independent Judge weights (`original/*` already excluded). |

- **Do NOT transfer `.venv/` (`12 GB`):** It is bound to Ubuntu Python 3.12 + CUDA 12.8 (`torch==2.9.0+cu128`, `vllm==0.11.2`). Export a reference freeze only (`.venv/bin/pip list --format=freeze > requirements_old.txt`) and create a clean `.venv` matched to the new server's CUDA driver.
- **Note on additional models needed on the new server:** `Qwen/Qwen2.5-3B-Instruct` (~6 GB), `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` (~2.2 GB), and RouteLLM / embedding encoders (`BAAI/bge-base-en-v1.5`, RouteLLM checkpoints) are not cached here and will be downloaded on the new server.

---

## 3. Git Status & Uncommitted / Untracked Files

Verified via `git status --short --branch` on 2026-12-09:
- **Tracked files:** Clean (`## main...origin/main`, 0 modified files before writing `MIGRATION_MANIFEST.md` and `EXPERIMENT_PLAN.md`).
- **New files created by this audit (commit before migration):**
  - `MIGRATION_MANIFEST.md`
  - `EXPERIMENT_PLAN.md`
- **Git-ignored files that MUST be synced out-of-band (`rsync`):**
  - `data/api_cache/scaleup_server_Qwen2.5-72B-Instruct-AWQ.jsonl` (`780 KB`)
  - `data/api_cache/e2e_judge_Llama-3.1-8B-Instruct.jsonl` (`524 KB`)

---

## 4. Ready-to-Run Migration Commands

> **Warning:** Do **NOT** put trailing slashes on `./data` or `./results` in `rsync`, or their contents will spill into the repository root instead of `shared_signal/data/` and `shared_signal/results/`.

```bash
# ==============================================================================
# Step A (On THIS server — /home/yein43/shared_signal)
# ==============================================================================
cd /home/yein43/shared_signal

# 1. Commit new migration & experiment docs (and push via VS Code or PAT)
git add MIGRATION_MANIFEST.md EXPERIMENT_PLAN.md
git commit -m "Add migration manifest and ACL 2027 CompRoute experiment plan"
git push origin main

# 2. Export reference package list from the ACTUAL .venv (not system /usr/bin/pip)
.venv/bin/pip list --format=freeze > requirements_old.txt

# 3. Transfer repo data (incl. gitignored 72B/Judge api_cache!), results, config, freeze
#    Total size: ~21 MB (completes in seconds)
rsync -avhP --partial \
  ./data ./results ./config.yaml ./requirements_old.txt ./MIGRATION_MANIFEST.md ./EXPERIMENT_PLAN.md \
  <USER>@<NEW_SERVER_IP>:/path/to/shared_signal/

# 4. (Optional — fast internal network only; run inside tmux)
#    Transfer 54 GB of cached 72B-AWQ + Llama-3.1-8B weights (preserves HF symlinks)
rsync -avhP --partial \
  ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-72B-Instruct-AWQ \
  ~/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct \
  <USER>@<NEW_SERVER_IP>:/data/hf_cache/hub/
```

```bash
# ==============================================================================
# Step B (On NEW server — Post-Migration Integrity Check)
# ==============================================================================
cd /path/to/shared_signal
# If HF models were synced to /data/hf_cache:
export HF_HOME=/data/hf_cache

# Verify critical caches arrived intact:
wc -l data/api_cache/scaleup_server_Qwen2.5-72B-Instruct-AWQ.jsonl   # expect 4129
wc -l data/api_cache/e2e_judge_Llama-3.1-8B-Instruct.jsonl           # expect 4223
ls -lh data/handoff_70b/                                             # expect 344K + 17M
```
