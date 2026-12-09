# CompRoute (ACL 2027) — Executable Experiment Plan & Code Audit

> **Framework Name:** **CompRoute** (Single-Pass Shared-Prefill Routing & Retrieval-Head Context Compression)  
> **Repository:** `shared_signal`  
> **Audit Date:** 2026-12-09 (Audited directly from source code & saved caches on RTX PRO 6000)  
> **Audience:** Autonomous engineering agent resuming experiments on the **new GPU server**.  
> **Strict Rule:** Read `MIGRATION_MANIFEST.md` first and verify that `data/api_cache/*.jsonl` and `data/handoff_70b/*.gz` arrived intact before running any step.

---

## 0. Fixed Paper Protocol (Frozen — Do NOT Deviate)

| Dimension | Frozen Specification |
|---|---|
| **Edge SLM** | `Qwen/Qwen2.5-3B-Instruct` (`bfloat16`, 36 decoder layers `L0..L35`, `hidden_size=2048`, `H_q=16`, `H_kv=2`, `head_dim=128`, `max_ctx=8192`) |
| **Cloud LLM** | `Qwen/Qwen2.5-72B-Instruct-AWQ` (`vLLM`, `awq_marlin`, `max_model_len=10240`, greedy `temperature=0.0`, `max_tokens=64`) |
| **Independent Judge** | `meta-llama/Llama-3.1-8B-Instruct` (`bfloat16`, LongMemEval official rubric prompt from `src/07_judge_labels.py`, 1-token forward `P(Yes) > P(No)`) |
| **Benchmark** | **974 valid instances** (from 1,030 total minus 56 `evidence_lost` truncations) across **4 task families / 13 datasets**:<br>• `dialog` (`200`): CoQA multi-turn (`coqa_val`)<br>• `longmem` (`228` / 230): LongMemEval oracle 6 subtypes (`single-session-user` 40, `single-session-assistant` 40, `single-session-preference` 30, `multi-session` 38, `knowledge-update` 40, `temporal-reasoning` 40)<br>• `multihop` (`254` / 300): LongBench (`hotpotqa` 84, `2wikimqa` 97, `musique` 73)<br>• `singledoc` (`292` / 300): LongBench (`qasper` 98, `multifieldqa_en` 99, `narrativeqa` 95) |
| **Validation Split** | **Strict 4-Fold Leave-One-Task-Family-Out (4-Family LOTO OOF)** — zero leakage:<br>In each fold $f \in \{\text{dialog}, \text{longmem}, \text{multihop}, \text{singledoc}\}$, fit **all** probe weights, `StandardScaler`, meta-combiner weights, nested auto-layer selection $l^*$, and offloading threshold $\tau_\rho$ **strictly on the 3 training task families** ($D_{\text{train}}^{(f)}$). Apply frozen parameters to the held-out task family $D_{\text{test}}^{(f)}$. |
| **Iso-Budget Points** | Target offloading $\rho = 30\%$, target context retention $\kappa = 30\%$, early decoding budget $m \in \{8, 64\}$ (plus $m=0$ Zero-Decode reference). |
| **Determinism** | `seed = 42` for all sampling, logistic regression, and random baselines. |

---

## 1. Repository Audit & Current Status Matrix (Done vs. `[TBD]`)

### 1.1 Directory & Script Map (`src/` — 24 Scripts, 7,404 LOC)

| Stage | Existing Scripts | Verified Role |
|---|---|---|
| **Data Loading** | `src/01_collect_datasets.py`, `src/05_build_diverse_benchmark.py`, `src/metrics.py` | Downloads & builds unified turn-structured JSONLs (`div_coqa.jsonl`, `div_longmemeval.jsonl`, `div_longbench.jsonl`; 1,030 total / 974 valid) and SQuAD/LongBench Token-F1 & EM metrics. |
| **3B Prefill / Early-Decode / Hook Extraction** | `src/02_extract_features.py`, `src/06_extract_extended_features.py`, `src/10_extract_compression_scores.py`, `src/13a_extract_head_scores.py`, `src/14a_extract_early_exit.py`, `src/17_sdpa_ol_hook_benchmark.py` | `06` runs 1-pass `lastrow`/eager prefill + greedy decode (`max_new=64`), saving 9-layer hidden states & logit-lens/residual/attention/output stats; `13a` extracts `late5` and `midlate` (`L18..L34`) per-token head scores (`c_uniform`, `c_topk2`, `c_topk4`, `c_sharp`); `14a` extracts step-by-step `m<=16` early-exit entropies/prefixes; `17` implements the production $O(L)$ `SDPAOLMidlateHook` and RTX 4090 latency/VRAM benchmark. |
| **Routing Probe & Control / Mechanism** | `src/07_judge_labels.py`, `src/08_reverse_signal_analysis.py`, `src/09_task_capability_probe.py`, `src/12_run_control_experiments.py`, `src/16_kshot_and_evidence_recall.py` | Cross-family LLM judge (`07`), signal audit (`08`), 4-SLM capability probe & nested CV (`09`), `Ctrl-A/B/C` controls proving `R1`/`C2`/`C3` are no-go (`12`), `k`-shot sweep & evidence recall (`16`). |
| **Context Compression & Pareto** | `src/03_ablation_and_compress.py`, `src/11_e2e_new_routing_eval.py`, `src/13b_zero_decode_ablation.py`, `src/14b_pareto_frontier_eval.py` | Hybrid doc-protected turn-level & header-protected token-level compressors (`03`), E2E 7B eval (`11`), Axis A vs B ablation (`13b`), 7B 2D Pareto & Early-Exit sweep (`14b`). |
| **7B External Baselines** | `src/18_external_compression_baselines.py`, `src/19_external_routing_baselines.py` | `Ext_Random`, `Ext_Recency`, `Ext_LeadTail`, `Ext_LLMLingua2` (`18`); `Route_Length_Heuristic`, `Route_BlackBox_Text` (`bge-base`), `SelfVerify_Pre/Post` (`19`) — **currently evaluated on 7B server with 13-task LOTO**. |
| **72B Cloud Scale-Up & Plotting** | `src/20a_export_70b_payloads.py`, `src/20b_run_70b_server_eval.py`, `src/15_plot_report_figures.py`, `src/21_plot_70b_figures.py` | Packages 4,129 deduplicated prompts (`20a`), runs vLLM `Qwen2.5-72B-Instruct-AWQ` + Llama-3.1-8B Judge (`20b`, includes thermal cooldown & watchdog), plots `fig1..fig6` (`15`, `21`). |
| **New ACL 2027 Scripts (`[TBD]`)** | `scripts/run_extract_3b_full.py`, `scripts/run_profiling.py`, `scripts/run_baselines.py`, `scripts/run_ablations.py` | **To be created on new server** implementing Modules 1–3 under strict 4-Family LOTO OOF and train-only $\tau_\rho$. |

### 1.2 Completed Cache Inventory (Verified on Disk)

| File Path | Size | Records | Reusable on New Server? |
|---|---:|---:|---|
| `data/handoff_70b/manifest_70b.json.gz` | `344 KB` | `1,030` samples (`974` valid), `26` plans | **YES** — exact sample IDs, `valid` mask, gold answers, Edge 3B `local_pred`, `orig_len`, `full_pkey`. |
| `data/handoff_70b/unique_prompts_70b.jsonl.gz` | `17 MB` | `4,129` unique prompts | **YES** — all 1,030 full contexts (`max_ctx=8192`) + compressed prompts keyed by `pkey = sha256(ctx + "\n<<<Q>>>\n" + query)[:24]`. |
| `data/api_cache/scaleup_server_Qwen2.5-72B-Instruct-AWQ.jsonl` | `780 KB` | `4,129` 72B-AWQ responses | **YES (HIGH VALUE)** — 100% of 1,030 Uncompressed 72B-AWQ predictions + 3,099 compressed 72B-AWQ predictions. Any new prompt whose `pkey` matches hits cache instantly ($0$ GPU cost). |
| `data/api_cache/e2e_judge_Llama-3.1-8B-Instruct.jsonl` | `524 KB` | `4,223` Judge labels | **YES (HIGH VALUE)** — 100% of Llama-3.1-8B judgments for Edge 3B (1,030) and cached Cloud 72B (4,129), keyed by `sha256(f"{judge_model}::{sid}::{resp}")`. |
| `results/scaleup_70b_Qwen2.5-72B-Instruct-AWQ/*.csv` | `11.4 KB` | 35 rows + 101-pt curve | Reference 13-task LOTO 72B results (`Cas64` +3.11%p, `3.01×` savings, McNemar `p=0.0214` vs LLMLingua-2). |
| `results/latency_benchmark/*` | `1.7 KB` | RTX 4090 `1K..8K` + `N=50` | Reference only — **must re-profile on the new single GPU** for unified system comparison up to `32K`. |
| `data/features_ext/`, `data/compression_scores/`, `data/datasets/` | `0 B` (absent) | — | **NOT on this server** (were on old 4090). Rebuild `div_*.jsonl` via `src/05_build_diverse_benchmark.py` and run 1-pass `L0..L35` 3B extraction on new server (~15 min). |

### 1.3 Status Matrix Mapped to Paper Tables & Figures (Done vs. `[TBD]`)

| Paper Artifact | Content / Requirement | Status | What Exists vs. What Must Run on New Server |
|---|---|---|---|
| **Table 2** *(Main E2E Comparison, 3B→72B)* | CompRoute (`m=0, 8, 64`) vs. Uncompressed 72B, Local 3B, Decoupled Pipelines (`RouteLLM + LLMLingua-2`, `AutoMix + LLMLingua-2`), & Iso-Budget Baselines — **strict 4-Family LOTO**, Per-Task + Micro-Avg (974) + Server Tok% + Cloud In/Out Cost + Edge Latency + Peak VRAM | **Partial** (`[TBD]` for 4-Family LOTO + new baselines + unified profiling) | **Reusable:** 100% of Local 3B & Uncompressed 72B-AWQ outputs + Judge cache.<br>**`[TBD]`:** Re-fit routers under **4-Family LOTO** + train-only $\tau_\rho$; add RouteLLM (MF/BERT/8B), SPECTRA-style 2-pass, LongLLMLingua, SnapKV-style; log exact Cloud input/output tokens & API cost; measure unified Edge Latency & Peak VRAM on one GPU. |
| **Table 3** *(3-Level Standalone Router & Compressor Evaluation)* | *Level 1* (OOF AUROC, ErrCap@30%, Lift, Spearman/Pearson for Seq Entropy/P(IK), RouteLLM, AutoMix, SPECTRA, CompRoute); *Level 2* (Iso-Router Overall 72B Acc + **Hard-Query Retention** on $\text{Acc}_E=0 \land \text{Acc}_{72\text{B,Full}}=1$ for Random, LLMLingua-2, LongLLMLingua, SnapKV, CompRoute) | **`[TBD]`** | **Reusable:** Cached 72B Full-Context correctness defines the exact hard-query set ($\text{Acc}_E=0, \text{Acc}_{72\text{B,Full}}=1$) immediately.<br>**`[TBD]`:** Run `scripts/run_baselines.py` under 4-Family LOTO to compute all Level 1 & Level 2 metrics + McNemar p-values. |
| **Table 4** *(Design Ablations)* | (a) `L0..L35` probe sweep + Nested Auto-Layer Selection $l^*$; (b) Attention layer range (`L18..L34` vs `L27`, `L0..L17`, `L0..L35`, `L30..L35`); (c) Top-$K$ heads ($K \in \{1,2,4,8,16\}$); (d) Turn Mean vs Max, Layer Max vs Mean, `w/o Doc-Header Guard`, `w/o Turn-Boundary Alignment` | **`[TBD]`** | **Reusable:** 7B-scale `Ctrl-A/B/C` and `partB_head_ablation.csv` give prior validation.<br>**`[TBD]`:** Extract all 36 layers of hidden states + per-head attentions once on 3B, then run `scripts/run_ablations.py` on 72B with full cache reuse. |
| **Figure 1** *(2D Server-Token Pareto, 3B→72B)* | Uncompressed 72B Full-Context curve vs. CompRoute (`k=20, 30, 40%`) + baselines under 4-Family LOTO | **Partial** (13-task LOTO `fig4` done; `[TBD]` regenerate under 4-Family LOTO) | Existing `src/21_plot_70b_figures.py` template ready; update inputs to 4-Family LOTO CSVs. |
| **Figure 2** *(Edge Latency & Early-Exit Pareto)* | `m ∈ {0, 2, 8, 16, 64}` Edge Latency (ms) vs. 72B Acc & Wasted Decode Savings on unified GPU | **Partial** (`fig5(a)` done on 13-task LOTO + 4090 ms; `[TBD]` unified GPU) | Re-plot with Module 1 unified GPU latencies + 4-Family LOTO 72B Acc. |
| **Figure 3** *(Context-Length Scaling `4K–32K`)* | Prefill + Compression Latency (ms) & Peak VRAM (MB) at `4K, 8K, 16K, 32K`: `CompRoute` vs `LLMLingua-2` vs `SPECTRA-style` 2-pass | **`[TBD]`** | Existing `17_sdpa_ol_hook_benchmark.py` only tested `1K..8K` vs Eager; Module 1 extends to `4K..32K` vs `LLMLingua-2` & `SPECTRA-style`. |
| **Figure 4** *(Layer-Wise Probe Sweep `L0..L35` & Attention Head/Band Ablation)* | OOF AUROC curve across `L0..L35` with Nested-$l^*$ markers + Top-$K$/Band ablation bars | **`[TBD]`** | Generated directly from Module 3 (`scripts/run_ablations.py`) outputs. |

---

## 2. Exact Code-to-Paper Alignment Notes (Verified from Source)

> **Purpose:** Keep Paper Section 3 (Method) 100% faithful to the actual implementation, and explicitly resolve the 5 discrepancies discovered during this audit.

### 2.1 Verified Hook Registration & Hidden State Extraction
- **Production $O(L)$ SDPA Hook (`src/17_sdpa_ol_hook_benchmark.py`, class `SDPAOLMidlateHook`):**
  - Keeps native `attn_implementation="sdpa"` and `output_hidden_states=False, output_attentions=False` (zero $O(L^2)$ attention materialization).
  - **Routing Probe Hook:** Registered as a post-forward hook on decoder block **`model.model.layers[27]`** (0-indexed layer 27, whose output equals HuggingFace `outputs.hidden_states[28]`). Captures only the last prompt token hidden state `hs[0, -1, :]` $\in \mathbb{R}^{2048}$ (the assistant-turn generation prompt position after `apply_chat_template(..., add_generation_prompt=True)`).
  - **Attention Extraction Hooks:** Registered as post-forward hooks (`with_kwargs=True`) on **`model.model.layers[li].self_attn`** for **`li in range(int(0.5 * L), L - 1)`** = **0-indexed `18..34`** (17 mid-late layers, explicitly excluding the final output layer `35`).
- **Offline Extended Extraction (`src/06_extract_extended_features.py`):**
  - Registers a custom `AttentionInterface` (`"lastrow"`) that computes SDPA output normally while materializing only the last query row `query[:, :, -1:, :] @ repeat_kv(key)^T * scaling` (`[B, H_q, 1, T]`).
  - Also hooks `model.model.layers[L - 1]` to capture pre-final-RMSNorm hidden state `raw["h"]` for computing relative residual update norms `L{l}_dnorm = ||h_l - h_{l-1}|| / (||h_{l-1}|| + 1e-6)` and consecutive cosine conflict `L{l}_dcos`.
  - Saved `hidden_save_layers(36)` = 9 depths `[4, 8, 12, 16, 20, 24, 28, 32, 36]` (`FIXED_DEPTH_IDX = 6` $\rightarrow$ `hidden_states[28]`).

### 2.2 Verified Routing Feature Construction (`src/14a_extract_early_exit.py`, `src/14b_pareto_frontier_eval.py`, `src/08_reverse_signal_analysis.py`)
- **Stage 1 Linear Probe (`probe_fn`):** `StandardScaler() + LogisticRegression(C=0.01, max_iter=2000)` trained on $h_T^{(27)} \in \mathbb{R}^{2048}$ to predict binary Edge SLM failure $y = 1 - \text{judge}(x) \in \{0, 1\}$. Inside each training fold, inner 4-fold `GroupKFold` produces leak-free OOF probabilities `oof_p` for training Stage 2.
- **Stage 2 Meta-Combiner (`comb_fn`):** `StandardScaler() + LogisticRegression(C=1.0, max_iter=2000)` producing route score `decision_function` (or probability $p_{\text{err}}(x)$):
  - **`m=0` (Prefill / Zero-Decode):** Uses Stage 1 probe score directly (`clf_p.decision_function(h_T)`). No output features.
  - **`m=1` (Prefill 1-token):** 3 features `[oof_p, ent_mean[:1], stopped_within_1]`.
  - **`m ∈ {2, 4, 8, 16}` (Early Decoding):** 4 features `[oof_p, ent_mean[:m], abstain[:m], stopped_within_m]`, where:
    - `ent_mean[:m]`: mean Shannon entropy $-\sum_v p_t(v)\log p_t(v)$ over generated non-stop tokens up to step $m$.
    - `abstain[:m]`: binary regex match (`ra08.ABST`, case-insensitive) on decoded prefix `prefix_texts[m]` for refusal/uncertainty cues (`does not provide/mention/specify/state/contain/include`, `not specified/mentioned/provided/clear`, `no information`, `cannot determine`, `unable to`, `misunderstanding`, `confusion`, `unknown`).
    - `stopped_within_m`: binary indicator `1.0` if EOS/stop token (`eos_token_id`, `<|im_end|>`, `<|endoftext|>`, `<|eot_id|>`, `<|end|>`) occurred within $\le m$ body tokens.
  - **`m=64` (Full Cascade):** 3 features `[oof_p, out_mean_ent, out_abstain]` (`stopped` omitted in existing `14b`; keep aligned or test adding `stopped` as clean variant).

### 2.3 Verified Attention Extraction & Structural Compression (`src/13a_extract_head_scores.py`, `src/17_sdpa_ol_hook_benchmark.py`, `src/03_ablation_and_compress.py`)
- **Single Last-Token Query Attention ($O(L)$):** In each hooked layer `li ∈ [18..34]`:
  1. Project **only the last prompt token** $h_T \in \mathbb{R}^{1 \times D}$ via `q_proj` and apply RoPE (`apply_rotary_pos_emb`) at position $T$.
  2. Reuse cached rotated keys $K \in \mathbb{R}^{H_{kv} \times T \times d_h}$ directly from `past_key_values` (zero `k_proj`/RoPE recomputation; GQA group broadcast $H_q=16, H_{kv}=2, G=8$).
  3. Compute `logits = (q_g @ k_g^T) * scaling` in `bf16` $\rightarrow$ cast to `fp32` $\rightarrow$ `softmax(dim=-1)` over the **full prompt** `[0..T-1]` (prefix + context + query suffix).
  4. Slice the context token span `ctx_sl = [P, P+n)` $\rightarrow$ $A^{(l)} \in \mathbb{R}^{H_q \times n}$.
  5. **Per-Token Top-$K$ Head Pooling ($K=4$):** $s^{(l)}_j = \frac{1}{4}\sum_{h \in \text{Top4}(A^{(l)}_{:,j})} A^{(l)}_{h,j}$.
  6. **Uniform Layer Averaging (`L18..L34`):** $s_j = \frac{1}{17}\sum_{l=18}^{34} s^{(l)}_j$, followed by per-sample min-max normalization `minmax_norm(s)`.
  - Verified numerical fidelity (`results/latency_benchmark/sdpa_hook_equivalence.json`): same-forward `max_abs_diff = 6.83e-4` (95% exact match), SDPA vs Eager Spearman **`0.9994`**, `keep=30%` token Jaccard **`0.9760`**.
- **Prompt Formatting & Header Guard (`src/02_extract_features.py`, `src/03_ablation_and_compress.py`):**
  - Context turns are serialized as `f"{role}{date_tag}: {content}\n"`, recording `[start, header_end, end)` token spans per turn.
  - **Single-turn tasks (`multihop`, `singledoc`):** `compress_token_level_with_header_protection` sets `protected_scores[start:header_end] = 1e6` (`Document: ` header always kept), selects Top-$\lfloor \kappa n \rfloor$ tokens, and preserves original chronological order.
  - **Multi-turn pure dialogue (`longmem`, no `DOC_ROLES`):** `compress_turn_level` computes each turn's score via **Turn-Level Max Pooling** (`seg.max()`), greedily selects highest-scoring whole turns until token budget $\lfloor \kappa n \rfloor$ is filled (always keeping at least 1 turn), and restores chronological turn order.
  - **Hybrid passage + dialogue (`dialog` / CoQA, has `DOC_ROLES = {"Passage", "Document"}`):** `compress_turn_level_doc_protected` applies **token-level Top-$\kappa$ with header protection** inside the `Passage:` turn, and **turn-level max-pooled whole-turn selection** (budget $\kappa \times \text{dlg\_tokens}$) across the dialogue turns, preserving original order.

### 2.4 Flagged Code-to-Paper Discrepancies (MUST Resolve in Paper & New Scripts)

| # | Discrepancy Found in Existing Code | Required Resolution for ACL 2027 (`CompRoute`) |
|---|---|---|
| **D1** | **Layer indexing mismatch:** Code labels the probe layer `L28` (`hidden_states[28]` = **1-indexed** 28th layer = **0-indexed `layers[27]`**) while labeling the compression band `L18..L34` (**0-indexed** `layers[18..34]` = 1-indexed `L19..L35`). | Standardize the entire paper & new scripts to **0-indexed decoder layers `L0..L35`**: Probe = **`L27`** (or state explicitly *"28th layer, 0-indexed `L27`"*), Compression = **`L18..L34`** (17 layers, excluding `L35`). |
| **D2** | **13-Task LOTO vs. 4-Family LOTO + Global $\tau_\rho$:** Existing `14b`/`20a` held out 1 of 13 sub-tasks (e.g., testing `hotpotqa` while training on `2wikimqa`/`musique`) and computed `np.quantile(sc, 1 - rho)` globally on pooled OOF scores. | **New scripts MUST enforce strict 4-Family LOTO** (hold out entire `dialog`/`longmem`/`multihop`/`singledoc` family) and fit $\tau_\rho^{(f)} = \text{Quantile}_{1-\rho}(\text{OOF\_scores}(D_{\text{train}}^{(f)}))$ **strictly inside the 3 training families**. |
| **D3** | **Residual norm not in production router:** `06` computes `L{l}_dnorm`, but `14b` & `17` do **not** use residual norm in the routing feature vector (only $h_T^{(27)}$ + early-exit entropy/abstain/stopped). | Do **not** claim residual norm is part of `CompRoute`'s routing input unless explicitly tested and kept in Module 3. Keep Method Section 3 faithful to $h_T^{(27)}$ + early-exit features. |
| **D4** | **Last-token attention, not query-span attention:** Both `13a` and `17` extract attention from the **single final prompt token $T$** (`add_generation_prompt=True` position) to context tokens—NOT averaged over all query tokens. | Write Section 3 equations explicitly with last-token query $q_T^{(l,h)}$ attending to context keys $K_{\text{ctx}}^{(l,h)}$ (which is precisely why hook cost is $O(L)$ instead of $O(|Q| \cdot L)$!). |
| **D5** | **Only 9 layers saved in old `.pt`:** `06` only saved `[4,8,12,16,20,24,28,32,36]`. | Create `scripts/run_extract_3b_full.py` to save all 36 layers `L0..L35` (`[1030, 36, 2048]` fp16 $\approx 151\text{ MB}$) + full 36-layer × 16-head context attention scores once before Modules 2–3. |

---

## 3. Module 1 — Unified System Profiling & Scaling (`scripts/run_profiling.py`)

**Goal:** Eliminate hardware-mismatch critiques by measuring **every system on the exact same single GPU** with standardized CUDA timing and memory accounting.

### 3.1 Measurement Protocol
- **Hardware lock:** Single GPU (`CUDA_VISIBLE_DEVICES=0`), `bfloat16`, deterministic `seed=42`.
- **Timing discipline:** **5 warm-up runs** per configuration, followed by **10 timed runs** (for synthetic length sweeps) or stratified **100 real benchmark queries** (25 per family, for end-to-end latency breakdown), wrapping every timed block in `torch.cuda.synchronize()` and `time.perf_counter()`.
- **Memory discipline:** `torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()` before each system; record `torch.cuda.max_memory_allocated() / (1024**2)` (Peak VRAM in MB) and **Delta VRAM** above base Edge 3B weights.

### 3.2 Experiment 1A — Single-GPU Edge Latency & Peak VRAM Breakdown (`N=100` Stratified Queries)
Profile and log mean ± std (ms) and Peak VRAM (MB) for:
1. **CompRoute (`m=0`, `m=8`, `m=64`)**:
   - Breakdown columns: `prefill_sdpa_ol_ms` (incl. `L27` hidden + `L18..L34` Top-4 hook), `early_decode_ms` ($m$ steps using shared KV cache), `probe_cpu_ms`, `compress_cpu_ms`, `total_edge_ms`, `peak_vram_mb`.
2. **Baseline Routers + Compressors on the same GPU**:
   - `Vanilla 3B Prefill + Decode` (reference no-hook baseline to quantify exact hook overhead %).
   - `LLMLingua-2` (`microsoft/llmlingua-2-xlm-roberta-large-meetingbank`) compression latency + extra VRAM.
   - `LongLLMLingua` (perplexity-based question-aware compression via 3B/7B or GPT-2/Llama small compressor) latency + extra VRAM.
   - `RouteLLM` (MF / BERT `BAAI/bge-base-en-v1.5` / 8B router if VRAM fits) routing latency + extra VRAM.
   - `AutoMix` (2nd prefill self-verification forward pass) latency + peak VRAM.
   - `SPECTRA-style` (2-pass perturbation/consistency forward pass) latency + peak VRAM.

### 3.3 Experiment 1B — Cloud Token & API Cost Accounting (All 974 Valid Instances)
For every evaluated system in Table 2, log exact **Qwen2.5 tokenizer** counts:
- `cloud_input_tokens_total` & `cloud_input_tokens_mean` (per query and per routed query; actual `Server_Tok_Pct` vs. 100% Full Context).
- `cloud_output_tokens_total` & `cloud_output_tokens_mean` (exact generated tokens of 72B-AWQ per routed query — currently unlogged in `20b`!).
- **Estimated Cloud API Cost (USD / 1,000 queries):** Compute under transparent published 70B-class serverless pricing (e.g., `$0.90 / 1M` input tokens, `$0.90 / 1M` output tokens — and store raw token counts so cost can be rescaled to any pricing tier in LaTeX).

### 3.4 Experiment 1C — Context-Length Scaling Sweep (`4K, 8K, 16K, 32K` Tokens)
- Construct realistic long-context prompts of exact lengths $L \in \{4096, 8192, 16384, 32768\}$ tokens (tiled/sampled from LongBench/LongMemEval text with proper chat template).
- Compare 4 systems at each length (5 warmup + 10 runs, catching `torch.cuda.OutOfMemoryError` cleanly and recording `OOM`):
  1. `SDPA_Vanilla` (Qwen2.5-3B prefill baseline)
  2. `CompRoute` (Qwen2.5-3B `SDPAOLMidlateHook` 1-pass prefill + CPU Top-4 compress)
  3. `LLMLingua-2` (Qwen2.5-3B prefill + `xlm-roberta-large` chunked compression at $\kappa=30\%$)
  4. `SPECTRA-style 2-Pass` (2 full Qwen2.5-3B prefill passes with prompt perturbation + divergence computation)
- **Outputs:**
  - `results/acl2027/profiling/edge_latency_vram_breakdown.csv`
  - `results/acl2027/profiling/context_scaling_4k_32k.csv`
  - `results/acl2027/profiling/cloud_tokens_and_cost.csv`

---

## 4. Module 2 — Baselines & 3-Level Evaluation (`scripts/run_baselines.py`)

**Goal:** Populate Paper Tables 2 and 3 under **strict 4-Family LOTO OOF** with zero threshold or task-family leakage.

### 4.1 Systems to Evaluate

#### (A) Routers (All evaluated under strict 4-Family LOTO, `seed=42`)
1. **Sequence Entropy / P(IK):**
   - `Seq_Entropy_Prefill` (`R0_final_entropy`, 0-shot first-token entropy)
   - `Seq_Entropy_Decode` (`out_mean_ent` at $m=8$ and $m=64$, 0-shot)
   - `P(IK)` (`P(I Know)`: linear probe on last-layer `L35` or direct prompted `P("Yes")` calibration, plus `SelfVerify_Pre` 0-shot `P(No)` as prompted P(IK) baseline)
2. **RouteLLM** (`lmsys/routellm` / faithful implementations under 4-Family LOTO):
   - `RouteLLM_BERT`: `BAAI/bge-base-en-v1.5` (or `bert-base-uncased`) text classifier on `(query + head/tail context)` trained strictly on the 3 training families.
   - `RouteLLM_MF`: Matrix-Factorization / bilinear query-model router (using `routellm` official MF checkpoint if accessible, or calibrated bilinear factorization over frozen query embeddings trained on 3 training families).
   - `RouteLLM_8B` *(conditional on VRAM/download)*: Official `routellm/causal_llm_classifier` (Llama-3-8B router) evaluated zero-shot / OOF-thresholded.
3. **AutoMix (Self-Verification):**
   - `AutoMix_SelfVerify` (`SelfVerify_Post` from `src/19_external_routing_baselines.py`: post-decode 2nd forward pass asking *"is your previous answer completely correct...?"*, scoring $P(\text{No})/(P(\text{Yes})+P(\text{No}))$, plus few-shot verifier consistency $K=3$ stochastic samples if time allows).
4. **SPECTRA-style (2-Pass Perturbation):**
   - `SPECTRA_2Pass`: Run 2 prefill passes on Edge 3B—original prompt vs. mildly perturbed prompt (e.g., slight instruction paraphrase or 5% non-header token dropout / turn jitter)—and measure JS divergence / KL divergence between first-token logit distributions + hidden-state cosine drift as routing uncertainty score (requires 2× prefill latency, profiled in Module 1).
5. **CompRoute (Ours):**
   - `CompRoute_m0` (`L27` hidden-state probe, Zero-Decode)
   - `CompRoute_m8` (`L27` probe + $m=8$ early-exit `[ent_mean, abstain, stopped]`)
   - `CompRoute_m64` (`L27` probe + $m=64$ cascade `[out_mean_ent, out_abstain]`)

> **Strict 4-Family LOTO Thresholding Rule:** For every router and each fold $f \in \{1..4\}$, compute $\tau_\rho^{(f)} = \text{Quantile}_{1-\rho}(\text{train\_oof\_scores}^{(f)})$ strictly on the 3 training families (targeting $\rho = 30\%$). Report both **actual achieved offload rate** on the 974 OOF test set and **matched-budget ($\rho=30\%$ exact rank) sensitivity** if train-fit $\tau_\rho^{(f)}$ shifts total offload slightly away from 30% due to cross-family score distribution shift! (Logging both `train_tau` and `oracle_global_tau` is gold-standard transparency for ACL reviewers.)

#### (B) Iso-Router Compressors (Fix the `CompRoute_m64` & `CompRoute_m8` 4-Family LOTO Routers, $\kappa=30\%$)
1. `Random_Drop`: Uniform random token/turn selection with identical structural guard (`seed=42`).
2. `LLMLingua-2`: `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` (`rate=0.30`, `force_tokens=["\n", "User:", "Assistant:", "Passage:", "Document:"]`).
3. `LongLLMLingua`: Question-aware perplexity + coarse-to-fine document/turn ranking (`llmlingua` `use_llmlingua2=False` with `condition_in_question="after_condition"`, `context_budget` matched to $\kappa=30\%$ in Qwen2.5 tokens).
4. `SnapKV-style`: Observation-window attention pooling (last $W=32$ prompt/query tokens attending to context across all layers with 1D kernel-size-5/7 pooling, adapted from SnapKV KV eviction to text-level token/turn retention at $\kappa=30\%$).
5. `CompRoute_Compress` (`midlate:c_topk4`, `L18..L34`, Top-4 heads, hybrid doc-protected + turn-max pooling).
6. *(Reference)* `Uncompressed_Full` ($\kappa=100\%$).

#### (C) Decoupled End-to-End Pipelines ($\rho=30\%, \kappa=30\%$)
- `RouteLLM (MF/BERT) + LLMLingua-2`
- `AutoMix (SelfVerify_Post) + LLMLingua-2`
- *(Compare directly against unified single-pass `CompRoute (m=8)` and `CompRoute (m=64)`!)*

### 4.2 Exact 3-Level Evaluation Metrics

1. **Level 1 — Router Standalone (OOF on `N=974` valid instances):**
   - `OOF_AUROC`: Pooled ROC-AUC of $p_{\text{err}}(x)$ against binary Edge 3B failure $y_E = 1 - \text{Acc}_E(x)$.
   - `ErrCap@30%`: Fraction of all Edge 3B errors captured in the routed set: $\frac{\sum_{i \in R} y_{E,i}}{\sum_{i=1}^{974} y_{E,i}}$.
   - `Lift@30%`: $\frac{\text{ErrCap@30\%}}{\text{Actual\_Offload\_Rate}}$ (random baseline = `1.00×`).
   - `Spearman_r` & `Pearson_r`: Correlation between continuous route score $p_{\text{err}}(x)$ and Edge 3B failure $y_E(x)$ (both instance-level point-biserial Pearson/Spearman and 13-task-level mean-error Spearman).
2. **Level 2 — Compression Standalone (Iso-Router, on routed queries AND full-974 hard queries):**
   - `Overall_Comp_72B_Acc`: 72B-AWQ Judge accuracy on compressed prompts over all routed valid instances $R$.
   - **`Hard_Query_Retention` (Key ACL Metric):** Restrict to **Hard Queries** where Edge 3B fails AND Uncompressed 72B succeeds:
     $$\mathcal{H} = \{i \in R_{\text{valid}} \mid \text{Acc}_E(i) = 0 \;\land\; \text{Acc}_{72\text{B,Full}}(i) = 1\}$$
     $$\text{Hard-Query Retention} = \frac{1}{|\mathcal{H}|} \sum_{i \in \mathcal{H}} \text{Acc}_{72\text{B,Comp}}(i)$$
     *(Also report unconditional Hard-Query Retention over all $\text{Acc}_E=0 \land \text{Acc}_{72\text{B,Full}}=1$ queries across the 974 benchmark if running full-set compression, plus paired win/loss & exact two-sided McNemar $p$-value vs. CompRoute.)*
3. **Level 3 — End-to-End System (All `N=974` valid instances):**
   - Per-task-family Judge Accuracy: `Acc_dialog` (200), `Acc_longmem` (228), `Acc_multihop` (254), `Acc_singledoc` (292).
   - `Micro_Avg_974`: Overall valid Judge Accuracy (`N=974`) + `Macro_Avg_4Fam` + `Sys_F1_valid`.
   - `Server_Tok_Ratio_Pct`: Actual compressed tokens sent to 72B divided by total uncompressed tokens across 974 queries (`%`), plus `IsoTok_dAcc_pp` and `Token_Savings_x` against the 4-Family LOTO 72B uncompressed curve.
   - `Cloud_In_Tok`, `Cloud_Out_Tok`, `Est_Cloud_Cost_USD_per_1k`.
   - `Edge_Latency_ms` & `Peak_VRAM_MB` (linked directly from Module 1 unified GPU profiling).

---

## 5. Module 3 — Design Ablations (`scripts/run_ablations.py`)

**Goal:** Populate Paper Table 4 and Figure 4 with clean, controlled component ablations under strict 4-Family LOTO.

### 5.1 Ablation 3A — Full Layer-Wise Routing Probe Sweep (`L0..L35`) & Nested Auto-Layer Selection
- **Input:** Pre-extracted `data/features_acl2027/qwen2.5-3b_all36_hidden.pt` (`[1030, 36, 2048]` fp16, ~151 MB — **CPU-only fast sweep, < 2 minutes!**).
- **Sweep:** For every decoder layer $l \in \{0, 1, \dots, 35\}$, train `StandardScaler() + LogisticRegression(C=0.01)` under strict 4-Family LOTO (`m=0` and `m=8`/`m=64`) and record `OOF_AUROC`, `ErrCap@30%`, `Lift@30%`, and per-family AUROC.
- **Nested Validation Auto-Layer Selection ($l^*$):** Inside each outer 4-Family LOTO fold $f$ (3 training families $D_{\text{train}}^{(f)}$), run an **inner 3-Fold Leave-One-Family-Out CV** across all 36 candidate layers $l \in \{0..35\}$, pick $l^{*(f)} = \arg\max_l \text{InnerOOF\_AUROC}(l)$, retrain the probe at $l^{*(f)}$ on $D_{\text{train}}^{(f)}$, and evaluate on held-out family $f$.
  - Log which layer $l^{*(f)}$ is chosen for each of the 4 held-out folds (proving `L27` is not cherry-picked on test data!).
  - Also test adding `L{l}_dnorm` (residual update norm) vs. hidden state alone to verify empirically whether residual norm helps or hurts under 4-Family LOTO.

### 5.2 Ablation 3B — Attention Layer Range, Top-$K$ Heads, Pooling Symmetry & Structural Guards
Fix the **4-Family LOTO `CompRoute_m64` router** ($\rho=30\%, \kappa=30\%$) so every ablation operates on the **exact same routed query set** (enabling exact paired McNemar tests and Hard-Query Retention comparison!).

| Ablation Group | Variants to Run on 72B-AWQ + Llama-3.1-8B Judge |
|---|---|
| **1. Attention Layer Range** *(Top-4 heads fixed)* | • `L18..L34` *(CompRoute default — 17 mid-late layers, excl. L35)*<br>• `L27 only` *(single probe layer)*<br>• `L0..L17` *(early half — 18 layers)*<br>• `L0..L35` *(all 36 layers)*<br>• `L30..L35` *(final 6 layers, incl. noisy output layer L35)* |
| **2. Top-$K$ Retrieval Head Sweep** *(`L18..L34` fixed)* | • $K = 1$ (max head)<br>• $K = 2$<br>• $K = 4$ *(CompRoute default)*<br>• $K = 8$<br>• $K = \text{All}\,(16)$ (uniform head mean) |
| **3. Pooling Symmetry** *(`L18..L34`, Top-4 fixed)* | • `Turn-Level Max + Layer-Level Mean` *(CompRoute default)*<br>• `Turn-Level Mean` (replace `seg.max()` with `seg.mean()` in `compress_turn_level_doc_protected`)<br>• `Layer-Level Max` (replace uniform mean across `L18..L34` with element-wise `max` across layers) |
| **4. Structural Guards** *(`L18..L34`, Top-4 fixed)* | • `w/o Document-Header Guard` (remove `1e6` pin on `[start:header_end]` and disable `DOC_ROLES` separate protection)<br>• `w/o Turn-Boundary Alignment` (apply pure token-level Top-$\kappa$ dropping to multi-turn `dialog` and `longmem` instead of whole-turn selection) |

> **Cost Efficiency Note:** Each ablation variant produces at most ~309 routed compressed prompts (many overlapping across variants or already in `scaleup_server_Qwen2.5-72B-Instruct-AWQ.jsonl`). Deduplicating all Module 3 prompts by `pkey` before a single batched vLLM 72B-AWQ pass means all ~12 ablation variants total only **~2,800–3,300 unique short (~30% length) prompts** ($\approx$ **30–45 minutes total** on an 80–96 GB GPU!).

---

## 6. Execution Order & Engineering Guardrails (New Server Runbook)

### 6.1 Recommended Execution Order (Cheapest & Fastest First!)

```bash
# ==============================================================================
# PHASE 0: Environment & Migration Sanity Check (CPU, ~1 min)
# ==============================================================================
cd /path/to/shared_signal
# 1) Create fresh Python 3.12 venv matched to the NEW server's CUDA driver
#    (Check `nvidia-smi` CUDA version first: cu128 -> vllm==0.11.2, cu129/130 -> latest vllm)
python3.12 -m venv .venv && source .venv/bin/activate
pip install uv
uv pip install -r requirements.txt vllm llmlingua matplotlib scipy tabulate

# 2) Verify migrated 72B & Judge caches (MUST see 4129 and 4223 lines!)
wc -l data/api_cache/scaleup_server_Qwen2.5-72B-Instruct-AWQ.jsonl
wc -l data/api_cache/e2e_judge_Llama-3.1-8B-Instruct.jsonl

# 3) Rebuild raw turn-structured benchmark JSONLs (1,030 samples) matching manifest_70b IDs
python3 src/05_build_diverse_benchmark.py --out_dir data/datasets

# ==============================================================================
# PHASE 1: Single-Pass 3B Full-Layer & Per-Head Signal Extraction (~15 min GPU)
# ==============================================================================
# Implement `scripts/run_extract_3b_full.py` reusing `02`/`06`/`13a`/`14a` logic:
#   - 1 pass on Qwen/Qwen2.5-3B-Instruct (bfloat16, lastrow SDPA):
#       * Save all 36 layers last-token hidden states [1030, 36, 2048] fp16 (~151 MB)
#       * Save all 36 layers relative residual norms [1030, 36] fp32
#       * Save per-band & per-K token scores (L18..L34 for K={1,2,4,8,16} + Layer-Max;
#         L27, L0..L17, L0..L35, L30..L35 for K=4) + SnapKV W=32 scores (~180 MB)
#       * Save step-by-step greedy decode entropies/probs/prefixes for m<=64 (check exact match with manifest_70b local_pred!)
#   - Checkpoint every 20 instances to .jsonl/.pt
CUDA_VISIBLE_DEVICES=0 python3 -u scripts/run_extract_3b_full.py \
  --manifest data/handoff_70b/manifest_70b.json.gz \
  --datasets data/datasets/div_coqa.jsonl data/datasets/div_longmemeval.jsonl data/datasets/div_longbench.jsonl \
  --out_dir data/features_acl2027 --seed 42

# ==============================================================================
# PHASE 2: Cheap CPU Analyses — Full L0..L35 Sweep & Level-1 Router OOF (~3 min CPU)
# ==============================================================================
# Run CPU-only 4-Family LOTO routing & nested auto-layer selection BEFORE touching 72B!
python3 -u scripts/run_ablations.py --stage routing_sweep \
  --feat_dir data/features_acl2027 --out_dir results/acl2027/ablations --seed 42

# ==============================================================================
# PHASE 3: Module 1 — Unified Single-GPU Profiling & 4K–32K Scaling (~15 min GPU)
# ==============================================================================
# Run sequentially with strict GPU cleanup between each model (5 warmup + 10 runs / N=100)
CUDA_VISIBLE_DEVICES=0 python3 -u scripts/run_profiling.py \
  --feat_dir data/features_acl2027 \
  --lengths 4096 8192 16384 32768 \
  --warmup 5 --runs 10 --n_stratified 100 \
  --out_dir results/acl2027/profiling --seed 42

# ==============================================================================
# PHASE 4: Module 2 — Baseline Feature/Prompt Prep + Batched 72B Eval + Judge
# ==============================================================================
# Step 4A: Extract external router features (RouteLLM BERT/MF/8B, AutoMix, SPECTRA 2-pass)
#          and compressed prompts (Random, LLMLingua-2, LongLLMLingua, SnapKV, CompRoute)
#          Checkpointing every 20 items; release GPU between every model!
CUDA_VISIBLE_DEVICES=0 python3 -u scripts/run_baselines.py --stage prepare \
  --feat_dir data/features_acl2027 --out_dir results/acl2027/baselines --seed 42

# Step 4B: Deduplicate all uncached Module 2 + Module 3 prompts against
#          `data/api_cache/scaleup_server_Qwen2.5-72B-Instruct-AWQ.jsonl`
#          and run ONE batched vLLM 72B-AWQ pass (checkpoint every 20 items)!
CUDA_VISIBLE_DEVICES=0 python3 -u scripts/run_baselines.py --stage infer_72b_and_judge \
  --server_model Qwen/Qwen2.5-72B-Instruct-AWQ \
  --judge_model meta-llama/Llama-3.1-8B-Instruct \
  --server_cache data/api_cache/scaleup_server_Qwen2.5-72B-Instruct-AWQ.jsonl \
  --judge_cache data/api_cache/e2e_judge_Llama-3.1-8B-Instruct.jsonl \
  --out_dir results/acl2027/baselines --seed 42

# ==============================================================================
# PHASE 5: Module 3 — Compression Ablation 72B Eval + LaTeX Table & Figure Export
# ==============================================================================
CUDA_VISIBLE_DEVICES=0 python3 -u scripts/run_ablations.py --stage compression_eval \
  --feat_dir data/features_acl2027 \
  --server_cache data/api_cache/scaleup_server_Qwen2.5-72B-Instruct-AWQ.jsonl \
  --judge_cache data/api_cache/e2e_judge_Llama-3.1-8B-Instruct.jsonl \
  --out_dir results/acl2027/ablations --seed 42

# Export publication-ready LaTeX tables (.tex) + JSON/CSV summaries + Figures 1–4
python3 -u scripts/export_acl_tables_and_figures.py \
  --results_dir results/acl2027 --out_dir results/acl2027/paper_assets
```

### 6.2 Mandatory Engineering Guardrails

1. **Universal SHA-256 Cache Reuse (NEVER Duplicate 72B Calls):**
   - Always use the exact prompt hash from `src/20a_export_70b_payloads.py`:
     `pkey = hashlib.sha256(f"{context}\n<<<Q>>>\n{query}".encode("utf-8")).hexdigest()[:24]`
   - Always use the exact judge hash from `src/20b_run_70b_server_eval.py`:
     `jkey = hashlib.sha256(f"{judge_model}::{sid}::{response}".encode("utf-8")).hexdigest()`
   - **Important:** When building `all_pairs` for judging, always iterate over `(sample_id, resp)` across `samples` AND every plan's `routed_map` (not only deduplicated `prompts`), preserving the bugfix already committed in `src/20b_run_70b_server_eval.py`.
2. **Checkpointing Every 20 Items:**
   - Every GPU extraction, baseline compressor (LLMLingua-2 / LongLLMLingua), 72B vLLM batch, and Judge loop MUST flush to append-only `.jsonl` every **20 items** and skip already-present `instance_id` / `pkey` / `jkey` on resume.
3. **Strict GPU Memory Cleanup Between Models:**
   - Never hold two LLMs in VRAM simultaneously. After finishing any model (3B, LLMLingua-2, RouteLLM, 72B-AWQ vLLM, Llama-3.1-8B Judge), execute:
     ```python
     del model  # or del llm
     gc.collect()
     torch.cuda.empty_cache()
     torch.cuda.ipc_collect()
     ```
   - For vLLM V1 subprocesses, prefer running 72B generation (`--stage infer_72b`) and Judge (`--stage judge`) in separate sequential Python subprocesses (or verify `EngineCore` exits before loading Llama-3.1-8B) to guarantee 100% VRAM release.
4. **Cloud Output Token Logging:**
   - For every 72B-AWQ response (both cached and newly generated), compute exact `cloud_out_tokens = len(qwen_tok.encode(resp, add_special_tokens=False))` and `cloud_in_tokens = len(qwen_tok.encode(rendered_prompt, add_special_tokens=False))` so Table 2 reports exact input/output token budgets and API cost without re-generating cached outputs.
5. **Deterministic Seeds & Output Contract:**
   - Fix `seed=42` (`random`, `numpy`, `torch`, `sklearn`).
   - Every module must write clean `.csv`, `.json` (with full metadata: GPU name, CUDA/vLLM versions, timestamps, exact sample counts), and LaTeX-ready `.tex` table snippets under `results/acl2027/`.
