# RTX PRO 6000 (96GB) — 70B 대형 서버 스케일업 실행 가이드

이 문서는 기존 RTX 4090에서 완료된 로컬 SLM(`Qwen2.5-3B-Instruct`) 실험을 **재추출 없이 그대로 이어받아**, **RTX PRO 6000 (96GB VRAM)**에서 **70B급 대형 서버 LLM**으로 즉시 스케일업 평가하기 위한 실행 가이드입니다.

---

## 1. 무엇을 옮기면 되는가? (초경량 Handoff)

`data/` 전체(`1.1 GB`)를 옮길 필요가 없습니다.  
기존 RTX 4090에서 `src/20a_export_70b_payloads.py`로 생성한 **압축 번들 2개(`~5~10 MB` 수준)**만 옮기면 됩니다.

| 항목 | 위치 | 용도 |
|---|---|---|
| 코드 + 기존 결과 | GitHub 레포 `git clone` | 전체 스크립트 및 7B 기준선 결과 |
| 70B 평가 번들 | `data/handoff_70b/unique_prompts_70b.jsonl.gz` | 1,030건 Full Context + 모든 라우터·압축 조건 고유 프롬프트 (LLMLingua-2 포함) |
| 70B 매니페스트 | `data/handoff_70b/manifest_70b.json.gz` | 1,030건 메타데이터, `k=20` LOTO 라우터 점수, 로컬 3B 응답 및 플랜 정의 |

### (기존 RTX 4090에서 번들 전송 예시)
```bash
# 기존 서버에서 번들 생성 (이미 완료되어 있으면 생략)
python3 src/20a_export_70b_payloads.py

# PRO 6000 서버로 2개 파일만 복사 (수 초 소요)
scp -r data/handoff_70b <user>@<pro6000_host>:~/shared_prefill_v2/data/
```

---

## 2. RTX PRO 6000 (96GB) 환경 구축

```bash
git clone <GITHUB_REPO_URL> shared_prefill_v2
cd shared_prefill_v2

python3 -m venv .venv
source .venv/bin/activate

# 권장: vLLM 설치 (70B 배치 추론 속도 5~10배 빠름)
pip install torch transformers accelerate vllm scipy pandas tqdm pyyaml
# (선택) transformers 4-bit 폴백 사용 시:
# pip install bitsandbytes
```

---

## 3. 권장 70B 서버 모델 & 독립 Judge 조합 (96GB 단일 GPU 기준)

| 실험 트랙 | 서버 LLM (`--server_model`) | 예상 VRAM | 독립 Judge (`--judge_model`) | 특징 |
|---|---|---:|---|---|
| **Track 1 (주력 — Qwen 계열 스케일업)** | `Qwen/Qwen2.5-72B-Instruct-AWQ` | ~42 GB | `meta-llama/Llama-3.1-8B-Instruct` | 기존 3B→7B 결과를 3B→72B로 직접 확장, vLLM 초고속 |
| **Track 2 (교차 계열 70B — 편향 완전 차단)** | `casperhansen/llama-3.3-70b-instruct-awq` 또는 `meta-llama/Llama-3.3-70B-Instruct` (`--load_in_4bit`) | ~42~45 GB | `google/gemma-2-9b-it` | Local(Qwen) / Server(Llama) / Judge(Gemma) 3자 완전 분리 |
| **Track 3 (FP8 무손실급, Blackwell 네이티브)** | `Qwen/Qwen2.5-72B-Instruct-FP8` 또는 `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic` | ~74 GB | `meta-llama/Llama-3.1-8B-Instruct` 또는 `google/gemma-2-9b-it` | PRO 6000 (Blackwell FP8) 성능 극대화 |

> **참고:** `20b_run_70b_server_eval.py`는 70B 서버 추론이 끝나고 GPU 메모리를 완전히 비운 뒤 Judge 모델을 로드하므로 96GB 단일 GPU에서 OOM 없이 안전하게 순차 실행됩니다.

---

## 4. 1커맨드 실행 (중단 후 재시작 자동 캐시 복구 지원)

### Track 1: `Qwen2.5-72B-Instruct-AWQ` + `Llama-3.1-8B` Judge (vLLM, 권장)
```bash
CUDA_VISIBLE_DEVICES=0 python3 -u src/20b_run_70b_server_eval.py \
  --server_model Qwen/Qwen2.5-72B-Instruct-AWQ \
  --backend vllm \
  --quantization awq \
  --max_model_len 10240 \
  --gpu_mem_util 0.90 \
  --judge_model meta-llama/Llama-3.1-8B-Instruct
```

### Track 2: `Llama-3.3-70B-Instruct` (4-bit NF4, Transformers 폴백 예시)
```bash
CUDA_VISIBLE_DEVICES=0 python3 -u src/20b_run_70b_server_eval.py \
  --server_model meta-llama/Llama-3.3-70B-Instruct \
  --backend transformers \
  --load_in_4bit \
  --batch_size 2 \
  --judge_model google/gemma-2-9b-it
```

---

## 5. 실행 완료 시 자동 생성되는 결과물

`results/scaleup_70b_<SERVER_MODEL>/` 아래에 논문 표에 바로 들어갈 CSV 2종이 저장됩니다:

1. **`70b_all_results_<SERVER>_judge_<JUDGE>.csv`**
   - `Ref_Local_SLM_Only` (0%) & `Ref_Server_70B_100%` (100% 상한)
   - **2D 서버 토큰 Pareto:** `Cas64_off{15,20,30,40}_topk4_k{20,30,40}` + `IsoTok_FullAcc_Cas64` + `dValAcc_pp_vs_IsoFull` + **`Token_Savings_x`**
   - **Early-Exit Pareto (`30%` 오프로딩):** `m=0, 8, 16, 64` × `{Full_Context, midlate:c_topk4 k=30%}`
   - **외부 압축 베이스라인 (`m=64`, `m=8`):** `C0_base`, `late5:c_uniform`, `Ext_LeadTail`, `Ext_LLMLingua2` vs `midlate:c_topk4` (+ 콘솔에 McNemar exact p-value 자동 출력)
   - **외부 라우팅 베이스라인 (`30%` 오프로딩):** `Random`, `R0_final_entropy`, `SelfVerify_Post` vs Ours
   - **4개 과제군별 분해:** `Acc_dialog`, `Acc_multihop`, `Acc_singledoc`, `Acc_longmem`
2. **`70b_full_context_curve_cas64.csv`**
   - `offload = 0%..100%` 1% 단위 무압축 `Full_Context` Pareto 곡선 (Fig 1 70B 버전 그리기용)

---

## 6. 예상 소요 시간 (RTX PRO 6000 96GB + vLLM 기준)

- 고유 프롬프트 수: 약 **3,000~3,500건** (1,030건 Full Context + 20~40% 압축 프롬프트 중복 제거 합계)
- vLLM 72B-AWQ 추론 속도: 약 25~40 req/min → **약 1.5~2시간** (중간에 끊겨도 `data/api_cache/scaleup_server_*.jsonl`에서 128건 단위로 자동 이어서 실행)
- 독립 Judge 채점 (`Llama-3.1-8B` / `Gemma-2-9B`, 1-token forward): **약 2~3분**
