# Conflict-Aware Shared Prefill — RTX 4090 (24GB) 실행 패키지

Ubuntu Linux + **NVIDIA RTX 4090 (24GB, Ada Lovelace)** 워크스테이션에서 **SLM 공유 프리필 기반 로컬/서버 라우팅(R0~R3)**과 **멀티턴/단일턴 충돌 인지형 문맥 압축(C0~C3)**을 재현·비교하기 위한 독립 실행 패키지입니다.

---

## 1. 디렉터리 구조

```text
rtx4090_shared_prefill_v2/
├── README.md                       # 실행 가이드 및 트러블슈팅
├── config.yaml                     # 모델, 데이터셋, 하이퍼파라미터 중앙 설정
├── requirements.txt                # 필수 Python 패키지
├── setup_env.sh                    # 가상환경(.venv) 구축 및 GPU/BF16 점검
├── run_all.sh                      # Step 1 ~ Step 4 순차 실행 스크립트
└── src/
    ├── metrics.py                  # SQuAD/LongBench 표준 Token-F1 & EM 채점기
    ├── 01_collect_datasets.py      # LongBench, LongMemEval, CoQA 수집 (+ 개인 스냅샷 옵션)
    ├── 02_extract_features.py      # RTX 4090 BF16 1회 Shared Prefill + KV Cache 로컬 디코딩
    ├── 03_ablation_and_compress.py # 오프라인 R0~R3 AUROC(Subtype 분해) + C0~C3 압축 생성
    └── 04_eval_server_api.py       # Stage 2 서버 LLM API 평가 (SHA-256 중복 과금 방지 캐시)
```

---

## 2. 빠른 시작 (Quick Start)

```bash
# 1. 압축 해제 및 이동
unzip rtx4090_shared_prefill_v2.zip
cd rtx4090_shared_prefill_v2

# 2. 실행 권한 부여 및 환경 구축
chmod +x setup_env.sh run_all.sh
./setup_env.sh

# 3. Hugging Face 토큰 등록
export HF_TOKEN="hf_your_token_here"

# 4. (권장) 5개 샘플로 빠른 파이프라인 정상 동작 확인 (약 1분 소요)
source .venv/bin/activate
python3 src/01_collect_datasets.py --config config.yaml
CUDA_VISIBLE_DEVICES=0 python3 src/02_extract_features.py --config config.yaml --max_samples 5
python3 src/03_ablation_and_compress.py --config config.yaml

# 5. 전체 실행 (백그라운드 실행 권장)
nohup env CUDA_VISIBLE_DEVICES=0 bash run_all.sh > logs/run_all.log 2>&1 &
tail -f logs/run_all.log
```

---

## 3. RTX 4090 (24GB) 메모리 최적화 및 주의사항

1. **어텐션 백엔드 (`attn_implementation: "eager"`):**
   * `output_attentions=True`로 레이어별 어텐션 맵을 얻기 위해 `eager` 백엔드를 사용합니다.
   * `Qwen2.5-3B-Instruct (BF16)` 기준 `max_context_tokens: 4096`에서 24GB VRAM 내에 안정적으로 동작합니다.
   * 만약 7B~8B 모델을 로컬 SLM으로 올릴 경우 `config.yaml`의 `max_context_tokens`를 `2048`~`3072`로 낮춰 OOM을 방지하세요.
2. **메모리 단편화 방지:**
   * `run_all.sh`에 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`가 기본 설정되어 있습니다.
3. **다중 데이터셋 순차 실험:**
   * `02_extract_features.py`와 `03_ablation_and_compress.py`는 `--dataset` 인자를 지원하므로 `config.yaml`을 수정하지 않고도 데이터셋별 실험을 연속 실행할 수 있습니다:
   ```bash
   python3 src/02_extract_features.py --dataset data/datasets/longbench_multihop_300.jsonl
   python3 src/03_ablation_and_compress.py --dataset data/datasets/longbench_multihop_300.jsonl
   ```
4. **Stage 2 서버 LLM API 평가 실행:**
   * Step 3의 AUROC 표와 생성된 페이로드(`data/payloads/`)를 먼저 확인한 뒤, API 호출을 시작하려면 아래처럼 `--run` 플래그를 붙여 실행하세요:
   ```bash
   python3 src/04_eval_server_api.py --config config.yaml --run
   ```
