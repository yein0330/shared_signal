#!/usr/bin/env bash
set -euo pipefail

# 사용할 RTX 4090 GPU 인덱스 지정 (멀티 GPU 서버인 경우 원하는 번호로 변경)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

source .venv/bin/activate

echo ">>> [Step 1] 데이터셋 수집 및 통합 JSONL 생성"
python3 src/01_collect_datasets.py --config config.yaml

echo ">>> [Step 2] RTX 4090 1회 Shared Prefill 피처 추출 & 로컬 채점"
python3 src/02_extract_features.py --config config.yaml

echo ">>> [Step 3] 오프라인 R0~R3 라우팅 Ablation & C0~C3 압축 페이로드 생성"
python3 src/03_ablation_and_compress.py --config config.yaml

echo ">>> [Step 4] Stage 2 서버 LLM API 평가 (config.yaml의 enabled=true일 때 실행)"
python3 src/04_eval_server_api.py --config config.yaml
