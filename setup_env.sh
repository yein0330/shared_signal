#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "[Setup] Conflict-Aware Shared Prefill (RTX 4090 Edition)"
echo "============================================================"

# 1. 작업 디렉터리 트리 생성
mkdir -p data/datasets data/features data/payloads data/api_cache results logs

# 2. uv 설치 여부 확인 및 가상환경(.venv) 생성
if ! command -v uv &> /dev/null; then
    echo "[Info] uv가 없어 pip로 설치합니다..."
    pip install -q uv
fi

if [ ! -d ".venv" ]; then
    echo "[Info] Python 가상환경(.venv) 생성 중..."
    uv venv .venv --python 3.10
fi

source .venv/bin/activate

# 3. PyTorch (CUDA 12.4 기준 — RTX 4090 Ada Lovelace BF16 최적화) 및 의존성 설치
echo "[Info] PyTorch 및 필수 패키지 설치 중..."
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt

# 4. GPU 및 BF16 정상 인식 확인
python3 - << 'EOF'
import torch
print("-" * 60)
print(f"PyTorch Version : {torch.__version__}")
print(f"CUDA Available  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Count       : {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  [GPU {i}] {props.name} | {props.total_memory / 1e9:.2f} GB")
    print(f"BF16 Supported  : {torch.cuda.is_bf16_supported()}")
print("-" * 60)
EOF

echo "[Done] 환경 구축 완료! 실행 전 HF_TOKEN 환경변수를 설정해 주세요:"
echo "       export HF_TOKEN='hf_your_token_here'"
