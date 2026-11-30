#!/usr/bin/env bash
# 모델 일반화 실험: 확장 피처 추출 -> query-only 추출 -> judge 라벨 (모델 1개 = GPU 1장)
# usage: bash run_cross_model.sh <gpu> <hf_model> <tag>
set -euo pipefail
GPU=$1; MODEL=$2; TAG=$3; D=data/features_ext/$TAG
export CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
source .venv/bin/activate; mkdir -p $D
X="python3 src/06_extract_extended_features.py --model $MODEL --attn lastrow"
$X --dataset data/datasets/div_coqa.jsonl --out $D/coqa.pt
$X --dataset data/datasets/div_longmemeval.jsonl --out $D/lme.pt
$X --dataset data/datasets/div_longbench.jsonl --out $D/lb.pt
python3 src/09_task_capability_probe.py --extract --feat_dir $D --model $MODEL
python3 src/07_judge_labels.py --features_glob "$D/[!jq]*.pt" --out $D/judge_labels.json
echo "[ALL DONE] $TAG"
