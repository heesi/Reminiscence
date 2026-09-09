#!/usr/bin/env bash
# 使用官方预训练权重启动 Model 服务
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export MODEL_WEIGHT_PROFILE=official
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
echo "MODEL_WEIGHT_PROFILE=official"
echo "checkpoint root: model/checkpoints/official/"
exec python -m uvicorn model.api.main:app --reload --host 0.0.0.0 --port 8000
