#!/usr/bin/env bash
# 自训划痕 UNet + 官方 Global/人脸权重
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CUSTOM="$ROOT/model/checkpoints/custom/global/detection/FT_Epoch_latest.pt"
if [[ ! -f "$CUSTOM" ]]; then
  echo "WARN: custom scratch weights not found: $CUSTOM" >&2
  echo "WARN: will fall back to official scratch weights if present" >&2
fi
export MODEL_WEIGHT_PROFILE=custom
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
echo "MODEL_WEIGHT_PROFILE=custom"
echo "Global: checkpoints/global/restoration/ (fallback official/)"
exec python -m uvicorn model.api.main:app --reload --host 0.0.0.0 --port 8000
