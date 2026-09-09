#!/usr/bin/env bash
# 从 Microsoft 官方 Release 下载预训练权重，安装到 model/checkpoints/official/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DOWNLOAD_DIR="$ROOT/model/checkpoints/_downloads"
OFFICIAL="$ROOT/model/checkpoints/official"

GLOBAL_URL="https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0/global_checkpoints.zip"
FACE_URL="https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0/face_checkpoints.zip"

GLOBAL_ZIP="$DOWNLOAD_DIR/global_checkpoints.zip"
FACE_ZIP="$DOWNLOAD_DIR/face_checkpoints.zip"

SKIP_DOWNLOAD=0
for arg in "$@"; do
  case "$arg" in
    --skip-download) SKIP_DOWNLOAD=1 ;;
  esac
done

mkdir -p "$DOWNLOAD_DIR" "$OFFICIAL/global/detection" "$OFFICIAL/face"

download() {
  local url="$1" out="$2"
  if [[ -f "$out" ]]; then
    echo "已存在，跳过下载: $out"
    return
  fi
  echo "下载: $url"
  curl -L --fail --retry 3 --retry-delay 5 -o "$out" "$url"
}

if [[ "$SKIP_DOWNLOAD" -eq 0 ]]; then
  download "$GLOBAL_URL" "$GLOBAL_ZIP"
  download "$FACE_URL" "$FACE_ZIP"
fi

TMP_G="$DOWNLOAD_DIR/_extract_global"
TMP_F="$DOWNLOAD_DIR/_extract_face"
rm -rf "$TMP_G" "$TMP_F"
mkdir -p "$TMP_G" "$TMP_F"
unzip -o "$GLOBAL_ZIP" -d "$TMP_G"
unzip -o "$FACE_ZIP" -d "$TMP_F"

GCKPT="$TMP_G/checkpoints"
FCKPT="$TMP_F/checkpoints"
[[ -d "$GCKPT" ]] || GCKPT="$TMP_G"
[[ -d "$FCKPT" ]] || FCKPT="$TMP_F"

copy_tree() {
  local from="$1" to="$2"
  if [[ ! -e "$from" ]]; then
    echo "SKIP (missing) $from"
    return 1
  fi
  mkdir -p "$(dirname "$to")"
  rm -rf "$to"
  cp -r "$from" "$to"
  echo "OK $to"
}

copy_tree "$GCKPT/restoration" "$OFFICIAL/global/restoration" || true
copy_tree "$GCKPT/detection/FT_Epoch_latest.pt" "$OFFICIAL/global/detection/FT_Epoch_latest.pt" || true
copy_tree "$FCKPT/Setting_9_epoch_100" "$OFFICIAL/face/Setting_9_epoch_100" || true
copy_tree "$FCKPT/FaceSR_512" "$OFFICIAL/face/FaceSR_512" || true

echo ""
echo "权重已安装到: $OFFICIAL"
echo "验证: python model/scripts/smoke_test.py"
echo "启动: ./model/scripts/start_model_official.sh"
