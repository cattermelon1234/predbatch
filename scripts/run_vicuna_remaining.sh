#!/usr/bin/env bash
set -euo pipefail

: "${WORK:?Set WORK to the extraction workspace on persistent storage}"
: "${PYTHON:?Set PYTHON to the Python in the extraction environment executable}"

cd "$(dirname "$0")/.."
test "$(cat "$WORK/pilot10-exit-status")" = 0
test -f "$WORK/features-pilot10/validation.json"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$WORK/hf-cache}"
export HF_HUB_DISABLE_PROGRESS_BARS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if ! test -f "$WORK/prepared-remaining90/manifest.json"; then
  "$PYTHON" -u -m scripts.prepare_vicuna_dataset --remaining-after-pilot \
    --output "$WORK/prepared-remaining90"
fi
"$PYTHON" -u -m scripts.check_vicuna_partition "$WORK" | tee "$WORK/remaining90-partitions.json"
HF_HUB_OFFLINE=1 "$PYTHON" -u -m scripts.extract_vicuna_features \
  --input "$WORK/prepared-remaining90" --output "$WORK/features-remaining90" --batch-size 32
"$PYTHON" -u -m scripts.audit_vicuna_dataset --input "$WORK/prepared-remaining90" \
  --output "$WORK/features-remaining90" > "$WORK/features-remaining90/validation.json.tmp"
mv "$WORK/features-remaining90/validation.json.tmp" "$WORK/features-remaining90/validation.json"
cat "$WORK/features-remaining90/validation.json"
