#!/usr/bin/env bash
# Run from the Lambda PredBatch serving checkout.
set -euo pipefail

policies=(stock fixed-1 fixed-2 fixed-4 fixed-8 fixed-16
          adaptive-minimum adaptive-p10 adaptive-oracle-minimum)
seeds=(43 44)
if [[ ${1:-} == --plan ]]; then
  printf 'Arrival seeds %s. 200 frozen requests, 2 offered requests/s, 256 KV blocks.\n' "${seeds[*]}"
  printf '%s\n' "${policies[@]}"
  exit 0
fi
if (($#)); then
  printf 'Usage: bash %s [--plan]\n' "$0" >&2
  exit 2
fi

source scripts/node_env.sh
source .venv/bin/activate
export PYTHONPATH="$PWD/third_party/vllm${PYTHONPATH:+:$PYTHONPATH}"
export PREDBATCH_PROFILE_DECODE_STEPS=0

original=runs/decode-step-awq
output=runs/decode-step-awq-repeats
trace="$original/reference.json"
digest=5614f8aec1168cf7903701fce9387feba9b6d311f39ecc90085447b4b249fae1
revision=ba797e56e4d65473c7fb01cded6bdb79a85dfa68
model=$(cat "$original/model-path.txt")
[[ -d "$model" && ${model##*/} == "$revision" ]]
printf '%s  %s\n' "$digest" "$trace" | sha256sum -c -

exec 9>runs/.kv-admission-overnight.lock
flock -n 9 || { echo "Another replay holds the benchmark lock." >&2; exit 1; }
require_idle_gpu() {
  local pids
  pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
  [[ -z "$pids" ]] || { echo "The GPU is in use. No trial was started." >&2; exit 1; }
}
require_idle_gpu

mkdir -p "$output/logs"
for policy in "${policies[@]}"; do
  name="$policy-r2-s42-kv256.json"
  cp -n "$original/$name" "$output/$name"
  cmp "$original/$name" "$output/$name"
done

build_dir=$(mktemp -d "${TMPDIR:-/tmp}/predbatch-awq-repeats.XXXXXX")
trap 'rm -f -- "$build_dir/libpredbatch_decode_loop.so"; rmdir -- "$build_dir"' EXIT
export PREDBATCH_DECODE_LOOP_LIBRARY="$build_dir/libpredbatch_decode_loop.so"
nvcc -O2 -arch=native -rdc=true --shared -Xcompiler=-fPIC \
  third_party/vllm/vllm/v1/worker/gpu/decode_step_loop.cu -o "$PREDBATCH_DECODE_LOOP_LIBRARY"

for seed in "${seeds[@]}"; do
  for ((index = 0; index < ${#policies[@]}; index++)); do
    if [[ $seed == 43 ]]; then
      policy=${policies[index]}
    else
      policy=${policies[${#policies[@]}-1-index]}
    fi
    name="$policy-r2-s$seed-kv256"
    result="$output/$name.json"
    if [[ ! -f "$result" ]]; then
      require_idle_gpu
      printf 'Starting %s\n' "$name"
      timeout --kill-after=15s 1200s python -u scripts/kv_admission_replay.py run \
        --trace "$trace" --out "$output" --awq-model "$model" --arm "$policy" \
        --rate 2 --seed "$seed" --kv-blocks 256 >"$output/logs/$name.log" 2>&1
    fi
    python - "$result" "$policy" "$seed" "$digest" "$revision" <<'PY'
import json
import sys
from pathlib import Path

path, policy, seed, digest, revision = sys.argv[1:]
row = json.loads(Path(path).read_text())
expected = {
    "arm": policy,
    "seed": int(seed),
    "trace_sha256": digest,
    "model_revision": revision,
    "quantization": "awq_marlin",
    "kv_blocks_requested": 256,
    "offered_requests_per_s": 2.0,
    "completed": 200,
    "output_tokens": 54_443,
}
if any(row.get(key) != value for key, value in expected.items()):
    raise SystemExit(f"Unexpected benchmark settings or output totals in {path}")
PY
    python scripts/kv_admission_replay.py report --out "$output"
  done
done
