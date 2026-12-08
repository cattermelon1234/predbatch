#!/usr/bin/env bash
# Matched INT4 Vicuna decode groups with a frozen token trace.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

arms=(stock fixed-1 fixed-2 fixed-4 fixed-8 fixed-16
      adaptive-minimum adaptive-p10 adaptive-oracle-minimum)
out=runs/decode-step-awq
count=200
rate=${RATE:-2}
case "$rate" in 2|4) ;; *) echo "RATE must be 2 or 4." >&2; exit 2 ;; esac
seed=42
blocks=256
case "${1:-benchmark}" in
  --plan)
    printf 'INT4 AWQ, %s prompts, %s offered requests/s, seed %s, %s KV blocks\n' \
      "$count" "$rate" "$seed" "$blocks"
    printf '%s\n' "${arms[@]}"
    exit 0
    ;;
  --smoke)
    out="$out/smoke-batch-statistics"
    arms=(adaptive-oracle-minimum adaptive-minimum adaptive-p10)
    count=6
    rate=30
    ;;
  benchmark) ;;
  *) echo "Usage: bash $0 [benchmark|--plan|--smoke]" >&2; exit 2 ;;
esac

source scripts/node_env.sh
source .venv/bin/activate
export PYTHONPATH="$PWD/third_party/vllm${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$out/logs"
exec 9>runs/.kv-admission-overnight.lock
flock -n 9 || { echo "Another replay is using the benchmark lock." >&2; exit 1; }
pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z "$pids" ]] || { echo "A GPU compute process is already active." >&2; exit 1; }

model=$(python - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    "TheBloke/vicuna-13B-v1.5-AWQ",
    revision="ba797e56e4d65473c7fb01cded6bdb79a85dfa68",
    allow_patterns=["*.json", "tokenizer.model", "model.safetensors"],
))
PY
)
fp16=$(cat runs/vicuna-baseline/model-path.txt)
cmp "$fp16/tokenizer.model" "$model/tokenizer.model"
trace="$out/reference.json"
python - "$trace" "$count" <<'PY'
import json
import sys
from pathlib import Path

trace = Path(sys.argv[1])
count = int(sys.argv[2])
frozen = json.loads(Path("runs/kv-admission-overnight/reference.json").read_text())
expected = Path("runs/lease-replay-any-turn/dataset.sha256").read_text().split()[0]
if frozen["dataset_sha256"] != expected or len(frozen["requests"]) < count:
    raise SystemExit("The frozen trace does not match the verified workload")
frozen["requests"] = frozen["requests"][:count]
if count < 200:
    for request in frozen["requests"]:
        request["output"] = request["output"][:48]
if trace.exists():
    if json.loads(trace.read_text()) != frozen:
        raise SystemExit("The saved replay trace differs from the intended workload")
else:
    temporary = trace.with_suffix(".tmp")
    temporary.write_text(json.dumps(frozen, separators=(",", ":")) + "\n")
    temporary.replace(trace)
PY

build_dir=$(mktemp -d "${TMPDIR:-/tmp}/predbatch-awq-loop.XXXXXX")
trap 'rm -f -- "$build_dir/libpredbatch_decode_loop.so"; rmdir -- "$build_dir"' EXIT
export PREDBATCH_DECODE_LOOP_LIBRARY="$build_dir/libpredbatch_decode_loop.so"
nvcc -O2 -arch=native -rdc=true --shared -Xcompiler=-fPIC \
  third_party/vllm/vllm/v1/worker/gpu/decode_step_loop.cu -o "$PREDBATCH_DECODE_LOOP_LIBRARY"

for arm in "${arms[@]}"; do
  result="$out/$arm-r$rate-s$seed-kv$blocks.json"
  log="$out/logs/$arm.log"
  if [[ ! -f "$result" ]]; then
    echo "Starting $arm on INT4 Vicuna"
    timeout --kill-after=15s 1200s python -u scripts/kv_admission_replay.py run \
      --trace "$trace" --out "$out" --awq-model "$model" --arm "$arm" \
      --rate "$rate" --seed "$seed" --kv-blocks "$blocks" >"$log" 2>&1 || {
      tail -30 "$log" >&2
      exit 1
    }
  fi
  if ! python - "$result" "$trace" "$log" "$arm" "$model" "$count" "$blocks" "$rate" "$seed" <<'PY'
import hashlib
import json
import re
import sys
from pathlib import Path

result, trace, log, arm, model, count, blocks, rate, seed = sys.argv[1:]
row = json.loads(Path(result).read_text())
valid = (
    row["arm"] == arm
    and row["completed"] == int(count)
    and row["trace_sha256"] == hashlib.sha256(Path(trace).read_bytes()).hexdigest()
    and row["model_revision"] == Path(model).name
    and row["quantization"] == "awq_marlin"
    and row["kv_blocks_requested"] == int(blocks)
    and row["offered_requests_per_s"] == float(rate)
    and row["seed"] == int(seed)
)
if not valid:
    raise SystemExit("Saved result differs from the requested checkpoint, trace, or trial settings")
if arm != "stock":
    text = Path(log).read_text()
    sizes = re.findall(r"Grouped GPU decode completed (\d+) step", text)
    if not sizes or (
        (arm == "adaptive-oracle-minimum" or arm.startswith("fixed-") and arm != "fixed-1")
        and max(map(int, sizes)) < 2
    ):
        raise SystemExit("The intended GPU decode grouping did not run")
    if arm.startswith("adaptive-") and arm != "adaptive-oracle-minimum":
        predictions = re.findall(r"Decode experiment MLP predictions: (\d+)", text)
        if not predictions or int(predictions[-1]) < int(count):
            raise SystemExit("The MLP was not exercised on the full trial")
PY
  then
    mv -- "$result" "$result.invalid"
    exit 1
  fi
  python scripts/kv_admission_replay.py report --out "$out"
done
