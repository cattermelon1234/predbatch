#!/usr/bin/env bash
# Capture 600 continuations, calibrate KV pressure, and replay paired trials.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

arms=(stock fixed-32 fixed-64 mlp oracle)
seeds=(42 43 44)
num_prompts=600
rate=4
roomy_blocks=192
pressure_candidates=(128 112 96)
budget_seconds=$((7 * 3600))
out=runs/kv-admission-overnight
trace="$out/reference.json"
driver=scripts/kv_admission_replay.py

write_plan() {
  local pressure=$1 seed blocks arm
  printf 'seed,rate,kv_blocks,arm\n'
  for seed in "${seeds[@]}"; do
    for blocks in "$pressure" "$roomy_blocks"; do
      for arm in "${arms[@]}"; do
        printf '%s,%s,%s,%s\n' "$seed" "$rate" "$blocks" "$arm"
      done
    done
  done
}

case "${1:-run}" in
  --plan)
    printf 'Prompts: %s. Pressure candidates: %s. Hard deadline: 7 hours.\n' \
      "$num_prompts" "${pressure_candidates[*]}"
    write_plan "${pressure_candidates[0]}"
    exit 0
    ;;
  run) ;;
  *) echo "Usage: bash $0 [--plan]" >&2; exit 2 ;;
esac

deadline=$((SECONDS + budget_seconds))
source scripts/node_env.sh
source .venv/bin/activate
export PYTHONPATH="$PWD/third_party/vllm${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$out/logs" "$out/pilots"
exec 9>runs/.kv-admission-overnight.lock
flock -n 9 || { echo "Another overnight KV run is active." >&2; exit 1; }

gpu_idle() {
  local pids
  pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || return 1
  [[ -z "$pids" ]] || { echo "A GPU compute process is already active." >&2; return 1; }
}

run_bounded() {
  local limit=$1 available=$((deadline - SECONDS - 45))
  shift
  if ((available < 30)); then return 124; fi
  if ((available > limit)); then available=$limit; fi
  timeout --kill-after=15s "${available}s" "$@"
}

if [[ ! -f "$trace" ]]; then
  gpu_idle
  echo "Capturing $num_prompts frozen continuations"
  run_bounded 2400 python -u "$driver" capture --trace "$trace" --num-prompts "$num_prompts" \
    >"$out/logs/capture.log" 2>&1
fi
python - "$trace" "$num_prompts" <<'PY'
import json
import sys
from pathlib import Path

path, count = sys.argv[1:]
trace = json.loads(Path(path).read_text())
expected = Path("runs/lease-replay-any-turn/dataset.sha256").read_text().split()[0]
if trace.get("dataset_sha256") != expected or len(trace["requests"]) != int(count):
    raise SystemExit(f"{path} does not match the intended workload")
PY
trace_hash=$(sha256sum "$trace" | cut -d ' ' -f1)

validate_result() {
  python - "$1" "$2" "$3" "$4" "$trace_hash" "$num_prompts" "$rate" <<'PY'
import json
import sys
from pathlib import Path

path, arm, seed, blocks, digest, count, rate = sys.argv[1:]
row = json.loads(Path(path).read_text())
if not (
    row["arm"] == arm
    and row["seed"] == int(seed)
    and row["actual_kv_blocks"] == int(blocks)
    and row["trace_sha256"] == digest
    and row["completed"] == int(count)
    and row["offered_requests_per_s"] == float(rate)
):
    raise SystemExit(f"Saved result has a different configuration: {path}")
PY
}

run_trial() {
  local arm=$1 seed=$2 blocks=$3 directory=$4 name result
  name="$arm-r$rate-s$seed-kv$blocks"
  result="$directory/$name.json"
  if [[ -f "$result" ]]; then
    validate_result "$result" "$arm" "$seed" "$blocks" || return
    echo "Reusing $result"
    return
  fi
  gpu_idle || return 125
  echo "Starting $name"
  run_bounded 1500 python -u "$driver" run --trace "$trace" --out "$directory" \
    --arm "$arm" --rate "$rate" --seed "$seed" --kv-blocks "$blocks" \
    >>"$out/logs/$name.log" 2>&1 || return
  validate_result "$result" "$arm" "$seed" "$blocks"
}

if [[ -s "$out/pressure-blocks.txt" ]]; then
  pressure=$(<"$out/pressure-blocks.txt")
  case "$pressure" in 128|112|96) ;; *) echo "Invalid saved pressure setting" >&2; exit 1 ;; esac
else
  pressure=""
  for blocks in "${pressure_candidates[@]}"; do
    run_trial stock 42 "$blocks" "$out/pilots"
    pressure=$blocks
    pilot="$out/pilots/stock-r$rate-s42-kv$blocks.json"
    if python - "$pilot" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    row = json.load(f)
print(f"Pilot: {row['preemptions']} preemptions, {row['recomputed_kv_tokens']} recomputed tokens")
raise SystemExit(not (row["preemptions"] and row["recomputed_kv_tokens"]))
PY
    then break; fi
    if [[ "$blocks" == "${pressure_candidates[-1]}" ]]; then
      echo "No pilot showed both preemptions and recomputation; using $blocks blocks and recording this limitation."
    fi
  done
  printf '%s\n' "$pressure" >"$out/pressure-blocks.tmp"
  mv "$out/pressure-blocks.tmp" "$out/pressure-blocks.txt"
fi

pilot_name="stock-r$rate-s42-kv$pressure.json"
validate_result "$out/pilots/$pilot_name" stock 42 "$pressure"
if [[ ! -f "$out/$pilot_name" ]]; then cp "$out/pilots/$pilot_name" "$out/$pilot_name"; fi
write_plan "$pressure" >"$out/trials.csv"
python "$driver" report --out "$out"

failed=0
while IFS=, read -r seed trial_rate blocks arm; do
  if run_trial "$arm" "$seed" "$blocks" "$out"; then
    python "$driver" report --out "$out"
  else
    status=$?
    echo "Trial exited $status: $arm, seed $seed, $blocks blocks"
    failed=$((failed + 1))
    if ((status == 125 || deadline - SECONDS < 75)); then break; fi
  fi
done < <(tail -n +2 "$out/trials.csv")

completed=$(awk 'END {print NR - 1}' "$out/summary.csv")
echo "Saved $completed of 30 planned results to $out/summary.csv"
if ((completed < 30 || failed > 0)); then exit 1; fi
