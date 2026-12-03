#!/usr/bin/env bash
# Profile the stock engine or orchestrate matched, unprofiled decode-step replays.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

mode=${1:-plan}
rates=${RATES:-2.0}
seeds=${REPLAY_SEEDS:-42}
arms=(stock fixed-1 fixed-2 fixed-4 fixed-8 fixed-16
      adaptive-conservative adaptive-agreed adaptive-aggressive
      adaptive-sjf adaptive-sjf-nonpreemptive eos-only)

case "$mode" in
  profile) exec bash scripts/run_decode_step_profile.sh ;;
  plan)
    printf 'Offered requests/s: %s\nReplay seeds: %s\n' "$rates" "$seeds"
    printf '%s\n' "${arms[@]}"
    exit 0
    ;;
  stock|benchmark) ;;
  *)
    echo "Usage: bash scripts/run_decode_step_experiment.sh {plan|profile|stock|benchmark}" >&2
    exit 2
    ;;
esac

source scripts/node_env.sh
source .venv/bin/activate
export PYTHONPATH="$PWD/third_party/vllm${PYTHONPATH:+:$PYTHONPATH}"
export PREDBATCH_PROFILE_DECODE_STEPS=0

if [[ "$mode" = stock ]]; then
  arms=(stock)
fi

if pgrep -f '^bash scripts/run_lease_replay\.sh( |$)' >/dev/null; then
  echo "The existing lease sweep is still running on this A100." >&2
  exit 1
fi
if ! nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'NF {used=1} END {exit used}'; then
  echo "Another compute process is using this GPU." >&2
  exit 1
fi

dataset=data/vicuna13b-test-any-turn.jsonl
expected=$(cut -d ' ' -f1 runs/lease-replay-any-turn/dataset.sha256)
printf '%s  %s\n' "$expected" "$dataset" | sha256sum --check -
model=$(cat runs/vicuna-baseline/model-path.txt)
test -d "$model"
predictor="$PWD/models/vicuna-length-predictor/mlp128.safetensors"
out=${OUT:-runs/decode-step-benchmark}
mkdir -p "$out"
out=$(cd "$out" && pwd)
port=8002
base_url="http://127.0.0.1:$port"

read -r -a requested_rates <<< "$rates"
read -r -a requested_seeds <<< "$seeds"
if (("${#requested_rates[@]}" == 0 || "${#requested_seeds[@]}" == 0)); then
  echo "Specify at least one rate and replay seed." >&2
  exit 2
fi
for rate in "${requested_rates[@]}"; do
  [[ "$rate" =~ ^[0-9]+([.][0-9]+)?$ && "$rate" =~ [1-9] ]] || {
    echo "RATES must contain positive requests/s values" >&2
    exit 2
  }
done
for seed in "${requested_seeds[@]}"; do
  [[ "$seed" =~ ^[0-9]+$ ]] || { echo "REPLAY_SEEDS must contain integers" >&2; exit 2; }
done

server_pid=""
stop_server() {
  if [[ -n "$server_pid" ]]; then
    kill -TERM "$server_pid" 2>/dev/null || true
    wait "$server_pid" || true
    server_pid=""
  fi
}
build_dir=""
cleanup() {
  stop_server
  if [[ -n "$build_dir" ]]; then
    rm -f -- "$build_dir/libpredbatch_decode_loop.so"
    rmdir -- "$build_dir"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "$mode" = benchmark ]]; then
  test -r "$predictor"
  build_dir=$(mktemp -d "${TMPDIR:-/tmp}/predbatch-decode-loop.XXXXXX")
  export PREDBATCH_DECODE_LOOP_LIBRARY="$build_dir/libpredbatch_decode_loop.so"
  nvcc -O2 -arch=native -rdc=true --shared -Xcompiler=-fPIC \
    third_party/vllm/vllm/v1/worker/gpu/decode_step_loop.cu \
    -o "$PREDBATCH_DECODE_LOOP_LIBRARY"
  python - <<'PY_CHECK'
from vllm.v1.worker.gpu.decode_step_groups import require_device_early_return

require_device_early_return()
PY_CHECK
fi

valid_result() {
  python - "$@" <<'PY_RESUME'
import json
import sys

path, arm, rate, seed, dataset_hash = sys.argv[1:]
try:
    with open(path) as stream:
        run = json.load(stream)
    valid = (
        run.get("decode_arm") == arm
        and run.get("request_rate") == float(rate)
        and str(run.get("replay_seed")) == seed
        and run.get("workload_sha256") == dataset_hash
        and str(run.get("output_cap")) == "2048"
        and run.get("cache_protocol") == "fresh_server"
        and run.get("completed") == 200
        and run.get("failed") == 0
    )
except (OSError, ValueError, AttributeError):
    valid = False
raise SystemExit(not valid)
PY_RESUME
}

results=()
for rate in "${requested_rates[@]}"; do
  for seed in "${requested_seeds[@]}"; do
    run_dir="$out/rps-$rate/seed-$seed"
    mkdir -p "$run_dir"
    for arm in "${arms[@]}"; do
      result="$run_dir/$arm.json"
      if [[ -e "$result" ]]; then
        if ! valid_result "$result" "$arm" "$rate" "$seed" "$expected"; then
          echo "Existing result is incomplete or mismatched at $result. Choose a fresh OUT directory." >&2
          exit 1
        fi
        echo "=== $arm · $rate requests/s · seed $seed (complete) ==="
        results+=("$result")
        continue
      fi
      args=()
      if [[ "$arm" != stock ]]; then
        config=$(python - "$arm" "$predictor" <<'PY'
import json
import sys

arm, predictor = sys.argv[1:]
if arm.startswith("fixed-"):
    config = {"cap": int(arm.removeprefix("fixed-"))}
elif arm == "eos-only":
    config = {"eos_only": True}
elif arm in ("adaptive-sjf", "adaptive-sjf-nonpreemptive"):
    config = {"thresholds": [3, 5, 16], "replacement": arm.removeprefix("adaptive-")}
else:
    thresholds = {"conservative": [5, 9, 24], "agreed": [3, 5, 16], "aggressive": [3, 4, 8]}
    config = {"thresholds": thresholds[arm.removeprefix("adaptive-")]}
options = {"decode_step_groups": config}
if "thresholds" in config:
    options["length_aware_scheduler"] = {"predictor_checkpoint": predictor}
print(json.dumps(options))
PY
)
        args=(--additional-config "$config")
      fi

      echo "=== $arm · $rate requests/s · seed $seed ==="
      python -m vllm.entrypoints.cli.main serve "$model" \
        --tokenizer-mode slow --served-model-name vicuna-13b \
        --host 127.0.0.1 --port "$port" --dtype float16 --tensor-parallel-size 1 \
        --max-model-len 4096 --gpu-memory-utilization 0.90 --max-num-seqs 16 \
        --max-num-batched-tokens 2048 --enable-chunked-prefill --enable-prefix-caching \
        --scheduling-policy fcfs --generation-config vllm --no-async-scheduling \
        ${args[@]+"${args[@]}"} > "$run_dir/$arm.server.log" 2>&1 &
      server_pid=$!
      deadline=$((SECONDS + 1200))
      until curl -fsS --max-time 2 "$base_url/health" >/dev/null 2>&1; do
        if ! kill -0 "$server_pid" 2>/dev/null || ((SECONDS >= deadline)); then
          tail -30 "$run_dir/$arm.server.log" >&2
          exit 1
        fi
        sleep 5
      done

      python -m vllm.entrypoints.cli.main bench serve --backend vllm \
        --base-url "$base_url" --endpoint /v1/completions --model "$model" \
        --served-model-name vicuna-13b --tokenizer "$model" --tokenizer-mode slow \
        --dataset-name custom --dataset-path "$dataset" --skip-chat-template \
        --custom-output-len 2048 --num-prompts 200 --no-oversample --seed "$seed" \
        --request-rate "$rate" --burstiness 1 --temperature 0 --num-warmups 20 \
        --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
        --metadata "output_cap=2048" "decode_arm=$arm" "replay_seed=$seed" \
        "workload_sha256=$expected" "cache_protocol=fresh_server" \
        --save-result --save-detailed --result-dir "$run_dir" --result-filename "$arm.json" \
        2>&1 | tee "$run_dir/$arm.bench.log"
      stop_server
      if ! valid_result "$result" "$arm" "$rate" "$seed" "$expected"; then
        if [[ -e "$result" ]]; then
          mv -- "$result" "$result.invalid"
        fi
        echo "The replay had missing or failed requests. See $run_dir/$arm.bench.log." >&2
        exit 1
      fi
      grouped_log="$run_dir/$arm.server.log"
      if [[ "$arm" == fixed-1 || "$arm" == adaptive-* ]]; then
        group_pattern='Grouped GPU decode completed'
      elif [[ "$arm" == eos-only ]]; then
        group_pattern='Grouped GPU decode completed (1[7-9]|[2-9][0-9]|[1-9][0-9]{2,}) step'
      else
        group_pattern='Grouped GPU decode completed ([2-9]|1[0-6]) step'
      fi
      if [[ "$arm" != stock ]] && ! grep -Eq "$group_pattern" "$grouped_log"; then
        mv -- "$result" "$result.invalid"
        echo "The grouped CUDA worker did not exercise $arm. See $grouped_log." >&2
        exit 1
      fi
      results+=("$result")
    done
  done
done

python scripts/plot_vllm_results.py "${results[@]}" --decode-tradeoff --output "$out/plots"
