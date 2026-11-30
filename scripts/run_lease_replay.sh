#!/usr/bin/env bash
# Replay runs/vicuna-baseline/fcfs-r2-s42-cap2048.json under FCFS (sync) and the
# length-aware lease scheduler with oracle accuracies 1.0 / 0.8 / 0.5.
#
# Run from the length_aware_scheduling repo root on the GPU node, with the vLLM
# fork installed in the active env:
#   VLLM_FORK=~/vllm bash scripts/run_lease_replay.sh            # all configs
#   VLLM_FORK=~/vllm bash scripts/run_lease_replay.sh lease-80   # just one
set -euo pipefail

VLLM_FORK="${VLLM_FORK:?set VLLM_FORK to the vllm fork checkout}"
MODEL_DIR="${MODEL_DIR:-$(cat runs/vicuna-baseline/model-path.txt)}"
DATASET=data/vicuna13b-test.jsonl
BASELINE=runs/vicuna-baseline/fcfs-r2-s42-cap2048.json
OUT=runs/lease-replay
CAP=2048
LEASE_ITERS="${LEASE_ITERS:-8}"
ORACLE_SEED="${ORACLE_SEED:-6800}"
ORACLE_FILE="$(pwd)/$OUT/oracle-lengths.json"
PORT=8000

mkdir -p "$OUT"
sha256sum "$DATASET" > "$OUT/dataset.sha256"
(cd "$VLLM_FORK" && git rev-parse HEAD && git status --short) > "$OUT/vllm-fork.txt"
{ uv pip freeze 2>/dev/null || python -m pip freeze; } > "$OUT/environment.txt"
nvidia-smi > "$OUT/nvidia-smi.txt"

if [[ ! -f "$ORACLE_FILE" ]]; then
  (cd "$VLLM_FORK" && python -m examples.length_aware.oracle_replay prepare \
    --dataset "$OLDPWD/$DATASET" --baseline "$OLDPWD/$BASELINE" \
    --client-seed 42 --output-cap "$CAP" --output "$ORACLE_FILE")
fi

if (($#)); then CONFIGS=("$@"); else CONFIGS=(fcfs-sync lease-100 lease-80 lease-50); fi

for name in "${CONFIGS[@]}"; do
  case "$name" in
    fcfs-sync) acc="" ;;
    lease-100) acc=1.0 ;;
    lease-80) acc=0.8 ;;
    lease-50) acc=0.5 ;;
    *) echo "unknown config $name" >&2; exit 1 ;;
  esac
  extra=()
  if [[ -n "$acc" ]]; then
    extra=(
      --scheduler-cls vllm.v1.core.sched.length_aware_scheduler.LengthAwareScheduler
      --additional-config "{\"length_aware_scheduler\":{\"lease_iterations\":$LEASE_ITERS,\"oracle_accuracy\":$acc,\"oracle_seed\":$ORACLE_SEED,\"oracle_length_file\":\"$ORACLE_FILE\"}}"
    )
  fi

  echo "=== $name ==="
  vllm serve "$MODEL_DIR" \
    --served-model-name vicuna-13b \
    --host 127.0.0.1 --port "$PORT" \
    --dtype float16 \
    --tensor-parallel-size 1 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs 16 \
    --max-num-batched-tokens 2048 \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    --scheduling-policy fcfs \
    --generation-config vllm \
    --no-async-scheduling \
    ${extra[@]+"${extra[@]}"} \
    > "$OUT/$name.server.log" 2>&1 &
  server_pid=$!
  trap 'kill $server_pid 2>/dev/null || true' EXIT

  until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
    kill -0 "$server_pid" 2>/dev/null || { echo "server died; see $OUT/$name.server.log" >&2; exit 1; }
    sleep 5
  done

  vllm bench serve \
    --backend vllm \
    --base-url "http://127.0.0.1:$PORT" \
    --endpoint /v1/completions \
    --model "$MODEL_DIR" \
    --served-model-name vicuna-13b \
    --tokenizer "$MODEL_DIR" \
    --dataset-name custom \
    --dataset-path "$DATASET" \
    --skip-chat-template \
    --custom-output-len "$CAP" \
    --num-prompts 200 --no-oversample --seed 42 \
    --request-rate 2 --burstiness 1 --temperature 0 \
    --num-warmups 20 \
    --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,95,99 \
    --metadata "output_cap=$CAP" "scheduler=$name" cache_protocol=fresh_server \
    --save-result --save-detailed \
    --result-dir "$OUT" --result-filename "$name.json" \
    2>&1 | tee "$OUT/$name.bench.log"

  kill "$server_pid"; wait "$server_pid" 2>/dev/null || true
  trap - EXIT

  if [[ -n "$acc" ]]; then
    (cd "$VLLM_FORK" && python -m examples.length_aware.oracle_replay report \
      --oracle-file "$ORACLE_FILE" --result "$OLDPWD/$OUT/$name.json" \
      --oracle-accuracy "$acc" --oracle-seed "$ORACLE_SEED") | tee "$OUT/$name.audit.json"
  fi
done

runs=("$BASELINE"); labels=(fcfs-0.34)
for name in fcfs-sync lease-100 lease-80 lease-50; do
  [[ -f "$OUT/$name.json" ]] && runs+=("$OUT/$name.json") && labels+=("$name")
done
python scripts/plot_vllm_results.py "${runs[@]}" --labels "${labels[@]}" --output "$OUT/plots"
