#!/usr/bin/env bash
# Replay runs/vicuna-baseline/fcfs-any-turn-r2-s42-cap2048.json under FCFS (sync) and the
# length-aware lease scheduler with oracle accuracies 1.0 / 0.8 / 0.5.
#
# Run on the GPU node, with third_party/vllm installed in the active env:
#   bash scripts/run_lease_replay.sh            # all configs
#   bash scripts/run_lease_replay.sh lease-80   # just one
# Override VLLM_FORK to use a separate checkout during migration.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
VLLM_FORK="${VLLM_FORK:-$PROJECT_ROOT/third_party/vllm}"
if [[ ! -f "$VLLM_FORK/examples/length_aware/oracle_replay.py" ||
      ! -f "$VLLM_FORK/vllm/v1/core/sched/length_aware_scheduler.py" ]]; then
  echo "Missing length-aware vLLM source at $VLLM_FORK." >&2
  echo "Import it using docs/repository-layout.md, or set VLLM_FORK to your checkout." >&2
  exit 1
fi
VLLM_FORK="$(cd -- "$VLLM_FORK" && pwd)"
MODEL_DIR="${MODEL_DIR:-$(cat runs/vicuna-baseline/model-path.txt)}"
DATASET=data/vicuna13b-test-any-turn.jsonl
BASELINE=runs/vicuna-baseline/fcfs-any-turn-r2-s42-cap2048.json
OUT=runs/lease-replay-any-turn
CAP=2048
LEASE_ITERS="${LEASE_ITERS:-8}"
ORACLE_SEED="${ORACLE_SEED:-6800}"
ORACLE_FILE="$PROJECT_ROOT/$OUT/oracle-lengths.json"
PORT=8000

python - "$DATASET" "$BASELINE" "$ORACLE_FILE" "$CAP" <<'PY'
import json
import sys
from pathlib import Path

from scripts.export_vicuna_lmsys import SOURCE_FILTER, file_sha256

dataset, baseline, oracle = map(Path, sys.argv[1:4])
cap = int(sys.argv[4])
meta = json.loads(dataset.with_suffix(".jsonl.meta.json").read_text())
if (meta.get("source_filter") != SOURCE_FILTER or meta.get("turn_selection") != "any_answered_user_turn"
    or meta.get("benchmark_split") != "test" or meta.get("output_budget", 0) < cap
    or meta.get("prompts_sha256") != file_sha256(dataset)):
    raise SystemExit("Export the English any-turn test workload from docs/vicuna-vllm.md")
if oracle.exists():
    saved = json.loads(oracle.read_text())
    if saved["dataset_sha256"] != meta["prompts_sha256"] or saved["baseline_sha256"] != file_sha256(baseline):
        raise SystemExit(f"Move the stale oracle lookup aside before replaying: {oracle}")
PY

mkdir -p "$OUT"
sha256sum "$DATASET" > "$OUT/dataset.sha256"
(cd "$VLLM_FORK" && git rev-parse HEAD && git status --short) > "$OUT/vllm-fork.txt"
{ uv pip freeze 2>/dev/null || python -m pip freeze; } > "$OUT/environment.txt"
nvidia-smi > "$OUT/nvidia-smi.txt"

if [[ ! -f "$ORACLE_FILE" ]]; then
  (cd "$VLLM_FORK" && python -m examples.length_aware.oracle_replay prepare \
    --dataset "$PROJECT_ROOT/$DATASET" --baseline "$PROJECT_ROOT/$BASELINE" \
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
    --tokenizer-mode slow \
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
    --tokenizer-mode slow \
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
      --oracle-file "$ORACLE_FILE" --result "$PROJECT_ROOT/$OUT/$name.json" \
      --oracle-accuracy "$acc" --oracle-seed "$ORACLE_SEED") | tee "$OUT/$name.audit.json"
  fi
done

runs=("$BASELINE"); labels=(fcfs-reference)
for name in fcfs-sync lease-100 lease-80 lease-50; do
  [[ -f "$OUT/$name.json" ]] && runs+=("$OUT/$name.json") && labels+=("$name")
done
python scripts/plot_vllm_results.py "${runs[@]}" --labels "${labels[@]}" --output "$OUT/plots"
