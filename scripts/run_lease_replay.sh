#!/usr/bin/env bash
# Replay runs/vicuna-baseline/fcfs-any-turn-r2-s42-cap2048.json under FCFS (sync) and the
# length-aware lease scheduler with oracle accuracies 1.0 / 0.8 / 0.5 and with
# the trained MLP (lease-mlp). Lease runs log predictions vs. served lengths.
#
# Run on the GPU node, with third_party/vllm installed in the active env:
#   bash scripts/run_lease_replay.sh            # all configs
#   bash scripts/run_lease_replay.sh lease-80   # just one
#   bash scripts/run_lease_replay.sh fcfs-sync lease-mlp lease-80
#   bash scripts/run_lease_replay.sh lease-mlp-aging lease-mlp-early lease-mlp-aging-early
#   bash scripts/run_lease_replay.sh lease-mlp-shuffled
# PREDICTOR overrides the MLP checkpoint used by lease-mlp.
# Override VLLM_FORK to use a separate checkout during migration.
# Bootstrap a reference with fcfs-sync, then set BASELINE to its saved JSON.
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
export PYTHONPATH="$VLLM_FORK${PYTHONPATH:+:$PYTHONPATH}"
DATASET="${DATASET:-$PROJECT_ROOT/data/vicuna13b-test-any-turn.jsonl}"
OUT="${OUT:-$PROJECT_ROOT/runs/lease-replay-any-turn}"
if [[ -z "${BASELINE:-}" ]]; then
  BASELINE="$PROJECT_ROOT/runs/vicuna-baseline/fcfs-any-turn-r2-s42-cap2048.json"
  [[ -f "$BASELINE" ]] || BASELINE="$OUT/fcfs-sync.json"
fi
[[ "$DATASET" = /* ]] || DATASET="$PROJECT_ROOT/$DATASET"
[[ "$BASELINE" = /* ]] || BASELINE="$PROJECT_ROOT/$BASELINE"
[[ "$OUT" = /* ]] || OUT="$PROJECT_ROOT/$OUT"
CAP=2048
LEASE_ITERS="${LEASE_ITERS:-8}"
ORACLE_SEED="${ORACLE_SEED:-6800}"
ORACLE_FILE="$OUT/oracle-lengths.json"
PREDICTOR="${PREDICTOR:-$PROJECT_ROOT/models/vicuna-length-predictor/mlp128.safetensors}"
[[ "$PREDICTOR" = /* ]] || PREDICTOR="$PROJECT_ROOT/$PREDICTOR"
PORT=8000
SHUFFLE_REFERENCE="$PROJECT_ROOT/runs/lease-replay-any-turn"
SHUFFLE_FILE="$OUT/shuffled-predictions.json"

if (($#)); then CONFIGS=("$@"); else CONFIGS=(fcfs-sync lease-100 lease-80 lease-50); fi
for name in "${CONFIGS[@]}"; do
  case "$name" in
    fcfs-sync|lease-100|lease-80|lease-50) ;;
    lease-fcfs-2|lease-fcfs-4|lease-fcfs-8|lease-fcfs-16|lease-fcfs-32) ;;
    lease-mlp|lease-mlp-shuffled|lease-mlp-aging|lease-mlp-early|lease-mlp-aging-early|lease-sjf-whole|lease-adaptive-*)
      [[ -f "$PREDICTOR" ]] || { echo "Missing predictor checkpoint: $PREDICTOR" >&2; exit 1; } ;;
    *) echo "unknown config $name" >&2; exit 1 ;;
  esac
done

python - "$DATASET" "$CAP" <<'PY'
import json
import sys
from pathlib import Path

from scripts.export_vicuna_lmsys import SOURCE_FILTER, file_sha256

dataset = Path(sys.argv[1])
cap = int(sys.argv[2])
metadata = Path(str(dataset) + ".meta.json")
missing = [str(path) for path in (dataset, metadata) if not path.is_file()]
if missing:
    raise SystemExit(
        "Missing benchmark input: " + ", ".join(missing)
        + "\nExport the workload and metadata together using docs/vicuna-vllm.md."
        + "\nSet DATASET=/path/to/workload.jsonl if they already exist elsewhere."
    )
meta = json.loads(metadata.read_text())
if (meta.get("source_filter") != SOURCE_FILTER or meta.get("turn_selection") != "any_answered_user_turn"
    or meta.get("benchmark_split") != "test" or meta.get("output_budget", 0) < cap
    or meta.get("prompts_sha256") != file_sha256(dataset)):
    raise SystemExit("Export the English any-turn test workload from docs/vicuna-vllm.md")
PY

if [[ -z "${MODEL_DIR:-}" ]]; then
  if [[ ! -s runs/vicuna-baseline/model-path.txt ]]; then
    echo "Missing runs/vicuna-baseline/model-path.txt. Download the pinned model using docs/vicuna-vllm.md, or set MODEL_DIR to its snapshot directory." >&2
    exit 1
  fi
  MODEL_DIR="$(cat runs/vicuna-baseline/model-path.txt)"
fi

python - <<'PY'
from pathlib import Path
import os
import vllm

source = getattr(vllm, "__file__", None)
expected = Path(os.environ["PYTHONPATH"].split(os.pathsep)[0]) / "vllm" / "__init__.py"
if source is None or Path(source).resolve() != expected.resolve():
    raise SystemExit(f"vLLM did not load from the selected source: {source}")
PY

mkdir -p "$OUT"
sha256sum "$DATASET" > "$OUT/dataset.sha256"
(cd "$VLLM_FORK" && git rev-parse HEAD && git status --short) > "$OUT/vllm-fork.txt"
{ uv pip freeze 2>/dev/null || python -m pip freeze; } > "$OUT/environment.txt"
nvidia-smi > "$OUT/nvidia-smi.txt"

for name in "${CONFIGS[@]}"; do
  if [[ "${REPLAY_RESUME:-0}" = 1 && -f "$OUT/$name.json" ]] &&
     python - "$OUT/$name.json" "$name" <<'PY_RESUME'
import json
import sys
from pathlib import Path

try:
    with open(sys.argv[1]) as file:
        result = json.load(file)
    complete = (
        result["scheduler"] == sys.argv[2] and result["completed"] == 200
        and result.get("failed", 0) == 0 and result["duration"] > 0
        and result["request_rate"] == 2.0 and int(result["output_cap"]) == 2048
    )
    if complete and sys.argv[2] == "lease-mlp-shuffled":
        audit = json.loads(Path(sys.argv[1]).with_suffix(".shuffle-audit.json").read_text())
        complete = audit.get("requests_with_verified_assignment") == 200 and audit.get("shuffle_seed") == 6800
except (OSError, ValueError, KeyError, TypeError):
    complete = False
sys.exit(not complete)
PY_RESUME
  then
    echo "=== $name (completed result) ==="
    continue
  fi

  acc=""
  starvation_interval_ms=0
  early_token_bonus=0
  case_lease_iters="$LEASE_ITERS"
  case "$name" in
    lease-100) acc=1.0 ;;
    lease-80) acc=0.8 ;;
    lease-50) acc=0.5 ;;
    lease-mlp-aging) starvation_interval_ms=10 ;;
    lease-mlp-early) early_token_bonus=1000000 ;;
    lease-mlp-aging-early) starvation_interval_ms=10; early_token_bonus=1000000 ;;
  esac
  extra=()
  case_metadata=()
  prediction_log="$OUT/$name.predictions.jsonl"
  rm -f "$prediction_log"
  if [[ -n "$acc" ]]; then
    python - "$DATASET" "$BASELINE" "$ORACLE_FILE" <<'PY'
import json
import sys
from pathlib import Path

from scripts.export_vicuna_lmsys import file_sha256

dataset, baseline, oracle = map(Path, sys.argv[1:4])
if not baseline.is_file():
    raise SystemExit(
        f"Missing FCFS reference: {baseline}\n"
        "Run scripts/run_lease_replay.sh fcfs-sync first, then set "
        "BASELINE to its saved fcfs-sync.json for the lease replay."
    )
if oracle.exists():
    saved = json.loads(oracle.read_text())
    if (saved["dataset_sha256"] != file_sha256(dataset)
        or saved["baseline_sha256"] != file_sha256(baseline)):
        raise SystemExit(f"Move the stale oracle lookup aside before replaying: {oracle}")
PY
    if [[ ! -f "$ORACLE_FILE" ]]; then
      (cd "$VLLM_FORK" && python -m examples.length_aware.oracle_replay prepare \
        --dataset "$DATASET" --baseline "$BASELINE" \
        --client-seed 42 --output-cap "$CAP" --output "$ORACLE_FILE")
    fi
    extra=(
      --scheduler-cls vllm.v1.core.sched.length_aware_scheduler.LengthAwareScheduler
      --additional-config "{\"length_aware_scheduler\":{\"lease_iterations\":$LEASE_ITERS,\"oracle_accuracy\":$acc,\"oracle_seed\":$ORACLE_SEED,\"oracle_length_file\":\"$ORACLE_FILE\",\"prediction_log_file\":\"$prediction_log\"}}"
    )
  elif [[ "$name" = lease-fcfs-* || "$name" = lease-sjf-whole || "$name" = lease-adaptive-* ]]; then
    case_lease_iters=0
    if [[ "$name" = lease-fcfs-* ]]; then case_lease_iters="${name##*-}"; fi
    case_config=$(python scripts/lease_sweep.py "$name" "$PREDICTOR" "$prediction_log")
    extra=(
      --scheduler-cls vllm.v1.core.sched.lease_sweep_scheduler.LeaseSweepScheduler
      --additional-config "$case_config"
    )
  elif [[ "$name" = lease-mlp-shuffled ]]; then
    if [[ "$LEASE_ITERS" != 8 ]]; then
      echo "The shuffled control requires the original eight-step lease." >&2
      exit 1
    fi
    python -m scripts.shuffle_lease_predictions prepare "$DATASET" \
      "$SHUFFLE_REFERENCE/lease-mlp.json" "$SHUFFLE_REFERENCE/lease-mlp.predictions.jsonl" "$SHUFFLE_FILE"
    extra=(
      --scheduler-cls vllm.v1.core.sched.length_aware_scheduler.LengthAwareScheduler
      --additional-config "{\"length_aware_scheduler\":{\"lease_iterations\":8,\"predictor_checkpoint\":\"$PREDICTOR\",\"prediction_log_file\":\"$prediction_log\",\"shuffled_length_file\":\"$SHUFFLE_FILE\"}}"
    )
    case_metadata=("shuffle_seed=6800")
  elif [[ "$name" = lease-mlp* ]]; then
    extra=(
      --scheduler-cls vllm.v1.core.sched.length_aware_scheduler.LengthAwareScheduler
      --additional-config "{\"length_aware_scheduler\":{\"lease_iterations\":$LEASE_ITERS,\"predictor_checkpoint\":\"$PREDICTOR\",\"starvation_interval_ms\":$starvation_interval_ms,\"early_token_bonus\":$early_token_bonus,\"prediction_log_file\":\"$prediction_log\"}}"
    )
  fi

  echo "=== $name ==="
  python -m vllm.entrypoints.cli.main serve "$MODEL_DIR" \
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

  python -m vllm.entrypoints.cli.main bench serve \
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
      "lease_iterations=$case_lease_iters" "starvation_interval_ms=$starvation_interval_ms" \
      "early_token_bonus=$early_token_bonus" ${case_metadata[@]+"${case_metadata[@]}"} \
    --save-result --save-detailed \
    --result-dir "$OUT" --result-filename "$name.json" \
    2>&1 | tee "$OUT/$name.bench.log"

  kill "$server_pid"; wait "$server_pid" 2>/dev/null || true
  trap - EXIT

  if [[ -n "$acc" ]]; then
    (cd "$VLLM_FORK" && python -m examples.length_aware.oracle_replay report \
      --oracle-file "$ORACLE_FILE" --result "$OUT/$name.json" \
      --oracle-accuracy "$acc" --oracle-seed "$ORACLE_SEED") | tee "$OUT/$name.audit.json"
  fi
  if [[ "$name" = lease-mlp-shuffled ]]; then
    python -m scripts.shuffle_lease_predictions audit \
      "$SHUFFLE_FILE" "$OUT/$name.json" "$prediction_log" | tee "$OUT/$name.shuffle-audit.json"
  fi
  if [[ -s "$prediction_log" ]]; then
    python scripts/prediction_report.py "$prediction_log" --result "$OUT/$name.json" \
      | tee "$OUT/$name.prediction-report.json"
  fi
done

runs=(); labels=(); sweep_cases=(); plot_flags=()
if [[ -f "$BASELINE" ]]; then runs+=("$BASELINE"); labels+=(fcfs-reference); fi
if [[ -f "$OUT/lease-mlp-shuffled.json" && "$OUT" != "$SHUFFLE_REFERENCE" &&
      -f "$SHUFFLE_REFERENCE/lease-mlp.json" && ! -f "$OUT/lease-mlp.json" ]]; then
  runs+=("$SHUFFLE_REFERENCE/lease-mlp.json"); labels+=(lease-mlp)
fi
while IFS= read -r arm; do sweep_cases+=("$arm"); done < <(python scripts/lease_sweep.py)
for name in fcfs-sync lease-mlp lease-mlp-shuffled lease-mlp-aging lease-mlp-early lease-mlp-aging-early lease-100 lease-80 lease-50 "${sweep_cases[@]}"; do
  [[ "$OUT/$name.json" = "$BASELINE" ]] && continue
  [[ -f "$OUT/$name.json" ]] && runs+=("$OUT/$name.json") && labels+=("$name")
done
if [[ "${REPLAY_SUMMARY_ONLY:-0}" = 1 ]]; then plot_flags+=(--summary-only); fi
python scripts/plot_vllm_results.py "${runs[@]}" --labels "${labels[@]}" --output "$OUT/plots" ${plot_flags[@]+"${plot_flags[@]}"}
