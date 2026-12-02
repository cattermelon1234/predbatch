#!/usr/bin/env bash
# Closed-batch baseline: N requests all arrive at t=0, max-num-seqs = N, and no
# further traffic arrives. Every request is admitted to the running batch on
# the first scheduler steps (prefill may be chunked across several steps by
# the 2048-token budget). After that the batch only shrinks as requests hit
# EOS/cap. The scheduler never has an admission or ordering choice to make,
# so latency here is model execution plus vLLM's per-iteration scheduling and
# bookkeeping overhead. No queueing is involved.
#
# Server flags match runs/vicuna-baseline (docs/vicuna-vllm.md) except max-num-seqs.
#
# Run from the predbatch repo root on the GPU node:
#   bash scripts/run_closed_batch.sh                 # N=16, cap 512
#   N=8 CAP=1024 bash scripts/run_closed_batch.sh
#   SYNC=1 bash scripts/run_closed_batch.sh          # --no-async-scheduling: puts
#                                                    # CPU scheduling on the critical path
#
# Per-step timing: the fork (third_party/vllm) has the timer built in. For an
# unmodified vLLM (e.g. stock 0.34.0), set STEP_TIMING_HOOK=1 to inject it via
# scripts/step_timing_hook/sitecustomize.py. Writes $OUT/<name>.steps.jsonl and
# summarizes it with scripts/summarize_step_timing.py.
#   TAG=stock034 STEP_TIMING_HOOK=1 PORT=8100 bash scripts/run_closed_batch.sh
#
# Scheduler: SCHED=fcfs (default) or SCHED=lease-mlp, which runs the fork's
# LengthAwareScheduler with the trained MLP length predictor. The lease
# scheduler supports only sync scheduling, so lease-mlp needs SYNC=1:
#   SCHED=lease-mlp SYNC=1 bash scripts/run_closed_batch.sh
# LEASE_ITERS (default 8) and PREDICTOR (MLP checkpoint) tune it.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
N="${N:-16}"
CAP="${CAP:-512}"
SYNC="${SYNC:-0}"
KV_TOKENS="${KV_TOKENS:-14080}"   # "GPU KV cache size" from runs/vicuna-baseline server log (A100-40GB)
BLOCK=16
ALLOW_PREEMPT="${ALLOW_PREEMPT:-0}"
MODEL_DIR="${MODEL_DIR:-$(cat runs/vicuna-baseline/model-path.txt)}"
# The current docs use data/vicuna13b-test-any-turn.jsonl; override DATASET to use it.
DATASET="${DATASET:-data/vicuna13b-test.jsonl}"
OUT="${OUT:-runs/closed-batch}"
PORT="${PORT:-8000}"
TAG="${TAG:-}"
STEP_TIMING_HOOK="${STEP_TIMING_HOOK:-0}"
SCHED="${SCHED:-fcfs}"
LEASE_ITERS="${LEASE_ITERS:-8}"
PREDICTOR="${PREDICTOR:-models/vicuna-length-predictor/mlp128.safetensors}"
[[ "$PREDICTOR" = /* ]] || PREDICTOR="$PROJECT_ROOT/$PREDICTOR"
case "$SCHED" in
  fcfs) sched_suffix="" ;;
  lease-mlp)
    sched_suffix="-lease-mlp"
    [[ "$SYNC" == 1 ]] || { echo "SCHED=lease-mlp needs SYNC=1 (the lease scheduler is sync-only)" >&2; exit 1; }
    [[ -f "$PREDICTOR" ]] || { echo "Missing predictor checkpoint: $PREDICTOR" >&2; exit 1; }
    ;;
  *) echo "unknown SCHED=$SCHED (fcfs or lease-mlp)" >&2; exit 1 ;;
esac
mode=$([[ "$SYNC" == 1 ]] && echo sync || echo async)
name="closed-n${N}-cap${CAP}-${mode}${sched_suffix}${TAG:+-$TAG}"
SUBSET="$OUT/$name.prompts.jsonl"

mkdir -p "$OUT"
sha256sum "$DATASET" > "$OUT/dataset.sha256"
{ git rev-parse HEAD && git status --short -- third_party/vllm; } > "$OUT/$name.repo.txt"
{ uv pip freeze 2>/dev/null || python -m pip freeze; } > "$OUT/$name.environment.txt"
nvidia-smi > "$OUT/$name.nvidia-smi.txt"
# Which vLLM is serving (run outside the repo: predbatch/vllm shadows imports here).
(cd /tmp && command -v vllm && vllm --version && python -c "import vllm; print(vllm.__file__)") \
  > "$OUT/$name.vllm.txt" 2>&1
VLLM_VERSION=$(tail -2 "$OUT/$name.vllm.txt" | head -1)
if [[ "$SCHED" == lease-mlp ]] &&
   ! (cd /tmp && python -c "import vllm.v1.core.sched.length_aware_scheduler") 2>/dev/null; then
  echo "SCHED=lease-mlp needs the fork (third_party/vllm) in the active venv; see $OUT/$name.vllm.txt" >&2
  exit 1
fi

# Use the first N prompts (deterministic). Refuse to run if the worst case
# (every request reaches the cap) could exceed KV capacity. That would cause
# preemption, and then the run would no longer be a single resident batch.
python - "$DATASET" "$SUBSET" "$N" "$CAP" "$KV_TOKENS" "$BLOCK" "$ALLOW_PREEMPT" <<'PY'
import json, math, sys
src, dst, n, cap, kv, block, allow = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:])
rows = [json.loads(l) for l in open(src) if l.strip()][:n]
assert len(rows) == n, f"dataset has only {len(rows)} prompts"
need = sum(math.ceil((r["input_tokens"] + cap) / block) * block for r in rows)
assert all(r["input_tokens"] + cap <= 4096 for r in rows), "prompt + cap exceeds max-model-len"
print(f"{n} prompts, worst-case KV need {need} / {kv} tokens")
if need > kv and not allow:
    sys.exit("worst case exceeds KV capacity (preemption possible); lower N/CAP or set ALLOW_PREEMPT=1")
with open(dst, "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
PY

extra=()
[[ "$SYNC" == 1 ]] && extra+=(--no-async-scheduling)
if [[ "$SCHED" == lease-mlp ]]; then
  extra+=(
    --scheduler-cls vllm.v1.core.sched.length_aware_scheduler.LengthAwareScheduler
    --additional-config "{\"length_aware_scheduler\":{\"lease_iterations\":$LEASE_ITERS,\"predictor_checkpoint\":\"$PREDICTOR\"}}"
  )
fi

# Per-step engine timing (third_party/vllm/vllm/v1/engine/step_timing.py).
STEPS="$OUT/$name.steps.jsonl"
rm -f "$STEPS"
server_pythonpath="${PYTHONPATH:-}"
[[ "$STEP_TIMING_HOOK" == 1 ]] && server_pythonpath="$PROJECT_ROOT/scripts/step_timing_hook${PYTHONPATH:+:$PYTHONPATH}"

echo "=== $name ==="
PYTHONPATH="$server_pythonpath" VLLM_STEP_TIMING_PATH="$PWD/$STEPS" vllm serve "$MODEL_DIR" \
  --served-model-name vicuna-13b \
  --host 127.0.0.1 --port "$PORT" \
  --dtype float16 \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs "$N" \
  --max-num-batched-tokens 2048 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --scheduling-policy fcfs \
  --generation-config vllm \
  ${extra[@]+"${extra[@]}"} \
  > "$OUT/$name.server.log" 2>&1 &
server_pid=$!
trap 'kill $server_pid 2>/dev/null || true' EXIT

until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
  kill -0 "$server_pid" 2>/dev/null || { echo "server died; see $OUT/$name.server.log" >&2; exit 1; }
  sleep 5
done

# request-rate inf + max-concurrency N + num-prompts N: all N are sent at
# once and nothing else is sent while they run. Warmups are cache-salted by
# the client and finish before the measured burst starts.
vllm bench serve \
  --backend vllm \
  --base-url "http://127.0.0.1:$PORT" \
  --endpoint /v1/completions \
  --model "$MODEL_DIR" \
  --served-model-name vicuna-13b \
  --tokenizer "$MODEL_DIR" \
  --dataset-name custom \
  --dataset-path "$SUBSET" \
  --skip-chat-template \
  --custom-output-len "$CAP" \
  --num-prompts "$N" --no-oversample --seed 42 \
  --request-rate inf --max-concurrency "$N" --temperature 0 \
  --num-warmups 20 \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,95,99 \
  --metadata "output_cap=$CAP" "scheduler=closed-batch-${mode}${sched_suffix}" "batch_size=$N" "dataset=$DATASET" "vllm_version=$VLLM_VERSION" cache_protocol=fresh_server \
  --save-result --save-detailed \
  --result-dir "$OUT" --result-filename "$name.json" \
  2>&1 | tee "$OUT/$name.bench.log"

# Check that the batch was never preempted.
preempt=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^vllm:num_preemptions_total/ {s+=$2; n++} END {print n ? s : "unknown"}')
echo "preemptions: $preempt" | tee "$OUT/$name.preemptions.txt"
[[ "$preempt" == 0 ]] || echo "WARNING: preemptions=$preempt; not a verified clean closed batch" >&2

kill "$server_pid"; wait "$server_pid" 2>/dev/null || true
trap - EXIT

python scripts/summarize_step_timing.py "$STEPS" --json "$OUT/$name.steps-summary.json" \
  | tee "$OUT/$name.steps-summary.txt"

python scripts/plot_vllm_results.py "$OUT/$name.json" --output "$OUT/plots/$name"
