#!/usr/bin/env bash
# Profile host and GPU activity on warmed synchronous FCFS vLLM.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/node_env.sh
source .venv/bin/activate
export PYTHONPATH="$PWD/third_party/vllm${PYTHONPATH:+:$PYTHONPATH}"

if [[ "${1:-}" = "--help" ]]; then
  echo "Usage: bash scripts/run_decode_step_profile.sh"
  echo "Optional environment variables: OUT, NSYS_BIN, PROFILE_RATES, PROFILE_PROMPTS"
  exit 0
fi
if pgrep -f '^bash scripts/run_lease_replay\.sh( |$)' >/dev/null; then
  echo "A lease replay is still using the A100. Run this after it finishes." >&2
  exit 1
fi

nsys=${NSYS_BIN:-$(command -v nsys || true)}
nsys=${nsys:-$HOME/.local/opt/predbatch-nsight/nsys}
if [[ ! -x "$nsys" ]]; then
  echo "Nsight Systems CLI is required. Set NSYS_BIN to its nsys executable." >&2
  exit 1
fi
dataset=data/vicuna13b-test-any-turn.jsonl
expected=$(cut -d ' ' -f1 runs/lease-replay-any-turn/dataset.sha256)
printf '%s  %s\n' "$expected" "$dataset" | sha256sum --check -
model=$(cat runs/vicuna-baseline/model-path.txt)
test -d "$model"
out=${OUT:-runs/decode-step-profile-$(date -u +%Y%m%dT%H%M%SZ)}
if [[ -e "$out/server.log" ]]; then
  echo "Choose a fresh OUT directory for a profiling run." >&2
  exit 1
fi
mkdir -p "$out"
out=$(cd "$out" && pwd)
port=8001
base_url="http://127.0.0.1:$port"
read -r -a rates <<< "${PROFILE_RATES:-0.5 2 6}"
prompts=${PROFILE_PROMPTS:-24}
printf '%s\n' "${rates[@]}" > "$out/request-rates.txt"
printf '%s  %s\n' "$expected" "$dataset" > "$out/dataset.sha256"
"$nsys" --version > "$out/nsys-version.txt"
nvidia-smi > "$out/nvidia-smi.txt"

PREDBATCH_PROFILE_DECODE_STEPS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  "$nsys" profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  --trace-fork-before-exec=true --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=repeat \
  --output "$out/trace" \
  bash -c 'printf "%s\n" "$$" > "$1"; shift; exec "$@"' profile "$out/server.pid" \
  python -m vllm.entrypoints.cli.main serve "$model" \
  --tokenizer-mode slow --served-model-name vicuna-13b \
  --host 127.0.0.1 --port "$port" --dtype float16 --tensor-parallel-size 1 \
  --max-model-len 4096 --gpu-memory-utilization 0.90 --max-num-seqs 16 \
  --max-num-batched-tokens 2048 --enable-chunked-prefill --enable-prefix-caching \
  --scheduling-policy fcfs --generation-config vllm --no-async-scheduling \
  --profiler-config.profiler cuda > "$out/server.log" 2>&1 &
profile_pid=$!

stop_server() {
  if [[ -s "$out/server.pid" ]]; then
    kill -TERM "$(cat "$out/server.pid")" 2>/dev/null || true
  else
    kill -TERM "$profile_pid" 2>/dev/null || true
  fi
  wait "$profile_pid" || true
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Waiting for warmed vLLM startup. Log at $out/server.log"
deadline=$((SECONDS + 1200))
until curl -fsS --max-time 2 "$base_url/health" >/dev/null 2>&1; do
  if ! kill -0 "$profile_pid" 2>/dev/null || ((SECONDS >= deadline)); then
    tail -30 "$out/server.log" >&2
    exit 1
  fi
  sleep 5
done

for rate in "${rates[@]}"; do
  echo "=== Capturing $rate requests/s ==="
  python -m vllm.entrypoints.cli.main bench serve --backend vllm \
    --base-url "$base_url" --endpoint /v1/completions --model "$model" \
    --served-model-name vicuna-13b --tokenizer "$model" --tokenizer-mode slow \
    --dataset-name custom --dataset-path "$dataset" --skip-chat-template \
    --custom-output-len 2048 --num-prompts "$prompts" --no-oversample --seed 42 \
    --request-rate "$rate" --burstiness 1 --temperature 0 --num-warmups 8 --profile \
    --save-result --save-detailed --result-dir "$out" --result-filename "rps-$rate.json" \
    2>&1 | tee "$out/rps-$rate.log"
done

stop_server
trap - EXIT INT TERM
shopt -s nullglob
traces=("$out"/*.nsys-rep)
if (("${#traces[@]}" != "${#rates[@]}")); then
  echo "Expected one Nsight report per rate. Check $out/server.log." >&2
  exit 1
fi
for trace in "${traces[@]}"; do
  "$nsys" export --type sqlite --output "${trace%.nsys-rep}.sqlite" "$trace"
done
python scripts/summarize_decode_step_profile.py "$out"
echo "Profiler artifacts saved to $out"
