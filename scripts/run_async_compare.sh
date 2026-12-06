#!/usr/bin/env bash
# Quick comparison of sync vs async scheduling, with and without the length predictor.
#
#   bash scripts/run_async_compare.sh                       # 50 prompts, about 10 minutes
#   NUM_PROMPTS=200 bash scripts/run_async_compare.sh       # matches the full lease replay
#   PREDICTOR=path/to/other-head.safetensors OUT=runs/async-compare-other \
#     bash scripts/run_async_compare.sh lease-mlp lease-mlp-async
#
# PREDICTOR swaps the head for every lease arm. A layer-20 head (contract 2,
# hidden_layer=20) works too; the server reads block-20 states automatically:
#   PREDICTOR=runs/vicuna-heads-layer20/mlp.safetensors \
#     OUT=runs/async-compare-n200-layer20 NUM_PROMPTS=200 \
#     bash scripts/run_async_compare.sh fcfs-async lease-mlp-cutoff-async
#
# Arms default to fcfs-sync, fcfs-async, lease-mlp and lease-mlp-async. Every arm uses
# run_lease_replay.sh's server settings, workload, seed and 2 requests/s, so results
# compare directly with runs that used the same NUM_PROMPTS. Rerunning skips arms that
# already completed in OUT; delete a result JSON to repeat that arm.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export NUM_PROMPTS="${NUM_PROMPTS:-50}"
export REQUEST_RATE="${REQUEST_RATE:-2}"
export OUT="${OUT:-runs/async-compare-n$NUM_PROMPTS}"
export REPLAY_RESUME=1 REPLAY_SUMMARY_ONLY=1
# Plot against this run's own FCFS reference, not the 200-prompt baseline.
export BASELINE="${BASELINE:-$OUT/fcfs-sync.json}"
if (($#)); then ARMS=("$@"); else ARMS=(fcfs-sync fcfs-async lease-mlp lease-mlp-async); fi

echo "Arms: ${ARMS[*]}"
echo "Prompts: $NUM_PROMPTS at $REQUEST_RATE req/s -> $OUT"
bash scripts/run_lease_replay.sh "${ARMS[@]}"

results=()
for arm in "${ARMS[@]}"; do
  [[ -f "$OUT/$arm.json" ]] && results+=("$OUT/$arm.json")
done
echo
python scripts/summarize_replays.py "${results[@]}" | tee "$OUT/compare.txt"
