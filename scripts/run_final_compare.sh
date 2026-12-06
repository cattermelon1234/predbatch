#!/usr/bin/env bash
# Longer, repeated comparison of the final scheduler against the original ones.
#
#   bash scripts/run_final_compare.sh                      # 500 prompts x seeds 42..46
#   SEEDS="42 43" NUM_PROMPTS=300 bash scripts/run_final_compare.sh
#
# Arms, each run once per seed on that seed's prompt sample and arrival times:
#   fcfs-sync                 stock vLLM FCFS, synchronous (the original baseline)
#   fcfs-async                stock vLLM FCFS with async scheduling (vLLM's default)
#   lease-mlp                 original lease scheduler: sync, last-layer head, no cutoff
#   lease-mlp-cutoff-async    async + 80% cutoff with the last-layer head
#   layer20/lease-mlp-cutoff-async   the same with the layer-20 head (the final scheduler)
#   layer20/lease-mlp-refresh-cutoff-async            + overrun refresh, growth 1.5
#   layer20-growth1.25/lease-mlp-refresh-cutoff-async + overrun refresh, growth 1.25
# The middle lease arm separates the effect of the head from the scheduler changes.
# Growth 1.25 (= 1 / cutoff) only fixes the priority of overrunning requests; 1.5 also
# lets lease expiry preempt them again for part of each refreshed estimate.
#
# Seeds run in turn, so stopping early still leaves complete seeds. Rerunning skips
# finished arms. Results go to $BASE/seed<N>/; the cross-seed summary to
# $BASE/summary.txt. Run inside tmux: about 6 minutes per arm at 200 prompts.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export NUM_PROMPTS="${NUM_PROMPTS:-500}"
export REQUEST_RATE="${REQUEST_RATE:-2}"
export REPLAY_RESUME=1 REPLAY_SUMMARY_ONLY=1
read -r -a SEEDS <<< "${SEEDS:-42 43 44 45 46}"
BASE="${BASE:-runs/final-compare-n$NUM_PROMPTS}"
LAYER20="${LAYER20_PREDICTOR:-models/vicuna-length-predictor/layer20-mlp128.safetensors}"
[[ "$LAYER20" = /* ]] || LAYER20="$PROJECT_ROOT/$LAYER20"
[[ -f "$LAYER20" ]] || {
  echo "Missing layer-20 head: $LAYER20 (set LAYER20_PREDICTOR)" >&2
  exit 1
}
unset PREDICTOR  # the default last-layer head, except for the layer-20 arm

echo "Seeds: ${SEEDS[*]}; $NUM_PROMPTS prompts at $REQUEST_RATE req/s -> $BASE"
for seed in "${SEEDS[@]}"; do
  dir="$BASE/seed$seed"
  SEED="$seed" OUT="$dir" BASELINE="$dir/fcfs-sync.json" \
    bash scripts/run_lease_replay.sh fcfs-sync fcfs-async lease-mlp lease-mlp-cutoff-async
  SEED="$seed" OUT="$dir/layer20" BASELINE="$dir/fcfs-sync.json" PREDICTOR="$LAYER20" \
    OVERRUN_GROWTH=1.5 \
    bash scripts/run_lease_replay.sh lease-mlp-cutoff-async lease-mlp-refresh-cutoff-async
  SEED="$seed" OUT="$dir/layer20-growth1.25" BASELINE="$dir/fcfs-sync.json" \
    PREDICTOR="$LAYER20" OVERRUN_GROWTH=1.25 \
    bash scripts/run_lease_replay.sh lease-mlp-refresh-cutoff-async
  python scripts/aggregate_replays.py "$BASE" | tee "$BASE/summary.txt"
done
