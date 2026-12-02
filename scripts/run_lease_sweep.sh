#!/usr/bin/env bash
# Replay the 42 new arms. Reuse exact-workload controls from the existing A100 run.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/node_env.sh
source .venv/bin/activate

export DATASET="${DATASET:-data/vicuna13b-test-any-turn.jsonl}"
export OUT="${OUT:-runs/lease-policy-sweep}"
export BASELINE="$OUT/fcfs-sync.json"
reference=runs/lease-priority-variants
recorded=runs/lease-replay-any-turn/dataset.sha256
export LEASE_ITERS=8
expected=$(cut -d ' ' -f1 "$recorded")
printf '%s  %s\n' "$expected" "$DATASET" | sha256sum --check -
mkdir -p "$OUT"

if [[ -f "$OUT/dataset.sha256" && "$(cut -d ' ' -f1 "$OUT/dataset.sha256")" != "$expected" ]]; then
  echo "Existing sweep used a different dataset. Choose a new OUT directory." >&2
  exit 1
fi

arms=()
if (($#)); then
  arms=("$@")
else
  while IFS= read -r arm; do arms+=("$arm"); done < <(python scripts/lease_sweep.py)
  [[ "${#arms[@]}" -eq 42 ]]
fi

# Check controls and current GPU before using results from another invocation.
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
if [[ -n "$gpu_name" && -f "$reference/dataset.sha256" &&
      "$(cut -d ' ' -f1 "$reference/dataset.sha256")" = "$expected" &&
      -f "$reference/nvidia-smi.txt" ]] &&
   grep -Fq "$gpu_name" "$reference/nvidia-smi.txt"; then
  for arm in fcfs-sync lease-mlp; do
    if [[ -f "$reference/$arm.json" && ! -e "$OUT/$arm.json" ]]; then
      cp "$reference/$arm.json" "$OUT/$arm.json"
      printf '%s\t%s\n' "$arm" "$reference/$arm.json" >> "$OUT/reused-controls.tsv"
    fi
  done
fi

export REPLAY_RESUME=1 REPLAY_SUMMARY_ONLY=1
exec bash scripts/run_lease_replay.sh fcfs-sync lease-mlp "${arms[@]}"
