#!/usr/bin/env bash
# Natural-lengths sweep with the lease scheduler and the trained MLP, then
# latency-vs-rate curves against the FCFS baselines in the output folder.
# Use inside tmux:
#   bash serving_tests/run_natural_lease_mlp.sh                # sync lease (LengthAwareScheduler)
#   bash serving_tests/run_natural_lease_mlp.sh async          # async FCFS baseline + async lease
#   bash serving_tests/run_natural_lease_mlp.sh async runs/natural-lengths-pcie
# The optional folder (default runs/natural-lengths) keeps a different GPU's
# results apart. Works without the dataset: it then reuses the prompt
# selection saved under runs/*/workloads/, and downloads the model if needed.

cd "$(dirname "$0")/.."
source scripts/node_env.sh
source .venv/bin/activate

OUT="${2:-runs/natural-lengths}"
if [ "${1:-sync}" = async ]; then
  python serving_tests/natural_lengths.py --tokenizer-mode slow --out "$OUT"                    # FCFS, async
  python serving_tests/natural_lengths.py --tokenizer-mode slow --sched lease-mlp --out "$OUT"  # AsyncLengthAwareScheduler
else
  python serving_tests/natural_lengths.py --sync --tokenizer-mode slow --sched lease-mlp --out "$OUT"
fi
python serving_tests/plot_curves.py "$OUT"
