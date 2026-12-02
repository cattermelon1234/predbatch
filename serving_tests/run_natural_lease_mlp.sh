#!/usr/bin/env bash
# Natural-lengths sweep with the lease scheduler and the trained MLP, then
# latency-vs-rate curves against the FCFS baseline already in
# runs/natural-lengths. Use inside tmux:
#   bash serving_tests/run_natural_lease_mlp.sh

cd "$(dirname "$0")/.."
source scripts/node_env.sh
source .venv/bin/activate

python serving_tests/natural_lengths.py --sync --tokenizer-mode slow --sched lease-mlp
python serving_tests/plot_curves.py runs/natural-lengths
