#!/usr/bin/env bash
# Natural-lengths sweep with the lease scheduler and the trained MLP, then
# latency-vs-rate curves against the FCFS baselines in runs/natural-lengths.
# Use inside tmux:
#   bash serving_tests/run_natural_lease_mlp.sh          # sync lease (LengthAwareScheduler)
#   bash serving_tests/run_natural_lease_mlp.sh async    # async FCFS baseline + async lease

cd "$(dirname "$0")/.."
source scripts/node_env.sh
source .venv/bin/activate

if [ "${1:-sync}" = async ]; then
  python serving_tests/natural_lengths.py --tokenizer-mode slow                    # FCFS, async
  python serving_tests/natural_lengths.py --tokenizer-mode slow --sched lease-mlp  # AsyncLengthAwareScheduler
else
  python serving_tests/natural_lengths.py --sync --tokenizer-mode slow --sched lease-mlp
fi
python serving_tests/plot_curves.py runs/natural-lengths
