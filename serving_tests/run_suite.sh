#!/usr/bin/env bash
# Run every serving evaluation, one after another. Use inside tmux:
#   bash serving_tests/run_suite.sh
# Edit FLAGS to change the scheduler, e.g.
#   FLAGS="--sync --tokenizer-mode slow --sched lease-mlp"

cd "$(dirname "$0")/.."
source scripts/node_env.sh
source .venv/bin/activate

TAG="vllm-fcfs"
FLAGS="--sync --tokenizer-mode slow --tag $TAG"

python serving_tests/closed_batch.py $FLAGS
python serving_tests/queue_overhead.py $FLAGS
python serving_tests/natural_lengths.py $FLAGS
python serving_tests/slo_capacity.py $FLAGS
python serving_tests/output_lengths.py $FLAGS
python serving_tests/starvation.py $FLAGS
python serving_tests/prompt_lengths.py --prompts uniform $FLAGS
python serving_tests/prompt_lengths.py --prompts varied $FLAGS
