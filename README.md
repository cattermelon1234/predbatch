# PredBatch

Real serving benchmarks for Vicuna-13B on vLLM, using fixed LMSYS-Chat-1M prompts.

The current workflow is:

```text
LMSYS conversations → standalone Vicuna prompt exporter → JSONL prompts
    → stock vLLM benchmark client → stock vLLM server on an A100
```

Start with [Vicuna-13B on an A100: dataset to first benchmark](docs/vicuna-vllm.md). It includes environment setup, exact dataset formatting, pinned model download, server startup, and streaming benchmark commands.

## Reproduce the dataset

Use the [reproduction notebook](notebooks/reproduce_vicuna_dataset.ipynb)
and the [audit guide](docs/reproducibility.md) to rerun the five-conversation
smoke test, reproduce the 10% pilot, or inspect the original artifacts.

## Prepare prediction features on Lambda

Follow the [Lambda extraction guide](docs/lambda-extraction.md) for the
five-conversation smoke test and persistent output. This uses every eligible
turn from English Vicuna conversations and the historical response length.
The benchmark exporter below prepares a separate first-turn serving workload.

## Prepare prompts

On your Linux node, from this directory:

```bash
python3.12 -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install vllm datasets fschat sentencepiece pandas
hf auth login

python scripts/export_vicuna_lmsys.py \
  --output data/vicuna13b-test.jsonl \
  --count 1000 --split test --seed 42 \
  --max-context 4096 --output-budget 512
```

Accept the [LMSYS dataset access conditions](https://huggingface.co/datasets/lmsys/lmsys-chat-1m) before exporting.

The exporter is **standalone**. You can copy just `scripts/export_vicuna_lmsys.py` to another machine; no local package installation or `PYTHONPATH` setting is required.

It selects unique held-out first-turn inputs, applies FastChat's Vicuna template, excludes historical assistant answers, and filters prompts exceeding the context budget. It saves prompts plus metadata recording model/dataset revisions, filtering statistics, dependency versions, and the exporter checksum. This preparation needs CPU and network access, not model inference.

Use the JSONL with Python `vllm bench serve --dataset-name custom --skip-chat-template`. Follow the [run guide](docs/vicuna-vllm.md) for complete server/client commands and consistent model/tokenizer revisions. Stock vLLM provides the scheduler, continuous batching, KV/prefix caching, request generation, and measured throughput/latency reporting.

Actual datasets, generated outputs, and model weights should remain local; generated data and results are excluded from Git.

## Plot benchmark results

Copy the updated standalone plot script to the node, then use the JSON saved by `--save-result --save-detailed`:

```bash
python -m pip install matplotlib
python scripts/plot_vllm_results.py \
  runs/vicuna-baseline/fcfs-r2-s42.json \
  --output-cap 512 \
  --output runs/vicuna-baseline/plots \
  --server-log runs/vicuna-baseline/server.log
```

This writes PNG/SVG latency plots, length/latency scatter plots, a request timeline, comparison plots, and CSV tables. The optional server log adds throughput, running/waiting counts, and cache metrics over time. No model inference is repeated. See [plotting instructions and metric definitions](docs/plotting.md).

For future runs, save `--metadata output_cap=2048` together with `--custom-output-len 2048`; the plotter then reads the cap automatically. See [cap-hit measurements and offered-load sweeps](docs/workload-sweeps.md) for the next experiments after the pilot.

## Current scope

The previous `src/predbatch` simulator/predictor package, its command-line entry point, simulator sweep script, and associated tests have been removed for now. There is no installable PredBatch package.

[PLAN.md](PLAN.md), historical simulator design notes, and example configurations remain as references. Custom predictive scheduling inside vLLM is future work.

## Development

Export logic, plot-data analysis, and their offline tests use only the Python standard library. Actual export imports Hugging Face and FastChat; figure rendering requires Matplotlib.

```bash
python3 -m unittest discover -s tests -v
python3 scripts/export_vicuna_lmsys.py --help
```

For optional formatting/lint checks:

```bash
python3 -m pip install 'ruff>=0.11,<1'
ruff check .
ruff format --check .
```

See [development notes](docs/development.md).
