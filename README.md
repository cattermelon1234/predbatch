# PredBatch

Real serving benchmarks for Vicuna-13B on vLLM, using fixed LMSYS-Chat-1M prompts.

The current workflow is:

```text
LMSYS conversations → standalone Vicuna prompt exporter → JSONL prompts
    → stock vLLM benchmark client → stock vLLM server on an A100
```

Start with [Vicuna-13B on an A100: dataset to first benchmark](docs/vicuna-vllm.md). It includes environment setup, exact dataset formatting, pinned model download, server startup, and streaming benchmark commands.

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

## Current scope

The previous `src/predbatch` simulator/predictor package, its command-line entry point, simulator sweep script, and associated tests have been removed for now. There is no installable PredBatch package.

[PLAN.md](PLAN.md), historical simulator design notes, and example configurations remain as references. Custom predictive scheduling inside vLLM is future work.

## Development

The export logic and its tests use only the Python standard library; Hugging Face and FastChat are imported only for an actual export.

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
