# PredBatch

Real serving benchmarks and decode-length predictors for Vicuna-13B on vLLM, using English LMSYS-Chat-1M conversations.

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
python -m pip install -r requirements-vllm.txt
python -m pip check
hf auth login

python scripts/export_vicuna_lmsys.py \
  --output data/vicuna13b-test-any-turn.jsonl \
  --count 1000 --split test --seed 42 \
  --max-context 4096 --output-budget 2048
```

Accept the [LMSYS dataset access conditions](https://huggingface.co/datasets/lmsys/lmsys-chat-1m) before exporting.

The serving lock targets Python 3.12 on Linux x86-64 with CUDA 13.2 wheels.
Use a driver compatible with those wheels. Model and dataset revisions are pinned
by the exporter; keep the resulting JSONL and metadata for subsequent comparisons.

The exporter is **standalone**. You can copy just `scripts/export_vicuna_lmsys.py` to another machine; no local package installation or `PYTHONPATH` setting is required.

It selects unique held-out inputs from any answered turn of English conversations labeled `vicuna-13b`. It keeps the conversation history through the current user turn, applies FastChat's Vicuna template, and filters prompts exceeding the context budget. It saves prompts plus metadata recording model and dataset revisions, filtering statistics, dependency versions, and the exporter checksum. This preparation uses CPU and network access.

Use the JSONL with Python `vllm bench serve --dataset-name custom --skip-chat-template`. Follow the [run guide](docs/vicuna-vllm.md) for complete server/client commands and consistent model/tokenizer revisions. Stock vLLM provides the scheduler, continuous batching, KV/prefix caching, request generation, and measured throughput/latency reporting.

Keep datasets and generated outputs local. The predictor guide links to a bundled checkpoint for testing.

## Train a length predictor

Use [the predictor guide](docs/vicuna-predictor.md) to build last-token features from train and validation conversations and fit Ridge and a two-layer MLP. The saved heads load in the vLLM fork.

## vLLM source and scheduler replay

The replay runner defaults to the modified vLLM source at `third_party/vllm`.
The fork is already included in a normal clone. Follow [GPU setup](docs/repository-layout.md)
to install it in a separate environment and prepare the workload and model, then run:

```bash
bash scripts/run_lease_replay.sh fcfs-sync lease-mlp lease-80
```

The runner resolves workloads and output paths from this repository's root.
Set `VLLM_FORK` to use a separate compatible vLLM checkout.
With no arguments, the runner runs FCFS and the three oracle arms; include
`lease-mlp` explicitly to evaluate the trained predictor.

## Serving evaluations

[`serving_tests/`](serving_tests/) holds one script per evaluation. Headline:
latency vs request rate and SLO goodput on realistic traffic. Case studies:
output-length variation, starvation, prompt-length variation. Overhead:
closed-batch step cost and scheduler time vs waiting-queue length. Each compares vLLM's FCFS scheduler
with the length-aware lease scheduler (MLP or oracle predictions), on the fork
or on stock vLLM. See [serving evaluations](docs/serving-tests.md).

```bash
python serving_tests/output_lengths.py --sync --sched lease-oracle
```

See [INT4 grouped-decode experiments](docs/quantized-decode.md) for the nine-policy
replay, timing profiles, and reproduction commands.

## Plot benchmark results

Copy the updated standalone plot script to the node, then use the JSON saved by `--save-result --save-detailed`:

```bash
python -m pip install matplotlib==3.11.2
python scripts/plot_vllm_results.py \
  runs/vicuna-baseline/fcfs-any-turn-r2-s42-cap2048.json \
  --output runs/vicuna-baseline/plots \
  --server-log runs/vicuna-baseline/server.log
```

This writes PNG/SVG latency plots, length/latency scatter plots, a request timeline, comparison plots, and CSV tables. The optional server log adds throughput, running/waiting counts, and cache metrics over time. No model inference is repeated. See [plotting instructions and metric definitions](docs/plotting.md).

The plotter reads the saved output cap from benchmark metadata. See [cap-hit measurements and offered-load sweeps](docs/workload-sweeps.md) for the next experiments after the pilot.

## Current scope

The previous `src/predbatch` simulator/predictor package, its command-line entry point, simulator sweep script, and associated tests have been removed for now. There is no installable PredBatch package.

[PLAN.md](PLAN.md), historical simulator design notes, and example configurations remain as references. The [lease replay runner](scripts/run_lease_replay.sh) uses the custom scheduler in the vLLM fork.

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
