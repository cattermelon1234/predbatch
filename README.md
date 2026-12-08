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

Two experiments compare the lease scheduler with vLLM's default FCFS scheduler,
serving FP16 Vicuna-13B-v1.5 on one A100 with held-out LMSYS prompts, Poisson
arrivals, natural output lengths, greedy decoding, and a 2,048-token output cap.

### Set up the A100

On a Lambda node with the shared `ese6800` filesystem, one script sets up
everything: the `.venv` environment with the bundled vLLM fork, the test
prompts, and the pinned model weights. It is safe to rerun on every new node.

```bash
cd ~/ese6800/predbatch
git pull --ff-only
bash scripts/setup_node.sh
source .venv/bin/activate
```

The first run stops once for `hf auth login`, which needs
[LMSYS-Chat-1M access](https://huggingface.co/datasets/lmsys/lmsys-chat-1m).
See the [Lambda node guide](docs/lambda-node.md) for what the script does and how
to copy results off the node. On any other A100, follow [GPU setup](docs/repository-layout.md)
instead. Run long experiments inside `tmux`.

Compare schedulers only on the same GPU type: A100-PCIe and A100-SXM4 give
different latencies. Each run saves its `nvidia-smi` output; keep each GPU's
results in its own folder.

### Main comparison at 2 req/s

[`scripts/run_final_compare.sh`](scripts/run_final_compare.sh) runs every
scheduler on the same prompts and arrival times, once per seed. The reported
results use three seeds of 200 prompts:

```bash
SEEDS="42 43 44" NUM_PROMPTS=200 bash scripts/run_final_compare.sh
```

| Arm | Scheduler |
| --- | --- |
| `fcfs-sync` | vLLM FCFS, synchronous scheduling |
| `fcfs-async` | vLLM FCFS with asynchronous scheduling (vLLM's default); the main baseline |
| `lease-mlp` | Original lease scheduler: synchronous, final-layer head, no cutoff |
| `lease-mlp-cutoff-async` | Lease scheduler: asynchronous, 8-step lease, 80% preemption cutoff, final-layer head |
| `layer20/lease-mlp-cutoff-async` | The same with the [layer-20 head](docs/vicuna-predictor.md#intermediate-layer-head-layer-20) |
| `layer20*/lease-mlp-refresh-cutoff-async` | Plus overrun refresh, growth 1.5 and 1.25 |

Each arm takes about 6 minutes at 200 prompts. Results go to
`runs/final-compare-n200/seed<N>/`, and a rerun skips finished arms. The script
calls [`run_lease_replay.sh`](scripts/run_lease_replay.sh) for each arm; use
that directly to run single arms.

### Latency vs request rate

[`natural_lengths.py`](serving_tests/natural_lengths.py) sweeps the offered rate
(0.5 to 3 req/s by default, 3 minutes of arrivals per rate) to show where each
scheduler's latency takes off. [`run_natural_lease_mlp.sh`](serving_tests/run_natural_lease_mlp.sh)
runs the lease arms and redraws the charts:

```bash
python serving_tests/natural_lengths.py --sync --tokenizer-mode slow   # FCFS, synchronous
bash serving_tests/run_natural_lease_mlp.sh                            # lease, synchronous
bash serving_tests/run_natural_lease_mlp.sh async                      # FCFS and lease, asynchronous
bash serving_tests/run_natural_lease_mlp.sh random                     # lease with shuffled predictions
```

The `random` control gives the lease scheduler predictions drawn from earlier
requests, so it keeps the predictor's length distribution but loses per-request
information. Add rates with `python natural_lengths.py --rates 3.5 4 4.5`.

[Serving evaluations](docs/serving-tests.md) documents these options and the other
evaluations in `serving_tests/`: SLO goodput, output-length, starvation, and
prompt-length case studies, and scheduler-overhead microbenchmarks.
[INT4 grouped-decode experiments](docs/quantized-decode.md) covers the
quantized-decode replay and timing profiles. (Most microbenchmarks were not included in results.)

## Benchmark results

`runs/` is not tracked by Git. Results stay on the node until you
[copy them off](docs/lambda-node.md#copy-results-to-a-laptop).

At 2 req/s, over three seeds, the lease scheduler with the 80% cutoff compared
with asynchronous FCFS as follows. Ranges are per-seed changes.

| Metric | `lease-mlp-cutoff-async` | With the layer-20 head |
| --- | --- | --- |
| Mean TTFT | 3.62 s → 0.15 s | 3.62 s → 0.15 s |
| Mean end-to-end latency | −14% (−3% to −22%) | −18% (−1% to −32%) |
| Median end-to-end latency | −34% | −35% |
| p95 / p99 end-to-end latency | +10% / +12% | +6% / +4%, mixed across seeds |
| Output throughput | +2% | +1% |

Short replies gain the most, and the longest replies pay: they yield to short
ones and are sometimes preempted. See [`paper/end_to_end.tex`](paper/end_to_end.tex)
for the full discussion.

Reproduce the tables and figures from saved runs:

| Output | Command |
| --- | --- |
| Cross-seed table: mean ± SD per arm, and per-seed change against both FCFS arms | `python scripts/aggregate_replays.py runs/final-compare-n200` |
| Paper figures: latency CDFs and latency by reply length, in `paper/figures/` | `python paper/make_scheduler_figures.py` |
| Served prediction accuracy (MAE, R², Spearman, share within 2×) | `python scripts/prediction_report.py <arm>.predictions.jsonl --result <arm>.json` |
| Latency-vs-rate, TTFT, TPOT, throughput, SLO attainment, and per-rate CDF charts, plus `curves.csv` and goodput | `python serving_tests/plot_curves.py runs/natural-lengths` |

`run_final_compare.sh` already saves the cross-seed table as `summary.txt`, and
each lease arm saves its `<arm>.prediction-report.json`. Treat a change as real
only if it has the same sign on every seed. `plot_curves.py --max-rate R` leaves
out overloaded rates.

To plot a single `vllm bench serve` result, use
[`plot_vllm_results.py`](scripts/plot_vllm_results.py); see
[plotting instructions and metric definitions](docs/plotting.md).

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
