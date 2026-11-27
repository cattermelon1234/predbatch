# PredBatch

CPU experiments for predictive, length-aware LLM request scheduling.

PredBatch prepares token/length datasets, generates timestamped requests, and replays them through a continuous-batching simulator. Optional commands collect a target model's hidden states, train a lightweight remaining-length head, and replay its predictions.

**The default timing model is illustrative. Reported seconds and throughput are simulation results, not measured vLLM/GPU performance.** A measured batch-timing profile can replace the analytic cost model. A live vLLM integration remains a later research phase.

## Quick start

Python 3.11+; the simulator has no third-party runtime dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
predbatch demo --output runs/demo
```

The demo uses generated tokens, shared prefixes, and a hotset traffic distribution. It compares FCFS, round-robin, least-attained-service, and an explicitly labeled oracle, each with prefix caching off/on. It does not download LMSYS or a language model.

Open `runs/demo/comparison/report.md`. Each policy directory also contains `summary.json` and per-request `requests.jsonl`. Pass `--events` for batch-level diagnostic events.

Without installing the package:

```bash
PYTHONPATH=src python3 -m predbatch demo --output runs/demo
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## 1. Build the token/length catalog

Accept the [LMSYS dataset conditions](https://huggingface.co/datasets/lmsys/lmsys-chat-1m), authenticate with Hugging Face, and select the tokenizer of the model you intend to serve.

```bash
python -m pip install -e '.[data]'
export MODEL_ID='your-selected-instruction-model'
export MODEL_REVISION='your-pinned-model-commit'
export DATASET_REVISION='your-pinned-dataset-commit'

predbatch prepare \
  --dataset lmsys/lmsys-chat-1m \
  --dataset-revision "$DATASET_REVISION" \
  --tokenizer "$MODEL_ID" \
  --tokenizer-revision "$MODEL_REVISION" \
  --max-context 8192 \
  --output data/lmsys.sqlite

predbatch inspect --catalog data/lmsys.sqlite
```

Preparation streams the dataset into SQLite, keeps the first user/assistant exchange (including any preceding system messages), applies the chat template, tokenizes the response, removes exact prompt duplicates, and assigns deterministic 80/10/10 train/validation/test splits. Omit `--limit` for all usable conversations; use `--limit 1000` for a pilot. Context exclusions and duplicates are counted in catalog metadata. The chat template and requested/resolved tokenizer revisions are recorded.

These initial lengths describe **historical dataset responses**. They support the vanilla simulator immediately. To study your target model's actual termination lengths, use `collect` below.

You can also import locally stored raw conversations or pretokenized records:

```bash
predbatch prepare --input examples/tokenized.jsonl --output data/example.sqlite
```

See [data formats](docs/data.md). Actual LMSYS data, prompts, activations, and generated artifacts are excluded from Git.

## 2. Generate arrival timestamps

```bash
predbatch trace \
  --catalog data/lmsys.sqlite \
  --split test --count 10000 --rate 30 --seed 42 \
  --sampling replacement \
  --output data/arrivals-r30-s42.jsonl
```

`--rate` is requests/second. At the default `--burstiness 1`, inter-arrival times are exponential, producing a Poisson process. Smaller burstiness values produce bursty Gamma-renewal arrivals. Arrival and prompt-selection RNGs are separate, so changing prompt sampling does not change arrival times.

Prompt sampling:

- `replacement`: uniform independent draws; repeated requests are possible.
- `shuffle`: one shuffled pass, requiring count <= split size.
- `hotset`: a random fixed fraction of prompts receives a configurable fraction of traffic (`--hot-fraction 0.1 --hot-probability 0.8`).

These are synthetic workloads, not reconstructed LMSYS production timestamps. The sidecar `.meta.json` records settings and input hashes. Session-dependent multi-turn arrivals are not implemented.

## 3. Run the baseline and policy comparison

```bash
predbatch simulate \
  --catalog data/lmsys.sqlite --trace data/arrivals-r30-s42.jsonl \
  --config configs/baseline.toml --policy fcfs \
  --output runs/fcfs-r30-s42

predbatch compare \
  --catalog data/lmsys.sqlite --trace data/arrivals-r30-s42.jsonl \
  --config configs/contention.toml \
  --policies fcfs,round-robin,las,oracle-sjf,oracle-srtf \
  --cache-ablation --output runs/comparison-r30-s42
```

The simulator includes:

- Waiting/running request states and continuous batch replacement.
- Decode-first mixed batches with chunked prefill.
- Per-iteration token and sequence limits, plus a resident-request limit.
- Finite physical KV blocks, live reference counts, and LRU eviction of idle cached blocks.
- Chained exact-token prefix matching; only full, computed blocks are reusable.
- KV-pressure preemption and recomputation, preserving already emitted tokens.
- A shared per-batch execution-time model; optional timing noise and predictor costs.
- Causal availability of checkpoint predictions, optional aging, and service-wait safeguards.

`max_running` controls residency and `max_sequences` controls how many requests execute per iteration. Increasing residency above the batch limit makes decode ordering consequential, but changes the admission configuration. Compare like-for-like settings. With enough budget to run every request, changing decode order may offer no benefit.

Metrics include requests/sec, output tokens/sec, E2E/TTFT/TPOT/ITL distributions, SLO goodput, output-length buckets, unfinished requests, cache reuse, recomputation, and measured simulator scheduling overhead. See [architecture](docs/architecture.md) and [benchmark interpretation](docs/benchmarking.md).

Use `--stop-at-s` for a hard observation cutoff. `--measurement-start-s` and `--measurement-end-s` define reporting windows while allowing requests to drain. Full traces are held in memory; the million-prompt catalog remains on disk and only referenced prompts are loaded. Start with bounded traces before scaling.

## 4. Optional: target generations and a hidden-state head

```bash
python -m pip install -e '.[learn]'

predbatch collect \
  --catalog data/lmsys.sqlite --model "$MODEL_ID" --revision "$MODEL_REVISION" \
  --device cuda --dtype bfloat16 --limit 20000 \
  --max-output 512 --layers=-1 --checkpoint-stride 32 \
  --output data/target-collection

predbatch train \
  --features data/target-collection/features.sqlite \
  --width 128 --epochs 10 --seed 42 --output checkpoints/head

predbatch predict \
  --features data/target-collection/features.sqlite \
  --head checkpoints/head/head.pt --split test \
  --output data/test-predictions.jsonl

predbatch trace \
  --catalog data/target-collection/catalog.sqlite --split test \
  --count 10000 --rate 30 --seed 42 --output data/target-arrivals.jsonl

predbatch compare \
  --catalog data/target-collection/catalog.sqlite --trace data/target-arrivals.jsonl \
  --predictions data/test-predictions.jsonl --config configs/contention.toml \
  --policies fcfs,las,oracle-srtf,predicted-sjf,predicted-srtf \
  --output runs/learned-comparison
```

Collection uses a frozen Transformers causal LM and greedy decoding. It stores final-position hidden vectors at selected checkpoints, plus target-generated token sequences and finish reasons. Layer selection supports ablations such as `--layers=-1,-5,-9`. Hidden-state tuple index 0 is normally the embedding output; negative indices count backward from the final returned state.

Labels are remaining **served** tokens, including an emitted EOS token. Cap-limited natural EOS lengths are marked censored, while served-length labels remain exact. The MLP uses concatenated hidden states and observable length features, predicts log remaining length, and selects the best epoch by validation error. Training weights checkpoints inversely by the number of checkpoints per request. Test prompts are not used for model selection.

The head becomes usable after prefill. Untouched requests use FCFS; this head cannot prioritize them by hidden state before execution. Predictions from processed-output checkpoint `t` become visible after the associated forward pass (normally when output token `t+1` is produced). See [data formats](docs/data.md) for precise alignment and replay semantics.

This collector is an offline research path, not an optimized serving implementation. Training/export run on CPU. Actual collection requires the selected model, dataset access, optional dependencies, and sufficient memory. Predictor ranking-loss, uncertainty heads, stochastic generation, and live vLLM integration remain future work in [PLAN.md](PLAN.md).

## Repeated-load experiments

```bash
python scripts/sweep.py \
  --catalog data/lmsys.sqlite --config configs/baseline.toml \
  --rates 10,30,60 --seeds 41,42,43 --count 10000 \
  --policies fcfs,las,oracle-srtf --output runs/sweep
```

This generates one trace per load/seed and replays it for each policy. It exports a CSV with bootstrap intervals across independent trace seeds. See [benchmarking](docs/benchmarking.md) before interpreting overload or capacity results.

## Development

```bash
python -m pip install -e '.[dev]'
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
python -m build
```

CI runs lint, formatting, tests, the synthetic demo, and package builds on Python 3.11–3.13. See [development notes](docs/development.md) for the module layout and extension points.

