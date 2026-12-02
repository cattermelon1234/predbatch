# Serving evaluations

Each evaluation is one file in [`serving_tests/`](../serving_tests/). It
defines its workload, its sweep and what it reports. Everything else (server
and client commands, scheduler options, prompt selection, provenance, latency
summaries) lives in [`common.py`](../serving_tests/common.py).

| File | Question | Traffic | Main result |
|---|---|---|---|
| `closed_batch.py` | What does one engine step cost when the scheduler has nothing to decide? | N requests at once, N = batch size | Per-step scheduler and CPU time, TTFT/TPOT |
| `queue_overhead.py` | How does scheduler time grow with the waiting queue? | 512 requests at once, batch 16 | Scheduler time vs waiting-queue length |
| `natural_lengths.py` | **Headline:** latency vs request rate on realistic traffic | Poisson, 6 rates; natural EOS (cap 2048) | Normalized latency, TTFT, TPOT vs rate |
| `prompt_lengths.py` | How do long prompts affect serving? | Poisson; equal outputs; uniform or varied prompts | ITL/TPOT and TTFT by prompt class |
| `output_lengths.py` | Does length-aware scheduling help? | Poisson; 80% short / 20% long outputs | Latency of short vs long requests |
| `starvation.py` | What do long requests pay? | Poisson at overload; 95% short / 5% long | Long-request E2E (p99, max), preemptions |

Results from the first closed-batch runs, and how the step timer works, are in
[closed-batch-baseline.md](closed-batch-baseline.md).

## Setup

On the GPU node, from the repo root, after `bash scripts/setup_node.sh`
([lambda-node.md](lambda-node.md)):

```bash
source .venv/bin/activate            # fork (third_party/vllm)
```

The scripts run whatever `vllm` the active venv provides. For the stock vLLM
0.34 baseline, activate its venv instead and add
`--tag stock034 --step-timing-hook` (the tag only renames outputs; the hook adds
the step timer stock vLLM lacks). Each run's `<name>.vllm.txt` records the vLLM
that served it.

## Schedulers (every evaluation)

| Option | Scheduler |
|---|---|
| `--sched fcfs` (default) | vLLM's default FCFS scheduler |
| `--sched lease-mlp --sync` | Our `LengthAwareScheduler`, predictions from the trained MLP |
| `--sched lease-oracle --sync` | Our `LengthAwareScheduler`, predictions from a lookup of the true lengths |

The lease scheduler only runs with sync scheduling, so use `--sync` for every
run you compare against it. Other options:

- `--lease-iters K` (default 8): decode steps an admitted request is protected
  from preemption. Non-default values appear in run names (`-k32`).
- `--oracle-accuracy A` (default 1.0): chance a prediction is exact; otherwise
  it is half or double the true length. Run names show it
  (`lease-oracle80`).
- `--oracle-timing prefill|arrival` (default prefill, which matches when the MLP
  predicts).
- `--tokenizer-mode`: lease-oracle uses `slow` automatically, because its
  lookup is keyed by the exporter's token IDs. Everything else uses `auto`.
  Stock vLLM has no slow mode.

lease-oracle needs the true output lengths in advance. Where outputs are
forced (`--ignore-eos`), they are known. `natural_lengths.py` takes them from an
earlier FCFS run (`--oracle-from`). `closed_batch.py` does not offer it. Forced
lengths have nothing to do with the prompt, so the MLP's predictions mean little
in the forced-length evaluations; use lease-oracle there, and lease-mlp in
`natural_lengths.py`.

## Prompts

All evaluations use real held-out LMSYS prompts from the exported dataset
(default `data/vicuna13b-test.jsonl`, the test split, which the predictor never
trained on). Prompts are selected by `input_tokens`, seeded, and never reused:
a repeated prompt would hit the prefix cache and skip its prefill. The same
seed gives every scheduler and vLLM version the same prompts, lengths and
arrival times.

Real first-turn prompts are mostly short (median about 67 tokens, about 1%
over 1,000). Each script prints how many prompts each band has and stops
before starting a server if a band is short. Lower `--num-prompts`, widen the
band, or pass `--dataset data/vicuna13b-test-any-turn.jsonl` (more long prompts
from conversation history; creating it needs Hugging Face access, see
[vicuna-vllm.md](vicuna-vllm.md)).

## Poisson evaluations

`natural_lengths.py`, `prompt_lengths.py`, `output_lengths.py` and
`starvation.py` share these options:

- `--rates R ...`: mean requests/s; one fresh server per rate.
- `--burstiness B` (default 1 = Poisson; below 1 is burstier).
- `--num-prompts N`, `--seed`, `--max-num-seqs` (default 16), `--dataset`, `--out`.

**Choosing rates.** At low load nothing queues and every scheduler looks the
same, so a curve needs rates from well below capacity to just past it. The
earlier FCFS baseline (`runs/vicuna-baseline`, natural lengths, mean about 270
output tokens) already queues at 2 req/s: it achieved 1.8 req/s with p99 TTFT
about 3 s. So capacity is about 2 req/s for a mean near 256 output tokens.
Calibrate on the node: raise the rate until TTFT climbs sharply or preemptions
appear.

### `natural_lengths.py`: the headline curve

The standard serving benchmark: real prompts, natural output lengths (until
EOS, capped at 2,048 tokens), Poisson arrivals at 1, 1.25, 1.5, 1.75, 2 and
2.25 req/s (about half of capacity to just past it), 300 requests per rate. Plot
latency against rate with one line per
scheduler; the rate where a line takes off is that scheduler's capacity.

```bash
# Baselines
python serving_tests/natural_lengths.py --sync --tokenizer-mode slow       # fork FCFS
python serving_tests/natural_lengths.py --sync --tag stock034 --step-timing-hook   # stock venv

# Our scheduler with the MLP (the realistic case)
python serving_tests/natural_lengths.py --sync --tokenizer-mode slow --sched lease-mlp

# Our scheduler with true lengths, taken from the fork FCFS run above
python serving_tests/natural_lengths.py --sync --sched lease-oracle     --oracle-from runs/natural-lengths/natural-lengths-r1-sync.json
python serving_tests/natural_lengths.py --sync --sched lease-oracle --oracle-accuracy 0.8     --oracle-from runs/natural-lengths/natural-lengths-r1-sync.json
```

Notes:

- **Run the fork with `--tokenizer-mode slow`.** The oracle's lookup is keyed by
  the exporter's (slow) token IDs, and the MLP was trained on them, so all fork
  runs should tokenize the same way. Stock vLLM only has `auto`; a prompt's
  token count can differ by one between the modes.
- **The oracle reference** must be an FCFS run of this evaluation with the same
  `--dataset`, `--num-prompts`, `--seed` and `--cap`, and `--tokenizer-mode
  slow`. Any rate works; the lowest is cleanest. The script checks that the
  reference sent the same prompts in the same order. Greedy outputs can still
  differ slightly between runs (batching changes floating-point results), so
  "100%" means "the reference run's lengths".
- **Classes** are by output length: short (< 128 tokens), medium (< 512), long.
- **Normalized latency** (E2E / output tokens) is vLLM's headline metric.

Options: `--cap`, `--oracle-from`.

### `prompt_lengths.py`: long prompts

```bash
python serving_tests/prompt_lengths.py --prompts uniform --sync
python serving_tests/prompt_lengths.py --prompts varied --sync
```

Every request generates 256 tokens. `uniform` takes prompts of 48–80 tokens;
`varied` takes 80% under 128 tokens and 20% of at least 384. Long prompts hurt
through prefill: chunks of up to 2,048 tokens per step share steps with running
requests and delay their next token, and long prompts take more KV cache. Look
at ITL p99 and TPOT, uniform vs varied, and TTFT short vs long. With lease-oracle
every prediction is equal (all outputs are 256), so it should match FCFS: a
control for the scheduler's overhead under load.

### `output_lengths.py`: where length-aware scheduling should win

```bash
python serving_tests/output_lengths.py --sync
python serving_tests/output_lengths.py --sync --sched lease-oracle
python serving_tests/output_lengths.py --sync --sched lease-oracle --oracle-accuracy 0.8
```

Prompts of at most 256 tokens; 80% generate 64 tokens and 20% generate 1024
(mean 256); rates 1.5, 2 and 2.5 req/s. With FCFS, short requests wait behind
long ones once the batch is full. Expect lease runs to cut short-request TTFT
and E2E, with long requests paying a little. Normalized latency (E2E per output
token) puts both classes on one scale.

Options: `--short-out`, `--long-out`, `--long-frac`, `--max-input`.

### `starvation.py`: what long requests pay

```bash
python serving_tests/starvation.py --sync
python serving_tests/starvation.py --sync --sched lease-oracle
python serving_tests/starvation.py --sync --sched lease-oracle --lease-iters 32
```

95% of requests generate 32 tokens and 5% generate 1024, at 6, 8 and 10 req/s
(at or above capacity), 600 requests per rate. The lease scheduler does not age
waiting requests: when a lease expires and a shorter request is waiting, the
long request is preempted and later recomputed. Under steady short traffic,
long requests can wait until the stream ends. Look at the long class's E2E p99
and max, and at preemptions. Long requests still get their first token early
(requests without a prediction are admitted first to get one), so TTFT hides
the problem. Longer leases should reduce it.

## `queue_overhead.py`: scheduler time vs queue length

```bash
python serving_tests/queue_overhead.py --sync
python serving_tests/queue_overhead.py --sync --sched lease-oracle
python serving_tests/queue_overhead.py --sync --sched lease-mlp
```

512 requests at once with 16 running, so up to about 500 wait. Each generates
a random fixed length of 16–64 tokens: the queue drains over many steps, and
the lease scheduler sorts genuinely different predictions (identical ones
would make its sort artificially cheap). Every step, the lease scheduler
re-sorts the running batch and the whole waiting queue; FCFS only looks at the
head.

The script groups steps by how many requests were waiting when `schedule()` ran
and prints scheduler time per group, plus a fitted line:
`schedule() ~ a ms + b us per waiting request`. Compare `b` across schedulers.
`lease-oracle` isolates the scheduler; with `lease-mlp` the predictor's cost
shows in the model runner, not in `schedule()`.

Options: `--n`, `--min-out`, `--max-out`, `--max-input`, `--max-num-seqs`.

## `closed_batch.py`: per-step overhead, empty queue

```bash
python serving_tests/closed_batch.py --sync
python serving_tests/closed_batch.py --sync --sched lease-mlp
```

See [closed-batch-baseline.md](closed-batch-baseline.md). Outputs stop at
natural EOS, so `lease-oracle` is not offered here.

## Outputs

Each evaluation writes to its own folder under `runs/` (`closed-batch`,
`queue-overhead`, `natural-lengths`, `prompt-lengths`, `output-lengths`,
`starvation`; change with `--out`). Run names combine the evaluation, rate, scheduler and tag, e.g.
`output-lengths-r2-sync-lease-oracle80` or `starvation-r8-sync-stock034`.

| File | Contents |
|---|---|
| `summary.csv` | One row per run and request class (per waiting-queue bucket for `queue_overhead.py`), rebuilt from every run in the folder |
| `<name>.summary.json` | That run's latency per class, throughput, preemptions, versions |
| `<name>.json` | `vllm bench serve` result with per-request detail |
| `<name>.steps.jsonl` | Engine step timings (schedule, update, execute, wait) |
| `<name>.oracle.json` | lease-oracle's prompt-to-length lookup |
| `workloads/*.jsonl` | The selected prompts with class and forced output length |
| `<name>.server.log`, `<name>.bench.log` | Server and client output |
| `<name>.vllm.txt`, `.environment.txt`, `.nvidia-smi.txt`, `.repo.txt` | Provenance |
| `plots/<name>/` | Latency plots from `scripts/plot_vllm_results.py` |

## Metrics

| Metric | Meaning |
|---|---|
| TTFT | Time to first token: queueing plus prefill |
| TPOT | Per request: (E2E − TTFT) / (output tokens − 1) |
| ITL | Every gap between consecutive tokens, pooled over requests |
| E2E | Whole-request latency; `max` is the slowest request |
| norm | E2E / output tokens: compares short and long requests on one scale |
| preemptions | From the server's `vllm:num_preemptions_total`; latency then includes recompute |
