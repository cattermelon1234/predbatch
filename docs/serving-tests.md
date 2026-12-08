# Serving evaluations

Each evaluation is one file in [`serving_tests/`](../serving_tests/). It
defines its workload, its sweep and what it reports. Everything else (server
and client commands, scheduler options, prompt selection, provenance, latency
summaries) lives in [`common.py`](../serving_tests/common.py).

The evaluations come in three tiers:

**Headline: realistic traffic.** Real prompts with natural output lengths. These
give the results to lead with.

| File | Question | Traffic | Main result |
|---|---|---|---|
| `natural_lengths.py` | How does latency grow with load? | Poisson, 8 rates; natural EOS (cap 2048) | Latency vs rate curves (normalized latency, TTFT, TPOT) |
| `slo_capacity.py` | What is the highest rate that meets latency SLOs? | Same traffic; rate found by bisection | Goodput: one number per scheduler |

**Case studies: why a scheduler wins or loses.** Controlled workloads that
isolate one effect each. They report latency/throughput curves and per-class
latency; no SLO search (`plot_curves.py` can still score them against SLOs).

| File | Question | Traffic | Main result |
|---|---|---|---|
| `output_lengths.py` | Does length-aware scheduling help? | Poisson; 80% short / 20% long outputs | Latency of short vs long requests |
| `starvation.py` | What do long requests pay? | Poisson at overload; 95% short / 5% long | Long-request E2E (p99, max), preemptions |
| `prompt_lengths.py` | How do long prompts affect serving? | Poisson; equal outputs; uniform or varied prompts | ITL/TPOT and TTFT by prompt class |

**Overhead microbenchmarks: what the scheduler itself costs.**

| File | Question | Traffic | Main result |
|---|---|---|---|
| `closed_batch.py` | What does one engine step cost with nothing to decide? | N requests at once, N = batch size | Per-step scheduler and CPU time, TTFT/TPOT |
| `queue_overhead.py` | How does scheduler time grow with the waiting queue? | 512 requests at once, batch 16 | Scheduler time vs waiting-queue length |
| `closed_batch_int4.py` | How big is CPU overhead when the GPU step is faster? | `closed_batch.py` on int4 (AWQ) weights | Same as `closed_batch.py`, to compare with fp16 |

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

## Running the whole suite

[`run_suite.sh`](../serving_tests/run_suite.sh) sources `scripts/node_env.sh`,
activates `.venv`, and runs every evaluation in turn. Run it in tmux:

```bash
tmux new -s evals
bash serving_tests/run_suite.sh
# Ctrl-b d to detach; `tmux attach -t evals` to come back
```

Edit `FLAGS` at the top of the script to change the scheduler (for example
`--sched lease-mlp`). Don't switch branches on the node while it runs.

For the lease scheduler's natural-lengths sweep, plus curves against the FCFS
baseline, there is one command:

```bash
bash serving_tests/run_natural_lease_mlp.sh          # sync lease vs sync FCFS baseline
bash serving_tests/run_natural_lease_mlp.sh async    # async FCFS baseline + async lease
bash serving_tests/run_natural_lease_mlp.sh async runs/natural-lengths-pcie   # another GPU, own folder
bash serving_tests/run_natural_lease_mlp.sh random   # async lease-random control
```

On a machine without the dataset, `natural_lengths.py` and `slo_capacity.py`
reuse the prompt selection saved in `runs/*/workloads/` (the same prompts),
and the fp16 model is downloaded on first use (public repo, about 26 GB).
`runs/` is not in Git, so the saved selection exists only where the runs were
made, such as the Lambda shared disk; copy `runs/natural-lengths/workloads/`
to reuse it elsewhere.

## Schedulers (every evaluation)

| Option | Scheduler |
|---|---|
| `--sched fcfs` (default) | vLLM's default FCFS scheduler |
| `--sched lease-mlp` | Our lease scheduler, predictions from the trained MLP |
| `--sched lease-oracle` | Our lease scheduler, predictions from a lookup of the true lengths |
| `--sched lease-random` | Control: lease-mlp, but each request is ranked by a random earlier MLP prediction instead of its own |

lease-random separates the predictor's contribution from the policy's. The MLP
still runs on every request, so overhead and prediction timing match
lease-mlp. Then the scheduler uses a prediction drawn uniformly from the ones
the server has already made (the 20 warmup requests fill the pool first). The
values have the MLP's length distribution but say nothing about the request.
The gap between lease-mlp and lease-random is what a good predictor adds. The
gap between lease-random and FCFS is what the policy itself does (leases and
preemption) without per-request information.

`--sync` selects synchronous scheduling for any of them: the lease scheduler
is then `LengthAwareScheduler`. Without `--sync`, FCFS uses vLLM's default async
scheduling and the lease scheduler is `AsyncLengthAwareScheduler`, which
overlaps host scheduling with GPU execution (predictions arrive one step
later). Compare runs with the same mode: sync lease against sync FCFS, async
lease against async FCFS. Run names show the mode (`sync-lease-mlp`,
`async-lease-mlp`). Other options:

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
(default `data/vicuna13b-test.jsonl`, the first-turn test split, which the
predictor never trained on). The current exporter and `setup_node.sh` write
only the any-turn file, `data/vicuna13b-test-any-turn.jsonl`, so the reported
natural-lengths runs can be repeated exactly only from their saved prompt
selection in `runs/natural-lengths/workloads/`. On a fresh setup, pass
`--dataset data/vicuna13b-test-any-turn.jsonl` and compare only runs made with
the same file. Prompts are selected by `input_tokens`, seeded, and never reused:
a repeated prompt would hit the prefix cache and skip its prefill. The same
seed gives every scheduler and vLLM version the same prompts, lengths and
arrival times.

Real first-turn prompts are mostly short (median about 67 tokens, about 1%
over 1,000). Each script prints how many prompts each band has and stops
before starting a server if a band is short. Lower `--duration`, widen the
band, or pass `--dataset data/vicuna13b-test-any-turn.jsonl` (more long prompts
from conversation history; creating it needs Hugging Face access, see
[vicuna-vllm.md](vicuna-vllm.md)).

## Poisson evaluations

`natural_lengths.py`, `prompt_lengths.py`, `output_lengths.py` and
`starvation.py` share these options (`slo_capacity.py` takes the same ones
except `--rates`):

- `--rates R ...`: mean requests/s.
- One server serves the whole sweep: its prefix cache is reset before each
  rate (so no rate reuses another's prefills) and preemptions are counted per
  rate. That saves the 1.5–2 minutes a server takes to start, per rate.
  `--fresh-server` starts a new server for every rate instead. The shared
  server's log is `<eval>-sweep-<scheduler>.server.log`.
- `--duration S`: seconds of arrivals per rate. Each rate sends rate × duration
  requests, at least `--min-prompts` (default 100), so low rates stay short and
  every rate runs for about the same time. `--num-prompts N` instead sends a
  fixed N at every rate.
- `--burstiness B` (default 1 = Poisson; below 1 is burstier).
- `--seed`, `--max-num-seqs` (default 16), `--dataset`, `--out`.

All rates draw from one seeded workload sized for the highest rate; each rate
sends a prefix of the same order, so lower rates use a subset of the same
prompts. Each rate takes about its duration plus draining the queue; loading the
model (about 1.5–2 minutes) happens once per sweep.

**Choosing rates.** At low load nothing queues and every scheduler looks the
same, so a curve needs rates from well below capacity to just past it. The
earlier FCFS baseline (`runs/vicuna-baseline`, natural lengths, mean about 270
output tokens) already queues at 2 req/s: it achieved 1.8 req/s with p99 TTFT
about 3 s. So capacity is about 2 req/s for a mean near 256 output tokens.
Calibrate on the node: raise the rate until TTFT climbs sharply or preemptions
appear.

### `natural_lengths.py`: the headline curve

The standard serving benchmark: real prompts, natural output lengths (until
EOS, capped at 2,048 tokens), Poisson arrivals at 0.5, 1, 1.5, 1.75, 2, 2.25,
2.5 and 3 req/s (low-load points, dense around the knee near 2 req/s, one
clearly overloaded point), 3 minutes of arrivals per rate (100 to 540
requests). Past capacity the queue grows for as long as requests arrive, so
overloaded latencies reflect the run length more than the scheduler. The
lease-mlp runs (sync and async) added 3.5, 4 and 4.5 req/s (`--rates 3.5 4 4.5`)
to find where the lease scheduler stops keeping up; FCFS stops at 3. Use
`plot_curves.py --max-rate` to leave overloaded points out of the charts. Plot latency against rate with one line
per scheduler; the rate where a line takes off is that scheduler's capacity.

```bash
# Baselines
python serving_tests/natural_lengths.py --sync --tokenizer-mode slow       # fork FCFS
python serving_tests/natural_lengths.py --sync --tag stock034 --step-timing-hook   # stock venv

# Our scheduler with the MLP (the realistic case)
python serving_tests/natural_lengths.py --sync --tokenizer-mode slow --sched lease-mlp

# Our scheduler with true lengths, from the fork FCFS run at the highest rate
python serving_tests/natural_lengths.py --sync --sched lease-oracle     --oracle-from runs/natural-lengths/natural-lengths-r3-sync.json
python serving_tests/natural_lengths.py --sync --sched lease-oracle --oracle-accuracy 0.8     --oracle-from runs/natural-lengths/natural-lengths-r3-sync.json
```

Notes:

- **Run the fork with `--tokenizer-mode slow`.** The oracle's lookup is keyed by
  the exporter's (slow) token IDs, and the MLP was trained on them, so all fork
  runs should tokenize the same way. Stock vLLM only has `auto`; a prompt's
  token count can differ by one between the modes.
- **The oracle reference** must be the FCFS run of this evaluation at the
  highest rate you will run (it sent the most prompts, and every lower rate
  sends a prefix of the same order), with the same `--dataset`, `--seed` and
  `--cap`, and `--tokenizer-mode slow`. The script checks that the reference
  sent the same prompts in the same order and covers every rate. Greedy outputs can still
  differ slightly between runs (batching changes floating-point results), so
  "100%" means "the reference run's lengths".
- **Classes** are by output length: short (< 128 tokens), medium (< 512), long.
- **Normalized latency** (E2E / output tokens) is vLLM's headline metric.

Options: `--cap`, `--oracle-from`.

### `slo_capacity.py`: goodput under SLOs

```bash
python serving_tests/slo_capacity.py --sync --tokenizer-mode slow                  # fork FCFS
python serving_tests/slo_capacity.py --sync --tokenizer-mode slow --sched lease-mlp
python serving_tests/slo_capacity.py --sync --sched lease-oracle     --oracle-from runs/natural-lengths/natural-lengths-r3-sync.json
python serving_tests/slo_capacity.py --sync --tag stock034 --step-timing-hook          # stock venv
```

The `natural_lengths.py` traffic, but instead of a fixed rate grid it searches
for the highest rate at which at least `--target` (default 90%) of requests
meet both TTFT ≤ `--ttft-slo-ms` (default 1000) and TPOT ≤ `--tpot-slo-ms`
(default 50, about twice the unloaded decode step). It probes `--hi` (default
3 req/s) first, then bisects down toward `--lo` (default 0.5) until the window
is narrower than `--tolerance` (0.1 req/s): about 5–7 runs of 3 minutes each,
on one server (prefix cache reset between probes; `--fresh-server` for a new
server per probe). This is DistServe's goodput and Sarathi-Serve's
capacity: one number per scheduler, e.g. "sustains 1.83 req/s, fails at 1.91".

- **Choosing SLOs.** Sarathi-Serve and FastServe set targets as multiples of the
  unloaded step time (here about 23 ms per decode step): TPOT ≈ 2× (50 ms) is
  strict, 5× (115 ms) relaxed. Report the SLO with the number.
- **Trying other SLOs is cheap.** Meeting the SLO is computed from each
  request's saved TTFT and TPOT, so `--reuse` re-scores runs already made at a
  rate instead of rerunning them; only rates the new search needs that were
  never run cost GPU time. Keep `--duration` and the workload the same when
  reusing.
- **The oracle reference** is the fork FCFS `natural_lengths.py` run at a rate of
  at least `--hi`, as for `natural_lengths.py`.
- **Assumes attainment falls as load rises**, which holds for these workloads;
  each probe's attainment is printed so you can check.

Outputs go to `runs/slo-capacity/`: one run per probed rate (same files as the
other evaluations, so `plot_curves.py` can draw them), plus
`<scheduler>-<slo>.capacity.json` with the probes and the result, and
`capacity.csv` with one row per scheduler and SLO.

### `prompt_lengths.py`: long prompts

```bash
python serving_tests/prompt_lengths.py --prompts uniform --sync
python serving_tests/prompt_lengths.py --prompts varied --sync
```

Rates 0.5, 1, 1.5, 2, 2.25 and 2.5 req/s, 2.5 minutes of arrivals each (up to
375 requests, which the prompt bands can supply without reuse). Every request
generates 256 tokens. `uniform` takes prompts of 48–80 tokens;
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
(mean 256); rates 0.5, 1, 1.5, 2, 2.25 and 2.5 req/s, 3 minutes each. With FCFS,
short requests wait behind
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
(at or above capacity), 1 minute of arrivals each (360 to 600 requests). The
lease scheduler does not age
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
`queue-overhead`, `natural-lengths`, `slo-capacity`, `prompt-lengths`,
`output-lengths`, `starvation`; change with `--out`). Run names combine the evaluation, rate, scheduler and tag, e.g.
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

## Charts: `plot_curves.py`

```bash
python serving_tests/plot_curves.py runs/natural-lengths
python serving_tests/plot_curves.py runs/prompt-lengths --ttft-slo-ms 1000 --tpot-slo-ms 50
python serving_tests/plot_curves.py runs/output-lengths runs/output-lengths-stock --out figs
```

Reads every Poisson run in the given folders, makes one line per series (the
evaluation variant and/or scheduler and tag, whichever differs), and writes to
`<folder>/curves/` (PNG and SVG):

| Chart | Shows |
|---|---|
| `latency_vs_rate` | Normalized latency, E2E p50/p95/p99, TTFT p50/p99, TPOT p50, ITL p99 vs offered rate (vLLM style) |
| `e2e_vs_rate`, `ttft_vs_rate`, `tpot_vs_rate` | p50/p95/p99 of one metric vs offered rate |
| `throughput_vs_rate` | Achieved vs offered requests/s, and output tokens/s: where a system stops keeping up |
| `latency_vs_throughput` | Median normalized latency vs achieved throughput (Orca style), each line ending at its highest achieved throughput |
| `slo_attainment` | Share of requests meeting both SLOs vs rate, with the goodput target line (DistServe style) |
| `classes_vs_rate` | TTFT p99 and E2E p50 per request class, when the evaluation has classes |
| `cdf_r<rate>` | Per-request CDFs of TTFT and E2E at one rate, with an inset on the slowest 10% |

`--max-rate R` leaves out runs above R req/s, and `--cdf-rates R ...` limits the
CDF charts to those rates (default: every rate).

It also writes `curves.csv` (every plotted number) and prints **goodput** per
series: the highest offered rate at which at least `--target` (default 90%) of
requests meet TTFT ≤ `--ttft-slo-ms` (default 1000) and TPOT ≤ `--tpot-slo-ms`
(default 50, about twice the unloaded TPOT). Between tested rates it
interpolates linearly, so denser rates give a more precise goodput.

## Metrics

| Metric | Meaning |
|---|---|
| TTFT | Time to first token: queueing plus prefill |
| TPOT | Per request: (E2E − TTFT) / (output tokens − 1) |
| ITL | Every gap between consecutive tokens, pooled over requests |
| E2E | Whole-request latency; `max` is the slowest request |
| norm | E2E / output tokens: compares short and long requests on one scale |
| preemptions | From the server's `vllm:num_preemptions_total`; latency then includes recompute |
