# Poisson load: uniform vs varied prompt lengths

**Goal:** see how vLLM handles realistic arrivals when prompt lengths are equal
and when they vary a lot.

[`serving_tests/poisson.py`](../serving_tests/poisson.py) sends requests as a
Poisson process (`--request-rate R --burstiness 1`). Every request generates
exactly `--output-len` tokens (default 256, `--ignore-eos`), so prompt length
is the only thing that differs between the two workloads:

| Workload | Prompts (defaults) |
|---|---|
| `uniform` | All from one narrow band: 48–80 tokens |
| `varied` | 80% short (under 128 tokens), 20% long (384 tokens or more) |

## Why prompt length matters

Under iteration-level batching, long prompts hurt through prefill, not
decode:

- **Prefill interference.** Prefill is split into chunks of up to 2,048 tokens
  per step (`--max-num-batched-tokens 2048`). Those chunks share steps with
  requests that are already generating, and each chunk delays their next token.
  This shows up as ITL and TPOT spikes.
- **KV-cache pressure.** Long prompts take more KV cache, so fewer requests fit
  under load. Requests may be preempted.

Decode attention isn't split per request in vLLM: one kernel covers the whole
uneven batch. At 13B and these lengths, decode time is mostly spent reading the
model weights.

**What this does not test:** the length-aware scheduler ranks requests by
predicted remaining *output* tokens. Every request here has the same output
length, so these runs measure the serving system, not the scheduling policy.
With `--sched lease-mlp`, the MLP still predicts each prompt's natural length,
which won't match the forced 256 tokens.

## Prompts

Prompts are real held-out LMSYS prompts from the exported dataset: the same
file `closed_batch.py` and `run_lease_replay.sh` use, and the test split, so the
predictor never trained on them. They are selected by `input_tokens`:

- **Without reuse.** A repeated prompt would hit the prefix cache and skip its
  prefill.
- **Seeded.** Every scheduler and every vLLM version gets the same prompts in
  the same order.

Real prompts are mostly short. In the first-turn baseline's 200 prompts, the
median is 67 tokens, 10% are over about 390, and only 2 are over 1,000. The
script prints how many prompts each band has and stops before starting a server
if a band can't supply enough. To fix a shortage:

- lower `--num-prompts`, or
- widen the band (`--uniform-band`, `--short-max`, `--long-min`), or
- use the any-turn export (`--dataset data/vicuna13b-test-any-turn.jsonl`).
  It includes conversation history, so it has more long prompts. Creating it
  needs Hugging Face access; see [vicuna-vllm.md](vicuna-vllm.md).

The default dataset is `data/vicuna13b-test.jsonl` (first-turn), because that
is the file on the node now ([node-discrepancies.md](node-discrepancies.md)).

## Run it

```bash
source .venv-vllm312/bin/activate
python serving_tests/poisson.py --prompts uniform --sync
python serving_tests/poisson.py --prompts varied --sync
```

Each command runs every rate in `--rates` (default 1.0, 2.0 and 2.5 req/s),
with a fresh server per rate and 300 measured requests per rate. At 2 req/s
that's about 2.5 minutes per rate, plus model loading.

To compare the lease scheduler (fork only, sync only):

```bash
python serving_tests/poisson.py --prompts varied --sched lease-mlp --sync
```

**Choosing rates.** At low load nothing queues and every configuration looks
the same, so include rates near capacity. A rough ceiling: about 23 ms per
decode step at 16 requests (from the closed-batch runs) gives about 700 output
tokens/s. At 256 tokens per request, that's about 2.7 req/s. Calibrate on the
node: raise the rate until TTFT climbs sharply or preemptions appear, then keep
a few rates below that point.

Other options: `--num-prompts`, `--output-len`, `--max-num-seqs` (default 16),
`--seed`, `--out` (default `runs/poisson`), `--port`, `--tag`,
`--step-timing-hook`. Run `python serving_tests/poisson.py --help` for the full
list.

## Outputs

In `runs/poisson/` (or `--out`):

| File | Contents |
|---|---|
| `summary.csv` | One row per run and prompt class, rebuilt from every run's summary on each invocation |
| `<name>.summary.json` | Overall and per-class latency, throughput, preemptions, dataset hash |
| `<name>.json` | `vllm bench serve` result with per-request detail |
| `workloads/<spec>-n<N>-s<seed>.jsonl` | The selected prompts, with their class |
| `<name>.server.log`, `<name>.bench.log` | Server and client output |
| `<name>.steps.jsonl` | Raw engine step timings |
| `<name>.preemptions.txt` | Preemption count from the server's metrics |
| `plots/<name>/` | Latency plots from `scripts/plot_vllm_results.py` |

Run names look like `poisson-varied-r2-sync` or
`poisson-varied-r2-sync-lease-mlp`.

## Reading the results

Each class (`all`, `uniform`, `short`, `long`) reports mean, p50 and p99 of:

| Metric | Meaning |
|---|---|
| TTFT | Time to first token: queueing plus prefill |
| TPOT | Per request: (latency − TTFT) / (output tokens − 1) |
| ITL | Every gap between consecutive tokens, pooled over requests |
| E2E | Whole-request latency |

What to look for:

- **Compare `uniform` with `varied` at the same rate.** The varied runs should
  show higher ITL p99 and TPOT, from prefill chunks landing between tokens.
- **In `varied`, compare `short` with `long`.** Long prompts have higher TTFT
  because their prefill is longer. Short prompts can still see higher ITL when
  long prompts' prefill shares their steps.
- **Check `preemptions`.** A nonzero count means the KV cache ran out; latency
  then also includes recompute.
- **The two workloads' mean prompt lengths differ** (about 64 tokens for
  uniform, more for varied). Total prefill work differs too, not only its
  variance.
