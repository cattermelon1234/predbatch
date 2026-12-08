# Closed-batch baseline and step timing

**Goal:** measure vLLM's per-step overhead when the scheduler has nothing to
decide. N requests arrive at once, all fit in one batch, and nothing else
arrives. There is no queueing and no preemption.

Environment problems found along the way are in
[node-discrepancies.md](node-discrepancies.md).

## Background

- **Existing baseline:** `runs/vicuna-baseline/`, made with the commands in
  [vicuna-vllm.md](vicuna-vllm.md): open-loop, Poisson 2 req/s, 200 prompts,
  `--max-num-seqs 16`.
- **vLLM batches per iteration (Orca-style):** it rebuilds the batch on every
  step. `EngineCore.step()` runs `schedule()` → one forward pass →
  `update_from_output()`. Requests join and leave between steps.

## Run it

```bash
source .venv/bin/activate   # built by scripts/setup_node.sh
python serving_tests/closed_batch.py                 # N=16, cap 512, async
python serving_tests/closed_batch.py --sync          # --no-async-scheduling
python serving_tests/closed_batch.py --n 8 --cap 1024
```

Other options: `--dataset`, `--out` (default `runs/closed-batch`), `--port`,
`--tag` (suffix for output names), `--kv-tokens`, `--allow-preempt`. Run
`python serving_tests/closed_batch.py --help` for the full list.

**Stock vLLM 0.34.0** (the version `runs/vicuna-baseline` used) is in the
outer venv. Its source has no timer, so it gets one through a hook:

```bash
source /lambda/nfs/ese6800/.venv-vllm/bin/activate
python serving_tests/closed_batch.py --tag stock034 --step-timing-hook --port 8100
python serving_tests/closed_batch.py --tag stock034 --step-timing-hook --port 8100 --sync
```

`predbatch/vllm/` is **not** stock. It is a clone of the fork at the same
commit as `third_party/vllm`.

**Lease scheduler (fork only).** `--sched lease-mlp` runs our
`LengthAwareScheduler` with the trained MLP length predictor, the same setup
as `lease-mlp` in `run_lease_replay.sh`. With `--sync` it runs the synchronous
`LengthAwareScheduler`; without it, the `AsyncLengthAwareScheduler`:

```bash
source .venv/bin/activate   # built by scripts/setup_node.sh
python serving_tests/closed_batch.py --sched lease-mlp --sync
```

Compare it with the fork's `closed-n16-cap512-sync` run. In a closed batch the
lease scheduler has nothing to reorder, so `schedule_ms` and `update_ms` show
only its added cost. The MLP runs in the model runner, so its cost appears in
`execute_ms` and `wait_ms`, not in the scheduler columns. `--lease-iters`
(default 8) and `--predictor` override the lease length and checkpoint. Outputs
are named `...-sync-lease-mlp`.

**Int4 (AWQ) weights.** `closed_batch_int4.py` runs the same closed batch on
the 4-bit AWQ build of Vicuna-13B
([TheBloke/vicuna-13B-v1.5-AWQ](https://huggingface.co/TheBloke/vicuna-13B-v1.5-AWQ),
about 7 GB instead of 26 GB). Decode is bound by reading weights, so int4 steps
should be faster on the GPU while the CPU work per step stays about the same,
so the scheduler's and CPU's share of each step grows. Everything else is
identical; the AWQ repo ships the same Llama-2 tokenizer files, so token IDs
match:

```bash
source scripts/node_env.sh && source .venv/bin/activate
python serving_tests/closed_batch_int4.py --sync --tokenizer-mode slow
python serving_tests/closed_batch.py --sync --tokenizer-mode slow --tag fp16   # to compare
```

The first run downloads the weights into the shared Hugging Face cache (no
login needed). Runs are named `...-int4-awq`, and each summary records the
model and tokenizer it used. Compare `scheduler_share`, `cpu_share` and
`wall_ms_per_executed_step` in the two `summary.json` files.

The script:

1. Takes the first N prompts. It refuses to run if they could overflow the KV
   cache (14,080 tokens on the A100-40GB). The largest safe N is 16 at cap
   512, 12 at cap 1024, and 4 at cap 2048.
2. Starts the server with the baseline flags, except `--max-num-seqs N`, and
   turns the timer on.
3. Sends all N at once (`--request-rate inf --max-concurrency N`).
4. Checks that preemptions are 0, then writes the timing summary and plots.
5. Writes `<name>.summary.json`, which combines client latency (TTFT, TPOT,
   ITL and end-to-end; mean, p50 and p99) with engine overhead per executed
   step (wall, scheduler and all-CPU time, and their share of wall time). It
   prints both, and rebuilds `summary.csv` with one row per run in `--out`.

## What was added

| File | What it does |
|---|---|
| `serving_tests/closed_batch.py` | Runs one configuration end to end |
| `serving_tests/common.py` | Server, client, scheduler-option and summary helpers shared by every evaluation ([serving-tests.md](serving-tests.md)) |
| `third_party/vllm/vllm/v1/engine/step_timing.py` | Per-step timer |
| `third_party/vllm/vllm/v1/engine/core.py` | Turns the timer on and closes it at shutdown |
| `serving_tests/summarize_step_timing.py` | Summarizes the timer output |
| `serving_tests/step_timing_hook/sitecustomize.py` | Adds the timer to an unmodified vLLM |
| `tests/test_natural_lengths.py`, `tests/test_slo.py` | Offline checks of the parts that could fail silently (oracle lengths, SLO math) |

### Timer

The timer is on when `VLLM_STEP_TIMING_PATH` is set. It writes one JSON line
per engine step:

| Field | Measures |
|---|---|
| `schedule_ms` | `scheduler.schedule()` |
| `update_ms` | `scheduler.update_from_output()` |
| `execute_ms` | CPU input prep and kernel launch |
| `sample_ms` | Async: dispatch only. Sync: blocks on the GPU |
| `wait_ms` | Waiting for the model output |
| `gap_ms` | Engine loop time between steps |

With async scheduling, one batch's phases can land in different records.

**Hook for unmodified vLLM:** `--step-timing-hook` puts
`serving_tests/step_timing_hook` on the server's `PYTHONPATH`. Python then runs its
`sitecustomize.py` at startup in every process, including the EngineCore
subprocess. When `vllm.v1.engine.core` is imported, the hook wraps
`EngineCore.__init__` to attach the same `StepTimer` (loaded by file path
from `third_party/vllm`), and wraps `shutdown` to flush it. If the engine
already has a timer, as the fork does, nothing is added. No vLLM files are
changed. The server log shows `[step_timing_hook] attached StepTimer ...`.

### Summary script

```bash
python serving_tests/summarize_step_timing.py runs/closed-batch/<name>.steps.jsonl
```

It summarizes only the measured run and skips the warmups. It reports
per-phase totals and percentiles, plus totals for scheduler time, CPU time and
GPU wait.

## Results (N=16, cap 512)

16/16 requests succeeded and there were 0 preemptions in both runs.

| Per step | async | sync |
|---|---|---|
| `schedule` + `update` | 0.27 ms (1.2%) | 0.23 ms (1.0%) |
| `execute` dispatch | 1.04 ms | 1.00 ms |
| **Wall time** | **22.06 ms** | **23.12 ms** |
| TPOT p50 | 22.4 ms | 23.8 ms |
| Throughput | 290 tok/s | 239 tok/s |

**Takeaways**

- The scheduler is cheap: about 0.25 ms per step, about 1% of wall time.
- The model runner's CPU prep costs more: about 1 ms per step.
- Async scheduling hides about 1 ms per step (4.5%).
- Compare per step, not per run. The two runs' outputs differed slightly, so
  their step counts differ (430 vs 513).
- The batch shrinks as requests finish (lengths 4–427 tokens). Use
  `--ignore-eos` to hold it at N.

### Stock vLLM 0.34.0 vs the fork

Same setup (N=16, cap 512). Each stock run: 16/16 requests, 0 preemptions.

| Per step | stock async | fork async | stock sync | fork sync |
|---|---|---|---|---|
| `schedule` + `update` | 0.38 ms | 0.27 ms | 0.32 ms | 0.23 ms |
| `execute` dispatch | 1.12 ms | 1.04 ms | 1.09 ms | 1.00 ms |
| **Wall time** | **22.05 ms** | **22.06 ms** | **23.40 ms** | **23.12 ms** |
| TPOT p50 | 22.3 ms | 22.4 ms | 24.0 ms | 23.8 ms |
| Throughput | 263 tok/s | 290 tok/s | 244 tok/s | 239 tok/s |

- Stock's scheduler takes about 0.1 ms more per step (0.32–0.38 vs
  0.23–0.27 ms). That is still under 2% of wall time.
- Wall time per step is the same within about 1%. The fork's changes do not
  slow down plain FCFS steps.
- The fork is based on a later upstream commit (`87d2ad0e7e`, reported as
  `0.34.1rc1.dev337`), so differences can come from upstream changes as well
  as the fork's own.
- Throughput differs mostly because outputs differ (2,760–2,980 tokens), so
  compare per-step numbers.

## Next

- Rerun with `--ignore-eos` and sweep N.
- Run the lease scheduler as a closed batch (`--sched lease-mlp --sync`) and
  add its numbers here.
- Use the timer in open-loop runs (`run_lease_replay.sh`).
- Rerun after any rebuild of `third_party/vllm`.
