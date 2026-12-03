# Additional Vicuna serving experiments

Use the [Lambda setup](lambda-node.md) and an idle A100. These runs use
the same bundled vLLM as the [INT4 study](quantized-decode.md).

## Shuffled prediction control

We permute the 200 forecasts logged by the original MLP lease run with
seed 6800. The permutation preserves their distribution and assigns every
prompt another prompt's score. The live MLP still runs. After prefill,
the scheduler uses the assigned total minus emitted tokens as its usual
remaining-length score. The prefill rule and eight-step lease are
shared with the original MLP run. The audit verifies every assignment.

| Policy | Output tok/s | p95 TTFT (s) | p95 TPOT (ms) | Mean completion (s) |
| --- | ---: | ---: | ---: | ---: |
| Stock FCFS | 361.41 | 3.426 | 33.43 | 9.19 |
| MLP lease | 368.76 | 0.205 | 41.86 | 9.20 |
| Shuffled MLP lease | 363.23 | 0.341 | 118.35 | 11.72 |

The shuffled control retained most of the first-token latency gain.
It recorded 383 preemptions across 143 requests, versus 261 across 91
requests with real predictions. One 26-token reply assigned a forecast
of 717 had an 85 ms TTFT and a 29.4 s gap later in the stream. The
p95 TPOT statistic reflects such pauses. The trial used the same 200
prompts and arrival seed as the original live benchmark. Twelve output
lengths changed relative to the original MLP run, so this is single-run
live evidence.

[Comparison CSV](../runs/lease-shuffle-2026-12-02/summary.csv) ·
[Audit](../runs/lease-shuffle-2026-12-02/lease-mlp-shuffled.shuffle-audit.json) ·
[Per-request metrics](../runs/lease-shuffle-2026-12-02/lease-mlp-shuffled.json)

Run only the new arm from the prepared Lambda checkout. The original
MLP prediction log and both reference results live in
`runs/lease-replay-any-turn/`. Use a fresh output directory for
another trial.

```bash
source scripts/node_env.sh
source .venv/bin/activate
flock -n runs/.kv-admission-overnight.lock env \
  BASELINE=runs/lease-replay-any-turn/fcfs-sync.json \
  OUT=runs/lease-shuffle REPLAY_RESUME=1 REPLAY_SUMMARY_ONLY=1 \
  bash scripts/run_lease_replay.sh lease-mlp-shuffled
```

## FP16 grouped decode repeats

The FP16 study uses live generation at 2 offered requests/s. Each of
the 12 policies completed 200 requests for each seed (42, 43, 44).
Fixed 16 increased throughput by 1.6–2.3% relative to stock within each
seed. Fixed 8 had the highest average throughput, influenced by seed
42's outlier. Adaptive SJF had consistently lower p95 TTFT alongside
higher p95 TPOT. The aggregate charts combine per-seed metrics. The
p95s are computed within each seed before taking a mean or median.

[Mean plot](../runs/fp16-grouped-decode-2026-12-02/decode_tradeoff.png) ·
[Median plot](../runs/fp16-grouped-decode-2026-12-02/fp16-median-scatter.png) ·
[Per-seed plot](../runs/fp16-grouped-decode-2026-12-02/fp16-scatter-by-seed.png) ·
[Per-seed CSV](../runs/fp16-grouped-decode-2026-12-02/by-seed.csv) ·
[Aggregated CSV](../runs/fp16-grouped-decode-2026-12-02/aggregated-by-policy.csv)

```bash
RATES=2.0 REPLAY_SEEDS="42 43 44" OUT=runs/fp16-repeats \
  bash scripts/run_decode_step_experiment.sh benchmark
```

All cases use a fresh server and the original English any-turn test
workload. The launcher verifies its hash and validates completion before
aggregating. FP16 and INT4 use different adaptive rules and generation
protocols. Assess differences within each benchmark.

## Exact-replay KV admission and SJF ranking

The overnight KV run used 600 requests at 4 offered requests/s, seeds
42–44, and 128 or 192 KV blocks. At 128 blocks the MLP reservation
reduced recomputed tokens by 82.3% while lowering output throughput by
2.67%. SJF ranking compared shortest prefix, shortest predicted
remaining decode length, and their sum. Prefix ranking gave the lowest
p95 TTFT and decode ranking gave the lowest p95 TPOT.

```bash
bash scripts/run_kv_admission_overnight.sh --plan
bash scripts/run_kv_admission_overnight.sh run
bash scripts/run_sjf_score_replay.sh
```

[KV admission CSV](../runs/kv-admission-overnight-2026-12-02/by-policy.csv) ·
[SJF score CSV](../runs/sjf-score-replay-2026-12-02/summary.csv)

The INT4 repeat launcher `scripts/run_awq_arrival_seed_repeats.sh`
prepares a separate output directory and runs the original nine policies
for seeds 43 and 44. It expects the verified token tape and a model path
file under `runs/decode-step-awq/`. Use the local pinned AWQ snapshot
path in `model-path.txt`. Run with `--plan` to inspect the matrix.
The archived INT4 serving results are from seed 42.
