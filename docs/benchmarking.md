# Benchmark interpretation

Historical simulator reference: the simulator implementation has been temporarily removed. The current stock-vLLM baseline instructions are in [the A100 run guide](vicuna-vllm.md). Simulator commands and profiles discussed below are retained as research notes.

## Run design

Start with a pilot and sweep request rates around the point where queueing grows. Use independent trace seeds and replay each exact trace across all policies. Keep tokenization, output lengths, cache settings, timing model, capacities, measurement windows, and SLOs fixed within a comparison.

Run both cache-on/off and uniform/hotset traffic experiments. Cache benefits depend on actual token-identical prefixes; independent draws from a large corpus do not necessarily produce substantial reuse. Every simulation starts with a cold cache. To measure warm-cache behavior, generate a warmup segment and set a later measurement start.

Oracle length scheduling can hurt some metrics under batching and cache interactions. Treat the result as an observation, not a reason to alter the simulator to guarantee a speedup. Under low load, request throughput follows arrival rate. The useful capacity comparison is the largest offered load maintaining declared SLOs and a stable backlog.

## Windows and censoring

Default runs drain all requests. Default throughput is computed over time zero to the final completion, including initial idle time. This finite-trace metric includes drain effects; it is not automatically steady-state capacity.

With `measurement_start_s` and `measurement_end_s`:

- Throughput counts token emissions and request completions inside the time interval.
- Latency statistics use requests arriving inside that interval and allow their completions during drain.
- E2E and TPOT require completed requests. TTFT and initial queue time use all cohort requests where those observations exist.
- Unfinished counts remain explicit; never compare completion-only percentiles without checking them.
- A one-token response has no TPOT sample and meets the TPOT portion of an SLO vacuously.

Without an explicit measurement end, the final completed batch is included. An explicit window is half-open: `[start, end)`. An explicit future end includes idle time if all work finishes earlier. A hard `stop_at_s` truncates observation; tokens from a batch that has not finished by the cutoff are not emitted. Reports distinguish requests that have not arrived by the cutoff from unfinished requests in the full input trace.

## Metrics

- E2E: completion time minus intended arrival.
- TTFT: first emitted token time minus intended arrival.
- Initial queue time: first scheduled time minus intended arrival.
- TPOT: `(completion - first token time) / (output tokens - 1)`.
- ITL: time between successive output emissions, including scheduling interruptions.
- Goodput: completions per second in the reporting window satisfying all configured TTFT, TPOT, and optional E2E thresholds.
- SLO attainment: completed, SLO-satisfying arrival-cohort requests divided by all arrival-cohort requests, including unfinished ones.

Quantiles use linear interpolation. Per-request TPOT and per-token ITL have different populations. Prefix-hit counters count the eligible tokens queried at admission/re-admission, including preemption retries. Cache metrics are simulator definitions, not exact Prometheus equivalents.

## Execution-cost profiles

`examples/timing-profile.json` illustrates the schema; its values are fabricated examples. Replace it with actual observations before claiming calibrated timing. Pass the profile with `--profile` or `timing.profile_path` in TOML.

Measure representative pure-prefill, pure-decode, mixed, and recomputation batches over the tested batch/context ranges. Record hardware, model revision, dtype, engine version, kernels, caching, and timing methodology. Work descriptors are defined in `BatchWork`. Validate interpolation error on held-out measurements and avoid extrapolating outside measured regimes.

Synthetic scheduling noise and repeated arrival seeds measure robustness to workload assumptions. They do not quantify real GPU measurement variability.

## Later vLLM validation

The repository currently provides a CPU simulator and an offline Transformers collector/head. For a live vLLM comparison:

1. Pin the vLLM commit and establish a stock streaming baseline.
2. Replay the same prompts, arrivals, and generation settings; let normal termination occur.
3. Add compact head predictions to the worker-to-scheduler result path.
4. Compare stock, modified FCFS, FCFS-plus-head, and predictive scheduling.
5. Account for async overlap, transfer/synchronization costs, output differences, failures, and client-side queueing.

See [vLLM benchmark guidance](https://docs.vllm.ai/en/latest/benchmarking/cli/) and [PLAN.md](../PLAN.md).

