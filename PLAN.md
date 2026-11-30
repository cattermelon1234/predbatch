# Predictive Length-Aware Request Scheduling

## Active experiment

1. Measure the stock vLLM baseline.
2. Build the vLLM activation dataset on Lambda persistent storage. Use every
   eligible turn from English LMSYS conversations labeled `vicuna-13b`. Preserve
   full prefixes, make one causal prefill pass per conversation, and label each
   turn with the retokenized historical assistant response length. Use frozen,
   unquantized Vicuna-13B-v1.5. Split 80/10/10 by conversation and first-prompt
   token hash, with prior benchmark prompts held out.
3. Train and evaluate a single post-prefill output-length prediction head on
   final-layer hidden states. Validate on held-out actual serving lengths too.
4. Use that prediction in a vLLM scheduler decision under resource contention.
5. Benchmark stock and custom scheduling with the same serving configuration,
   request workload, hardware, and warmup protocol.

Start at the [Lambda smoke checkpoint](docs/lambda-extraction.md).
See the [stock vLLM guide](docs/vicuna-vllm.md) for the serving baseline.

## Historical research design

The simulator, target-generated training corpus, and repeated decode-time
prediction discussed below belong to the earlier design. The active sequence
above skips CPU simulation and uses a single prediction per request. The
benchmark controls and overhead ablations below still apply.

## Objective

Benchmark stock vLLM request serving against a scheduler that uses a lightweight head on language-model hidden states to predict remaining output length.

Develop in this order:

1. CPU-only trace simulation.
2. Target-model generation and activation collection.
3. Training and offline evaluation of a small length predictor.
4. Replay of learned predictions through the CPU simulator.
5. Optional integration into a pinned vLLM version.
6. Serving benchmarks for throughput, p95 latency, and SLO goodput.

The first milestone is a scheduling simulator, not language-model inference on CPU. Hardware, model, and compute budget remain configurable until selected.

## Key Experimental Constraints

- Hidden states become available only after model execution. A post-prefill head can guide subsequent decode scheduling, but cannot directly rank requests that have never run.
- Scheduling can improve latency without improving raw token throughput. Under light load, completed requests/sec follows arrivals. Measure maximum sustainable load and SLO goodput to establish capacity gains.
- Reordering active requests changes little if all of them fit in every decode iteration. The experiment must identify the constrained resource and the scheduling decision being changed.
- CPU simulation results are simulated results. Calibrate the simulator with GPU measurements before using it to estimate serving performance.
- Predict request completion under the serving configuration. Natural EOS length and length capped by a token budget are different targets.

## 1. Prepare a Reproducible LMSYS Workload

Use [lmsys/lmsys-chat-1m](https://huggingface.co/datasets/lmsys/lmsys-chat-1m). Access requires accepting the dataset conditions.

Start with the first user turn from each conversation. Add conversation prefixes as a separate experiment later. Recorded assistant response lengths are useful for initial simulation, but are not ground-truth lengths for the chosen serving model because the dataset combines conversations from multiple models.

Preparation:

- Tokenize with the target model's tokenizer and chat template.
- Deduplicate prompts and split by conversation/deduplication group before collecting activations.
- Preserve the natural length distribution; document filtering and context-limit exclusions.
- Keep training, validation, and final benchmark prompts separate.
- Generate explicit arrival schedules: Poisson arrivals first, then bursts. Treat them as workload assumptions rather than reconstructed LMSYS traffic.
- Save dataset revision, tokenizer/model revisions, preprocessing settings, seeds, and request identifiers.

Begin with a small pilot. Depending on compute, expand toward 20–50k training prompts and a held-out benchmark of roughly 10k requests.

**Deliverables:** versioned request manifest, fixed splits, token-length distributions, and arrival traces.

## 2. Build the CPU Scheduling Simulator

Implement two levels of simulation:

| Simulator | Purpose |
| --- | --- |
| Simple single-server job model | Check correctness and sensitivity to prediction errors |
| Continuous-batching model | Explore prefill/decode budgets, concurrent requests, KV capacity, and preemption costs |

The continuous-batching model should track arrivals, chunked prefill, emitted tokens, resident KV state, decode eligibility, completion, and prediction availability. Start with transparent configurable costs and normalized work units. Calibrate costs from GPU measurements later.

Compare these policies:

- FCFS.
- Round-robin or another fair token-service policy.
- Scheduling using a simple prompt-length-based predictor.
- Predicted shortest-job-first using one initial prediction.
- Predicted shortest-remaining-processing-time with periodic updates.
- Oracle versions using actual lengths as reference baselines.
- A prediction-free attained-service or MLFQ policy.

Sweep prediction error, systematic underprediction, refresh intervals, offered load, and resource limits. Determine how accurate the predictor must be before it helps.

Correctness and sanity checks:

- Requests cannot run before arrival.
- Policies cannot consume hidden-state predictions before those features would exist.
- Token, sequence, and KV limits are respected.
- Work and token counts are preserved across policies.
- Completion, cancellation, and preemption release resources correctly.
- A fixed-rate single server does not gain total drain throughput merely by reordering identical work.
- Reordering has little effect when every active decode request fits in every iteration.

Measure simulator wall-clock policy overhead separately from simulated request latency.

**Deliverable:** CPU-only comparison of latency, fairness, scheduling overhead, and sensitivity to prediction quality.

## 3. Collect Target-Model Traces and a Stock vLLM Baseline

When inference hardware is available, pin a small dense instruction model and a vLLM commit. Generate responses to the prepared LMSYS prompts with fixed decoding settings.

Record actual generated token counts, finish reasons, and serving configuration. Allow normal termination in the main experiment. Forcing each request to generate its historical response length would remove the behavior the predictor is intended to learn.

Start with greedy decoding for easier debugging; add stochastic decoding later. Cap-limited responses have exact served lengths, but their natural EOS lengths are censored. Keep those targets distinct.

Establish the stock vLLM serving baseline before modifying its scheduler. Fix model, precision, context limit, token budget, concurrency limits, caching, and decoding settings across comparisons.

Measure prefill and decode costs across representative batch sizes and context lengths to calibrate the CPU simulator.

**Deliverables:** target-generated traces, stock serving results, and a measured prefill/decode cost model.

## 4. Train a Frozen-Model Remaining-Length Head

Predict remaining output tokens rather than an exact future EOS position. At a precisely aligned checkpoint after `t` emitted tokens, use:

```text
remaining_tokens = served_output_length - t
```

Define feature timing explicitly so the predictor never sees tokens or states beyond the checkpoint. Record the exact state position and emitted-token count for every training example.

### Feature Ablations

| Features | Purpose |
| --- | --- |
| Prompt length, emitted length, remaining token budget | Cheap reference baseline |
| Final-layer hidden state at the current position | Main proposed approach |
| Hidden state plus termination probability/logit summaries | Test whether immediate generation uncertainty adds value |
| A few selected layers at the current position | Test whether intermediate representations help |
| A short history of recent states or predictions | Test whether generation progress helps more than extra layers |

Begin with a linear probe and a small two-layer MLP, approximately 64–256 hidden units, while keeping the language model frozen. Train on `log1p(remaining_tokens)` with a robust loss. Add quantile predictions or a small distribution over remaining-length bins if uncertainty helps scheduling.

Sample checkpoints at prefill completion and selected decode positions instead of saving every layer at every token. Weight examples by request so long responses do not dominate simply because they provide more checkpoints.

Prefer hidden states to full vocabulary logits initially because they are more compact inputs. EOS probability can be a useful feature, but one-step EOS probability alone does not describe the whole remaining-length distribution. Account for all configured termination tokens and stop conditions.

Evaluate:

- Token MAE and relative error by length bucket.
- Pairwise ordering accuracy and rank correlation.
- Uncertainty calibration, if predicting distributions or quantiles.
- Head latency, memory, and feature-extraction overhead.
- Downstream scheduling performance.

Include a ranking-loss variant if regression accuracy does not translate into good scheduling decisions.

Relevant work:

- [When Will the Tokens End? Graph-Based Forecasting for LLMs Output Length](https://aclanthology.org/2025.acl-srw.61/): multiple-layer hidden-state forecasting.
- [Predicting LLM Output Length via Entropy-Guided Representations](https://arxiv.org/abs/2602.11812): static and progressive prediction from internal representations.
- [Efficient LLM Scheduling by Learning to Rank](https://arxiv.org/abs/2408.15792): ranking as a scheduling objective.

**Deliverables:** trained heads, feature/loss ablations, prediction metrics, and measured predictor overhead.

## 5. Replay Learned Predictions Through a Deployable Policy

Separate the scheduling decisions:

- Before prefill: use FCFS or a cheap prompt-only predictor.
- After prefill: use hidden-state predictions to select among eligible requests.

Compare a static post-prefill estimate with updates every 16 or 32 generated tokens initially. Between updates, decrement the estimate as tokens are emitted. If a request outlives its estimate, refresh it or use a conservative fallback.

Add aging, a maximum-wait safeguard, and a minimum service quantum. Shortest-remaining-time scheduling can otherwise repeatedly defer long requests.

Charge the simulation for:

- Predictor execution.
- Score transfer and scheduling decisions.
- KV memory retained by paused requests.
- Eviction and recomputation when KV cannot remain resident.

Test constrained token budgets and admission decisions so there is an actual scheduling choice. Account for the memory cost of prefilling extra candidates.

**Decision gate:** proceed to serving integration if learned predictions produce meaningful latency or goodput gains over FCFS and the stronger prediction-free policy after accounting for overhead and fairness costs. Select numerical acceptance thresholds using pilot measurements before evaluating the final held-out benchmark.

## 6. Integrate into a Pinned vLLM Version

Current vLLM exposes FCFS/priority policies and a custom scheduler-class mechanism, but warns that the custom scheduler interface is not public or compatibility-stable. Pin the commit and inspect its implementation before modifying it. See [vLLM scheduler configuration](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py).

Implementation sequence:

1. Add a scheduler adapter that consumes externally supplied scores to validate policy behavior.
2. Run the trained length head beside the language model on the GPU.
3. Return compact predictions and checkpoint identifiers to the CPU scheduler.
4. Apply scores to the selected admission/decode decisions.
5. Add periodic refresh, stale-score handling, cancellation cleanup, and fairness safeguards.

Preserve asynchronous execution where possible. Measure synchronization introduced by prediction transfer. Avoid copying full hidden states to the CPU every iteration.

Benchmark these configurations separately:

| Configuration | Purpose |
| --- | --- |
| Stock vLLM | Reference serving performance |
| Modified scheduler using FCFS | Isolate scheduler integration overhead |
| FCFS with the predictor enabled | Isolate predictor overhead |
| Predictive scheduling | Measure the complete method |

**Deliverable:** a reproducible serving implementation with isolated overhead measurements.

## 7. Benchmark Latency, Capacity, and Fairness

| Metric | What it establishes |
| --- | --- |
| Completed requests/sec | Request throughput |
| Output tokens/sec | Generation throughput |
| End-to-end latency mean and p50/p95/p99 | Completion experience |
| TTFT p50/p95/p99 | Queueing and initial response |
| TPOT and inter-token latency | Streaming speed and stalls |
| SLO goodput | Requests/sec satisfying declared latency targets |
| Latency by output-length bucket | Whether gains penalize long requests |
| Queue depth, KV usage, preemptions, recomputation | Explanation of performance changes |
| Head and scheduler execution time | Cost of the method |

Use a streaming client based on `vllm bench serve`, with a workload adapter if necessary. The [vLLM benchmark documentation](https://docs.vllm.ai/en/latest/benchmarking/cli/) describes arrival rates, burstiness, concurrency limits, and client queue measurements.

Benchmark protocol:

- Run open-loop load sweeps below, near, and above stock saturation.
- Run a separate saturated concurrency sweep.
- Reuse request manifests, arrival traces, and seeds across policies.
- Include warmup, steady measurement, and drain periods with explicit measurement boundaries.
- Measure latency from intended arrival where client-side queueing would otherwise hide overload; retain actual send timestamps as well.
- Report unfinished requests, timeouts, failures, and backlog growth so leaving long requests behind cannot appear as a performance gain.
- Use several independent runs and confidence intervals.
- Declare SLO thresholds before the final comparison.
- Check generated-length distributions and output agreement: altered batching can change generation and therefore the amount of work performed.

**Deliverables:** latency-versus-load curves, throughput and goodput curves, predictor ablations, overhead breakdowns, and fairness results.

## First Implementation Milestone

Build the data adapter, CPU simulator, baseline policies, prediction-error sweeps, correctness checks, and a reproducible report first.

This milestone should answer:

1. Which constrained scheduling decisions offer useful gains?
2. How accurate must a predictor be?
3. How often should predictions be refreshed?
4. How much overhead can the method tolerate?
5. What fairness safeguards are needed?

Use those findings to scope activation collection and training before investing in vLLM modification.
