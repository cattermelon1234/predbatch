# Simulator architecture and assumptions

Historical design reference: the simulator implementation has been temporarily removed. The following describes the previous simulator, not currently available commands. For the active stock-vLLM workflow, see [the A100 run guide](vicuna-vllm.md).

## Event loop

The engine tracks a virtual clock. Requests arrive at the timestamps in a saved trace. Idle time jumps directly to the next arrival. No wall-clock sleep is used.

At each scheduling boundary:

1. Enqueue all arrivals up to the current time.
2. Admit waiting requests up to the resident-request limit and attach reusable prefix blocks.
3. Prioritize decode work; fill remaining token/sequence budget with chunked prefills or recomputation.
4. Reserve physical KV blocks. When necessary, preempt unscheduled requests, choosing the worst policy score. Work already selected for this batch is protected.
5. Compute one duration for the entire selected batch.
6. Advance virtual time. Arrivals during execution cannot join that batch.
7. Commit computed tokens and newly reusable full blocks, emit output tokens, finish requests, and release their active block references.

The first output token is produced when prefill completes. Each ordinary decode step processes one previously emitted token and produces the next output token. A request with input length P and served output length L executes P + L - 1 tokens without cache hits or recomputation. This convention avoids charging a redundant decode pass for the first output token.

## State and capacity

Waiting/running are implementation states; a running request can still have prefill or recovery work. `max_running` bounds residency, `max_sequences` bounds requests selected in a batch, and `max_batched_tokens` bounds total scheduled tokens. Each request emits at most one token per iteration. The minimum decode service quantum is one token.

KV storage is block-based and has a hard physical capacity. Full block hashes include the complete preceding token-block chain, so identical suffixes following different prefixes do not collide. Only completed blocks are published. Multiple owners can reference the same full block. Partial blocks remain private. Idle blocks are evicted in LRU order; live blocks cannot be evicted. Simultaneous cold computations can retain duplicate physical blocks, with one canonical prefix lookup entry.

When output token IDs are available, computed generated-token blocks can be reused as part of a later request's input. When only an output length is supplied, reusable keys cover the known prompt tokens; decode still consumes physical blocks. Prefix hits are restricted to leave at least one context token for a forward pass, because the KV cache alone does not contain final logits or predictor hidden states.

Preemption releases active references, preserves emitted outputs, and returns the request to waiting. Re-admission can reuse surviving cached blocks; missing context is recomputed. Executed recomputation is counted separately. A request that cannot fit alone is rejected rather than allowed to deadlock. Physical allocation and scheduling are simplified approximations of a pinned vLLM implementation, not source-equivalent behavior.

## Policies

All policies use the same resource accounting and decode-first batching structure.

| Policy | Ordering signal |
| --- | --- |
| `fcfs` | Original arrival |
| `round-robin` | Last service time |
| `las` | Number of emitted output tokens |
| `prompt-length` | Observable input token count |
| `oracle-sjf` | Actual total output length, including before prefill |
| `oracle-srtf` | Actual remaining output length, including before prefill |
| `predicted-sjf` | Initial post-prefill prediction; untouched/missing predictions fall back to FCFS |
| `predicted-srtf` | Latest causally available prediction, decremented by subsequent output progress |

Oracle policies have more information and earlier access than the hidden-state policies. They are reference experiments, not deployable hidden-state baselines. Their token-count objective is not guaranteed to optimize all metrics under batching, variable costs, and cache interactions.

`aging_s` discounts length/service scores after waiting without service. `max_wait_s` promotes requests within their scheduling phase; decode-first behavior can still delay prefill under a fully occupied token budget. These are practical fairness controls, not a formal starvation bound. Missing checkpoint coverage is reported in run counters.

## Time model

The default analytic batch cost is:

```text
fixed overhead
+ prefill_token_s * prefill tokens
+ decode_token_s * decode tokens
+ prefill_attention_pair_s * sum of causal attention lengths in prefill chunks
+ decode_context_token_s * sum of scheduled decode context lengths
+ configured scheduler cost
+ configured prediction cost * newly used prediction checkpoints
```

An optional measured-profile JSON supplies work descriptors and execution durations instead. Exact descriptors reproduce measured values; other points use inverse-distance interpolation among the nearest four points in log work space. Extrapolation is approximate, so profile the actual region of interest and keep the analytic/profile provenance in reports.

Optional lognormal timing noise has configured coefficient of variation and unit mean. It perturbs batch execution, not independently assigned request completion times. Leave it at zero for the initial controlled comparisons. Actual Python scheduling wall time is reported separately and is not silently charged as GPU execution time.

## Fidelity limits

The current engine models one serial execution stream. It does not model asynchronous CPU/GPU overlap, CUDA graphs, kernel-specific effects, speculative decoding, distributed execution, network/HTTP overhead, scheduler batching delays, or multi-turn session dependencies. Prefix caching stores token-derived identities and capacity accounting, not tensors. Measured timing alone does not make all scheduler behavior equivalent to vLLM.

For measured serving throughput/p95, replay the same workload through an actual pinned vLLM server and add a live predictor/scheduler adapter. This repository does not yet modify vLLM.

References: [vLLM architecture](https://docs.vllm.ai/en/latest/design/arch_overview/), [prefix cache design](https://docs.vllm.ai/en/latest/design/prefix_caching/), [chunked prefill](https://docs.vllm.ai/en/latest/configuration/optimization/).

