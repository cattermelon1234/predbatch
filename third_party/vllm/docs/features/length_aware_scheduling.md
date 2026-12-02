# Length-aware lease scheduling

## Oracle benchmarks without trained weights

To evaluate the scheduler before training an MLP, replace `predictor_checkpoint`
with `oracle_accuracy` in `additional_config.length_aware_scheduler`. Set
`oracle_seed` for reproducible per-request errors. With probability
`oracle_accuracy`, the estimate equals the supplied true output length;
otherwise it is half (rounded upward) or twice that length. Incorrect estimates
are not clamped to `max_tokens`: on synthetic fixed-length requests, such a clamp
would turn overestimates into correct guesses. A one-token request is overestimated
on every miss so that a miss cannot round back to the truth.

Supply `length_aware_oracle_length` and a stable `length_aware_oracle_key` through
`SamplingParams.extra_args`. These are benchmark inputs, not lengths inferred
from prompts. `oracle_timing="prefill"` (the default) reveals an estimate on the
first sampled output, matching the MLP's availability. `oracle_timing="arrival"`
reveals it before admission and measures a different, more informed policy.
Estimates stay fixed across preemption; overrun re-prediction is not implemented.

Run a controlled GPU experiment from the checkout root:

```bash
.venv/bin/python -m benchmarks.benchmark_length_aware \
  --model lmsys/vicuna-13b-v1.5 \
  --scheduler fcfs --output /data/oracle-fcfs.json

.venv/bin/python -m benchmarks.benchmark_length_aware \
  --model lmsys/vicuna-13b-v1.5 \
  --scheduler lease --oracle-accuracy 0.8 --lease-iterations 8 \
  --output /data/oracle-80.json
```

Repeat with accuracies `1.0` and `0.5`, keeping other settings and seeds identical.
Use `--revision` to pin the model and `--tensor-parallel-size` for multiple GPUs.
The benchmark enforces known output lengths with `ignore_eos=True` and per-request
`max_tokens`, validates actual completion lengths, and excludes model loading and
an initial warmup from timing. It disables feature collection and prefix caching.
It measures scheduler behavior under synthetic token workloads, not response
quality or the accuracy of a real length predictor. No prompt dataset is needed.

Requests arrive at engine-step boundaries. `--arrival-interval-steps 1` adds one
per step; `0` queues all requests initially. These are controlled, step-based
arrivals, not a fixed requests-per-second serving load. GPU results report
completion latency, TTFT, output throughput, and preemptions when available.
Results include true lengths, oracle estimates, and realized exact-match accuracy;
the latter can differ from the configured probability for a finite workload.

For a CPU-only policy simulation, append `--simulate` and use a small model's
configuration, such as `--model vllm/tiny-random-LlamaForCausalLM`. This executes
the real scheduler and KV allocation logic with synthetic token outputs, without
loading weights. Results are in scheduling steps and include recomputed-token
counts. They do not measure GPU latency or throughput. The simulated one-layer KV
layout is not a physical Vicuna memory model. Compare modes separately and vary
`--seed` to assess workload sensitivity. Increase `--num-requests` for larger runs.

## Trained predictor

The experimental `LengthAwareScheduler` prefers requests with shorter predicted
remaining output, while granting each admitted request a lease of eight scheduled
decode iterations by default. Enable it explicitly with a trained predictor:

```bash
vllm serve lmsys/vicuna-13b-v1.5 \
  --scheduler-cls vllm.v1.core.sched.length_aware_scheduler.LengthAwareScheduler \
  --no-async-scheduling \
  --additional-config '{"length_aware_scheduler":{"lease_iterations":8,"predictor_checkpoint":"/models/length_predictor.safetensors"}}'
```

To overlap host scheduling with GPU execution, pass
`--scheduler-cls vllm.v1.core.sched.length_aware_scheduler.AsyncLengthAwareScheduler`
with `--async-scheduling` instead. The synchronous class rejects async
scheduling. With async scheduling, a new prediction and the aging timer reset reach
the scheduler one step after the step that produced them, and a request replaced at
lease expiry may finish one decode step that was already in flight. That token is
still delivered.

Tensor parallelism is supported. V1 requires Llama-family text generation and
does not support pipeline/context parallelism, speculative decoding, LoRA,
multimodal or streaming-input requests, KV transfer/offload, priority scheduling,
or cache-aware admission. The standard scheduler is unchanged when this feature
is disabled.

## Leases and admission

A decode step counts toward the lease when it is scheduled. Prefill chunks,
recomputation, and the first sampled token during prefill do not count. At lease expiry, a request can be replaced by a waiting
request with a strictly lower score; otherwise its lease renews. The default
score is predicted remaining output. Memory pressure can preempt a request
before its lease expires.

New requests need prefill before a prediction exists. When the batch is full,
at most one oldest unseen request per scheduling iteration can replace an expired
request to obtain prefill and an initial lease. It waits if no lease has expired.
When capacity is available, unseen requests enter in arrival order.

Preemption frees KV state and can require recomputation on resume. Predictions
persist across preemption. This policy can starve long requests under sustained
short-request traffic. Benchmark lease lengths and recomputation costs for your
workload before deploying.

## Optional priority adjustments

Both settings live in `additional_config.length_aware_scheduler` and default to
`0` (disabled). Lower scores get priority within the existing lease and
admission rules.

- `starvation_interval_ms=10` subtracts one point per completed 10 ms without
  service. Waiting time starts at scheduler admission and restarts after each
  scheduled step completes, including prefill steps. Time spent executing the
  scheduled step does not earn a waiting bonus.
- `early_token_bonus=1000000` subtracts one million points until the request has
  sampled two output tokens, counting the first token sampled at the end of
  prefill. The usual EOS and length limit checks still run every step.

Enable both fields to add their effects. The oldest unseen request still gets
the existing admission probe when the batch is full and a lease expires.

## Estimate refresh and late-preemption cutoff

Both settings live in `additional_config.length_aware_scheduler` and default to
`null` (disabled).

- `overrun_growth=1.5` multiplies a request's estimated total by 1.5 each time
  its output reaches the estimate. Without it, a request past its prediction
  scores as one token from done and is never chosen for preemption. The original
  prediction is kept for logs and accuracy reports; the prediction log also
  records the last refreshed total as `refreshed_total`.
- `preemption_cutoff=0.8` stops lease-expiry preemption once a request has
  produced 80% of its estimated total; its lease renews instead. Late preemption
  discards the most KV cache for the least gain. Memory pressure can still
  preempt any request. With both settings, a refresh lowers the produced
  fraction, so an outrun request can become preemptible again.

## Predictor checkpoint

Supply a local safetensors file trained for the exact model and hidden-state
contract. Training and trained weights are not included. The MLP is
`Linear(hidden_size, mlp_hidden_size)`, ReLU, `Dropout(0.25)`, then
`Linear(mlp_hidden_size, 1)`, with biases and FP32 arithmetic. Width must be
between 1 and `hidden_size`. Loading moves the head to the worker device, disables
gradients, and selects evaluation mode, so dropout is disabled during serving.

By default (`contract_version="1"`), the input is the final normalized hidden
state of the last original prompt token. A `contract_version="2"` checkpoint
instead reads an intermediate state: string metadata `hidden_layer="20"` selects
the residual stream after decoder block 20 (`hidden_states + residual`, before
any normalization), matching a Hugging Face model truncated to 20 layers with the
final norm removed. Valid values are 1 to the model's layer count. The model runner
returns that state through the EAGLE-3 auxiliary output, which works with CUDA
graphs and `torch.compile`; speculative decoding is already incompatible with
length-aware scheduling, so nothing else uses that output.
The target is total generated-token count, excluding the prompt. Prediction runs
once after prompt completion, including chunked-prefill and prefix-cache cases.
Remaining length is the prediction minus output tokens already generated, floored
at one. Finite predictions are rounded upward and clamped to `[1, max_tokens]`;
nonfinite predictions fall back to `max_tokens`.

The checkpoint must contain string metadata `contract_version` (`"1"`, or `"2"`
with `hidden_layer`), `hidden_size`, and `mlp_hidden_size`, and exactly these
tensors:

| Key | Shape |
| --- | --- |
| `layers.0.weight` | `(mlp_hidden_size, hidden_size)` |
| `layers.0.bias` | `(mlp_hidden_size,)` |
| `layers.3.weight` | `(1, mlp_hidden_size)` |
| `layers.3.bias` | `(1,)` |

Optional string metadata `dropout` records the training probability and defaults
to `"0.25"`. Earlier contract-version-1 checkpoints using `layers.2.weight` and
`layers.2.bias` remain supported: the loader maps those tensors to layer 3.
Dropout has no weights, and this mapping preserves evaluation predictions.
Feature and target normalization must already be folded into the exported
weights; the loader does not apply additional normalization.

To measure served prediction error, set `prediction_log_file` to a local path.
The scheduler appends one JSON line per finished request with `prompt_key` (the
SHA-256 of the JSON-encoded prompt token IDs), `raw_prediction`, the clamped
`predicted` total, actual `output_tokens`, `preemptions`, and `finish_reason`.
This works with both trained predictors and the oracle.

Missing or incompatible checkpoints fail startup. Evaluate predictor error,
TTFT, completion latency, throughput, preemptions, recomputed tokens, and output
quality against the standard scheduler using identical workloads. Eight iterations
is an experimental starting point, not a measured optimum.
