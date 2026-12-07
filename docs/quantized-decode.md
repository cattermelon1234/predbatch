# INT4 Vicuna grouped decode

[Serving results](../runs/decode-step-awq-2026-12-02/summary.csv) ·
[Throughput and latency](../runs/decode-step-awq-2026-12-02/throughput-vs-latency.png) ·
[CPU and GPU timing](../runs/decode-step-awq-2026-12-02/cpu-worker-vs-gpu-idle.png) ·
[Per-request JSON and logs](../runs/decode-step-awq-2026-12-02/)

## Policies

All nine arms use synchronous FCFS batch selection. Stock schedules each step.
Grouped arms reuse the selected decode-only batch for an eligible sequence of
steps. A CUDA graph loops on the GPU, feeds selected tokens back into the
model, and stops at EOS, a token budget, or the cap. The host can publish
completed tokens during the group and picks the next batch when the group
ends. A request with fewer than two emitted tokens limits its group to one
step. Mixed prefill and decode batches use the standard path.

| Policy | Cap |
| --- | --- |
| Stock | One step through the standard worker |
| Fixed 1, 2, 4, 8, 16 | The indicated cap through the grouped worker, bounded by request and KV budgets |
| MLP minimum | Minimum positive predicted remaining tokens in the batch |
| MLP p10 | Rounded-down linear 10th percentile of positive predicted remaining tokens |
| Oracle minimum | Minimum exact remaining tokens in the replay tape |

The MLP runs once at the end of prefill on the final prompt-token hidden
state. The adaptive policies subtract each request's emitted tokens from
its predicted total and use eight steps when no usable estimate remains.
The same grouped worker serves the fixed, MLP, and oracle arms. Fixed 1
measures what the grouped path costs when it still schedules every step.

## Workload and results

The December 2, 2026 run used one Lambda A100 PCIe 40 GB, the pinned
`TheBloke/vicuna-13B-v1.5-AWQ` revision
`ba797e56e4d65473c7fb01cded6bdb79a85dfa68` with Marlin kernels, and FP16
activations. The length head is the committed `mlp128.safetensors`,
trained on unquantized Vicuna features. The engine limits were 4096 context
tokens, 16 active sequences, 2048 scheduled tokens per batch, and 256 KV
blocks.

Each arm replayed 200 English Vicuna-13B held-out turns from any conversation
stage, with exponential arrivals at 2 offered requests/s and seed 42. Four
requests warmed up the engine before the prefix cache was cleared. The
model runs a forward pass for every step, while a frozen FP16 capture
supplies the output token IDs. The replay compares every emitted sequence
against that capture. Every measured arm delivered 54,443 tokens. This
controls generation work across schedules.

| Policy | Output tokens/s | p95 TTFT | p95 TPOT |
| --- | ---: | ---: | ---: |
| Stock | 467.8 | 295 ms | 21.20 ms |
| Fixed 16 | 473.8 | 427 ms | 19.58 ms |
| MLP minimum | 473.2 | 1,982 ms | 19.70 ms |
| MLP p10 | 473.4 | 1,386 ms | 19.61 ms |
| Oracle minimum | 473.6 | 2,307 ms | 20.22 ms |

TTFT is time from submission to the first token. TPOT is the mean time per
token after the first, calculated per request. The CSV reports means and
p95s across requests and includes end-to-end latency. At this offered load,
Fixed 16 recovered the adaptive arms' observed throughput with a smaller
increase in TTFT. There was one serving run per policy.

The CPU/GPU chart is a separate replay of a warmed eight-request batch and
402 timed output tokens after prefill. Scheduler calls were 95 for stock,
10 for Fixed 16, and nine for each adaptive arm. The host panel sums measured
scheduler, dispatch, output update, and group commit calls, excluding explicit
GPU waits. These calls can overlap GPU activity. The GPU panel measures gaps
between launches and treats the duration of each CUDA graph as occupied.
Idle gaps were 11.6% for stock, 2.6% for Fixed 16, and about 2.3% for the
adaptive arms. This diagnostic isolates decode with all arrivals already
admitted.

## Verify the saved reports locally

```bash
python -m unittest discover -s tests -p test_quantized_decode_report.py -v
report=runs/decode-step-awq-2026-12-02
python scripts/plot_quantized_decode.py --serving "$report/summary.csv" \
  --timing "$report/timings.csv" --out /tmp/predbatch-awq-plots
```

The chart command needs Matplotlib. The test uses the standard library and
checks the trial identity, token totals, and reported latency metrics against
the per-request records.

## Reproduce on an A100

Use the bundled vLLM environment from [the Lambda setup guide](lambda-node.md).
The original environment used driver 580.105.08, Python 3.12.16,
PyTorch 2.14.0+cu132, the bundled vLLM, and `nvcc` 12.8.93. The
benchmark uses the checkout's predictor and the FP16 tokenizer recorded in
`runs/vicuna-baseline/model-path.txt`.

The benchmark launcher reads the frozen FP16 tape from
`runs/kv-admission-overnight/reference.json`. Obtain the original tape through
authorized project storage for an exact replay. The 200-request tape used
for the results has SHA-256
`5614f8aec1168cf7903701fce9387feba9b6d311f39ecc90085447b4b249fae1`.
To generate a new matched tape from the authorized held-out dataset instead,
start with the verified export from the Lambda guide and run:

```bash
source scripts/node_env.sh
source .venv/bin/activate
export PYTHONPATH="$PWD/third_party/vllm"
mkdir -p runs/kv-admission-overnight
python scripts/kv_admission_replay.py capture \
  --trace runs/kv-admission-overnight/reference.json --num-prompts 200
```

A new tape can differ in hashes and realized output lengths. Report its hash
with any new results. Keep replay tapes in authorized storage.

```bash
bash scripts/run_quantized_decode_replay.sh --plan
bash scripts/run_quantized_decode_replay.sh --smoke
RATE=2 bash scripts/run_quantized_decode_replay.sh benchmark
```

The smoke test runs the three adaptive policies on six short sequences. The
benchmark saves new results under `runs/decode-step-awq`. The recorded report
has a separate dated path.

### Recreate the timing profile

Set `awq_model` to the absolute path of the pinned AWQ snapshot from the
serving benchmark. The profile takes the first eight replay prompts of at most
160 tokens with at least 96 output tokens and clips their output lengths to
16, 24, 33, 42, 53, 67, 79, and 96. It uses three untraced repeats and one
traced repeat per arm. The original device capture used Nsight Systems 2026.5.2 and Python NVTX 0.2.15.

```bash
out=runs/decode-step-awq-profile
mkdir -p "$out"
export PREDBATCH_DECODE_LOOP_LIBRARY="$PWD/$out/libpredbatch_decode_loop.so"
export PYTHONPATH="$PWD/third_party/vllm"
worker=third_party/vllm/vllm/v1/worker/gpu
nvcc -O2 -arch=native -rdc=true --shared -Xcompiler=-fPIC \
  "$worker/decode_step_loop.cu" -o "$PREDBATCH_DECODE_LOOP_LIBRARY"

python third_party/vllm/examples/length_aware/decode_step_loop_torch_smoke.py \
  "$PREDBATCH_DECODE_LOOP_LIBRARY"

nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --cuda-graph-trace=graph --capture-range=cudaProfilerApi \
  --capture-range-end=stop --output "$out/trace" \
  python -u scripts/profile_quantized_decode.py --out "$out" --model "$awq_model" \
  --trace runs/decode-step-awq/reference.json
nsys export --type sqlite --output "$out/trace.sqlite" "$out/trace.nsys-rep"
python scripts/summarize_quantized_decode.py "$out"
```

The PyTorch smoke covers host streaming, an EOS on step three, and completion
at a full cap. Use the new `timings.csv` with the chart command above.
