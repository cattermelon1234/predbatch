# Running on a Lambda GPU node

Lambda nodes mount the shared filesystem at `/lambda/nfs/ese6800` (`~/ese6800`
links to it). Only that disk survives a new node; the home directory does not.
`scripts/node_env.sh` therefore keeps these on the shared disk, next to the repo:

| Path | Holds |
| --- | --- |
| `/lambda/nfs/ese6800/hf-home` | Hugging Face login and model weights (about 26 GB) |
| `/lambda/nfs/ese6800/uv-python` | The Python interpreter used by `.venv` |
| `/lambda/nfs/ese6800/uv-cache` | uv's package cache |

The repository, `.venv`, `data/`, and `runs/` already live in
`/lambda/nfs/ese6800/predbatch`.

## Every new node

```bash
cd ~/ese6800/predbatch
git pull --ff-only
bash scripts/setup_node.sh
```

The setup script is safe to rerun and skips finished steps. It:

1. Adds `source .../scripts/node_env.sh` to `~/.bashrc`.
2. Installs `uv` if it is missing.
3. Recreates `.venv` only if its interpreter is gone. Then it installs the
   bundled `third_party/vllm` with precompiled kernels if that is not what
   `.venv` imports.
4. Exports `data/vicuna13b-test-any-turn.jsonl` if it is missing. This step
   needs a Hugging Face account with access to
   [LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m). If you
   are not logged in, the script stops: run `source .venv/bin/activate && hf auth login`,
   then rerun the script. The token is saved on the shared disk, so this is a
   one-time step.
5. Downloads the pinned Vicuna snapshot if needed and writes
   `runs/vicuna-baseline/model-path.txt`.

On the first node after this change, the model downloads once more into
`hf-home`. Earlier downloads were stored in the old node's home directory.

## Run the comparison

Use tmux so a dropped SSH session does not stop the run:

```bash
tmux new -s lease
cd ~/ese6800/predbatch && source .venv/bin/activate
PYTHONUNBUFFERED=1 bash scripts/run_lease_replay.sh fcfs-sync lease-mlp lease-80
```

Detach with `Ctrl-b d`; reattach with `tmux attach -t lease`. Results go to
`runs/lease-replay-any-turn/`. Add `lease-100 lease-50` for the full oracle
curve.

Compare scheduler runs only on the same GPU type. Each run records
`nvidia-smi.txt` next to its results. If a new node has a different GPU, rerun
`fcfs-sync` there instead of reusing an older reference.

## Run the priority variants

Use the same any-turn test file as the committed replay. Check its hash from
the repository root, then run the controls and all three variants in a new
output directory:

```bash
cd ~/ese6800/predbatch
source .venv/bin/activate
printf '%s  %s\n' "$(cut -d ' ' -f1 runs/lease-replay-any-turn/dataset.sha256)" \
  data/vicuna13b-test-any-turn.jsonl | sha256sum --check - &&
BASELINE=runs/lease-priority-variants/fcfs-sync.json \
DATASET=data/vicuna13b-test-any-turn.jsonl OUT=runs/lease-priority-variants LEASE_ITERS=8 \
  bash scripts/run_lease_replay.sh fcfs-sync lease-mlp \
  lease-mlp-aging lease-mlp-early lease-mlp-aging-early
```

`lease-mlp-aging` subtracts one point for each complete 10 ms waiting for
service. `lease-mlp-early` subtracts 1,000,000 points until two output tokens have
been sampled. `lease-mlp-aging-early` applies both adjustments. Compare each
variant with `lease-mlp` in `runs/lease-priority-variants/plots/summary.csv`.
The replay keeps the original 200 prompts, seed 42, 2 requests/s, greedy
decoding, and 2,048-output-token cap.

## Run the lease policy sweep

From the prepared serving checkout, run all 42 new arms with:

```bash
bash scripts/run_lease_sweep.sh
```

The sweep verifies the original held-out workload hash and reuses completed
stock FCFS and eight-step MLP controls from the same GPU type when available.
It keeps per-step scheduling and admits requests into vacant slots. Rerun the
same command to continue from complete, successful JSON results.
Results and measured durations are in
`runs/lease-policy-sweep/plots/summary.csv`.

List the new arms with `python3 scripts/lease_sweep.py` or pass specific
arm names to `run_lease_sweep.sh`.

- Fixed FCFS rotates expired decodes behind waiting work without loading a
  predictor. The lease counts completed decode iterations per request.
- Whole-response SJF prefills requests before ranking ready decodes by predicted
  remaining length. Admitted decodes finish without preemption. Prompt slots
  and maximum remaining output reserve KV blocks before admission.
- Adaptive leases expire after the chosen number of shared decode iterations.
  At expiry, FCFS rotates by queue order, SJF ranks by remaining tokens, and
  HRRN favors elapsed waiting time divided by remaining tokens. A prefill
  probe gives an unseen request a chance to get a prediction under SJF and
  HRRN. The lease uses the minimum or floored linear 10th percentile of the
  batch’s predicted remaining lengths. If any prediction is depleted, use
  the selected fallback of 1 or 8 steps. A cap of 8 or 32 applies to both
  the estimate and fallback. The uncapped arm uses the estimate directly.

## Copy results to a laptop

Look up the node's IP in the Lambda dashboard:

```bash
rsync -az -e "ssh -i ~/.ssh/lambda_mac" \
  ubuntu@<node-ip>:~/ese6800/predbatch/runs/lease-replay-any-turn/ \
  runs/lease-replay-any-turn/
```

## Profile decode scheduling overhead

After the A100 is free, run the synchronous FCFS baseline under Nsight Systems:

```bash
cd ~/ese6800dataset/predbatch-serving
bash scripts/run_decode_step_profile.sh
```

This uses the verified English any-turn workload and the same model, batch
limits, and decoding settings as the synchronous replay. One server warms
up before it captures short replays at 0.5, 2, and 6 offered requests/s.
The trace marks scheduler work, dispatch, output wait, sampling, and output
handling. The report labels rates by their configured values. Use queue
depth and batch sizes to identify which rates actually create a backlog.

Each output folder holds three Nsight timelines, an SQLite export of each,
and `decode-step-gaps.csv`. The CSV reports p50 and p95 gaps between
consecutive decode-only iterations, the share of measured time between
their GPU work, and the time those gaps overlap host phases. Mixed and
prefill-only iterations are counted separately. These are profiling runs.
Collect throughput and latency comparisons in unprofiled replays.

## Benchmark grouped decode

From the Lambda serving checkout with the A100 idle, run:

```bash
RATES=2.0 REPLAY_SEEDS=42 bash scripts/run_decode_step_experiment.sh benchmark
```

The launcher verifies the held-out English Vicuna workload hash and builds
the CUDA graph helper with `nvcc` (CUDA 12.8 or newer). It runs 200 requests
per arm after warmup with a fresh server, using the same synchronous FCFS
configuration, batch limits, and greedy decoding. Results and plots are
saved under `runs/decode-step-benchmark` on the mounted filesystem.

- Stock makes one scheduling decision per decode step. Fixed caps 1, 2, 4,
  8, and 16 use the grouped worker on eligible decode batches. Fixed 1
  measures the overhead of that worker when it runs one step at a time.
- Adaptive caps are 1, 2, 4, or 8. A single post-prefill MLP estimate gives
  each request's predicted remaining length after subtracting sampled
  tokens. The minimum in the batch must reach the next threshold to use the
  next cap. The three threshold sets are `5/9/24`, `3/5/16`, and `3/4/8`.
- A request with fewer than two sampled tokens limits its group to one
  step. Prefill and mixed batches use the standard worker. The GPU stops
  the group at EOS, a request limit, or the cap. The CPU publishes each
  completed token through the standard streaming path. It chooses the
  next batch only when the group ends.

The server logs identify observed group lengths. Compare output tokens/s and
request throughput against TTFT, TPOT, and end-to-end latency. This replay
does not collect GPU traces.

The same command resumes the original nine cases and runs the three
additional cases. All twelve are included in the metrics CSV and scatterplot.

- Adaptive SJF uses the agreed MLP thresholds. At each CPU scheduling
  decision, waiting requests compete with active decoders by predicted
  remaining tokens. The oldest unscored request can enter to obtain a
  prediction.
- Adaptive SJF without policy preemption ranks the waiting queue the same
  way and keeps active requests in their slots. Waiting requests enter as
  slots become available. Standard KV-memory safeguards still apply.
- GPU EOS-only uses FCFS and removes the step-count cap and early-token
  guard from eligible pure-decode batches. The device returns on the first
  EOS or output/context limit. When the remaining KV budget cannot cover
  that horizon, the scheduler reserves as many steps as fit and the GPU
  can also return at that KV boundary. Unused reserved pages are released
  after the group.

## Benchmark predicted KV admission

This experiment keeps synchronous FCFS and the ordinary one-step decode
worker. At admission, the KV allocator leaves room for projected growth of
active requests and the incoming request. It still allocates pages on
demand. The MLP becomes available after prefill. Until then, and when an
active request has outlived the estimate, the policy uses a 64-token growth
allowance. Positive MLP estimates use a 16-token margin and a 64-token
horizon. The oracle uses the known continuation length after the same
prefill boundary.

Use the same 200 held-out prompts and freeze one greedy output token sequence
for each prompt. All measured trials decode that exact trace and verify each
response. The harness sends requests to the local AsyncLLM engine and keeps
HTTP outside the measured window. Read these results against each other.
Run from the repository root on the A100.

```bash
source scripts/node_env.sh
source .venv/bin/activate
export PYTHONPATH="$PWD/third_party/vllm"
python scripts/kv_admission_replay.py plan
python scripts/kv_admission_replay.py capture --trace runs/kv-admission/reference.json
python scripts/kv_admission_replay.py run \
  --trace runs/kv-admission/reference.json --arm stock --rate 4 --seed 42 --kv-blocks 128
```

The initial matrix has five policies at 192 KV blocks and the same five at a
proposed 128-block limit. All use the same 4 req/s arrival schedule.
Check the stock pressure run before committing to the matrix. If it shows
little pressure or frequent preemptions that swamp the experiment, adjust
the block limit and use the resulting value for every pressure arm. Keep
the capacity and arrival schedule matched across policies within each
condition. Repeat using paired seeds 43 and 44 for final estimates.

```bash
for arm in stock fixed-32 fixed-64 mlp oracle; do
  python scripts/kv_admission_replay.py run \
    --trace runs/kv-admission/reference.json --arm "$arm" --rate 4 --seed 42 --kv-blocks 192
done
for arm in fixed-32 fixed-64 mlp oracle; do
  python scripts/kv_admission_replay.py run \
    --trace runs/kv-admission/reference.json --arm "$arm" --rate 4 --seed 42 --kv-blocks 128
done
python scripts/kv_admission_replay.py report
```

Compare output throughput, p95 TTFT and TPOT, KV preemptions, and tokens
recomputed after preemption. The replay counts recomputation when a
request runs input positions it already computed. The result files also
record the actual KV capacity and MLP prediction count.

## Benchmark grouped decode on INT4 Vicuna

From the Lambda serving checkout, run
`bash scripts/run_quantized_decode_replay.sh`. The launcher pins the public
Vicuna-13B-v1.5 AWQ checkpoint and uses the AWQ Marlin backend on the A100.
It replays the first 200 frozen requests at 2 offered requests/s, seed 42,
and a 256-block KV budget. All arms use FCFS batch selection and check the
returned token sequence against the same trace.

The nine arms are stock, fixed caps 1, 2, 4, 8 and 16, MLP minimum,
MLP 10th percentile, and oracle minimum. The MLP arms directly use the
minimum or rounded-down linear 10th percentile of positive predicted
remaining tokens. Missing and exhausted forecasts are omitted from the
score. The group uses eight steps if it has no usable forecast. The
oracle uses the exact minimum remaining tokens from the trace.
Fresh requests still use one step until they have emitted two tokens.
All groups still stop at EOS, request limits, or the available KV
budget. The MLP uses the original FP16-trained checkpoint on the
quantized model's last prompt state. Set `RATE=4` for the same matrix
at a higher offered load.

The script saves completed cases in `runs/decode-step-awq/summary.csv` and
logs the worker's group lengths under `runs/decode-step-awq/logs/`.
Use `--plan` to print the cases or `--smoke` to check the three adaptive
cases on six short traces.

## Additional serving results

See [the serving experiment notes](serving-experiment-results.md) for the
FP16 seed repeats, KV and SJF studies, and the shuffled-MLP control.
