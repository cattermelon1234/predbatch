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

The setup script reuses existing artifacts and reconciles dependencies with the
checked-in Linux x86-64/Python 3.12/CUDA 13.2 locks. Use a compatible driver. It:

1. Adds `source .../scripts/node_env.sh` to `~/.bashrc`.
2. Installs `uv` if it is missing.
3. Recreates `.venv` only if its interpreter is gone. Then it installs the
   runtime lock and the bundled `third_party/vllm` with pinned precompiled kernels
   if that is not what `.venv` imports. Its isolated build uses the build lock;
   `uv pip check` validates the resulting runtime dependencies.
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

This is one seed. For the reported multi-seed comparison of the final scheduler,
run `SEEDS="42 43 44" NUM_PROMPTS=200 bash scripts/run_final_compare.sh` in the
same way; see the [README](../README.md#main-comparison-at-2-reqs).

Compare scheduler runs only on the same GPU type. Each run records
`nvidia-smi.txt` next to its results. If a new node has a different GPU, rerun
`fcfs-sync` there instead of reusing an older reference.

## Run the priority variants

Use the same any-turn test file as the earlier replay in
`runs/lease-replay-any-turn/` on the shared disk (`runs/` is not in Git). Check
its hash from the repository root, then run the controls and all three variants
in a new output directory:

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

`runs/` is not tracked by Git, so copy results directly. Look up the node's IP
in the Lambda dashboard, then copy one experiment's folder (here the final
comparison):

```bash
rsync -az -e "ssh -i ~/.ssh/lambda_mac" \
  ubuntu@<node-ip>:~/ese6800/predbatch/runs/final-compare-n200/ \
  runs/final-compare-n200/
```

Replace the folder with `runs/natural-lengths/`, `runs/lease-replay-any-turn/`,
or another output folder, or copy all of `runs/` (about 430 MB).

## Profile decode scheduling overhead

After the A100 is free, run the synchronous FCFS baseline under Nsight Systems:

```bash
cd ~/ese6800/predbatch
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
