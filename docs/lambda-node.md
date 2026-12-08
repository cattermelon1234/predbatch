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

Compare scheduler runs only on the same GPU type. Each run records
`nvidia-smi.txt` next to its results. If a new node has a different GPU, rerun
`fcfs-sync` there instead of reusing an older reference.

## Copy results to a laptop

Look up the node's IP in the Lambda dashboard:

```bash
rsync -az -e "ssh -i ~/.ssh/lambda_mac" \
  ubuntu@<node-ip>:~/ese6800/predbatch/runs/lease-replay-any-turn/ \
  runs/lease-replay-any-turn/
```
