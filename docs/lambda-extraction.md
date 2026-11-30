# Vicuna dataset on Lambda

Use a Linux x86-64 Lambda instance with one visible CUDA GPU with at least 40 GB
of memory. Attach a private persistent filesystem in the same region and
workspace when launching the instance. Lambda mounts it at
`/lambda/nfs/<filesystem-name>`. Keep feature shards and prepared inputs there
so a replacement instance can resume.
[Lambda storage and SSH documentation](https://docs.lambda.ai/on-demand-cloud/overview/)

Upload your SSH **public** key in the Lambda console. Keep the private key
locally and connect as the user shown in the console (typically `ubuntu`).
Run these commands from the updated PredBatch checkout on the Lambda instance.
Use a separate environment from the serving baseline.

```bash
export WORK=/lambda/nfs/research/predbatch
```

Replace `research` with the filesystem name. Proceed after `mountpoint` confirms the mount.

```bash
mountpoint "$(dirname "$WORK")"
mkdir -p "$WORK"
df -h "$WORK"
nvidia-smi

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-extraction.txt
export CUDA_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
python -c 'import torch, vllm; print(torch.__version__, vllm.__version__); print(torch.ones(1, device="cuda"))'
python -m pip freeze > "$WORK/extraction-environment.txt"
hf auth login
```

The extraction environment pins the CUDA 12.9 build of vLLM 0.20.2. The CUDA
tensor check verifies that the installed wheel can use the instance's driver.
Accept the gated LMSYS conditions in Hugging Face before authenticating.
To reuse cached weights across instances, optionally set
`HF_HUB_CACHE="$WORK/hf-cache"` and export it before preparation or extraction.
That cache includes gated source data. Keep the filesystem private.

## Five-conversation checkpoint

If preserving an existing serving pilot, copy its fixed prompt JSONL to the
instance and pass its path as `--benchmark` to preparation. This holds out
matching conversation IDs and retokenized first-prompt duplicates. Without an
existing manifest, plan the final workload from the new test split. The pilot
exporter can still be used for baseline experiments.

Run in a persistent SSH session (such as `tmux`):

```bash
python -m scripts.prepare_vicuna_dataset --output "$WORK/prepared-smoke"
python -m scripts.extract_vicuna_features \
  --input "$WORK/prepared-smoke" --output "$WORK/features-smoke"
```

The first command prepares five eligible conversations by default. Every
eligible assistant reply contributes one row. The target is the recorded
reply text retokenized with the pinned Vicuna tokenizer, without added BOS/EOS.
The model sees the full Vicuna-formatted prefix through the user turn. It
processes one longest eligible prefix per conversation in causal mode.
The extractor also compares isolated versus packed states on a synthetic
two-turn input, including an altered future response.

Return the smoke manifest, `causal_check.json`, `summary.json`, and the first
shard's label table for review. Inspect feature shapes and verify the shard
checksums on the instance:

```bash
python - "$WORK/features-smoke" <<'PY'
import sys

from scripts.vicuna_shards import read_shard

rows, features = read_shard(sys.argv[1], 0)
print(rows[:3])
for name, values in features.items():
    print(name, values.shape, values.dtype)
PY
```

## Peek at the dataset as a DataFrame

`prepared-smoke/inputs.jsonl` contains tokenized input jobs and historical labels.
The completed shard's JSONL contains the label table and references into its
NPZ arrays. To view the joined rows, install pandas in the extraction environment:

```bash
python -m scripts.peek_vicuna_features "$WORK/features-smoke" --rows 5
```

The command reads one verified shard and prints feature shapes. In a notebook,
`load_preview(directory, part=0, limit=5)` from
`scripts.peek_vicuna_features` returns a pandas DataFrame with NumPy arrays as
feature cells. For example, `frame["last_token"].iloc[0][:8]` shows a few values.

## Train and validation pilot

After reviewing the smoke output, prepare the 10% pilot in a fresh directory:

```bash
python -m scripts.prepare_vicuna_dataset --ten-percent-pilot \
  --output "$WORK/prepared-pilot10"
```

The flag scans the source in full and samples conversations by a stable,
independently salted hash. Each selected conversation contributes all its
eligible turns. Train and validation keep their original split assignments,
and the test split stays out of the pilot. Pass `--benchmark PATH` here if
you are preserving an existing benchmark's holdout assignments.

Use the same prepared input for each `--batch-size` trial. Record the rate
including shard writes and store each trial in a separate output directory.
Choose the configuration before starting the full pilot extraction. Use
pilot validation to evaluate the trained head and reserve test for the
final vLLM comparison.

## Expand the pilot to all train and validation rows

After the pilot passes validation, `--remaining-after-pilot` selects the other
conversations using the same hash and split rules. It keeps existing pilot
features in place and writes a separate set of shards. The original Lambda
run uses this command from a fixed code copy under `$WORK/remaining90-code`:

```bash
export PYTHON="$HOME/predbatch/.venv/bin/python"
bash "$WORK/remaining90-code/scripts/run_vicuna_remaining.sh"
```

The runner requires the completed pilot and the pinned `corpus-size-audit.json`.
It verifies that the prepared partitions are disjoint and cover the audited
training and validation counts before extracting at batch size 32. The original
detached session logs to `$WORK/remaining90-run.log`. It leaves test out of both
partitions. For training, read `features-pilot10` and `features-remaining90`;
their shard names are local to their directories.

After `remaining90-exit-status` reads `0` and
`features-remaining90/validation.json` exists, the instance can be terminated
while keeping its named persistent filesystem. Attach the filesystem to a
replacement instance at launch in the same workspace and region.
[Lambda filesystem billing](https://docs.lambda.com/public-cloud/billing/#filesystems)

## Scaling after review

Prepare with `--limit 0` in a fresh directory to count the full corpus and
its train, validation, and test rows. Use `--benchmark PATH` if carrying over
an existing benchmark. Inspect `feature_bytes` in the manifest before
starting a large run. Four pooled vectors plus 64 states at width 5,120 in
FP16 need **680 KiB per row**, or about 557 GB for 800,000 rows. That excludes
metadata, prepared inputs, model weights, the environment, and temporary
files.

Extract with the paired full input and a new output directory after the
pilot. Resume with the same command, code, prepared input, runtime, and GPU
type. Each committed shard contains an NPZ, label JSONL, and a JSON commit
marker written last. The next run skips committed conversations. Use one
writer per output directory. Preparation uses a fresh directory on each
attempt. An interrupted preparation without a manifest is incomplete.

Train using `train`, select using `validation`, and freeze the head before
evaluating `test`. Historical response lengths are proxy targets. Measure
prediction quality on held-out actual greedy serving lengths as well.
Compare pooling features with generation-path features before deploying the
head. For the final stock/custom comparison, hold fixed the serving build,
model and tokenizer revisions, GPU, engine flags, decoding limits, requests,
arrival schedule, and cache/warmup procedure.
