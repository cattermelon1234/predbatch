# Train a Vicuna length predictor

Use English LMSYS-Chat-1M records labeled `vicuna-13b`. Each answered user
turn contributes its full Vicuna-formatted prefix and the recorded reply's
token count, without added BOS or EOS. Previous answers are part of the
history. The reply being measured stays out of the input. The exporter and
builder share a seeded 80/10/10 split based on the first prompt's token hash.
Keep the test split for the [serving benchmark](vicuna-vllm.md).

For scheduler tests, use the [bundled MLP checkpoint](../models/vicuna-length-predictor/mlp128.safetensors)
as `predictor_checkpoint`. See the [checkpoint notes](../models/vicuna-length-predictor/README.md)
for its model revision and validation metrics.

## Build features on an A100

From the repo root on a Linux x86-64 node with a 40 GB CUDA GPU, use a fresh
Python 3.12 environment. Accept the LMSYS access terms before authenticating.
Put `data/` on persistent storage for a full extraction.

```bash
python3.12 -m venv .venv-extract
source .venv-extract/bin/activate
python -m pip install -r requirements-vicuna-extraction.txt
hf auth login

python -m scripts.build_vicuna_dataset prepare --output data/vicuna-prepared
python -m scripts.build_vicuna_dataset extract \
  --input data/vicuna-prepared --output data/vicuna-last-token
```

Preparation writes one `inputs.jsonl` covering the full train and validation
splits. Add `--limit 100` and use separate output directories for a smoke run.
Extraction runs one causal Vicuna-13B-v1.5 FP16 forward pass on the longest
eligible prefix per conversation. Repeat the same extraction command to resume.
The completed directory has a manifest, checksums, and aligned FP16 NumPy
arrays and CSV labels for train and validation.

Extraction defaults to the final RMSNorm state at the last prompt token.
Use `--features last_token mean_pool last64_hidden_states` to select a
different set. Choices are `last_token`, `mean_pool`, `last8_pool`,
`last32_pool`, and `last64_hidden_states`. Means use only tokens within the
prompt prefix. The 64 states are in chronological order and left-padded with
zeros for shorter prompts. Full-corpus arrays use about 6.2 GiB for last-token
only or 422 GiB for all five features, plus space for weights and the source cache.

## Fit and score the two heads

On the training machine, activate the extraction environment above, which includes
PyTorch, NumPy, and safetensors. Include `last_token` when selecting features for
training. The trainer also accepts the existing `last-token-export-v1` dataset.

```bash
python -m scripts.train_vicuna_full \
  --data data/vicuna-last-token --output runs/vicuna-heads
```

The trainer fits Ridge and a 128-wide ReLU MLP with two affine layers on raw
response lengths. It selects the MLP checkpoint by validation MSE and writes
train/validation scores to `summary.json`. The full-data reference run scored
0.659 and 0.690 validation R² respectively. These are historical response
lengths, with served-length accuracy measured separately.

## Intermediate-layer head (layer 20)

The [layer ablation](../experiments/layer_ablation/README.md) found that block 20 predicted
better than the final layer when trained on a small subset. To check this on the full data,
extract the raw residual stream after block 20 from the same prepared inputs. This path uses
Transformers rather than vLLM and loads only the first 20 blocks. Padding is per batch, so
use a small batch size:

```bash
python -m scripts.build_vicuna_dataset extract --layer 20 --batch-size 4 \
  --input data/vicuna-prepared --output data/vicuna-layer20
python -m scripts.train_vicuna_full \
  --data data/vicuna-layer20 --output runs/vicuna-heads-layer20 \
  --width 128 --epochs 50 --patience 5
```

The trainer defaults match the final-layer reference (width 128, at most 12 epochs,
patience 3). The layer-20 command above uses the bundled layer-20 head's settings:
width 128, at most 50 epochs, patience 5. `summary.json` records these options and
the selected epoch. See the [checkpoint notes](../models/vicuna-length-predictor/README.md)
for the recorded validation scores; they are reference measurements, not guaranteed
identical scores from every device or environment.

To score the existing final-layer head on the same rows, extract its features for the
validation split only. Training conversations are skipped without a forward pass:

```bash
python -m scripts.build_vicuna_dataset extract --splits validation \
  --input data/vicuna-prepared --output data/vicuna-final-validation
python -m scripts.compare_vicuna_heads \
  --baseline-data data/vicuna-final-validation \
  --baseline-checkpoint models/vicuna-length-predictor/mlp128.safetensors \
  --candidate-data data/vicuna-layer20 \
  --candidate-checkpoint runs/vicuna-heads-layer20/mlp.safetensors \
  --output runs/vicuna-heads-layer20/comparison-validation.json
```

The comparison matches rows by `(conversation_id, message_index)` and checks that the
labels agree. It reports MAE, RMSE, R², Pearson and Spearman for each head, plus a paired
MAE difference with a bootstrap that resamples whole conversations. Both heads choose their
epoch on validation, so both validation scores are optimistic.

An intermediate-layer head is saved with `contract_version` 2 and a `hidden_layer` value.
The bundled serving fork supports both contract 1 (final RMSNorm state) and contract 2
(raw residual state after the specified block). It supplies intermediate states during
prefill and loads the bundled layer-20 head directly:

```bash
PREDICTOR=models/vicuna-length-predictor/layer20-mlp128.safetensors \
  bash scripts/run_lease_replay.sh fcfs-sync lease-mlp
```

Run this in the [fork serving environment](repository-layout.md), separately from the
vLLM 0.20.2 extraction environment. Use a fresh `OUT` directory when comparing heads.

Use `ridge.safetensors` or `mlp.safetensors` as `predictor_checkpoint` in the
[bundled vLLM fork's length-aware scheduler](../third_party/vllm/docs/features/length_aware_scheduling.md#trained-predictor).
Normalization is folded into the exported weights. Keep prompts, features,
and new training outputs outside Git.
