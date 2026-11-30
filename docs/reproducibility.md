# Reproduce and audit the Vicuna dataset

PredBatch exports a separate workload for the stock vLLM serving baseline.
For training data, it filters the pinned LMSYS source to English conversations
labeled `vicuna-13b`, formats eligible full prefixes with the Vicuna template,
and retokenizes the recorded replies for labels. Split assignment hashes the
first prompt. The pilot samples approximately 10% of conversations in train
and validation with a separate hash. Every selected conversation keeps its
eligible turns. The test split stays reserved for the final serving comparison.

The same frozen FP16 Vicuna-13B-v1.5 weights run in vLLM's causal token-embedding
path. One forward pass through the longest eligible prefix supplies each
turn's final-layer features. Shards join compact label rows to four pooled
vectors and the final 64 hidden states. The model head and scheduler will
have their own reproducibility steps once implemented.

## Run the notebook

1. Open this checkout on a Linux x86-64 host with a CUDA GPU with at least
   40 GB of VRAM. To use Lambda from VS Code, open the project in **Remote –
   SSH** and select the Python kernel installed on Lambda. A local Linux
   GPU host follows the same steps.
2. Install the [recorded A100 extraction environment](../requirements-extraction-a100.txt)
   in a Python 3.12 environment. The reference machine used Python 3.12.16
   and driver 580.105.08. Install the notebook tools in the same environment.

   ```bash
   uv venv --python 3.12.16 .venv
   uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
     -r requirements-extraction-a100.txt ipykernel pandas==3.1.1
   .venv/bin/hf auth login
   ```

   Accept the [LMSYS access conditions](https://huggingface.co/datasets/lmsys/lmsys-chat-1m)
   with the account you use to sign in. Use the [Lambda guide](lambda-extraction.md)
   for the filesystem mount. Budget about 26 GB for weights plus 45 GB for
   the pilot features and extra space for the environment and prepared data.
3. Open [the reproduction notebook](../notebooks/reproduce_vicuna_dataset.ipynb).
   Set `WORK` to a writable storage location. On the original instance,
   use `/lambda/nfs/ese6800dataset/predbatch` to reuse its weight cache.
   Select the extraction environment and click **Run All**. The default
   `MODE = "smoke"` processes five conversations. Set `MODE = "pilot10"`
   for the same sampled train and validation set. The notebook writes
   under `reproduce-smoke` or `reproduce-pilot10` so the original run stays
   available for comparison. Set `REBUILD = False` to inspect the original
   artifacts from the same notebook with no GPU run.
4. The notebook shows split counts, a label and feature preview, causality
   results, and the completed shard audit. Resume interrupted extraction
   with the same inputs, environment, hardware, and batch configuration.
   For long runs, `tmux` with the equivalent CLI commands keeps the run
   independent of the editor and notebook kernel.

A notebook kernel runs where it is hosted. The SSH editor window and kernel
selection give the notebook access to the GPU and mounted filesystem. For
reproduction on a different host, the weights and source download into the
local cache after authentication.

## Compare with the original run

The [Lambda reference record](../examples/vicuna-lambda-reference.json)
contains the original manifests, code hashes, smoke checks, and throughput
measurements. The pilot sampled **29,594 train** and **3,493 validation**
conversations for **64,883 rows**. Its batching trial used
`random.Random(42).sample(range(33087), 512)` on the prepared pilot input,
then kept those source indices in their original order. Batch sizes 8 and
32 ran on that same subset. The notebook uses the winning batch size of 32.

The pinned source, labels, split counts, and input SHA-256 should match
exactly. Features should be compared numerically across machines and kernels.
Timings depend on the GPU, cache, workload length, and storage. The original
eager, cold-cache generation diagnostic found a maximum feature relative L2
difference of 0.28% on the five smoke prompts. A warm replay only recomputed
11 of 427 positions, so the eventual scheduler needs a plan for cached
activations if its head uses pooled prompt features.

Each shard has a commit marker recording byte sizes and checksums. For a
completed dataset, the notebook verifies the label tables and reads the
first and last activation shards. For a full file audit, rehash every NPZ:

```bash
python -m scripts.audit_vicuna_dataset \
  --input "$WORK/prepared-pilot10" --output "$WORK/features-pilot10" \
  --all-feature-hashes
```

Keep the original prepared inputs, feature shards, and run reports on
private storage. The repository reference contains aggregate results and
manifests. Anyone replicating the extraction obtains source access directly
from Hugging Face.

## Reproduce the pilot baselines

The [length-model notebook](../notebooks/vicuna_length_model.ipynb) previews
the pilot. The baseline runner fits ridge and two-layer MLP models on CPU.
Use a fresh output directory to repeat the experiment:

```bash
.venv/bin/python -m scripts.train_vicuna_baselines \
  --data "$WORK/features-pilot10" --output "$WORK/pilot10-baselines-repro"
```

The runner fits scaling on train, uses raw historical response tokens as the
target, and reports MSE, MAE, and R² on the fixed validation split. Each MLP
has one 128-unit GELU hidden layer and one output layer. It selects its
checkpoint using validation MSE. The test split stays reserved for the final
comparison. The output includes a data-manifest hash, hyperparameters,
checkpoints, per-epoch validation metrics, and validation predictions. See
the [recorded baseline results](../examples/vicuna-pilot10-baselines.json).

## Reproduce the residual study

```bash
.venv/bin/python -m scripts.analyze_vicuna_residuals \
  --data "$WORK/features-pilot10" --base "$WORK/pilot10-baselines" \
  --output "$WORK/pilot10-residuals-repro"
```

The target residual is historical length minus the last-token MLP's
prediction. The correction models learn on five-fold out-of-fold residuals,
with each conversation confined to one fold. Corrections are tested on the
original validation predictions. A spline of the base prediction serves as
a calibration control and is included in the pooled-feature correction
models. The study tests all seven nonempty combinations of the last-8,
last-32 and full-prompt means with ridge, then checks selected combinations
with a small MLP. The test split remains separate.

Repeat the ridge comparison with stronger regularization by adding
`--strong-ridge-from "$WORK/pilot10-residuals-repro"` and using a fresh output
directory. That reuses the original cross-fit predictions.

See the [residual plot](../examples/figures/last-token-residuals.png),
[correction comparison](../examples/figures/residual-corrections.png), and
[aggregate results](../examples/vicuna-pilot10-residuals.json).

## Reproduce the ridge feature study

```bash
.venv/bin/python -m scripts.study_vicuna_ridge_features \
  --data "$WORK/features-pilot10" --baseline "$WORK/pilot10-baselines" \
  --output "$WORK/pilot10-ridge-study-repro"
```

The study ranks the last-token dimensions by standardized ridge coefficient
magnitude and by marginal target correlation, both on train. It refits ridge
at fixed feature budgets, compares to equally sized random subsets, and drops
top-ranked or random groups to check redundancy. PCA is fit on train. A
conversation-grouped split of the training rows measures coefficient ranking
stability. The original validation split is used for scoring.
See the [feature ablation plot](../examples/figures/ridge-feature-ablation.png)
and the [aggregate results](../examples/vicuna-pilot10-ridge-study.json).

## Reproduce the engineered LightGBM study

```bash
.venv/bin/python -m scripts.build_vicuna_gbt_features \
  --data "$WORK/features-pilot10" --output "$WORK/gbt-repro/engineered.npz"
.venv/bin/python -m scripts.train_vicuna_gbt \
  --data "$WORK/features-pilot10" --engineered "$WORK/gbt-repro/engineered.npz" \
  --output "$WORK/gbt-repro/results"
```

Install `requirements-training.txt` in the extraction environment. The
feature builder streams one committed shard at a time and masks left-padding.
It generates scalar norms and geometry summaries from stored pooled vectors,
adjacent-token trajectories, rolling means, and exponentially weighted
means. The tree study compares leaf budgets on train and validation, fits PCA
only on train, and evaluates feature-family removal by refitting on train.
All models predict raw historical token length. LightGBM's native TreeSHAP
contributions are checked against its predictions before plotting. Model
files, scores, and the feature archive remain on private Lambda storage.

See the [aggregate results](../examples/vicuna-pilot10-gbt.json) and
[engineered-feature SHAP plot](../examples/figures/engineered-treeshap.png).

## Reproduce tree pruning and the MLP depth and width sweep

Both studies use the completed 10% pilot. Create new output directories to
repeat them:

```bash
.venv/bin/python -m scripts.prune_vicuna_gbt \
  --data "$WORK/features-pilot10" --engineered "$WORK/pilot10-gbt/engineered.npz" \
  --reference "$WORK/pilot10-gbt/results/summary.json" \
  --output "$WORK/pilot10-gbt-pruning-repro"
.venv/bin/python -m scripts.sweep_vicuna_mlp \
  --data "$WORK/features-pilot10" --output "$WORK/pilot10-mlp-sweep-repro"
```

TreeSHAP ranks features on a held-out subset of training conversations. The
pruner keeps higher-ranked features when absolute Spearman correlation is
at least 0.95 on a training sample. It refits each feature set at the same
63-leaf capacity before scoring the original validation split.

The MLP sweep compares a linear head and two or three affine layers at
hidden widths 32, 128, and 256. Hidden layers use GELU and 25% dropout.
Train and validation curves both use evaluation mode, so dropout is disabled
for scoring. Loss is MSE in raw token units. The runner keeps a checkpoint
at the lowest validation MSE for each architecture.

[Tree pruning plot](../examples/figures/gbt-feature-pruning.png) ·
[MLP loss curves](../examples/figures/mlp-train-validation.png) ·
[Aggregate results](../examples/vicuna-pilot10-shape-study.json)
