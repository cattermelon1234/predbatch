# Vicuna layer and head ablation

Compare **Ridge, MLP-128, and MLP-256 at layers 0, 10, 20, 30, 40**, plus one
prompt-token-count linear regression. The default grid has 16 configurations:
five Ridge fits, ten MLP configurations with three seeds each, and one prompt
baseline, for 36 saved fits. Every head is trained from scratch on the same rows.

This folder is independent of the existing training scripts and vLLM serving
configuration. It reuses the conversation preparation and historical length
labels from `scripts/build_vicuna_dataset.py`. It does not regenerate answers.

## Data reuse and split contract

Preferred input is the original prepared dataset containing `manifest.json` and
`inputs.jsonl`, typically `data/vicuna-prepared`. Each entry holds a conversation's
longest tokenized prefix and the boundaries and reply lengths for its eligible
turns. We select complete conversations, preserve their token IDs and labels,
and compute features for all selected turns at once using causal attention.

If only the old feature dataset remains (`data/vicuna-last-token`, for example),
`--source-data` selects conversation IDs from its original train/validation CSVs,
retrieves those exact conversations from the pinned LMSYS revision, and checks
the turn indices, prompt lengths, and reply lengths before accepting them. This
route reads the dataset again but does not load the old feature matrices.

Both routes require the existing English `vicuna-13b`, Vicuna-13B-v1.5, tokenizer,
and dataset revisions. The older `ESE6800/.../prepared_smoke` format has a
different split contract and is intentionally not silently reused.

For a 2,000-conversation experiment, select 1,600 original training conversations
and 400 original validation conversations. Divide the latter deterministically
into 200 experiment-validation and 200 experiment-test conversations. No original
training conversation enters either evaluation split. All turns from a
conversation stay together. Original membership is stored as `source_split`.
This requires enough original validation conversations; selection fails clearly
if the source is too small. `--conversations 100` creates an 80/10/10-conversation
pilot, useful for checking the pipeline rather than a strong layer ranking.

The experiment test split is a new holdout for these freshly trained heads,
drawn from the old validation partition, **not** the untouched global LMSYS test
partition. The original published MLP used that old validation data for model
selection, so its published scores/weights are not a matched test baseline here.
Use a new global-test study for final deployment claims after this exploratory
comparison. Training never evaluates this experiment's test rows. A separate
evaluation command reports the predeclared grid after training is frozen.

If training inputs and labels are unavailable, `--fresh` explicitly samples
new conversations from the same pinned HF source. The default never silently
substitutes fresh data. Its sampler uses a seeded streaming-buffer shuffle and
keeps the required number in each original split; it is not a uniform sample
of the entire corpus. Sampling/recovery needs LMSYS access and HF authentication.

## Environment

Run commands from the project root. Use a separate environment: the existing
extractor pins vLLM 0.20.2, while serving uses the newer fork. This experiment
uses Transformers directly and needs neither vLLM nor a second copy of Vicuna's
weights if the existing Hugging Face cache is available.

On the same CUDA-13 GPU setup used by this project:

```bash
source scripts/node_env.sh
uv venv --python 3.12 experiments/layer_ablation/.venv
uv pip install --python experiments/layer_ablation/.venv/bin/python \
  -r experiments/layer_ablation/requirements.txt --torch-backend=cu132
source experiments/layer_ablation/.venv/bin/activate
```

`node_env.sh` retains the shared HF cache and login. For a different GPU/driver,
install a compatible PyTorch build rather than assuming `cu132` is appropriate.
Extraction defaults to an unquantized FP16 model on CUDA, batch size one.

## Prepare the matched subset

Locate existing training artifacts on the shared filesystem (this lists paths,
not conversation content, and skips HF/uv caches and the vLLM source):

```bash
python -m experiments.layer_ablation.prepare --discover /lambda/nfs/ese6800
```

Reuse prepared training inputs, substituting the directory printed above:

```bash
python -m experiments.layer_ablation.prepare \
  --prepared data/vicuna-prepared --conversations 2000
```

Or recover the original conversations from existing training labels:

```bash
python -m experiments.layer_ablation.prepare \
  --source-data data/vicuna-last-token --conversations 2000
```

Without a source flag, preparation searches supported artifacts under `data/`,
preferring prepared inputs over label-only datasets. Read its printed source
and provenance. For an explicit fresh-data pilot instead:

```bash
python -m experiments.layer_ablation.prepare --fresh --conversations 100
```

Use a new `--output` directory for a different subset; preparation never
overwrites one. With the same source and seed, conversation selection is
deterministic; the retained tokenized conversations are bounded by the requested
subset size. Label CSVs are streamed by conversation, matching the existing
writer's ordering; noncontiguous duplicate conversation IDs are rejected.

## Extract only five vectors per turn

```bash
python -m experiments.layer_ablation.extract
```

Defaults: prepared inputs under `experiments/layer_ablation/artifacts/prepared`,
features under `artifacts/features`, layers `0 10 20 30 40`, batch size one.
Use `--prepared`, `--output`, `--layers`, or `--batch-size` to override them.

Layer conventions are explicit:

| Layer | Representation at each turn's last prompt token |
| --- | --- |
| 0 | Token embedding before any transformer blocks |
| 10, 20, 30 | Complete residual stream after that numbered block |
| 40 | Final RMSNorm output, matching the current predictor's convention |

Layer 40 is **normalized**, whereas the intermediate block outputs are not.
All heads use train-only coordinate standardization, but these are still
different representation conventions. Interpret this as a practical predictor
comparison; a pure depth-versus-normalization study would add raw block 40.

Forward hooks gather only existing prompt-boundary positions and immediately
copy the selected vectors to CPU. They do not retain every token from every
layer. A full Vicuna forward pass is still required per conversation; all five
representations are captured in that same pass. No decoding is performed.
A causal-prefix check ensures that packed future turns do not alter preceding
features. Native arrays are FP16; the heads train in FP32.

Layer 0 is a negative control: the embedding of a common final assistant-marker
token can be identical across prompts. Training records the fraction of constant
coordinates rather than silently changing layer 0 to mean pooling.

Storage for five vectors is 50 KiB per turn: 10,000 selected turns use about
488 MiB, plus small labels/manifests and the existing model cache. The extractor
prints the actual allocation before loading model weights, memory-maps each
layer independently, and saves progress after each batch. Rerun the exact
command to resume a `.partial` run. Changed inputs, layers, batch size, runtime,
or extractor code reject resume instead of mixing features.

## Train and freeze the grid

```bash
python -m experiments.layer_ablation.train --device cuda
```

The default models directory is `artifacts/models`. Training settings are shared
across layers: MLP widths 128/256, seeds 42/43/44, ReLU, dropout 0.25, AdamW at
0.001 with weight decay 0.01, batch size 128, at most 100 epochs, patience 10.
The small-subset training budget is deliberately longer than the old full-data
trainer's 12 epochs. Override it with `--epochs`, `--patience`, `--batch-size`,
`--widths`, and `--seeds`; use identical choices for all layers.

MLPs predict standardized raw reply length. Feature and target normalization use
training rows only and are folded into the saved weights. Validation token MSE
selects each checkpoint, and mean validation MSE across seeds selects the reported
configuration. Predictions are floored at zero for scoring, as in the old trainer.
These are historical reply lengths without added BOS/EOS, not reasoning
correctness, natural EOS time, or remaining decode lengths.

Ridge uses the existing per-example penalty convention, `alpha = 0.01 * N_train`,
on standardized features, with matrix-free conjugate gradients to avoid allocating
a 5,120-square Gram matrix. Solver convergence is checked. The prompt baseline is
ordinary least squares on `prompt_token_count` with an intercept and is fit once.

Outputs include all seed-level validation metrics, a 16-configuration summary,
epoch histories, feature-variance diagnostics, and data-only safetensors weights.
The checkpoint contract is deliberately **not** vLLM's serving contract: loading
intermediate-layer weights into a final-layer serving head must fail, not silently
feed the wrong features. No changes to serving or existing checkpoints are needed
for this offline study.

## Evaluate once and plot

```bash
python -m experiments.layer_ablation.evaluate
```

The default `artifacts/evaluation` contains:

- `test_runs.csv`, `test_summary.csv`: MAE, MSE/RMSE, R², Pearson, Spearman.
- `paired_mae_vs_final_mlp.csv`: differences from final-layer MLP-128, with
  conversation-cluster bootstrap intervals (negative favors the candidate).
- `test_predictions.npz`: predictions and example conversation IDs.
- `comparison.png` / `.svg`: the three model curves and prompt-length baseline.

Seed variation in plots is separate from evaluation-sample uncertainty. Paired
intervals compare absolute errors averaged across training seeds and resample
whole conversations. They are exploratory, without multiple-comparison correction;
do not tune configurations on the test table or declare a universal best layer
from overlapping/noisy intervals. Layer 0 can have undefined correlation; this
is reported as an empty value, not a made-up zero.

Each command supports `--help`. Outputs are ignored under this folder's
`artifacts/`; put any alternative output path outside tracked source. The default
baseline and experiment do not read or overwrite the existing MLP checkpoint.

## Layer-delta follow-up

`delta.py` asks whether differences between layers carry length information beyond layer 20.
It trains Ridge, MLP-128 and MLP-256 (three seeds) on each feature set, with the same settings
as `train.py`, and reports validation and test scores. Paired test MAE is compared with layer 20
for the same model type.

| Set | Input |
| --- | --- |
| `l20` | Layer 20 (baseline) |
| `d20_10`, `d30_20` | Layer 20 − 10, layer 30 − 20 |
| `l20+d20_10`, `l20+d30_20` | Layer 20 concatenated with that delta |
| `r40` | Raw block-40 output, before the final RMSNorm |
| `d40r_20` | Raw block 40 − layer 20: everything blocks 21–40 add |
| `l20+d40r_20` | Layer 20 concatenated with that delta |

Layer 0 is excluded: it is the same template-token embedding for every turn, so a 0-to-20 delta
equals layer 20 after mean-centering. The raw-block sets need a second extraction from the same
prepared subset; it captures layer 20 again so each delta comes from a single forward pass:

```bash
python -m experiments.layer_ablation.extract --layers 20 40 --raw-final \
  --output experiments/layer_ablation/artifacts/features_raw40
python -m experiments.layer_ablation.delta \
  --raw-data experiments/layer_ablation/artifacts/features_raw40
```

Without `--raw-data`, only the sets built from the existing features run. With about 200 test
conversations, differences inside roughly ±5 tokens of MAE are unresolved.

## Local verification

Install pytest in the experiment environment and run from the project root:

```bash
uv pip install --python experiments/layer_ablation/.venv/bin/python pytest
python -m pytest experiments/layer_ablation/tests -q
```

Tests use a small, randomly initialized **real LlamaModel**, with no network or
13B weights. They check layer hooks against model outputs, causal prefix and
padding alignment, interrupted-run resume, original label recovery, grouped
splits, Ridge against a closed-form solution, the complete 16-configuration grid,
and checkpoint reload/evaluation. A real A100 collection still needs validation
on the GPU node before spending the full experiment budget.
