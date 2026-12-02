# Vicuna length predictor checkpoint

[Download the MLP weights](mlp128.safetensors) for testing the length-aware
scheduler. From the repository root, set `predictor_checkpoint` to
`models/vicuna-length-predictor/mlp128.safetensors` in the fork's
`additional_config.length_aware_scheduler`.

The head is a 5,120 → 128 → 1 MLP with ReLU and dropout probability 0.25,
trained for the unquantized FP16
`lmsys/vicuna-13b-v1.5` revision
`c8327bf999adbd2efe2e75f6509fa01436100dc2`. It takes the final RMSNorm hidden
state at the last prompt token and predicts total response text tokens.
Feature and target normalization are folded into the weights.

The serving head uses `Linear → ReLU → Dropout → Linear` in evaluation mode.
This bundled checkpoint uses the earlier `layers.2.*` output-layer names;
the loader maps them to `layers.3.*`. Retraining or converting this file is not
required. New training exports use `layers.3.*` and record the dropout probability.

The checkpoint was selected at epoch 11 on the English any-turn dataset
described in the [predictor guide](../../docs/vicuna-predictor.md).
It used 581,333 training rows and scored 0.6898 R² and 70.1 tokens MAE on
68,871 historical validation replies.

SHA-256
`b68af6d5a68fcf0ede8acbbd99870cf29890d93624086ebb6e2e61a4b19040be`

## Layer-20 head

[`layer20-mlp128.safetensors`](layer20-mlp128.safetensors) has the same
architecture but reads the residual stream after decoder block 20 (before any
normalization) at the last prompt token. It uses `contract_version="2"` with
`hidden_layer="20"`, which the fork's predictor supports. It was trained with
`scripts/train_vicuna_full.py --width 128 --epochs 50 --patience 5` on the same
training rows and selected at epoch 21: 0.7122 R² and 68.2 tokens MAE on the same
validation replies.

SHA-256
`0cbb11432d813c892052142dd64529000621a4813583a62e8400f0be14e4cddd`
