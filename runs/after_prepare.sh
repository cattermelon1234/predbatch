#!/usr/bin/env bash
set -uo pipefail
cd ~/ese6800/predbatch
source scripts/node_env.sh
PY=.venv-extract/bin/python

echo "$(date) waiting for prepare to exit"
while pgrep -f "build_vicuna_dataset prepare" >/dev/null; do sleep 60; done
if [ ! -f data/vicuna-prepared/manifest.json ]; then
  echo "$(date) prepare did not finish; see runs/prepare.log"; exit 1
fi
echo "$(date) prepare done"

FEATURES=data/vicuna-layer20
if ! $PY -m scripts.build_vicuna_dataset extract --layer 20 --batch-size 4 \
     --input data/vicuna-prepared --output $FEATURES 2>&1 | tee runs/layer20-extract.log; then
  echo "$(date) batch 4 failed; retrying with batch 1"
  FEATURES=data/vicuna-layer20-b1
  $PY -m scripts.build_vicuna_dataset extract --layer 20 --batch-size 1 \
    --input data/vicuna-prepared --output $FEATURES 2>&1 | tee runs/layer20-extract-b1.log || exit 1
fi
echo "$(date) extraction done: $FEATURES"

$PY -m scripts.train_vicuna_full --data $FEATURES \
  --output runs/vicuna-heads-layer20 --width 128 --epochs 50 --patience 5 \
  2>&1 | tee runs/layer20-train.log || exit 1
echo "$(date) training done"
$PY -c "import json; m=json.load(open('runs/vicuna-heads-layer20/summary.json'))['mlp']; print('best epoch', m['best_epoch'], m['validation'])" \
  | tee runs/layer20-result.txt
