#!/usr/bin/env bash
# Compare priority scores with eight-step leases and an identical output trace.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/node_env.sh
source .venv/bin/activate
export PYTHONPATH="$PWD/third_party/vllm${PYTHONPATH:+:$PYTHONPATH}"

out=runs/sjf-score-replay
reference=runs/kv-admission-overnight/reference.json
trace="$out/reference.json"
mkdir -p "$out"
exec 9>runs/.kv-admission-overnight.lock
flock 9
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
  echo "The A100 is busy with another process." >&2
  exit 1
fi

python - "$reference" "$trace" <<'PY'
import json
import sys
from pathlib import Path

source, trace = map(Path, sys.argv[1:])
data = json.loads(source.read_text())
assert len(data["requests"]) >= 200
data["requests"] = data["requests"][:200]
if trace.is_file():
    if json.loads(trace.read_text()) != data:
        raise SystemExit("Saved SJF trace differs from the overnight reference")
else:
    pending = trace.with_suffix(".tmp")
    pending.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    pending.replace(trace)
PY

for arm in sjf-prefix sjf-decode sjf-sum; do
  result="$out/$arm-r2-s42-kv192.json"
  if [[ ! -f "$result" ]]; then
    echo "Starting $arm"
    timeout --kill-after=15s 1500s python -u scripts/kv_admission_replay.py run \
      --trace "$trace" --out "$out" --arm "$arm" --rate 2 --seed 42 --kv-blocks 192 \
      >>"$out/$arm.log" 2>&1
  fi
  python scripts/kv_admission_replay.py report --out "$out"
done
