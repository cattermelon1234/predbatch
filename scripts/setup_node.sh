#!/usr/bin/env bash
# Prepare a fresh Lambda GPU node that mounts the shared filesystem. Safe to rerun:
# artifacts are reused and dependencies are reconciled with the pinned locks.
#   bash scripts/setup_node.sh
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJECT_ROOT"
# shellcheck source=scripts/node_env.sh
source scripts/node_env.sh
DATASET=data/vicuna13b-test-any-turn.jsonl

step() { printf '\n== %s\n' "$*"; }

step "Shell environment"
line="source $PROJECT_ROOT/scripts/node_env.sh"
grep -qxF "$line" ~/.bashrc 2>/dev/null || echo "$line" >> ~/.bashrc
echo "HF_HOME=$HF_HOME"
echo "UV_PYTHON_INSTALL_DIR=$UV_PYTHON_INSTALL_DIR"

step "uv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version

step "GPU"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

step "Python environment (.venv)"
if ! .venv/bin/python -V >/dev/null 2>&1; then
  echo "Creating .venv (missing, or its interpreter lived on a previous node)"
  rm -rf .venv
  uv venv --python 3.12 .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install -r requirements-vllm-fork.txt
vllm_ready() {
  (cd / && python - "$PROJECT_ROOT" <<'PY'
import sys
from pathlib import Path

import vllm
import vllm.length_aware.oracle  # noqa: F401

package = Path(vllm.__file__).resolve().parent
expected = Path(sys.argv[1]) / "third_party" / "vllm" / "vllm"
kernels = sorted(p.name for p in package.glob("_C*.so"))
if package != expected.resolve() or not kernels:
    sys.exit(f"vllm at {package}; compiled kernels: {kernels or 'none'}")
print("vllm from", package, "kernels:", ", ".join(kernels))
PY
  )
}
if ! vllm_ready 2>/dev/null; then
  echo "Installing bundled vLLM from third_party/vllm (precompiled kernels)"
  VLLM_VERSION_OVERRIDE=0.0.0+predbatch \
  VLLM_USE_PRECOMPILED=1 \
  VLLM_PRECOMPILED_WHEEL_COMMIT=87d2ad0e7e80d84105cc927efe0e1af77fd1c70c \
  VLLM_PRECOMPILED_WHEEL_VARIANT=cu132 \
    uv pip install --no-deps --build-constraint requirements-vllm-build.txt \
      --extra-index-url https://download.pytorch.org/whl/cu132 \
      --index-strategy unsafe-best-match \
      -e ./third_party/vllm
fi
uv pip check
vllm_ready
python -c "import fastchat"

step "Benchmark workload ($DATASET)"
if [[ -f "$DATASET" && -f "$DATASET.meta.json" ]]; then
  echo "present"
else
  if ! hf auth whoami >/dev/null 2>&1; then
    echo "Log in to Hugging Face first (LMSYS-Chat-1M is gated), then rerun:" >&2
    echo "  source .venv/bin/activate && hf auth login" >&2
    exit 1
  fi
  mkdir -p data
  python scripts/export_vicuna_lmsys.py --output "$DATASET" \
    --count 1000 --split test --seed 42 --max-context 4096 --output-budget 2048
fi

step "Model weights"
mkdir -p runs/vicuna-baseline
python - "$DATASET.meta.json" <<'PY'
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

meta = json.loads(Path(sys.argv[1]).read_text())
path = snapshot_download(meta["model"], revision=meta["model_revision"])
Path("runs/vicuna-baseline/model-path.txt").write_text(path + "\n")
print("model at", path)
PY

step "Ready"
echo "Run inside tmux:"
echo "  cd $PROJECT_ROOT && source .venv/bin/activate"
echo "  PYTHONUNBUFFERED=1 bash scripts/run_lease_replay.sh fcfs-sync lease-mlp lease-80"
