# Repository layout and GPU setup

Experiments, training, and modified vLLM source live in one repository:

```text
predbatch/
  scripts/             dataset, training, replay, and plotting entry points
  serving_tests/       serving evaluations (latency vs rate, SLO goodput, case studies)
  experiments/         layer ablation
  paper/               paper sections and figure script
  configs/
  docs/
  models/              bundled predictor checkpoints
  tests/               offline unit tests
  third_party/vllm/    complete modified vLLM source, imported with git subtree
  data/, runs/         prompts and results, created locally and not tracked
```

`third_party/vllm` contains ordinary tracked files. A normal clone includes them;
there is no nested Git repository or submodule to initialize. The subtree import
has already happened. Keep vLLM's license and notices in the imported tree.

## Install the fork on a GPU node

Run from this repository's root on Linux x86-64 with Python 3.12 and an A100.
The runtime lock uses CUDA 13.2 wheels; the NVIDIA driver must support them.
Use a separate environment from the stock baseline and vLLM 0.20.2 extraction
environments. Install `uv` using its [installation guide](https://docs.astral.sh/uv/getting-started/installation/)
if it is not already available.

```bash
uv venv --python 3.12 .venv-fork
source .venv-fork/bin/activate
uv pip install -r requirements-vllm-fork.txt

VLLM_VERSION_OVERRIDE=0.0.0+predbatch \
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=87d2ad0e7e80d84105cc927efe0e1af77fd1c70c \
VLLM_PRECOMPILED_WHEEL_VARIANT=cu132 \
  uv pip install --no-deps --build-constraint requirements-vllm-build.txt \
    --extra-index-url https://download.pytorch.org/whl/cu132 \
    --index-strategy unsafe-best-match \
    -e ./third_party/vllm
uv pip check

python - <<'PY'
from pathlib import Path
import vllm
from vllm.v1.worker.length_predictor import LengthPredictor

package = Path(vllm.__file__).resolve().parent
assert package == (Path.cwd() / "third_party/vllm/vllm").resolve(), package
assert list(package.glob("_C*.so")), "Compiled vLLM kernels are missing"
print("vLLM source:", package)
PY
```

The version override and explicit wheel commit avoid Git history detection in
the squashed subtree. The CUDA variant is fixed rather than selected from the
current driver. Runtime dependencies are installed from their lock before the
editable engine, and the build constraint pins its isolated build dependencies.
`uv pip check` checks the installed engine's declared runtime requirements.
For source builds or a deliberate CUDA upgrade, follow the
[bundled CUDA installation guide](../third_party/vllm/docs/getting_started/installation/gpu.cuda.inc.md)
and regenerate the relevant locks. Do not substitute an unrelated latest wheel.

On the shared Lambda filesystem, [node setup](lambda-node.md) uses the same locks
and wheel commit through `bash scripts/setup_node.sh`, with `.venv` as its
environment directory.

## Prepare the workload, model, and reference

The replay needs the English any-turn test JSONL and its `.jsonl.meta.json`
sidecar, plus pinned Vicuna weights. In the activated fork environment, follow
the [export and model download steps](vicuna-vllm.md#export-fixed-prompts).
Skip that guide's stock installation and manual server startup; the replay
runner starts a fresh server for each configuration. Authenticate with Hugging
Face and accept the LMSYS access conditions before exporting.

Create the directories used by the download commands first:

```bash
mkdir -p data runs/vicuna-baseline
```

Downloaded inputs and generated results are ignored by Git and are absent from
a fresh clone. Export the JSONL and metadata together; do not substitute an earlier
first-turn workload or create metadata by hand. The model download step writes
`runs/vicuna-baseline/model-path.txt`, which the runner reads.

Create an FCFS reference and compare the trained predictor and an oracle arm:

```bash
bash scripts/run_lease_replay.sh fcfs-sync lease-mlp lease-80
```

With no arguments, the runner runs `fcfs-sync lease-100 lease-80 lease-50`.
It can generate its own FCFS reference before the oracle arms. For an explicit
reference in a new experiment directory:

```bash
OUT=runs/my-replay bash scripts/run_lease_replay.sh fcfs-sync
OUT=runs/my-replay BASELINE=runs/my-replay/fcfs-sync.json \
  bash scripts/run_lease_replay.sh lease-mlp lease-80
```

Without an explicit `BASELINE`, the runner uses the reference under
`runs/vicuna-baseline` when it exists, otherwise `OUT/fcfs-sync.json`. Use a
reference produced by the same fork, hardware, and workload settings. A reused
oracle lookup must match both the dataset and the reference.

`DATASET`, `BASELINE`, and `OUT` accept absolute paths or paths relative to the
repository root. `MODEL_DIR` can point to the pinned model snapshot instead of
using `model-path.txt`. `VLLM_FORK` can select another compatible source checkout;
install that checkout's matching compiled libraries in the active environment.
The runner adds the selected fork to `PYTHONPATH` and verifies the import path.

Run provenance in `vllm-fork.txt` records the project commit and working-tree
status, covering both engine and experiment code. Environment and GPU details
are recorded beside the results. Retain the workload metadata and checkpoints
as well as the result JSONs. Root Ruff checks exclude `third_party/vllm`; run
engine-specific checks from the imported directory.

## Later upstream updates

Commit future engine and experiment changes in this repository. Upstream updates
are deliberate subtree imports, resolved and tested like other merges. Choose a
reviewed release tag or commit, update the compatible wheel and dependency locks,
then rerun the GPU comparison before adopting the upgrade. No original personal
fork checkout is needed for normal installation or development.
