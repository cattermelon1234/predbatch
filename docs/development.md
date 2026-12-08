# Development

The current workflow includes benchmark prompt export, vLLM replay, and Vicuna length-head training. Run scripts from the repository root. `pyproject.toml` contains the Ruff configuration.

## Layout

```text
scripts/export_vicuna_lmsys.py  self-contained prompt export and provenance
scripts/build_vicuna_dataset.py  prepare and extract last-token features
scripts/train_vicuna_full.py     train and score Ridge and MLP heads
scripts/plot_vllm_results.py   standalone result/log analysis and figure export
tests/test_vicuna_export.py    offline exporter checks
tests/test_plot_vllm_results.py  result units, filtering, alignment, and log checks
docs/vicuna-vllm.md            current A100 run instructions
docs/vicuna-predictor.md       predictor dataset and training
docs/plotting.md               plotting commands and measurement definitions
PLAN.md                       broader research plan
examples/                     example result summary and historical simulator inputs
configs/                      historical simulator configurations
```

Other simulator documents are marked as historical references. The former simulator package and its tests/sweep driver are temporarily removed.

## Verification

```bash
python3 -m unittest discover -s tests -v
python3 scripts/export_vicuna_lmsys.py --help
ruff check .
ruff format --check .
```

The core tests need only the standard library. They check any-turn formatting, source filtering, conversation splits, and the standalone exporter. Plot-data tests cover timing, filtering, alignment, and logs. The dataset-resume check runs when NumPy is installed. Tests do not download LMSYS or model weights.

Actual export requires `datasets`, `transformers`, `fschat`, `sentencepiece`, and Hugging Face authentication. Install vLLM in a fresh environment following the run guide so its serving dependencies are resolved together.

## Dependency locks

`requirements-vllm.txt` pins the stock baseline runtime. `requirements-vllm-fork.txt`
pins the bundled fork's runtime, and `requirements-vllm-build.txt` pins its isolated
build dependencies. They target Python 3.12 on Linux x86-64 with CUDA 13.2 wheels.
The `.in` files are the editable inputs; the fork inputs also read its checked-in
CUDA requirements. The extraction environment retains its separate
`requirements-vicuna-extraction.txt` pins for vLLM 0.20.2.

The serving locks were resolved with uv 0.11.32. To deliberately update one,
edit its `.in` inputs and compile from the repository root:

```bash
uv pip compile requirements-vllm.in \
  --python-version 3.12 --python-platform x86_64-manylinux_2_31 \
  --extra-index-url https://download.pytorch.org/whl/cu132 \
  --index-strategy unsafe-best-match --emit-index-url --no-annotate \
  -o requirements-vllm.txt
```

Use `requirements-vllm-fork.in` or `requirements-vllm-build.in` and the matching
output filename for the other locks. The explicit CUDA index makes local version
pins such as `torch==2.14.0+cu132` installable. Regeneration resolves metadata for
the target platform; it does not run CUDA or establish serving performance.
After an update, install in a fresh GPU environment, run `uv pip check`, export a
smoke workload, and run the FCFS/predictor comparison before treating it as a new
benchmark reference. Preserve the prompt checksum and record the environment,
driver/GPU, and project commit with each run; pinned packages do not make GPU
timings identical across runs or hardware.

Preserve model/dataset revisions, label conventions, split membership, and input checksums when extending the workflow. Keep downloaded datasets, generated answers, access tokens, and training run outputs out of Git.
