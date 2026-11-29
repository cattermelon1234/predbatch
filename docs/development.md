# Development

The current executable workflow is a standalone Vicuna/LMSYS exporter plus the stock vLLM server and benchmark client. There is no local package to install; `pyproject.toml` contains only Ruff configuration.

## Layout

```text
scripts/export_vicuna_lmsys.py  self-contained prompt export and provenance
scripts/plot_vllm_results.py   standalone result/log analysis and figure export
tests/test_vicuna_export.py    offline exporter checks
tests/test_plot_vllm_results.py  result units, filtering, alignment, and log checks
docs/vicuna-vllm.md            current A100 run instructions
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

The core tests need only the standard library. They check first-turn formatting, exclusion of reference answers, token-based deduplication, deterministic held-out splits, context-budget filtering, atomic output behavior, provenance, and standalone script execution. Plot-data tests check timing units, failed-request filtering, single-token TPOT, array alignment, explicit versus reconstructed E2E, server-log percentages/timestamps, and client concurrency. A rendering smoke test runs when Matplotlib is installed and otherwise skips. Tests do not download LMSYS or model weights.

Actual export requires `datasets`, `transformers`, `fschat`, `sentencepiece`, and Hugging Face authentication. Install vLLM in a fresh environment following the run guide so its serving dependencies are resolved together.

Preserve model/dataset revisions, label conventions, split membership, and input checksums when extending the workflow. Keep downloaded datasets, generated answers, access tokens, and weights out of Git.
