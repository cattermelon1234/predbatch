# Development

The current executable workflow is a standalone Vicuna/LMSYS exporter plus the stock vLLM server and benchmark client. There is no local package to install; `pyproject.toml` contains only Ruff configuration.

## Layout

```text
scripts/export_vicuna_lmsys.py  self-contained prompt export and provenance
tests/test_vicuna_export.py    offline exporter checks
docs/vicuna-vllm.md            current A100 run instructions
PLAN.md                       broader research plan
configs/, examples/           historical simulator examples
```

Other simulator documents are marked as historical references. The former simulator package and its tests/sweep driver are temporarily removed.

## Verification

```bash
python3 -m unittest discover -s tests -v
python3 scripts/export_vicuna_lmsys.py --help
ruff check .
ruff format --check .
```

The tests need only the standard library. They check first-turn formatting, exclusion of reference answers, token-based deduplication, deterministic held-out splits, context-budget filtering, atomic output behavior, provenance, and running the script outside the repository without installing a package. They do not download LMSYS or model weights.

Actual export requires `datasets`, `transformers`, `fschat`, `sentencepiece`, and Hugging Face authentication. Install vLLM in a fresh environment following the run guide so its serving dependencies are resolved together.

Preserve model/dataset revisions, label conventions, split membership, and input checksums when extending the workflow. Keep downloaded datasets, generated answers, access tokens, and weights out of Git.
