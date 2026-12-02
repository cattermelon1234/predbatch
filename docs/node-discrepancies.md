# Discrepancies between the docs/scripts and the current GPU node

Found on 2026-11-30 while getting the closed-batch runner (then
`scripts/run_closed_batch.sh`, now `serving_tests/closed_batch.py`) running on the
A100-40GB node (`/lambda/nfs/ese6800/predbatch`). Each item lists what the repo
assumes, what is actually on the node, what is affected, and how the
closed-batch script handles it.

## Summary

| # | Repo assumes | Node actually has | Breaks |
|---|---|---|---|
| 1 | `--tokenizer-mode slow` | Fork had no `slow` mode (fixed in `570671c`) | `run_lease_replay.sh`, `vicuna-vllm.md`, `workload-sweeps.md` |
| 2 | `data/vicuna13b-test-any-turn.jsonl` + `fcfs-any-turn-r2-s42-cap2048.json` | Only first-turn `vicuna13b-test.jsonl` and its baselines | `run_lease_replay.sh`, `vicuna-vllm.md`, `workload-sweeps.md`, `plotting.md`, README |
| 3 | `.venv-vllm` | `.venv-vllm` is broken; `.venv-vllm312` is the working env | README, `vicuna-vllm.md` |
| 4 | `vllm[bench]` deps present | Were missing from `.venv-vllm312` (now installed) | any `vllm bench serve` |
| 5 | `import vllm` from repo root resolves to `third_party/vllm` | Resolves to untracked `predbatch/vllm/` | `python -c` / `python -m` checks from the root |
| 6 | Model weights cached | Were not present (now downloaded) | every server launch |

## 1. `--tokenizer-mode slow` is not supported

> **Update:** fixed in the fork by `40cf7ed` and `570671c` (2026-11-30),
> which restore the `slow` tokenizer and renderer modes. Stock vLLM
> 0.34.0 and the closed-batch script still use the default (`auto`).

`run_lease_replay.sh` (server and client), `docs/vicuna-vllm.md` (lines 114 and
156) and `docs/workload-sweeps.md` (line 74) pass `--tokenizer-mode slow`. The
bundled fork (`third_party/vllm`, version `0.34.1rc1.dev337+g87d2ad0e7`) only
registers `auto`, `hf` and a few model-specific modes
(`vllm/config/model.py`, `TokenizerMode`). The server exits at startup:

```text
ValueError: No tokenizer registered for tokenizer_mode='slow'.
```

The original `runs/vicuna-baseline` server did not use slow mode either. Its
logged non-default args have no `tokenizer_mode`.

**Closed-batch script:** does not pass the flag (uses the default `auto`).

**To fix the others:** remove the flag, or use `hf` if a specific HF tokenizer
class is needed. Note that the exporter counted `input_tokens` with the slow
SentencePiece tokenizer. The fast Llama tokenizer can differ by a token on
some prompts, so treat `input_tokens` as approximate on the server side.

## 2. The any-turn workload and baseline are not on this node

The current docs and `run_lease_replay.sh` use:

- `data/vicuna13b-test-any-turn.jsonl` (+ `.meta.json`)
- `runs/vicuna-baseline/fcfs-any-turn-r2-s42-cap2048.json`

Neither exists. `data/` and `runs/` are git-ignored, so they never come with a
clone. The node only has the first-turn workload and its results:

- `data/vicuna13b-test.jsonl` (1,000 prompts, max input 1,575 tokens)
- `runs/vicuna-baseline/fcfs-r2-s42.json` (cap 512)
- `runs/vicuna-baseline/fcfs-r2-s42-cap2048.json`
- `runs/lease-replay/` (made from the first-turn baseline with the older script)

`run_lease_replay.sh` fails its metadata check before starting a server.
Recreating the any-turn file needs gated LMSYS-Chat-1M access (`hf auth login`)
and the exporter command in `docs/vicuna-vllm.md`.

**Closed-batch script:** defaults to `data/vicuna13b-test.jsonl`. Set
`--dataset data/vicuna13b-test-any-turn.jsonl` once that file exists. Its KV-fit
check runs on whichever file is used. Results record the dataset in metadata
and `dataset.sha256`.

## 3. `.venv-vllm` is broken; use `.venv-vllm312`

The README and `docs/vicuna-vllm.md` say `source .venv-vllm/bin/activate`. That
env's interpreter is gone:

```text
.venv-vllm/bin/vllm: .venv-vllm/bin/python: bad interpreter: No such file or directory
```

(There is also a stale `/lambda/nfs/ese6800/.venv-vllm` one level up with stock
pip vLLM 0.34.0.) The working env is `predbatch/.venv-vllm312`, a uv-built
Python 3.12 venv with vLLM installed editable from `third_party/vllm`, as
`docs/repository-layout.md` describes. With the default scheduler class it
runs the stock FCFS `Scheduler`.

```bash
source .venv-vllm312/bin/activate
```

## 4. Benchmark dependencies were missing

`vllm bench serve` with `--dataset-name custom` failed with
`ImportError: Please install vllm[bench] for bench support`. The `bench` extra
in `third_party/vllm/setup.py` is `pandas, matplotlib, seaborn, datasets,
scipy, plotly`. All were installed into `.venv-vllm312` with `uv pip install`.
`matplotlib` is also needed by `scripts/plot_vllm_results.py`.

## 5. `import vllm` from the repo root picks the wrong tree

`predbatch/vllm/` is an untracked older checkout of the fork. Because Python
puts the current directory on `sys.path` for `python -c` and `python -m`,
running from the repo root imports it as a namespace package instead of the
editable install:

```text
$ python -c 'import vllm; print(vllm.__file__)'   # from predbatch/
None
```

So the check in `docs/repository-layout.md` gives a misleading answer from the
root. Run it from another directory, where it correctly prints
`third_party/vllm/vllm/__init__.py`. The `vllm` console command is unaffected,
because its `sys.path[0]` is the venv's `bin/`. Removing or renaming the
untracked `predbatch/vllm/` would remove the ambiguity. It has been left in
place.

## 6. Model weights had to be downloaded

`runs/vicuna-baseline/model-path.txt` points to
`~/.cache/huggingface/hub/models--lmsys--vicuna-13b-v1.5/snapshots/c8327bf…`,
which did not exist. That revision was downloaded with `snapshot_download`
(about 26 GB of `.bin` shards; the revision has no safetensors) and landed at
exactly that path, so `model-path.txt` is unchanged.

## Smaller notes

- KV capacity on this A100-40GB is 14,080 tokens (3.44× a 4,096-token
  context). `closed_batch.py` refuses N/cap combinations whose worst case
  could exceed it. With the first-turn prompts, cap 512 fits N ≤ 16, cap 1024
  fits N ≤ 12, and cap 2048 fits N ≤ 4.
- `run_lease_replay.sh` always uses `--no-async-scheduling`. The original
  `vicuna-baseline` server used the default (async). Compare runs with the same
  setting, or account for the difference.
