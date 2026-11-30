# Repository layout and migration

Keep experiments, training, and modified vLLM source in one repository:

```text
length_aware_scheduling/
  scripts/             dataset, training, replay, and plotting entry points
  configs/
  docs/
  models/              bundled predictor checkpoint
  third_party/vllm/    complete modified vLLM source, imported with git subtree
```

`third_party/vllm` contains ordinary tracked files. A normal clone includes them;
there is no nested Git repository or submodule to initialize. Commit future
engine and experiment changes in this repository. Keep vLLM's license and notices
in the imported tree.

## Import the existing fork once

The existing checkout is `~/Documents/vllm`, and its implementation branch is
`predbatch`. Commit any intended changes in that checkout before importing;
subtree imports committed source only. The original checkout is left intact.

Run these commands from this repository after reviewing the script changes:

```bash
cd ~/Documents/length_aware_scheduling
git -C "$HOME/Documents/vllm" status --short
git -C "$HOME/Documents/vllm" log -1 --oneline predbatch

git add scripts/run_lease_replay.sh README.md docs/repository-layout.md pyproject.toml
git commit -m "Use bundled vLLM source for scheduler replay"

git subtree add --prefix=third_party/vllm "$HOME/Documents/vllm" predbatch --squash
git status --short
git push origin main
```

`git subtree add` makes its own import commit and requires no pending tracked
changes in the destination repository. `--squash` imports a snapshot rather than
all upstream history. The source branch's commit is recorded in the import commit.
Untracked research artifacts such as `ESE6800/` are not included by the explicit
`git add` command above.

## Run on the GPU

Pull this repository on the GPU node and activate the environment used for your
modified vLLM. Reinstall vLLM from `third_party/vllm` using the same source-build
or compatible-wheel procedure used for the old fork. An editable installation
pointing to the old checkout continues to load that old checkout until replaced.

Because a subtree has no separate `.git` directory, vLLM's build cannot assume
its original Git history is present. This fork supports `VLLM_VERSION_OVERRIDE`
for explicit build versioning. If using precompiled extensions, also specify the
same compatible wheel via `VLLM_PRECOMPILED_WHEEL_LOCATION` (or its published
upstream commit via `VLLM_PRECOMPILED_WHEEL_COMMIT`); automatic upstream merge-base
detection is not reliable from the squashed project history. Follow the imported
`third_party/vllm/docs/getting_started/installation/gpu.cuda.inc.md` for the build
procedure. Do not select an unrelated latest wheel for the imported source.

Check the active installation from the project root:

```bash
python -c 'import vllm; print(vllm.__file__)'
```

For an editable installation, this should point inside
`third_party/vllm/vllm`. Once installed, run:

```bash
bash scripts/run_lease_replay.sh
# Or run one configuration:
bash scripts/run_lease_replay.sh lease-80
```

The script defaults to the bundled source, validates the scheduler and replay
helper paths, and resolves data and outputs relative to this project's root.
Existing workload, baseline, and model artifacts are still needed. They are not
moved or downloaded by the import. During migration, the old checkout also works:

```bash
VLLM_FORK="$HOME/Documents/vllm" bash scripts/run_lease_replay.sh
```

Run provenance in `vllm-fork.txt` records the containing repository's commit and
working-tree status. After import, that is the project commit, covering both
engine source and experiment code. Root Ruff checks exclude `third_party/vllm`;
run engine-specific checks from the imported directory.

## Later upstream updates

Updates are deliberate imports, resolved and tested like other merges:

```bash
git subtree pull --prefix=third_party/vllm https://github.com/vllm-project/vllm.git main --squash
```

For reproducible upgrades, replace `main` with a reviewed release tag. The old
personal fork does not need routine updates once this repository is authoritative.
