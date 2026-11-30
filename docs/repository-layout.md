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
It adds the selected fork to `PYTHONPATH` and runs the vLLM CLI through the active
Python interpreter. Compiled libraries must still be installed in that environment.
Existing workload, baseline, and model artifacts are still needed. They are not
moved or downloaded by the import. During migration, the old checkout also works:

```bash
VLLM_FORK="$HOME/Documents/vllm" bash scripts/run_lease_replay.sh
```

### Prepare a missing any-turn workload and reference

The replay needs both the exported JSONL and its `.jsonl.meta.json` sidecar.
Export them together using `docs/vicuna-vllm.md`; do not create metadata by hand
or substitute an earlier first-turn workload. `DATASET`, `BASELINE`, and `OUT`
can point to existing artifacts or a separate experiment directory. Relative
paths resolve from the project root, and absolute paths are supported.

If the English any-turn reference does not exist yet, create one with the same
fork before running an oracle replay:

```bash
bash scripts/run_lease_replay.sh fcfs-sync
BASELINE=runs/lease-replay-any-turn/fcfs-sync.json bash scripts/run_lease_replay.sh lease-80
```

An FCFS-only run does not need an earlier baseline or oracle lookup. With no
explicit `BASELINE`, the runner uses the documented reference under
`runs/vicuna-baseline` when it exists, otherwise `OUT/fcfs-sync.json`. The default
all-configuration run can therefore generate its FCFS reference before its lease
runs. A reused oracle lookup must match both the dataset and the reference.

If `import vllm; print(vllm.__file__)` prints `None`, it has not confirmed an
import of the expected package. In an activated environment, check explicitly:

```bash
export PYTHONPATH="$PWD/third_party/vllm${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import vllm; print(vllm.__file__); from vllm.v1.worker.length_predictor import LengthPredictor'
```

The file should be `third_party/vllm/vllm/__init__.py`. The runner applies this
source path itself, but import or missing-library errors still require repairing
the installed environment before serving.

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
