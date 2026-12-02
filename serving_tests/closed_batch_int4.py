#!/usr/bin/env python3
"""Closed batch on int4 (AWQ) Vicuna-13B: CPU overhead when the GPU step is faster.

Identical to closed_batch.py (same prompts, batch, cap, server flags and step
timer); only the weights change, to the 4-bit AWQ build of the same model
(TheBloke/vicuna-13B-v1.5-AWQ, about 7 GB instead of 26 GB). Decode is bound
by reading weights, so int4 steps are faster on the GPU while the CPU work
per step (scheduling, input prep, bookkeeping) stays the same: its share of
each step grows. Compare <name>.summary.json and the step-timing summary with
the fp16 closed batch.

The first run downloads the weights into the Hugging Face cache (HF_HOME,
on the shared disk after `source scripts/node_env.sh`); no login is needed.
Prompts are tokenized with the fp16 model's tokenizer, so both runs see the
same token IDs. Run names end in -int4-awq unless --tag is given.

  python serving_tests/closed_batch_int4.py --sync --tokenizer-mode slow
  python serving_tests/closed_batch_int4.py --sync --tokenizer-mode slow --sched lease-mlp

All closed_batch.py options apply. See docs/closed-batch-baseline.md.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Run as a file, so make `serving_tests` importable. Appended, not prepended:
# the repo root holds an untracked vllm/ clone that must not shadow vLLM.
sys.path.append(str(Path(__file__).resolve().parent.parent))
from serving_tests import closed_batch, common  # noqa: E402

AWQ_REPO = "TheBloke/vicuna-13B-v1.5-AWQ"
TAG = "int4-awq"


def download_awq() -> Path:
    """Fetch (or find in the cache) the AWQ weights; return the snapshot path."""
    print(f"resolving {AWQ_REPO} (downloads about 7 GB on first use)...", flush=True)
    code = f"from huggingface_hub import snapshot_download\nprint(snapshot_download({AWQ_REPO!r}))"
    result = subprocess.run(
        [common.vllm_python(), "-c", code],
        capture_output=True,
        text=True,
        cwd=tempfile.gettempdir(),
    )
    if result.returncode:
        raise SystemExit(f"could not download {AWQ_REPO}:\n{result.stderr[-2000:]}")
    return Path(result.stdout.strip().splitlines()[-1])


def int4_argv(argv: list[str], awq_dir: Path, fp16_dir: Path) -> list[str]:
    """closed_batch.py arguments for the int4 run: the AWQ weights, the fp16
    tokenizer, and the int4 tag, unless the caller set them."""
    argv = list(argv)
    if "--model-dir" not in argv:
        argv += ["--model-dir", str(awq_dir)]
    if "--tokenizer-dir" not in argv:
        argv += ["--tokenizer-dir", str(fp16_dir)]
    if "--tag" not in argv:
        argv += ["--tag", TAG]
    return argv


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "-h" in argv or "--help" in argv:
        print(__doc__)
        return closed_batch.main(["--help"])
    os.chdir(common.PROJECT_ROOT)
    fp16_dir = Path(Path("runs/vicuna-baseline/model-path.txt").read_text().strip())
    awq_dir = Path("/unused") if "--model-dir" in argv else download_awq()
    return closed_batch.main(int4_argv(argv, awq_dir, fp16_dir))


if __name__ == "__main__":
    raise SystemExit(main())
