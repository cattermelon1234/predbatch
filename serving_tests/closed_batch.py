#!/usr/bin/env python3
"""Closed-batch baseline: N requests arrive at once, and nothing arrives after.

max-num-seqs = N, so every request joins the running batch in the first
scheduler steps. Prefill may be chunked across several steps by the
2048-token budget. After that the batch only shrinks as requests reach EOS or
the cap. The scheduler never has an admission or ordering choice to make, so
latency is model execution plus vLLM's per-step scheduling and bookkeeping
overhead. No queueing is involved.

Server flags match runs/vicuna-baseline (docs/vicuna-vllm.md), except
--max-num-seqs. The engine step timer writes OUT/<name>.steps.jsonl, which
serving_tests/summarize_step_timing.py then summarizes. The fork
(third_party/vllm) has the timer built in. For an unmodified vLLM (e.g. stock
0.34.0), --step-timing-hook adds it via serving_tests/step_timing_hook/.

Relative paths are resolved from the repo root. See
docs/closed-batch-baseline.md.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
LEASE_SCHEDULER = "vllm.v1.core.sched.length_aware_scheduler.LengthAwareScheduler"
MAX_MODEL_LEN = 4096
BLOCK = 16

EXAMPLES = """\
examples (on the GPU node, from the repo root):
  python serving_tests/closed_batch.py                       # N=16, cap 512, async
  python serving_tests/closed_batch.py --n 8 --cap 1024
  python serving_tests/closed_batch.py --sync                # CPU scheduling on the critical path
  python serving_tests/closed_batch.py --sched lease-mlp --sync
  python serving_tests/closed_batch.py --tag stock034 --step-timing-hook --port 8100
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--n", type=int, default=16, help="batch size and --max-num-seqs")
    parser.add_argument("--cap", type=int, default=512, help="output tokens per request")
    parser.add_argument(
        "--sync", action="store_true", help="--no-async-scheduling (default: async)"
    )
    parser.add_argument(
        "--sched",
        choices=["fcfs", "lease-mlp"],
        default="fcfs",
        help="lease-mlp: the fork's LengthAwareScheduler with the MLP predictor (needs --sync)",
    )
    parser.add_argument("--lease-iters", type=int, default=8, help="lease length for lease-mlp")
    parser.add_argument(
        "--predictor",
        type=Path,
        default=Path("models/vicuna-length-predictor/mlp128.safetensors"),
        help="MLP checkpoint for lease-mlp",
    )
    parser.add_argument(
        "--kv-tokens",
        type=int,
        default=14080,
        help='"GPU KV cache size" from the runs/vicuna-baseline server log (A100-40GB)',
    )
    parser.add_argument(
        "--allow-preempt",
        action="store_true",
        help="run even if the worst case could overflow the KV cache",
    )
    parser.add_argument(
        "--model-dir", type=Path, help="default: runs/vicuna-baseline/model-path.txt"
    )
    # The current docs use data/vicuna13b-test-any-turn.jsonl; pass --dataset to use it.
    parser.add_argument("--dataset", type=Path, default=Path("data/vicuna13b-test.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("runs/closed-batch"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tag", default="", help="suffix for output names")
    parser.add_argument(
        "--step-timing-hook",
        action="store_true",
        help="attach the step timer to an unmodified vLLM",
    )
    args = parser.parse_args(argv)
    if args.sched == "lease-mlp" and not args.sync:
        parser.error("--sched lease-mlp needs --sync (the lease scheduler is sync-only)")
    return args


def mode_label(args: argparse.Namespace) -> str:
    """'async' or 'sync', plus '-lease-mlp' for the lease scheduler."""
    mode = "sync" if args.sync else "async"
    return mode if args.sched == "fcfs" else f"{mode}-{args.sched}"


def run_name(args: argparse.Namespace) -> str:
    tag = f"-{args.tag}" if args.tag else ""
    return f"closed-n{args.n}-cap{args.cap}-{mode_label(args)}{tag}"


def select_prompts(rows: list[dict], n: int, cap: int, kv_tokens: int, allow_preempt: bool):
    """First n prompts. Refuse if the worst case (every request reaches the cap)
    could overflow the KV cache: that would cause preemption, and the run would
    no longer be one resident batch."""
    rows = rows[:n]
    if len(rows) != n:
        raise SystemExit(f"dataset has only {len(rows)} prompts")
    if any(r["input_tokens"] + cap > MAX_MODEL_LEN for r in rows):
        raise SystemExit("prompt + cap exceeds max-model-len")
    need = sum(math.ceil((r["input_tokens"] + cap) / BLOCK) * BLOCK for r in rows)
    print(f"{n} prompts, worst-case KV need {need} / {kv_tokens} tokens")
    if need > kv_tokens and not allow_preempt:
        raise SystemExit(
            "worst case exceeds KV capacity (preemption possible); "
            "lower --n/--cap or pass --allow-preempt"
        )
    return rows


def server_command(args: argparse.Namespace, model_dir: Path) -> list[str]:
    cmd = [
        "vllm", "serve", str(model_dir),
        "--served-model-name", "vicuna-13b",
        "--host", "127.0.0.1", "--port", str(args.port),
        "--dtype", "float16",
        "--tensor-parallel-size", "1",
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", "0.90",
        "--max-num-seqs", str(args.n),
        "--max-num-batched-tokens", "2048",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--scheduling-policy", "fcfs",
        "--generation-config", "vllm",
    ]  # fmt: skip
    if args.sync:
        cmd.append("--no-async-scheduling")
    if args.sched == "lease-mlp":
        config = {
            "length_aware_scheduler": {
                "lease_iterations": args.lease_iters,
                "predictor_checkpoint": str(args.predictor.resolve()),
            }
        }
        cmd += ["--scheduler-cls", LEASE_SCHEDULER, "--additional-config", json.dumps(config)]
    return cmd


def bench_command(
    args: argparse.Namespace, model_dir: Path, subset: Path, out: Path, name: str, version: str
) -> list[str]:
    # request-rate inf + max-concurrency N + num-prompts N: all N are sent at
    # once and nothing else is sent while they run. Warmups are cache-salted by
    # the client and finish before the measured burst starts.
    return [
        "vllm", "bench", "serve",
        "--backend", "vllm",
        "--base-url", f"http://127.0.0.1:{args.port}",
        "--endpoint", "/v1/completions",
        "--model", str(model_dir),
        "--served-model-name", "vicuna-13b",
        "--tokenizer", str(model_dir),
        "--dataset-name", "custom",
        "--dataset-path", str(subset),
        "--skip-chat-template",
        "--custom-output-len", str(args.cap),
        "--num-prompts", str(args.n), "--no-oversample", "--seed", "42",
        "--request-rate", "inf", "--max-concurrency", str(args.n), "--temperature", "0",
        "--num-warmups", "20",
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,95,99",
        "--metadata", f"output_cap={args.cap}", f"scheduler=closed-batch-{mode_label(args)}",
        f"batch_size={args.n}", f"dataset={args.dataset}", f"vllm_version={version}",
        "cache_protocol=fresh_server",
        "--save-result", "--save-detailed",
        "--result-dir", str(out), "--result-filename", f"{name}.json",
    ]  # fmt: skip


def run_tee(cmd: list[str], log: Path) -> None:
    """Run cmd, echoing its output to the console and to log."""
    with (
        log.open("w") as f,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc,
    ):
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            f.write(line)
    if proc.returncode:
        raise SystemExit(f"{' '.join(cmd[:3])} failed (exit {proc.returncode}); see {log}")


def capture(cmd: list[str], **kwargs) -> str:
    result = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    return result.stdout + result.stderr


def record_environment(out: Path, name: str, dataset: Path) -> str:
    """Write provenance files and return the serving vLLM's version."""
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    (out / "dataset.sha256").write_text(f"{digest}  {dataset}\n")
    (out / f"{name}.repo.txt").write_text(
        capture(["git", "rev-parse", "HEAD"])
        + capture(["git", "status", "--short", "--", "third_party/vllm"])
    )
    try:
        freeze = subprocess.run(["uv", "pip", "freeze"], capture_output=True, text=True)
        packages = freeze.stdout if freeze.returncode == 0 else None
    except FileNotFoundError:
        packages = None
    if packages is None:
        packages = capture([sys.executable, "-m", "pip", "freeze"])
    (out / f"{name}.environment.txt").write_text(packages)
    (out / f"{name}.nvidia-smi.txt").write_text(capture(["nvidia-smi"]))

    # Which vLLM is serving. Run outside the repo: predbatch/vllm shadows imports here.
    vllm_bin = shutil.which("vllm")
    if vllm_bin is None:
        raise SystemExit("vllm is not on PATH; activate the serving venv")
    tmp = tempfile.gettempdir()
    version = subprocess.run(
        ["vllm", "--version"], capture_output=True, text=True, cwd=tmp, check=True
    ).stdout.strip()
    location = capture([sys.executable, "-c", "import vllm; print(vllm.__file__)"], cwd=tmp)
    (out / f"{name}.vllm.txt").write_text(f"{vllm_bin}\n{version}\n{location}")
    return version.splitlines()[-1] if version else "unknown"


def require_fork(out: Path, name: str) -> None:
    check = subprocess.run(
        [sys.executable, "-c", f"import {LEASE_SCHEDULER.rsplit('.', 1)[0]}"],
        capture_output=True,
        cwd=tempfile.gettempdir(),
    )
    if check.returncode:
        raise SystemExit(
            "--sched lease-mlp needs the fork (third_party/vllm) in the active venv; "
            f"see {out / f'{name}.vllm.txt'}"
        )


def wait_healthy(server: subprocess.Popen, port: int, log: Path) -> None:
    while True:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5):
                return
        except OSError:
            pass
        if server.poll() is not None:
            raise SystemExit(f"server died; see {log}")
        time.sleep(5)


def count_preemptions(port: int) -> str:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as resp:
            text = resp.read().decode()
    except OSError:
        return "unknown"
    values = [
        float(line.split()[1])
        for line in text.splitlines()
        if line.startswith("vllm:num_preemptions_total")
    ]
    if not values:
        return "unknown"
    total = sum(values)
    return str(int(total)) if total.is_integer() else str(total)


def stop(server: subprocess.Popen) -> None:
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(PROJECT_ROOT)
    if args.sched == "lease-mlp" and not args.predictor.is_file():
        raise SystemExit(f"Missing predictor checkpoint: {args.predictor}")
    model_dir = args.model_dir or Path(
        Path("runs/vicuna-baseline/model-path.txt").read_text().strip()
    )
    name = run_name(args)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    version = record_environment(out, name, args.dataset)
    if args.sched == "lease-mlp":
        require_fork(out, name)

    rows = [json.loads(line) for line in args.dataset.open() if line.strip()]
    rows = select_prompts(rows, args.n, args.cap, args.kv_tokens, args.allow_preempt)
    subset = out / f"{name}.prompts.jsonl"
    subset.write_text("".join(json.dumps(r) + "\n" for r in rows))

    # Per-step engine timing (third_party/vllm/vllm/v1/engine/step_timing.py).
    steps = out / f"{name}.steps.jsonl"
    steps.unlink(missing_ok=True)
    env = dict(os.environ, VLLM_STEP_TIMING_PATH=str(steps.resolve()))
    if args.step_timing_hook:
        hook = str(HERE / "step_timing_hook")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [hook, env.get("PYTHONPATH")]))

    print(f"=== {name} ===", flush=True)
    server_log = out / f"{name}.server.log"
    with server_log.open("w") as log:
        server = subprocess.Popen(
            server_command(args, model_dir), stdout=log, stderr=subprocess.STDOUT, env=env
        )
    try:
        wait_healthy(server, args.port, server_log)
        run_tee(
            bench_command(args, model_dir, subset, out, name, version),
            out / f"{name}.bench.log",
        )
        # Check that the batch was never preempted.
        preempt = count_preemptions(args.port)
        print(f"preemptions: {preempt}")
        (out / f"{name}.preemptions.txt").write_text(f"preemptions: {preempt}\n")
        if preempt != "0":
            print(
                f"WARNING: preemptions={preempt}; not a verified clean closed batch",
                file=sys.stderr,
            )
    finally:
        stop(server)

    run_tee(
        [
            sys.executable,
            str(HERE / "summarize_step_timing.py"),
            str(steps),
            "--json",
            str(out / f"{name}.steps-summary.json"),
        ],
        out / f"{name}.steps-summary.txt",
    )
    subprocess.run(
        [
            sys.executable,
            "scripts/plot_vllm_results.py",
            str(out / f"{name}.json"),
            "--output",
            str(out / "plots" / name),
        ],
        check=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
