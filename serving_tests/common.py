"""Server, client and provenance helpers shared by the serving tests.

Each test starts a fresh `vllm serve` with the runs/vicuna-baseline flags
(docs/vicuna-vllm.md), drives it with `vllm bench serve`, and records which
vLLM, GPU and packages produced the result. The engine step timer
(third_party/vllm/vllm/v1/engine/step_timing.py) writes <name>.steps.jsonl.

This module uses only the standard library; vLLM runs in subprocesses.
"""

import argparse
import contextlib
import csv
import functools
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
LEASE_SCHEDULER = "vllm.v1.core.sched.length_aware_scheduler.LengthAwareScheduler"
MAX_MODEL_LEN = 4096


def add_server_args(parser: argparse.ArgumentParser) -> None:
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
        "--model-dir", type=Path, help="default: runs/vicuna-baseline/model-path.txt"
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tag", default="", help="suffix for output names")
    parser.add_argument(
        "--step-timing-hook",
        action="store_true",
        help="attach the step timer to an unmodified vLLM",
    )


def check_server_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.sched == "lease-mlp" and not args.sync:
        parser.error("--sched lease-mlp needs --sync (the lease scheduler is sync-only)")


def mode_label(args: argparse.Namespace) -> str:
    """'async' or 'sync', plus '-lease-mlp' for the lease scheduler."""
    mode = "sync" if args.sync else "async"
    return mode if args.sched == "fcfs" else f"{mode}-{args.sched}"


def tag_suffix(args: argparse.Namespace) -> str:
    return f"-{args.tag}" if args.tag else ""


def resolve_model_dir(args: argparse.Namespace) -> Path:
    """Call after chdir(PROJECT_ROOT)."""
    if args.model_dir is not None:
        return args.model_dir
    return Path(Path("runs/vicuna-baseline/model-path.txt").read_text().strip())


def server_command(args: argparse.Namespace, model_dir: Path, max_num_seqs: int) -> list[str]:
    cmd = [
        "vllm", "serve", str(model_dir),
        "--served-model-name", "vicuna-13b",
        "--host", "127.0.0.1", "--port", str(args.port),
        "--dtype", "float16",
        "--tensor-parallel-size", "1",
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", "0.90",
        "--max-num-seqs", str(max_num_seqs),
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
    args: argparse.Namespace,
    model_dir: Path,
    dataset: Path,
    out: Path,
    name: str,
    metadata: list[str],
) -> list[str]:
    """`vllm bench serve` over a custom JSONL with already-formatted prompts.
    Callers add the arrival pattern, request count and output length."""
    return [
        "vllm", "bench", "serve",
        "--backend", "vllm",
        "--base-url", f"http://127.0.0.1:{args.port}",
        "--endpoint", "/v1/completions",
        "--model", str(model_dir),
        "--served-model-name", "vicuna-13b",
        "--tokenizer", str(model_dir),
        "--dataset-name", "custom",
        "--dataset-path", str(dataset),
        "--skip-chat-template",
        "--temperature", "0",
        "--num-warmups", "20",
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,95,99",
        "--metadata", *metadata, "cache_protocol=fresh_server",
        "--save-result", "--save-detailed",
        "--result-dir", str(out), "--result-filename", f"{name}.json",
    ]  # fmt: skip


def script_interpreter(script: Path) -> str | None:
    """The Python a console script runs on, from its shebang. Handles pip's
    long-path form (#!/bin/sh, then '''exec' "/path/python" "$0" "$@")."""
    lines = script.read_bytes()[:1024].decode(errors="replace").splitlines()
    if not lines or not lines[0].startswith("#!"):
        return None
    parts = lines[0][2:].split()
    if parts and Path(parts[0]).name.startswith("python"):
        return parts[0]
    if len(lines) > 1 and "exec'" in lines[1] and lines[1].count('"') >= 2:
        return lines[1].split('"')[1]
    return None


@functools.cache
def vllm_executable() -> str:
    """Absolute path of `vllm` on PATH, checked to be runnable."""
    found = shutil.which("vllm")
    if found is None:
        raise SystemExit("vllm is not on PATH; activate the serving venv (docs/lambda-node.md)")
    path = Path(found).resolve()
    interpreter = script_interpreter(path)
    if interpreter is not None and not Path(interpreter).exists():
        raise SystemExit(
            f"{found} runs on {interpreter}, which does not exist. The venv was probably "
            "created on another node. Run `bash scripts/setup_node.sh` and "
            "`source .venv/bin/activate` (docs/lambda-node.md)."
        )
    return str(path)


@functools.cache
def vllm_python() -> str:
    """The Python of the venv that provides `vllm` (it has vLLM and matplotlib),
    whatever interpreter launched this script."""
    script = Path(vllm_executable())
    interpreter = script_interpreter(script)
    if interpreter is not None:
        return interpreter
    sibling = script.parent / "python"
    return str(sibling) if sibling.exists() else sys.executable


def resolve(cmd: list[str]) -> list[str]:
    """Run `vllm` by absolute path, so later cwd changes cannot break it."""
    return [vllm_executable(), *cmd[1:]] if cmd and cmd[0] == "vllm" else cmd


def capture(cmd: list[str], **kwargs) -> str:
    result = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    return result.stdout + result.stderr


def run_tee(cmd: list[str], log: Path) -> None:
    """Run cmd, echoing its output to the console and to log."""
    with (
        log.open("w") as f,
        subprocess.Popen(
            resolve(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as proc,
    ):
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            f.write(line)
    if proc.returncode:
        raise SystemExit(f"{' '.join(cmd[:3])} failed (exit {proc.returncode}); see {log}")


def record_environment(out: Path, name: str) -> str:
    """Write provenance files for one run and return the serving vLLM's version."""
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
        packages = capture([vllm_python(), "-m", "pip", "freeze"])
    (out / f"{name}.environment.txt").write_text(packages)
    (out / f"{name}.nvidia-smi.txt").write_text(capture(["nvidia-smi"]))

    # Which vLLM is serving. Run outside the repo: predbatch/vllm shadows imports here.
    vllm_bin = vllm_executable()
    tmp = tempfile.gettempdir()
    version = subprocess.run(
        [vllm_bin, "--version"], capture_output=True, text=True, cwd=tmp, check=True
    ).stdout.strip()
    location = capture([vllm_python(), "-c", "import vllm; print(vllm.__file__)"], cwd=tmp)
    (out / f"{name}.vllm.txt").write_text(f"{vllm_bin}\n{version}\n{location}")
    return version.splitlines()[-1] if version else "unknown"


def require_fork(args: argparse.Namespace) -> None:
    """lease-mlp needs the fork's scheduler and a predictor checkpoint."""
    if args.sched != "lease-mlp":
        return
    if not args.predictor.is_file():
        raise SystemExit(f"Missing predictor checkpoint: {args.predictor}")
    check = subprocess.run(
        [vllm_python(), "-c", f"import {LEASE_SCHEDULER.rsplit('.', 1)[0]}"],
        capture_output=True,
        cwd=tempfile.gettempdir(),
    )
    if check.returncode:
        raise SystemExit("--sched lease-mlp needs the fork (third_party/vllm) in the active venv")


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


def record_preemptions(port: int, out: Path, name: str, expect_zero: bool) -> str:
    preempt = count_preemptions(port)
    print(f"preemptions: {preempt}")
    (out / f"{name}.preemptions.txt").write_text(f"preemptions: {preempt}\n")
    if expect_zero and preempt != "0":
        print(
            f"WARNING: preemptions={preempt}; not a verified clean closed batch",
            file=sys.stderr,
        )
    return preempt


def stop(server: subprocess.Popen) -> None:
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


@contextlib.contextmanager
def running_server(
    args: argparse.Namespace, model_dir: Path, max_num_seqs: int, out: Path, name: str
) -> Iterator[Path]:
    """Start a fresh server with the step timer on; yield its steps.jsonl path."""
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
            resolve(server_command(args, model_dir, max_num_seqs)),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
    try:
        wait_healthy(server, args.port, server_log)
        yield steps
    finally:
        stop(server)


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 1]."""
    if not values:
        return float("nan")
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def request_records(result: dict) -> tuple[list[dict], int]:
    """Successful requests from a `vllm bench serve --save-detailed` result,
    and the number that failed. Times are in seconds."""
    errors = result.get("errors") or [""] * len(result["input_lens"])
    requests = [
        {"input_len": i, "output_len": o, "ttft": t, "latency": lat, "itl": itl or []}
        for i, o, t, lat, itl, err in zip(
            result["input_lens"],
            result["output_lens"],
            result["ttfts"],
            result["latencies"],
            result["itls"],
            errors,
            strict=True,
        )
        if not err
    ]
    return requests, len(errors) - len(requests)


def latency_stats(requests: list[dict]) -> dict:
    """TTFT, TPOT, ITL and end-to-end latency (ms): mean, p50, p99.

    TPOT is per request: (latency - TTFT) / (output tokens - 1). ITL pools
    every inter-token gap of every request.
    """
    ttft = [r["ttft"] * 1e3 for r in requests]
    e2e = [r["latency"] * 1e3 for r in requests]
    tpot = [
        (r["latency"] - r["ttft"]) * 1e3 / (r["output_len"] - 1)
        for r in requests
        if r["output_len"] > 1
    ]
    itl = [x * 1e3 for r in requests for x in r["itl"]]
    stats = {"requests": len(requests)}
    for key, values in (("ttft", ttft), ("tpot", tpot), ("itl", itl), ("e2el", e2e)):
        stats[f"{key}_mean_ms"] = statistics.fmean(values) if values else float("nan")
        for q in (50, 99):
            stats[f"{key}_p{q}_ms"] = percentile(values, q / 100)
    return stats


def run_summary(result: dict, requests: list[dict], failed: int) -> dict:
    return {
        "completed": len(requests),
        "failed": failed,
        "duration_s": result.get("duration"),
        "request_throughput": result.get("request_throughput"),
        "output_throughput": result.get("output_throughput"),
        "all": latency_stats(requests),
    }


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> Path:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def plot(result: Path, output: Path) -> None:
    subprocess.run(
        [vllm_python(), "scripts/plot_vllm_results.py", str(result), "--output", str(output)],
        check=True,
    )
