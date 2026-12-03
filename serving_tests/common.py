"""Shared machinery for the serving evaluations in this folder.

Each evaluation file (closed_batch.py, prompt_lengths.py, output_lengths.py,
starvation.py, queue_overhead.py) only defines its workload, its sweep and
what it reports. This module does the rest:

- scheduler options shared by every evaluation (FCFS, lease + MLP, lease +
  oracle), and the server and client commands
- selecting real dataset prompts and building per-request output lengths
- running one configuration: fresh `vllm serve`, `vllm bench serve`,
  preemption count, provenance files, engine step timings
- a Poisson rate sweep, and per-class latency summaries and tables

Server flags match runs/vicuna-baseline (docs/vicuna-vllm.md). This module
uses only the standard library; vLLM runs in subprocesses. See
docs/serving-tests.md.
"""

import argparse
import contextlib
import csv
import functools
import json
import math
import os
import random
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
LEASE_SCHEDULER = "vllm.v1.core.sched.length_aware_scheduler.LengthAwareScheduler"
# The same lease policy with host scheduling overlapped with GPU execution.
ASYNC_LEASE_SCHEDULER = "vllm.v1.core.sched.length_aware_scheduler.AsyncLengthAwareScheduler"
MAX_MODEL_LEN = 4096
DEFAULT_DATASET = Path("data/vicuna13b-test.jsonl")
DEFAULT_LEASE_ITERS = 8


# ------------------------------------------------------------------ options


def add_server_args(parser: argparse.ArgumentParser, oracle: bool = True) -> None:
    """Scheduler and server options. `oracle` is False for evaluations whose
    output lengths are not known in advance (natural EOS)."""
    choices = ["fcfs", "lease-mlp", "lease-random"] + (["lease-oracle"] if oracle else [])
    parser.add_argument(
        "--sched",
        choices=choices,
        default="fcfs",
        help="fcfs: vLLM's default scheduler. lease-mlp / lease-oracle: the fork's "
        "lease scheduler with the trained MLP or with oracle lengths. lease-random: "
        "the control, the MLP runs but each request is ranked by a random earlier "
        "prediction instead of its own. With --sync the LengthAwareScheduler; "
        "without it the AsyncLengthAwareScheduler",
    )
    parser.add_argument(
        "--sync", action="store_true", help="--no-async-scheduling (default: async)"
    )
    parser.add_argument(
        "--lease-iters",
        type=int,
        default=DEFAULT_LEASE_ITERS,
        help="decode steps an admitted request is protected from preemption",
    )
    parser.add_argument(
        "--predictor",
        type=Path,
        default=Path("models/vicuna-length-predictor/mlp128.safetensors"),
        help="MLP checkpoint for lease-mlp and lease-random",
    )
    if oracle:
        parser.add_argument(
            "--oracle-accuracy",
            type=float,
            default=1.0,
            help="lease-oracle: chance a prediction is exact; otherwise half or double",
        )
        parser.add_argument("--oracle-seed", type=int, default=6800)
        parser.add_argument(
            "--oracle-timing",
            choices=["prefill", "arrival"],
            default="prefill",
            help="when the oracle prediction becomes available (prefill matches the MLP)",
        )
    parser.add_argument(
        "--tokenizer-mode",
        choices=["auto", "slow"],
        help="default: slow for lease-oracle (its lookup uses the exporter's token IDs), "
        "else auto. Stock vLLM has no slow mode.",
    )
    parser.add_argument(
        "--model-dir", type=Path, help="default: runs/vicuna-baseline/model-path.txt"
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        help="tokenizer for server and client (default: the model's own); "
        "e.g. keep the fp16 tokenizer when serving a quantized copy",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tag", default="", help="suffix for output names, e.g. stock034")
    parser.add_argument(
        "--step-timing-hook",
        action="store_true",
        help="attach the step timer to an unmodified (stock) vLLM",
    )


def check_server_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.lease_iters <= 0:
        parser.error("--lease-iters must be positive")
    if args.sched == "lease-oracle":
        if not 0 <= args.oracle_accuracy <= 1:
            parser.error("--oracle-accuracy must be between 0 and 1")
        if args.tokenizer_mode == "auto":
            parser.error("lease-oracle needs --tokenizer-mode slow to match its lookup keys")
    if args.tokenizer_mode is None:
        args.tokenizer_mode = "slow" if args.sched == "lease-oracle" else "auto"


def mode_label(args: argparse.Namespace) -> str:
    """Scheduling mode and policy for run names, e.g. 'sync',
    'sync-lease-mlp', 'sync-lease-oracle80', 'sync-lease-oracle100-k32'."""
    label = "sync" if args.sync else "async"
    if args.sched in ("lease-mlp", "lease-random"):
        label += f"-{args.sched}"
    elif args.sched == "lease-oracle":
        label += f"-lease-oracle{round(args.oracle_accuracy * 100)}"
    if args.sched != "fcfs" and args.lease_iters != DEFAULT_LEASE_ITERS:
        label += f"-k{args.lease_iters}"
    return label


def tag_suffix(args: argparse.Namespace) -> str:
    return f"-{args.tag}" if args.tag else ""


def has_weights(model_dir: Path) -> bool:
    """Whether a model folder holds weight files (safetensors or .bin shards)."""
    return any(model_dir.glob("*.safetensors")) or any(model_dir.glob("*.bin"))


def resolve_model_dir(args: argparse.Namespace) -> Path:
    """--model-dir, else the fp16 model recorded in
    runs/vicuna-baseline/model-path.txt. That file is committed from one
    machine, so when its path does not exist here, find the same repo and
    revision in this machine's Hugging Face cache. Call after
    chdir(PROJECT_ROOT)."""
    if args.model_dir is not None:
        return args.model_dir
    recorded = Path(Path("runs/vicuna-baseline/model-path.txt").read_text().strip())
    if recorded.is_dir():
        return recorded
    match = re.search(r"models--([^/]+)--([^/]+)/snapshots/([0-9a-f]+)", recorded.as_posix())
    if match is None:
        raise SystemExit(f"model path {recorded} does not exist here; pass --model-dir")
    repo, revision = f"{match[1]}/{match[2]}", match[3]
    code = (
        "from huggingface_hub import snapshot_download; "
        f"print(snapshot_download({repo!r}, revision={revision!r}, local_files_only=True))"
    )
    found = subprocess.run(
        [vllm_python(), "-c", code], capture_output=True, text=True, cwd=tempfile.gettempdir()
    )
    if found.returncode == 0 and found.stdout.strip():
        local = Path(found.stdout.strip().splitlines()[-1])
        # A cached snapshot can hold only config and tokenizer files (fetched by
        # something else); vLLM then finds no weights. Treat that as missing.
        if has_weights(local):
            print(f"model-path.txt points to {recorded}, not on this machine; using {local}")
            return local
        print(f"{local} has no weight files; completing the download")
    # Not cached here: download the same pinned revision (public repo, no login).
    print(
        f"{repo}@{revision[:8]} is not on this machine; downloading it into the Hugging "
        "Face cache (about 26 GB, once)...",
        flush=True,
    )
    fetched = subprocess.run(
        [vllm_python(), "-c", code.replace(", local_files_only=True", "")],
        capture_output=True,
        text=True,
        cwd=tempfile.gettempdir(),
    )
    if fetched.returncode or not fetched.stdout.strip():
        raise SystemExit(
            f"could not download {repo}@{revision[:8]}:\n{fetched.stderr[-1500:]}\n"
            "Pass --model-dir to use a local copy."
        )
    return Path(fetched.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- workloads


def load_dataset(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"Missing dataset {path} (docs/vicuna-vllm.md, or pass --dataset)")
    return [json.loads(line) for line in path.open() if line.strip()]


def take(pool: list[dict], n: int, rng: random.Random, label: str) -> list[dict]:
    """n distinct prompts from pool. Prompts are never reused: a repeat would
    hit the prefix cache and skip its prefill."""
    lengths = sorted(r["input_tokens"] for r in pool)
    span = f", {lengths[0]}-{lengths[-1]} prompt tokens" if lengths else ""
    print(f"{label}: need {n}, dataset has {len(pool)}{span}")
    if len(pool) < n:
        raise SystemExit(
            f"not enough {label} prompts without reuse; lower --duration or --num-prompts, widen the "
            "prompt band, or use a dataset with more of them (e.g. the any-turn export)"
        )
    return rng.sample(pool, n)


def output_mix(
    rows: list[dict],
    n: int,
    short_out: int,
    long_out: int,
    long_frac: float,
    max_input: int,
    seed: int,
) -> list[dict]:
    """n prompts of at most max_input tokens, each assigned a forced output
    length: round(n * long_frac) get long_out, the rest short_out. Prompt and
    length assignment are seeded and independent of each other."""
    rng = random.Random(seed)
    pool = [r for r in rows if r["input_tokens"] <= max_input]
    pool = [r for r in pool if r["input_tokens"] + long_out <= MAX_MODEL_LEN]
    chosen = take(pool, n, rng, f"prompts <= {max_input} tokens")
    n_long = round(n * long_frac)
    classes = ["long"] * n_long + ["short"] * (n - n_long)
    rng.shuffle(classes)
    return [
        dict(row, **{"class": cls, "output_tokens": long_out if cls == "long" else short_out})
        for row, cls in zip(chosen, classes, strict=True)
    ]


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def write_oracle_lookup(path: Path, rows: list[dict]) -> Path:
    """Map each prompt's token hash to its forced output length, in the
    format of vllm/length_aware/oracle.py. The hash is the exporter's
    `prompt_token_sha256` (slow tokenizer, with BOS), so the server must run
    with --tokenizer-mode slow."""
    rows = [r for r in rows if "output_tokens" in r]  # natural lengths: known prompts only
    if not rows:
        raise SystemExit("lease-oracle: no prompt has a known output length")
    if any("prompt_token_sha256" not in r for r in rows):
        raise SystemExit("lease-oracle needs prompt_token_sha256 in the dataset rows")
    lengths = {r["prompt_token_sha256"]: r["output_tokens"] for r in rows}
    if len(lengths) != len(rows):
        raise SystemExit("lease-oracle needs distinct prompts")
    document = {"schema": "length-aware-oracle-replay-v1", "lengths": lengths}
    path.write_text(json.dumps(document) + "\n")
    return path


# ------------------------------------------------------------------ commands


def server_command(
    args: argparse.Namespace,
    model_dir: Path,
    max_num_seqs: int,
    oracle_file: Path | None = None,
) -> list[str]:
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
    if args.tokenizer_mode != "auto":
        cmd += ["--tokenizer-mode", args.tokenizer_mode]
    if getattr(args, "tokenizer_dir", None) is not None:
        cmd += ["--tokenizer", str(args.tokenizer_dir)]
    if args.sync:
        cmd.append("--no-async-scheduling")
    if args.sched == "fcfs":
        return cmd
    config: dict = {"lease_iterations": args.lease_iters}
    if args.sched in ("lease-mlp", "lease-random"):
        config["predictor_checkpoint"] = str(args.predictor.resolve())
        if args.sched == "lease-random":
            config |= {"shuffle_predictions": True, "shuffle_seed": getattr(args, "seed", 0)}
    else:
        if oracle_file is None:
            raise ValueError("lease-oracle needs an oracle lookup file")
        config |= {
            "oracle_accuracy": args.oracle_accuracy,
            "oracle_seed": args.oracle_seed,
            "oracle_timing": args.oracle_timing,
            "oracle_length_file": str(oracle_file.resolve()),
        }
    additional = json.dumps({"length_aware_scheduler": config})
    scheduler = LEASE_SCHEDULER if args.sync else ASYNC_LEASE_SCHEDULER
    return cmd + ["--scheduler-cls", scheduler, "--additional-config", additional]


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
    cmd = [
        "vllm", "bench", "serve",
        "--backend", "vllm",
        "--base-url", f"http://127.0.0.1:{args.port}",
        "--endpoint", "/v1/completions",
        "--model", str(model_dir),
        "--served-model-name", "vicuna-13b",
        "--tokenizer", str(getattr(args, "tokenizer_dir", None) or model_dir),
        "--dataset-name", "custom",
        "--dataset-path", str(dataset),
        "--skip-chat-template",
        "--temperature", "0",
        "--num-warmups", "20",
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,95,99",
        "--metadata", *metadata, f"tokenizer_mode={args.tokenizer_mode}",
        "cache_protocol=fresh_server",
        "--save-result", "--save-detailed",
        "--result-dir", str(out), "--result-filename", f"{name}.json",
    ]  # fmt: skip
    if args.tokenizer_mode != "auto":
        cmd += ["--tokenizer-mode", args.tokenizer_mode]
    return cmd


FORCED_OUTPUT = ["--custom-output-len", "-1", "--ignore-eos"]
"""Bench flags so each request generates exactly its row's `output_tokens`."""


def count_flags(num_prompts: int, seed: int) -> list[str]:
    """Send num_prompts requests. The client shuffles the whole workload file
    with --seed and takes the first num_prompts, so smaller counts are
    prefixes of the same order."""
    return ["--num-prompts", str(num_prompts), "--no-oversample", "--seed", str(seed)]


# ----------------------------------------------------------------- processes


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
    """The lease scheduler needs the fork in the active venv (and lease-mlp a
    predictor checkpoint)."""
    if args.sched == "fcfs":
        return
    if args.sched in ("lease-mlp", "lease-random") and not args.predictor.is_file():
        raise SystemExit(f"Missing predictor checkpoint: {args.predictor}")
    check = subprocess.run(
        [vllm_python(), "-c", f"import {LEASE_SCHEDULER.rsplit('.', 1)[0]}"],
        capture_output=True,
        cwd=tempfile.gettempdir(),
    )
    if check.returncode:
        raise SystemExit(f"--sched {args.sched} needs the fork (third_party/vllm) in the venv")


def port_in_use(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_healthy(server: subprocess.Popen, port: int, log: Path) -> None:
    """Wait for this server. Check that it is alive first: if it failed to
    start (e.g. port taken), another server could answer /health instead."""
    while True:
        if server.poll() is not None:
            raise SystemExit(f"server died; see {log}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5):
                return
        except OSError:
            pass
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
    args: argparse.Namespace,
    model_dir: Path,
    max_num_seqs: int,
    out: Path,
    name: str,
    oracle_file: Path | None = None,
    dev_mode: bool = False,
) -> Iterator[Path]:
    """Start a fresh server with the step timer on; yield its steps.jsonl path.
    dev_mode enables vLLM's development endpoints (/reset_prefix_cache)."""
    steps = out / f"{name}.steps.jsonl"
    steps.unlink(missing_ok=True)
    env = dict(os.environ, VLLM_STEP_TIMING_PATH=str(steps.resolve()))
    if dev_mode:
        env["VLLM_SERVER_DEV_MODE"] = "1"
    if args.step_timing_hook:
        hook = str(HERE / "step_timing_hook")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [hook, env.get("PYTHONPATH")]))

    print(f"=== {name} ===", flush=True)
    if port_in_use(args.port):
        raise SystemExit(
            f"port {args.port} is already in use, probably by another vLLM server "
            "(an earlier run still going, or one left behind). Its results would mix "
            "with this run's. Stop it (`pkill -f 'vllm serve'`, check nvidia-smi) "
            "or pass --port."
        )
    server_log = out / f"{name}.server.log"
    with server_log.open("w") as log:
        server = subprocess.Popen(
            resolve(server_command(args, model_dir, max_num_seqs, oracle_file)),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
    try:
        wait_healthy(server, args.port, server_log)
        yield steps
    finally:
        stop(server)


def reset_prefix_cache(port: int, attempts: int = 10) -> None:
    """Empty the server's prefix cache between runs on a reused server, so a
    run cannot skip prefills cached by the one before. Retries while blocks
    are still being released."""
    for _ in range(attempts):
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/reset_prefix_cache", method="POST", data=b""
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as resp:
                if json.loads(resp.read() or b"{}").get("success", True):
                    print("prefix cache reset", flush=True)
                    return
        except OSError as error:
            raise SystemExit(
                f"could not reset the prefix cache ({error}); rerun with --fresh-server"
            ) from error
        time.sleep(2)
    raise SystemExit("prefix cache still busy after retries; rerun with --fresh-server")


def preemption_delta(before: str, after: str) -> str:
    """Preemptions during one run on a reused server (the counter is cumulative)."""
    try:
        delta = float(after) - float(before)
    except ValueError:
        return "unknown"
    return str(int(delta)) if delta.is_integer() else str(delta)


@contextlib.contextmanager
def server_session(
    args: argparse.Namespace,
    model_dir: Path,
    max_num_seqs: int,
    out: Path,
    session: str,
    rows: list[dict],
    fresh: bool,
) -> Iterator[Callable[[str, Path, list[str], list[str]], dict]]:
    """Yield run(name, workload, traffic, metadata) -> dict for a series of
    runs with the same server configuration (e.g. one rate sweep).

    fresh=True starts a new server for every run (run_once). Otherwise one
    server, logged as <session>.server.log, serves every run: its prefix
    cache is reset before each run and preemptions are counted per run, which
    saves the 1.5-2 minutes of server start per run. A run's step timings
    then share <session>.steps.jsonl."""
    if fresh:
        yield lambda name, workload, traffic, metadata: run_once(
            args, model_dir, out, name, workload, rows, max_num_seqs, traffic, metadata
        )
        return
    version = record_environment(out, session)
    oracle_file = None
    if args.sched == "lease-oracle":
        oracle_file = write_oracle_lookup(out / f"{session}.oracle.json", rows)
    with running_server(
        args, model_dir, max_num_seqs, out, session, oracle_file, dev_mode=True
    ) as steps:

        def run(name: str, workload: Path, traffic: list[str], metadata: list[str]) -> dict:
            print(f"=== {name} (server {session}) ===", flush=True)
            reset_prefix_cache(args.port)
            before = count_preemptions(args.port)
            labels = [
                *metadata,
                f"scheduler={mode_label(args)}",
                f"vllm_version={version}",
                f"server={session}",
            ]
            run_tee(
                bench_command(args, model_dir, workload, out, name, labels) + traffic,
                out / f"{name}.bench.log",
            )
            preempt = preemption_delta(before, count_preemptions(args.port))
            print(f"preemptions: {preempt}")
            (out / f"{name}.preemptions.txt").write_text(f"preemptions: {preempt}\n")
            return {
                "result": json.loads((out / f"{name}.json").read_text()),
                "preemptions": preempt,
                "vllm_version": version,
                "steps": steps,
            }

        yield run


def run_once(
    args: argparse.Namespace,
    model_dir: Path,
    out: Path,
    name: str,
    workload: Path,
    rows: list[dict],
    max_num_seqs: int,
    traffic: list[str],
    metadata: list[str],
) -> dict:
    """One configuration end to end: provenance, oracle lookup (lease-oracle),
    fresh server, benchmark, preemption count. `traffic` holds the bench
    flags for request count, output length and arrivals."""
    version = record_environment(out, name)
    oracle_file = None
    if args.sched == "lease-oracle":
        oracle_file = write_oracle_lookup(out / f"{name}.oracle.json", rows)
    metadata = [*metadata, f"scheduler={mode_label(args)}", f"vllm_version={version}"]
    with running_server(args, model_dir, max_num_seqs, out, name, oracle_file) as steps:
        run_tee(
            bench_command(args, model_dir, workload, out, name, metadata) + traffic,
            out / f"{name}.bench.log",
        )
        preempt = record_preemptions(args.port, out, name, expect_zero=False)
    return {
        "result": json.loads((out / f"{name}.json").read_text()),
        "preemptions": preempt,
        "vllm_version": version,
        "steps": steps,
    }


def plot(result: Path, output: Path) -> None:
    subprocess.run(
        [vllm_python(), "scripts/plot_vllm_results.py", str(result), "--output", str(output)],
        check=True,
    )


# ----------------------------------------------------------------- summaries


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
    """Latency (ms): mean, p50, p95 and p99 of TTFT, TPOT, ITL, end to end (E2E)
    and normalized latency (E2E / output tokens), plus the maximum E2E.

    TPOT is per request: (E2E - TTFT) / (output tokens - 1). ITL pools every
    inter-token gap of every request.
    """
    ttft = [r["ttft"] * 1e3 for r in requests]
    e2e = [r["latency"] * 1e3 for r in requests]
    tpot = [
        (r["latency"] - r["ttft"]) * 1e3 / (r["output_len"] - 1)
        for r in requests
        if r["output_len"] > 1
    ]
    itl = [x * 1e3 for r in requests for x in r["itl"]]
    norm = [r["latency"] * 1e3 / r["output_len"] for r in requests if r["output_len"] > 0]
    stats: dict = {"requests": len(requests)}
    series = (("ttft", ttft), ("tpot", tpot), ("itl", itl), ("e2el", e2e), ("norm", norm))
    for key, values in series:
        stats[f"{key}_mean_ms"] = statistics.fmean(values) if values else float("nan")
        for q in (50, 95, 99):
            stats[f"{key}_p{q}_ms"] = percentile(values, q / 100)
    stats["e2el_max_ms"] = max(e2e, default=float("nan"))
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


def summarize_by(result: dict, class_of: Callable[[dict], str]) -> dict:
    """Overall and per-class latency; class_of maps a request record to its class."""
    requests, failed = request_records(result)
    classes: dict[str, list[dict]] = {}
    for r in requests:
        classes.setdefault(class_of(r), []).append(r)
    summary = run_summary(result, requests, failed)
    return summary | {cls: latency_stats(rows) for cls, rows in sorted(classes.items())}


def slo_attainment(result: dict, ttft_slo: float, tpot_slo: float) -> float:
    """Share of all sent requests with TTFT <= ttft_slo and TPOT <= tpot_slo
    (ms). Failed requests count as misses."""
    requests, failed = request_records(result)
    total = len(requests) + failed
    met = sum(
        1
        for r in requests
        if r["ttft"] * 1e3 <= ttft_slo
        and (
            r["output_len"] <= 1
            or (r["latency"] - r["ttft"]) * 1e3 / (r["output_len"] - 1) <= tpot_slo
        )
    )
    return met / total if total else float("nan")


def goodput(points: list[tuple[float, float]], target: float) -> tuple[str, float | None]:
    """Highest rate meeting the attainment target, interpolated between the
    last passing and first failing tested rate."""
    points = sorted(points)
    last_pass = None
    for (r0, a0), (r1, a1) in zip(points, points[1:], strict=False):
        if a0 >= target:
            last_pass = r0
        if a0 >= target > a1:
            return "interpolated", r0 + (a0 - target) / (a0 - a1) * (r1 - r0)
    if points and points[-1][1] >= target:
        return "above max tested", points[-1][0]
    if points and points[0][1] < target:
        return "below min tested", None
    return "interpolated", last_pass


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> Path:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


# ------------------------------------------------------ output-length mixes


def add_mix_args(parser: argparse.ArgumentParser, short: int, long: int, frac: float) -> None:
    parser.add_argument("--short-out", type=int, default=short, help="short output tokens")
    parser.add_argument("--long-out", type=int, default=long, help="long output tokens")
    parser.add_argument("--long-frac", type=float, default=frac, help="share of long requests")
    parser.add_argument(
        "--max-input", type=int, default=256, help="only prompts up to this many tokens"
    )


def check_mix_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not 0 < args.long_frac < 1:
        parser.error("--long-frac must be between 0 and 1")
    if not 0 < args.short_out < args.long_out:
        parser.error("need 0 < --short-out < --long-out")


def mix_spec(args: argparse.Namespace) -> str:
    return f"out{args.short_out}-{args.long_out}-p{args.long_frac:g}-in{args.max_input}"


def mix_rows(args: argparse.Namespace) -> list[dict]:
    return output_mix(
        load_dataset(args.dataset),
        max_requests(args),
        args.short_out,
        args.long_out,
        args.long_frac,
        args.max_input,
        args.seed,
    )


def output_classifier(args: argparse.Namespace):
    """Class of a benchmark request by its (forced, so exact) output length."""
    return lambda req: "long" if req["output_len"] >= args.long_out else "short"


# ------------------------------------------------------------ Poisson sweeps


def add_poisson_args(parser: argparse.ArgumentParser, rates: list[float], duration: float) -> None:
    parser.add_argument(
        "--rates",
        type=float,
        nargs="+",
        default=rates,
        help="mean requests/s",
    )
    add_session_args(parser)
    parser.add_argument(
        "--burstiness",
        type=float,
        default=1.0,
        help="1 = Poisson; below 1 = burstier (gamma arrivals)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=duration,
        help="seconds of arrivals per rate; requests per rate = rate x duration "
        "(at least --min-prompts)",
    )
    parser.add_argument("--min-prompts", type=int, default=100, help="floor for low rates")
    parser.add_argument(
        "--num-prompts", type=int, help="fixed requests per rate (overrides --duration)"
    )
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42, help="workload and arrival seed")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)


def add_session_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--fresh-server",
        action="store_true",
        help="start a new server for every rate instead of reusing one "
        "(with its prefix cache reset between rates)",
    )


def requests_for(args: argparse.Namespace, rate: float) -> int:
    """Requests sent at one rate: fixed (--num-prompts) or rate x duration."""
    if args.num_prompts is not None:
        return args.num_prompts
    return max(args.min_prompts, math.ceil(rate * args.duration))


def max_requests(args: argparse.Namespace) -> int:
    """Distinct prompts the workload needs: the largest count over all rates."""
    return max(requests_for(args, rate) for rate in args.rates)


CLASS_CSV_FIELDS = [
    "run",
    "eval",
    "scheduler",
    "rate",
    "burstiness",
    "preemptions",
    "class",
    "requests",
    "ttft_p50_ms",
    "ttft_p99_ms",
    "tpot_p50_ms",
    "tpot_p99_ms",
    "itl_p50_ms",
    "itl_p99_ms",
    "e2el_p50_ms",
    "e2el_p95_ms",
    "e2el_p99_ms",
    "e2el_max_ms",
    "norm_p50_ms",
    "norm_p99_ms",
    "request_throughput",
    "output_throughput",
]

# (header, key, format) columns for print_class_table.
DEFAULT_COLUMNS = [
    ("TTFT p50", "ttft_p50_ms", "{:.0f}"),
    ("TTFT p99", "ttft_p99_ms", "{:.0f}"),
    ("TPOT p50", "tpot_p50_ms", "{:.1f}"),
    ("E2E p50", "e2el_p50_ms", "{:.0f}"),
    ("E2E p95", "e2el_p95_ms", "{:.0f}"),
    ("E2E p99", "e2el_p99_ms", "{:.0f}"),
]


def class_rows(run: str, record: dict) -> list[dict]:
    summary = record["summary"]
    classes = ["all"] + [k for k in summary if isinstance(summary[k], dict) and k != "all"]
    return [
        {
            "run": run,
            **{k: record.get(k) for k in ("eval", "scheduler", "rate", "burstiness")},
            "preemptions": record["preemptions"],
            "class": cls,
            **summary[cls],
            "request_throughput": summary["request_throughput"],
            "output_throughput": summary["output_throughput"],
        }
        for cls in classes
    ]


def print_class_table(records: dict[str, dict], columns=DEFAULT_COLUMNS) -> None:
    """One line per run and class; times in ms."""
    width = max(len(run) for run in records) + 2
    header = f"{'run':<{width}}{'class':>7}{'n':>6}"
    header += "".join(f"{h:>10}" for h, _, _ in columns) + f"{'preempt':>9}"
    print(header + "\n" + "-" * len(header))
    for run, record in records.items():
        for row in class_rows(run, record):
            cells = "".join(f"{fmt.format(row[key]):>10}" for _, key, fmt in columns)
            print(
                f"{run:<{width}}{row['class']:>7}{row['requests']:>6}{cells}{row['preemptions']:>9}"
            )


def write_class_summary(out: Path) -> Path:
    """Rebuild OUT/summary.csv from every run's summary JSON in OUT."""
    rows = []
    for path in sorted(out.glob("*.summary.json")):
        rows += class_rows(path.name.removesuffix(".summary.json"), json.loads(path.read_text()))
    return write_csv(out / "summary.csv", CLASS_CSV_FIELDS, rows)


def poisson_sweep(
    args: argparse.Namespace,
    eval_name: str,
    rows: list[dict],
    workload_spec: str,
    class_of: Callable[[dict], str],
    columns=DEFAULT_COLUMNS,
    output_flags: list[str] | None = None,
) -> dict[str, dict]:
    """Run `rows` at every rate in args.rates, then summarize per class. One
    server serves the whole sweep (prefix cache reset between rates) unless
    --fresh-server. Each rate sends requests_for(args, rate) requests, a
    prefix of the same seeded order. By default each request generates
    exactly its row's `output_tokens`; pass output_flags to change that (e.g.
    natural EOS)."""
    if output_flags is None:
        output_flags = FORCED_OUTPUT
    model_dir = resolve_model_dir(args)
    out = args.out
    workload = write_jsonl(
        out / "workloads" / f"{workload_spec}-n{len(rows)}-s{args.seed}.jsonl", rows
    )
    records = {}
    session = f"{eval_name}-sweep-{mode_label(args)}{tag_suffix(args)}"
    with server_session(
        args, model_dir, args.max_num_seqs, out, session, rows, args.fresh_server
    ) as run_rate:
        for rate in args.rates:
            name = f"{eval_name}-r{rate:g}-{mode_label(args)}{tag_suffix(args)}"
            n = requests_for(args, rate)
            traffic = output_flags + count_flags(n, args.seed) + [
                "--request-rate", f"{rate:g}", "--burstiness", f"{args.burstiness:g}",
            ]  # fmt: skip
            metadata = [
                f"eval={eval_name}",
                f"workload={workload_spec}",
                f"dataset={args.dataset}",
                f"num_prompts={n}",
                f"seed={args.seed}",
                f"request_rate={rate:g}",
                f"burstiness={args.burstiness:g}",
                f"max_num_seqs={args.max_num_seqs}",
            ]
            run = run_rate(name, workload, traffic, metadata)
            records[name] = _sweep_record(args, eval_name, workload, rate, run, class_of)
            (out / f"{name}.summary.json").write_text(json.dumps(records[name], indent=2) + "\n")
            plot(out / f"{name}.json", out / "plots" / name)
    print()
    print_class_table(records, columns)
    print(f"\nwrote {write_class_summary(out)}")
    return records


def _sweep_record(args, eval_name, workload, rate, run, class_of) -> dict:
    return {
        "eval": eval_name,
        "workload": str(workload),
        "dataset": str(args.dataset),
        "rate": rate,
        "burstiness": args.burstiness,
        "scheduler": mode_label(args),
        "preemptions": run["preemptions"],
        "vllm_version": run["vllm_version"],
        "summary": summarize_by(run["result"], class_of),
    }


def serves_fork() -> bool:
    """Whether the active venv's vLLM is the fork (third_party/vllm)."""
    check = subprocess.run(
        [vllm_python(), "-c", "import vllm.length_aware"],
        capture_output=True,
        cwd=tempfile.gettempdir(),
    )
    return check.returncode == 0


def check_build(args: argparse.Namespace) -> None:
    """Refuse a run labeled as stock vLLM when the fork is active, so a
    forgotten venv switch cannot produce mislabeled baselines."""
    wants_stock = args.step_timing_hook or "stock" in args.tag
    if wants_stock and serves_fork():
        raise SystemExit(
            f"--step-timing-hook/--tag {args.tag!r} mean stock vLLM, but the active venv "
            f"serves the fork ({vllm_executable()}). Activate the stock venv first, or drop "
            "those options for a fork run."
        )


def start(args: argparse.Namespace) -> None:
    """Common preamble for every evaluation's main()."""
    os.chdir(PROJECT_ROOT)
    check_build(args)
    require_fork(args)
    args.out.mkdir(parents=True, exist_ok=True)
