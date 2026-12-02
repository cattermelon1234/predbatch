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
import sys
from pathlib import Path

# Run as a file, so make `serving_tests` importable. Appended, not prepended:
# the repo root holds an untracked vllm/ clone that must not shadow vLLM.
sys.path.append(str(Path(__file__).resolve().parent.parent))
from serving_tests import common  # noqa: E402
from serving_tests.common import MAX_MODEL_LEN, mode_label  # noqa: E402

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
    # The current docs use data/vicuna13b-test-any-turn.jsonl; pass --dataset to use it.
    parser.add_argument("--dataset", type=Path, default=Path("data/vicuna13b-test.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("runs/closed-batch"))
    common.add_server_args(parser, oracle=False)  # natural EOS: no lengths to look up
    args = parser.parse_args(argv)
    common.check_server_args(parser, args)
    return args


def run_name(args: argparse.Namespace) -> str:
    return f"closed-n{args.n}-cap{args.cap}-{mode_label(args)}{common.tag_suffix(args)}"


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


def bench_command(
    args: argparse.Namespace, model_dir: Path, subset: Path, out: Path, name: str, version: str
) -> list[str]:
    # request-rate inf + max-concurrency N + num-prompts N: all N are sent at
    # once and nothing else is sent while they run. Warmups are cache-salted by
    # the client and finish before the measured burst starts.
    metadata = [
        f"output_cap={args.cap}",
        f"scheduler=closed-batch-{mode_label(args)}",
        f"batch_size={args.n}",
        f"dataset={args.dataset}",
        f"vllm_version={version}",
    ]
    return common.bench_command(args, model_dir, subset, out, name, metadata) + [
        "--custom-output-len", str(args.cap),
        "--num-prompts", str(args.n), "--no-oversample", "--seed", "42",
        "--request-rate", "inf", "--max-concurrency", str(args.n),
    ]  # fmt: skip


def server_command(args: argparse.Namespace, model_dir: Path) -> list[str]:
    return common.server_command(args, model_dir, max_num_seqs=args.n)


# From summarize_step_timing.py: per executed step, and as a share of wall time.
OVERHEAD_KEYS = (
    "executed_steps",
    "wall_ms_per_executed_step",
    "scheduler_ms_per_executed_step",
    "scheduler_share",
    "cpu_ms_per_executed_step",
    "cpu_share",
    "wait_share",
)


def summarize(result: dict, steps_summary: dict) -> dict:
    """Client latency (TTFT, TPOT, ITL, end to end) plus engine overhead."""
    requests, failed = common.request_records(result)
    summary = common.run_summary(result, requests, failed)
    overhead = {k: steps_summary[k] for k in OVERHEAD_KEYS if k in steps_summary}
    for phase in ("schedule", "update"):
        stats = steps_summary.get("phases", {}).get(f"{phase}_ms")
        if stats:
            overhead[f"{phase}_p50_ms"] = stats["p50_ms"]
            overhead[f"{phase}_p99_ms"] = stats["p99_ms"]
    summary["overhead"] = overhead
    return summary


CSV_FIELDS = [
    "run",
    "n",
    "cap",
    "scheduler",
    "preemptions",
    "requests",
    "ttft_p50_ms",
    "ttft_p99_ms",
    "tpot_p50_ms",
    "tpot_p99_ms",
    "itl_p50_ms",
    "itl_p99_ms",
    "e2el_p50_ms",
    "e2el_p99_ms",
    "output_throughput",
    *OVERHEAD_KEYS,
    "schedule_p50_ms",
    "update_p50_ms",
]


def csv_row(run: str, record: dict) -> dict:
    summary = record["summary"]
    return {
        "run": run,
        **{k: record[k] for k in ("n", "cap", "scheduler", "preemptions")},
        **summary["all"],
        "output_throughput": summary["output_throughput"],
        **summary["overhead"],
    }


def print_table(run: str, record: dict) -> None:
    row = csv_row(run, record)
    nan = float("nan")
    print(f"\n== {run}  ({row['requests']} requests, preemptions {row['preemptions']})")
    print(
        f"   TTFT p50/p99 {row['ttft_p50_ms']:.1f} / {row['ttft_p99_ms']:.1f} ms   "
        f"TPOT p50/p99 {row['tpot_p50_ms']:.2f} / {row['tpot_p99_ms']:.2f} ms   "
        f"ITL p99 {row['itl_p99_ms']:.1f} ms"
    )
    print(
        f"   per step: wall {row.get('wall_ms_per_executed_step', nan):.2f} ms, "
        f"scheduler {row.get('scheduler_ms_per_executed_step', nan):.3f} ms "
        f"({row.get('scheduler_share', nan):.1%}), "
        f"all CPU {row.get('cpu_ms_per_executed_step', nan):.2f} ms "
        f"({row.get('cpu_share', nan):.1%})"
    )


def write_summary_csv(out: Path) -> Path:
    """Rebuild OUT/summary.csv from every run's summary JSON."""
    rows = [
        csv_row(path.name.removesuffix(".summary.json"), json.loads(path.read_text()))
        for path in sorted(out.glob("*.summary.json"))
    ]
    return common.write_csv(out / "summary.csv", CSV_FIELDS, rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(common.PROJECT_ROOT)
    common.check_build(args)
    common.require_fork(args)
    model_dir = common.resolve_model_dir(args)
    name = run_name(args)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    digest = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    (out / "dataset.sha256").write_text(f"{digest}  {args.dataset}\n")
    version = common.record_environment(out, name)

    rows = [json.loads(line) for line in args.dataset.open() if line.strip()]
    rows = select_prompts(rows, args.n, args.cap, args.kv_tokens, args.allow_preempt)
    subset = out / f"{name}.prompts.jsonl"
    subset.write_text("".join(json.dumps(r) + "\n" for r in rows))

    with common.running_server(args, model_dir, args.n, out, name) as steps:
        common.run_tee(
            bench_command(args, model_dir, subset, out, name, version),
            out / f"{name}.bench.log",
        )
        # Check that the batch was never preempted.
        preempt = common.record_preemptions(args.port, out, name, expect_zero=True)

    steps_json = out / f"{name}.steps-summary.json"
    common.run_tee(
        [
            sys.executable,
            str(common.HERE / "summarize_step_timing.py"),
            str(steps),
            "--json",
            str(steps_json),
        ],
        out / f"{name}.steps-summary.txt",
    )
    # One entry, keyed by the steps file name; empty if no step executed.
    steps_summary = next(iter(json.loads(steps_json.read_text()).values()), {})
    record = {
        "n": args.n,
        "cap": args.cap,
        "scheduler": mode_label(args),
        "tag": args.tag,
        "preemptions": preempt,
        "vllm_version": version,
        "model": str(model_dir),
        "tokenizer": str(args.tokenizer_dir or model_dir),
        "dataset": str(args.dataset),
        "summary": summarize(json.loads((out / f"{name}.json").read_text()), steps_summary),
    }
    (out / f"{name}.summary.json").write_text(json.dumps(record, indent=2) + "\n")
    print_table(name, record)
    print(f"\nwrote {write_summary_csv(out)}")
    common.plot(out / f"{name}.json", out / "plots" / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
