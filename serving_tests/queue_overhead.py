#!/usr/bin/env python3
"""Scheduler overhead with a long waiting queue.

Workload: --n requests (default 512) sent at once with --max-num-seqs 16, so
almost all of them wait. Each generates a random fixed length between
--min-out and --max-out tokens (default 16-64), so the queue drains over
many steps and predicted lengths differ (identical keys would make the lease
scheduler's sort artificially cheap). Prompts are real, at most --max-input
tokens.

What it shows: how per-step scheduler time grows with the number of waiting
requests. The closed batch (closed_batch.py) has an empty queue, so it
cannot show this. On every step the lease scheduler re-sorts the running
batch and the whole waiting queue and rebuilds the queue, while FCFS only
looks at the head. The engine step timer records schedule() and
update_from_output() time per step; steps are grouped by how many requests
were waiting when schedule() ran, and a line is fitted to schedule time vs
queue length.

  --sched fcfs
  --sched lease-oracle      scheduler cost without the MLP
  --sched lease-mlp         adds the predictor (its cost shows in the model
                            runner, not in schedule time)

Use --sync, so each step's timings belong to one batch. See
docs/serving-tests.md.
"""

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

# Run as a file, so make `serving_tests` importable. Appended, not prepended:
# the repo root holds an untracked vllm/ clone that must not shadow vLLM.
sys.path.append(str(Path(__file__).resolve().parent.parent))
from serving_tests import common  # noqa: E402
from serving_tests.common import mode_label  # noqa: E402
from serving_tests.summarize_step_timing import load, split_bursts  # noqa: E402

EXAMPLES = """\
examples (on the GPU node, from the repo root):
  python serving_tests/queue_overhead.py --sync
  python serving_tests/queue_overhead.py --sync --sched lease-oracle
  python serving_tests/queue_overhead.py --sync --sched lease-mlp
  python serving_tests/queue_overhead.py --sync --n 1024
"""

# Waiting-queue length buckets: [lo, hi).
BUCKETS = [(0, 1), (1, 16), (16, 64), (64, 256), (256, 1024), (1024, 10**9)]

CSV_FIELDS = [
    "run",
    "scheduler",
    "n",
    "bucket",
    "steps",
    "schedule_mean_ms",
    "schedule_p50_ms",
    "schedule_p99_ms",
    "update_mean_ms",
    "step_mean_ms",
    "slope_us_per_waiting",
    "intercept_ms",
    "preemptions",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--n", type=int, default=512, help="requests, all sent at once")
    parser.add_argument("--min-out", type=int, default=16, help="shortest output (tokens)")
    parser.add_argument("--max-out", type=int, default=64, help="longest output (tokens)")
    parser.add_argument("--max-input", type=int, default=256, help="longest prompt (tokens)")
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=Path, default=common.DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=Path("runs/queue-overhead"))
    common.add_server_args(parser)
    args = parser.parse_args(argv)
    common.check_server_args(parser, args)
    if not 0 < args.min_out <= args.max_out:
        parser.error("need 0 < --min-out <= --max-out")
    return args


def run_name(args: argparse.Namespace) -> str:
    return f"queue-overhead-n{args.n}-{mode_label(args)}{common.tag_suffix(args)}"


def select_rows(rows: list[dict], args: argparse.Namespace) -> list[dict]:
    rng = random.Random(args.seed)
    pool = [r for r in rows if r["input_tokens"] <= args.max_input]
    chosen = common.take(pool, args.n, rng, f"prompts <= {args.max_input} tokens")
    return [dict(r, output_tokens=rng.randint(args.min_out, args.max_out)) for r in chosen]


def fit_line(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Least-squares slope and intercept of ys against xs."""
    if len(xs) < 2 or len(set(xs)) < 2:
        return float("nan"), float("nan")
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum(
        (x - mx) ** 2 for x in xs
    )
    return slope, my - slope * mx


def queue_profile(records: list[dict]) -> dict:
    """Scheduler time per step, grouped by the waiting-queue length when
    schedule() ran (the previous step's count; the first step is skipped)."""
    steps = [
        dict(rec, waiting_before=prev["waiting"])
        for prev, rec in zip(records, records[1:], strict=False)
        if rec.get("sched_tokens", 0) > 0 and "schedule_ms" in rec
    ]
    buckets = []
    for lo, hi in BUCKETS:
        group = [s for s in steps if lo <= s["waiting_before"] < hi]
        if not group:
            continue
        sched = [s["schedule_ms"] for s in group]
        buckets.append(
            {
                "bucket": f"{lo}"
                if hi == lo + 1
                else f"{lo}+"
                if hi >= 10**9
                else f"{lo}-{hi - 1}",
                "steps": len(group),
                "schedule_mean_ms": statistics.fmean(sched),
                "schedule_p50_ms": common.percentile(sched, 0.5),
                "schedule_p99_ms": common.percentile(sched, 0.99),
                "update_mean_ms": statistics.fmean(s.get("update_ms", 0.0) for s in group),
                "step_mean_ms": statistics.fmean(s["step_ms"] for s in group),
            }
        )
    slope, intercept = fit_line(
        [s["waiting_before"] for s in steps], [s["schedule_ms"] for s in steps]
    )
    return {
        "steps": len(steps),
        "max_waiting": max((s["waiting_before"] for s in steps), default=0),
        "slope_us_per_waiting": slope * 1e3,
        "intercept_ms": intercept,
        "buckets": buckets,
    }


def csv_rows(run: str, record: dict) -> list[dict]:
    profile = record["queue_profile"]
    return [
        {
            "run": run,
            **{k: record[k] for k in ("scheduler", "n", "preemptions")},
            **bucket,
            "slope_us_per_waiting": profile["slope_us_per_waiting"],
            "intercept_ms": profile["intercept_ms"],
        }
        for bucket in profile["buckets"]
    ]


def print_profile(run: str, record: dict) -> None:
    profile = record["queue_profile"]
    print(
        f"\n== {run}: {profile['steps']} steps, up to {profile['max_waiting']} waiting, "
        f"preemptions {record['preemptions']}"
    )
    print(
        f"   schedule() ~ {profile['intercept_ms']:.3f} ms "
        f"+ {profile['slope_us_per_waiting']:.2f} us per waiting request"
    )
    print(f"   {'waiting':>10}{'steps':>7}{'sched mean':>12}{'sched p99':>11}{'update':>9}")
    for b in profile["buckets"]:
        print(
            f"   {b['bucket']:>10}{b['steps']:>7}{b['schedule_mean_ms']:>12.3f}"
            f"{b['schedule_p99_ms']:>11.3f}{b['update_mean_ms']:>9.3f}"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common.start(args)
    out = args.out
    rows = select_rows(common.load_dataset(args.dataset), args)
    name = run_name(args)
    spec = f"out{args.min_out}-{args.max_out}-in{args.max_input}"
    workload = common.write_jsonl(out / "workloads" / f"{spec}-n{args.n}-s{args.seed}.jsonl", rows)

    # All n at once (rate inf, no concurrency cap); max-num-seqs keeps the rest waiting.
    traffic = [*common.FORCED_OUTPUT, *common.count_flags(args.n, args.seed)]
    traffic += ["--request-rate", "inf"]
    metadata = [
        "eval=queue-overhead",
        f"workload={spec}",
        f"dataset={args.dataset}",
        f"max_num_seqs={args.max_num_seqs}",
    ]
    run = common.run_once(
        args,
        common.resolve_model_dir(args),
        out,
        name,
        workload,
        rows,
        args.max_num_seqs,
        traffic,
        metadata,
    )
    bursts = split_bursts(load(run["steps"]))
    if not bursts:
        raise SystemExit(f"no executed steps in {run['steps']}")
    requests, failed = common.request_records(run["result"])
    record = {
        "eval": "queue-overhead",
        "scheduler": mode_label(args),
        "n": args.n,
        "max_num_seqs": args.max_num_seqs,
        "preemptions": run["preemptions"],
        "vllm_version": run["vllm_version"],
        "queue_profile": queue_profile(bursts[-1]),  # the last burst is the measured run
        "summary": common.run_summary(run["result"], requests, failed),
    }
    (out / f"{name}.summary.json").write_text(json.dumps(record, indent=2) + "\n")
    print_profile(name, record)

    rows_out = []
    for path in sorted(out.glob("*.summary.json")):
        rows_out += csv_rows(path.name.removesuffix(".summary.json"), json.loads(path.read_text()))
    print(f"\nwrote {common.write_csv(out / 'summary.csv', CSV_FIELDS, rows_out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
