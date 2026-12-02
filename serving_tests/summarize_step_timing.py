#!/usr/bin/env python3
"""Summarize engine-core step timing written via VLLM_STEP_TIMING_PATH.

Records are split into bursts at idle points (no running or waiting requests
after a step). By default only the last burst is summarized, which for
`vllm bench serve` is the measured run (the endpoint check and warmups come
first). The first record of each burst has its `gap_ms` dropped because it
includes idle time.

Usage:
  python serving_tests/summarize_step_timing.py runs/closed-batch/X.steps.jsonl
  python serving_tests/summarize_step_timing.py X.steps.jsonl --burst all --json out.json
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

PHASES = ["schedule_ms", "update_ms", "execute_ms", "sample_ms", "wait_ms", "gap_ms"]
# In sync mode `sample_tokens()` blocks until the GPU finishes, so its time is
# GPU wait; with the batch queue it is a non-blocking dispatch.
BLOCKING = {
    "sync": ["wait_ms", "sample_ms"],
    "batch_queue": ["wait_ms"],
}
SCHEDULER_PHASES = ["schedule_ms", "update_ms"]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def split_bursts(records: list[dict]) -> list[list[dict]]:
    bursts, current = [], []
    for rec in records:
        current.append(rec)
        if rec["running"] == 0 and rec["waiting"] == 0:
            bursts.append(current)
            current = []
    if current:
        bursts.append(current)
    return [b for b in bursts if any(r.get("sched_tokens", 0) for r in b)]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def summarize(burst: list[dict]) -> dict:
    burst = [dict(r) for r in burst]
    burst[0].pop("gap_ms", None)
    wall_ms = (burst[-1]["t"] - burst[0]["t"]) * 1e3 + burst[-1]["step_ms"]
    executed = [r for r in burst if r.get("sched_tokens", 0) > 0]
    phases = {}
    for key in PHASES:
        vals = [r[key] for r in burst if key in r]
        phases[key] = {
            "total_ms": sum(vals),
            "share_of_wall": sum(vals) / wall_ms if wall_ms else float("nan"),
            "calls": len(vals),
            "mean_ms": statistics.fmean(vals) if vals else float("nan"),
            "p50_ms": percentile(vals, 0.5),
            "p95_ms": percentile(vals, 0.95),
            "p99_ms": percentile(vals, 0.99),
            "max_ms": max(vals) if vals else float("nan"),
        }

    def total(keys):
        return sum(phases[k]["total_ms"] for k in keys)

    blocking = BLOCKING[burst[0]["mode"]]
    cpu = [k for k in PHASES if k not in blocking]
    n_exec = max(len(executed), 1)

    return {
        "mode": burst[0]["mode"],
        "records": len(burst),
        "executed_steps": len(executed),
        "max_batch_reqs": max((r.get("sched_reqs", 0) for r in burst), default=0),
        "scheduled_tokens": sum(r.get("sched_tokens", 0) for r in burst),
        "wall_ms": wall_ms,
        "scheduler_ms": total(SCHEDULER_PHASES),
        "scheduler_share": total(SCHEDULER_PHASES) / wall_ms,
        "scheduler_ms_per_executed_step": total(SCHEDULER_PHASES) / n_exec,
        "cpu_phases": cpu,
        "cpu_ms": total(cpu),
        "cpu_share": total(cpu) / wall_ms,
        "cpu_ms_per_executed_step": total(cpu) / n_exec,
        "wait_ms": total(blocking),
        "wait_share": total(blocking) / wall_ms,
        "wall_ms_per_executed_step": wall_ms / n_exec,
        "phases": phases,
    }


def print_summary(name: str, s: dict) -> None:
    print(f"== {name}: mode={s['mode']} records={s['records']} "
          f"executed_steps={s['executed_steps']} max_batch={s['max_batch_reqs']} "
          f"wall={s['wall_ms']:.1f} ms")
    print(f"   scheduler (schedule+update): {s['scheduler_ms']:.1f} ms "
          f"({s['scheduler_share']:.1%} of wall, "
          f"{s['scheduler_ms_per_executed_step']:.3f} ms/executed step)")
    print(f"   all CPU-side engine work:    {s['cpu_ms']:.1f} ms ({s['cpu_share']:.1%}, "
          f"{s['cpu_ms_per_executed_step']:.3f} ms/executed step)")
    print(f"   blocked on GPU output:       {s['wait_ms']:.1f} ms ({s['wait_share']:.1%})")
    print(f"   wall per executed step:      {s['wall_ms_per_executed_step']:.3f} ms")
    print(f"   {'phase':<12}{'total ms':>10}{'share':>8}{'calls':>7}"
          f"{'mean':>9}{'p50':>9}{'p95':>9}{'p99':>9}{'max':>9}")
    for key, p in s["phases"].items():
        print(f"   {key[:-3]:<12}{p['total_ms']:>10.1f}{p['share_of_wall']:>8.1%}"
              f"{p['calls']:>7}{p['mean_ms']:>9.3f}{p['p50_ms']:>9.3f}"
              f"{p['p95_ms']:>9.3f}{p['p99_ms']:>9.3f}{p['max_ms']:>9.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--burst", default="last", choices=["last", "all"])
    parser.add_argument("--json", type=Path, help="write summaries as JSON")
    args = parser.parse_args()

    out = {}
    for path in args.paths:
        bursts = split_bursts(load(path))
        if not bursts:
            print(f"{path}: no executed steps", file=sys.stderr)
            continue
        chosen = bursts[-1:] if args.burst == "last" else bursts
        for i, burst in enumerate(chosen):
            name = path.name if args.burst == "last" else f"{path.name}#{i}"
            out[name] = summarize(burst)
            print_summary(name, out[name])
    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
