"""Turn a matched decode profile and Nsight graph-level SQLite export into a CSV."""

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean

HOST_PHASES = (
    "cpu_schedule",
    "host_dispatch",
    "cpu_output_update",
    "host_group_commit",
    "cpu_stop_check",
)
DEVICE_TABLES = (
    "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
    "CUPTI_ACTIVITY_KIND_KERNEL",
    "CUPTI_ACTIVITY_KIND_MEMCPY",
    "CUPTI_ACTIVITY_KIND_MEMSET",
)


def merged_duration(intervals):
    occupied = end = 0
    for start, next_end in sorted(intervals):
        occupied += max(0, next_end - max(start, end))
        end = max(end, next_end)
    return occupied


def summarize(directory):
    host = defaultdict(list)
    for sample in json.loads((directory / "host_timings.json").read_text()):
        host[sample["arm"]].append(sample)
    traced = {
        sample["arm"]: sample
        for sample in json.loads((directory / "trace_timings.json").read_text())
    }
    with sqlite3.connect(directory / "trace.sqlite") as trace:
        tables = {name for (name,) in trace.execute("SELECT name FROM sqlite_master")}
        if DEVICE_TABLES[0] not in tables:
            raise ValueError("Capture with Nsight --cuda-graph-trace=graph")
        markers = list(trace.execute("""
            SELECT n.start, n.end, coalesce(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
            WHERE n.end IS NOT NULL AND coalesce(n.text, s.value) LIKE 'decode-audit/%'
            ORDER BY n.start
        """))
        device = [
            (start, end)
            for table in DEVICE_TABLES if table in tables
            for start, end in trace.execute(f"SELECT start, end FROM {table} WHERE end > start")
        ]

    policies = [label.rsplit("/", 1)[-1] for _, _, label in markers]
    if len(set(policies)) != len(policies) or set(policies) != host.keys() or host.keys() != traced.keys():
        raise ValueError("Expected one GPU timeline and matching host measurements per policy")

    rows = []
    for (begin, finish, _), policy in zip(markers, policies, strict=True):
        samples = host[policy]
        requests = samples[0]["batch"]
        tokens = samples[0]["output_tokens"]
        calls = samples[0]["scheduler_round_trips"]
        if any((s["batch"], s["output_tokens"], s["scheduler_round_trips"])
               != (requests, tokens, calls) for s in [*samples, traced[policy]]):
            raise ValueError(f"{policy} timings do not cover the same work")
        intervals = [
            (max(begin, start), min(finish, end))
            for start, end in device if start < finish and end > begin
        ]
        if not intervals:
            raise ValueError(f"{policy} has no GPU activity in the marked interval")
        span = max(end for _, end in intervals) - min(start for start, _ in intervals)
        idle = span - merged_duration(intervals)
        host_us = {
            phase: mean(s["times"].get(phase, {}).get("ns", 0) for s in samples) / (1000 * tokens)
            for phase in HOST_PHASES
        }
        rows.append({
            "policy": policy,
            "requests_per_batch": requests,
            "timed_output_tokens_per_batch": tokens,
            "untraced_repeats": len(samples),
            "scheduler_calls_per_batch": calls,
            **{f"{phase}_us_per_output_token": round(value, 3) for phase, value in host_us.items()},
            "timed_host_calls_us_per_output_token": round(
                sum(host_us[phase] for phase in HOST_PHASES if phase != "cpu_stop_check"), 3
            ),
            "untraced_wall_us_per_output_token": round(mean(s["wall_ns"] for s in samples) / (1000 * tokens), 3),
            "gpu_idle_between_launches_us_per_output_token": round(idle / (1000 * tokens), 3),
            "gpu_idle_between_launches_percent": round(100 * idle / span, 2),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = summarize(args.directory)
    output = args.directory / "timings.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
