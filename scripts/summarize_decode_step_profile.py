"""Summarize gaps between consecutive decode-only steps in Nsight SQLite traces."""

import argparse
import csv
import re
import sqlite3
from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import mean, median


def percentile(values, fraction):
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    index = int(position)
    next_index = min(index + 1, len(ordered) - 1)
    return ordered[index] + (ordered[next_index] - ordered[index]) * (position - index)


def merged_ranges(ranges):
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def idle_ranges(start, end, gpu, gpu_ends):
    cursor = start
    for index in range(bisect_right(gpu_ends, start), len(gpu)):
        busy_start, busy_end = gpu[index]
        if busy_start >= end:
            break
        if busy_start > cursor:
            yield cursor, busy_start
        cursor = max(cursor, busy_end)
    if cursor < end:
        yield cursor, end


def summarize(path):
    with sqlite3.connect(path) as trace:
        tables = {name for (name,) in trace.execute("SELECT name FROM sqlite_master")}
        if "NVTX_EVENTS" not in tables:
            raise ValueError(f"{path}: NVTX events are missing")
        marks = list(trace.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'predbatch/%'
            ORDER BY n.start
        """))
        gpu = merged_ranges(
            (start, end)
            for table in (
                "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL",
                "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET",
            )
            if table in tables
            for start, end in trace.execute(f"SELECT start, end FROM {table}")
        )
    if not gpu:
        raise ValueError(f"{path}: no CUDA GPU activity")

    annotations = [mark for mark in marks if mark[2] != "predbatch/step"]
    mark_times = [mark[0] for mark in annotations]
    gpu_starts = [item[0] for item in gpu]
    gpu_ends = [item[1] for item in gpu]
    iterations = []
    kinds = {"decode": 0, "mixed": 0, "prefill": 0, "empty": 0}
    for start, end, label in marks:
        if label != "predbatch/step":
            continue
        nested = annotations[bisect_left(mark_times, start):bisect_left(mark_times, end)]
        work = next((m[2] for m in nested if m[2].startswith("predbatch/work/")), None)
        if work is None:
            iterations.append(None)
            continue
        _, _, kind, count = work.split("/")
        kinds[kind] += 1
        first_gpu = bisect_right(gpu_ends, start)
        last_gpu = bisect_left(gpu_starts, end) - 1
        if kind != "decode" or first_gpu > last_gpu:
            iterations.append(None)
            continue
        iterations.append((
            max(start, gpu_starts[first_gpu]), min(end, gpu_ends[last_gpu]),
            int(count), nested,
        ))
    if not sum(kinds.values()):
        raise ValueError(f"{path}: PredBatch step annotations are missing")

    gaps = []
    pair_ns = 0
    phases = {p: 0 for p in ("schedule", "output", "dispatch", "sample", "wait")}
    for previous, following in zip(iterations, iterations[1:]):
        if previous is None or following is None:
            continue
        start, end = previous[1], following[0]
        idle = list(idle_ranges(start, end, gpu, gpu_ends))
        gaps.append(sum(stop - begin for begin, stop in idle))
        pair_ns += max(0, end - start) + (start - previous[0])
        for ns_start, ns_end, label in previous[3] + following[3]:
            phase = label.removeprefix("predbatch/")
            if phase in phases:
                phases[phase] += sum(
                    max(0, min(stop, ns_end) - max(begin, ns_start))
                    for begin, stop in idle
                )
    gap_total = sum(gaps)
    result = {
        **{f"{kind}_iterations": count for kind, count in kinds.items()},
        "mean_decode_batch_size": mean(entry[2] for entry in iterations if entry is not None)
        if any(entry is not None for entry in iterations) else None,
        "consecutive_decode_pairs": len(gaps),
        "gap_p50_us": median(gaps) / 1000 if gaps else None,
        "gap_p95_us": percentile(gaps, .95) / 1000 if gaps else None,
        "between_step_gap_pct": 100 * gap_total / pair_ns if pair_ns else None,
        **{f"gap_with_{phase}_ms": phase_ns / 1e6 for phase, phase_ns in phases.items()},
    }
    return result


def trace_order(path):
    suffix = re.search(r"_(\d+)$", path.stem)
    return int(suffix[1]) if suffix else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rates = (args.directory / "request-rates.txt").read_text().splitlines()
    traces = sorted(args.directory.glob("*.sqlite"), key=trace_order)
    if not rates or len(traces) != len(rates):
        parser.error("expected one SQLite trace per request rate")
    rows = [
        {"offered_requests_per_s": rate, "trace": trace.name, **summarize(trace)}
        for rate, trace in zip(rates, traces, strict=True)
    ]
    summary = args.directory / "decode-step-gaps.csv"
    with summary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(summary)


if __name__ == "__main__":
    main()
