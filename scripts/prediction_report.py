"""Score logged length predictions against the lengths actually served.

Reads the JSONL written by the scheduler's `prediction_log_file`. Warmup
requests reuse the first benchmark prompt, so the last record per prompt hash
is the timed request. Uses only the standard library.
"""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def load_records(path: Path) -> list[dict]:
    latest = {}
    for line in path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            latest[record["prompt_key"]] = record
    return list(latest.values())


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for index in order[start : end + 1]:
            ranks[index] = (start + end) / 2
        start = end + 1
    return ranks


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return statistics.correlation(x, y)


def score(predicted: list[float], actual: list[float]) -> dict:
    errors = [p - a for p, a in zip(predicted, actual, strict=True)]
    absolute = [abs(e) for e in errors]
    mean_actual = statistics.fmean(actual)
    total = sum((a - mean_actual) ** 2 for a in actual)
    return {
        "mae": statistics.fmean(absolute),
        "median_absolute_error": statistics.median(absolute),
        "rmse": math.sqrt(statistics.fmean(e * e for e in errors)),
        "r2": 1 - sum(e * e for e in errors) / total if total else None,
        "bias": statistics.fmean(errors),
        "spearman": pearson(average_ranks(predicted), average_ranks(actual)),
        "exact": sum(p == a for p, a in zip(predicted, actual, strict=True)) / len(actual),
        "within_2x": sum(a / 2 <= p <= 2 * a for p, a in zip(predicted, actual, strict=True))
        / len(actual),
        "mean_predicted": statistics.fmean(predicted),
        "mean_actual": mean_actual,
    }


def report(records: list[dict], result: dict | None = None) -> dict:
    scored = [r for r in records if r["predicted"] is not None and r["output_tokens"]]
    if not scored:
        raise SystemExit("No finished requests with predictions in the log")
    actual = [float(r["output_tokens"]) for r in scored]
    summary = {
        "requests": len(records),
        "scored": len(scored),
        "unpredicted": len(records) - len(scored),
        "preemptions": sum(r["preemptions"] for r in records),
        "preempted_requests": sum(r["preemptions"] > 0 for r in records),
        "finish_reasons": dict(Counter(str(r["finish_reason"]) for r in records)),
        "scheduler_prediction": score([float(r["predicted"]) for r in scored], actual),
    }
    raw = [r for r in scored if r["raw_prediction"] is not None]
    if len(raw) == len(scored):
        summary["raw_prediction"] = score([float(r["raw_prediction"]) for r in raw], actual)
    if result is not None:
        summary["benchmark_check"] = {
            "completed": result.get("completed"),
            "matches_completed": result.get("completed") == len(records),
            "benchmark_output_tokens": result.get("total_output_tokens"),
            "logged_output_tokens": sum(r["output_tokens"] for r in records),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--result", type=Path, help="vllm bench serve result JSON")
    args = parser.parse_args()
    result = json.loads(args.result.read_text()) if args.result else None
    print(json.dumps(report(load_records(args.log), result), indent=2))


if __name__ == "__main__":
    main()
