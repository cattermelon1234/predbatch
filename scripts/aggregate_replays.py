"""Summarize run_final_compare.sh results across seeds.

BASE holds seed<N>/ folders, each with the arms' `vllm bench serve` JSONs (and
`*.prediction-report.json` for lease arms). The first table gives each metric's
mean and standard deviation across seeds. Later tables compare every arm with a
reference on the same seed (same prompts and arrival times): the mean change,
the range over seeds, and on how many seeds the arm was better.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from summarize_replays import p95_stall_ms

ARMS = (
    ("fcfs-sync", "fcfs-sync.json"),
    ("fcfs-async", "fcfs-async.json"),
    ("lease-mlp (orig)", "lease-mlp.json"),
    ("cutoff-async L40", "lease-mlp-cutoff-async.json"),
    ("cutoff-async L20", "layer20/lease-mlp-cutoff-async.json"),
    ("refresh1.5 L20", "layer20/lease-mlp-refresh-cutoff-async.json"),
    ("refresh1.25 L20", "layer20-growth1.25/lease-mlp-refresh-cutoff-async.json"),
)
# key, title, lower is better
METRICS = (
    ("output_throughput", "tok/s", False),
    ("mean_ttft_ms", "mean TTFT", True),
    ("p95_ttft_ms", "p95 TTFT", True),
    ("median_tpot_ms", "p50 TPOT", True),
    ("mean_e2el_ms", "mean E2E", True),
    ("median_e2el_ms", "p50 E2E", True),
    ("p95_e2el_ms", "p95 E2E", True),
    ("p99_e2el_ms", "p99 E2E", True),
    ("p95_stall_ms", "p95 stall", True),
    ("stalls_over_2s", "stalls>2s", True),
    ("preemptions", "preempts", True),
    ("prediction_mae", "pred MAE", True),
    ("prediction_r2", "pred R2", False),
)
REFERENCES = ("fcfs-async", "fcfs-sync", "cutoff-async L20")


def load(path):
    result = json.loads(path.read_text())
    metrics = {key: result.get(key) for key, _, _ in METRICS}
    metrics["p95_stall_ms"] = p95_stall_ms(result)
    metrics["stalls_over_2s"] = sum(
        1 for itl in result.get("itls") or [] if itl and max(itl) > 2
    )
    report = path.with_name(path.stem + ".prediction-report.json")
    if report.is_file():
        data = json.loads(report.read_text())
        metrics["preemptions"] = data.get("preemptions")
        scored = data.get("scheduler_prediction") or {}
        metrics["prediction_mae"] = scored.get("mae")
        metrics["prediction_r2"] = scored.get("r2")
    elif result.get("scheduler", "").startswith("fcfs"):
        metrics["preemptions"] = None  # FCFS logs no predictions
    return metrics


def collect(base):
    runs = {}  # seed -> arm -> metrics
    for seed_dir in sorted(base.glob("seed*")):
        arms = {
            label: load(seed_dir / name)
            for label, name in ARMS
            if (seed_dir / name).is_file()
        }
        if arms:
            runs[seed_dir.name] = arms
    return runs


def fmt(value, key):
    if value is None:
        return "n/a"
    if key == "prediction_r2":
        return f"{value:.3f}"
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.1f}"


def absolute_table(runs):
    lines = [f"{'arm':<18}  {'seeds':>5}" + "".join(f"  {t:>17}" for _, t, _ in METRICS)]
    lines.append("-" * len(lines[0]))
    for label, _ in ARMS:
        values = [arms[label] for arms in runs.values() if label in arms]
        if not values:
            continue
        cells = []
        for key, _, _ in METRICS:
            xs = [v[key] for v in values if v.get(key) is not None]
            if not xs:
                cells.append(f"{'n/a':>17}")
            elif len(xs) == 1:
                cells.append(f"{fmt(xs[0], key):>17}")
            else:
                mean, sd = statistics.mean(xs), statistics.stdev(xs)
                cells.append(f"{fmt(mean, key) + ' ± ' + fmt(sd, key):>17}")
        lines.append(f"{label:<18}  {len(values):>5}" + "".join(f"  {c}" for c in cells))
    return "\n".join(lines)


def paired_table(runs, reference):
    seeds = [s for s, arms in runs.items() if reference in arms]
    if not seeds:
        return f"(no seed has {reference})"
    lines = [f"Change vs {reference} on the same seed: mean % [min, max] and seeds better"]
    lines.append(f"{'arm':<18}" + "".join(f"  {t:>22}" for _, t, _ in METRICS[:10]))
    lines.append("-" * len(lines[1]))
    for label, _ in ARMS:
        if label == reference:
            continue
        cells, any_value = [], False
        for key, _, lower in METRICS[:10]:
            changes = []
            for seed in seeds:
                arm, ref = runs[seed].get(label), runs[seed][reference]
                if arm and arm.get(key) is not None and ref.get(key):
                    changes.append(100 * (arm[key] - ref[key]) / ref[key])
            if not changes:
                cells.append(f"{'n/a':>22}")
                continue
            any_value = True
            wins = sum((c < 0) if lower else (c > 0) for c in changes)
            text = (
                f"{statistics.mean(changes):+.1f} [{min(changes):+.0f},{max(changes):+.0f}]"
                f" {wins}/{len(changes)}"
            )
            cells.append(f"{text:>22}")
        if any_value:
            lines.append(f"{label:<18}" + "".join(f"  {c}" for c in cells))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    runs = collect(args.base)
    if not runs:
        sys.exit(f"No seed*/ results under {args.base}")
    complete = [s for s, arms in runs.items() if len(arms) == len(ARMS)]
    print(f"Seeds with results: {', '.join(runs)} ({len(complete)} complete)")
    print("Times in ms. Mean ± standard deviation across seeds.\n")
    print(absolute_table(runs))
    for reference in REFERENCES:
        print()
        print(paired_table(runs, reference))
    print(
        "\nNegative % is better except tok/s. Treat a change as real only if it has "
        "the same sign on every seed."
    )
    if any(math.isnan(x) for arms in runs.values() for m in arms.values()
           for x in m.values() if isinstance(x, float)):
        print("Warning: some metrics are NaN.")


if __name__ == "__main__":
    main()
