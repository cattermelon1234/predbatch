"""Generate paired traces across loads/seeds and bootstrap run-level means.

Run after installing predbatch, or with PYTHONPATH=src. Core dependencies only.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def bootstrap_interval(values: list[float], seed: int = 42) -> tuple[float, float]:
    if len(values) < 2:
        return values[0], values[0]
    rng = random.Random(seed)
    samples = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(2000))
    return samples[49], samples[1949]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rates", default="10,30,60")
    parser.add_argument("--seeds", default="41,42,43")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--policies", default="fcfs,las,oracle-srtf")
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; use a new directory")
    rates = [float(value) for value in args.rates.split(",")]
    seeds = [int(value) for value in args.seeds.split(",")]
    if not seeds or len(set(seeds)) != len(seeds) or len(set(rates)) != len(rates):
        parser.error("rates and seeds must be nonempty and unique")
    args.output.mkdir(parents=True)
    groups = defaultdict(list)

    def execute(*arguments):
        subprocess.run([sys.executable, "-m", "predbatch", *map(str, arguments)], check=True)

    for rate in rates:
        for seed in seeds:
            root = args.output / f"rate-{rate:g}-seed-{seed}"
            trace = root / "arrivals.jsonl"
            execute(
                "trace",
                "--catalog",
                args.catalog,
                "--output",
                trace,
                "--count",
                args.count,
                "--rate",
                rate,
                "--seed",
                seed,
            )
            extra = ["--predictions", args.predictions] if args.predictions else []
            execute(
                "compare",
                "--catalog",
                args.catalog,
                "--trace",
                trace,
                "--config",
                args.config,
                "--policies",
                args.policies,
                "--seed",
                seed,
                "--output",
                root / "comparison",
                *extra,
            )
            for path in (root / "comparison").glob("*/summary.json"):
                summary = json.loads(path.read_text())
                for name, value in {
                    "requests_per_s": summary["requests_per_s"],
                    "output_tokens_per_s": summary["output_tokens_per_s"],
                    "slo_goodput_per_s": summary["slo_goodput_per_s"],
                    "e2e_p95_s": summary["metrics"]["e2e_s"]["p95"],
                    "unfinished": summary["unfinished_total"],
                }.items():
                    if value is not None:
                        groups[(rate, summary["policy"], name)].append(value)
    with (args.output / "aggregate.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["rate", "policy", "metric", "runs", "mean", "bootstrap_95_low", "bootstrap_95_high"]
        )
        for (rate, policy, metric), values in sorted(groups.items()):
            low, high = bootstrap_interval(values)
            writer.writerow(
                [rate, policy, metric, len(values), statistics.fmean(values), low, high]
            )
    print(f"Aggregate simulation results: {args.output / 'aggregate.csv'}")


if __name__ == "__main__":
    main()
