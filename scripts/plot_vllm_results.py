"""Plot saved Python `vllm bench serve` JSON, optionally with server metrics.

Standalone; no vLLM, model, or dataset imports. Matplotlib is needed only when
rendering figures. Use --summary-only to export CSV without plotting libraries.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

METRICS = (
    ("ttft", "Time to first token"),
    ("tpot", "Time per output token"),
    ("itl", "Inter-token latency"),
    ("e2el", "End-to-end latency"),
)
NUMBER = r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
SERVER_METRICS = re.compile(
    rf"Engine\s+(?P<engine>\d+):\s*Avg prompt throughput:\s*(?P<prompt>{NUMBER})\s*tokens/s,\s*"
    rf"Avg generation throughput:\s*(?P<generation>{NUMBER})\s*tokens/s,\s*"
    rf"Running:\s*(?P<running>\d+)\s*reqs,\s*Waiting:\s*(?P<waiting>\d+)\s*reqs,\s*"
    rf"GPU KV cache usage:\s*(?P<kv>{NUMBER})%"
)


def number(value):
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    ):
        return float(value)
    return None


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires samples")
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


@dataclass
class Run:
    path: Path
    label: str
    raw: dict
    requests: list[dict]
    notes: list[str]
    output_cap: int | None = None

    def samples(self, metric: str) -> list[float]:
        rows = [row for row in self.requests if row["success"] is True]
        if metric == "itl":
            return [value for row in rows for value in row["itls_s"]]
        return [row[metric + "_s"] for row in rows if row[metric + "_s"] is not None]

    def statistic_ms(self, metric: str, statistic: str):
        prefix = "median" if statistic == "p50" else statistic
        saved = number(self.raw.get(f"{prefix}_{metric}_ms"))
        if saved is None and statistic == "p50":
            saved = number(self.raw.get(f"p50_{metric}_ms"))
        if saved is not None:
            return saved
        values = self.samples(metric)
        if not values:
            return None
        value = (
            statistics.fmean(values)
            if statistic == "mean"
            else percentile(values, int(statistic[1:]) / 100)
        )
        return value * 1000


def parse_output_cap(value) -> int:
    if isinstance(value, bool) or not re.fullmatch(r"[1-9][0-9]*", str(value)):
        raise ValueError("output cap must be a positive integer")
    return int(value)


def load_run(path: Path, label: str | None = None, output_cap: int | None = None) -> Run:
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or not any(
        key in raw for key in ("completed", "request_throughput", "mean_ttft_ms")
    ):
        raise ValueError(f"{path}: expected a vllm bench serve result object")
    keys = ("ttfts", "itls", "latencies", "start_times", "input_lens", "output_lens", "errors")
    arrays = {}
    for key in keys:
        value = raw.get(key)
        if value is not None and not isinstance(value, list):
            raise ValueError(f"{path}: {key} must be a list")
        arrays[key] = value or []
    sizes = {len(value) for value in arrays.values() if value}
    if len(sizes) > 1:
        raise ValueError(
            f"{path}: per-request arrays have different lengths; cannot align measurements"
        )
    count = next(iter(sizes), 0)
    notes = []
    saved_cap = raw.get("output_cap")
    saved_cap = parse_output_cap(saved_cap) if saved_cap is not None else None
    if output_cap is not None:
        output_cap = parse_output_cap(output_cap)
        if saved_cap is not None and output_cap != saved_cap:
            raise ValueError(f"{path}: --output-cap conflicts with saved output_cap metadata")
    else:
        output_cap = saved_cap
    if output_cap is None:
        notes.append(
            "Output cap is unknown; cap-hit statistics are unavailable. Save --metadata output_cap=2048 in the benchmark, or supply --output-cap for an older run. The maximum observed length is not used to infer the cap."
        )
    else:
        notes.append(
            "Cap-hit fraction counts successful measured outputs at or above the configured cap. It is a proxy for possible truncation; saved benchmark arrays do not distinguish EOS from a length stop at the boundary."
        )
    if not count:
        notes.append(
            "No per-request samples; percentile bars use saved aggregates only. Re-run with --save-detailed for distributions and timelines."
        )
    unknown_outcomes = False
    reconstructed = False
    records = []

    def at(key, index):
        return arrays[key][index] if arrays[key] else None

    for i in range(count):
        errors = at("errors", i)
        output_tokens = number(at("output_lens", i))
        if arrays["errors"]:
            success = not bool(errors)
        elif arrays["output_lens"]:
            success = output_tokens is not None and output_tokens > 0
        elif number(raw.get("failed")) == 0 or number(raw.get("completed")) == count:
            success = True
        else:
            success = None
            unknown_outcomes = True
        raw_itls = at("itls", i)
        if raw_itls is not None and not isinstance(raw_itls, list):
            raise ValueError(f"{path}: itls[{i}] must be a list")
        itls = [number(value) for value in raw_itls or []]
        if any(value is None for value in itls):
            raise ValueError(f"{path}: invalid inter-token measurement at request {i}")
        ttft = number(at("ttfts", i))
        latency = number(at("latencies", i))
        if latency is None and ttft is not None and raw_itls is not None:
            latency = ttft + sum(itls)
            reconstructed = True
        if success and latency is not None and ttft is not None and ttft > latency + 1e-9:
            raise ValueError(f"{path}: TTFT exceeds end-to-end latency at request {i}")
        tpot = None
        if (
            output_tokens is not None
            and output_tokens > 1
            and latency is not None
            and ttft is not None
        ):
            tpot = max(0, latency - ttft) / (output_tokens - 1)
        records.append(
            {
                "index": i,
                "success": success,
                "input_tokens": number(at("input_lens", i)),
                "output_tokens": output_tokens,
                "start_s": number(at("start_times", i)),
                "ttft_s": ttft,
                "e2el_s": latency,
                "tpot_s": tpot,
                "itls_s": itls,
            }
        )
    if unknown_outcomes:
        notes.append(
            "Some request outcomes cannot be identified; those samples are excluded from distributions. Save detailed results, including errors."
        )
    if reconstructed:
        notes.append(
            "Some E2E samples were reconstructed as TTFT + sum(ITLs), because explicit latencies were absent."
        )
    if number(raw.get("failed")):
        notes.append(
            f"Benchmark reports {raw['failed']} failed requests. Distributions include successful requests only."
        )
    return Run(path, label or path.stem, raw, records, notes, output_cap)


def length_summary(run: Run) -> dict:
    values = [
        row["output_tokens"]
        for row in run.requests
        if row["success"] is True and row["output_tokens"] is not None
    ]
    hits = sum(value >= run.output_cap for value in values) if run.output_cap else None
    return {
        "output_cap": run.output_cap,
        "successful_outputs_measured": len(values),
        "cap_hit_count": hits if values else None,
        "cap_hit_fraction": hits / len(values) if values and hits is not None else None,
        "min_output_tokens": min(values) if values else None,
        "mean_output_tokens": statistics.fmean(values) if values else None,
        "p50_output_tokens": percentile(values, 0.5) if values else None,
        "p95_output_tokens": percentile(values, 0.95) if values else None,
        "max_output_tokens": max(values) if values else None,
    }


def summary_row(run: Run) -> dict:
    result = {
        "label": run.label,
        "file": str(run.path),
        "model": run.raw.get("model_id"),
        "configured_rps": run.raw.get("request_rate"),
        "completed": run.raw.get("completed"),
        "failed": run.raw.get("failed"),
        "duration_s": run.raw.get("duration"),
        "request_throughput_rps": run.raw.get("request_throughput"),
        "output_throughput_tokens_s": run.raw.get("output_throughput"),
        **length_summary(run),
    }
    for metric, _ in METRICS:
        for statistic in ("mean", "p50", "p95", "p99"):
            result[f"{statistic}_{metric}_ms"] = run.statistic_ms(metric, statistic)
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_server_log(path: Path, engine: int = 0, year: int | None = None) -> list[dict]:
    records = []
    origin = previous = None
    year = year or datetime.now().year
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = re.sub(r"\x1b\[[0-9;]*m", "", line)
            match = SERVER_METRICS.search(line)
            if not match or int(match["engine"]) != engine:
                continue
            stamp = re.search(r"\bINFO\s+(\d{2}-\d{2})\s+(\d{2}:\d{2}:\d{2})", line)
            if not stamp:
                continue
            timestamp = datetime.strptime(
                f"{year}-" + stamp[1] + " " + stamp[2], "%Y-%m-%d %H:%M:%S"
            )
            if previous is not None and timestamp < previous:
                if previous.month == 12 and timestamp.month == 1:
                    year += 1
                    timestamp = timestamp.replace(year=year)
                else:
                    raise ValueError(
                        "server metric timestamps are out of order; use one chronological server log"
                    )
            origin = origin or timestamp
            previous = timestamp
            prefix = re.search(rf"Prefix cache hit rate:\s*({NUMBER})%", line)
            records.append(
                {
                    "elapsed_s": (timestamp - origin).total_seconds(),
                    "prompt_tokens_s": float(match["prompt"]),
                    "generation_tokens_s": float(match["generation"]),
                    "running": int(match["running"]),
                    "waiting": int(match["waiting"]),
                    "kv_usage_percent": float(match["kv"]),
                    "prefix_hit_percent": float(prefix[1]) if prefix else None,
                }
            )
    return records


def concurrency_curve(records: list[dict]) -> tuple[list[float], list[int]]:
    events = defaultdict(int)
    for row in records:
        if row["success"] is True and row["start_s"] is not None and row["e2el_s"] is not None:
            events[row["start_s"]] += 1
            events[row["start_s"] + row["e2el_s"]] -= 1
    if not events:
        return [], []
    origin = min(events)
    times, counts = [0.0], [0]
    active = 0
    for timestamp, delta in sorted(events.items()):
        active += delta
        times.append(timestamp - origin)
        counts.append(active)
    return times, counts


def save_figure(plt, figure, output: Path, name: str, formats: list[str]) -> list[str]:
    figure.tight_layout()
    paths = []
    for suffix in formats:
        path = output / f"{name}.{suffix}"
        figure.savefig(path, dpi=180, bbox_inches="tight")
        paths.append(str(path))
    plt.close(figure)
    return paths


def no_data(axis, text="Requires per-request data saved with --save-detailed"):
    axis.text(0.5, 0.5, text, ha="center", va="center", wrap=True, transform=axis.transAxes)
    axis.set_xticks([])
    axis.set_yticks([])


def plot_run(plt, run: Run, output: Path, formats: list[str], max_timeline: int) -> list[str]:
    paths = []
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    figure.suptitle(run.label + " — latency statistics")
    for axis, (metric, title) in zip(axes.flat, METRICS, strict=True):
        stats = [(name, run.statistic_ms(metric, name)) for name in ("mean", "p50", "p95", "p99")]
        stats = [(name, value) for name, value in stats if value is not None]
        if stats:
            axis.bar(
                [name for name, _ in stats],
                [value for _, value in stats],
                color=["#709fb0", "#527a9b", "#c77832", "#b54b4b"][: len(stats)],
            )
            axis.set_ylabel("Milliseconds")
            axis.grid(axis="y", alpha=0.2)
        else:
            no_data(axis, "No saved statistics for this metric")
        axis.set_title(title)
    paths += save_figure(plt, figure, output, "latency_percentiles", formats)

    if not any(run.samples(metric) for metric, _ in METRICS):
        return paths
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    figure.suptitle(run.label + " — empirical latency CDFs (successful requests)")
    for axis, (metric, title) in zip(axes.flat, METRICS, strict=True):
        samples = run.samples(metric)
        if samples:
            scale = 1 if metric == "e2el" else 1000
            values = sorted(value * scale for value in samples)
            axis.step(
                [values[0], *values],
                [0, *[(i + 1) / len(values) for i in range(len(values))]],
                where="post",
                color="#347b98",
            )
            p95 = percentile(values, 0.95)
            axis.axvline(p95, linestyle="--", color="#c77832", label=f"p95 = {p95:.3g}")
            axis.set_xlabel("Seconds" if metric == "e2el" else "Milliseconds")
            axis.set_ylabel("Cumulative fraction")
            axis.set_ylim(0, 1.02)
            axis.grid(alpha=0.2)
            axis.legend()
        else:
            no_data(axis)
        axis.set_title(title)
    paths += save_figure(plt, figure, output, "latency_cdfs", formats)

    successful = [row for row in run.requests if row["success"] is True]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    figure.suptitle(run.label + " — request lengths and latency")
    for axis, field, title in (
        (axes[0, 0], "input_tokens", "Prompt lengths"),
        (axes[0, 1], "output_tokens", "Generated output lengths"),
    ):
        values = [r[field] for r in successful if r[field] is not None]
        if values:
            axis.hist(
                values,
                bins=min(30, max(1, int(math.sqrt(len(values))))),
                color="#527a9b",
                edgecolor="white",
            )
            axis.set_xlabel("Tokens")
            axis.set_ylabel("Requests")
            if field == "output_tokens" and run.output_cap is not None:
                stats = length_summary(run)
                axis.axvline(
                    run.output_cap,
                    linestyle="--",
                    color="#c77832",
                    label=f"Cap {run.output_cap}; hit {stats['cap_hit_fraction']:.1%}",
                )
                axis.legend()
        else:
            no_data(axis)
        axis.set_title(title)
    for axis, x, y, scale, title, ylabel in (
        (
            axes[1, 0],
            "output_tokens",
            "e2el_s",
            1,
            "Output length vs completion latency",
            "E2E latency (seconds)",
        ),
        (
            axes[1, 1],
            "input_tokens",
            "ttft_s",
            1000,
            "Prompt length vs TTFT",
            "TTFT (milliseconds)",
        ),
    ):
        rows = [r for r in successful if r[x] is not None and r[y] is not None]
        if rows:
            axis.scatter(
                [r[x] for r in rows], [r[y] * scale for r in rows], s=16, alpha=0.6, color="#347b98"
            )
            axis.set_xlabel("Output tokens" if x == "output_tokens" else "Prompt tokens")
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.2)
        else:
            no_data(axis)
        axis.set_title(title)
    paths += save_figure(plt, figure, output, "request_details", formats)

    timed = sorted(
        [
            r
            for r in successful
            if r["start_s"] is not None and r["e2el_s"] is not None and r["ttft_s"] is not None
        ],
        key=lambda r: r["start_s"],
    )
    if timed:
        figure, axes = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [3, 1]})
        origin = min(
            r["start_s"] for r in successful if r["start_s"] is not None and r["e2el_s"] is not None
        )
        selected = timed[:max_timeline]
        y = list(range(len(selected)))
        starts = [r["start_s"] - origin for r in selected]
        firsts = [r["ttft_s"] for r in selected]
        axes[0].barh(y, firsts, left=starts, color="#c77832", label="Submission to first token")
        axes[0].barh(
            y,
            [max(0, r["e2el_s"] - r["ttft_s"]) for r in selected],
            left=[start + first for start, first in zip(starts, firsts, strict=True)],
            color="#347b98",
            label="First token to response completion",
        )
        axes[0].invert_yaxis()
        axes[0].set_ylabel("Request, ordered by client start time")
        axes[0].set_title(
            f"{run.label} — first {len(selected)} of {len(timed)} successful timed requests"
        )
        axes[0].legend()
        times, counts = concurrency_curve(successful)
        axes[1].step(times, counts, where="post", color="#527a9b")
        axes[1].set_ylabel("Outstanding successful\nHTTP requests")
        for axis in axes:
            axis.set_xlabel("Seconds since first successful request submission")
            axis.grid(alpha=0.2)
        paths += save_figure(plt, figure, output, "request_timeline", formats)
    return paths


def plot_comparison(plt, runs: list[Run], output: Path, formats: list[str]) -> list[str]:
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    metrics = (
        ("request_throughput", "Completed requests / second", None),
        ("output_throughput", "Output tokens / second", None),
        ("e2el", "p95 E2E latency (seconds)", 0.001),
        ("ttft", "p95 TTFT (milliseconds)", 1),
    )
    for axis, (metric, title, scale) in zip(axes.flat, metrics, strict=True):
        values = [
            (
                run.label,
                number(run.raw.get(metric)) if scale is None else run.statistic_ms(metric, "p95"),
            )
            for run in runs
        ]
        values = [
            (label, value * (scale if scale is not None else 1))
            for label, value in values
            if value is not None
        ]
        if values:
            axis.bar(list(range(len(values))), [value for _, value in values], color="#527a9b")
            axis.set_xticks(
                list(range(len(values))), [label for label, _ in values], rotation=20, ha="right"
            )
            axis.grid(axis="y", alpha=0.2)
        else:
            no_data(axis, "Metric not saved")
        axis.set_title(title)
    figure.suptitle("Measured vLLM benchmark runs — check configurations before comparing")
    return save_figure(plt, figure, output, "run_comparison", formats)


DECODE_ARMS = {
    "stock": ("Stock FCFS", "#475569", "X"),
    "fixed-1": ("Fixed 1", "#1D4F91", "o"),
    "fixed-2": ("Fixed 2", "#1D4F91", "s"),
    "fixed-4": ("Fixed 4", "#1D4F91", "^"),
    "fixed-8": ("Fixed 8", "#1D4F91", "D"),
    "fixed-16": ("Fixed 16", "#1D4F91", "P"),
    "adaptive-conservative": ("MLP conservative", "#16806F", "v"),
    "adaptive-agreed": ("MLP agreed", "#AE4A15", "*"),
    "adaptive-aggressive": ("MLP aggressive", "#7E4F97", "h"),
    "adaptive-sjf": ("Adaptive SJF", "#BA382E", ">"),
    "adaptive-sjf-nonpreemptive": ("Adaptive SJF, no policy preemption", "#A24468", "<"),
    "eos-only": ("GPU EOS-only", "#886619", "d"),
}


def decode_tradeoff_points(runs: list[Run]) -> list[dict]:
    trials = defaultdict(dict)
    for run in runs:
        arm = run.raw.get("decode_arm")
        rate = number(run.raw.get("request_rate"))
        seed = run.raw.get("replay_seed")
        if arm not in DECODE_ARMS or rate is None or rate <= 0 or seed is None:
            raise ValueError(f"{run.path}: missing decode_arm, finite request_rate or replay_seed")
        if run.raw.get("failed") != 0 or run.raw.get("completed") != run.raw.get("num_prompts"):
            raise ValueError(f"{run.path}: tradeoff requires a completed replay")
        values = (
            number(run.raw.get("output_throughput")),
            run.statistic_ms("ttft", "p95"),
            run.statistic_ms("tpot", "p95"),
        )
        if any(value is None for value in values):
            raise ValueError(f"{run.path}: missing throughput, p95 TTFT or p95 TPOT")
        if str(seed) in trials[rate, arm]:
            raise ValueError(f"{run.path}: duplicate request rate, arm and replay seed")
        trials[rate, arm][str(seed)] = values

    seeds_by_rate = {}
    points = []
    for (rate, arm), measurements in sorted(trials.items()):
        seeds = measurements.keys()
        if seeds != seeds_by_rate.setdefault(rate, seeds):
            raise ValueError(f"{rate:g} requests/s: each arm must use the same replay seeds")
        throughput, ttft, tpot = map(statistics.fmean, zip(*measurements.values(), strict=True))
        points.append({
            "offered_requests_per_s": rate,
            "arm": arm,
            "replays": len(measurements),
            "output_tokens_s": throughput,
            "p95_ttft_ms": ttft,
            "p95_tpot_ms": tpot,
        })
    return points


def fixed_frontier(points, x_field: str, *, higher_x: bool):
    controls = [row for row in points if not row["arm"].startswith("adaptive-")]
    ordered = sorted(
        controls, key=lambda row: (
            -row[x_field] if higher_x else row[x_field],
            row["p95_ttft_ms"],
        ),
    )
    result = []
    best_ttft = math.inf
    for row in ordered:
        if row["p95_ttft_ms"] < best_ttft:
            result.append(row)
            best_ttft = row["p95_ttft_ms"]
    return result


def plot_decode_tradeoff(plt, points: list[dict], output: Path, formats: list[str]) -> list[str]:
    from matplotlib.lines import Line2D

    rates = sorted({row["offered_requests_per_s"] for row in points})
    figure, axes = plt.subplots(len(rates), 2, figsize=(12.5, 3.35 * len(rates) + 1.5),
                               squeeze=False)
    panels = (
        ("output_tokens_s", "Achieved output tokens / second", True),
        ("p95_tpot_ms", "p95 time per output token (ms)", False),
    )
    for rate, row_axes in zip(rates, axes, strict=True):
        rows = [row for row in points if row["offered_requests_per_s"] == rate]
        for axis, (x_field, x_title, higher_x) in zip(row_axes, panels, strict=True):
            frontier = fixed_frontier(rows, x_field, higher_x=higher_x)
            if len(frontier) > 1:
                axis.plot(
                    [row[x_field] for row in frontier],
                    [row["p95_ttft_ms"] for row in frontier],
                    linestyle="--", color="#64748B", linewidth=1.2, zorder=1,
                )
            for row in rows:
                _, color, marker = DECODE_ARMS[row["arm"]]
                axis.scatter(
                    row[x_field], row["p95_ttft_ms"], marker=marker, color=color,
                    s=70 if marker != "*" else 117, edgecolors="white", linewidths=.45,
                    zorder=2,
                )
            axis.set_title(f"{rate:g} offered requests / second")
            axis.set_xlabel(x_title)
            axis.set_ylabel("p95 time to first token (ms)")
            axis.grid(alpha=.23)
            axis.margins(x=.11, y=.16)

    observed = {row["arm"] for row in points}
    legend = [
        Line2D([], [], marker=marker, color=color, linestyle="none", label=label)
        for arm, (label, color, marker) in DECODE_ARMS.items() if arm in observed
    ]
    legend.append(Line2D([], [], color="#64748B", linestyle="--", label="Fixed frontier"))
    figure.suptitle("Decode scheduling throughput and latency", fontsize=16, y=.98)
    figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .91),
                  ncols=4, frameon=False)
    figure.set_layout_engine("tight", rect=(0, 0, 1, 1 - 1.15 / figure.get_figheight()))
    paths = []
    for suffix in formats:
        path = output / f"decode_tradeoff.{suffix}"
        figure.savefig(path, dpi=180, bbox_inches="tight")
        paths.append(str(path))
    plt.close(figure)
    return paths


def plot_server(plt, rows: list[dict], output: Path, formats: list[str], engine: int) -> list[str]:
    figure, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    times = [row["elapsed_s"] for row in rows]
    for key, label in (
        ("prompt_tokens_s", "Prompt tokens/s"),
        ("generation_tokens_s", "Generated tokens/s"),
    ):
        axes[0].plot(times, [row[key] for row in rows], label=label)
    for key, label in (("running", "Running"), ("waiting", "Waiting")):
        axes[1].step(times, [row[key] for row in rows], where="post", label=label)
    axes[2].plot(
        times, [row["kv_usage_percent"] for row in rows], label="GPU KV-cache pool usage (%)"
    )
    if any(row["prefix_hit_percent"] is not None for row in rows):
        axes[2].plot(
            times,
            [row["prefix_hit_percent"] for row in rows],
            linestyle="--",
            label="Prefix-cache hit rate (%)",
        )
    for axis, label in zip(axes, ("Tokens / second", "Requests", "Percent"), strict=True):
        axis.set_ylabel(label)
        axis.legend()
        axis.grid(alpha=0.2)
    axes[-1].set_xlabel(
        "Seconds since first server metric sample (entire log; not benchmark-aligned)"
    )
    figure.suptitle(f"Server log metrics — engine {engine}")
    return save_figure(plt, figure, output, "server_metrics", formats)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", nargs="+", type=Path, help="one vllm bench serve JSON object per file"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--output-cap",
        type=int,
        help="known cap for older results without output_cap metadata; applies to every input file",
    )
    parser.add_argument(
        "--labels", nargs="+", help="one label per input file; defaults to filenames"
    )
    parser.add_argument(
        "--server-log",
        type=Path,
        help="optional original server.log for cache and throughput time series",
    )
    parser.add_argument("--engine", type=int, default=0)
    parser.add_argument(
        "--formats", nargs="+", choices=("png", "svg", "pdf"), default=["png", "svg"]
    )
    parser.add_argument("--max-timeline-requests", type=int, default=60)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--summary-only", action="store_true", help="write CSV without importing Matplotlib"
    )
    mode.add_argument(
        "--decode-tradeoff", action="store_true",
        help="plot throughput/TTFT and TPOT/TTFT for tagged decode step replays",
    )
    args = parser.parse_args(argv)
    if args.labels and len(args.labels) != len(args.results):
        parser.error("provide exactly one --labels value per input file")
    if args.max_timeline_requests < 1 or args.engine < 0:
        parser.error("timeline limit must be positive and engine must be nonnegative")
    try:
        runs = [
            load_run(path, args.labels[i] if args.labels else None, args.output_cap)
            for i, path in enumerate(args.results)
        ]
        result_date = str(runs[0].raw.get("date", ""))
        log_year = int(result_date[:4]) if re.fullmatch(r"\d{8}-\d{6}", result_date) else None
        server = load_server_log(args.server_log, args.engine, log_year) if args.server_log else []
        if args.server_log and not server:
            raise ValueError(
                "no matching server metric samples found; check --engine and log format"
            )
        plt = None
        if not args.summary_only:
            os.environ.setdefault("MPLCONFIGDIR", str(args.output.resolve() / ".matplotlib"))
            try:
                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
            except ImportError as exc:
                raise RuntimeError(
                    "plotting requires Matplotlib: python -m pip install matplotlib; or use --summary-only"
                ) from exc
        args.output.mkdir(parents=True, exist_ok=True)
        write_csv(args.output / "summary.csv", [summary_row(run) for run in runs])
        artifacts = []
        if args.decode_tradeoff:
            points = decode_tradeoff_points(runs)
            write_csv(args.output / "decode_tradeoff_points.csv", points)
            artifacts = plot_decode_tradeoff(plt, points, args.output, args.formats)
            print("\n".join(artifacts))
            return
        for i, run in enumerate(runs):
            directory = (
                args.output if len(runs) == 1 else args.output / f"{i + 1:02d}-{run.path.stem}"
            )
            directory.mkdir(parents=True, exist_ok=True)
            write_csv(
                directory / "requests.csv",
                [
                    {key: value for key, value in row.items() if key != "itls_s"}
                    for row in run.requests
                ],
            )
            if plt is not None:
                artifacts += plot_run(plt, run, directory, args.formats, args.max_timeline_requests)
        if plt is not None:
            artifacts += plot_comparison(plt, runs, args.output, args.formats)
            if server:
                artifacts += plot_server(plt, server, args.output, args.formats, args.engine)
        if server:
            write_csv(args.output / "server_metrics.csv", server)
        report = {
            "summary_csv": str(args.output / "summary.csv"),
            "length_statistics": [{"label": run.label, **length_summary(run)} for run in runs],
            "plots": artifacts,
            "notes": {str(run.path): run.notes for run in runs},
            "server_log_scope": "Entire log, relative to its first sample; not aligned to client benchmark timestamps"
            if server
            else None,
        }
        (args.output / "plot_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        parser.exit(2, f"plot_vllm_results: {exc}\n")


if __name__ == "__main__":
    main()
