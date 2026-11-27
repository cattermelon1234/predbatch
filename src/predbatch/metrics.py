"""Explicit window/cohort metrics and portable Markdown/CSV comparison reports."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

from predbatch.io import atomic_text, write_json, write_jsonl
from predbatch.simulator import SimulationResult


def distribution(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    ordered = sorted(values)

    def percentile(q: float) -> float:
        position = (len(ordered) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "p50": percentile(0.5),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": ordered[-1],
    }


def summarize(result: SimulationResult) -> dict:
    cfg = result.config
    start = cfg["measurement_start_s"]
    requested_end = cfg["measurement_end_s"]
    end = requested_end if requested_end is not None else result.counters["simulated_end_s"]
    if cfg["stop_at_s"] is not None:
        end = min(end, cfg["stop_at_s"])
    duration = max(0.0, end - start)
    cohort = [r for r in result.requests if start <= r["arrival_time_s"] < end]
    completed = [r for r in cohort if r["status"] == "completed"]
    window_completions = [
        r for r in result.requests if r["finish_s"] is not None and start <= r["finish_s"] < end
    ]
    # A default drain window includes the final batch at its right endpoint.
    if requested_end is None:
        window_completions = [
            r
            for r in result.requests
            if r["finish_s"] is not None and start <= r["finish_s"] <= end
        ]

    def meets_slo(row: dict) -> bool:
        return (
            row["ttft_s"] <= cfg["ttft_slo_s"]
            and (row["tpot_s"] is None or row["tpot_s"] <= cfg["tpot_slo_s"])
            and (cfg["e2e_slo_s"] is None or row["e2e_s"] <= cfg["e2e_slo_s"])
        )

    metrics = {
        name: distribution(
            [
                r[field]
                for r in (cohort if name in {"ttft_s", "queue_time_s"} else completed)
                if r[field] is not None
            ]
        )
        for name, field in (
            ("e2e_s", "e2e_s"),
            ("ttft_s", "ttft_s"),
            ("tpot_s", "tpot_s"),
            ("queue_time_s", "queue_time_s"),
        )
    }
    metrics["inter_token_s"] = distribution(
        [value for r in completed for value in r["inter_token_s"]]
    )
    buckets = {}
    for label, low, high in (
        ("1-64", 1, 65),
        ("65-256", 65, 257),
        ("257-1024", 257, 1025),
        ("1025+", 1025, float("inf")),
    ):
        rows = [r for r in cohort if low <= r["output_length"] < high]
        buckets[label] = {
            "requests": len(rows),
            "unfinished": sum(r["status"] != "completed" for r in rows),
            "e2e_s": distribution([r["e2e_s"] for r in rows if r["e2e_s"] is not None]),
        }
    return {
        "kind": "cpu_simulation",
        "timing_kind": "user_supplied_profile_interpolation"
        if result.timing["profile_path"]
        else "illustrative_analytic_model",
        "policy": cfg["policy"],
        "measurement": {
            "start_s": start,
            "end_s": end,
            "duration_s": duration,
            "latency_cohort": "arrival within configured window, including drain completions",
            "throughput_population": "completions/tokens within time window",
        },
        "requests_total": len(result.requests),
        "requests_in_arrival_cohort": len(cohort),
        "completed_in_arrival_cohort": len(completed),
        "unfinished_in_arrival_cohort": len(cohort) - len(completed),
        "unfinished_total": sum(r["status"] != "completed" for r in result.requests),
        "not_arrived_by_stop": sum(
            r["arrival_time_s"] > result.counters["simulated_end_s"] for r in result.requests
        ),
        "completed_in_window": len(window_completions),
        "requests_per_s": len(window_completions) / duration if duration else None,
        "output_tokens_per_s": result.counters["output_tokens_in_measurement_window"] / duration
        if duration
        else None,
        "slo_goodput_per_s": sum(meets_slo(r) for r in window_completions) / duration
        if duration
        else None,
        "slo_attainment_fraction": sum(meets_slo(r) for r in completed) / len(cohort)
        if cohort
        else None,
        "metrics": metrics,
        "length_buckets": buckets,
        "preemptions": sum(r["preemptions"] for r in result.requests),
        "recomputed_tokens": sum(r["recomputed_tokens"] for r in result.requests),
        "output_length_sources": sorted({r["output_length_source"] for r in result.requests}),
        "counters": result.counters,
        "config": cfg,
        "timing": result.timing,
    }


def save_run(path: str | Path, result: SimulationResult, provenance: dict) -> dict:
    path = Path(path)
    summary = summarize(result)
    summary["provenance"] = provenance
    write_json(path / "summary.json", summary)
    write_jsonl(path / "requests.jsonl", result.requests)
    return summary


def write_comparison(path: str | Path, summaries: list[dict]) -> None:
    path = Path(path)
    rows = []
    for s in summaries:
        rows.append(
            {
                "policy": s["policy"],
                "prefix_caching": s["config"]["prefix_caching"],
                "requests_per_s": s["requests_per_s"],
                "output_tokens_per_s": s["output_tokens_per_s"],
                "slo_goodput_per_s": s["slo_goodput_per_s"],
                "e2e_p95_s": s["metrics"]["e2e_s"]["p95"],
                "ttft_p95_s": s["metrics"]["ttft_s"]["p95"],
                "tpot_p95_s": s["metrics"]["tpot_s"]["p95"],
                "unfinished": s["unfinished_total"],
                "preemptions": s["preemptions"],
            }
        )
    with atomic_text(path / "comparison.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with atomic_text(path / "report.md") as stream:
        stream.write(
            "# PredBatch comparison\n\nCPU simulation; times depend on the configured execution-cost model.\n\n"
        )
        stream.write(
            "| Policy | Cache | Requests/s | Output tokens/s | Goodput/s | E2E p95 (s) | TTFT p95 (s) | Unfinished |\n"
        )
        stream.write("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for r in rows:

            def fmt(value):
                return "—" if value is None else f"{value:.4f}"

            stream.write(
                f"| {r['policy']} | {r['prefix_caching']} | {fmt(r['requests_per_s'])} | {fmt(r['output_tokens_per_s'])} | {fmt(r['slo_goodput_per_s'])} | {fmt(r['e2e_p95_s'])} | {fmt(r['ttft_p95_s'])} | {r['unfinished']} |\n"
            )
        stream.write(
            "\nSee each run's summary.json for timing assumptions, SLOs, window definitions, length buckets, cache statistics, and input hashes.\n"
        )
