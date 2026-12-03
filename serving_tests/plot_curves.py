#!/usr/bin/env python3
"""Latency-vs-rate charts and goodput for the Poisson serving evaluations.

Reads every <name>.summary.json (and its <name>.json bench result) in the
given evaluation folders, groups runs into series (one per evaluation
variant and scheduler/tag), and draws the standard serving charts:

  latency_vs_rate.png        normalized latency, E2E p99, TTFT p50/p99,
                             TPOT p50, ITL p99, each against offered rate
                             (vLLM / FastServe style)
  throughput_vs_rate.png     achieved vs offered requests/s, and output
                             tokens/s: where a system stops keeping up
  latency_vs_throughput.png  median normalized latency against achieved
                             throughput (Orca style)
  slo_attainment.png         share of requests meeting both SLOs against
                             rate; goodput = highest rate meeting the target
                             (DistServe style)
  classes_vs_rate.png        TTFT p99 and E2E p50 per request class (short /
                             long ...), when the evaluation has classes

It also writes curves.csv (every plotted number, the table view of the
charts) and prints goodput per series.

  python serving_tests/plot_curves.py runs/prompt-lengths
  python serving_tests/plot_curves.py runs/natural-lengths --ttft-slo-ms 2000
  python serving_tests/plot_curves.py runs/output-lengths runs/output-lengths-fork --out figs

Needs matplotlib (installed in the serving venv).
"""

import argparse
import json
import re
import sys
from pathlib import Path

# Run as a file, so make `serving_tests` importable. Appended, not prepended:
# the repo root holds an untracked vllm/ clone that must not shadow vLLM.
sys.path.append(str(Path(__file__).resolve().parent.parent))
from serving_tests import common  # noqa: E402

# Reference categorical palette (light mode), slots in fixed order. This
# order passes the adjacent-pair colorblind checks for line charts. Slots
# 2-4 sit below 3:1 contrast on white, so every chart direct-labels its lines
# and curves.csv carries the numbers.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#9c9c9c"  # neutral gray for reference lines (y = x, SLO target)

# Stable slot preference, so a scheduler keeps its color across charts and
# folders however many series are present: baselines first, then ours.
PREFERENCE = ["fcfs", "stock", "uniform", "lease-mlp", "varied", "oracle100", "oracle80"]

LATENCY_PANELS = [
    ("norm_mean_ms", "Normalized latency, mean", "ms per output token", False),
    ("e2el_p99_ms", "End-to-end latency, p99", "ms", True),
    ("ttft_p50_ms", "TTFT, p50", "ms", True),
    ("ttft_p99_ms", "TTFT, p99", "ms", True),
    ("tpot_p50_ms", "TPOT, p50", "ms per token", False),
    ("itl_p99_ms", "Inter-token latency, p99", "ms", False),
]


def load_runs(folders: list[Path], ttft_slo: float, tpot_slo: float) -> list[dict]:
    """One dict per Poisson run: its series key, rate, summary and SLO attainment."""
    runs = []
    for folder in folders:
        for path in sorted(folder.glob("*.summary.json")):
            record = json.loads(path.read_text())
            if "rate" not in record or "summary" not in record:
                continue  # closed_batch / queue_overhead summaries have no rate
            name = path.name.removesuffix(".summary.json")
            match = re.match(rf"^{re.escape(record['eval'])}-r[0-9.]+-(.+)$", name)
            config = match.group(1) if match else record["scheduler"]
            bench = folder / f"{name}.json"
            attainment = None
            if bench.is_file():
                attainment = common.slo_attainment(
                    json.loads(bench.read_text()), ttft_slo, tpot_slo
                )
            runs.append(
                {
                    "name": name,
                    "eval": record["eval"],
                    "config": config,
                    "rate": float(record["rate"]),
                    "preemptions": record.get("preemptions"),
                    "summary": record["summary"],
                    "attainment": attainment,
                }
            )
    if not runs:
        raise SystemExit("no Poisson run summaries (*.summary.json with a rate) found")
    # Label series by what differs: the evaluation variant, the config, or both.
    evals = {r["eval"] for r in runs}
    configs = {r["config"] for r in runs}
    prefix = common_prefix(sorted(evals))
    for r in runs:
        variant = r["eval"][len(prefix) :].strip("-") or r["eval"]
        if len(evals) > 1 and len(configs) > 1:
            r["series"] = f"{variant} · {r['config']}"
        elif len(evals) > 1:
            r["series"] = variant
        else:
            r["series"] = r["config"]
    return runs


def common_prefix(names: list[str]) -> str:
    if len(names) < 2:
        return ""
    first, last = names[0], names[-1]
    i = 0
    while i < min(len(first), len(last)) and first[i] == last[i]:
        i += 1
    return first[:i]


def series_order(names: set[str]) -> list[str]:
    def key(name: str) -> tuple[int, int, str]:
        # Baselines (no lease/oracle in the name, e.g. "async") always come
        # first, so a scheduler keeps its color from one chart set to the next.
        ours = "lease" in name or "oracle" in name
        ranks = [i for i, word in enumerate(PREFERENCE) if word in name]
        return (ours, min(ranks) if ranks else len(PREFERENCE), name)

    return sorted(names, key=key)


def style_axis(ax, title: str, ylabel: str, xlabel: str, log: bool) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left", pad=8)
    ax.set_ylabel(ylabel + (" (log scale)" if log else ""), color=TEXT_2, fontsize=9)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    plain = FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 10 else f"{v:,.2g}")
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(plain)
    ax.grid(True, which="major", color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(which="both", colors=TEXT_2, labelsize=8, length=0)


def draw_series(ax, xs, ys, color, label, direct_label: bool) -> None:
    pairs = [(x, y) for x, y in zip(xs, ys, strict=True) if y is not None and y == y]
    if not pairs:
        return
    xs, ys = zip(*pairs, strict=True)
    ax.plot(xs, ys, color=color, linewidth=2, solid_joinstyle="round", solid_capstyle="round",
            label=label, zorder=3)  # fmt: skip
    ax.scatter(xs, ys, s=36, color=color, edgecolors=SURFACE, linewidths=1.5, zorder=4)
    if direct_label:
        # Placed later by place_labels, so labels at nearby line ends don't collide.
        ax.__dict__.setdefault("_end_labels", []).append((xs[-1], ys[-1], label))


def place_labels(fig) -> None:
    """Direct-label each line at its last point, nudging labels apart
    vertically (at least one text line) where line ends are close."""
    fig.canvas.draw()  # settle axis limits so data -> pixel transforms are final
    gap = 11 * fig.dpi / 72  # px between label centers
    for ax in fig.axes:
        ends = ax.__dict__.pop("_end_labels", [])
        if not ends:
            continue
        placed = sorted((ax.transData.transform((x, y))[1], x, y, label) for x, y, label in ends)
        targets = [py for py, *_ in placed]
        for i in range(1, len(targets)):  # push up until each clears the one below
            targets[i] = max(targets[i], targets[i - 1] + gap)
        shift = max(0.0, targets[-1] - ax.bbox.y1)  # keep the top label inside the axes
        for (py, x, y, label), target in zip(placed, targets, strict=True):
            dy = (target - shift - py) * 72 / fig.dpi
            ax.annotate(label, (x, y), xytext=(6, dy), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT, annotation_clip=False)  # fmt: skip


def figure(plt, rows: int, cols: int, title: str):
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 3.4 * rows + 0.6), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    fig.suptitle(title, color=TEXT, fontsize=13, x=0.01, y=0.99, ha="left", va="top")
    return fig, axes


def finish(plt, fig, axes, out: Path, name: str, legend_from) -> list[Path]:
    # Title on top, legend centered along the bottom, so they never collide.
    handles, labels = legend_from.get_legend_handles_labels()
    height = fig.get_figheight()
    bottom = 0.0
    if len(labels) >= 2:
        # As many legend columns as fit the figure width; extra entries wrap.
        longest = max(len(label) for label in labels)
        ncol = max(1, min(len(labels), int(fig.get_figwidth() / (0.6 + 0.075 * longest))))
        rows = -(-len(labels) // ncol)
        fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False,
                   fontsize=9, labelcolor=TEXT, bbox_to_anchor=(0.5, 0.0))  # fmt: skip
        bottom = (0.2 + 0.25 * rows) / height
    fig.tight_layout(rect=(0, bottom, 1, 1 - 0.3 / height))
    place_labels(fig)
    paths = []
    for ext in ("png", "svg"):
        path = out / f"{name}.{ext}"
        fig.savefig(path, dpi=160, facecolor=SURFACE)
        paths.append(path)
    plt.close(fig)
    return paths


def by_series(runs: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for r in runs:
        groups.setdefault(r["series"], []).append(r)
    return {s: sorted(groups[s], key=lambda r: r["rate"]) for s in series_order(set(groups))}


def plot_all(runs: list[dict], out: Path, args: argparse.Namespace) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = by_series(runs)
    colors = {s: SERIES_COLORS[i % len(SERIES_COLORS)] for i, s in enumerate(groups)}
    if len(groups) > len(SERIES_COLORS):
        print(f"note: {len(groups)} series; colors repeat past {len(SERIES_COLORS)}")
    # Direct labels only when they fit beside the lines; the legend and curves.csv
    # always carry identity and values.
    direct = len(groups) <= 4 and max(len(s) for s in groups) <= 12
    rate_label = "Offered load (requests/s)"
    written = []

    # 1. Latency against offered rate.
    fig, axes = figure(plt, 2, 3, "Latency vs offered load")
    for ax, (key, title, unit, log) in zip(axes.flat, LATENCY_PANELS, strict=True):
        style_axis(ax, title, unit, rate_label, log)
        for s, rs in groups.items():
            draw_series(ax, [r["rate"] for r in rs], [r["summary"]["all"].get(key) for r in rs],
                        colors[s], s, direct)  # fmt: skip
    written += finish(plt, fig, axes, out, "latency_vs_rate", axes.flat[0])

    # 2. Throughput: does the system keep up with the offered load?
    fig, axes = figure(plt, 1, 2, "Throughput vs offered load")
    ax = axes[0][0]
    style_axis(ax, "Achieved requests/s", "requests/s", rate_label, False)
    top = max(r["rate"] for r in runs)
    ax.plot([0, top], [0, top], color=REFERENCE, linewidth=1, linestyle="--", zorder=2)
    ax.annotate("achieved = offered", (0.5 * top, 0.5 * top), xytext=(10, -4),
                textcoords="offset points", ha="left", va="top", fontsize=8, color=TEXT_2)  # fmt: skip
    for s, rs in groups.items():
        draw_series(ax, [r["rate"] for r in rs], [r["summary"]["request_throughput"] for r in rs],
                    colors[s], s, direct)  # fmt: skip
    ax = axes[0][1]
    style_axis(ax, "Output tokens/s", "tokens/s", rate_label, False)
    for s, rs in groups.items():
        draw_series(ax, [r["rate"] for r in rs], [r["summary"]["output_throughput"] for r in rs],
                    colors[s], s, direct)  # fmt: skip
    written += finish(plt, fig, axes, out, "throughput_vs_rate", axes[0][0])

    # 3. Orca style: latency against achieved throughput.
    fig, axes = figure(plt, 1, 1, "Latency vs achieved throughput")
    ax = axes[0][0]
    style_axis(ax, "Normalized latency, p50", "ms per output token", "Achieved requests/s", False)
    for s, rs in groups.items():
        draw_series(ax, [r["summary"]["request_throughput"] for r in rs],
                    [r["summary"]["all"].get("norm_p50_ms") for r in rs], colors[s], s, direct)  # fmt: skip
    written += finish(plt, fig, axes, out, "latency_vs_throughput", ax)

    # 4. SLO attainment and goodput.
    if any(r["attainment"] is not None for r in runs):
        fig, axes = figure(plt, 1, 1, "SLO attainment vs offered load")
        ax = axes[0][0]
        title = f"Requests with TTFT ≤ {args.ttft_slo_ms:g} ms and TPOT ≤ {args.tpot_slo_ms:g} ms"
        style_axis(ax, title, "share of requests", rate_label, False)
        ax.set_ylim(0, 1.05)
        ax.axhline(args.target, color=REFERENCE, linewidth=1, linestyle="--", zorder=2)
        ax.annotate(f"{args.target:.0%} target", (0, args.target), xytext=(2, 4),
                    textcoords="offset points", fontsize=8, color=TEXT_2,
                    xycoords=("axes fraction", "data"))  # fmt: skip
        for s, rs in groups.items():
            draw_series(ax, [r["rate"] for r in rs], [r["attainment"] for r in rs], colors[s], s,
                        direct)  # fmt: skip
        written += finish(plt, fig, axes, out, "slo_attainment", ax)

    # 5. Per-class latency, when runs split requests into classes.
    classes = sorted(
        {k for r in runs for k, v in r["summary"].items() if isinstance(v, dict) and k != "all"}
        - {"uniform"}
    )
    if classes:
        fig, axes = figure(plt, 2, len(classes), "Latency by request class")
        for col, cls in enumerate(classes):
            for row, (key, title, log) in enumerate(
                (("ttft_p99_ms", "TTFT p99", True), ("e2el_p50_ms", "E2E p50", True))
            ):
                ax = axes[row][col]
                style_axis(ax, f"{cls}: {title}", "ms", rate_label, log)
                for s, rs in groups.items():
                    have = [r for r in rs if cls in r["summary"]]
                    draw_series(ax, [r["rate"] for r in have],
                                [r["summary"][cls].get(key) for r in have], colors[s], s, direct)  # fmt: skip
        written += finish(plt, fig, axes, out, "classes_vs_rate", axes[0][0])
    return written


CSV_FIELDS = [
    "series",
    "rate",
    "request_throughput",
    "output_throughput",
    "norm_mean_ms",
    "norm_p50_ms",
    "e2el_p99_ms",
    "ttft_p50_ms",
    "ttft_p99_ms",
    "tpot_p50_ms",
    "itl_p99_ms",
    "slo_attainment",
    "preemptions",
    "run",
]


def write_table(runs: list[dict], out: Path) -> Path:
    rows = []
    for s, rs in by_series(runs).items():
        for r in rs:
            rows.append(
                {
                    "series": s,
                    "rate": r["rate"],
                    "request_throughput": r["summary"]["request_throughput"],
                    "output_throughput": r["summary"]["output_throughput"],
                    **r["summary"]["all"],
                    "slo_attainment": r["attainment"],
                    "preemptions": r["preemptions"],
                    "run": r["name"],
                }
            )
    return common.write_csv(out / "curves.csv", CSV_FIELDS, rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("folders", type=Path, nargs="+", help="evaluation output folders")
    parser.add_argument("--out", type=Path, help="default: <first folder>/curves")
    parser.add_argument("--ttft-slo-ms", type=float, default=1000.0)
    parser.add_argument(
        "--tpot-slo-ms", type=float, default=50.0, help="about 2x the unloaded TPOT (~23 ms)"
    )
    parser.add_argument("--target", type=float, default=0.9, help="SLO attainment for goodput")
    args = parser.parse_args(argv)

    runs = load_runs(args.folders, args.ttft_slo_ms, args.tpot_slo_ms)
    out = args.out or args.folders[0] / "curves"
    out.mkdir(parents=True, exist_ok=True)
    written = plot_all(runs, out, args)
    table = write_table(runs, out)

    print(
        f"Goodput: highest offered rate with >= {args.target:.0%} of requests meeting "
        f"TTFT <= {args.ttft_slo_ms:g} ms and TPOT <= {args.tpot_slo_ms:g} ms"
    )
    for s, rs in by_series(runs).items():
        points = [(r["rate"], r["attainment"]) for r in rs if r["attainment"] is not None]
        how, rate = common.goodput(points, args.target)
        tested = ", ".join(f"{r:g}: {a:.0%}" for r, a in points)
        shown = f"{rate:.2f} req/s ({how})" if rate is not None else how
        print(f"  {s:<32} {shown:<32} [{tested}]")
    print(f"\nwrote {len(written)} chart files and {table} to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
