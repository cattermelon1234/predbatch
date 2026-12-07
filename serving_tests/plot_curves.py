#!/usr/bin/env python3
"""Latency-vs-rate charts and goodput for the Poisson serving evaluations.

Reads every <name>.summary.json (and its <name>.json bench result) in the
given evaluation folders, groups runs into series (one per evaluation
variant and scheduler/tag), and draws the standard serving charts:

  latency_vs_rate.png        normalized latency, E2E p50/p95/p99, TTFT p50/p99,
                             TPOT p50, ITL p99, each against offered rate
                             (vLLM / FastServe style)
  e2e_vs_rate.png            E2E p50/p95/p99 in seconds against offered rate
  ttft_vs_rate.png           TTFT p50/p95/p99 in seconds against offered rate
  tpot_vs_rate.png           TPOT p50/p95/p99 in ms against offered rate
  throughput_vs_rate.png     achieved vs offered requests/s, and output
                             tokens/s: where a system stops keeping up
  latency_vs_throughput.png  median normalized latency against achieved
                             throughput (Orca style), each line ending at
                             its highest achieved throughput
  slo_attainment.png         share of requests meeting both SLOs against
                             rate; goodput = highest rate meeting the target
                             (DistServe style)
  classes_vs_rate.png        TTFT p99 and E2E p50 per request class (short /
                             long ...), when the evaluation has classes
  cdf_r<rate>.png            per-request CDFs of TTFT and E2E latency at one
                             rate, with an inset on the slowest 10%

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

# Paper style, after the team's CDF figure: the FCFS baseline is gray (sync)
# and blue (async), ours is red. Sync runs are dashed and async solid, so the
# mode never rests on color alone. Other policies take their own colors.
SURFACE = "#ffffff"
TEXT = "#222222"
TEXT_2 = "#555555"
AXIS = "#444444"
GRID = "#e6e6e6"
REFERENCE = "#9c9c9c"  # neutral gray for reference lines (y = x, SLO target)
POLICY_COLORS = {
    ("fcfs", "sync"): "#9a9a9a",
    ("fcfs", "async"): "#2c7bb6",
    ("lease-mlp", None): "#d7301f",
    ("lease-random", None): "#7b3294",
    ("oracle", None): "#1a9850",
}
FALLBACK_COLORS = ["#e66101", "#8c510a", "#01665e", "#c51b7d", "#4d4d4d"]
POLICY_LABELS = {
    "fcfs": "vLLM FCFS",
    "lease-mlp": "Ours: lease + MLP",
    "lease-random": "Lease + random predictions",
    "oracle": "Lease + oracle",
}
VARIANT_MARKERS = ["o", "s", "^", "D", "v"]

# Baselines first, then ours, in a stable order across charts and folders.
PREFERENCE = [
    "fcfs",
    "stock",
    "uniform",
    "lease-mlp",
    "varied",
    "lease-random",
    "oracle100",
    "oracle80",
]

LATENCY_PANELS = [
    ("norm_mean_ms", "Normalized latency, mean", "ms per output token", False),
    ("e2el_p50_ms", "End-to-end latency, p50", "ms", True),
    ("e2el_p95_ms", "End-to-end latency, p95", "ms", True),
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
            requests = None
            if bench.is_file():
                result = json.loads(bench.read_text())
                attainment = common.slo_attainment(result, ttft_slo, tpot_slo)
                # Recompute from the per-request data, so runs summarized
                # before a statistic existed (e.g. p95) still have it.
                requests, _ = common.request_records(result)
                record["summary"]["all"].update(common.latency_stats(requests))
            runs.append(
                {
                    "name": name,
                    "eval": record["eval"],
                    "config": config,
                    "rate": float(record["rate"]),
                    "preemptions": record.get("preemptions"),
                    "summary": record["summary"],
                    "attainment": attainment,
                    "requests": requests,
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


CONFIG = re.compile(r"^(sync|async)(?:-lease-(mlp|random|oracle\d+))?(?:-k(\d+))?(?:-.*)?$")


def series_styles(names: list[str]) -> dict[str, dict]:
    """Label, color, line style and marker per series. Color follows the
    policy (and, for the FCFS baseline, the mode), dashes mark sync, and
    markers tell evaluation variants apart (e.g. uniform vs varied prompts)."""
    variants = sorted({n.split(" · ")[0] for n in names if " · " in n})
    styles, used, spare = {}, set(), iter(FALLBACK_COLORS)
    for name in names:
        variant, _, config = name.rpartition(" · ")
        match = CONFIG.match(config)
        if match:
            mode, lease, k = match.groups()
            policy = (
                "fcfs"
                if lease is None
                else "oracle"
                if lease.startswith("oracle")
                else f"lease-{lease}"
            )
            color = POLICY_COLORS.get((policy, mode)) or POLICY_COLORS.get((policy, None))
            label = POLICY_LABELS[policy]
            if policy == "oracle":
                label += f" {lease.removeprefix('oracle')}%"
            label += f" ({mode}{f', K={k}' if k else ''})"
            dashed = mode == "sync"
        else:
            color, label, dashed = None, config, False
        if variant:
            label = f"{variant}: {label}"
        marker = VARIANT_MARKERS[variants.index(variant) % len(VARIANT_MARKERS)] if variant else "o"
        if color is None or (color, dashed, marker) in used:
            color = next(spare, "#4d4d4d")
        used.add((color, dashed, marker))
        styles[name] = {
            "label": label,
            "color": color,
            "ls": "--" if dashed else "-",
            "marker": marker,
        }
    labels = [st["label"] for st in styles.values()]
    for name, st in styles.items():
        if labels.count(st["label"]) > 1:  # e.g. two tags of the same config
            st["label"] = name
    return styles


def apply_theme(plt) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "axes.unicode_minus": False,
        }
    )


def style_axis(ax, title: str, ylabel: str, xlabel: str, log: bool) -> None:
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ax.set_facecolor(SURFACE)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10, pad=6)
    ax.set_ylabel(ylabel + (" (log scale)" if log else ""), color=TEXT, fontsize=9)
    ax.set_xlabel(xlabel, color=TEXT, fontsize=9)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 10 else f"{v:,.2g}")
        )
    ax.grid(True, which="major", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(AXIS)
        spine.set_linewidth(0.8)
    ax.tick_params(which="both", colors=AXIS, labelcolor=TEXT, labelsize=8, length=3, width=0.7)


def draw_series(ax, xs, ys, style: dict) -> None:
    pairs = [(x, y) for x, y in zip(xs, ys, strict=True) if y is not None and y == y]
    if not pairs:
        return
    xs, ys = zip(*pairs, strict=True)
    ax.plot(xs, ys, color=style["color"], linestyle=style["ls"], linewidth=1.6,
            marker=style["marker"], markersize=4, label=style["label"], zorder=3)  # fmt: skip


def figure(plt, rows: int, cols: int, width: float = 4.6, height: float = 3.2):
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, height * rows + 0.5), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    return fig, axes


def finish(plt, fig, axes, out: Path, name: str, legend_from) -> list[Path]:
    # Legend centered above the panels, as in a paper figure.
    handles, labels = legend_from.get_legend_handles_labels()
    height = fig.get_figheight()
    top = 0.05
    if len(labels) >= 2:
        # As many legend columns as fit the figure width; extra entries wrap.
        longest = max(len(label) for label in labels)
        ncol = max(1, min(len(labels), int(fig.get_figwidth() / (0.55 + 0.062 * longest))))
        rows = -(-len(labels) // ncol)
        fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False, fontsize=9,
                   labelcolor=TEXT, bbox_to_anchor=(0.5, 1.0), handlelength=2.6)  # fmt: skip
        top = (0.15 + 0.25 * rows) / height
    fig.tight_layout(rect=(0, 0, 1, 1 - top))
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


def ecdf(values: list[float]) -> tuple[list[float], list[float]]:
    xs = sorted(values)
    return xs, [(i + 1) / len(xs) for i in range(len(xs))]


def plot_cdfs(plt, runs: list[dict], styles: dict, out: Path, rates) -> list[Path]:
    """Per offered rate: CDFs of TTFT (log scale) and E2E latency across
    requests, with an inset on the slowest 10% of E2E."""
    order = list(styles)
    by_rate: dict[float, list[dict]] = {}
    for r in runs:
        if r["requests"]:
            by_rate.setdefault(r["rate"], []).append(r)
    written = []
    for rate, rs in sorted(by_rate.items()):
        if (rates and rate not in rates) or len({r["series"] for r in rs}) < 2:
            continue
        rs.sort(key=lambda r: order.index(r["series"]))
        fig, axes = figure(plt, 1, 2, width=4.6, height=3.0)
        ttft_ax, e2e_ax = axes[0]
        style_axis(ttft_ax, "", "Fraction of requests", "Time to first token (s, log scale)", False)
        style_axis(e2e_ax, "", "Fraction of requests", "End-to-end latency (s)", False)
        ttft_ax.set_xscale("log")
        inset = e2e_ax.inset_axes((0.42, 0.1, 0.53, 0.52))
        style_axis(inset, "", "", "", False)
        inset.tick_params(labelsize=7)
        tails, ends = [], []
        for r in rs:
            st = styles[r["series"]]
            line = {"color": st["color"], "linestyle": st["ls"], "drawstyle": "steps-post"}
            ttft = [q["ttft"] for q in r["requests"]]
            e2e = [q["latency"] for q in r["requests"]]
            ttft_ax.plot(*ecdf(ttft), linewidth=1.6, label=st["label"], **line)
            e2e_ax.plot(*ecdf(e2e), linewidth=1.6, **line)
            inset.plot(*ecdf(e2e), linewidth=1.2, **line)
            tails.append(common.percentile(e2e, 0.9))
            ends.append(max(e2e))
        for ax in (ttft_ax, e2e_ax):
            ax.set_ylim(0, 1.0)
        e2e_ax.set_xlim(left=0)
        inset.set_ylim(0.9, 1.0)
        inset.set_xlim(min(tails) * 0.95, max(ends) * 1.03)
        inset.set_title("Top 10%", fontsize=7, color=TEXT, pad=2)
        written += finish(plt, fig, axes, out, f"cdf_r{rate:g}", ttft_ax)
    return written


def plot_all(runs: list[dict], out: Path, args: argparse.Namespace) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_theme(plt)
    groups = by_series(runs)
    styles = series_styles(list(groups))
    rate_label = "Offered load (requests/s)"
    written = []

    # 1. Latency against offered rate.
    fig, axes = figure(plt, 2, 4)
    for ax, (key, title, unit, log) in zip(axes.flat, LATENCY_PANELS, strict=True):
        style_axis(ax, title, unit, rate_label, log)
        for s, rs in groups.items():
            draw_series(ax, [r["rate"] for r in rs], [r["summary"]["all"].get(key) for r in rs],
                        styles[s])  # fmt: skip
    written += finish(plt, fig, axes, out, "latency_vs_rate", axes.flat[0])

    # 1b. E2E, TTFT and TPOT alone, p50/p95/p99 each.
    single_metrics = (
        ("e2el", "End-to-end latency", "e2e", "s", 1000, True),
        ("ttft", "TTFT", "ttft", "s", 1000, True),
        ("tpot", "TPOT", "tpot", "ms per output token", 1, False),
    )
    for metric, title, name, unit, divisor, log in single_metrics:
        fig, axes = figure(plt, 1, 3)
        for ax, q in zip(axes.flat, (50, 95, 99), strict=True):
            style_axis(ax, f"{title}, p{q}", unit, rate_label, log)
            for s, rs in groups.items():
                values = [r["summary"]["all"].get(f"{metric}_p{q}_ms") for r in rs]
                scaled = [v / divisor if v is not None else None for v in values]
                draw_series(ax, [r["rate"] for r in rs], scaled, styles[s])
        written += finish(plt, fig, axes, out, f"{name}_vs_rate", axes.flat[0])

    # 2. Throughput: does the system keep up with the offered load?
    fig, axes = figure(plt, 1, 2)
    ax = axes[0][0]
    style_axis(ax, "Achieved requests/s", "requests/s", rate_label, False)
    top = max(r["rate"] for r in runs)
    ax.plot([0, top], [0, top], color=REFERENCE, linewidth=1, linestyle=":", zorder=2)
    ax.annotate("achieved = offered", (0.5 * top, 0.5 * top), xytext=(10, -4),
                textcoords="offset points", ha="left", va="top", fontsize=8, color=TEXT_2)  # fmt: skip
    for s, rs in groups.items():
        draw_series(ax, [r["rate"] for r in rs], [r["summary"]["request_throughput"] for r in rs],
                    styles[s])  # fmt: skip
    ax = axes[0][1]
    style_axis(ax, "Output tokens/s", "tokens/s", rate_label, False)
    for s, rs in groups.items():
        draw_series(ax, [r["rate"] for r in rs], [r["summary"]["output_throughput"] for r in rs],
                    styles[s])  # fmt: skip
    written += finish(plt, fig, axes, out, "throughput_vs_rate", axes[0][0])

    # 3. Orca style: latency against achieved throughput.
    fig, axes = figure(plt, 1, 1, width=5.6)
    ax = axes[0][0]
    style_axis(
        ax, "", "Normalized latency, p50 (ms per output token)", "Achieved requests/s", False
    )
    for s, rs in groups.items():
        # Stop at the highest achieved throughput: past saturation, higher
        # offered rates only add noise to it and would draw the line backwards.
        achieved = [r["summary"]["request_throughput"] for r in rs]
        rs = rs[: achieved.index(max(achieved)) + 1]
        draw_series(ax, [r["summary"]["request_throughput"] for r in rs],
                    [r["summary"]["all"].get("norm_p50_ms") for r in rs], styles[s])  # fmt: skip
    # A fixed window shows the slope as latency rises; overloaded points run off the top.
    ax.set_ylim(*args.throughput_ylim)
    written += finish(plt, fig, axes, out, "latency_vs_throughput", ax)

    # 4. SLO attainment and goodput.
    if any(r["attainment"] is not None for r in runs):
        fig, axes = figure(plt, 1, 1, width=5.6)
        ax = axes[0][0]
        ylabel = f"Requests with TTFT ≤ {args.ttft_slo_ms:g} ms, TPOT ≤ {args.tpot_slo_ms:g} ms"
        style_axis(ax, "", ylabel, rate_label, False)
        ax.set_ylim(0, 1.05)
        ax.axhline(args.target, color=REFERENCE, linewidth=1, linestyle=":", zorder=2)
        ax.annotate(f"{args.target:.0%} target", (0, args.target), xytext=(2, 4),
                    textcoords="offset points", fontsize=8, color=TEXT_2,
                    xycoords=("axes fraction", "data"))  # fmt: skip
        for s, rs in groups.items():
            draw_series(ax, [r["rate"] for r in rs], [r["attainment"] for r in rs], styles[s])
        written += finish(plt, fig, axes, out, "slo_attainment", ax)

    # 5. Per-class latency, when runs split requests into classes.
    classes = sorted(
        {k for r in runs for k, v in r["summary"].items() if isinstance(v, dict) and k != "all"}
        - {"uniform"}
    )
    if classes:
        fig, axes = figure(plt, 2, len(classes))
        for col, cls in enumerate(classes):
            for row, (key, title, log) in enumerate(
                (("ttft_p99_ms", "TTFT p99", True), ("e2el_p50_ms", "E2E p50", True))
            ):
                ax = axes[row][col]
                style_axis(ax, f"{cls}: {title}", "ms", rate_label, log)
                for s, rs in groups.items():
                    have = [r for r in rs if cls in r["summary"]]
                    draw_series(ax, [r["rate"] for r in have],
                                [r["summary"][cls].get(key) for r in have], styles[s])  # fmt: skip
        written += finish(plt, fig, axes, out, "classes_vs_rate", axes[0][0])

    # 6. Per-request CDFs at each rate.
    written += plot_cdfs(plt, runs, styles, out, args.cdf_rates)
    return written


CSV_FIELDS = [
    "series",
    "rate",
    "request_throughput",
    "output_throughput",
    "norm_mean_ms",
    "norm_p50_ms",
    "e2el_p50_ms",
    "e2el_p95_ms",
    "e2el_p99_ms",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "tpot_p50_ms",
    "tpot_p95_ms",
    "tpot_p99_ms",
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
    parser.add_argument(
        "--max-rate", type=float, help="leave out runs above this offered rate (req/s)"
    )
    parser.add_argument(
        "--cdf-rates", type=float, nargs="+", help="rates to draw CDFs for (default: every rate)"
    )
    parser.add_argument(
        "--throughput-ylim",
        type=float,
        nargs=2,
        default=[20.0, 80.0],
        metavar=("LO", "HI"),
        help="y range of latency_vs_throughput, in ms per output token (default: 20 80)",
    )
    args = parser.parse_args(argv)

    runs = load_runs(args.folders, args.ttft_slo_ms, args.tpot_slo_ms)
    if args.max_rate is not None:
        runs = [r for r in runs if r["rate"] <= args.max_rate]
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
