"""Plot serving latency and decode timing from the saved INT4 benchmark CSVs."""

import argparse
import csv
from pathlib import Path

POLICIES = {
    "stock": "Stock FCFS",
    "fixed-1": "Fixed 1",
    "fixed-2": "Fixed 2",
    "fixed-4": "Fixed 4",
    "fixed-8": "Fixed 8",
    "fixed-16": "Fixed 16",
    "adaptive-minimum": "MLP minimum",
    "adaptive-p10": "MLP p10",
    "adaptive-oracle-minimum": "Oracle minimum",
}


def read_csv(path, key):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {row[key]: row for row in rows}
    if len(rows) != len(POLICIES) or indexed.keys() != POLICIES.keys():
        raise ValueError(f"{path} must contain one row per INT4 policy")
    return indexed


def plot_serving(plt, rows, output):
    figure, axes = plt.subplots(1, 2, figsize=(11.7, 4.05), sharex=True)
    figure.subplots_adjust(left=0.105, right=0.972, top=0.852, bottom=0.275, wspace=0.29)
    fixed = [arm for arm in POLICIES if arm.startswith("fixed-")]
    adaptive = {
        "adaptive-minimum": "#b6512a",
        "adaptive-p10": "#148273",
        "adaptive-oracle-minimum": "#7652a1",
    }
    stock = rows["stock"]
    blue = "#245e9a"
    throughput = [float(rows[arm]["output_tokens_per_s"]) for arm in fixed]
    for axis, metric, label, scale, offsets in zip(
        axes,
        ("p95_ttft_ms", "p95_tpot_ms"),
        ("p95 time to first token (s)", "p95 time per output token (ms)"),
        (1000, 1),
        (((0, -13), (0, -13), (0, -13), (-6, -14), (9, 10)),
         ((0, -13), (0, -13), (0, -13), (-6, 12), (9, -11))),
        strict=True,
    ):
        stock_x = float(stock["output_tokens_per_s"])
        stock_y = float(stock[metric]) / scale
        axis.axvline(stock_x, color="#a7b5c2", linewidth=1, linestyle=":")
        axis.axhline(stock_y, color="#a7b5c2", linewidth=1, linestyle=":")
        axis.scatter(stock_x, stock_y, marker="X", c="#465669", s=80, edgecolor="white",
                     linewidth=0.7, zorder=5, label="Stock FCFS")
        latency = [float(rows[arm][metric]) / scale for arm in fixed]
        axis.plot(throughput, latency, "o-", color=blue, markersize=7.1, linewidth=1.6,
                  markeredgecolor="white", markeredgewidth=0.65, zorder=3, label="Fixed step budget")
        for arm, x, y, offset in zip(fixed, throughput, latency, offsets, strict=True):
            axis.annotate(arm.removeprefix("fixed-"), (x, y), xytext=offset,
                          textcoords="offset points", ha="center", va="center", color=blue)
        for arm, color in adaptive.items():
            axis.scatter(float(rows[arm]["output_tokens_per_s"]), float(rows[arm][metric]) / scale,
                         marker="s", c=color, s=78, edgecolor="white", linewidth=0.7,
                         zorder=4, label=POLICIES[arm])
        axis.set_title(label, loc="left", weight="bold", pad=11)
        axis.set_xlabel("Achieved output tokens/s", labelpad=7)
        axis.margins(x=0.105, y=0.16)
        axis.grid(color="#e4ebf0", linewidth=0.85)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#b7c6d1")
    figure.legend(*axes[0].get_legend_handles_labels(), ncol=5, loc="lower center",
                  bbox_to_anchor=(0.535, 0.061), frameon=False, fontsize=9.4)
    figure.savefig(output, dpi=200, facecolor="white")
    plt.close(figure)


def plot_timing(plt, rows, output):
    figure, (host, gpu) = plt.subplots(1, 2, figsize=(12, 5), sharey=True,
                                      sharex=True, layout="constrained")
    positions = list(range(len(rows)))
    offsets = [0.0] * len(rows)
    for phase, label, color in (
        ("cpu_schedule", "CPU scheduler", "#3869a0"),
        ("host_dispatch", "Worker dispatch", "#409e9b"),
        ("cpu_output_update", "CPU output update", "#daa24b"),
        ("host_group_commit", "Group commit", "#8265a5"),
    ):
        values = [float(rows[arm][f"{phase}_us_per_output_token"]) for arm in POLICIES]
        host.barh(positions, values, left=offsets, label=label, color=color)
        offsets = [offset + value for offset, value in zip(offsets, values, strict=True)]
    idle = [float(rows[arm]["gpu_idle_between_launches_us_per_output_token"]) for arm in POLICIES]
    gpu.barh(positions, idle, color="#bb5b48")
    for position, arm, elapsed, gap in zip(positions, POLICIES, offsets, idle, strict=True):
        calls = rows[arm]["scheduler_calls_per_batch"]
        host.text(elapsed + 5, position, f"{calls} calls", va="center", fontsize=8)
        percent = float(rows[arm]["gpu_idle_between_launches_percent"])
        gpu.text(gap + 5, position, f"{percent:.1f}%", va="center", fontsize=8)
    host.set_yticks(positions, labels=list(POLICIES.values()))
    host.invert_yaxis()
    host.legend(fontsize=8)
    for axis, title in ((host, "Measured CPU and worker calls"), (gpu, "GPU idle between launches")):
        axis.set(title=title, xlabel="Microseconds per output token",
                 xlim=(0, max(max(offsets), max(idle)) * 1.22))
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serving", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib.pyplot as plt

    args.out.mkdir(parents=True, exist_ok=True)
    plot_serving(plt, read_csv(args.serving, "arm"), args.out / "throughput-vs-latency.png")
    plot_timing(plt, read_csv(args.timing, "policy"), args.out / "cpu-worker-vs-gpu-idle.png")


if __name__ == "__main__":
    main()
