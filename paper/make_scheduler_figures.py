"""Paper figures: latency CDFs and latency by reply length (seeds 42-44, 200 prompts each)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = Path("runs/final-compare-n200")
OUT = Path("paper/figures")
SEEDS = (42, 43, 44)
ARMS = (
    ("Stock vLLM (sync)", "fcfs-sync", "#9e9e9e", "--"),
    ("Stock vLLM (async)", "fcfs-async", "#1f77b4", "-"),
    ("Ours: lease + 80% cutoff (async)", "lease-mlp-cutoff-async", "#d62728", "-"),
)
BUCKETS = ((0, 100, "<100"), (100, 300, "100–300"), (300, 1000, "300–1000"), (1000, 10**9, "≥1000"))

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})


def load(name):
    runs = [json.loads((RUNS / f"seed{s}" / f"{name}.json").read_text()) for s in SEEDS]
    return runs, {
        key: np.concatenate([np.asarray(r[key], float) for r in runs])
        for key in ("ttfts", "latencies", "output_lens")
    }


data = {name: load(name) for _, name, _, _ in ARMS}

# Figure 2: CDFs of TTFT and end-to-end latency.
fig, (ax_ttft, ax_e2e) = plt.subplots(1, 2, figsize=(7, 2.4), constrained_layout=True)
for label, name, color, ls in ARMS:
    pooled = data[name][1]
    for ax, key in ((ax_ttft, "ttfts"), (ax_e2e, "latencies")):
        x = np.sort(pooled[key])
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=color, ls=ls, lw=1.3, label=label)
ax_ttft.set_xscale("log")
ax_ttft.set_xlabel("Time to first token (s, log scale)")
ax_e2e.set_xlabel("End-to-end latency (s)")
for ax in (ax_ttft, ax_e2e):
    ax.set_ylabel("Fraction of requests")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.25, lw=0.5)
# Inset: the top 10% of end-to-end latency, where the curves cross.
inset = ax_e2e.inset_axes([0.5, 0.12, 0.45, 0.45])
for label, name, color, ls in ARMS:
    x = np.sort(data[name][1]["latencies"])
    inset.plot(x, np.arange(1, len(x) + 1) / len(x), color=color, ls=ls, lw=1.1)
inset.set_ylim(0.9, 1.0)
inset.set_xlim(15, None)
inset.tick_params(labelsize=6)
inset.set_title("Top 10%", fontsize=6.5, pad=2)
inset.grid(alpha=0.25, lw=0.5)
handles, labels = ax_ttft.get_legend_handles_labels()
fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
fig.savefig(OUT / "scheduler-latency-cdf.pdf")
fig.savefig(OUT / "scheduler-latency-cdf.png", dpi=300)

# Figure 3: mean end-to-end latency by reply length; error bars span per-seed means.
fig, ax = plt.subplots(figsize=(3.4, 2.4), constrained_layout=True)
width = 0.26
positions = np.arange(len(BUCKETS))
for i, (label, name, color, _) in enumerate(ARMS):
    runs, _ = data[name]
    means, lows, highs, counts = [], [], [], []
    for lo, hi, _ in BUCKETS:
        per_seed, pooled = [], []
        for r in runs:
            out = np.asarray(r["output_lens"])
            lat = np.asarray(r["latencies"])
            sel = lat[(out >= lo) & (out < hi)]
            pooled.extend(sel)
            if len(sel):
                per_seed.append(sel.mean())
        means.append(np.mean(pooled))
        lows.append(np.mean(pooled) - min(per_seed))
        highs.append(max(per_seed) - np.mean(pooled))
        counts.append(len(pooled))
    ax.bar(positions + (i - 1) * width, means, width, color=color, label=label,
           yerr=[lows, highs], capsize=1.5, error_kw={"lw": 0.6},
           hatch="//" if name == "fcfs-sync" else None, edgecolor="white", lw=0.3)
    if name == "fcfs-async":
        bucket_counts = counts
ax.set_xticks(positions, [f"{b[2]}\n(n={c})" for b, c in zip(BUCKETS, bucket_counts)])
ax.set_xlabel("Reply length (output tokens)")
ax.set_ylabel("Mean end-to-end latency (s)")
ax.grid(axis="y", alpha=0.25, lw=0.5)
ax.legend(frameon=False, fontsize=6.5, loc="upper left")
fig.savefig(OUT / "scheduler-latency-by-length.pdf")
fig.savefig(OUT / "scheduler-latency-by-length.png", dpi=300)

# Numbers for the caption/text.
for label, name, _, _ in ARMS:
    p = data[name][1]
    print(f"{label:34} TTFT p50={np.median(p['ttfts']):.2f}s p99={np.percentile(p['ttfts'],99):.1f}s | "
          f"E2E p50={np.median(p['latencies']):.1f}s p90={np.percentile(p['latencies'],90):.1f}s "
          f"p99={np.percentile(p['latencies'],99):.1f}s")
    out, lat = p["output_lens"], p["latencies"]
    print("    by length:", [f"{b[2]}: {lat[(out>=b[0])&(out<b[1])].mean():.1f}s" for b in BUCKETS])
