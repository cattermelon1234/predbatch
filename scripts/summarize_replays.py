"""Print a compact latency/throughput table for saved `vllm bench serve` results.

Each argument is a result JSON. Percent changes are relative to the first file.
"p95 stall" is the 95th percentile, across requests, of each request's longest
gap between consecutive output tokens. It shows mid-reply pauses (for example,
from preemption) that TTFT and median TPOT hide. It needs --save-detailed results.
"""

import argparse
import json
import math
from pathlib import Path

COLUMNS = (
    ("output_throughput", "out tok/s", False),
    ("mean_ttft_ms", "mean TTFT", True),
    ("p95_ttft_ms", "p95 TTFT", True),
    ("median_tpot_ms", "p50 TPOT", True),
    ("p95_tpot_ms", "p95 TPOT", True),
    ("mean_e2el_ms", "mean E2E", True),
    ("median_e2el_ms", "p50 E2E", True),
    ("p95_e2el_ms", "p95 E2E", True),
    ("p95_stall_ms", "p95 stall", True),
)
OPTIONAL = {"p95_stall_ms"}


def p95_stall_ms(result):
    """Nearest-rank p95 of each request's largest inter-token gap, in ms."""
    gaps = [max(itl) for itl in result.get("itls") or [] if itl]
    if not gaps:
        return None
    gaps.sort()
    return 1000 * gaps[math.ceil(0.95 * len(gaps)) - 1]


def load(path):
    result = json.loads(Path(path).read_text())
    result["p95_stall_ms"] = p95_stall_ms(result)
    missing = [key for key, _, _ in COLUMNS if result.get(key) is None and key not in OPTIONAL]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    return result


def label(path):
    path = Path(path)
    return f"{path.parent.name}/{path.stem}"


def table(paths):
    results = [load(path) for path in paths]
    reference = results[0]
    names = [label(path) for path in paths]
    width = max(len("run"), *(len(name) for name in names))
    header = f"{'run':<{width}}  {'done':>7}  {'out tokens':>10}" + "".join(
        f"  {title:>17}" for _, title, _ in COLUMNS
    )
    lines = [header, "-" * len(header)]
    for name, result in zip(names, results, strict=True):
        cells = []
        for key, _, lower_is_better in COLUMNS:
            value = result[key]
            if value is None:
                cells.append(f"{'n/a':>17}")
                continue
            if result is reference or reference[key] is None:
                cells.append(f"{value:>17.1f}")
                continue
            change = 100 * (value - reference[key]) / reference[key] if reference[key] else 0
            better = change < 0 if lower_is_better else change > 0
            mark = "+" if better and abs(change) >= 1 else " "
            cells.append(f"{value:>9.1f} ({change:+5.1f}%){mark}")
        done = f"{result['completed']}/{result['completed'] + result.get('failed', 0)}"
        lines.append(
            f"{name:<{width}}  {done:>7}  {result['total_output_tokens']:>10}"
            + "".join(f"  {cell}" for cell in cells)
        )
    lines.append(
        "Times in ms. Changes are relative to the first run; '+' marks at least 1% better."
    )
    if len({result["total_output_tokens"] for result in results}) > 1:
        lines.append(
            "Output token totals differ, so runs generated different text; "
            "compare latency per token more than totals."
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    args = parser.parse_args()
    print(table(args.results))


if __name__ == "__main__":
    main()
