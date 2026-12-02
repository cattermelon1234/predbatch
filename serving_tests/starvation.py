#!/usr/bin/env python3
"""Starvation: a few long requests inside a sustained stream of short ones.

Workload: the same kind of output mix as output_lengths.py, skewed further:
--long-frac of requests (default 5%) generate --long-out tokens (1024), the
rest --short-out (32). Rates are set at or above capacity, so short requests
are always waiting.

What it shows: the cost of shortest-remaining-first. Nothing in the lease
scheduler ages a waiting request, so whenever a lease expires and a shorter
request is waiting, the long request is preempted (and later recomputed).
Under sustained short traffic, long requests can wait until the stream ends.
FCFS has no such problem. Expect lease runs to cut short-request latency but
raise long-request E2E (p99 and max) and preemptions; how far they rise is
the result. Long requests still get their first token early (unpredicted
requests are admitted first to get a prediction), so look at E2E, not TTFT.

  --sched fcfs
  --sched lease-oracle                       true lengths: starvation is clearest
  --sched lease-oracle --lease-iters 32      longer leases preempt less

Reports per-class TTFT, E2E (p50, p99, max) and normalized latency, and the
preemption count. See docs/serving-tests.md.
"""

import argparse
import sys
from pathlib import Path

# Run as a file, so make `serving_tests` importable. Appended, not prepended:
# the repo root holds an untracked vllm/ clone that must not shadow vLLM.
sys.path.append(str(Path(__file__).resolve().parent.parent))
from serving_tests import common  # noqa: E402

EXAMPLES = """\
examples (on the GPU node, from the repo root):
  python serving_tests/starvation.py --sync
  python serving_tests/starvation.py --sync --sched lease-oracle
  python serving_tests/starvation.py --sync --sched lease-oracle --lease-iters 32
"""

COLUMNS = [
    ("TTFT p50", "ttft_p50_ms", "{:.0f}"),
    ("E2E p50", "e2el_p50_ms", "{:.0f}"),
    ("E2E p99", "e2el_p99_ms", "{:.0f}"),
    ("E2E max", "e2el_max_ms", "{:.0f}"),
    ("norm p50", "norm_p50_ms", "{:.1f}"),
    ("norm p99", "norm_p99_ms", "{:.1f}"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    common.add_mix_args(parser, short=32, long=1024, frac=0.05)
    parser.add_argument("--out", type=Path, default=Path("runs/starvation"))
    common.add_poisson_args(parser, rates=[6.0, 8.0, 10.0], duration=60)
    common.add_server_args(parser)
    args = parser.parse_args(argv)
    common.check_server_args(parser, args)
    common.check_mix_args(parser, args)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common.start(args)
    common.poisson_sweep(
        args,
        "starvation",
        common.mix_rows(args),
        common.mix_spec(args),
        common.output_classifier(args),
        COLUMNS,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
