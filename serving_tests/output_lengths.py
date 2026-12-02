#!/usr/bin/env python3
"""Output-length variation under Poisson load: where length-aware scheduling should win.

Workload: real held-out LMSYS prompts (at most --max-input tokens, so prompt
length stays a minor factor), arriving as a Poisson process. Each request is
forced to generate a fixed number of tokens: --long-frac of them --long-out
(default 20% x 1024), the rest --short-out (default 80% x 64). The mean is 256
tokens.

What it shows: once the batch is full, FCFS makes short requests wait behind
long ones (head-of-line blocking). The lease scheduler admits and keeps
requests with less predicted remaining work first, so short requests should
finish much sooner while long ones pay a little. Run each scheduler at the
same rates and seed, so arrivals and lengths are identical:

  --sched fcfs                                  vLLM's default
  --sched lease-oracle --oracle-accuracy 1.0    true lengths (the upper bound)
  --sched lease-oracle --oracle-accuracy 0.8    80% exact, else half or double

Forced lengths are unrelated to the prompt, so the MLP's predictions mean
little here; use lease-oracle. Gains appear only near capacity: at low rates
nothing queues and every scheduler ties.

Reports TTFT, E2E and normalized latency (E2E per output token) for short and
long requests. See docs/serving-tests.md.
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
  python serving_tests/output_lengths.py --sync
  python serving_tests/output_lengths.py --sync --sched lease-oracle
  python serving_tests/output_lengths.py --sync --sched lease-oracle --oracle-accuracy 0.8
  python serving_tests/output_lengths.py --sync --tag stock034 --step-timing-hook --port 8100
"""

COLUMNS = [
    ("TTFT p50", "ttft_p50_ms", "{:.0f}"),
    ("TTFT p99", "ttft_p99_ms", "{:.0f}"),
    ("E2E p50", "e2el_p50_ms", "{:.0f}"),
    ("E2E p99", "e2el_p99_ms", "{:.0f}"),
    ("norm p50", "norm_p50_ms", "{:.1f}"),
    ("norm p99", "norm_p99_ms", "{:.1f}"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    common.add_mix_args(parser, short=64, long=1024, frac=0.2)
    parser.add_argument("--out", type=Path, default=Path("runs/output-lengths"))
    common.add_poisson_args(parser, rates=[0.5, 1.0, 1.5, 2.0, 2.25, 2.5], duration=180)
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
        "output-lengths",
        common.mix_rows(args),
        common.mix_spec(args),
        common.output_classifier(args),
        COLUMNS,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
