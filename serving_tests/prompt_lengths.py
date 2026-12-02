#!/usr/bin/env python3
"""Prompt-length variation under Poisson load, with equal output lengths.

Workload: real held-out LMSYS prompts, every request generating exactly
--output-len tokens, arriving as a Poisson process.

  --prompts uniform   every prompt from one narrow band (default 48-80 tokens)
  --prompts varied    --long-frac from the long band (default >= 384 tokens),
                      the rest from the short band (default < 128 tokens)

What it shows: how vLLM handles long prompts. Their prefill chunks share
steps with running requests and delay their next token (ITL/TPOT), and they
take more KV cache. Output lengths are equal, so a length-aware scheduler sees
equal remaining work: with lease-oracle every prediction is the same, which
makes it a control for the scheduler's overhead.

Reports TTFT, TPOT, ITL and E2E per prompt class. See docs/serving-tests.md.
"""

import argparse
import random
import sys
from pathlib import Path

# Run as a file, so make `serving_tests` importable. Appended, not prepended:
# the repo root holds an untracked vllm/ clone that must not shadow vLLM.
sys.path.append(str(Path(__file__).resolve().parent.parent))
from serving_tests import common  # noqa: E402
from serving_tests.common import MAX_MODEL_LEN  # noqa: E402

EXAMPLES = """\
examples (on the GPU node, from the repo root):
  python serving_tests/prompt_lengths.py --prompts uniform --sync
  python serving_tests/prompt_lengths.py --prompts varied --sync
  python serving_tests/prompt_lengths.py --prompts varied --sync --sched lease-oracle
  python serving_tests/prompt_lengths.py --prompts varied --sync --tag stock034 --step-timing-hook
"""

COLUMNS = [
    ("TTFT p50", "ttft_p50_ms", "{:.0f}"),
    ("TTFT p99", "ttft_p99_ms", "{:.0f}"),
    ("TPOT p50", "tpot_p50_ms", "{:.1f}"),
    ("TPOT p99", "tpot_p99_ms", "{:.1f}"),
    ("ITL p99", "itl_p99_ms", "{:.0f}"),
    ("E2E p99", "e2el_p99_ms", "{:.0f}"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--prompts", choices=["uniform", "varied"], required=True)
    parser.add_argument("--output-len", type=int, default=256, help="output tokens per request")
    parser.add_argument(
        "--uniform-band",
        type=int,
        nargs=2,
        default=[48, 80],
        metavar=("MIN", "MAX"),
        help="uniform: prompt tokens, inclusive",
    )
    parser.add_argument("--short-max", type=int, default=128, help="varied: short is fewer")
    parser.add_argument("--long-min", type=int, default=384, help="varied: long is at least")
    parser.add_argument("--long-frac", type=float, default=0.2, help="varied: share of long")
    parser.add_argument("--out", type=Path, default=Path("runs/prompt-lengths"))
    common.add_poisson_args(parser, rates=[0.5, 1.0, 1.5, 2.0, 2.25, 2.5], duration=150)
    common.add_server_args(parser)
    args = parser.parse_args(argv)
    common.check_server_args(parser, args)
    if not 0 < args.long_frac < 1:
        parser.error("--long-frac must be between 0 and 1")
    if args.short_max > args.long_min:
        parser.error("--short-max must not exceed --long-min")
    return args


def workload_spec(args: argparse.Namespace) -> str:
    if args.prompts == "uniform":
        lo, hi = args.uniform_band
        return f"uniform-in{lo}-{hi}-out{args.output_len}"
    return f"varied-lt{args.short_max}-ge{args.long_min}-p{args.long_frac:g}-out{args.output_len}"


def class_of_prompt(input_tokens: int, args: argparse.Namespace) -> str | None:
    """Which class a prompt belongs to, or None if it is in neither band."""
    if args.prompts == "uniform":
        lo, hi = args.uniform_band
        return "uniform" if lo <= input_tokens <= hi else None
    if input_tokens < args.short_max:
        return "short"
    if input_tokens >= args.long_min:
        return "long"
    return None


def select_prompts(rows: list[dict], args: argparse.Namespace) -> list[dict]:
    """Seeded sample without replacement from each band, in shuffled order,
    each forced to generate --output-len tokens."""
    rows = [r for r in rows if r["input_tokens"] + args.output_len <= MAX_MODEL_LEN]
    pools: dict[str, list[dict]] = {}
    for row in rows:
        cls = class_of_prompt(row["input_tokens"], args)
        if cls is not None:
            pools.setdefault(cls, []).append(row)
    if args.prompts == "uniform":
        need = {"uniform": common.max_requests(args)}
    else:
        n = common.max_requests(args)
        n_long = round(n * args.long_frac)
        need = {"short": n - n_long, "long": n_long}
    rng = random.Random(args.seed)
    chosen = []
    for cls, n in need.items():
        picked = common.take(pools.get(cls, []), n, rng, cls)
        chosen += [dict(r, **{"class": cls, "output_tokens": args.output_len}) for r in picked]
    rng.shuffle(chosen)
    return chosen


def prompt_classifier(rows: list[dict]):
    """Class of a benchmark request by its prompt length. The client
    re-tokenizes prompts, so its count can differ by a token from the
    exporter's; take the class of the nearest selected length."""
    by_len = {r["input_tokens"]: r["class"] for r in rows}
    known = sorted(by_len)
    return lambda req: by_len[min(known, key=lambda k: abs(k - req["input_len"]))]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common.start(args)
    rows = select_prompts(common.load_dataset(args.dataset), args)
    common.poisson_sweep(
        args,
        f"prompt-lengths-{args.prompts}",
        rows,
        workload_spec(args),
        prompt_classifier(rows),
        COLUMNS,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
