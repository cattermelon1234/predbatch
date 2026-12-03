#!/usr/bin/env python3
"""Natural lengths under Poisson load: the realistic latency-vs-rate curve.

Workload: real held-out LMSYS prompts, each generating until EOS (capped at
--cap tokens), arriving as a Poisson process at each of a dense set of
rates (3 minutes of arrivals per rate, so requests per rate scale with
the rate). Output lengths therefore follow the model's real, heavy-tailed
distribution (in the 2 req/s baseline: mean about 270 tokens, median 212, p90
about 580). This is the standard serving benchmark (vLLM, FastServe,
Learning-to-Rank): plot latency against request rate, one line per
scheduler, and see where each one's latency takes off.

  --sched fcfs                 vLLM's default
  --sched lease-mlp            our scheduler with the trained MLP (the realistic case)
  --sched lease-random         control: the MLP runs, but each request gets a random
                               earlier prediction (isolates the predictor's value)
  --sched lease-oracle --oracle-from REF.json
                               our scheduler with the true lengths, taken from the
                               highest-rate fcfs run of this eval (REF.json, run with
                               --tokenizer-mode slow, which sent the most prompts);
                               --oracle-accuracy degrades them

Reports normalized latency (E2E / output tokens, vLLM's metric), TTFT, TPOT
and E2E, overall and by output length (short < 128, medium < 512, long).
See docs/serving-tests.md.
"""

import argparse
import json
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
  python serving_tests/natural_lengths.py --sync --tokenizer-mode slow
  python serving_tests/natural_lengths.py --sync --tokenizer-mode slow --sched lease-mlp
  python serving_tests/natural_lengths.py --sync --sched lease-oracle \\
      --oracle-from runs/natural-lengths/natural-lengths-r3-sync.json
  python serving_tests/natural_lengths.py --sync --tag stock034 --step-timing-hook
"""

COLUMNS = [
    ("norm mean", "norm_mean_ms", "{:.1f}"),
    ("norm p99", "norm_p99_ms", "{:.1f}"),
    ("TTFT p50", "ttft_p50_ms", "{:.0f}"),
    ("TTFT p99", "ttft_p99_ms", "{:.0f}"),
    ("TPOT p50", "tpot_p50_ms", "{:.1f}"),
    ("E2E p95", "e2el_p95_ms", "{:.0f}"),
    ("E2E p99", "e2el_p99_ms", "{:.0f}"),
]

# Output-length classes for the per-class breakdown: [lo, hi) tokens.
CLASSES = (("short", 0, 128), ("medium", 128, 512), ("long", 512, 10**9))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--cap", type=int, default=2048, help="max output tokens per request")
    parser.add_argument(
        "--oracle-from",
        type=Path,
        help="lease-oracle: bench result JSON of the highest-rate fcfs run of this "
        "eval (same dataset, seed and cap, --tokenizer-mode slow); its output lengths "
        "become the oracle's true lengths",
    )
    parser.add_argument("--out", type=Path, default=Path("runs/natural-lengths"))
    common.add_poisson_args(parser, rates=[0.5, 1.0, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0], duration=180)
    common.add_server_args(parser)
    args = parser.parse_args(argv)
    common.check_server_args(parser, args)
    if args.sched == "lease-oracle" and args.oracle_from is None:
        parser.error(
            "lease-oracle needs --oracle-from: first run this eval with --sched fcfs "
            "--tokenizer-mode slow, then pass one of its result JSONs"
        )
    return args


def workload_spec(args: argparse.Namespace) -> str:
    return f"natural-cap{args.cap}"


def select_rows(rows: list[dict], args: argparse.Namespace) -> list[dict]:
    pool = [r for r in rows if r["input_tokens"] + args.cap <= MAX_MODEL_LEN]
    return common.take(pool, common.max_requests(args), random.Random(args.seed), "prompts")


def load_rows(args: argparse.Namespace) -> list[dict]:
    """The workload's prompts: selected from --dataset, or, where the dataset is
    not available (it needs gated Hugging Face access), the identical
    selection an earlier run saved under runs/*/workloads/."""
    if args.dataset.is_file():
        return select_rows(common.load_dataset(args.dataset), args)
    needed = common.max_requests(args)
    prefix = f"{workload_spec(args)}-n"
    saved = []  # (size, path) of saved selections with this cap and seed
    for path in Path("runs").glob(f"*/workloads/{prefix}*-s{args.seed}.jsonl"):
        size = path.name[len(prefix) :].split("-s")[0]
        if size.isdigit() and int(size) >= needed:
            saved.append((int(size), path))
    if saved:
        size, path = min(saved)
        note = "same prompts" if size == needed else f"each rate sends a prefix of its {size}"
        print(f"{args.dataset} not found; using the saved selection {path} ({note})")
        return [json.loads(line) for line in path.open() if line.strip()]
    raise SystemExit(
        f"{args.dataset} not found, and no saved selection runs/*/workloads/"
        f"{prefix}<at least {needed}>-s{args.seed}.jsonl. Copy the dataset from a machine "
        "that has it, or pull the repo's saved runs."
    )


def bench_order(rows: list[dict], seed: int) -> list[dict]:
    """The order `vllm bench serve` sends a custom dataset in: it seeds
    Python's random with --seed and shuffles the rows. Results come back in
    the same order."""
    order = list(rows)
    random.Random(seed).shuffle(order)
    return order


def attach_reference_lengths(
    rows: list[dict], reference: dict, cap: int, needed: int
) -> list[dict]:
    """Give rows the output length they reached in a reference run, for the
    oracle lookup. Every rate sends a prefix of one seeded order, so the
    reference must have sent at least the `needed` first prompts of that
    order, which its per-request prompt lengths confirm (exactly, when it
    used the slow tokenizer, like the exporter that counted input_tokens).
    Rows the reference never sent get no length."""
    order = bench_order(rows, int(reference.get("seed", -1)))
    inputs, outputs = reference.get("input_lens"), reference.get("output_lens")
    if not inputs or not outputs or len(inputs) != len(outputs) or len(inputs) > len(rows):
        raise SystemExit("reference does not match this workload; use the same --dataset and --cap")
    if len(inputs) < needed:
        raise SystemExit(
            f"reference sent {len(inputs)} prompts but these rates send up to {needed}; "
            "use the fcfs run at your highest rate as the reference"
        )
    if any(reference.get("errors") or []):
        raise SystemExit("reference has failed requests; use a clean reference run")
    if reference.get("tokenizer_mode") != "slow":
        raise SystemExit("rerun the reference with --tokenizer-mode slow (the oracle keys need it)")
    order = order[: len(inputs)]
    if [r["input_tokens"] for r in order] != list(inputs):
        raise SystemExit(
            "reference sent different prompts or order; use the same --dataset, --seed and --cap"
        )
    if not all(type(n) is int and 0 < n <= cap for n in outputs):
        raise SystemExit("reference output lengths must be between 1 and --cap")
    length_of = {id(row): n for row, n in zip(order, outputs, strict=True)}
    return [
        dict(row, output_tokens=length_of[id(row)]) if id(row) in length_of else row for row in rows
    ]


def class_of(request: dict) -> str:
    n = request["output_len"]
    return next(name for name, lo, hi in CLASSES if lo <= n < hi)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common.start(args)
    rows = load_rows(args)
    if args.sched == "lease-oracle":
        reference = json.loads(args.oracle_from.read_text())
        rows = attach_reference_lengths(rows, reference, args.cap, common.max_requests(args))
    # Natural EOS: one cap for every request, no --ignore-eos.
    output_flags = ["--custom-output-len", str(args.cap)]
    common.poisson_sweep(
        args,
        "natural-lengths",
        rows,
        workload_spec(args),
        class_of,
        COLUMNS,
        output_flags=output_flags,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
