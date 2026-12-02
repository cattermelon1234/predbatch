#!/usr/bin/env python3
"""Poisson arrivals with fixed output length; uniform or varied prompt lengths.

Requests arrive as a Poisson process (--request-rate R, burstiness 1). Every
request generates exactly --output-len tokens (--ignore-eos), so prompt
length is the only thing that differs between the two workloads. Prompts are
real held-out LMSYS prompts from the exported dataset (the same file the
other serving tests use), selected by their `input_tokens`:

  uniform  every prompt from one narrow band (default 48-80 tokens)
  varied   --long-frac of prompts from the long band (default >= 384 tokens),
           the rest from the short band (default < 128 tokens)

Long prompts stress the engine through chunked prefill: their prefill chunks
share steps with running requests and delay their next token. They also take
more KV cache, which can force preemption. With equal output lengths, a
length-aware scheduler cannot tell requests apart by remaining work, so these
tests measure the serving system more than the scheduling policy.

Prompts are drawn without replacement: a repeated prompt would hit the prefix
cache and skip its prefill. The selection is seeded, so every scheduler and
vLLM version gets the same prompts in the same order. Each rate gets a fresh
server. Results are summarized per prompt class in OUT/<name>.summary.json
and OUT/summary.csv.

Relative paths are resolved from the repo root. See docs/poisson-load.md.
"""

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

# Run as a file, so make `serving_tests` importable. Appended, not prepended:
# the repo root holds an untracked vllm/ clone that must not shadow vLLM.
sys.path.append(str(Path(__file__).resolve().parent.parent))
from serving_tests import common  # noqa: E402
from serving_tests.common import MAX_MODEL_LEN, mode_label  # noqa: E402

EXAMPLES = """\
examples (on the GPU node, from the repo root):
  python serving_tests/poisson.py --prompts uniform --sync
  python serving_tests/poisson.py --prompts varied --sync
  python serving_tests/poisson.py --prompts varied --sync --rates 1.5 2.5
  python serving_tests/poisson.py --prompts varied --sched lease-mlp --sync
  python serving_tests/poisson.py --prompts varied --dataset data/vicuna13b-test-any-turn.jsonl
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--prompts", choices=["uniform", "varied"], required=True)
    parser.add_argument(
        "--rates",
        type=float,
        nargs="+",
        default=[1.0, 2.0, 2.5],
        help="requests/s; one fresh server per rate",
    )
    parser.add_argument("--num-prompts", type=int, default=300, help="measured requests per rate")
    parser.add_argument("--output-len", type=int, default=256, help="output tokens per request")
    parser.add_argument(
        "--uniform-band",
        type=int,
        nargs=2,
        default=[48, 80],
        metavar=("MIN", "MAX"),
        help="uniform: prompt tokens, inclusive",
    )
    parser.add_argument(
        "--short-max", type=int, default=128, help="varied: short prompts have fewer tokens"
    )
    parser.add_argument(
        "--long-min", type=int, default=384, help="varied: long prompts have at least this many"
    )
    parser.add_argument(
        "--long-frac", type=float, default=0.2, help="varied: fraction of long prompts"
    )
    # The current docs use data/vicuna13b-test-any-turn.jsonl; it has more long
    # prompts (conversation history). Pass --dataset to use it.
    parser.add_argument("--dataset", type=Path, default=Path("data/vicuna13b-test.jsonl"))
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42, help="prompt selection and arrival seed")
    parser.add_argument("--out", type=Path, default=Path("runs/poisson"))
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
        return f"uniform-in{lo}-{hi}"
    return f"varied-lt{args.short_max}-ge{args.long_min}-p{args.long_frac:g}"


def run_name(args: argparse.Namespace, rate: float) -> str:
    return f"poisson-{args.prompts}-r{rate:g}-{mode_label(args)}{common.tag_suffix(args)}"


def class_of(input_tokens: int, args: argparse.Namespace) -> str | None:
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
    """Seeded sample without replacement from each band, in shuffled order."""
    rows = [r for r in rows if r["input_tokens"] + args.output_len <= MAX_MODEL_LEN]
    pools: dict[str, list[dict]] = {}
    for row in rows:
        cls = class_of(row["input_tokens"], args)
        if cls is not None:
            pools.setdefault(cls, []).append(row)
    if args.prompts == "uniform":
        need = {"uniform": args.num_prompts}
    else:
        n_long = round(args.num_prompts * args.long_frac)
        need = {"short": args.num_prompts - n_long, "long": n_long}
    for cls, n in need.items():
        have = pools.get(cls, [])
        lengths = sorted(r["input_tokens"] for r in have)
        span = f", {lengths[0]}-{lengths[-1]} tokens" if lengths else ""
        print(f"{cls}: need {n}, dataset has {len(have)}{span}")
        if len(have) < n:
            raise SystemExit(
                f"not enough {cls} prompts without reuse; lower --num-prompts, widen the "
                "band, or use a dataset with more of them (e.g. the any-turn export)"
            )
    rng = random.Random(args.seed)
    chosen = []
    for cls, n in need.items():
        chosen += [dict(r, **{"class": cls}) for r in rng.sample(pools[cls], n)]
    rng.shuffle(chosen)
    return chosen


def bench_command(
    args: argparse.Namespace,
    rate: float,
    model_dir: Path,
    workload: Path,
    out: Path,
    name: str,
    metadata: list[str],
) -> list[str]:
    return common.bench_command(args, model_dir, workload, out, name, metadata) + [
        "--custom-output-len", str(args.output_len), "--ignore-eos",
        "--num-prompts", str(args.num_prompts), "--no-oversample", "--seed", str(args.seed),
        "--request-rate", f"{rate:g}", "--burstiness", "1",
    ]  # fmt: skip


def summarize(result: dict, classes_by_prompt_len: dict[int, str]) -> dict:
    """Overall and per-class latency from a `vllm bench serve --save-detailed`
    result.

    The client re-tokenizes prompts, so its input_lens can differ by a token
    from the exporter's counts; each request takes the class of the nearest
    selected prompt length.
    """
    known = sorted(classes_by_prompt_len)

    def nearest_class(n: int) -> str:
        return classes_by_prompt_len[min(known, key=lambda k: abs(k - n))]

    requests, failed = common.request_records(result)
    classes: dict[str, list[dict]] = {}
    for r in requests:
        classes.setdefault(nearest_class(r["input_len"]), []).append(r)
    summary = common.run_summary(result, requests, failed)
    summary |= {cls: common.latency_stats(rows) for cls, rows in sorted(classes.items())}
    return summary


CSV_FIELDS = [
    "run",
    "prompts",
    "rate",
    "scheduler",
    "preemptions",
    "class",
    "requests",
    "ttft_p50_ms",
    "ttft_p99_ms",
    "tpot_p50_ms",
    "tpot_p99_ms",
    "itl_p50_ms",
    "itl_p99_ms",
    "e2el_p50_ms",
    "e2el_p99_ms",
    "request_throughput",
    "output_throughput",
]


def csv_rows(run: str, record: dict) -> list[dict]:
    rows = []
    for cls in ("all", "uniform", "short", "long"):
        if cls in record["summary"]:
            rows.append(
                {
                    "run": run,
                    **{k: record[k] for k in ("prompts", "rate", "scheduler", "preemptions")},
                    "class": cls,
                    **record["summary"][cls],
                    "request_throughput": record["summary"]["request_throughput"],
                    "output_throughput": record["summary"]["output_throughput"],
                }
            )
    return rows


def write_summary_csv(out: Path) -> Path:
    """Rebuild OUT/summary.csv from every run's summary JSON."""
    rows = []
    for path in sorted(out.glob("*.summary.json")):
        rows += csv_rows(path.name.removesuffix(".summary.json"), json.loads(path.read_text()))
    return common.write_csv(out / "summary.csv", CSV_FIELDS, rows)


def print_table(records: dict[str, dict]) -> None:
    header = f"{'run':<44}{'class':>8}{'n':>5}{'ttft p50':>10}{'ttft p99':>10}"
    header += f"{'tpot p50':>10}{'itl p99':>9}{'e2e p99':>10}{'preempt':>9}"
    print(header + "\n" + "-" * len(header))
    for run, record in records.items():
        for row in csv_rows(run, record):
            print(
                f"{run:<44}{row['class']:>8}{row['requests']:>5}"
                f"{row['ttft_p50_ms']:>10.1f}{row['ttft_p99_ms']:>10.1f}"
                f"{row['tpot_p50_ms']:>10.2f}{row['itl_p99_ms']:>9.1f}"
                f"{row['e2el_p99_ms']:>10.0f}{record['preemptions']:>9}"
            )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(common.PROJECT_ROOT)
    common.require_fork(args)
    model_dir = common.resolve_model_dir(args)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in args.dataset.open() if line.strip()]
    chosen = select_prompts(rows, args)
    workload = out / "workloads" / f"{workload_spec(args)}-n{args.num_prompts}-s{args.seed}.jsonl"
    workload.parent.mkdir(parents=True, exist_ok=True)
    workload.write_text("".join(json.dumps(r) + "\n" for r in chosen))
    dataset_sha = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    classes_by_len = {r["input_tokens"]: r["class"] for r in chosen}

    records = {}
    for rate in args.rates:
        name = run_name(args, rate)
        version = common.record_environment(out, name)
        metadata = [
            f"workload={workload_spec(args)}",
            f"dataset={args.dataset}",
            f"dataset_sha256={dataset_sha}",
            f"request_rate={rate:g}",
            f"output_len={args.output_len}",
            f"scheduler=poisson-{mode_label(args)}",
            f"max_num_seqs={args.max_num_seqs}",
            f"vllm_version={version}",
        ]
        with common.running_server(args, model_dir, args.max_num_seqs, out, name):
            common.run_tee(
                bench_command(args, rate, model_dir, workload, out, name, metadata),
                out / f"{name}.bench.log",
            )
            preempt = common.record_preemptions(args.port, out, name, expect_zero=False)

        result = json.loads((out / f"{name}.json").read_text())
        records[name] = {
            "prompts": args.prompts,
            "workload": str(workload),
            "dataset": str(args.dataset),
            "dataset_sha256": dataset_sha,
            "rate": rate,
            "scheduler": mode_label(args),
            "preemptions": preempt,
            "vllm_version": version,
            "summary": summarize(result, classes_by_len),
        }
        (out / f"{name}.summary.json").write_text(json.dumps(records[name], indent=2) + "\n")
        common.plot(out / f"{name}.json", out / "plots" / name)

    print()
    print_table(records)
    print(f"\nwrote {write_summary_csv(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
