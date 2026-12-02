#!/usr/bin/env python3
"""SLO capacity: the highest request rate a scheduler sustains under latency SLOs.

Workload: exactly the natural_lengths.py traffic (real held-out prompts,
natural EOS capped at --cap, Poisson arrivals, --duration seconds per rate),
so its number sits next to the headline latency curves. Instead of a fixed
rate grid, it bisects the offered rate between --lo and --hi until the window
is under --tolerance:

  a rate passes if at least --target (default 90%) of its requests meet
  TTFT <= --ttft-slo-ms (default 1000) and TPOT <= --tpot-slo-ms (default 50,
  about twice the unloaded decode step of ~23 ms)

The result is one number per scheduler (goodput, as in DistServe; capacity in
Sarathi-Serve), e.g. "FCFS sustains 1.9 req/s under SLO, lease-oracle 2.3".
It takes about 5-7 runs per scheduler: the top of the range first, then
bisection. Every probe is a normal run, so plot_curves.py can draw it too.

Whether a request met the SLO is computed from its saved TTFT and TPOT, so
--reuse re-scores probes already run at the same rate instead of rerunning
them: try other SLOs without new GPU time (new rates still run).

  --sched fcfs | lease-mlp | lease-oracle --oracle-from REF.json
  (REF.json: the fork fcfs natural_lengths run at a rate >= --hi, as for
  natural_lengths.py)

See docs/serving-tests.md.
"""

import argparse
import contextlib
import json
import sys
from collections.abc import Callable
from pathlib import Path

# Run as a file, so make `serving_tests` importable. Appended, not prepended:
# the repo root holds an untracked vllm/ clone that must not shadow vLLM.
sys.path.append(str(Path(__file__).resolve().parent.parent))
from serving_tests import common, natural_lengths  # noqa: E402
from serving_tests.common import mode_label  # noqa: E402

EXAMPLES = """\
examples (on the GPU node, from the repo root):
  python serving_tests/slo_capacity.py --sync --tokenizer-mode slow
  python serving_tests/slo_capacity.py --sync --tokenizer-mode slow --sched lease-mlp
  python serving_tests/slo_capacity.py --sync --sched lease-oracle \\
      --oracle-from runs/natural-lengths/natural-lengths-r3-sync.json
  python serving_tests/slo_capacity.py --sync --tokenizer-mode slow --tpot-slo-ms 115 --reuse
"""

CSV_FIELDS = [
    "scheduler",
    "tag",
    "status",
    "goodput_low",
    "goodput_high",
    "ttft_slo_ms",
    "tpot_slo_ms",
    "target",
    "probes",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    slo = parser.add_argument_group("SLO and search")
    slo.add_argument("--ttft-slo-ms", type=float, default=1000.0)
    slo.add_argument("--tpot-slo-ms", type=float, default=50.0)
    slo.add_argument("--target", type=float, default=0.9, help="share of requests meeting both")
    slo.add_argument("--lo", type=float, default=0.5, help="lowest rate searched (req/s)")
    slo.add_argument("--hi", type=float, default=3.0, help="highest rate searched (req/s)")
    slo.add_argument(
        "--tolerance", type=float, default=0.1, help="stop when the window is this narrow"
    )
    slo.add_argument(
        "--reuse", action="store_true", help="re-score existing runs at a rate instead of rerunning"
    )
    parser.add_argument("--cap", type=int, default=2048, help="max output tokens per request")
    parser.add_argument(
        "--oracle-from", type=Path, help="lease-oracle: reference run, as for natural_lengths.py"
    )
    parser.add_argument("--duration", type=float, default=180, help="seconds of arrivals per rate")
    parser.add_argument("--min-prompts", type=int, default=100)
    parser.add_argument("--burstiness", type=float, default=1.0)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=Path, default=common.DEFAULT_DATASET)
    common.add_session_args(parser)
    parser.add_argument("--out", type=Path, default=Path("runs/slo-capacity"))
    common.add_server_args(parser)
    args = parser.parse_args(argv)
    common.check_server_args(parser, args)
    if not 0 < args.lo < args.hi:
        parser.error("need 0 < --lo < --hi")
    if args.tolerance <= 0 or not 0 < args.target <= 1:
        parser.error("need --tolerance > 0 and 0 < --target <= 1")
    if args.sched == "lease-oracle" and args.oracle_from is None:
        parser.error("lease-oracle needs --oracle-from (see natural_lengths.py)")
    # The workload is sized for the highest rate probed; lower rates send prefixes.
    args.num_prompts = None
    args.rates = [args.hi]
    return args


def search(
    probe: Callable[[float], float], lo: float, hi: float, tolerance: float, target: float
) -> dict:
    """Bisect for the highest rate whose SLO attainment (probe(rate)) meets
    target, assuming attainment falls as the rate rises. Probes hi first,
    then bisects; lo is probed only if nothing above it passed."""
    tested: dict[float, float] = {}

    def passes(rate: float) -> bool:
        if rate not in tested:
            tested[rate] = probe(rate)
        return tested[rate] >= target

    def result(status: str, low: float | None, high: float | None) -> dict:
        return {
            "status": status,
            "goodput_low": low,
            "goodput_high": high,
            "tested": sorted(tested.items()),
        }

    if passes(hi):
        return result("above range", hi, None)
    passing, failing, low = None, hi, lo
    while failing - low > tolerance:
        mid = round((low + failing) / 2, 3)
        if passes(mid):
            passing = low = mid
        else:
            failing = mid
    if passing is None:
        if not passes(lo):
            return result("below range", None, lo)
        passing = lo
    return result("found", passing, failing)


def run_name(args: argparse.Namespace, rate: float) -> str:
    return f"slo-capacity-r{rate:g}-{mode_label(args)}{common.tag_suffix(args)}"


def make_probe(
    args: argparse.Namespace, rows: list[dict], workload: Path, stack: contextlib.ExitStack
):
    model_dir = common.resolve_model_dir(args)
    out = args.out
    session: list = []  # the server session, started by the first probe that needs one

    def run_rate(name: str, traffic: list[str], metadata: list[str]) -> dict:
        if not session:
            server = f"slo-capacity-search-{mode_label(args)}{common.tag_suffix(args)}"
            session.append(
                stack.enter_context(
                    common.server_session(
                        args, model_dir, args.max_num_seqs, out, server, rows, args.fresh_server
                    )
                )
            )
        return session[0](name, workload, traffic, metadata)

    def probe(rate: float) -> float:
        name = run_name(args, rate)
        bench = out / f"{name}.json"
        if args.reuse and bench.is_file():
            print(f"=== {name}: reusing saved result ===")
            result = json.loads(bench.read_text())
            summary_path = out / f"{name}.summary.json"
            preempt = (
                json.loads(summary_path.read_text())["preemptions"]
                if summary_path.is_file()
                else "?"
            )
            version = result.get("vllm_version", "?")
        else:
            n = common.requests_for(args, rate)
            traffic = ["--custom-output-len", str(args.cap), *common.count_flags(n, args.seed)]
            traffic += ["--request-rate", f"{rate:g}", "--burstiness", f"{args.burstiness:g}"]
            metadata = [
                "eval=slo-capacity",
                f"workload={natural_lengths.workload_spec(args)}",
                f"dataset={args.dataset}",
                f"num_prompts={n}",
                f"seed={args.seed}",
                f"request_rate={rate:g}",
                f"burstiness={args.burstiness:g}",
                f"max_num_seqs={args.max_num_seqs}",
            ]
            run = run_rate(name, traffic, metadata)
            result, preempt, version = run["result"], run["preemptions"], run["vllm_version"]
            common.plot(bench, out / "plots" / name)
        attainment = common.slo_attainment(result, args.ttft_slo_ms, args.tpot_slo_ms)
        record = {
            "eval": "slo-capacity",
            "rate": rate,
            "burstiness": args.burstiness,
            "scheduler": mode_label(args),
            "preemptions": preempt,
            "vllm_version": version,
            "slo": {"ttft_ms": args.ttft_slo_ms, "tpot_ms": args.tpot_slo_ms},
            "attainment": attainment,
            "summary": common.summarize_by(result, natural_lengths.class_of),
        }
        (out / f"{name}.summary.json").write_text(json.dumps(record, indent=2) + "\n")
        verdict = "pass" if attainment >= args.target else "fail"
        print(f"--> {rate:g} req/s: {attainment:.1%} of requests meet the SLO ({verdict})\n")
        return attainment

    return probe


def write_capacity_csv(out: Path) -> Path:
    rows = []
    for path in sorted(out.glob("*.capacity.json")):
        record = json.loads(path.read_text())
        rows.append(
            {
                **{
                    k: record[k]
                    for k in ("scheduler", "tag", "status", "goodput_low", "goodput_high")
                },
                "ttft_slo_ms": record["slo"]["ttft_ms"],
                "tpot_slo_ms": record["slo"]["tpot_ms"],
                "target": record["slo"]["target"],
                "probes": " ".join(f"{r:g}:{a:.0%}" for r, a in record["tested"]),
            }
        )
    return common.write_csv(out / "capacity.csv", CSV_FIELDS, rows)


def describe(found: dict, target: float) -> str:
    low, high = found["goodput_low"], found["goodput_high"]
    if found["status"] == "above range":
        return f"meets the SLO even at {low:g} req/s (raise --hi)"
    if found["status"] == "below range":
        return f"misses the SLO even at {high:g} req/s (lower --lo or relax the SLO)"
    return f"sustains {low:g} req/s, fails at {high:g} req/s ({target:.0%} target)"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common.start(args)
    rows = natural_lengths.select_rows(common.load_dataset(args.dataset), args)
    if args.sched == "lease-oracle":
        reference = json.loads(args.oracle_from.read_text())
        rows = natural_lengths.attach_reference_lengths(
            rows, reference, args.cap, common.max_requests(args)
        )
    spec = natural_lengths.workload_spec(args)
    workload = common.write_jsonl(
        args.out / "workloads" / f"{spec}-n{len(rows)}-s{args.seed}.jsonl", rows
    )

    with contextlib.ExitStack() as stack:  # stops the shared server after the search
        probe = make_probe(args, rows, workload, stack)
        found = search(probe, args.lo, args.hi, args.tolerance, args.target)
    label = f"{mode_label(args)}{common.tag_suffix(args)}"
    record = {
        "scheduler": mode_label(args),
        "tag": args.tag,
        "slo": {"ttft_ms": args.ttft_slo_ms, "tpot_ms": args.tpot_slo_ms, "target": args.target},
        **found,
    }
    slo_name = f"ttft{args.ttft_slo_ms:g}-tpot{args.tpot_slo_ms:g}-p{args.target:g}"
    path = args.out / f"slo-capacity-{label}-{slo_name}.capacity.json"
    path.write_text(json.dumps(record, indent=2) + "\n")

    print(
        f"SLO: TTFT <= {args.ttft_slo_ms:g} ms and TPOT <= {args.tpot_slo_ms:g} ms "
        f"for {args.target:.0%} of requests"
    )
    print("probes: " + ", ".join(f"{r:g} req/s {a:.0%}" for r, a in found["tested"]))
    print(f"{label}: {describe(found, args.target)}")
    print(f"\nwrote {path} and {write_capacity_csv(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
