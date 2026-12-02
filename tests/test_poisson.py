import contextlib
import io
import unittest
from collections import Counter
from pathlib import Path

from serving_tests.poisson import (
    bench_command,
    parse_args,
    run_name,
    select_prompts,
    summarize,
)


def dataset(lengths):
    return [{"prompt": f"p{i}", "input_tokens": n} for i, n in enumerate(lengths)]


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


class PoissonTest(unittest.TestCase):
    def test_names_and_validation(self):
        args = parse_args(["--prompts", "varied", "--sync", "--sched", "lease-mlp"])
        self.assertEqual(run_name(args, 2.5), "poisson-varied-r2.5-sync-lease-mlp")
        self.assertEqual(
            run_name(parse_args(["--prompts", "uniform"]), 1.0), "poisson-uniform-r1-async"
        )
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (["--prompts", "varied", "--long-frac", "1"], ["--prompts", "x"]):
                with self.assertRaises(SystemExit):
                    parse_args(bad)

    def test_varied_selection_is_seeded_and_without_reuse(self):
        rows = dataset([60] * 50 + [200] * 20 + [900] * 15)
        args = parse_args(["--prompts", "varied", "--num-prompts", "40", "--long-frac", "0.25"])
        chosen = quiet(select_prompts, rows, args)
        self.assertEqual(Counter(r["class"] for r in chosen), {"short": 30, "long": 10})
        self.assertEqual(len({r["prompt"] for r in chosen}), 40)
        self.assertNotIn(200, {r["input_tokens"] for r in chosen})
        self.assertEqual(chosen, quiet(select_prompts, rows, args))

    def test_uniform_band_and_shortage(self):
        rows = dataset([47, 48, 80, 81] * 10)
        args = parse_args(["--prompts", "uniform", "--num-prompts", "20"])
        chosen = quiet(select_prompts, rows, args)
        self.assertEqual({r["input_tokens"] for r in chosen}, {48, 80})
        too_many = parse_args(["--prompts", "uniform", "--num-prompts", "21"])
        with self.assertRaises(SystemExit):
            quiet(select_prompts, rows, too_many)

    def test_bench_is_poisson_with_fixed_output(self):
        args = parse_args(["--prompts", "uniform"])
        cmd = bench_command(args, 2.0, Path("/m"), Path("w.jsonl"), Path("o"), "n", [])
        self.assertEqual(cmd[cmd.index("--request-rate") + 1], "2")
        self.assertEqual(cmd[cmd.index("--burstiness") + 1], "1")
        self.assertEqual(cmd[cmd.index("--custom-output-len") + 1], "256")
        self.assertIn("--ignore-eos", cmd)
        self.assertNotIn("--max-concurrency", cmd)

    def test_summary_splits_classes(self):
        result = {
            "input_lens": [61, 900, 59],  # client counts may be off by a token
            "output_lens": [3, 3, 3],
            "ttfts": [0.1, 0.5, 0.0],
            "latencies": [0.3, 0.9, 0.0],
            "itls": [[0.1, 0.1], [0.2, 0.2], []],
            "errors": ["", "", "timeout"],
            "duration": 10.0,
            "request_throughput": 0.2,
            "output_throughput": 0.6,
        }
        summary = summarize(result, {60: "short", 899: "long"})
        self.assertEqual((summary["completed"], summary["failed"]), (2, 1))
        self.assertEqual(summary["short"]["requests"], 1)
        self.assertAlmostEqual(summary["short"]["ttft_p50_ms"], 100.0)
        self.assertAlmostEqual(summary["long"]["tpot_p50_ms"], 200.0)
        self.assertAlmostEqual(summary["all"]["itl_p50_ms"], 150.0)


if __name__ == "__main__":
    unittest.main()
