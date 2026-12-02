import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from serving_tests import common


class ScriptInterpreterTest(unittest.TestCase):
    def write(self, text: str) -> Path:
        path = Path(self.tmp.name) / "vllm"
        path.write_text(text)
        return path

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        common.vllm_executable.cache_clear()
        common.vllm_python.cache_clear()

    def tearDown(self):
        self.tmp.cleanup()
        common.vllm_executable.cache_clear()
        common.vllm_python.cache_clear()

    def test_plain_and_long_path_shebangs(self):
        self.assertEqual(
            common.script_interpreter(self.write("#!/venv/bin/python3\nimport x\n")),
            "/venv/bin/python3",
        )
        long_form = "#!/bin/sh\n'''exec' \"/very/long/venv/bin/python\" \"$0\" \"$@\"\n' '''\n"
        self.assertEqual(
            common.script_interpreter(self.write(long_form)), "/very/long/venv/bin/python"
        )
        self.assertIsNone(common.script_interpreter(self.write("echo hi\n")))

    def test_stale_venv_is_reported(self):
        script = self.write("#!/gone/node/uv-python/bin/python3.12\n")
        with (
            mock.patch.object(common.shutil, "which", return_value=str(script)),
            self.assertRaises(SystemExit) as caught,
        ):
            common.vllm_executable()
        self.assertIn("setup_node.sh", str(caught.exception))

    def test_vllm_python_and_resolve_use_the_venv(self):
        script = self.write(f"#!{sys.executable}\n")
        with mock.patch.object(common.shutil, "which", return_value=str(script)):
            self.assertEqual(common.vllm_python(), sys.executable)
            resolved = common.resolve(["vllm", "bench", "serve"])
        self.assertTrue(os.path.isabs(resolved[0]))
        self.assertEqual(resolved[1:], ["bench", "serve"])
        self.assertEqual(common.resolve(["python", "x.py"]), ["python", "x.py"])


def parser_with_server_args(oracle=True):
    parser = argparse.ArgumentParser()
    common.add_server_args(parser, oracle=oracle)
    return parser


def server_args(argv, oracle=True):
    parser = parser_with_server_args(oracle)
    args = parser.parse_args(argv)
    common.check_server_args(parser, args)
    return args


class SchedulerOptionsTest(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(common.mode_label(server_args([])), "async")
        self.assertEqual(
            common.mode_label(server_args(["--sync", "--sched", "lease-mlp"])), "sync-lease-mlp"
        )
        oracle = ["--sync", "--sched", "lease-oracle", "--oracle-accuracy", "0.8"]
        self.assertEqual(common.mode_label(server_args(oracle)), "sync-lease-oracle80")
        self.assertEqual(
            common.mode_label(server_args([*oracle, "--lease-iters", "32"])),
            "sync-lease-oracle80-k32",
        )

    def test_validation_and_tokenizer_default(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (
                ["--sched", "lease-oracle"],  # needs --sync
                ["--sync", "--sched", "lease-oracle", "--tokenizer-mode", "auto"],
                ["--sync", "--sched", "lease-oracle", "--oracle-accuracy", "1.5"],
            ):
                with self.assertRaises(SystemExit):
                    server_args(bad)
            with self.assertRaises(SystemExit):
                server_args(["--sync", "--sched", "lease-oracle"], oracle=False)
        self.assertEqual(server_args([]).tokenizer_mode, "auto")
        self.assertEqual(server_args(["--sync", "--sched", "lease-oracle"]).tokenizer_mode, "slow")

    def test_oracle_server_command(self):
        args = server_args(["--sync", "--sched", "lease-oracle", "--oracle-accuracy", "0.5"])
        cmd = common.server_command(args, Path("/m"), 16, Path("/tmp/o.json"))
        self.assertEqual(cmd[cmd.index("--tokenizer-mode") + 1], "slow")
        self.assertEqual(cmd[cmd.index("--scheduler-cls") + 1], common.LEASE_SCHEDULER)
        config = json.loads(cmd[cmd.index("--additional-config") + 1])["length_aware_scheduler"]
        self.assertEqual(config["oracle_accuracy"], 0.5)
        self.assertEqual(config["oracle_timing"], "prefill")
        self.assertNotIn("predictor_checkpoint", config)
        fcfs = common.server_command(server_args([]), Path("/m"), 16)
        self.assertNotIn("--tokenizer-mode", fcfs)
        self.assertNotIn("--scheduler-cls", fcfs)


def dataset(lengths):
    return [
        {"prompt": f"p{i}", "input_tokens": n, "prompt_token_sha256": f"{i:064x}"}
        for i, n in enumerate(lengths)
    ]


class WorkloadTest(unittest.TestCase):
    def test_output_mix(self):
        rows = dataset([50] * 80 + [300] * 20)
        with contextlib.redirect_stdout(io.StringIO()):
            mix = common.output_mix(rows, 40, 32, 1024, 0.25, 256, seed=1)
            again = common.output_mix(rows, 40, 32, 1024, 0.25, 256, seed=1)
        self.assertEqual(mix, again)
        self.assertEqual(Counter(r["output_tokens"] for r in mix), {32: 30, 1024: 10})
        self.assertEqual({r["input_tokens"] for r in mix}, {50})
        self.assertEqual(len({r["prompt"] for r in mix}), 40)

    def test_oracle_lookup(self):
        rows = [dict(r, output_tokens=7 * (i + 1)) for i, r in enumerate(dataset([10, 20]))]
        with tempfile.TemporaryDirectory() as tmp:
            path = common.write_oracle_lookup(Path(tmp) / "o.json", rows)
            document = json.loads(path.read_text())
        self.assertEqual(document["schema"], "length-aware-oracle-replay-v1")
        self.assertEqual(document["lengths"], {f"{0:064x}": 7, f"{1:064x}": 14})

    def test_forced_output_and_count_flags(self):
        self.assertEqual(common.FORCED_OUTPUT, ["--custom-output-len", "-1", "--ignore-eos"])
        flags = common.count_flags(10, 3)
        self.assertEqual(flags[flags.index("--num-prompts") + 1], "10")
        self.assertEqual(flags[flags.index("--seed") + 1], "3")

    def test_requests_scale_with_rate(self):
        parser = argparse.ArgumentParser()
        common.add_poisson_args(parser, rates=[0.5, 2.0, 3.0], duration=180)
        args = parser.parse_args([])
        self.assertEqual([common.requests_for(args, r) for r in args.rates], [100, 360, 540])
        self.assertEqual(common.max_requests(args), 540)
        fixed = parser.parse_args(["--num-prompts", "50"])
        self.assertEqual(common.max_requests(fixed), 50)


class SummaryTest(unittest.TestCase):
    RESULT = {
        "input_lens": [61, 900, 59],
        "output_lens": [3, 11, 3],
        "ttfts": [0.1, 0.5, 0.0],
        "latencies": [0.3, 1.5, 0.0],
        "itls": [[0.1, 0.1], [0.1] * 10, []],
        "errors": ["", "", "timeout"],
        "duration": 10.0,
        "request_throughput": 0.2,
        "output_throughput": 1.4,
    }

    def test_summarize_by_class(self):
        summary = common.summarize_by(
            self.RESULT, lambda r: "long" if r["output_len"] > 5 else "short"
        )
        self.assertEqual((summary["completed"], summary["failed"]), (2, 1))
        self.assertAlmostEqual(summary["short"]["ttft_p50_ms"], 100.0)
        self.assertAlmostEqual(summary["long"]["tpot_p50_ms"], 100.0)
        self.assertAlmostEqual(summary["long"]["norm_p50_ms"], 1500 / 11)
        self.assertAlmostEqual(summary["all"]["e2el_max_ms"], 1500.0)

        record = {"eval": "x", "scheduler": "sync", "rate": 2.0, "preemptions": "3"}
        rows = common.class_rows("run", record | {"summary": summary})
        self.assertEqual([r["class"] for r in rows], ["all", "long", "short"])
        self.assertEqual(rows[0]["preemptions"], "3")
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            common.print_class_table({"run": record | {"summary": summary}})
        self.assertIn("short", printed.getvalue())


class BuildCheckTest(unittest.TestCase):
    def test_stock_labels_refused_on_the_fork(self):
        for argv in (["--step-timing-hook"], ["--tag", "stock034"]):
            args = server_args(argv)
            with (
                mock.patch.object(common, "serves_fork", return_value=True),
                mock.patch.object(common, "vllm_executable", return_value="/x/.venv/bin/vllm"),
                self.assertRaises(SystemExit) as caught,
            ):
                common.check_build(args)
            self.assertIn("stock venv", str(caught.exception))
        with mock.patch.object(common, "serves_fork", return_value=False):
            common.check_build(server_args(["--tag", "stock034", "--step-timing-hook"]))
        with mock.patch.object(common, "serves_fork", side_effect=AssertionError("not needed")):
            common.check_build(server_args(["--tag", "fork-run"]))


if __name__ == "__main__":
    unittest.main()
