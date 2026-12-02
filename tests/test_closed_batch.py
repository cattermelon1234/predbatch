import contextlib
import io
import json
import unittest
from pathlib import Path

from serving_tests.closed_batch import (
    LEASE_SCHEDULER,
    bench_command,
    parse_args,
    run_name,
    select_prompts,
    server_command,
)


class ClosedBatchTest(unittest.TestCase):
    def test_run_names_match_the_shell_runner(self):
        self.assertEqual(run_name(parse_args([])), "closed-n16-cap512-async")
        self.assertEqual(
            run_name(parse_args(["--sync", "--tag", "stock034"])),
            "closed-n16-cap512-sync-stock034",
        )
        self.assertEqual(
            run_name(parse_args(["--sched", "lease-mlp", "--sync", "--n", "8"])),
            "closed-n8-cap512-sync-lease-mlp",
        )

    def test_lease_requires_sync(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--sched", "lease-mlp"])

    def test_server_flags(self):
        fcfs = server_command(parse_args(["--n", "8"]), Path("/m"))
        self.assertEqual(fcfs[fcfs.index("--max-num-seqs") + 1], "8")
        self.assertNotIn("--no-async-scheduling", fcfs)
        self.assertNotIn("--scheduler-cls", fcfs)

        lease = server_command(parse_args(["--sched", "lease-mlp", "--sync"]), Path("/m"))
        self.assertIn("--no-async-scheduling", lease)
        self.assertEqual(lease[lease.index("--scheduler-cls") + 1], LEASE_SCHEDULER)
        config = json.loads(lease[lease.index("--additional-config") + 1])
        self.assertEqual(config["length_aware_scheduler"]["lease_iterations"], 8)

    def test_bench_sends_one_burst(self):
        args = parse_args(["--sched", "lease-mlp", "--sync"])
        cmd = bench_command(args, Path("/m"), Path("p.jsonl"), Path("out"), "x", "0.1")
        self.assertEqual(cmd[cmd.index("--request-rate") + 1], "inf")
        self.assertEqual(cmd[cmd.index("--max-concurrency") + 1], "16")
        self.assertIn("scheduler=closed-batch-sync-lease-mlp", cmd)

    def test_kv_check(self):
        rows = [{"input_tokens": 100}] * 4
        with contextlib.redirect_stdout(io.StringIO()):
            # ceil((100 + 412) / 16) * 16 = 512 per request
            self.assertEqual(len(select_prompts(rows, 4, 412, 2048, False)), 4)
            with self.assertRaises(SystemExit):
                select_prompts(rows, 4, 412, 2047, False)
            self.assertEqual(len(select_prompts(rows, 4, 412, 2047, True)), 4)
            with self.assertRaises(SystemExit):
                select_prompts(rows, 5, 412, 10**6, False)
            with self.assertRaises(SystemExit):
                select_prompts(rows, 1, 4000, 10**6, False)


if __name__ == "__main__":
    unittest.main()
