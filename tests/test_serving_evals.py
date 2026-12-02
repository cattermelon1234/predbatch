import contextlib
import io
import unittest

from serving_tests import output_lengths, queue_overhead, starvation
from serving_tests.common import output_classifier


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


class OutputMixEvalsTest(unittest.TestCase):
    def test_defaults_differ_by_eval(self):
        ol = output_lengths.parse_args([])
        st = starvation.parse_args([])
        self.assertEqual((ol.short_out, ol.long_out, ol.long_frac), (64, 1024, 0.2))
        self.assertEqual((st.short_out, st.long_out, st.long_frac), (32, 1024, 0.05))
        self.assertGreater(min(st.rates), max(ol.rates))
        classify = output_classifier(ol)
        self.assertEqual(classify({"output_len": 1024}), "long")
        self.assertEqual(classify({"output_len": 64}), "short")

    def test_oracle_options(self):
        args = output_lengths.parse_args(["--sync", "--sched", "lease-oracle"])
        self.assertEqual(args.tokenizer_mode, "slow")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            starvation.parse_args(["--short-out", "2000"])


class QueueOverheadTest(unittest.TestCase):
    def test_profile_groups_by_waiting_before_schedule(self):
        # waiting drains 300 -> 0; schedule time grows 1 us per waiting request.
        records = []
        for i, waiting in enumerate([300, 200, 100, 50, 10, 0]):
            records.append(
                {
                    "schedule_ms": 0.1 + 0.001 * (records[-1]["waiting"] if records else 0),
                    "update_ms": 0.05,
                    "step_ms": 20.0,
                    "sched_tokens": 16,
                    "waiting": waiting,
                    "i": i,
                }
            )
        profile = queue_overhead.queue_profile(records)
        self.assertEqual(profile["steps"], 5)
        self.assertEqual(profile["max_waiting"], 300)
        self.assertAlmostEqual(profile["slope_us_per_waiting"], 1.0)
        self.assertAlmostEqual(profile["intercept_ms"], 0.1)
        labels = [b["bucket"] for b in profile["buckets"]]
        self.assertEqual(labels, ["1-15", "16-63", "64-255", "256-1023"])

    def test_rows_get_varied_fixed_lengths(self):
        rows = [{"prompt": f"p{i}", "input_tokens": 50} for i in range(30)]
        args = queue_overhead.parse_args(["--n", "20", "--min-out", "5", "--max-out", "9"])
        chosen = quiet(queue_overhead.select_rows, rows, args)
        self.assertEqual(len({r["prompt"] for r in chosen}), 20)
        self.assertTrue(all(5 <= r["output_tokens"] <= 9 for r in chosen))
        self.assertGreater(len({r["output_tokens"] for r in chosen}), 1)
        self.assertEqual(queue_overhead.run_name(args), "queue-overhead-n20-async")


if __name__ == "__main__":
    unittest.main()
