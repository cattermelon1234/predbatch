import contextlib
import io
import random
import unittest

from serving_tests import natural_lengths, output_lengths, queue_overhead, starvation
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


class NaturalLengthsTest(unittest.TestCase):
    ROWS = [
        {"prompt": f"p{i}", "input_tokens": 40 + i, "prompt_token_sha256": f"{i:064x}"}
        for i in range(12)
    ]

    def reference(self, rows, seed=7, sent=None, **override):
        order = natural_lengths.bench_order(rows, seed)[:sent]
        ref = {
            "seed": str(seed),  # saved by --metadata, as a string
            "tokenizer_mode": "slow",
            "input_lens": [r["input_tokens"] for r in order],
            "output_lens": [10 * (i + 1) for i in range(len(order))],
            "errors": [""] * len(order),
        }
        return order, ref | override

    def test_bench_order_matches_vllm_custom_dataset_shuffle(self):
        data = list(range(50))
        random.seed(42)  # what CustomDataset.load_data does
        random.shuffle(data)
        self.assertEqual(natural_lengths.bench_order(list(range(50)), 42), data)

    def test_reference_lengths_follow_the_prompts(self):
        order, ref = self.reference(self.ROWS)
        rows = natural_lengths.attach_reference_lengths(self.ROWS, ref, cap=2048, needed=12)
        by_prompt = {r["prompt"]: r["output_tokens"] for r in rows}
        for i, row in enumerate(order):
            self.assertEqual(by_prompt[row["prompt"]], 10 * (i + 1))

    def test_reference_covering_a_prefix(self):
        # Lower rates send prefixes of one order; a reference that sent 8 covers them.
        order, ref = self.reference(self.ROWS, sent=8)
        rows = natural_lengths.attach_reference_lengths(self.ROWS, ref, cap=2048, needed=8)
        known = {r["prompt"] for r in rows if "output_tokens" in r}
        self.assertEqual(known, {r["prompt"] for r in order})
        with self.assertRaises(SystemExit):
            natural_lengths.attach_reference_lengths(self.ROWS, ref, cap=2048, needed=9)

    def test_reference_must_match(self):
        bad = [
            {"tokenizer_mode": "auto"},
            {"seed": "8"},  # different order
            {"errors": ["boom"] + [""] * 11},
            {"output_lens": [10] * 11},
        ]
        for override in bad:
            _, ref = self.reference(self.ROWS, **override)
            with self.assertRaises(SystemExit, msg=str(override)):
                natural_lengths.attach_reference_lengths(self.ROWS, ref, cap=2048, needed=12)
        _, ref = self.reference(self.ROWS)
        with self.assertRaises(SystemExit):
            natural_lengths.attach_reference_lengths(self.ROWS, ref, cap=50, needed=12)

    def test_options_and_classes(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            natural_lengths.parse_args(["--sync", "--sched", "lease-oracle"])
        args = natural_lengths.parse_args([])
        self.assertGreaterEqual(len(args.rates), 6)
        classes = [natural_lengths.class_of({"output_len": n}) for n in (1, 127, 128, 511, 512)]
        self.assertEqual(classes, ["short", "short", "medium", "medium", "long"])


if __name__ == "__main__":
    unittest.main()
