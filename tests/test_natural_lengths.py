"""Guards for oracle runs: wrong answers here would not raise any error."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from serving_tests import common, natural_lengths

ROWS = [
    {"prompt": f"p{i}", "input_tokens": 40 + i, "prompt_token_sha256": f"{i:064x}"}
    for i in range(12)
]


def reference(seed=7, sent=None, **override):
    order = natural_lengths.bench_order(ROWS, seed)[:sent]
    ref = {
        "seed": str(seed),  # saved by --metadata, as a string
        "tokenizer_mode": "slow",
        "input_lens": [r["input_tokens"] for r in order],
        "output_lens": [10 * (i + 1) for i in range(len(order))],
        "errors": [""] * len(order),
    }
    return order, ref | override


class OracleTest(unittest.TestCase):
    def test_bench_order_matches_vllm_custom_dataset_shuffle(self):
        data = list(range(50))
        random.seed(42)  # what vLLM's CustomDataset.load_data does
        random.shuffle(data)
        self.assertEqual(natural_lengths.bench_order(list(range(50)), 42), data)

    def test_reference_lengths_follow_the_prompts(self):
        order, ref = reference()
        rows = natural_lengths.attach_reference_lengths(ROWS, ref, cap=2048, needed=12)
        by_prompt = {r["prompt"]: r["output_tokens"] for r in rows}
        for i, row in enumerate(order):
            self.assertEqual(by_prompt[row["prompt"]], 10 * (i + 1))

    def test_reference_covering_a_prefix(self):
        order, ref = reference(sent=8)
        rows = natural_lengths.attach_reference_lengths(ROWS, ref, cap=2048, needed=8)
        self.assertEqual(
            {r["prompt"] for r in rows if "output_tokens" in r}, {r["prompt"] for r in order}
        )
        with self.assertRaises(SystemExit):
            natural_lengths.attach_reference_lengths(ROWS, ref, cap=2048, needed=9)

    def test_mismatched_reference_is_refused(self):
        for override in ({"tokenizer_mode": "auto"}, {"seed": "8"}, {"errors": ["x"] + [""] * 11}):
            _, ref = reference(**override)
            with self.assertRaises(SystemExit, msg=str(override)):
                natural_lengths.attach_reference_lengths(ROWS, ref, cap=2048, needed=12)

    def test_oracle_lookup_format(self):
        rows = [dict(ROWS[0], output_tokens=7), dict(ROWS[1], output_tokens=14), ROWS[2]]
        with tempfile.TemporaryDirectory() as tmp:
            path = common.write_oracle_lookup(Path(tmp) / "o.json", rows)
            document = json.loads(path.read_text())
        self.assertEqual(document["schema"], "length-aware-oracle-replay-v1")
        self.assertEqual(document["lengths"], {f"{0:064x}": 7, f"{1:064x}": 14})


if __name__ == "__main__":
    unittest.main()
