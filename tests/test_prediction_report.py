import json
import tempfile
import unittest
from pathlib import Path

from scripts.prediction_report import average_ranks, load_records, report


def record(key, predicted, actual, raw=None, preemptions=0):
    return {
        "prompt_key": key,
        "prompt_tokens": 10,
        "raw_prediction": raw,
        "predicted": predicted,
        "output_tokens": actual,
        "preemptions": preemptions,
        "finish_reason": "stop",
    }


class PredictionReportTest(unittest.TestCase):
    def test_last_record_per_prompt_replaces_warmups(self):
        lines = [record("a", 999, 1), record("a", 10, 10), record("b", 40, 20)]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "predictions.jsonl"
            log.write_text("".join(json.dumps(r) + "\n" for r in lines))
            summary = report(load_records(log), {"completed": 2})
        scored = summary["scheduler_prediction"]
        self.assertEqual(summary["scored"], 2)
        self.assertEqual(scored["exact"], 0.5)
        self.assertEqual(scored["within_2x"], 1.0)
        self.assertEqual(scored["mae"], 10.0)
        self.assertEqual(scored["spearman"], 1.0)
        self.assertTrue(summary["benchmark_check"]["matches_completed"])

    def test_raw_scores_only_when_every_request_has_one(self):
        summary = report([record("a", 5, 4, raw=4.6), record("b", 9, 8, raw=8.2)])
        self.assertAlmostEqual(summary["raw_prediction"]["bias"], 0.4)
        oracle = report([record("a", 5, 4), record("b", 9, 8)])
        self.assertNotIn("raw_prediction", oracle)

    def test_tied_ranks_share_their_average(self):
        self.assertEqual(average_ranks([3, 1, 3]), [1.5, 0.0, 1.5])


if __name__ == "__main__":
    unittest.main()
