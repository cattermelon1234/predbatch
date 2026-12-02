import csv
import json
import unittest
from pathlib import Path
from statistics import mean, quantiles

from scripts.kv_admission_replay import DECODE_ARMS

RUN = Path(__file__).resolve().parents[1] / "runs/decode-step-awq-2026-12-02"
TRACE = "5614f8aec1168cf7903701fce9387feba9b6d311f39ecc90085447b4b249fae1"
MODEL = "ba797e56e4d65473c7fb01cded6bdb79a85dfa68"


class QuantizedDecodeReportTests(unittest.TestCase):
    def test_serving_reports_use_one_workload_and_match_per_request_metrics(self):
        with (RUN / "summary.csv").open(newline="") as stream:
            summary = {row["arm"]: row for row in csv.DictReader(stream)}
        self.assertEqual(set(DECODE_ARMS), summary.keys())
        reference_lengths = None
        for arm in DECODE_ARMS:
            with self.subTest(arm=arm):
                result = json.loads((RUN / f"{arm}-r2-s42-kv256.json").read_text())
                rows = result.pop("per_request")
                self.assertEqual(summary[arm], {key: str(value) for key, value in result.items()})
                self.assertEqual(result["trace_sha256"], TRACE)
                self.assertEqual(result["model_revision"], MODEL)
                self.assertEqual(result["quantization"], "awq_marlin")
                self.assertEqual(result["seed"], 42)
                self.assertEqual(result["kv_blocks_requested"], 256)
                self.assertEqual(result["offered_requests_per_s"], 2.0)
                self.assertEqual(result["completed"], len(rows))
                self.assertEqual(len(rows), 200)
                lengths = [(row["input_tokens"], row["output_tokens"]) for row in rows]
                if reference_lengths is None:
                    reference_lengths = lengths
                self.assertEqual(lengths, reference_lengths)
                tokens = sum(output for _, output in lengths)
                self.assertEqual(result["output_tokens"], tokens)
                self.assertEqual(tokens, 54_443)
                self.assertAlmostEqual(result["output_tokens_per_s"], tokens / result["duration_s"])
                self.assertAlmostEqual(result["requests_per_s"], len(rows) / result["duration_s"])
                for metric in ("ttft_ms", "tpot_ms", "e2e_ms"):
                    values = [row[metric] for row in rows if row[metric] is not None]
                    self.assertAlmostEqual(result[f"mean_{metric}"], mean(values))
                    self.assertAlmostEqual(
                        result[f"p95_{metric}"], quantiles(values, n=100, method="inclusive")[94]
                    )

    def test_profile_keeps_decode_work_constant(self):
        with (RUN / "timings.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["policy"] for row in rows], list(DECODE_ARMS))
        for row in rows:
            with self.subTest(arm=row["policy"]):
                self.assertEqual(int(row["requests_per_batch"]), 8)
                self.assertEqual(int(row["timed_output_tokens_per_batch"]), 402)
                self.assertEqual(row["scheduler_calls_per_batch"], row["gpu_graph_executions"])
                self.assertGreaterEqual(float(row["gpu_idle_between_launches_us_per_output_token"]), 0)


if __name__ == "__main__":
    unittest.main()
