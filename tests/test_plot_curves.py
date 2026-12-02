import json
import tempfile
import unittest
from pathlib import Path

from serving_tests.common import goodput, slo_attainment
from serving_tests.plot_curves import load_runs


def bench(ttfts, latencies, outputs, errors=None):
    return {
        "input_lens": [10] * len(ttfts),
        "output_lens": outputs,
        "ttfts": ttfts,
        "latencies": latencies,
        "itls": [[] for _ in ttfts],
        "errors": errors or [""] * len(ttfts),
    }


class PlotCurvesTest(unittest.TestCase):
    def test_slo_attainment_counts_failures_as_misses(self):
        # TPOT = (latency - ttft) / (out - 1): 0.02 s, 0.02 s, 0.1 s; third misses TPOT.
        result = bench([0.1, 2.0, 0.1, 0.0], [1.1, 3.0, 5.1, 0.0], [51, 51, 51, 0],
                       ["", "", "", "timeout"])  # fmt: skip
        self.assertAlmostEqual(slo_attainment(result, ttft_slo=1000, tpot_slo=50), 0.25)

    def test_goodput_interpolates_the_crossing(self):
        self.assertEqual(goodput([(1, 1.0), (2, 0.94), (2.5, 0.23)], 0.9)[0], "interpolated")
        self.assertAlmostEqual(
            goodput([(1, 1.0), (2, 0.94), (2.5, 0.23)], 0.9)[1], 2 + 0.04 / 0.71 * 0.5
        )
        self.assertEqual(goodput([(1, 1.0), (2, 0.95)], 0.9), ("above max tested", 2))
        self.assertEqual(goodput([(1, 0.5)], 0.9), ("below min tested", None))

    def test_series_are_named_by_what_differs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for ev, cfg in (("prompt-lengths-uniform", "sync"), ("prompt-lengths-varied", "sync")):
                name = f"{ev}-r2-{cfg}"
                record = {"eval": ev, "rate": 2.0, "scheduler": "sync", "preemptions": "0",
                          "summary": {"all": {}, "request_throughput": 1, "output_throughput": 1}}  # fmt: skip
                (out / f"{name}.summary.json").write_text(json.dumps(record))
                (out / f"{name}.json").write_text(json.dumps(bench([0.1], [1.1], [51])))
            (out / "closed-n16-cap512-sync.summary.json").write_text(json.dumps({"summary": {}}))
            runs = load_runs([out], 1000, 50)
        self.assertEqual(sorted(r["series"] for r in runs), ["uniform", "varied"])
        self.assertEqual({r["attainment"] for r in runs}, {1.0})


if __name__ == "__main__":
    unittest.main()
