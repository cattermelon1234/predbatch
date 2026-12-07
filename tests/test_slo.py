"""Guards for SLO attainment, goodput and the capacity search."""

import unittest

from serving_tests.common import goodput, slo_attainment
from serving_tests.slo_capacity import search


class SloTest(unittest.TestCase):
    def test_attainment_counts_failures_as_misses(self):
        # TPOT = (latency - ttft) / (out - 1): 0.02 s, 0.02 s, 0.1 s.
        result = {
            "input_lens": [10] * 4,
            "output_lens": [51, 51, 51, 0],
            "ttfts": [0.1, 2.0, 0.1, 0.0],
            "latencies": [1.1, 3.0, 5.1, 0.0],
            "itls": [[], [], [], []],
            "errors": ["", "", "", "timeout"],
        }
        # Only the first meets TTFT <= 1 s and TPOT <= 50 ms; the failure counts.
        self.assertAlmostEqual(slo_attainment(result, ttft_slo=1000, tpot_slo=50), 0.25)

    def test_goodput_interpolates_the_crossing(self):
        how, rate = goodput([(1, 1.0), (2, 0.94), (2.5, 0.23)], 0.9)
        self.assertEqual(how, "interpolated")
        self.assertAlmostEqual(rate, 2 + 0.04 / 0.71 * 0.5)
        self.assertEqual(goodput([(1, 1.0), (2, 0.95)], 0.9), ("above max tested", 2))
        self.assertEqual(goodput([(1, 0.5)], 0.9), ("below min tested", None))

    def test_search_brackets_the_knee(self):
        probed = []

        def probe(rate):
            probed.append(rate)
            return 1.0 if rate <= 1.83 else 0.5

        found = search(probe, lo=0.5, hi=3.0, tolerance=0.1, target=0.9)
        self.assertEqual(found["status"], "found")
        self.assertLessEqual(found["goodput_low"], 1.83)
        self.assertGreater(found["goodput_high"], 1.83)
        self.assertLessEqual(found["goodput_high"] - found["goodput_low"], 0.1)
        self.assertEqual(len(probed), len(set(probed)))  # no rate run twice

    def test_search_out_of_range(self):
        self.assertEqual(search(lambda r: 1.0, 0.5, 3, 0.1, 0.9)["status"], "above range")
        self.assertEqual(search(lambda r: 0.0, 0.5, 3, 0.1, 0.9)["status"], "below range")


if __name__ == "__main__":
    unittest.main()
