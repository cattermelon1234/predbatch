import contextlib
import io
import unittest

from serving_tests.slo_capacity import parse_args, search


def capacity_at(knee):
    """Attainment falls from 100% to 0% around `knee` req/s."""
    return lambda rate: 1.0 if rate <= knee else 0.5


class SearchTest(unittest.TestCase):
    def test_brackets_the_knee_within_tolerance(self):
        probed = []

        def probe(rate):
            probed.append(rate)
            return capacity_at(1.83)(rate)

        found = search(probe, lo=0.5, hi=3.0, tolerance=0.1, target=0.9)
        self.assertEqual(found["status"], "found")
        self.assertLessEqual(found["goodput_low"], 1.83)
        self.assertGreater(found["goodput_high"], 1.83)
        self.assertLessEqual(found["goodput_high"] - found["goodput_low"], 0.1)
        self.assertEqual(probed[0], 3.0)  # top of the range first
        self.assertLessEqual(len(probed), 7)
        self.assertEqual(len(probed), len(set(probed)))  # no rate run twice

    def test_out_of_range(self):
        self.assertEqual(search(capacity_at(9), 0.5, 3, 0.1, 0.9)["status"], "above range")
        below = search(capacity_at(0.1), 0.5, 3, 0.1, 0.9)
        self.assertEqual((below["status"], below["goodput_high"]), ("below range", 0.5))

    def test_options(self):
        args = parse_args([])
        self.assertEqual(args.rates, [args.hi])  # workload sized for the top rate
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (["--lo", "3", "--hi", "2"], ["--sync", "--sched", "lease-oracle"]):
                with self.assertRaises(SystemExit):
                    parse_args(bad)


if __name__ == "__main__":
    unittest.main()
