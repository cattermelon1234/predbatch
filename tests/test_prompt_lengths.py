import contextlib
import io
import unittest
from collections import Counter

from serving_tests.prompt_lengths import parse_args, prompt_classifier, select_prompts


def dataset(lengths):
    return [{"prompt": f"p{i}", "input_tokens": n} for i, n in enumerate(lengths)]


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


class PromptLengthsTest(unittest.TestCase):
    def test_validation(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (
                ["--prompts", "varied", "--long-frac", "1"],
                ["--prompts", "x"],
                ["--prompts", "varied", "--short-max", "500", "--long-min", "400"],
            ):
                with self.assertRaises(SystemExit):
                    parse_args(bad)

    def test_varied_selection_is_seeded_and_without_reuse(self):
        rows = dataset([60] * 50 + [200] * 20 + [900] * 15)
        args = parse_args(["--prompts", "varied", "--num-prompts", "40", "--long-frac", "0.25"])
        chosen = quiet(select_prompts, rows, args)
        self.assertEqual(Counter(r["class"] for r in chosen), {"short": 30, "long": 10})
        self.assertEqual(len({r["prompt"] for r in chosen}), 40)
        self.assertNotIn(200, {r["input_tokens"] for r in chosen})
        self.assertEqual({r["output_tokens"] for r in chosen}, {256})
        self.assertEqual(chosen, quiet(select_prompts, rows, args))

    def test_uniform_band_and_shortage(self):
        rows = dataset([47, 48, 80, 81] * 10)
        args = parse_args(["--prompts", "uniform", "--num-prompts", "20"])
        chosen = quiet(select_prompts, rows, args)
        self.assertEqual({r["input_tokens"] for r in chosen}, {48, 80})
        too_many = parse_args(["--prompts", "uniform", "--num-prompts", "21"])
        with self.assertRaises(SystemExit):
            quiet(select_prompts, rows, too_many)

    def test_classifier_tolerates_retokenization(self):
        classify = prompt_classifier(
            [{"input_tokens": 60, "class": "short"}, {"input_tokens": 899, "class": "long"}]
        )
        self.assertEqual(classify({"input_len": 61}), "short")
        self.assertEqual(classify({"input_len": 900}), "long")


if __name__ == "__main__":
    unittest.main()
