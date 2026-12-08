import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts.plot_vllm_results import (
    concurrency_curve,
    load_run,
    load_server_log,
    main,
    parse_output_cap,
    percentile,
    summary_row,
)


def detailed_result():
    return {
        "completed": 2,
        "failed": 1,
        "duration": 3.0,
        "request_rate": 2.0,
        "request_throughput": 2 / 3,
        "output_throughput": 4 / 3,
        "start_times": [100.0, 100.5, 101.0],
        "input_lens": [10, 20, 30],
        "output_lens": [3, 0, 1],
        "ttfts": [0.1, 0, 0.2],
        "latencies": [1, 0, 2],
        "itls": [[0.3, 0.6], [], []],
        "errors": ["", "HTTP 500", ""],
    }


def log_line(timestamp="11-29 00:38:15", engine="000", running=8, kv=18.7):
    return f"(APIServer pid=3511) INFO {timestamp} [loggers.py:335] Engine {engine}: Avg prompt throughput: 163.6 tokens/s, Avg generation throughput: 442.1 tokens/s, Running: {running} reqs, Waiting: 0 reqs, GPU KV cache usage: {kv}%, Prefix cache hit rate: 4.8%\n"


class PlotDataTests(unittest.TestCase):
    def load(self, folder, payload):
        path = Path(folder) / "result.json"
        path.write_text(json.dumps(payload))
        return load_run(path)

    def test_units_failed_requests_and_one_token_tpot(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self.load(folder, detailed_result())
        self.assertEqual(run.samples("ttft"), [0.1, 0.2])
        self.assertEqual(run.samples("e2el"), [1, 2])
        self.assertEqual(run.samples("itl"), [0.3, 0.6])
        self.assertEqual(run.samples("tpot"), [0.45])
        self.assertAlmostEqual(run.statistic_ms("ttft", "p95"), 195)
        self.assertAlmostEqual(run.statistic_ms("e2el", "p95"), 1950)
        self.assertIsNone(run.requests[2]["tpot_s"])
        self.assertEqual(summary_row(run)["failed"], 1)

    def test_cap_hits_use_successful_lengths_and_explicit_metadata(self):
        payload = detailed_result()
        payload["output_cap"] = "3"  # vLLM metadata values are strings.
        payload["output_lens"][1] = 3  # Failed requests must not count as hits.
        with tempfile.TemporaryDirectory() as folder:
            row = summary_row(self.load(folder, payload))
        self.assertEqual(row["output_cap"], 3)
        self.assertEqual(row["successful_outputs_measured"], 2)
        self.assertEqual(row["cap_hit_count"], 1)
        self.assertEqual(row["cap_hit_fraction"], 0.5)
        self.assertEqual(row["mean_output_tokens"], 2)

    def test_unknown_cap_and_missing_lengths_are_not_inferred(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self.load(folder, detailed_result())
            self.assertIsNone(summary_row(run)["output_cap"])
            self.assertIsNone(summary_row(run)["cap_hit_fraction"])
            aggregate = self.load(folder, {"completed": 200, "output_cap": "512"})
            self.assertEqual(summary_row(aggregate)["successful_outputs_measured"], 0)
            self.assertIsNone(summary_row(aggregate)["cap_hit_count"])

    def test_explicit_cap_cli_and_conflicting_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self.load(folder, detailed_result())
            output = Path(folder) / "tables"
            with contextlib.redirect_stdout(io.StringIO()):
                main(
                    [str(run.path), "--output", str(output), "--output-cap", "3", "--summary-only"]
                )
            report = json.loads((output / "plot_report.json").read_text())
            self.assertEqual(report["length_statistics"][0]["cap_hit_fraction"], 0.5)
            payload = detailed_result()
            payload["output_cap"] = "3"
            run.path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "conflicts"):
                load_run(run.path, output_cap=4)
        for invalid in (0, -1, True, 1.5, "inf", "512.0"):
            with self.assertRaises(ValueError):
                parse_output_cap(invalid)

    def test_explicit_latency_is_preferred_and_missing_latency_is_reconstructed(self):
        payload = detailed_result()
        with tempfile.TemporaryDirectory() as folder:
            explicit = self.load(folder, payload)
            self.assertEqual(explicit.requests[2]["e2el_s"], 2)
            del payload["latencies"]
            reconstructed = self.load(folder, payload)
            self.assertAlmostEqual(reconstructed.requests[0]["e2el_s"], 1)
            self.assertEqual(reconstructed.requests[2]["e2el_s"], 0.2)
            self.assertTrue(any("reconstructed" in note for note in reconstructed.notes))

    def test_misaligned_measurements_are_rejected(self):
        payload = detailed_result()
        payload["errors"] = [""]
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "different lengths"),
        ):
            self.load(folder, payload)

    def test_summary_only_does_not_invent_per_request_distributions(self):
        payload = {
            "completed": 200,
            "failed": 0,
            "duration": 111.16,
            "p95_ttft_ms": 248.22,
            "p95_e2el_ms": 12920.78,
        }
        with tempfile.TemporaryDirectory() as folder:
            run = self.load(folder, payload)
            output = Path(folder) / "plots"
            with contextlib.redirect_stdout(io.StringIO()):
                main([str(run.path), "--output", str(output), "--summary-only"])
            self.assertTrue((output / "summary.csv").is_file())
            self.assertEqual(json.loads((output / "plot_report.json").read_text())["plots"], [])
        self.assertEqual(run.samples("ttft"), [])
        self.assertEqual(run.statistic_ms("ttft", "p95"), 248.22)
        self.assertEqual(run.statistic_ms("e2el", "p95"), 12920.78)
        self.assertIsNone(run.statistic_ms("tpot", "p95"))

    def test_unknown_outcomes_are_not_treated_as_successes(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self.load(folder, {"completed": 1, "failed": 1, "latencies": [0, 2]})
        self.assertEqual(run.samples("e2el"), [])
        self.assertTrue(any("outcomes" in note for note in run.notes))

    def test_server_log_percentages_timestamps_and_engine_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "server.log"
            path.write_text(
                "Unrelated startup line\n"
                + log_line()
                + log_line(engine="001")
                + log_line("11-29 00:38:25", running=1, kv=4.1)
            )
            rows = load_server_log(path)
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["elapsed_s"] for r in rows], [0, 10])
        self.assertEqual(rows[0]["kv_usage_percent"], 18.7)
        self.assertEqual(rows[0]["prefix_hit_percent"], 4.8)
        self.assertEqual(rows[1]["running"], 1)

    def test_server_log_midnight_and_year_rollover(self):
        for first, second in (
            ("11-29 23:59:55", "11-30 00:00:05"),
            ("12-31 23:59:55", "01-01 00:00:05"),
        ):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "server.log"
                path.write_text(log_line(first) + log_line(second))
                self.assertEqual(load_server_log(path)[1]["elapsed_s"], 10)

    def test_server_log_with_finished_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "server.log"
            path.write_text(
                log_line().replace("GPU KV cache", "Finished: 20 reqs, GPU KV cache")
                + log_line("11-29 00:38:25", running=1, kv=4.1).replace(
                    "GPU KV cache", "Finished: 0 reqs, GPU KV cache"
                )
                + log_line("11-29 00:38:35")
            )
            rows = load_server_log(path)
        self.assertEqual([row["elapsed_s"] for row in rows], [0, 10, 20])
        self.assertEqual(rows[0]["running"], 8)
        self.assertEqual(rows[0]["waiting"], 0)
        self.assertEqual(rows[0]["prompt_tokens_s"], 163.6)
        self.assertEqual(rows[0]["generation_tokens_s"], 442.1)
        self.assertEqual(rows[0]["kv_usage_percent"], 18.7)
        self.assertEqual(rows[0]["prefix_hit_percent"], 4.8)
        self.assertEqual(rows[1]["running"], 1)
        self.assertEqual(rows[1]["kv_usage_percent"], 4.1)

    def test_concurrency_processes_simultaneous_start_and_finish_together(self):
        times, counts = concurrency_curve(
            [
                {"success": True, "start_s": 10, "e2el_s": 1},
                {"success": True, "start_s": 11, "e2el_s": 1},
                {"success": False, "start_s": 10, "e2el_s": 100},
            ]
        )
        self.assertEqual(times, [0, 0, 1, 2])
        self.assertEqual(counts, [0, 1, 1, 0])

    def test_out_of_order_server_samples_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "server.log"
            path.write_text(log_line("11-29 00:38:25") + log_line("11-29 00:38:15"))
            with self.assertRaisesRegex(ValueError, "out of order"):
                load_server_log(path)

    def test_percentile_matches_linear_interpolation(self):
        self.assertAlmostEqual(percentile([0.1, 0.2], 0.95), 0.195)
        self.assertEqual(percentile([7], 0.99), 7)

    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib"), "optional Matplotlib is not installed"
    )
    def test_rendering_headless_pngs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = self.load(folder, detailed_result())
            log = root / "server.log"
            log.write_text(log_line())
            output = root / "plots"
            with contextlib.redirect_stdout(io.StringIO()):
                main(
                    [
                        str(run.path),
                        "--output",
                        str(output),
                        "--formats",
                        "png",
                        "--server-log",
                        str(log),
                    ]
                )
            for filename in (
                "latency_percentiles",
                "latency_cdfs",
                "request_details",
                "request_timeline",
                "server_metrics",
                "run_comparison",
            ):
                image = (output / f"{filename}.png").read_bytes()
                self.assertTrue(image.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(len(image), 1000)
