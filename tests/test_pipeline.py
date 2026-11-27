import json
import math
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from predbatch.catalog import Catalog
from predbatch.cli import main
from predbatch.io import atomic_text, read_jsonl
from predbatch.policies import Policy, Prediction, PredictionTable
from predbatch.prepare import first_pair, prepare_rows
from predbatch.schema import Arrival, Prompt
from predbatch.simulator import RequestState, SimulationConfig, Simulator
from predbatch.timing import BatchTimer, BatchWork, TimingConfig
from predbatch.traffic import TrafficConfig, generate_arrivals


class PipelineTests(unittest.TestCase):
    def test_poisson_reproducibility_mean_and_sampling(self):
        ids = [f"p{i}" for i in range(20)]
        cfg = TrafficConfig(count=20_000, rate=50)
        first = generate_arrivals(ids, cfg)
        self.assertEqual(first, generate_arrivals(ids, cfg))
        self.assertAlmostEqual(first[-1].arrival_time_s / len(first), 1 / 50, delta=0.001)
        other = generate_arrivals(ids, replace(cfg, sampling="hotset"))
        self.assertEqual([r.arrival_time_s for r in first], [r.arrival_time_s for r in other])
        shuffle = generate_arrivals(ids, replace(cfg, count=20, sampling="shuffle"))
        self.assertEqual(len({r.prompt_id for r in shuffle}), 20)
        with self.assertRaises(ValueError):
            generate_arrivals(ids, replace(cfg, sampling="shuffle"))

    def test_catalog_preparation_deduplicates_and_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompts.sqlite"
            rows = [
                {
                    "prompt_id": "a",
                    "prompt_token_ids": [1, 2],
                    "output_token_ids": [3],
                    "output_length_source": "provided",
                },
                {"prompt_id": "b", "prompt_token_ids": [1, 2], "output_token_ids": [4]},
            ]
            stats = prepare_rows(rows, path)
            self.assertEqual(stats["accepted"], 1)
            self.assertEqual(stats["duplicates"], 1)
            with Catalog(path) as catalog:
                self.assertEqual(catalog.get("a").output_length, 1)
                self.assertEqual(catalog.get("a").prompt_token_ids, (1, 2))
            with self.assertRaises(FileExistsError):
                prepare_rows(rows, path)

    def test_first_pair_contains_no_target_response(self):
        row = {
            "conversation": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "later"},
            ]
        }
        messages, response = first_pair(row)
        self.assertEqual(response, "answer")
        self.assertEqual([m["role"] for m in messages], ["system", "user"])

    def test_predictions_are_causal_and_untouched_requests_use_fcfs(self):
        prompt = Prompt("p", (1,), 100)
        state = RequestState(Arrival("a", 0, "p"), prompt, 0, [])
        table = PredictionTable([Prediction("p", 0, 10), Prediction("p", 32, 1)])
        policy = Policy("predicted-srtf", table, 0, 0)
        self.assertEqual(policy.key(state, 0)[1], 1)
        state.emitted = 1
        self.assertEqual(policy.key(state, 1)[2], 9)
        state.emitted = 32
        self.assertEqual(table.latest("p", state.emitted - 1), (0, 10))
        state.emitted = 33
        self.assertEqual(table.latest("p", state.emitted - 1), (32, 1))
        with self.assertRaises(ValueError):
            PredictionTable([Prediction("p", 0, 1), Prediction("p", 0, 2)])

    def test_timing_profile_exact_point_and_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            work = BatchWork(0, 1, 0, 10, 1)
            path.write_text(
                json.dumps(
                    {
                        "hardware": "test",
                        "model": "test",
                        "points": [
                            {
                                "work": {
                                    "prefill_tokens": 0,
                                    "decode_tokens": 1,
                                    "prefill_attention_pairs": 0,
                                    "decode_context_tokens": 10,
                                    "sequences": 1,
                                },
                                "duration_s": 0.25,
                            }
                        ],
                    }
                )
            )
            timer = BatchTimer(TimingConfig(profile_path=str(path), prediction_s=0.01), 0)
            self.assertAlmostEqual(timer.duration(work, 2), 0.27)
        with self.assertRaises(ValueError):
            TimingConfig(fixed_s=math.nan)

    def test_atomic_write_does_not_replace_on_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "file.txt"
            path.write_text("original")
            with self.assertRaises(RuntimeError), atomic_text(path) as stream:
                stream.write("partial")
                raise RuntimeError("interrupted")
            self.assertEqual(path.read_text(), "original")

    def test_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            main(
                [
                    "demo",
                    "--output",
                    str(path / "demo"),
                    "--requests",
                    "20",
                    "--prompts",
                    "10",
                    "--events",
                ]
            )
            report = path / "demo/comparison/report.md"
            self.assertTrue(report.exists())
            summary = json.loads((path / "demo/comparison/fcfs-cache-on/summary.json").read_text())
            self.assertEqual(summary["unfinished_total"], 0)
            self.assertEqual(summary["requests_total"], 20)
            self.assertEqual(summary["kind"], "cpu_simulation")
            events = list(read_jsonl(path / "demo/comparison/fcfs-cache-on/events.jsonl"))
            self.assertTrue(any(e["event"] == "batch_start" for e in events))

    def test_randomized_capacity_and_token_accounting(self):
        rng = random.Random(123)
        for trial in range(20):
            prompts = {
                f"p{i}": Prompt(
                    f"p{i}",
                    tuple(range(i * 100, i * 100 + rng.randrange(1, 12))),
                    rng.randrange(1, 12),
                )
                for i in range(6)
            }
            arrivals = generate_arrivals(
                list(prompts), TrafficConfig(count=20, rate=1000, seed=trial)
            )
            cfg = SimulationConfig(
                policy=rng.choice(["fcfs", "round-robin", "las", "oracle-srtf"]),
                max_batched_tokens=rng.randrange(2, 12),
                max_sequences=rng.randrange(1, 5),
                max_running=5,
                prefill_chunk_size=3,
                kv_blocks=12,
                block_size=2,
                prefix_caching=bool(trial % 2),
                check_invariants=True,
            )
            result = Simulator(prompts.__getitem__, arrivals, cfg).run()
            self.assertTrue(all(r["status"] == "completed" for r in result.requests))
            self.assertTrue(all(r["emitted_tokens"] == r["output_length"] for r in result.requests))
