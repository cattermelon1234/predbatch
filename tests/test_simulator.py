import unittest
from dataclasses import replace

from predbatch.metrics import summarize
from predbatch.policies import Prediction, PredictionTable
from predbatch.schema import Arrival, Prompt
from predbatch.simulator import SimulationConfig, Simulator
from predbatch.timing import TimingConfig

CONSTANT = TimingConfig(
    fixed_s=1,
    prefill_token_s=0,
    decode_token_s=0,
    prefill_attention_pair_s=0,
    decode_context_token_s=0,
)
BASE = SimulationConfig(
    max_batched_tokens=8,
    max_sequences=2,
    max_running=2,
    prefill_chunk_size=8,
    kv_blocks=32,
    block_size=2,
    prefix_caching=False,
    check_invariants=True,
)


def run(prompts, arrivals, config=BASE, timing=CONSTANT, predictions=None, events=None):
    lookup = {p.prompt_id: p for p in prompts}
    return Simulator(
        lookup.__getitem__,
        arrivals,
        config,
        timing,
        predictions,
        events.append if events is not None else None,
    ).run()


class SimulatorTests(unittest.TestCase):
    def test_hand_computed_prefill_and_decode(self):
        result = run([Prompt("p", (1, 2, 3), 3)], [Arrival("r", 0, "p")])
        row = result.requests[0]
        self.assertEqual(row["first_token_s"], 1)
        self.assertEqual(row["finish_s"], 3)
        self.assertEqual(row["tpot_s"], 1)
        self.assertEqual(result.counters["prefill_tokens_executed"], 3)
        self.assertEqual(result.counters["decode_tokens_executed"], 2)
        summary = summarize(result)
        self.assertEqual(summary["requests_per_s"], 1 / 3)
        self.assertEqual(summary["output_tokens_per_s"], 1)

    def test_arrival_mid_batch_cannot_join_inflight_work(self):
        events = []
        result = run(
            [Prompt("p", (1,), 1)], [Arrival("a", 0, "p"), Arrival("b", 0.2, "p")], events=events
        )
        self.assertEqual([r["first_scheduled_s"] for r in result.requests], [0, 1])
        self.assertEqual([r["finish_s"] for r in result.requests], [1, 2])
        self.assertEqual(
            [e["request_ids"] for e in events if e["event"] == "batch_start"], [["a"], ["b"]]
        )

    def test_chunked_prefill_and_continuous_batching(self):
        result = run(
            [Prompt("p", tuple(range(5)), 2)],
            [Arrival("r", 0, "p")],
            replace(BASE, prefill_chunk_size=2),
        )
        self.assertEqual(result.requests[0]["first_token_s"], 3)
        self.assertEqual(result.requests[0]["finish_s"], 4)

    def test_prefix_cache_saves_work_but_computes_last_prompt_token(self):
        prompts = [Prompt("p", (1, 2, 3, 4), 1)]
        arrivals = [Arrival("a", 0, "p"), Arrival("b", 2, "p")]
        off = run(prompts, arrivals)
        on = run(prompts, arrivals, replace(BASE, prefix_caching=True))
        self.assertEqual(off.counters["prefill_tokens_executed"], 8)
        self.assertEqual(on.counters["prefill_tokens_executed"], 6)
        self.assertEqual(on.requests[1]["cached_tokens"], 2)
        self.assertEqual(on.requests[1]["first_token_s"], 3)

    def test_generated_tokens_can_be_reused_by_later_prompt(self):
        prompts = [Prompt("p", (1, 2), 3, (3, 4, 5)), Prompt("q", (1, 2, 3, 4, 9), 1)]
        result = run(
            prompts,
            [Arrival("a", 0, "p"), Arrival("b", 4, "q")],
            replace(BASE, prefix_caching=True),
        )
        self.assertEqual(result.requests[1]["cached_tokens"], 4)

    def test_no_contention_order_does_not_change_completion(self):
        prompts = [Prompt("p", (1,), 3), Prompt("q", (2,), 1)]
        arrivals = [Arrival("a", 0, "p"), Arrival("b", 0, "q")]
        fcfs = run(prompts, arrivals)
        oracle = run(prompts, arrivals, replace(BASE, policy="oracle-srtf"))
        self.assertEqual(
            [r["finish_s"] for r in fcfs.requests], [r["finish_s"] for r in oracle.requests]
        )

    def test_oracle_improves_short_job_under_contention_and_preserves_work(self):
        prompts = [Prompt("long", (1,), 5), Prompt("short", (2,), 1)]
        arrivals = [Arrival("a", 0, "long"), Arrival("b", 0, "short")]
        cfg = replace(BASE, max_sequences=1, max_running=1)
        fcfs = run(prompts, arrivals, cfg)
        oracle = run(prompts, arrivals, replace(cfg, policy="oracle-srtf"))
        self.assertLess(oracle.requests[1]["finish_s"], fcfs.requests[1]["finish_s"])
        self.assertEqual(fcfs.counters["simulated_end_s"], oracle.counters["simulated_end_s"])
        self.assertEqual(sum(r["emitted_tokens"] for r in oracle.requests), 6)

    def test_memory_pressure_preempts_and_recomputes_without_losing_outputs(self):
        prompts = [Prompt("p", (1, 2, 3), 4), Prompt("q", (5, 6, 7), 4)]
        arrivals = [Arrival("a", 0, "p"), Arrival("b", 0, "q")]
        result = run(prompts, arrivals, replace(BASE, kv_blocks=4, block_size=2))
        self.assertTrue(all(r["status"] == "completed" for r in result.requests))
        self.assertGreater(sum(r["preemptions"] for r in result.requests), 0)
        self.assertGreater(sum(r["recomputed_tokens"] for r in result.requests), 0)
        self.assertEqual(sum(r["emitted_tokens"] for r in result.requests), 8)

    def test_predictor_future_checkpoint_not_used_or_charged_early(self):
        table = PredictionTable([Prediction("p", 0, 3), Prediction("p", 2, 1)])
        cfg = replace(BASE, policy="predicted-srtf")
        result = run(
            [Prompt("p", (1,), 3)],
            [Arrival("a", 0, "p")],
            cfg,
            replace(CONSTANT, prediction_s=0.5),
            table,
        )
        self.assertEqual(result.requests[0]["first_token_s"], 1.5)
        self.assertEqual(result.requests[0]["finish_s"], 4)
        self.assertEqual(result.counters["prediction_updates"], 2)

    def test_cutoff_reports_unfinished_and_does_not_complete_inflight_batch(self):
        result = run(
            [Prompt("p", (1,), 4)],
            [Arrival("a", 0, "p"), Arrival("b", 9, "p")],
            replace(BASE, stop_at_s=1.5),
        )
        self.assertEqual(result.requests[0]["emitted_tokens"], 1)
        self.assertEqual(result.requests[1]["emitted_tokens"], 0)
        self.assertEqual(summarize(result)["unfinished_total"], 2)

    def test_measurement_window_counts_tokens_and_completions_separately(self):
        result = run(
            [Prompt("p", (1,), 3)], [Arrival("a", 0, "p")], replace(BASE, measurement_end_s=2.5)
        )
        summary = summarize(result)
        self.assertEqual(summary["completed_in_arrival_cohort"], 1)
        self.assertEqual(summary["completed_in_window"], 0)
        self.assertEqual(summary["output_tokens_per_s"], 2 / 2.5)

    def test_impossible_request_and_duplicate_ids_are_rejected(self):
        prompt = Prompt("p", (1, 2), 5)
        with self.assertRaises(ValueError):
            run([prompt], [Arrival("a", 0, "p")], replace(BASE, kv_blocks=1))
        with self.assertRaises(ValueError):
            run([prompt], [Arrival("a", 0, "p"), Arrival("a", 1, "p")])

    def test_explicit_future_window_includes_idle_time_and_last_completion(self):
        result = run(
            [Prompt("p", (1,), 1)], [Arrival("a", 0, "p")], replace(BASE, measurement_end_s=10)
        )
        summary = summarize(result)
        self.assertEqual(summary["measurement"]["duration_s"], 10)
        self.assertEqual(summary["completed_in_window"], 1)
        self.assertEqual(summary["requests_per_s"], 0.1)
