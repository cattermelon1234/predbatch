import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.export_vicuna_lmsys import export_rows, render_prompt, split_for


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


class FakeConversation:
    roles = ("USER", "ASSISTANT")

    def __init__(self):
        self.system = "DEFAULT SYSTEM"
        self.messages = []

    def set_system_message(self, message):
        self.system = message

    def append_message(self, role, message):
        self.messages.append((role, message))

    def get_prompt(self):
        return (
            self.system
            + " "
            + " ".join(role + ":" + (" " + text if text else "") for role, text in self.messages)
        )


class FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        return ([1] if add_special_tokens else []) + [ord(c) for c in text]


def row(identifier, question="hello", system=None):
    messages = [{"role": "system", "content": system}] if system is not None else []
    messages.extend(
        [
            {"role": "user", "content": question},
            {"role": "assistant", "content": "PRIVATE HISTORICAL ANSWER"},
            {"role": "user", "content": "LATER TURN"},
        ]
    )
    return {
        "conversation_id": identifier,
        "conversation": messages,
        "redacted": False,
        "language": "English",
        "model": "vicuna-13b",
    }


class VicunaExportTests(unittest.TestCase):
    def test_script_runs_outside_repository_without_installing_a_package(self):
        script = Path(__file__).resolve().parents[1] / "scripts/export_vicuna_lmsys.py"
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, "-I", str(script), "--help"],
                cwd=folder,
                capture_output=True,
                text=True,
                check=True,
            )
        self.assertIn("--output-budget", result.stdout)

    def test_formatting_retains_system_and_generation_prefix(self):
        text = render_prompt(
            [{"role": "system", "content": "custom system"}, {"role": "user", "content": "hello"}],
            FakeConversation,
        )
        self.assertEqual(text, "custom system USER: hello ASSISTANT:")

    def test_export_excludes_answers_deduplicates_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompts.jsonl"
            result = export_rows(
                [row("a"), row("duplicate"), row("b", "another")],
                path,
                tokenizer=FakeTokenizer(),
                conversation_factory=FakeConversation,
                count=10,
                split="all",
                output_budget=10,
                max_context=100,
            )
            records = list(read_jsonl(path))
            self.assertEqual(result["statistics"]["accepted"], 2)
            self.assertEqual(result["statistics"]["duplicates"], 1)
            self.assertTrue(
                all(
                    "PRIVATE HISTORICAL ANSWER" not in r["prompt"]
                    and "LATER TURN" not in r["prompt"]
                    for r in records
                )
            )
            self.assertTrue(all(r["prompt"].endswith("ASSISTANT:") for r in records))
            self.assertTrue(all(r["input_tokens"] == len(r["prompt"]) + 1 for r in records))
            metadata = json.loads(Path(str(path) + ".meta.json").read_text())
            self.assertEqual(metadata["prompts_sha256"], result["prompts_sha256"])
            with self.assertRaises(FileExistsError):
                export_rows(
                    [], path, tokenizer=FakeTokenizer(), conversation_factory=FakeConversation
                )

    def test_output_budget_filter_preserves_prompt_instead_of_truncating(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompts.jsonl"
            result = export_rows(
                [row("long", "x" * 200), row("short")],
                path,
                tokenizer=FakeTokenizer(),
                conversation_factory=FakeConversation,
                split="all",
                output_budget=10,
                max_context=100,
            )
            self.assertEqual(result["statistics"]["context_filtered"], 1)
            self.assertEqual(list(read_jsonl(path))[0]["prompt_id"], "short:0")

    def test_any_turn_uses_prior_history_and_first_prompt_split(self):
        record = row("a", system="system")
        record["conversation"].append({"role": "assistant", "content": "CURRENT TARGET"})
        spanish = {**record, "conversation_id": "b", "language": "Spanish"}
        other_model = {**record, "conversation_id": "c", "model": "gpt-4"}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompts.jsonl"
            result = export_rows(
                [spanish, other_model, record],
                path,
                tokenizer=FakeTokenizer(),
                conversation_factory=FakeConversation,
                split="all",
            )
            first, later = read_jsonl(path)
            self.assertEqual(result["statistics"]["source_filtered"], 2)
            self.assertEqual([first["prompt_id"], later["prompt_id"]], ["a:1", "a:3"])
            self.assertEqual(later["split"], split_for(first["prompt_token_sha256"]))
            self.assertIn("ASSISTANT: PRIVATE HISTORICAL ANSWER USER: LATER TURN", later["prompt"])
            self.assertNotIn("CURRENT TARGET", later["prompt"])

    def test_test_split_is_deterministic_and_keeps_only_test_records(self):
        rows = [row(str(i), f"question {i}") for i in range(100)]
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"{i}.jsonl" for i in range(2)]
            for path in paths:
                export_rows(
                    rows,
                    path,
                    tokenizer=FakeTokenizer(),
                    conversation_factory=FakeConversation,
                    count=3,
                    split="test",
                    output_budget=10,
                    max_context=100,
                )
            self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())
            self.assertEqual(len(list(read_jsonl(paths[0]))), 3)
            self.assertTrue(all(r["split"] == "test" for r in read_jsonl(paths[0])))

    def test_empty_export_does_not_leave_a_partial_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompts.jsonl"
            with self.assertRaises(ValueError):
                export_rows(
                    [], path, tokenizer=FakeTokenizer(), conversation_factory=FakeConversation
                )
            self.assertFalse(path.exists())

    @unittest.skipUnless(importlib.util.find_spec("numpy") is not None, "requires NumPy")
    def test_dataset_resume_retains_turn_and_label_alignment(self):
        import numpy as np

        from scripts.build_vicuna_dataset import extract, jobs, prepare

        def states(batch):
            for job in batch:
                yield np.arange(len(job["input_ids"]), dtype=np.float16)[:, None]

        conversations = [row(str(index), question=f"question {index}") for index in range(40)]
        for record in conversations:
            record["conversation"].append({"role": "assistant", "content": "yes"})
        with tempfile.TemporaryDirectory() as folder:
            prepared, output = Path(folder) / "prepared", Path(folder) / "features"
            prepare(
                conversations, prepared, FakeTokenizer(), FakeConversation, hidden_size=1, limit=0
            )
            self.assertEqual(
                {path.name for path in prepared.iterdir()}, {"inputs.jsonl", "manifest.json"}
            )
            identifiers = [int(job["rows"][0]["conversation_id"]) for job in jobs(prepared)]
            self.assertEqual(identifiers, sorted(identifiers))
            calls = 0

            def fail_once(batch):
                nonlocal calls
                calls += 1
                if calls == 10:
                    raise RuntimeError("simulated interruption")
                return states(batch)

            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                extract(prepared, output, 1, {}, fail_once)
            partial = output.with_name("features.partial")
            self.assertEqual(
                json.loads((partial / "progress.json").read_text())["conversations"], 8
            )
            with self.assertRaisesRegex(ValueError, "same inputs, features"):
                extract(prepared, output, 1, {}, states, ("mean_pool",))
            extract(prepared, output, 1, {}, states)
            extract(prepared, output, 1, {}, states)
            self.assertEqual(
                {path.name for path in output.glob("*.npy")},
                {"train_last_token.npy", "validation_last_token.npy"},
            )
            expected = [record for job in jobs(prepared) for record in job["rows"]]
            for split in ("train", "validation"):
                selected = [record for record in expected if record["split"] == split]
                with (output / f"{split}_labels.csv").open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                actual = np.load(output / f"{split}_last_token.npy")
                self.assertEqual(len(rows), len(selected))
                self.assertEqual(
                    [item["conversation_id"] for item in rows],
                    [item["conversation_id"] for item in selected],
                )
                np.testing.assert_array_equal(
                    actual[:, 0], [item["prompt_token_count"] - 1 for item in selected]
                )

            optional = Path(folder) / "optional"
            features = ("mean_pool", "last8_pool", "last32_pool", "last64_hidden_states")
            extract(prepared, optional, 4, {}, states, features)
            self.assertEqual(
                {path.name for path in optional.glob("*.npy")},
                {f"{split}_{name}.npy" for split in ("train", "validation") for name in features},
            )
            for split in ("train", "validation"):
                lengths = [row["prompt_token_count"] for row in expected if row["split"] == split]
                tail = np.load(optional / f"{split}_last64_hidden_states.npy")
                self.assertEqual(tail.shape, (len(lengths), 64, 1))
                for index, length in enumerate(lengths):
                    values = np.arange(length, dtype=np.float16)[-64:]
                    np.testing.assert_array_equal(
                        tail[index, :, 0], np.pad(values, (64 - len(values), 0))
                    )
                for name, window in (("mean_pool", None), ("last8_pool", 8), ("last32_pool", 32)):
                    actual = np.load(optional / f"{split}_{name}.npy")[:, 0]
                    expected_means = [
                        (max(0, length - (window or length)) + length - 1) / 2 for length in lengths
                    ]
                    np.testing.assert_array_equal(actual, expected_means)
