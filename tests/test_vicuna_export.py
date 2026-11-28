import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.export_vicuna_lmsys import export_rows, render_prompt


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
    return {"conversation_id": identifier, "conversation": messages}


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
