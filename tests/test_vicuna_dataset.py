import unittest

from scripts.export_vicuna_lmsys import prompt_token_hash, render_prompt
from scripts.prepare_vicuna_dataset import prepare_conversation
from test_vicuna_export import FakeConversation, FakeTokenizer


class DatasetPreparationTests(unittest.TestCase):
    def test_every_turn_uses_only_its_prefix_and_benchmark_group_is_held_out(self):
        tokenizer = FakeTokenizer()
        messages = [
            {"role": "system", "content": "Custom system"},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First reply"},
            {"role": "user", "content": "Second question"},
            {"role": "assistant", "content": "Second reply"},
            {"role": "user", "content": "Unanswered"},
        ]
        first_prompt = render_prompt(messages[:2], FakeConversation)
        first_ids = tokenizer.encode(first_prompt)
        holdout = ({"benchmark-id"}, {prompt_token_hash(first_ids)})
        job, skipped = prepare_conversation(
            {"conversation_id": "duplicate-id", "conversation": messages, "redacted": False},
            tokenizer, FakeConversation, 1024, holdout,
        )
        self.assertEqual(job["input_ids"][:len(first_ids)], first_ids)
        packed = "".join(chr(i) for i in job["input_ids"][1:])
        self.assertIn("ASSISTANT: First reply USER: Second question ASSISTANT:", packed)
        self.assertNotIn("Second reply", packed)
        self.assertEqual([row["message_index"] for row in job["rows"]], [1, 3])
        self.assertEqual([row["response_token_count"] for row in job["rows"]], [11, 12])
        self.assertEqual([row["split"] for row in job["rows"]], ["test", "test"])
        self.assertEqual(skipped, [{"message_index": 5, "reason": "no_recorded_response"}])
