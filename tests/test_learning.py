"""Optional local tiny-model integration; no network or downloaded weights."""

import argparse
import importlib.util
import json
import math
import sqlite3
import tempfile
import unittest
from pathlib import Path

from predbatch.catalog import Catalog
from predbatch.io import read_jsonl
from predbatch.schema import Prompt

AVAILABLE = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "transformers", "tokenizers")
)


@unittest.skipUnless(AVAILABLE, "optional torch/transformers dependencies are not installed")
class LearningTests(unittest.TestCase):
    def test_local_model_collection_training_and_prediction(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

        from predbatch.learning import collect, predict, train

        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model_path = root / "model"
            vocabulary = {
                "[PAD]": 0,
                "[BOS]": 1,
                "[EOS]": 2,
                "hello": 3,
                "world": 4,
                "a": 5,
                "b": 6,
                "c": 7,
            }
            backend = Tokenizer(WordLevel(vocabulary, unk_token="[PAD]"))
            backend.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=backend, pad_token="[PAD]", bos_token="[BOS]", eos_token="[EOS]"
            )
            tokenizer.chat_template = (
                "{% for message in messages %}{{ message['content'] }} {% endfor %}"
            )
            tokenizer.save_pretrained(model_path)
            model = GPT2LMHeadModel(
                GPT2Config(
                    vocab_size=8,
                    n_positions=64,
                    n_embd=16,
                    n_layer=2,
                    n_head=2,
                    bos_token_id=1,
                    eos_token_id=2,
                    pad_token_id=0,
                )
            )
            model.save_pretrained(model_path)
            catalog_path = root / "input.sqlite"
            with Catalog(catalog_path, create=True) as catalog:
                for i, (word, split) in enumerate(
                    zip(
                        ("world", "a", "b", "c"),
                        ("train", "train", "validation", "test"),
                        strict=True,
                    )
                ):
                    messages = [{"role": "user", "content": f"hello {word}"}]
                    inputs = tuple(
                        tokenizer.apply_chat_template(
                            messages, tokenize=True, add_generation_prompt=True
                        )
                    )
                    catalog.add(
                        Prompt(
                            f"p{i}",
                            inputs,
                            1,
                            (),
                            split,
                            f"c{i}",
                            "provided",
                            {"messages": messages},
                        )
                    )
                catalog.commit()
            collection = root / "collection"
            metadata = collect(
                argparse.Namespace(
                    catalog=catalog_path,
                    model=str(model_path),
                    revision="main",
                    output=collection,
                    device="cpu",
                    dtype="float32",
                    layers="-1,-2",
                    max_output=4,
                    checkpoint_stride=1,
                    limit=4,
                    split="all",
                    seed=7,
                )
            )
            self.assertTrue(metadata["complete"])
            self.assertEqual(metadata["prompts"], 4)
            with (
                Catalog(collection / "catalog.sqlite") as catalog,
                sqlite3.connect(collection / "features.sqlite") as db,
            ):
                for prompt_id, position, remaining in db.execute(
                    "SELECT prompt_id, position, remaining FROM features"
                ):
                    self.assertEqual(position + remaining, catalog.get(prompt_id).output_length)
            trained = train(
                argparse.Namespace(
                    features=collection / "features.sqlite",
                    output=root / "head",
                    epochs=2,
                    batch_size=2,
                    width=8,
                    learning_rate=0.001,
                    seed=7,
                )
            )
            self.assertTrue(math.isfinite(trained["best_validation_mae_tokens"]))
            report = predict(
                argparse.Namespace(
                    features=collection / "features.sqlite",
                    head=root / "head/head.pt",
                    output=root / "predictions.jsonl",
                    split="test",
                )
            )
            self.assertGreater(report["checkpoints"], 0)
            rows = list(read_jsonl(root / "predictions.jsonl"))
            self.assertEqual({row["prompt_id"] for row in rows}, {"p3"})
            self.assertTrue(all(0 <= row["remaining_tokens"] <= 4 for row in rows))
            self.assertEqual(
                json.loads((collection / "collection.json").read_text())["decoding"], "greedy"
            )
