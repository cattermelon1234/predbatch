import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAS_TORCH = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "transformers", "safetensors")
)


def tiny_llama(layers):
    from transformers import LlamaConfig, LlamaModel

    config = LlamaConfig(
        vocab_size=32000,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        attn_implementation="sdpa",
    )
    return LlamaModel(config).eval()


def write_export(folder, keys, lengths, features, layer=None):
    """Minimal hidden-states.v1 export with a validation split only."""
    import numpy as np

    folder.mkdir()
    np.save(folder / "validation_last_token.npy", features.astype(np.float16))
    with (folder / "validation_labels.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["conversation_id", "message_index", "response_token_count"])
        for (conversation, index), length in zip(keys, lengths, strict=True):
            writer.writerow([conversation, index, int(length)])
    manifest = {
        "schema": "predbatch.vicuna.hidden-states.v1",
        "model": "m",
        "model_revision": "r",
        "hidden_size": features.shape[1],
        "splits": {
            "validation": {
                "rows": len(keys),
                "features": {"last_token": "validation_last_token.npy"},
                "labels": "validation_labels.csv",
            }
        },
    }
    if layer is not None:
        manifest["hidden_layer"] = layer
    (folder / "manifest.json").write_text(json.dumps(manifest))


def write_prepared(folder, splits):
    """Prepared inputs with one two-turn conversation per entry in `splits`."""
    from scripts.export_vicuna_lmsys import file_sha256

    folder.mkdir()
    with (folder / "inputs.jsonl").open("w") as stream:
        for index, split in enumerate(splits):
            rows = [
                {
                    "conversation_id": str(index),
                    "message_index": turn,
                    "split": split,
                    "prompt_token_count": 2 + 2 * turn,
                    "response_token_count": 10 * index + turn,
                    "redacted": False,
                }
                for turn in range(2)
            ]
            ids = [index + 1, 2, 3, 4]
            stream.write(json.dumps({"input_ids": ids, "rows": rows}) + "\n")
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "predbatch.vicuna.prepared.v1",
                "hidden_size": 2,
                "conversations": len(splits),
                "rows": {name: 2 * splits.count(name) for name in ("train", "validation")},
                "inputs_sha256": file_sha256(folder / "inputs.jsonl"),
            }
        )
    )


@unittest.skipUnless(importlib.util.find_spec("numpy") is not None, "requires NumPy")
class SplitSelectionTests(unittest.TestCase):
    def test_validation_only_extraction_skips_training_forward_passes(self):
        import numpy as np

        from scripts.build_vicuna_dataset import extract

        seen = []

        def states(batch):
            for job in batch:
                seen.append(job["rows"][0]["split"])
                first = job["input_ids"][0]
                yield np.array(
                    [[first, position] for position in range(len(job["input_ids"]))],
                    dtype=np.float16,
                )

        splits = ["train", "validation", "train", "train", "validation", "train", "validation"]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            write_prepared(folder / "prepared", splits)
            extract(folder / "prepared", folder / "full", 2, {}, states)
            seen.clear()
            calls = 0

            def fail_once(batch):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("simulated interruption")
                return states(batch)

            with self.assertRaisesRegex(RuntimeError, "simulated"):
                extract(
                    folder / "prepared", folder / "val", 1, {}, fail_once, splits=["validation"]
                )
            extract(folder / "prepared", folder / "val", 1, {}, states, splits=["validation"])
            self.assertNotIn("train", seen)
            self.assertEqual(len(seen), 4)  # first attempt's batch, then the remaining three
            manifest = json.loads((folder / "val" / "manifest.json").read_text())
            self.assertEqual(list(manifest["splits"]), ["validation"])
            self.assertEqual(manifest["extracted_splits"], ["validation"])
            self.assertEqual(
                {path.name for path in (folder / "val").iterdir()},
                {
                    "manifest.json",
                    "SHA256SUMS",
                    "progress.json",
                    "validation_labels.csv",
                    "validation_last_token.npy",
                },
            )
            for name in ("validation_labels.csv", "validation_last_token.npy"):
                self.assertEqual(
                    (folder / "val" / name).read_bytes(), (folder / "full" / name).read_bytes()
                )
            with self.assertRaisesRegex(ValueError, "Choose splits"):
                extract(folder / "prepared", folder / "bad", 1, {}, states, splits=["test"])


@unittest.skipUnless(HAS_TORCH, "requires torch, transformers, and safetensors")
class LayerHeadTests(unittest.TestCase):
    def test_truncated_encoder_matches_full_model_block_output_with_padding(self):
        import numpy as np
        import torch

        from scripts.build_vicuna_dataset import block_state_encoder, check_block_states

        torch.manual_seed(0)
        full = tiny_llama(4)
        truncated = tiny_llama(2)
        missing, _ = truncated.load_state_dict(full.state_dict(), strict=False)
        self.assertEqual(missing, [])
        truncated.norm = torch.nn.Identity()
        encode = block_state_encoder(truncated, "cpu")
        check_block_states(encode)
        jobs = [{"input_ids": [1, 5, 9, 13, 17, 21]}, {"input_ids": [1, 7, 11]}]
        states = list(encode(jobs))
        for job, actual in zip(jobs, states, strict=True):
            with torch.inference_mode():
                reference = full(
                    input_ids=torch.tensor([job["input_ids"]]), output_hidden_states=True
                ).hidden_states[2][0]
            self.assertEqual(actual.shape, (len(job["input_ids"]), 16))
            self.assertEqual(actual.dtype, np.float16)
            np.testing.assert_allclose(actual, reference.numpy(), rtol=1e-2, atol=1e-2)

    def test_extract_manifest_records_layer_only_when_requested(self):
        import numpy as np

        from scripts.build_vicuna_dataset import FINAL_CONVENTION, extract

        def states(batch):
            for job in batch:
                yield np.ones((len(job["input_ids"]), 2), dtype=np.float16)

        with tempfile.TemporaryDirectory() as folder:
            prepared = Path(folder) / "prepared"
            prepared.mkdir()
            rows = [
                {
                    "conversation_id": "a",
                    "message_index": 0,
                    "split": split,
                    "prompt_token_count": 2,
                    "response_token_count": 4,
                    "redacted": False,
                }
                for split in ("train", "validation")
            ]
            (prepared / "inputs.jsonl").write_text(
                "".join(json.dumps({"input_ids": [1, 2], "rows": [row]}) + "\n" for row in rows)
            )
            from scripts.export_vicuna_lmsys import file_sha256

            (prepared / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema": "predbatch.vicuna.prepared.v1",
                        "hidden_size": 2,
                        "conversations": 2,
                        "rows": {"train": 1, "validation": 1},
                        "inputs_sha256": file_sha256(prepared / "inputs.jsonl"),
                    }
                )
            )
            extract(prepared, Path(folder) / "final", 1, {}, states)
            extract(prepared, Path(folder) / "block20", 1, {}, states, layer=20)
            final = json.loads((Path(folder) / "final" / "manifest.json").read_text())
            block = json.loads((Path(folder) / "block20" / "manifest.json").read_text())
            self.assertNotIn("hidden_layer", final)
            self.assertEqual(final["feature_convention"], FINAL_CONVENTION)
            self.assertEqual(block["hidden_layer"], 20)
            self.assertIn("block 20", block["feature_convention"])

    def test_intermediate_layer_checkpoint_is_not_serving_contract_one(self):
        import numpy as np
        import torch
        from safetensors import safe_open

        from scripts.train_vicuna_full import save_head

        tensors = (torch.ones(3, 4), torch.zeros(3), torch.ones(1, 3), torch.zeros(1))
        data = (np.ones((2, 4), np.float16), np.array([12, 12], np.float32))
        with tempfile.TemporaryDirectory() as folder:
            for layer, contract in ((None, "1"), (20, "2")):
                path = Path(folder) / f"{layer}.safetensors"
                scores = save_head(path, tensors, data, data, torch.device("cpu"), layer)
                self.assertAlmostEqual(scores["validation"]["mae"], 0.0)
                with safe_open(str(path), framework="pt") as checkpoint:
                    metadata = checkpoint.metadata()
                self.assertEqual(metadata["contract_version"], contract)
                self.assertEqual(metadata.get("hidden_layer"), None if layer is None else "20")

    def test_compare_aligns_rows_and_supports_legacy_output_names(self):
        import numpy as np
        import torch
        from safetensors.torch import save_file

        from scripts.compare_vicuna_heads import compare

        rng = np.random.default_rng(0)
        keys = [(f"c{index // 3}", index % 3) for index in range(30)]
        lengths = rng.integers(1, 200, len(keys)).astype(np.float32)
        base_x = rng.normal(size=(30, 4))
        cand_x = rng.normal(size=(30, 6))
        shuffle = rng.permutation(30)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            write_export(folder / "base", keys, lengths, base_x)
            write_export(
                folder / "cand",
                [keys[i] for i in shuffle],
                lengths[shuffle],
                cand_x[shuffle],
                layer=20,
            )
            heads = {}
            for name, width, output in (("base", 4, 2), ("cand", 6, 3)):
                weights = {
                    "layers.0.weight": torch.randn(5, width),
                    "layers.0.bias": torch.randn(5),
                    f"layers.{output}.weight": torch.randn(1, 5) * 30,
                    f"layers.{output}.bias": torch.tensor([60.0]),
                }
                save_file(weights, folder / f"{name}.safetensors")
                heads[name] = weights
            result = compare(
                {"data": folder / "base", "checkpoint": folder / "base.safetensors"},
                {"data": folder / "cand", "checkpoint": folder / "cand.safetensors"},
                draws=50,
            )

            def expected(x, weights, output):
                features = torch.tensor(x, dtype=torch.float16).double()
                hidden = (features @ weights["layers.0.weight"].double().T).add(
                    weights["layers.0.bias"].double()
                )
                values = hidden.relu() @ weights[f"layers.{output}.weight"].double().T
                values = values[:, 0] + weights[f"layers.{output}.bias"].double()
                return np.maximum(values.numpy(), 0)

            for name, x, output in (("baseline", base_x, 2), ("candidate", cand_x, 3)):
                estimate = expected(x, heads["base" if output == 2 else "cand"], output)
                self.assertAlmostEqual(
                    result[name]["mae"], float(np.abs(estimate - lengths).mean()), places=6
                )
            self.assertEqual(result["candidate"]["hidden_layer"], 20)
            self.assertEqual(result["candidate_minus_baseline_absolute_error"]["conversations"], 10)

            write_export(folder / "short", keys[:-1], lengths[:-1], base_x[:-1])
            with self.assertRaisesRegex(ValueError, "different turns"):
                compare(
                    {"data": folder / "base", "checkpoint": folder / "base.safetensors"},
                    {"data": folder / "short", "checkpoint": folder / "base.safetensors"},
                )


if __name__ == "__main__":
    unittest.main()
