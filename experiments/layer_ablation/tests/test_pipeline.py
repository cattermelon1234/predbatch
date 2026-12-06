"""Exercise source reuse, real layer hooks, recovery, and the matched model grid."""

import csv
from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors import safe_open
from transformers import LlamaConfig, LlamaModel

from experiments.layer_ablation.common import (
    feature_matrix,
    load_features,
    read_jobs,
    read_json,
    read_rows,
    write_json,
)
from experiments.layer_ablation.evaluate import evaluate, paired_interval
from experiments.layer_ablation.extract import BoundaryEncoder, extract_features
from experiments.layer_ablation.prepare import (
    discover,
    prepare_subset,
    recover_jobs,
    select_jobs,
    source_label_jobs,
)
from experiments.layer_ablation.train import CHECKPOINT_CONTRACT, ridge_coefficients, train_grid
from scripts.build_vicuna_dataset import LABELS, prepare


class Tokenizer:
    def encode(self, text, add_special_tokens=True):
        return ([1] if add_special_tokens else []) + [ord(character) for character in text]


class Conversation:
    roles = ("USER", "ASSISTANT")

    def __init__(self):
        self.system = "System"
        self.messages = []

    def set_system_message(self, text):
        self.system = text

    def append_message(self, role, text):
        self.messages.append((role, text))

    def get_prompt(self):
        return (
            self.system
            + " "
            + " ".join(role + ":" + (" " + text if text else "") for role, text in self.messages)
        )


@pytest.fixture
def original(tmp_path):
    records = [
        {
            "conversation_id": f"c{i}",
            "language": "English",
            "model": "vicuna-13b",
            "redacted": False,
            "conversation": [
                {"role": "user", "content": f"Question {i}"},
                {"role": "assistant", "content": "Answer " + "x" * (i % 9 + 1)},
                {"role": "user", "content": "Why?"},
                {"role": "assistant", "content": "Because " + "y" * (i % 7 + 1)},
            ],
        }
        for i in range(160)
    ]
    path = tmp_path / "original"
    prepare(records, path, Tokenizer(), Conversation, hidden_size=16, limit=0)
    return path, records


@pytest.fixture
def subset(tmp_path, original):
    path = tmp_path / "subset"
    prepare_subset(path, 20, 42, prepared=original[0])
    return path


@pytest.fixture
def encoder():
    torch.manual_seed(123)
    config = LlamaConfig(
        vocab_size=256,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
    )
    config._attn_implementation = "sdpa"
    return BoundaryEncoder(LlamaModel(config), (0, 1, 2, 3, 4), "cpu")


def test_reuses_exact_rows_and_original_holdout_membership(tmp_path, original, subset):
    original_jobs = {job["rows"][0]["conversation_id"]: job for job in read_jobs(original[0])}
    owners = {}
    for job in read_jobs(subset):
        identifier = job["rows"][0]["conversation_id"]
        original_job = original_jobs[identifier]
        assert job["input_ids"] == original_job["input_ids"]
        for row, source in zip(job["rows"], original_job["rows"], strict=True):
            assert row["source_split"] == source["split"]
            assert row["message_index"] == source["message_index"]
            assert row["prompt_token_count"] == source["prompt_token_count"]
            assert row["response_token_count"] == source["response_token_count"]
            assert (row["split"] == "train") == (source["split"] == "train")
            assert owners.setdefault(identifier, row["split"]) == row["split"]
    assert read_json(subset / "manifest.json")["conversations"] == {
        "train": 16,
        "validation": 2,
        "test": 2,
    }
    repeated = tmp_path / "repeated"
    prepare_subset(repeated, 20, 42, prepared=original[0])
    assert (repeated / "inputs.jsonl").read_bytes() == (subset / "inputs.jsonl").read_bytes()
    assert discover([tmp_path]) == [("prepared", original[0])]


def test_labels_only_recovery_verifies_original_boundaries(tmp_path, original):
    path, records = original
    labels = tmp_path / "labels"
    labels.mkdir()
    manifest = read_json(path / "manifest.json")
    manifest["schema"] = "predbatch.vicuna.hidden-states.v1"
    manifest["splits"] = {}
    jobs = list(read_jobs(path))
    for split in ("train", "validation"):
        filename = f"{split}_labels.csv"
        with (labels / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, LABELS)
            writer.writeheader()
            writer.writerows(row for job in jobs for row in job["rows"] if row["split"] == split)
        manifest["splits"][split] = {"labels": filename}
    write_json(labels / "manifest.json", manifest)
    selected = select_jobs(
        source_label_jobs(labels, manifest), {"train": 16, "validation": 2, "test": 2}, 42
    )
    recovered = recover_jobs(selected, iter(records), Tokenizer(), Conversation)
    assert all(job["input_ids"] for job in recovered)
    selected[0]["rows"][0]["response_token_count"] += 1
    with pytest.raises(ValueError, match="labels/boundaries differ"):
        recover_jobs(selected, iter(records), Tokenizer(), Conversation)
    output = tmp_path / "from-labels"
    with patch(
        "experiments.layer_ablation.prepare.hf_dependencies",
        return_value=(iter(records), Tokenizer(), Conversation),
    ):
        prepare_subset(output, 20, 42, source_data=labels)
    assert read_json(output / "manifest.json")["source"]["mode"] == "existing_labels_recovered"


def test_missing_sources_do_not_silently_download_fresh_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="No supported original training artifacts"):
        prepare_subset(tmp_path / "missing", 100, 42)
    assert not (tmp_path / "missing").exists()


def test_explicit_fresh_fallback_keeps_global_test_conversations_out(tmp_path, original):
    class Stream:
        def shuffle(self, seed, buffer_size):
            assert seed == 42 and buffer_size == 1000
            return iter(original[1])

    output = tmp_path / "fresh"
    with patch(
        "experiments.layer_ablation.prepare.hf_dependencies",
        return_value=(Stream(), Tokenizer(), Conversation),
    ):
        prepare_subset(output, 20, 42, fresh=True)
    manifest = read_json(output / "manifest.json")
    assert manifest["source"]["mode"] == "fresh_hf"
    assert manifest["conversations"] == {"train": 16, "validation": 2, "test": 2}
    assert all(row["source_split"] in {"train", "validation"} for row in read_rows(output))


def test_real_hooks_match_model_states_and_preserve_causal_prefixes(encoder):
    jobs = [
        {"input_ids": [1, 3, 5, 7], "rows": [{"prompt_token_count": 2}, {"prompt_token_count": 4}]},
        {"input_ids": [1, 9], "rows": [{"prompt_token_count": 2}]},
    ]
    captured = encoder(jobs)
    with torch.inference_mode():
        result = encoder.model(
            input_ids=torch.tensor([[1, 3, 5, 7], [1, 9, 0, 0]]),
            attention_mask=torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]),
            use_cache=False,
            output_hidden_states=True,
        )
    for layer, values in captured.items():
        expected = result.hidden_states[layer][[0, 0, 1], [1, 3, 1]].half().numpy()
        np.testing.assert_array_equal(values, expected)
    encoder.check_causality()
    assert not encoder.model.norm._forward_hooks
    with pytest.raises(ValueError, match="outside"):
        encoder([{"input_ids": [1], "rows": [{"prompt_token_count": 2}]}])


def test_extraction_resume_and_contract_rejection(tmp_path, subset, encoder):
    output = tmp_path / "features"
    calls = 0

    def interrupted(batch):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("interrupted")
        return encoder(batch)

    with pytest.raises(RuntimeError, match="interrupted"):
        extract_features(subset, output, encoder.layers, 2, interrupted, {"test": True}, depth=4)
    assert read_json(tmp_path / "features.partial/progress.json")["conversations"] == 4
    with pytest.raises(ValueError, match="identical inputs"):
        extract_features(subset, output, (0, 4), 2, encoder, {"test": True}, depth=4)
    extract_features(subset, output, encoder.layers, 2, encoder, {"test": True}, depth=4)
    manifest, rows = load_features(output)
    direct = encoder(list(read_jobs(subset)))
    for layer in encoder.layers:
        np.testing.assert_array_equal(feature_matrix(output, manifest, layer), direct[layer])
    assert rows == read_rows(subset)
    extract_features(subset, output, encoder.layers, 2, encoder, {"test": True}, depth=4)
    (subset / "rows.csv").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        extract_features(subset, tmp_path / "changed", encoder.layers, 2, encoder, {}, depth=4)


def test_ridge_matches_closed_form_and_handles_constant_features():
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(30, 12)), rng.normal(size=30)
    expected = np.linalg.solve(x.T @ x + 0.01 * len(y) * np.eye(x.shape[1]), x.T @ y)
    np.testing.assert_allclose(ridge_coefficients(x, y), expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(ridge_coefficients(np.zeros_like(x), y), np.zeros(12))


def test_complete_grid_freezes_test_and_exports_reloadable_heads(tmp_path, subset, encoder):
    features, models, evaluation = (
        tmp_path / "features",
        tmp_path / "models",
        tmp_path / "evaluation",
    )
    extract_features(subset, features, encoder.layers, 2, encoder, {}, depth=4)
    train_grid(
        features,
        models,
        layers=encoder.layers,
        device="cpu",
        epochs=2,
        patience=2,
        batch_size=16,
    )
    manifest = read_json(models / "manifest.json")
    assert len(manifest["artifacts"]) == 36
    assert sum(item["model"] == "prompt_length" for item in manifest["artifacts"]) == 1
    assert manifest["feature_diagnostics"]["0"]["constant_feature_fraction"] == 1
    assert not (models / "test_summary.csv").exists()
    for info in manifest["artifacts"]:
        with safe_open(
            str(models / info["checkpoint"]), framework="pt", device="cpu"
        ) as checkpoint:
            assert checkpoint.metadata()["contract_version"] == CHECKPOINT_CONTRACT
    evaluate(features, models, evaluation, draws=20, plots=True)
    assert (evaluation / "comparison.png").stat().st_size > 100
    assert (evaluation / "comparison.svg").stat().st_size > 100
    with (evaluation / "test_summary.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 16
    assert (
        read_json(evaluation / "evaluation.json")["configuration_selected_on_validation"]
        == manifest["selected_configuration"]
    )
    document = read_json(features / "manifest.json")
    document["layers"]["0"]["sha256"] = "wrong"
    write_json(features / "manifest.json", document)
    with pytest.raises(ValueError, match="manifests differ"):
        evaluate(features, models, tmp_path / "wrong-data", draws=2, plots=False)


def test_paired_bootstrap_resamples_complete_conversations():
    result = paired_interval(np.array([-5.0, -5.0, -5.0]), ["a", "a", "b"], draws=50)
    assert result["conversations"] == 2
    assert result["mae_delta"] == result["mae_delta_ci_low"] == result["mae_delta_ci_high"] == -5


def test_raw_final_captures_the_block_output_before_rmsnorm(encoder):
    raw = BoundaryEncoder(encoder.model, (4,), "cpu", raw_final=True)
    jobs = [{"input_ids": [1, 3, 5, 7], "rows": [{"prompt_token_count": 3}]}]
    unnormalized = raw(jobs)[4]
    normalized = encoder(jobs)[4]
    assert not np.allclose(unnormalized, normalized)
    with torch.inference_mode():
        renormalized = encoder.model.norm(torch.tensor(unnormalized, dtype=torch.float32))
    np.testing.assert_allclose(renormalized.numpy(), normalized, rtol=1e-2, atol=1e-2)
    raw.check_causality()


def test_delta_sets_train_against_layer_20_and_require_raw_extraction(tmp_path, subset):
    from experiments.layer_ablation.delta import FEATURE_SETS, run

    torch.manual_seed(7)
    config = LlamaConfig(
        vocab_size=256,
        hidden_size=16,
        intermediate_size=8,
        num_hidden_layers=40,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    config._attn_implementation = "sdpa"
    model = LlamaModel(config)
    main, raw = tmp_path / "features", tmp_path / "raw"
    extract_features(
        subset, main, (0, 10, 20, 30, 40), 2, BoundaryEncoder(model, (0, 10, 20, 30, 40), "cpu"), {}
    )
    extract_features(
        subset,
        raw,
        (20, 40),
        2,
        BoundaryEncoder(model, (20, 40), "cpu", raw_final=True),
        {},
        raw_final=True,
    )
    raw_manifest, _ = load_features(raw)
    main_manifest, _ = load_features(main)
    assert raw_manifest["layers"]["40"]["convention"] == "post_block_residual"
    np.testing.assert_array_equal(
        feature_matrix(raw, raw_manifest, 20), feature_matrix(main, main_manifest, 20)
    )
    settings = dict(widths=(4,), seeds=(1,), device="cpu", epochs=2, patience=2, draws=20)
    with pytest.raises(ValueError, match="need --raw-data"):
        run(main, tmp_path / "no-raw", sets=["d40r_20"], **settings)
    with pytest.raises(ValueError, match="raw-final"):
        run(main, tmp_path / "not-raw", raw_data=main, **settings)

    run(main, tmp_path / "main-only", **settings)
    with (tmp_path / "main-only/summary.csv").open() as stream:
        assert {row["features"] for row in csv.DictReader(stream)} == {
            name for name, spec in FEATURE_SETS.items() if "raw" not in str(spec)
        }

    output = tmp_path / "delta"
    run(main, output, raw_data=raw, **settings)
    with (output / "summary.csv").open() as stream:
        summary = list(csv.DictReader(stream))
    assert {row["features"] for row in summary} == set(FEATURE_SETS)
    assert len(summary) == 2 * len(FEATURE_SETS)
    assert {row["dims"] for row in summary if row["features"].startswith("l20+")} == {"32"}
    with (output / "paired_test_mae_vs_l20.csv").open() as stream:
        paired = list(csv.DictReader(stream))
    assert len(paired) == 2 * (len(FEATURE_SETS) - 1)
    assert all(row["features"] != "l20" for row in paired)
