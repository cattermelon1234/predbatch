"""Derive scalar features from pooled states and the valid last-64 token states."""

import argparse
from pathlib import Path

import numpy as np

from .vicuna_shards import FEATURES
from .vicuna_training_data import load_labels


def rms(vectors):
    return np.sqrt(np.einsum("...d,...d->...", vectors, vectors, optimize=True) / vectors.shape[-1])


def cosine(left, right, left_norm, right_norm):
    dot = np.einsum("...d,...d->...", left, right, optimize=True)
    return np.clip(dot / np.maximum(left_norm * right_norm * left.shape[-1], 1e-12), -1, 1)


def summarize_shard(archive, prompt_tokens):
    tail = archive["last64_hidden_states"].astype(np.float32)
    num_tokens = tail.shape[1]
    age = np.arange(num_tokens - 1, -1, -1)
    valid = age[None, :] < np.minimum(prompt_tokens, num_tokens)[:, None]
    token_rms = rms(tail)
    last = tail[:, -1]
    features = {"prompt_tokens": prompt_tokens, "valid_tail_tokens": valid.sum(axis=1)}

    def vector_stats(prefix, vectors):
        magnitude = np.abs(vectors)
        features[prefix + "_rms"] = rms(vectors)
        features[prefix + "_abs_mean"] = magnitude.mean(axis=1)
        features[prefix + "_max_abs"] = magnitude.max(axis=1)
        features[prefix + "_signed_mean"] = vectors.mean(axis=1)
        features[prefix + "_positive_fraction"] = (vectors > 0).mean(axis=1)
        features[prefix + "_large_fraction"] = (magnitude > 2 * features[prefix + "_rms"][:, None]).mean(axis=1)
        features[prefix + "_cos_to_last"] = cosine(vectors, last, features[prefix + "_rms"], token_rms[:, -1])

    def temporal_stats(prefix, values, mask):
        count = mask.sum(axis=1)
        mean = np.where(mask, values, 0).sum(axis=1) / np.maximum(count, 1)
        features[prefix + "_mean"] = np.where(count, mean, np.nan)
        sd = np.sqrt(np.where(mask, (values - mean[:, None]) ** 2, 0).sum(axis=1) / np.maximum(count, 1))
        features[prefix + "_std"] = np.where(count, sd, np.nan)
        features[prefix + "_min"] = np.where(count, np.where(mask, values, np.inf).min(axis=1), np.nan)
        features[prefix + "_max"] = np.where(count, np.where(mask, values, -np.inf).max(axis=1), np.nan)
        features[prefix + "_last"] = np.where(count, values[:, -1], np.nan)
        for n in (4, 8, 16, 32):
            recent = mask[:, -n:]
            observations = recent.sum(axis=1)
            total = np.where(recent, values[:, -n:], 0).sum(axis=1)
            features[f"{prefix}_last{n}_mean"] = np.where(observations, total / np.maximum(observations, 1), np.nan)
        features[prefix + "_last_minus_mean"] = np.where(count, values[:, -1] - mean, np.nan)

    for name in FEATURES[:-1]:
        vector_stats("pool_" + name, archive[name].astype(np.float32))
    temporal_stats("trace_token_rms", token_rms, valid)
    left, right = token_rms[:, :-1], token_rms[:, 1:]
    adjacent = cosine(tail[:, :-1], tail[:, 1:], left, right)
    temporal_stats("trace_adjacent_cos", adjacent, valid[:, :-1] & valid[:, 1:])
    jumps = np.sqrt(np.maximum(left ** 2 + right ** 2 - 2 * left * right * adjacent, 0))
    temporal_stats("trace_adjacent_jump_rms", jumps, valid[:, :-1] & valid[:, 1:])
    to_last = cosine(tail[:, :-1], last[:, None], token_rms[:, :-1], token_rms[:, -1:])
    temporal_stats("trace_cos_to_last", to_last, valid[:, :-1])

    for n in (2, 4, 8, 16, 32, 64):
        keep = valid[:, -n:]
        count = np.maximum(keep.sum(axis=1), 1)
        recent = tail[:, -n:]
        average = np.einsum("nkd,nk->nd", recent, keep, optimize=True) / count[:, None]
        prefix = f"rolling_{n}"
        vector_stats(prefix, average)
        second_moment = np.where(keep, token_rms[:, -n:] ** 2, 0).sum(axis=1) / count
        features[prefix + "_state_dispersion"] = np.sqrt(np.maximum(second_moment - rms(average) ** 2, 0))

    for half_life in (2, 4, 8, 16, 32):
        weights = (valid * np.exp2(-age / half_life)).astype(np.float32)
        average = np.einsum("nkd,nk->nd", tail, weights, optimize=True) / weights.sum(axis=1)[:, None]
        vector_stats(f"ewma_half{half_life}", average)
    return features


def build_features(data, output):
    labels = load_labels(data)
    filenames = labels.groupby("shard", sort=False)
    matrix = None
    for part, (shard, rows) in enumerate(filenames, 1):
        positions = rows["feature_row"].to_numpy()
        with np.load(data / shard, allow_pickle=False) as archive:
            keys = rows["conversation_id"] + ":" + rows["message_index"].astype(str)
            if (not np.array_equal(archive["example_ids"], keys.to_numpy(dtype=str))
                    or not np.array_equal(positions, np.arange(len(rows)))):
                raise ValueError(f"Shard identity or feature references mismatch: {shard}")
            features = summarize_shard(archive, rows["prompt_token_count"].to_numpy())
        if matrix is None:
            names = list(features)
            matrix = np.empty((len(labels), len(names)), dtype=np.float32)
        matrix[rows.index] = np.column_stack([features[name] for name in names])
        if part % 16 == 0 or part == filenames.ngroups:
            print(f"Engineered features in {part}/{filenames.ngroups} shards", flush=True)

    if np.isinf(matrix).any():
        raise ValueError("Infinite engineered features")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    keys = labels["conversation_id"] + ":" + labels["message_index"].astype(str)
    temporary = output.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, features=matrix, names=names, example_ids=keys.to_numpy(dtype=str))
    temporary.replace(output)
    print(f"Saved {matrix.shape[0]:,} rows and {matrix.shape[1]} features to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_features(args.data, args.output)
