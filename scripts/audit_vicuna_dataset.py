"""Check a completed extraction against its prepared inputs."""

import argparse
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import numpy as np

from .export_vicuna_lmsys import file_sha256
from .vicuna_shards import FeatureShards, read_shard


def audit_dataset(prepared, output, *, all_feature_hashes=False):
    prepared, output = Path(prepared), Path(output)
    source = json.loads((prepared / "manifest.json").read_text())
    run = json.loads((output / "manifest.json").read_text())
    if source != run["source"]:
        raise ValueError("Extraction manifest does not match the prepared inputs")
    inputs = prepared / "inputs.jsonl"
    if file_sha256(inputs) != source["inputs_sha256"]:
        raise ValueError("Prepared input checksum mismatch")
    shards = FeatureShards(output, run)
    if (shards.next_job, shards.completed_rows) != (source["counts"]["conversations"], source["rows"]):
        raise ValueError("Extraction is incomplete")

    def committed_rows():
        for part in range(shards.part):
            stem = f"part-{part:06d}"
            marker = json.loads((output / f"{stem}.json").read_text())
            names = [f"{stem}.jsonl", f"{stem}.npz"] if all_feature_hashes else [f"{stem}.jsonl"]
            for name in names:
                if file_sha256(output / name) != marker["files"][name]["sha256"]:
                    raise ValueError(f"Checksum mismatch: {name}")
            with (output / f"{stem}.jsonl").open() as stream:
                for index, line in enumerate(stream):
                    row = json.loads(line)
                    if row.pop("feature_ref") != {"file": f"{stem}.npz", "row": index}:
                        raise ValueError(f"Feature reference mismatch in {stem}, row {index}")
                    yield row

    counts = Counter()
    with inputs.open() as stream:
        expected_rows = (row for line in stream for row in json.loads(line)["rows"])
        for expected, actual in zip_longest(expected_rows, committed_rows()):
            if expected != actual:
                raise ValueError("Committed labels differ from prepared rows")
            counts[actual["split"]] += 1
    expected_counts = {split: source["counts"][split] for split in ("train", "validation", "test")
                       if source["counts"].get(split)}
    if counts != expected_counts or sum(counts.values()) != source["rows"]:
        raise ValueError("Split counts differ from the preparation manifest")

    checked = sorted({0, shards.part - 1})
    hidden_size = source["hidden_size"]
    tail_size = run["stored_tail_tokens"]
    for part in checked:
        rows, features = read_shard(output, part)
        for name, values in features.items():
            shape = ((len(rows), tail_size, hidden_size) if name == "last64_hidden_states"
                     else (len(rows), hidden_size))
            if values.shape != shape or values.dtype != np.float16 or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} in part {part}")
        if not np.array_equal(features["last64_hidden_states"][:, -1], features["last_token"]):
            raise ValueError(f"Last-token feature and tail disagree in part {part}")

    return {
        "conversations": shards.next_job,
        "rows": shards.completed_rows,
        "split_rows": dict(counts),
        "shards": shards.part,
        "feature_checksums_verified": shards.part if all_feature_hashes else len(checked),
        "feature_shape_parts_checked": checked,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-feature-hashes", action="store_true", help="Rehash every NPZ shard")
    args = parser.parse_args()
    print(json.dumps(audit_dataset(args.input, args.output, all_feature_hashes=args.all_feature_hashes), indent=2))


if __name__ == "__main__":
    main()
