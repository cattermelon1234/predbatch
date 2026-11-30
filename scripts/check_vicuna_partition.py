"""Verify that pilot and remainder together cover audited train and validation."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .export_vicuna_lmsys import file_sha256
from .prepare_vicuna_dataset import in_pilot


def verify_partitions(work):
    corpus = json.loads((work / "corpus-size-audit.json").read_text())
    seen = set()
    totals = {}
    for folder, pilot in (("prepared-pilot10", True), ("prepared-remaining90", False)):
        root = work / folder
        manifest = json.loads((root / "manifest.json").read_text())
        if (manifest["dataset_revision"] != corpus["dataset_revision"]
                or manifest["benchmark_sha256"] != corpus["benchmark_override"]):
            raise ValueError(f"Corpus provenance differs for {folder}")
        inputs = root / "inputs.jsonl"
        if file_sha256(inputs) != manifest["inputs_sha256"]:
            raise ValueError(f"Input checksum mismatch for {folder}")
        conversations, rows = Counter(), Counter()
        with inputs.open() as stream:
            for line in stream:
                job = json.loads(line)
                first = job["rows"][0]
                identifier, split = first["conversation_id"], first["split"]
                if (identifier in seen or in_pilot(identifier) != pilot
                        or split not in {"train", "validation"}):
                    raise ValueError(f"Incorrect partition, split, or duplicate conversation in {folder}")
                seen.add(identifier)
                conversations[split] += 1
                for row in job["rows"]:
                    if row["conversation_id"] != identifier or row["split"] != split:
                        raise ValueError(f"Conversation crosses splits in {folder}")
                    rows[split] += 1
        if any(rows[split] != manifest["counts"][split] for split in ("train", "validation")):
            raise ValueError(f"Row counts differ from the {folder} manifest")
        totals[folder] = {"conversations": dict(conversations), "rows": dict(rows)}
    for measure in ("conversations", "rows"):
        for split in ("train", "validation"):
            if sum(part[measure][split] for part in totals.values()) != corpus[measure][split]:
                raise ValueError(f"Combined {split} {measure} differ from corpus audit")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_partitions(args.work), indent=2))
