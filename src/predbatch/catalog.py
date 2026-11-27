"""Indexed on-disk prompt storage: avoid loading 1M token sequences into RAM."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from predbatch.schema import Prompt


class Catalog:
    def __init__(self, path: str | Path, *, create: bool = False):
        self.path = Path(path)
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                raise FileExistsError(f"catalog already exists: {path}")
            self.db = sqlite3.connect(self.path)
            self.db.executescript("""
                CREATE TABLE prompts (
                    prompt_id TEXT PRIMARY KEY,
                    split TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    token_hash TEXT NOT NULL UNIQUE,
                    payload TEXT NOT NULL
                );
                CREATE INDEX prompts_split ON prompts(split);
                CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)
            self.set_metadata("schema_version", 1)
            self.commit()
        else:
            self.db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
            if self.metadata().get("schema_version") != 1:
                self.close()
                raise ValueError("unsupported or incomplete catalog schema")

    def __enter__(self) -> Catalog:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        self.db.close()

    def commit(self) -> None:
        self.db.commit()

    def set_metadata(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO metadata VALUES (?, ?)", (key, json.dumps(value)))

    def metadata(self) -> dict:
        return {key: json.loads(value) for key, value in self.db.execute("SELECT * FROM metadata")}

    def add(self, prompt: Prompt) -> bool:
        token_hash = hashlib.sha256(json.dumps(prompt.prompt_token_ids).encode()).hexdigest()
        try:
            self.db.execute(
                "INSERT INTO prompts VALUES (?, ?, ?, ?, ?)",
                (
                    prompt.prompt_id,
                    prompt.split,
                    prompt.conversation_id,
                    token_hash,
                    json.dumps(asdict(prompt)),
                ),
            )
        except sqlite3.IntegrityError:
            # Duplicate prompts are removed globally, not copied into different splits.
            if self.db.execute(
                "SELECT 1 FROM prompts WHERE token_hash=?", (token_hash,)
            ).fetchone():
                return False
            raise
        return True

    def get(self, prompt_id: str) -> Prompt:
        row = self.db.execute(
            "SELECT payload FROM prompts WHERE prompt_id=?", (prompt_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"unknown prompt_id: {prompt_id}")
        data = json.loads(row[0])
        data["prompt_token_ids"] = tuple(data["prompt_token_ids"])
        data["output_token_ids"] = tuple(data.get("output_token_ids", ()))
        return Prompt(**data)

    def ids(self, split: str | None = None) -> list[str]:
        query = "SELECT prompt_id FROM prompts"
        args = ()
        if split:
            query += " WHERE split=?"
            args = (split,)
        return [row[0] for row in self.db.execute(query + " ORDER BY prompt_id", args)]

    def counts(self) -> dict[str, int]:
        return dict(self.db.execute("SELECT split, COUNT(*) FROM prompts GROUP BY split"))
