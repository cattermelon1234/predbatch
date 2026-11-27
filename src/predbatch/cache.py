"""Finite block-based KV storage with shared prefix references and idle-block LRU.

Only completed blocks are reusable. Partial blocks remain private. Prefix keys
include the complete preceding token history, not just the current token block.
"""

from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict
from dataclasses import dataclass


def prefix_keys(tokens: tuple[int, ...], block_size: int) -> list[str]:
    parent = b""
    keys = []
    for offset in range(0, len(tokens) - block_size + 1, block_size):
        block = tokens[offset : offset + block_size]
        parent = hashlib.sha256(parent + struct.pack(f">{block_size}I", *block)).digest()
        keys.append(parent.hex())
    return keys


@dataclass
class Block:
    key: str | None = None
    references: int = 0


class KVCache:
    def __init__(self, capacity: int, block_size: int, enabled: bool):
        if capacity < 1 or block_size < 1:
            raise ValueError("cache capacity and block size must be positive")
        self.capacity = capacity
        self.block_size = block_size
        self.enabled = enabled
        self.blocks = [Block() for _ in range(capacity)]
        self.free: OrderedDict[int, None] = OrderedDict.fromkeys(range(capacity))
        self.index: dict[str, int] = {}
        self.owners: dict[str, list[int]] = {}
        self.published: dict[str, int] = {}
        self.evictions = 0
        self.hit_tokens = 0
        self.query_tokens = 0
        self.peak_active_blocks = 0

    @property
    def active_blocks(self) -> int:
        return self.capacity - len(self.free)

    def attach(self, owner: str, keys: list[str], max_tokens: int) -> int:
        if owner in self.owners:
            raise ValueError("owner already has KV blocks")
        owned: list[int] = []
        self.owners[owner] = owned
        self.query_tokens += max_tokens
        if self.enabled:
            for key in keys[: max_tokens // self.block_size]:
                block_id = self.index.get(key)
                if block_id is None:
                    break
                block = self.blocks[block_id]
                block.references += 1
                self.free.pop(block_id, None)
                owned.append(block_id)
        hits = len(owned) * self.block_size
        self.published[owner] = len(owned)
        self.hit_tokens += hits
        self._track_peak()
        return hits

    def reserve(self, owner: str, computed_tokens: int) -> bool:
        owned = self.owners[owner]
        needed = (computed_tokens + self.block_size - 1) // self.block_size - len(owned)
        if needed > len(self.free):
            return False
        for _ in range(max(0, needed)):
            block_id, _ = self.free.popitem(last=False)
            block = self.blocks[block_id]
            if block.key is not None:
                if self.index.get(block.key) == block_id:
                    del self.index[block.key]
                self.evictions += 1
            block.key = None
            block.references = 1
            owned.append(block_id)
        self._track_peak()
        return True

    def publish(self, owner: str, keys: list[str], computed_tokens: int) -> None:
        if not self.enabled:
            return
        full_blocks = min(computed_tokens // self.block_size, len(keys))
        for position in range(self.published[owner], full_blocks):
            block_id = self.owners[owner][position]
            block = self.blocks[block_id]
            if block.key is None:
                block.key = keys[position]
                # Concurrent cold requests may compute duplicate physical blocks.
                # Keep one canonical lookup entry without merging live allocations.
                self.index.setdefault(block.key, block_id)
        self.published[owner] = full_blocks

    def release(self, owner: str) -> None:
        self.published.pop(owner, None)
        for block_id in self.owners.pop(owner, []):
            block = self.blocks[block_id]
            block.references -= 1
            if block.references < 0:
                raise AssertionError("negative block reference count")
            if block.references == 0:
                self.free[block_id] = None
                if block.key is None:
                    self.free.move_to_end(block_id, last=False)

    def check_invariants(self) -> None:
        counts = [0] * self.capacity
        for owned in self.owners.values():
            for block_id in owned:
                counts[block_id] += 1
        for i, block in enumerate(self.blocks):
            assert counts[i] == block.references
            assert (i in self.free) == (block.references == 0)
        for key, block_id in self.index.items():
            assert self.blocks[block_id].key == key

    def _track_peak(self) -> None:
        self.peak_active_blocks = max(self.peak_active_blocks, self.active_blocks)
