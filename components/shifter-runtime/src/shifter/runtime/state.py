"""Opaque sequence state, reservations, and exact prefix references."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


@dataclass
class StateReservation:
    slot: int
    start: int
    count: int
    committed: bool = False


@dataclass(frozen=True)
class CheckpointRef:
    payload: Any
    position: int
    size_bytes: int


@dataclass(frozen=True)
class PrefixIdentity:
    physical_model: str
    recipe_id: str
    logical_model: str
    mode: str
    state_format: str
    state_version: str = "1"
    numerical_provenance: str = ""
    input_identity: str = "text"
    preparation_scope: str = ""


class SequenceStatePool:
    """Adapter over a recipe-owned physical sequence resource pool."""

    def __init__(self, resources):
        self.resources = resources

    @property
    def capacity(self):
        return int(getattr(self.resources, "capacity", 1))

    @property
    def supports_checkpoints(self):
        return all(callable(getattr(self.resources, name, None))
                   for name in ("snapshot", "restore"))

    def allocate(self):
        slots = self.resources.reserve(1)
        if not slots:
            return None
        return int(slots[0])

    def reserve(self, slot, start, count):
        if count < 1:
            raise ValueError("state reservation must contain work")
        frontier = getattr(self.resources, "frontiers", None)
        if callable(frontier):
            frontier = frontier()
        if frontier is not None and int(frontier[slot]) != int(start):
            raise ValueError("state reservation does not continue the sequence frontier")
        return StateReservation(int(slot), int(start), int(count))

    @staticmethod
    def commit(reservation):
        reservation.committed = True

    def rollback(self, reservation):
        if reservation.committed:
            return
        truncate = getattr(self.resources, "truncate", None)
        if callable(truncate):
            truncate(reservation.slot, reservation.start)

    def checkpoint(self, slot, position):
        if not self.supports_checkpoints:
            raise NotImplementedError("loaded execution does not support state checkpoints")
        payload = self.resources.snapshot(int(slot))
        frontier = int(payload[1]) if isinstance(payload, tuple) and len(payload) > 1 else position
        if frontier != position:
            raise RuntimeError("checkpoint frontier does not match committed position")
        raw = payload[0] if isinstance(payload, tuple) else payload
        size = (len(raw.encode()) if isinstance(raw, str) else len(raw)
                if isinstance(raw, (bytes, bytearray, memoryview)) else 0)
        return CheckpointRef(payload, int(position), int(size))

    def restore(self, slot, checkpoint):
        if not self.supports_checkpoints:
            raise NotImplementedError("loaded execution does not support state checkpoints")
        payload = checkpoint.payload
        if isinstance(payload, tuple) and len(payload) == 3:
            self.resources.restore(int(slot), payload[0], int(payload[1]), int(payload[2]))
        else:
            self.resources.restore(int(slot), payload)

    def fork(self, checkpoint):
        slot = self.allocate()
        if slot is None:
            return None
        try:
            self.restore(slot, checkpoint)
        except BaseException:
            self.release(slot)
            raise
        return slot

    def release(self, slot):
        self.resources.release([int(slot)])


class PrefixIndex:
    """Bounded longest-prefix index over recipe-owned opaque checkpoints."""

    def __init__(self, max_entries):
        if max_entries < 1:
            raise ValueError("prefix index capacity must be positive")
        self.max_entries = int(max_entries)
        self._entries = OrderedDict()
        self.hits = 0
        self.reused_tokens = 0
        self.evictions = 0

    def lookup(self, identity, tokens):
        best = None
        key_tokens = tuple(int(x) for x in tokens)
        for key, checkpoint in self._entries.items():
            entry_identity, prefix = key
            if (entry_identity == identity and len(prefix) < len(key_tokens)
                    and len(prefix) > (len(best[0][1]) if best else 0)
                    and key_tokens[:len(prefix)] == prefix):
                best = (key, checkpoint)
        if best is None:
            return None
        key, checkpoint = best
        self._entries.move_to_end(key)
        self.hits += 1
        self.reused_tokens += checkpoint.position
        return checkpoint

    def publish(self, identity, tokens, checkpoint):
        key = (identity, tuple(int(x) for x in tokens))
        self._entries[key] = checkpoint
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            self.evictions += 1

    def clear(self):
        self._entries.clear()

    def statistics(self):
        return {
            "entries": len(self._entries),
            "max_entries": self.max_entries,
            "retained_bytes": sum(item.size_bytes for item in self._entries.values()),
            "hits": self.hits,
            "reused_tokens": self.reused_tokens,
            "evictions": self.evictions,
        }


__all__ = [
    "CheckpointRef", "PrefixIdentity", "PrefixIndex", "SequenceStatePool",
    "StateReservation",
]
