"""Content-addressed compilation cache for MegaBake v2 ``VMProgram`` binaries."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CacheEntry:
    key: str
    compiled: Any


class VMProgramCache:
    """In-memory cache of compiled ``VMProgram`` callables keyed by graph + device."""

    def __init__(self) -> None:
        self._entries: dict[str, CacheEntry] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        return entry.compiled

    def put(self, key: str, compiled: Any) -> None:
        self._entries[key] = CacheEntry(key=key, compiled=compiled)

    def clear(self) -> None:
        self._entries.clear()


PlanCache = VMProgramCache


def make_vm_cache_key(
    prepared_graph_hash: str,
    device_name: str,
    workers: int,
    backend_data: Mapping[str, Any] | None = None,
) -> str:
    payload = {
        "graph_hash": prepared_graph_hash,
        "device": device_name,
        "workers": workers,
        "backend": dict(backend_data or {}),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
