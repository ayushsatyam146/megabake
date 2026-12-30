"""Atomic JSON disk cache for CUDA autotune micro-probe measurements.

Keyed by ``(device_key, config.implementation_digest())`` and stored under
``config.autotune_cache_dir()``.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from ...config import autotune_cache_dir, implementation_digest

AUTOTUNE_CACHE_SCHEMA = 9


def cache_path(device_key: str) -> Path:
    """Path to the JSON autotune cache file for ``device_key``."""
    return autotune_cache_dir() / f"{device_key}.json"


def load_cache(device_key: str, impl_sha: str | None = None) -> dict[str, dict[str, Any]]:
    """Load persisted autotune probe entries for ``(device_key, impl_sha)``."""
    expected_sha = implementation_digest() if impl_sha is None else impl_sha
    path = cache_path(device_key)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    if (
        not isinstance(data, dict)
        or data.get("schema") != AUTOTUNE_CACHE_SCHEMA
        or data.get("device_key") != device_key
        or data.get("impl_sha") != expected_sha
        or not isinstance(data.get("entries"), dict)
    ):
        return {}
    return data["entries"]


def save_cache(
    device_key: str,
    impl_sha: str,
    entries: dict[str, dict[str, Any]],
) -> Path:
    """Atomically persist autotune probe entries to disk."""
    path = cache_path(device_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": AUTOTUNE_CACHE_SCHEMA,
        "device_key": device_key,
        "impl_sha": impl_sha,
        "entries": entries,
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".autotune_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


__all__ = [
    "AUTOTUNE_CACHE_SCHEMA",
    "cache_path",
    "implementation_digest",
    "load_cache",
    "save_cache",
]
