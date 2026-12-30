"""Centralized CUDA backend configuration registry and canonical cache-key builder.

ALL environment variable reads inside ``backends/cuda/`` go through this module.
Every ``MEGABAKE_*`` knob that affects CUDA body selection, lowering,
scheduling, or code generation is registered once here with its exact canonical
default. Non-semantic filesystem paths (such as ``MEGABAKE_AUTOTUNE_CACHE`` and
``MEGABAKE_MACHINE_CACHE``) are marked ``affects_cache=False`` and excluded from
``cuda_cache_key_data``.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from .interface import TargetFacts

# Phase-timer layout constants (shared with runtime/state.py and codegen).
GRID_TIMER_SLOTS = 8192
CTA_TIMER_PHASES = 2048
CTA_TIMER_WORKERS = 256
CTA_TIMER_STRIDE = 1 + 2 * CTA_TIMER_PHASES


@dataclass(frozen=True)
class CudaKnob:
    """One CUDA-only environment knob with a single canonical default."""

    env: str
    default: str | None = None
    group: str = "general"
    affects_cache: bool = True


# Canonical registry of all CUDA environment knobs.
CUDA_KNOBS: tuple[CudaKnob, ...] = (
    # General / launch
    CudaKnob("MEGABAKE_TARGET_ARCH", None, "general"),
    CudaKnob("MEGABAKE_AUTOTUNE", None, "general"),
    CudaKnob("MEGABAKE_AUTOTUNE_CACHE", None, "general", affects_cache=False),
    CudaKnob("MEGABAKE_MACHINE_CACHE", None, "general", affects_cache=False),
    CudaKnob("MEGABAKE_PHASE_TIMER", None, "general"),
    CudaKnob("MEGABAKE_PLAN_WITH_TREE", "1", "general"),
    CudaKnob("MEGABAKE_STALL_TIMEOUT_S", "2.0", "general"),
    CudaKnob("MEGABAKE_STALL_INJECT", None, "general"),
    # GEMM / warp-row contractions
    CudaKnob("MEGABAKE_QUACK_GEMM", "1", "gemm"),
    CudaKnob("MEGABAKE_SPLIT_K_FORCE", None, "gemm"),
    CudaKnob("MEGABAKE_GEMV", "1", "gemm"),
    CudaKnob("MEGABAKE_GEMV_PAIRED", "1", "gemm"),
    CudaKnob("MEGABAKE_COUNTED_GEMV", "1", "gemm"),
    # Attention
    CudaKnob("MEGABAKE_FLASH_DECODE", "1", "attention"),
    CudaKnob("MEGABAKE_FLASH_TILE_N", "0", "attention"),
    CudaKnob("MEGABAKE_PREFILL_MMA", "1", "attention"),
    CudaKnob("MEGABAKE_ATTENTION_STAGED", "1", "attention"),
    # SM100 (Blackwell)
    CudaKnob("MEGABAKE_SM100_TCGEN", "1", "sm100"),
    CudaKnob("MEGABAKE_SM100_TCGEN_DECODE", "1", "sm100"),
    CudaKnob("MEGABAKE_SM100_TCGEN_TILE", "auto", "sm100"),
    CudaKnob("MEGABAKE_SM100_TOKEN_TILE", "8", "sm100"),
    CudaKnob("MEGABAKE_SM100_TCGEN_MAX_ROWS", "128", "sm100"),
    CudaKnob("MEGABAKE_SM100_SPLIT_K", "8", "sm100"),
    CudaKnob("MEGABAKE_SM100_PERSISTENT_STAGES", "1", "sm100"),
    CudaKnob("MEGABAKE_SM100_EPILOGUE", None, "sm100"),
)

_KNOB_BY_ENV: dict[str, CudaKnob] = {knob.env: knob for knob in CUDA_KNOBS}


def env_str(name: str, default: str | None = None) -> str | None:
    """Read CUDA environment variable ``name`` using its registered default."""
    knob = _KNOB_BY_ENV.get(name)
    fallback = knob.default if (default is None and knob is not None) else default
    value = os.environ.get(name)
    return fallback if value is None else value


def env_int(name: str, default: int) -> int:
    raw = env_str(name, str(default))
    return int(raw) if raw is not None else default


def env_float(name: str, default: float) -> float:
    raw = env_str(name, str(default))
    return float(raw) if raw is not None else default


def env_bool(name: str, default: bool = False) -> bool:
    raw = env_str(name, "1" if default else "0")
    return raw == "1"


# --------------------------------------------------------------------------
# Typed accessors for all CUDA environment knobs


def cuda_home() -> str | None:
    return env_str("CUDA_HOME")


def _xdg_cache_root() -> Path:
    xdg = env_str("XDG_CACHE_HOME")
    return Path(xdg) if xdg else Path.home() / ".cache"


def machine_cache_dir() -> Path:
    root = env_str("MEGABAKE_MACHINE_CACHE")
    if root:
        return Path(root)
    return _xdg_cache_root() / "megabake" / "machine"


def autotune_cache_dir() -> Path:
    root = env_str("MEGABAKE_AUTOTUNE_CACHE")
    if root:
        return Path(root)
    return _xdg_cache_root() / "megabake" / "autotune"


def target_architecture_override() -> str | None:
    value = env_str("MEGABAKE_TARGET_ARCH")
    return value or None


def autotune_override() -> str | None:
    return env_str("MEGABAKE_AUTOTUNE")


def plan_with_tree() -> bool:
    """Whether CUDA launches are planned with the calibrated DeviceTree."""
    return env_bool("MEGABAKE_PLAN_WITH_TREE", True)


def phase_timer_mode() -> str | None:
    return env_str("MEGABAKE_PHASE_TIMER")


def cta_timer_enabled() -> bool:
    return phase_timer_mode() == "cta"


def phase_timer_slots() -> int:
    mode = phase_timer_mode()
    if mode == "cta":
        return GRID_TIMER_SLOTS + CTA_TIMER_WORKERS * CTA_TIMER_STRIDE
    if mode == "1":
        return GRID_TIMER_SLOTS
    return 0


def stall_timeout_ns() -> int:
    return int(env_float("MEGABAKE_STALL_TIMEOUT_S", 2.0) * 1e9)


def stall_inject_phase() -> int | None:
    value = env_str("MEGABAKE_STALL_INJECT")
    return int(value) if value not in (None, "") else None


def quack_gemm_enabled() -> bool:
    return env_bool("MEGABAKE_QUACK_GEMM", True)


def split_k_force_spec() -> str | None:
    return env_str("MEGABAKE_SPLIT_K_FORCE")


def gemv_enabled() -> bool:
    return env_str("MEGABAKE_GEMV", "1") != "0"


def gemv_paired_enabled() -> bool:
    return env_str("MEGABAKE_GEMV_PAIRED", "1") != "0"


def counted_gemv_enabled() -> bool:
    return env_bool("MEGABAKE_COUNTED_GEMV", True)


def flash_decode_enabled() -> bool:
    return env_bool("MEGABAKE_FLASH_DECODE", True)


def flash_tile_n_override() -> int:
    return env_int("MEGABAKE_FLASH_TILE_N", 0)


def prefill_mma_enabled() -> bool:
    return env_bool("MEGABAKE_PREFILL_MMA", True)


def attention_staged_enabled() -> bool:
    """Whether long-context decode attention stages K/V through shared memory."""
    return env_bool("MEGABAKE_ATTENTION_STAGED", True)


_NON_SEMANTIC_DIGEST_FILES = frozenset({"doctor.py", "hardware/calibration.py", "runtime/cudagraphs.py"})


@cache
def implementation_digest() -> str:
    """Process-cached SHA-256 over semantic Python sources under ``backends/cuda/``."""
    cuda_root = Path(__file__).resolve().parent
    hasher = hashlib.sha256()
    paths = sorted(
        (
            path
            for path in cuda_root.rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and (
                (
                    path.suffix == ".py"
                    and path.relative_to(cuda_root).as_posix() not in _NON_SEMANTIC_DIGEST_FILES
                )
                or (
                    path.suffix == ".yaml"
                    and path.relative_to(cuda_root).as_posix().startswith("hardware/devices/")
                )
            )
        ),
        key=lambda path: path.relative_to(cuda_root).as_posix(),
    )
    for path in paths:
        rel = path.relative_to(cuda_root).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()[:16]


def cuda_cache_key_data(target: TargetFacts | None = None) -> Mapping[str, Any]:
    """Canonical CUDA ``PlanCache`` key built directly from ``CUDA_KNOBS``.

    Non-semantic filesystem paths (``MEGABAKE_AUTOTUNE_CACHE``,
    ``MEGABAKE_MACHINE_CACHE``) are excluded so changing cache directories
    never busts ``PlanCache``.
    """
    from .platform import cutlass

    sm100_epilogue_default = (
        "1" if target is not None and target.architecture == "sm100" else "0"
    )
    normalized_explicit = {
        "MEGABAKE_PHASE_TIMER",
        "MEGABAKE_STALL_TIMEOUT_S",
        "MEGABAKE_STALL_INJECT",
        "MEGABAKE_QUACK_GEMM",
    }
    knobs_by_group: dict[str, list[tuple[str, str | None]]] = {}
    for knob in CUDA_KNOBS:
        if not knob.affects_cache or knob.env in normalized_explicit:
            continue
        default = sm100_epilogue_default if knob.env == "MEGABAKE_SM100_EPILOGUE" else knob.default
        knobs_by_group.setdefault(knob.group, []).append((knob.env, env_str(knob.env, default)))
    return {
        "cutlass": str(getattr(cutlass, "__version__", "unknown")),
        "phase_timer_slots": phase_timer_slots(),
        "stall_timeout_ns": stall_timeout_ns(),
        "stall_inject": stall_inject_phase(),
        "quack_enabled": quack_gemm_enabled(),
        "impl_digest": implementation_digest(),
        "knobs": {group: tuple(items) for group, items in knobs_by_group.items()},
    }


__all__ = [
    "CTA_TIMER_PHASES",
    "CTA_TIMER_STRIDE",
    "CTA_TIMER_WORKERS",
    "CUDA_KNOBS",
    "GRID_TIMER_SLOTS",
    "CudaKnob",
    "attention_staged_enabled",
    "autotune_cache_dir",
    "autotune_override",
    "counted_gemv_enabled",
    "cta_timer_enabled",
    "cuda_cache_key_data",
    "cuda_home",
    "env_bool",
    "env_float",
    "env_int",
    "env_str",
    "flash_decode_enabled",
    "flash_tile_n_override",
    "gemv_enabled",
    "gemv_paired_enabled",
    "implementation_digest",
    "machine_cache_dir",
    "phase_timer_mode",
    "phase_timer_slots",
    "plan_with_tree",
    "prefill_mma_enabled",
    "quack_gemm_enabled",
    "split_k_force_spec",
    "stall_inject_phase",
    "stall_timeout_ns",
    "target_architecture_override",
]
