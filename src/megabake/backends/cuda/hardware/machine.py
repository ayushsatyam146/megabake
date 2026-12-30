"""Measured CUDA machine model cached per device fingerprint.

``TargetFacts`` states what a GPU can do (capabilities). ``MachineModel`` states
how fast it does it, measured on the device: HBM read bandwidth, bandwidth as a
function of active CTAs, grid-barrier cost, counter round trip, and tensor-core
peak.

Calibration runs once per device fingerprint (name, SM count, MIG profile,
driver, clocks) and is cached on disk as JSON. ``MachineModel.from_json``
silently ignores unknown legacy fields so existing on-disk calibration caches
load cleanly without re-calibrating.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import torch

from ..config import machine_cache_dir

MACHINE_MODEL_VERSION = 2


def _cache_dir() -> Path:
    return machine_cache_dir()


@dataclass(frozen=True)
class DeviceFingerprint:
    name: str
    multiprocessor_count: int
    compute_capability: str
    total_memory_bytes: int
    l2_cache_bytes: int
    driver_version: int
    sm_clock_khz: int
    memory_clock_khz: int

    @property
    def key(self) -> str:
        text = json.dumps(asdict(self), sort_keys=True) + f"/v{MACHINE_MODEL_VERSION}"
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> DeviceFingerprint:
        known = {item.name for item in fields(cls)}
        filtered = {key: value for key, value in data.items() if key in known}
        return cls(**filtered)


def device_fingerprint(device: torch.device | int | None = None) -> DeviceFingerprint:
    """The identity of ``device`` (default: the current CUDA device)."""
    from .calibration import device_fingerprint as _cuda_device_fingerprint

    return _cuda_device_fingerprint(device)


@dataclass(frozen=True)
class MachineModel:
    fingerprint: DeviceFingerprint
    # Streaming read with every SM busy, footprint far above L2.
    hbm_read_bytes_per_s: float
    # The same read issued by only ``k`` CTAs (one per SM): {k: bytes/s}.
    hbm_read_bytes_per_s_by_ctas: dict[int, float]
    # Effective L2 cache capacity in bytes.
    l2_effective_bytes: int
    # One counting_grid_barrier with all CTAs arriving together: {ctas: seconds}.
    grid_barrier_s_by_ctas: dict[int, float]
    # Release-store on one SM to acquire-poll seeing it on another, and back.
    counter_round_trip_s: float
    # Dense GEMM peak (cuBLAS, large square problem): {dtype: flop/s}.
    tensor_peak_flops: dict[str, float]
    measured_at: str = ""
    notes: tuple[str, ...] = field(default_factory=tuple)
    # Rates of body families fitted from a phase profile on this device:
    # {family: {rate: value}}.
    body_rates: dict[str, dict[str, float]] = field(default_factory=dict)

    def read_bandwidth(self, busy_ctas: int | None = None) -> float:
        """HBM read bandwidth reachable with ``busy_ctas`` CTAs (all if None)."""
        if busy_ctas is None or busy_ctas >= self.fingerprint.multiprocessor_count:
            return self.hbm_read_bytes_per_s
        points = sorted(self.hbm_read_bytes_per_s_by_ctas.items())
        busy = max(1, busy_ctas)
        for (low_k, low_bw), (high_k, high_bw) in itertools.pairwise(points):
            if low_k <= busy <= high_k:
                return low_bw + (high_bw - low_bw) * (busy - low_k) / (high_k - low_k)
        return (
            points[0][1] * busy / points[0][0]
            if busy < points[0][0]
            else self.hbm_read_bytes_per_s
        )

    def grid_barrier_s(self, ctas: int | None = None) -> float:
        points = sorted(self.grid_barrier_s_by_ctas.items())
        ctas = self.fingerprint.multiprocessor_count if ctas is None else ctas
        best = min(points, key=lambda item: abs(item[0] - ctas))
        return best[1]

    def speed_of_light_s(
        self, bytes_moved: float, flops: float = 0.0, dtype: str = "bfloat16"
    ) -> float:
        peak = self.tensor_peak_flops.get(dtype) or max(self.tensor_peak_flops.values())
        return max(bytes_moved / self.hbm_read_bytes_per_s, flops / peak)

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["version"] = MACHINE_MODEL_VERSION
        return data

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> MachineModel:
        """Deserialize from JSON, ignoring any legacy/unknown keys."""

        def ints(mapping: Mapping[str, Any]) -> dict[int, float]:
            return {int(key): float(value) for key, value in mapping.items()}

        fingerprint = DeviceFingerprint.from_json(data["fingerprint"])
        return cls(
            fingerprint=fingerprint,
            hbm_read_bytes_per_s=float(data["hbm_read_bytes_per_s"]),
            hbm_read_bytes_per_s_by_ctas=ints(data["hbm_read_bytes_per_s_by_ctas"]),
            l2_effective_bytes=int(data.get("l2_effective_bytes", fingerprint.l2_cache_bytes)),
            grid_barrier_s_by_ctas=ints(data["grid_barrier_s_by_ctas"]),
            counter_round_trip_s=float(data["counter_round_trip_s"]),
            tensor_peak_flops={
                key: float(value) for key, value in data["tensor_peak_flops"].items()
            },
            measured_at=str(data.get("measured_at", "")),
            notes=tuple(data.get("notes", ())),
            body_rates={
                family: {key: float(value) for key, value in rates.items()}
                for family, rates in data.get("body_rates", {}).items()
            },
        )


def cached_machine_model(device: torch.device | int | None = None) -> MachineModel | None:
    """The cached calibration for this device, or None. Never measures."""
    path = _cache_dir() / f"{device_fingerprint(device).key}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if data.get("version") != MACHINE_MODEL_VERSION:
        return None
    return MachineModel.from_json(data)


def machine_model(
    device: torch.device | int | None = None, *, force: bool = False, repeats: int = 3
) -> MachineModel:
    """Load the cached calibration for this device, or measure and cache it."""
    if not force:
        cached = cached_machine_model(device)
        if cached is not None:
            return cached
    from .calibration import calibrate

    model = calibrate(device_fingerprint(device), repeats=repeats)
    save_machine_model(model)
    return model


def save_machine_model(model: MachineModel) -> Path:
    """Write ``model`` to the calibration cache of its device."""
    path = _cache_dir() / f"{model.fingerprint.key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.to_json(), indent=2) + "\n")
    return path


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


__all__ = [
    "MACHINE_MODEL_VERSION",
    "DeviceFingerprint",
    "MachineModel",
    "_now",
    "cached_machine_model",
    "device_fingerprint",
    "machine_model",
    "save_machine_model",
]
