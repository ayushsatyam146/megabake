"""Strictly lazy target-backend registry and dispatch facade.

Zero imports of CUDA, CuTe, quack, or any vendor toolchain. Built-in backends
under ``backends/<target>/backend.py`` are loaded ONLY when a lookup matches
their target name, architecture, or device type—never when compiling for CPU,
TPU, or another registered backend.
"""

from __future__ import annotations

import importlib
import threading
from pathlib import Path
from typing import Any

from ..graph import Region
from .base import TargetBackend, UnsupportedTarget
from .interface import (
    BodyConfig,
    BodyProvider,
    CandidateSet,
    InvalidBodyConfig,
    ProviderRejection,
    SelectionPolicy,
    TargetSpec,
    validate_body_config,
)

_REGISTRY_LOCK = threading.RLock()
_BACKENDS: list[TargetBackend] = []
_DEFAULTS_LOADED = False
_LOADED_MODULES: set[str] = set()


def _builtin_backend_names() -> list[str]:
    root = Path(__file__).resolve().parent
    return [
        entry.name
        for entry in sorted(root.iterdir())
        if entry.is_dir() and not entry.name.startswith("_") and (entry / "backend.py").is_file()
    ]


def _load_backend_module(name: str) -> TargetBackend | None:
    with _REGISTRY_LOCK:
        if name in _LOADED_MODULES:
            return next((b for b in _BACKENDS if b.name == name), None)
        entry = Path(__file__).resolve().parent / name
        if not entry.is_dir() or not (entry / "backend.py").is_file():
            return None
    package = __package__ or "megabake.backends"
    module = importlib.import_module(f"{package}.{name}.backend")
    backend = getattr(module, "BACKEND", None)
    with _REGISTRY_LOCK:
        _LOADED_MODULES.add(name)
        if backend is not None and all(existing.name != backend.name for existing in _BACKENDS):
            _BACKENDS.append(backend)
    return backend


def _ensure_default_backends() -> None:
    global _DEFAULTS_LOADED
    with _REGISTRY_LOCK:
        if _DEFAULTS_LOADED:
            return
        _DEFAULTS_LOADED = True
        entries = _builtin_backend_names()
    for name in entries:
        _load_backend_module(name)


def register_backend(backend: TargetBackend, *, prepend: bool = False) -> None:
    """Register a ``TargetBackend`` without importing any other target."""
    with _REGISTRY_LOCK:
        _BACKENDS[:] = [existing for existing in _BACKENDS if existing.name != backend.name]
        if prepend:
            _BACKENDS.insert(0, backend)
        else:
            _BACKENDS.append(backend)


def unregister_backend(name: str) -> None:
    with _REGISTRY_LOCK:
        _BACKENDS[:] = [existing for existing in _BACKENDS if existing.name != name]
        _LOADED_MODULES.discard(name)


def registered_backends() -> tuple[TargetBackend, ...]:
    _ensure_default_backends()
    with _REGISTRY_LOCK:
        return tuple(_BACKENDS)


def default_backend() -> TargetBackend:
    with _REGISTRY_LOCK:
        if _BACKENDS:
            return _BACKENDS[0]
    _ensure_default_backends()
    with _REGISTRY_LOCK:
        if not _BACKENDS:
            raise RuntimeError("no target backends are registered")
        return _BACKENDS[0]


def backend_for_architecture(architecture: str | None) -> TargetBackend:
    if architecture is None:
        return default_backend()
    with _REGISTRY_LOCK:
        for backend in _BACKENDS:
            if architecture in backend.architectures:
                return backend
    _ensure_default_backends()
    with _REGISTRY_LOCK:
        found = next(
            (backend for backend in _BACKENDS if architecture in backend.architectures),
            None,
        )
    if found is not None:
        return found
    raise UnsupportedTarget(f"no backend registered for architecture {architecture!r}")


def backend_for_target(target: TargetSpec | None) -> TargetBackend:
    if target is None:
        return default_backend()
    backend_name = getattr(target, "backend", None)
    if backend_name is not None:
        with _REGISTRY_LOCK:
            found = next((b for b in _BACKENDS if b.name == backend_name), None)
        if found is not None:
            return found
        loaded = _load_backend_module(backend_name)
        if loaded is not None:
            return loaded
        _ensure_default_backends()
        with _REGISTRY_LOCK:
            found = next((b for b in _BACKENDS if b.name == backend_name), None)
        if found is not None:
            return found
        raise UnsupportedTarget(f"no backend registered for target backend {backend_name!r}")
    return backend_for_architecture(target.architecture)


def backend_for_inputs(example_inputs: Any) -> TargetBackend | None:
    """Return the backend matching ``example_inputs`` device types, or ``None``
    when inputs live on an unhandled device (e.g. CPU during dry capture) so
    unrelated vendor toolchains are never eagerly imported."""
    import torch

    types = {value.device.type for value in example_inputs if isinstance(value, torch.Tensor)}
    if not types:
        with _REGISTRY_LOCK:
            return _BACKENDS[0] if _BACKENDS else None
    with _REGISTRY_LOCK:
        for backend in _BACKENDS:
            if types <= backend.device_types:
                return backend
    # Only lazily load built-in backends whose folder name matches one of the
    # input device types (e.g. "cuda" for cuda tensors), avoiding importing
    # vendor toolchains when tracing CPU or custom/mock TPU tensors.
    for dev_type in sorted(types):
        loaded = _load_backend_module(dev_type)
        if loaded is not None and types <= loaded.device_types:
            return loaded
    return None


def backend_for_device(device: Any) -> TargetBackend:
    import torch

    device_type = torch.device(device).type
    with _REGISTRY_LOCK:
        for backend in _BACKENDS:
            if device_type in backend.device_types:
                return backend
    loaded = _load_backend_module(device_type)
    if loaded is not None and device_type in loaded.device_types:
        return loaded
    _ensure_default_backends()
    with _REGISTRY_LOCK:
        found = next(
            (backend for backend in _BACKENDS if device_type in backend.device_types),
            None,
        )
    if found is not None:
        return found
    raise UnsupportedTarget(f"no backend registered for device type {device_type!r}")


def default_device_name() -> str:
    for backend in registered_backends():
        device_name = backend.default_device_name()
        if device_name is not None:
            return device_name
    return "cpu"


def providers(target: TargetSpec) -> tuple[BodyProvider, ...]:
    return backend_for_target(target).providers(target)


def provider(name: str, target: TargetSpec | None = None) -> BodyProvider:
    if target is not None:
        for candidate in providers(target):
            if candidate.provider_name == name:
                return candidate
    with _REGISTRY_LOCK:
        snapshot = tuple(_BACKENDS)
    for backend in snapshot:
        lookup = getattr(backend, "provider_by_name", None)
        if callable(lookup):
            found = lookup(name)
            if found is not None:
                return found
    for backend in registered_backends():
        lookup = getattr(backend, "provider_by_name", None)
        if callable(lookup):
            found = lookup(name)
            if found is not None:
                return found
    raise KeyError(f"no body provider named {name!r}")


def get_candidates(region: Region, target: TargetSpec, policy: SelectionPolicy) -> CandidateSet:
    configurations: list[BodyConfig] = []
    rejections: list[ProviderRejection] = []
    for candidate in providers(target):
        result = candidate.get_candidates(region, target, policy)
        for config in result.configurations:
            try:
                validate_body_config(config, target, policy)
            except InvalidBodyConfig as error:
                rejections.append(ProviderRejection(config.provider, str(error)))
            else:
                configurations.append(config)
        rejections.extend(result.rejections)
    return CandidateSet(tuple(configurations), tuple(rejections))
