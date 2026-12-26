"""Target-agnostic backend registry and dispatch facade.

This module contains ZERO imports of CUDA, CuTe, or any specific accelerator.
Target backends (such as ``bodies/cuda/backend.py`` or a future
``bodies/tpu/backend.py``) register themselves via ``register_backend``; built-in
backends are loaded lazily on first lookup.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import Any

from ..graph import ComputeGraph, Region
from .backend import TargetBackend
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

_BACKENDS: list[TargetBackend] = []
_DEFAULTS_LOADED = False


def _ensure_default_backends() -> None:
    global _DEFAULTS_LOADED
    if _DEFAULTS_LOADED:
        return
    _DEFAULTS_LOADED = True
    from .cuda.backend import BACKEND as CUDA_BACKEND

    if all(existing.name != CUDA_BACKEND.name for existing in _BACKENDS):
        _BACKENDS.append(CUDA_BACKEND)


def register_backend(backend: TargetBackend, *, prepend: bool = False) -> None:
    """Register a ``TargetBackend`` (e.g. a TPU or custom accelerator backend)."""
    _ensure_default_backends()
    _BACKENDS[:] = [existing for existing in _BACKENDS if existing.name != backend.name]
    if prepend:
        _BACKENDS.insert(0, backend)
    else:
        _BACKENDS.append(backend)


def unregister_backend(name: str) -> None:
    """Remove a registered backend by name (primarily for testing)."""
    _ensure_default_backends()
    _BACKENDS[:] = [existing for existing in _BACKENDS if existing.name != name]


def registered_backends() -> tuple[TargetBackend, ...]:
    _ensure_default_backends()
    return tuple(_BACKENDS)


def default_backend() -> TargetBackend:
    """The default registered backend."""
    _ensure_default_backends()
    return _BACKENDS[0]


def backend_for_architecture(architecture: str | None) -> TargetBackend:
    """The backend generating kernels for ``architecture``; the default
    backend (which reports it as unsupported) when none does."""
    _ensure_default_backends()
    return next(
        (backend for backend in _BACKENDS if architecture in backend.architectures),
        default_backend(),
    )


def backend_for_target(target: TargetSpec | None) -> TargetBackend:
    if target is None:
        return default_backend()
    backend_name = getattr(target, "backend", None)
    if backend_name is not None:
        _ensure_default_backends()
        found = next((b for b in _BACKENDS if b.name == backend_name), None)
        if found is not None:
            return found
    return backend_for_architecture(target.architecture)


def backend_for_inputs(example_inputs: Any) -> TargetBackend:
    """The backend of the devices the tensor ``example_inputs`` are on."""
    import torch

    _ensure_default_backends()
    types = {value.device.type for value in example_inputs if isinstance(value, torch.Tensor)}
    return next(
        (backend for backend in _BACKENDS if types and types <= backend.device_types),
        default_backend(),
    )


def backend_for_device(device: Any) -> TargetBackend:
    """The backend of ``device`` (a ``torch.device``, its string or index)."""
    import torch

    _ensure_default_backends()
    device_type = torch.device(device).type
    return next(
        (backend for backend in _BACKENDS if device_type in backend.device_types),
        default_backend(),
    )


def default_device_name() -> str:
    """The best available accelerator device name (e.g. ``'cuda'``), or ``'cpu'``."""
    for backend in registered_backends():
        device_name = backend.default_device_name()
        if device_name is not None:
            return device_name
    return "cpu"


def can_auto_compile(example_inputs: Any) -> bool:
    return backend_for_inputs(example_inputs).can_auto_compile(example_inputs)


def cache_key_data(target: TargetSpec | None) -> Any:
    return backend_for_target(target).cache_key_data(target)


def doctor_checks(required: str) -> list[Any]:
    return [check for backend in registered_backends() for check in backend.doctor_checks(required)]


def fx_device_context(graph: Any, example_inputs: Sequence[Any] = ()) -> AbstractContextManager[Any]:
    if example_inputs:
        return backend_for_inputs(example_inputs).fx_device_context(graph)
    return default_backend().fx_device_context(graph)


def prepare_fx_graph(graph_module: Any, example_inputs: Sequence[Any] = ()) -> None:
    if example_inputs:
        backend_for_inputs(example_inputs).prepare_fx_graph(graph_module, example_inputs)
    else:
        default_backend().prepare_fx_graph(graph_module, example_inputs)


def providers(target: TargetSpec) -> tuple[BodyProvider, ...]:
    return backend_for_target(target).providers(target)


def provider(name: str, target: TargetSpec | None = None) -> BodyProvider:
    """The provider that emits bodies configured with ``BodyConfig.provider``."""
    if target is not None:
        for candidate in providers(target):
            if candidate.provider_name == name:
                return candidate
    for backend in registered_backends():
        lookup = getattr(backend, "provider_by_name", None)
        if callable(lookup):
            found = lookup(name)
            if found is not None:
                return found
    raise KeyError(f"no body provider named {name!r}")


def table_gemm(name: str):
    """Delegate table-GEMM helper lookup to the owning backend."""
    for backend in registered_backends():
        lookup = getattr(backend, "table_gemm", None)
        if callable(lookup):
            found = lookup(name)
            if found is not None:
                return found
    return None


def is_table_gemm(name: str) -> bool:
    for backend in registered_backends():
        check = getattr(backend, "is_table_gemm", None)
        if callable(check) and check(name):
            return True
    return False


def tuner_for_device():
    for backend in registered_backends():
        tuner_fn = getattr(backend, "tuner_for_device", None)
        if callable(tuner_fn):
            return tuner_fn()
    raise RuntimeError("no tuning provider available")


def launch_options(
    graph: ComputeGraph,
    target: TargetSpec,
    table_launch: bool,
    device: Any = None,
    *,
    kv_valid_length: int | None = None,
) -> Any:
    return backend_for_target(target).launch_options(
        graph, target, table_launch, device, kv_valid_length=kv_valid_length
    )


def autotune_options(
    graph: ComputeGraph,
    target: TargetSpec,
    policy: SelectionPolicy,
    example_inputs: Any = (),
) -> tuple[Any, ...]:
    return tuple(
        backend_for_target(target).autotune_options(graph, target, policy, example_inputs)
    )


def option_variants(
    target: TargetSpec, options: Any, graph: ComputeGraph, workers: int
) -> tuple[Any, ...]:
    return tuple(backend_for_target(target).option_variants(target, options, graph, workers))


def device_profile(target: TargetSpec) -> Any:
    return backend_for_target(target).device_profile(target)


def should_autotune(
    graph: ComputeGraph,
    target: TargetSpec,
    policy: SelectionPolicy,
    *,
    requested: bool | None = None,
) -> bool:
    return backend_for_target(target).should_autotune(graph, target, policy, requested=requested)


def map_plan(plan: Any, profile: Any, kv_valid_length: int | None = None) -> Any:
    return backend_for_target(plan.target).map_plan(plan, profile, kv_valid_length)


def update_emitted_plan(plan: Any, generated: Any) -> Any:
    return backend_for_target(plan.target).update_emitted_plan(plan, generated)


def projected_leaf_memory_bytes(plan: Any) -> int:
    return backend_for_target(plan.target).projected_leaf_memory_bytes(plan)


def projected_selection_memory_bytes(selection: Any) -> int:
    return backend_for_target(selection.target).projected_selection_memory_bytes(selection)


def estimate_margin(target: TargetSpec | None) -> float:
    return backend_for_target(target).estimate_margin()


def describe_work(program: Any, config: BodyConfig, ctx: Any, target: TargetSpec | None = None) -> Any:
    return backend_for_target(target).describe_work(program, config, ctx)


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


def null_device_context() -> AbstractContextManager[None]:
    return contextlib.nullcontext()
