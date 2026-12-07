"""The body providers a target runs: the generic ones on every target, plus
those of the GPU generation its architecture belongs to."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..graph import ComputeGraph, Region
from .cuda import sm80, sm90, sm100
from .backend import TargetBackend
from .cuda.backend import BACKEND as CUDA_BACKEND
from .cuda.generic import GenericBodyProvider
from .interface import (
    BodyConfig,
    BodyProvider,
    CandidateSet,
    Generation,
    InvalidBodyConfig,
    ProviderRejection,
    SelectionPolicy,
    TargetFacts,
    validate_body_config,
)

GENERIC: tuple[BodyProvider, ...] = (GenericBodyProvider(),)
# Target backends (``bodies.backend.TargetBackend``), default first.
BACKENDS: tuple[TargetBackend, ...] = (CUDA_BACKEND,)
GENERATIONS: tuple[Generation, ...] = (sm80.GENERATION, sm90.GENERATION, sm100.GENERATION)


def default_backend() -> TargetBackend:
    """The backend of the machine's default device."""
    return BACKENDS[0]


def backend_for_architecture(architecture: str | None) -> TargetBackend:
    """The backend generating kernels for ``architecture``; the default
    backend (which reports it as unsupported) when none does."""
    return next(
        (backend for backend in BACKENDS if architecture in backend.architectures),
        default_backend(),
    )


def backend_for_target(target: TargetFacts | None) -> TargetBackend:
    return backend_for_architecture(None if target is None else target.architecture)


def backend_for_inputs(example_inputs: Any) -> TargetBackend:
    """The backend of the devices the tensor ``example_inputs`` are on."""
    import torch

    types = {value.device.type for value in example_inputs if isinstance(value, torch.Tensor)}
    return next(
        (backend for backend in BACKENDS if types and types <= backend.device_types),
        default_backend(),
    )


def can_auto_compile(example_inputs: Any) -> bool:
    """Whether a backend generates kernels for the inputs' device."""
    return backend_for_inputs(example_inputs).can_auto_compile(example_inputs)


def cache_key_data(target: TargetFacts | None) -> Any:
    """What outside the plan changes ``target``'s generated kernel."""
    return backend_for_target(target).cache_key_data(target)


def doctor_checks(required: str) -> list[Any]:
    """Every backend's environment checks."""
    return [check for backend in BACKENDS for check in backend.doctor_checks(required)]


def generation(target: TargetFacts) -> Generation | None:
    return next(
        (candidate for candidate in GENERATIONS if target.architecture in candidate.architectures),
        None,
    )


def providers(target: TargetFacts) -> tuple[BodyProvider, ...]:
    found = generation(target)
    return GENERIC + (found.providers if found is not None else ())


def provider(name: str) -> BodyProvider:
    """The provider that emits bodies configured with ``BodyConfig.provider``."""
    for candidate in GENERIC + tuple(item for found in GENERATIONS for item in found.providers):
        if candidate.provider_name == name:
            return candidate
    raise KeyError(f"no body provider named {name!r}")


def table_gemm(name: str):
    """The table-GEMM codegen helpers of provider ``name``: SM100's, or
    quack's on Hopper; None for G0, which codegen emits itself."""
    if name == sm100.table.PROVIDER_NAME:
        return sm100.table
    if name == sm90.quack_table.PROVIDER_NAME:
        return sm90.quack_table
    return None


def is_table_gemm(name: str) -> bool:
    """Recognize Hopper and SM100 table GEMMs."""
    return name == sm90.G0RangeBodyProvider.provider_name or table_gemm(name) is not None


def tuner_for_device():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("tuning requires a CUDA device")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) != (10, 0):
        raise RuntimeError(f"no tuning provider for sm{major}{minor}")
    return sm100.tuning


def launch_options(
    graph: ComputeGraph, target: TargetFacts, table_launch: bool, device: Any = None
) -> Any:
    """The ``SelectionPolicy.target_options`` of a launch of ``graph``;
    ``device`` is the launch's ``DeviceTree`` when it is planned with one."""
    found = generation(target)
    if found is None or found.launch_options is None:
        return None
    return found.launch_options(graph, table_launch, device)


def option_variants(
    target: TargetFacts, options: Any, graph: ComputeGraph, workers: int
) -> tuple[Any, ...]:
    """Launch options a timed plan search tries besides ``options``."""
    found = generation(target)
    if found is None or found.option_variants is None:
        return ()
    return found.option_variants(options, graph, workers)


def supports_norm_absorption(target: TargetFacts | None = None) -> bool:
    """Whether ``target``'s GEMM bodies (any target's, when None) absorb an
    RMSNorm's row scale into their epilogues (prepare.absorb_rms_norms)."""
    generations = GENERATIONS if target is None else tuple(filter(None, (generation(target),)))
    return any(
        found.norm_absorption is not None and found.norm_absorption()
        for found in generations
    )


def describe_work(program: Any, config: BodyConfig, ctx: Any) -> Any:
    """The cost model's ``Work`` for one phase of ``config``: its provider's
    own description, else generic latency-bound work, one round per item."""
    try:
        found = provider(config.provider)
    except KeyError:
        found = None
    describe = getattr(found, "describe_work", None)
    if describe is not None:
        return describe(program, config, ctx)
    return generic_phase_work(program, config, ctx)


def generic_phase_work(program: Any, config: BodyConfig, ctx: Any, rounds: int | None = None) -> Any:
    """A phase as ``costmodel.generic_work``: ``rounds`` rounds of dependent
    memory latency (default: one per item) over its items."""
    from ..costmodel import generic_work

    return generic_work(
        ctx.region_id,
        ctx.tree,
        items=ctx.items,
        rounds=ctx.items if rounds is None else rounds,
        item_bytes=ctx.bytes_moved / ctx.items,
        every_worker=ctx.every_worker,
    )


def get_candidates(region: Region, target: TargetFacts, policy: SelectionPolicy) -> CandidateSet:
    configurations: list[BodyConfig] = []
    rejections: list[ProviderRejection] = []
    # A backend-wide policy can have every contraction body accumulate in place.
    inplace = any(
        getattr(program, "family", None) == "contraction" for program in region.tensor_programs
    ) and backend_for_target(target).inplace_residual_accumulation(target)
    for candidate in providers(target):
        result = candidate.get_candidates(region, target, policy)
        for config in result.configurations:
            if inplace and not config.memory.inplace_output_accumulation:
                config = replace(config, memory=replace(config.memory, inplace_output_accumulation=True))
            try:
                validate_body_config(config, target, policy)
            except InvalidBodyConfig as error:
                rejections.append(ProviderRejection(config.provider, str(error)))
            else:
                configurations.append(config)
        rejections.extend(result.rejections)
    return CandidateSet(tuple(configurations), tuple(rejections))
