"""CUDA-specific hardware capability record and architecture-decoupled protocols.

Backend infrastructure (``backend.py``, ``hardware/``, ``planning/``,
``codegen/``, ``runtime/``) interacts with architecture-specific body modules
under ``bodies/sm80/``, ``bodies/sm90/``, ``bodies/sm100/`` exclusively through
these typed protocols—never by importing arch body modules directly.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ..interface import (
    BodyConfig,
    BodyProvider,
    InvalidBodyConfig,
    MemorySpace,
    ParticipantContract,
)

if TYPE_CHECKING:
    from ...graph import ComputeGraph


@dataclass(frozen=True)
class WorkContext:
    """Context passed to CUDA ``BodyProvider.describe_work`` during costing."""

    region_id: str
    items: int
    bytes_moved: float
    flops: float
    workers: int
    threads_per_worker: int
    tree: Any
    kv_valid_length: int | None = None
    every_worker: bool = False
    target_options: Any = None


@runtime_checkable
class CudaTuningOptions(Protocol):
    """Typed CUDA target-options contract replacing duck-typed ``hasattr`` probes."""

    warp_row_choices: Sequence[tuple[Any, Any]]
    quack_choices: Sequence[tuple[Any, Any]]
    norm_turnstile: bool

    def warp_row_choice_for(self, key: tuple[Any, ...]) -> Any: ...

    def quack_choice_for(
        self,
        out_tiles: int,
        k_tiles: int,
        paired: bool,
        residual_add: bool,
        is_sibling_group: bool,
    ) -> Any: ...

    def flash_choice_for(
        self,
        batch: int,
        query_heads: int,
        kv_heads: int,
        head_dim: int,
        capacity: int,
    ) -> Any: ...

    def prefers_counted_barrier(self, producer: Any, consumer: Any) -> bool: ...


def as_cuda_tuning_options(options: Any) -> CudaTuningOptions | None:
    """Narrow ``SelectionPolicy.target_options`` to ``CudaTuningOptions`` if supported."""
    return options if isinstance(options, CudaTuningOptions) else None


@runtime_checkable
class TableGemmAdapter(Protocol):
    """Architecture-neutral contract for table-launched TMA/tensor-core GEMMs.

    Implemented by arch-specific adapters (e.g. SM90 Quack GEMM, SM100 CUTLASS
    GEMM) and registered on ``Generation.table_gemm_adapters`` so codegen,
    planning, and runtime never import ``bodies/sm90/*`` or ``bodies/sm100/*``.
    """

    provider_name: str
    max_mbarriers: int
    max_flags: int
    descriptors_per_gemm: int
    run_table_add: bool
    uses_shared_capacity: bool

    def arrange_operands(
        self,
        activation: Any,
        weights: Sequence[Any],
        output: Any,
        *,
        swap_ab: bool = True,
    ) -> tuple[Any, ...]: ...

    def codegen_config(
        self, body: BodyConfig, program: Any
    ) -> tuple[tuple[int, int], int, bool, bool, bool, bool]: ...

    def c_operand_index(
        self,
        fused_loads: Sequence[Any],
        fused_layouts: Sequence[Any],
        rows: int,
        columns: int,
        paired: bool,
    ) -> int | None: ...

    def shared_capacity(self, free_bytes: int) -> int: ...

    def shared_bytes(self, capacity: int) -> int: ...

    def staging_pointer(self) -> str: ...

    def table_import_spec(self) -> str: ...

    def table_definition(
        self,
        spec: Mapping[str, Any],
        tile: tuple[int, int],
        epilogues: str,
    ) -> str: ...

    def variant_key(self, spec: Mapping[str, Any]) -> tuple[Any, ...]: ...

    def can_group_siblings(self, leader: Any, follower: Any) -> bool: ...

    def epilogue_loads(self, program: Any) -> tuple[Any, ...]: ...

    def epilogue_source(
        self,
        program: Any,
        body: BodyConfig,
        *,
        symbol: str,
        c_operand: int | None = None,
        paired: bool = False,
    ) -> str: ...

    def cute_gemm_tensors(self, *tensors: Any, splits: int = 1) -> tuple[Any, ...]: ...

    def is_swap_ab(self, body: BodyConfig) -> bool: ...

    def select_analytical_choice(
        self,
        out_tiles: int,
        k_tiles: int,
        token_rows: int,
        workers: int,
        tree: Any,
        *,
        paired: bool = False,
        residual_add: bool = False,
        tiles_n: int = 1,
    ) -> Any: ...

    def source_object(self) -> Any: ...


@runtime_checkable
class FlashDecodeAdapter(Protocol):
    """Architecture-neutral contract for FlashDecode staging & split planning."""

    provider_name: str
    max_mbarriers: int
    max_flags: int
    staging_symbol: str

    def knobs(
        self,
        staging_bytes: int,
        spec: Mapping[str, Any],
        workers: int,
        tree: Any = None,
        *,
        flash_choice: Any = None,
    ) -> tuple[int, int]: ...

    def split_decode_plan(
        self,
        batch: int,
        kv_heads: int,
        capacity: int,
        workers: int,
        *,
        flash_choice: Any = None,
    ) -> Mapping[str, Any]: ...

    def flash_import_spec(self) -> str: ...

    def flash_definition(
        self,
        symbol: str,
        spec: Mapping[str, Any],
        *,
        tile_n: int,
        num_stages: int,
        swap_qk: bool = False,
        mbar_offset: int | None = None,
        flag_offset: int | None = None,
    ) -> str: ...


@runtime_checkable
class BodyCodegenHooks(Protocol):
    """Optional codegen & costing hooks exposed by a CUDA ``BodyProvider``."""

    @property
    def supports_table_launch(self) -> bool: ...

    def table_gemm_adapter(self) -> TableGemmAdapter | None: ...

    def flash_adapter(self) -> FlashDecodeAdapter | None: ...

    def describe_work(self, program: Any, config: BodyConfig, ctx: WorkContext) -> Any: ...


@dataclass(frozen=True)
class Generation:
    """Providers, adapters, and tuning hooks for one CUDA SM generation."""

    architectures: frozenset[str]
    providers: tuple[BodyProvider, ...]
    table_gemm_adapters: tuple[TableGemmAdapter, ...] = ()
    flash_adapters: tuple[FlashDecodeAdapter, ...] = ()
    launch_options: Callable[[ComputeGraph, bool, Any], Any] | None = None
    autotune_options: Callable[..., tuple[Any, ...]] | None = None

    def table_gemm_adapter(self, provider_name: str) -> TableGemmAdapter | None:
        for adapter in self.table_gemm_adapters:
            if adapter.provider_name == provider_name:
                return adapter
        return None

    def flash_adapter(self, provider_name: str) -> FlashDecodeAdapter | None:
        for adapter in self.flash_adapters:
            if adapter.provider_name == provider_name:
                return adapter
        return None


def widened_participants(config: BodyConfig, threads: int) -> ParticipantContract:
    """``config``'s participants repeated to fill ``threads`` CUDA threads."""
    current = config.participants.participating_threads
    if threads % current:
        raise InvalidBodyConfig(f"body uses {current} threads; cannot share {threads}")
    return replace(
        config.participants,
        participating_threads=threads,
        participant_roles=config.participants.participant_roles * (threads // current),
    )


@dataclass(frozen=True)
class TargetFacts:
    """NVIDIA GPU capability record implementing core's ``TargetSpec`` protocol."""

    architecture: str
    threads_per_warp: int
    max_threads_per_cta: int
    max_shared_memory_per_cta: int
    max_registers_per_thread: int
    multiprocessor_count: int
    supports_tma: bool
    supports_wgmma: bool
    supports_cp_async: bool = True
    supports_warp_mma: bool = True
    supports_tcgen05: bool = False
    min_buffer_alignment_bytes: int = 128
    backend: str = "cuda"

    @property
    def parallel_units(self) -> int:
        return self.multiprocessor_count

    @property
    def worker_count(self) -> int:
        return self.multiprocessor_count

    @property
    def leaf_capacity_bytes(self) -> int:
        return self.max_shared_memory_per_cta

    @property
    def max_threads_per_worker(self) -> int:
        return self.max_threads_per_cta

    @property
    def capabilities(self) -> frozenset[str]:
        caps = set()
        if self.supports_tma:
            caps.add("tma")
        if self.supports_wgmma:
            caps.add("wgmma")
        if self.supports_cp_async:
            caps.add("cp_async")
        if self.supports_warp_mma:
            caps.add("warp_mma")
        if self.supports_tcgen05:
            caps.add("tcgen05")
        return frozenset(caps)

    @property
    def memory_spaces(self) -> Mapping[str, MemorySpace]:
        return {
            "hbm": MemorySpace(
                name="hbm",
                capacity_bytes=None,
                persistent_across_ops=True,
                supported_layouts=("row_major",),
                alignment_bytes=self.min_buffer_alignment_bytes,
            ),
            "smem": MemorySpace(
                name="smem",
                capacity_bytes=self.max_shared_memory_per_cta,
                persistent_across_ops=False,
                supported_layouts=("row_major", "swizzled"),
                alignment_bytes=16,
            ),
        }

    def persistent_on_chip_spaces(self) -> tuple[MemorySpace, ...]:
        return ()

    def validate_body_config(self, config: BodyConfig) -> None:
        """Validate CUDA-specific register and warp-role invariants."""
        participants = config.participants
        if participants.private_state_per_thread <= 0:
            raise InvalidBodyConfig("body register requirement must be positive")
        if participants.private_state_per_thread > self.max_registers_per_thread:
            raise InvalidBodyConfig("body requires more registers than the target allows")
        expected_warps = participants.participating_threads // self.threads_per_warp
        if len(participants.participant_roles) != expected_warps:
            raise InvalidBodyConfig("body participant roles do not match participating threads")

    def validate_launch(self, launch: Any) -> None:
        """Validate CUDA-specific register limits on a planned launch."""
        from ...memory import InvalidStorage

        if launch.private_state_per_thread > self.max_registers_per_thread:
            raise InvalidStorage("launch requires too many registers per thread")


__all__ = [
    "BodyCodegenHooks",
    "CudaTuningOptions",
    "FlashDecodeAdapter",
    "Generation",
    "TableGemmAdapter",
    "TargetFacts",
    "WorkContext",
    "as_cuda_tuning_options",
    "widened_participants",
]
