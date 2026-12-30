"""Immutable post-lowering CUDA table-launch schedule IR.

Composes ``CudaTableSchedule`` from clean typed sub-structs
(``PhaseTableSchema``, ``TableLayout``, ``RunnerRegistry``, ``GemmTablePlan``,
``FlashTablePlan``, ``TmaPlan``, ``SharedMemoryPlan``, ``TurnstileTablePlan``)
so lowering, verification, and CuTe syntax emission remain strictly modular
and free of magic column literals.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ....codegen import PhaseEmission, TensorArgument
from ....plan import KernelPlan, SelectedBody, TensorBufferLayout
from ....safety import SyncEdge
from ..interface import FlashDecodeAdapter, TableGemmAdapter
from ..planning.execution_ir import CudaExecutionPlan, SiblingGroup
from ..runtime.primitives import DESCRIPTORS_PER_GEMM

# Target architectures supported by the CUDA table-launch emitter.
CODEGEN_ARCHITECTURES = frozenset(
    {"sm80", "sm86", "sm89", "sm90a", "sm100", "sm103", "sm120", "sm121"}
)

# Named columns of ``gemm_table``:
# (variant, A, B, C, bias + 1, second_A + 1, epilogue_kind, *fused_slots).
GEMM_VARIANT_COLUMN = 0
GEMM_A_COLUMN = 1
GEMM_B_COLUMN = 2
GEMM_C_COLUMN = 3
GEMM_BIAS_COLUMN = 4
GEMM_SECOND_A_COLUMN = 5
GEMM_EPILOGUE_KIND_COLUMN = 6
GEMM_FUSED_START_COLUMN = 7

# Named offsets inside a GEMM phase's slot region (starting at ``schema.slots_start``):
# (gemm_row_index, epilogue_kind, resolved_C, [resolved_bias], *resolved_fused).
GEMM_PHASE_INDEX_COLUMN = 0
GEMM_PHASE_KIND_COLUMN = 1
GEMM_PHASE_SLOT_COLUMN = 2


@dataclass
class MutablePhaseRow:
    """Mutable phase-table row accumulated during mechanical lowering before
    freezing into ``TableLayout.phase_table``."""

    variant: int
    barrier: int
    rotation: int = 0
    slot_row: int = 0
    aux0: int = 0
    aux1: int = 0
    slots: list[int] = field(default_factory=list)

    @property
    def base_width(self) -> int:
        return 6 + len(self.slots)

    def to_base_tuple(self, width: int) -> tuple[int, ...]:
        pad = width - self.base_width
        return (
            self.variant,
            self.barrier,
            self.rotation,
            self.slot_row,
            self.aux0,
            self.aux1,
            *self.slots,
            *((0,) * pad if pad > 0 else ()),
        )


@dataclass
class MutableGemmRow:
    """Mutable GEMM descriptor row before freezing into ``GemmTablePlan.gemm_rows``."""

    variant: int
    slot_a: int
    slot_b: int
    slot_c: int
    bias_slot: int = 0
    second_a_slot: int = 0
    epilogue_kind: int = 0
    fused_slots: tuple[int, ...] = ()

    @property
    def width(self) -> int:
        return GEMM_FUSED_START_COLUMN + len(self.fused_slots)

    def to_tuple(self, width: int) -> tuple[int, ...]:
        raw = (
            self.variant,
            self.slot_a,
            self.slot_b,
            self.slot_c,
            self.bias_slot,
            self.second_a_slot,
            self.epilogue_kind,
            *self.fused_slots,
        )
        return raw + (0,) * max(0, width - len(raw))


@dataclass(frozen=True)
class PhaseTableSchema:
    """Exact named column indices of the finalized device-side ``phase_table``.

    Used everywhere in ``passes.py``, ``emitter.py``, and verification so zero
    magic column literals appear in codegen.
    """

    variant: int = 0
    barrier: int = 1
    rotation: int = 2
    slot_row: int = 3
    aux0: int = 4
    aux1: int = 5
    slots_start: int = 6
    slot_width: int = 1
    units: int = 6
    head_publish: int = 7
    worker_cap: int = 8
    has_worker_cap: bool = False
    stride: int = 8
    flash_desc: int = 9
    ts_signal: int = 10
    ts_wait: int = 11
    total_width: int = 12

    @classmethod
    def build(cls, base_width: int, *, has_worker_cap: bool) -> PhaseTableSchema:
        units = base_width
        head_publish = units + 1
        worker_cap = head_publish + 1
        stride = worker_cap + (1 if has_worker_cap else 0)
        flash_desc = stride + 1
        ts_signal = flash_desc + 1
        ts_wait = ts_signal + 1
        total_width = ts_wait + 1
        return cls(
            slot_width=max(base_width - 6, 1),
            units=units,
            head_publish=head_publish,
            worker_cap=worker_cap,
            has_worker_cap=has_worker_cap,
            stride=stride,
            flash_desc=flash_desc,
            ts_signal=ts_signal,
            ts_wait=ts_wait,
            total_width=total_width,
        )


@dataclass(frozen=True)
class TurnstileTablePlan:
    """Device-side L0 turnstile counter slots and runner wait masks."""

    edges: tuple[SyncEdge, ...] = ()
    signals: Mapping[int, int] = field(default_factory=dict)
    waits: Mapping[int, int] = field(default_factory=dict)
    cleared_barriers: frozenset[int] = frozenset()
    pre_body_runners: frozenset[int] = frozenset()
    arrived_slot: int = -1
    epoch_slot: int = -1
    count: int = 0


@dataclass(frozen=True)
class TableLayout:
    """Packed phase table, slot indirection tables, and phase-scratch sizing."""

    schema: PhaseTableSchema
    phase_table: tuple[tuple[int, ...], ...]
    phase_units: Mapping[int, int]
    phase_records: tuple[PhaseEmission, ...]
    phase_row_sources: tuple[tuple[int, ...], ...]
    tensor_arguments: tuple[TensorArgument, ...]
    resolved_slots: tuple[int, ...]
    dynamic_slots: tuple[int, ...]
    barrier_epochs: int
    has_batched_u1: bool
    batchable_u1_runners: frozenset[int]
    float_elements: int
    counter_count: int
    wait_counters: int
    has_split_k_contraction: bool = False


@dataclass(frozen=True)
class NonGemmRunnerSpec:
    """Typed dispatch specification for one non-GEMM device-body runner."""

    runner_id: int
    body_symbol: str
    slot_layouts: tuple[TensorBufferLayout | None, ...]
    scratch_name: str
    extra_kind: Literal["none", "argmax_or_split_k", "counted", "wr_turnstile", "phase_scratch"]
    wr_turnstile_eligible: bool = False
    has_head_publish: bool = False
    has_staging: bool = False
    flash_index: int | None = None
    has_flash_desc: bool = False
    internal_turnstile: bool = False


@dataclass(frozen=True)
class GemmRunnerSpec:
    """Typed dispatch specification for one table-GEMM runner."""

    runner_id: int
    gemm_variant: int
    symbol: str
    tile: tuple[int, int]
    spec: Mapping[str, Any]
    epilogue_kinds: tuple[tuple[str, tuple[Any, ...]], ...]
    has_publish: bool
    is_grouped: bool


@dataclass(frozen=True)
class RunnerRegistry:
    """All deduplicated device-body definitions and live dispatch runners."""

    used_runner_ids: frozenset[int]
    non_gemm_runners: Mapping[int, NonGemmRunnerSpec]
    gemm_runners: Mapping[int, GemmRunnerSpec]
    # Ordered ``(symbol, embedded_source)`` pairs emitted inside ``megabake_kernel``.
    body_definitions: tuple[tuple[str, str], ...]
    body_variant_count: int
    phase_runner_count: int


@dataclass(frozen=True)
class GemmTablePlan:
    """Table-launched TMA/tensor-core GEMM definitions, rows, and variant maps."""

    has_gemm: bool = False
    adapter: TableGemmAdapter | None = None
    epilogue_definitions: tuple[str, ...] = ()
    gemm_definitions: tuple[str, ...] = ()
    gemm_rows: tuple[tuple[int, ...], ...] = ()
    gemm_shapes: tuple[tuple[int, int, int, bool], ...] = ()
    gemm_splits: tuple[int, ...] = ()
    gemm_template_phases: tuple[int, ...] = ()
    gemm_variant_specs: Mapping[int, Mapping[str, Any]] = field(default_factory=dict)
    paired_variants: frozenset[int] = frozenset()
    live_gemm_variants: tuple[int, ...] = ()
    grouped_template_variant: Mapping[int, int] = field(default_factory=dict)
    grouped_sibling_alias: Mapping[int, int] = field(default_factory=dict)
    quack_siblings: tuple[SiblingGroup, ...] = ()
    dynamic_gemm_rows: tuple[int, ...] = ()

    @property
    def uses_shared_capacity(self) -> bool:
        return bool(self.adapter is not None and self.adapter.uses_shared_capacity)

    @property
    def descriptors_per_gemm(self) -> int:
        return (
            int(self.adapter.descriptors_per_gemm)
            if self.adapter is not None
            else DESCRIPTORS_PER_GEMM
        )


@dataclass(frozen=True)
class HoistedFlashEntry:
    """One FlashDecode phase whose K/V TMA descriptors are built in the prologue."""

    phase_index: int
    symbol: str
    flash_index: int
    k_col: int
    v_col: int


@dataclass(frozen=True)
class FlashInstantiation:
    """Typed constructor arguments for one module-level FlashDecode instance."""

    symbol: str
    spec: Mapping[str, Any]
    tile_n: int
    num_stages: int
    swap_qk: bool = False
    mbar_offset: int | None = None
    flag_offset: int | None = None


@dataclass(frozen=True)
class FlashTablePlan:
    """FlashDecode specs, hoisted descriptor entries, and host realizations."""

    adapter: FlashDecodeAdapter | None = None
    specs: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    hoisted: tuple[HoistedFlashEntry, ...] = ()
    realizations: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class TmaPlan:
    """TMA descriptor caching, rebuild flags, and dynamic slot partitions."""

    has_descriptors: bool = False
    cache_descriptors: bool = False
    slots: tuple[int, ...] = ()
    dynamic_count: int = 0
    flash_dynamic_count: int = 0
    valid_slot: int = 0
    rebuild_slot: int = 0
    gemm_rebuild_slot: int = 0
    bar_slot: int = 0
    epoch_slot: int = 0


@dataclass(frozen=True)
class SharedMemoryPlan:
    """Pure typed CTA shared-memory, attention staging, and persistent mbarrier plan."""

    shared_memory_bytes: int
    shared_union: bool
    has_shared_scratch: bool
    quack_capacity: int | None
    attention_staging_bytes: int
    attention_staging_offset: int | None
    attention_staging_mode: Literal[
        "none", "gemm_union", "gemm_direct", "worker_union", "standalone"
    ]
    attention_staging_union_bytes: int = 0
    persistent_mbar: bool = False
    persistent_mbar_gemm_variants: tuple[int, ...] = ()
    flash_mbar_standalone: bool = False
    flash_max_mbarriers: int = 0
    flash_max_flags: int = 0
    flash_persist_symbols: tuple[str, ...] = ()
    flash_instantiations: tuple[FlashInstantiation, ...] = ()
    scratch_elements: Mapping[int, int] = field(default_factory=dict)
    scratch_plan: KernelPlan | None = None

    @property
    def flash_mbar_storage(self) -> str:
        if not self.flash_persist_symbols:
            return "None"
        return "_flash_mbar" if self.flash_mbar_standalone else "_gemm_scratch"


@dataclass(frozen=True)
class CudaTableSchedule:
    """Complete verified post-lowering schedule IR consumed by verifier and emitter."""

    plan: KernelPlan
    execution: CudaExecutionPlan
    body_threads: int
    launch_threads: int
    selected: Mapping[str, SelectedBody]
    folded_norm_phases: frozenset[int]
    folded_argmax_phases: frozenset[int]
    warp_row_siblings: tuple[SiblingGroup, ...]
    table: TableLayout
    runners: RunnerRegistry
    gemm: GemmTablePlan
    flash: FlashTablePlan
    tma: TmaPlan
    smem: SharedMemoryPlan
    turnstiles: TurnstileTablePlan
    stall_timeout_ns: int = 0
    stall_inject_phase: int | None = None


__all__ = [
    "CODEGEN_ARCHITECTURES",
    "GEMM_A_COLUMN",
    "GEMM_BIAS_COLUMN",
    "GEMM_B_COLUMN",
    "GEMM_C_COLUMN",
    "GEMM_EPILOGUE_KIND_COLUMN",
    "GEMM_FUSED_START_COLUMN",
    "GEMM_PHASE_INDEX_COLUMN",
    "GEMM_PHASE_KIND_COLUMN",
    "GEMM_PHASE_SLOT_COLUMN",
    "GEMM_SECOND_A_COLUMN",
    "GEMM_VARIANT_COLUMN",
    "CudaTableSchedule",
    "FlashInstantiation",
    "FlashTablePlan",
    "GemmRunnerSpec",
    "GemmTablePlan",
    "HoistedFlashEntry",
    "MutableGemmRow",
    "MutablePhaseRow",
    "NonGemmRunnerSpec",
    "PhaseTableSchema",
    "RunnerRegistry",
    "SharedMemoryPlan",
    "TableLayout",
    "TmaPlan",
    "TurnstileTablePlan",
]
