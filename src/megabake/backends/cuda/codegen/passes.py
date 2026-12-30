"""Mechanical CUDA table-launch lowering: ``CudaExecutionPlan`` -> ``CudaTableSchedule``.

Strictly read-only with respect to ``plan.target_execution`` (invoking
``planning.scheduler.plan_cuda_execution`` only when ``plan.target_execution``
is ``None``). Decomposes lowering into focused builders instead of a single
monolithic context, resolves ``TableGemmAdapter`` / ``FlashDecodeAdapter``
dynamically via ``backend.py`` (``GENERATIONS``), and verifies that every
emitted body's ``tile_count`` matches ``CudaExecutionPlan.phase_units``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from ....codegen import PhaseEmission, TensorArgument, UnsupportedCodegen
from ....graph import DTYPE_BYTES, root_storage_id
from ....ir import TileBlockProgram
from ....memory import _round_up
from ....plan import KernelPlan, SelectedBody, TensorBufferLayout
from ....schedule import ScheduledPhase
from ...registry import provider
from ..bodies.attention.common import attention_input_value_ids
from ..bodies.contraction.emit import emit_grouped_warp_row_body
from ..config import (
    cta_timer_enabled,
    phase_timer_slots,
    stall_inject_phase,
    stall_timeout_ns,
)
from ..interface import FlashDecodeAdapter, TableGemmAdapter
from ..planning.execution_ir import CudaExecutionPlan, GemmPhaseDecision, SiblingGroup
from ..planning.folds import is_self_publishing, resolve_binding
from ..runtime.primitives import DESCRIPTORS_PER_GEMM
from ..runtime.state import STALL_COUNTER_SLOTS
from .ir import (
    GEMM_PHASE_SLOT_COLUMN,
    CudaTableSchedule,
    FlashTablePlan,
    GemmRunnerSpec,
    GemmTablePlan,
    HoistedFlashEntry,
    MutableGemmRow,
    MutablePhaseRow,
    NonGemmRunnerSpec,
    PhaseTableSchema,
    RunnerRegistry,
    TableLayout,
    TmaPlan,
    TurnstileTablePlan,
)
from .smem import GemmSharedMemoryAllocation, plan_gemm_shared_memory, plan_shared_memory


def _value_layout(plan: KernelPlan, value_id: str) -> TensorBufferLayout | None:
    if plan.graph is None:
        return None
    value = plan.graph.values[value_id]
    if value.shape is None or value.strides is None or value.dtype is None:
        if value.users:
            raise UnsupportedCodegen(f"table launch needs a static layout for {value_id}")
        return None
    return TensorBufferLayout(value.dtype, value.shape, value.strides, DTYPE_BYTES[value.dtype])


def _layout_key(layout: Any) -> tuple[Any, ...]:
    return (layout.dtype, tuple(layout.shape), tuple(layout.strides))


def _rename_jit_body(source: str, symbol: str) -> str:
    if not source.startswith("@cute.jit\ndef run("):
        raise ValueError("device body must start with '@cute.jit\\ndef run('")
    return source.replace("def run(", f"def {symbol}(", 1)


def _generate_device_body(
    selection: SelectedBody,
    *,
    workers: int | None = None,
    target_spec: Any = None,
    **counting: Any,
) -> Any:
    return provider(selection.body.provider, target=target_spec).emit(
        selection.program,
        selection.body,
        workers=workers,
        **counting,
    )


# ---------------------------------------------------------------------------
# Decomposed lowering builders (replaces the 94-field mutable god object)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LoweringEnv:
    """Immutable inputs unpacked from ``KernelPlan`` and ``CudaExecutionPlan``."""

    plan: KernelPlan
    execution: CudaExecutionPlan
    target: Any
    target_options: Any
    gemm_adapter: TableGemmAdapter | None
    flash_adapter: FlashDecodeAdapter | None
    has_gemm: bool
    body_threads: int
    selected: Mapping[str, SelectedBody]
    tensor_arguments: tuple[TensorArgument, ...]
    tensor_by_value: Mapping[str, list[TensorArgument]]
    tensor_index_by_name: Mapping[str, int]
    phase_by_index: Mapping[int, ScheduledPhase]
    phase_pos_by_index: Mapping[int, int]
    grouped_contraction_leaders: Mapping[int, list[ScheduledPhase]]
    grouped_contraction_followers: Mapping[int, int]
    warp_row_siblings: tuple[SiblingGroup, ...]
    quack_siblings: tuple[SiblingGroup, ...]

    @property
    def uses_shared_capacity(self) -> bool:
        return bool(self.gemm_adapter is not None and self.gemm_adapter.uses_shared_capacity)

    @property
    def descriptors_per_gemm(self) -> int:
        return (
            int(self.gemm_adapter.descriptors_per_gemm)
            if self.gemm_adapter is not None
            else DESCRIPTORS_PER_GEMM
        )

    def tensor_slot(self, value_id: str, region_id: str, role: str) -> int:
        argument = resolve_binding(self.tensor_by_value, value_id, region_id, role)
        if argument is None:
            raise UnsupportedCodegen(f"no tensor binding for {value_id}")
        return self.tensor_index_by_name[argument.name]


@dataclass
class _GemmState:
    """Mutable lowering state for table-launched GEMM variants and rows."""

    variants: dict[tuple[Any, ...], int] = field(default_factory=dict)
    grouped_template_variant: dict[int, int] = field(default_factory=dict)
    grouped_sibling_alias: dict[int, int] = field(default_factory=dict)
    row_mnk: list[tuple[int, int, int, bool]] = field(default_factory=list)
    epilogue_definitions: list[str] = field(default_factory=list)
    paired_variants: set[int] = field(default_factory=set)
    kernel_tiles: dict[int, tuple[int, int]] = field(default_factory=dict)
    variant_epilogues: dict[int, list[tuple[str, tuple[Any, ...]]]] = field(default_factory=dict)
    variant_specs: dict[int, dict[str, Any]] = field(default_factory=dict)
    shapes: list[tuple[int, int, int, bool]] = field(default_factory=list)
    template_phases: list[int] = field(default_factory=list)
    rows: list[MutableGemmRow] = field(default_factory=list)
    table: tuple[tuple[int, ...], ...] = ()
    of_phase: dict[int, int] = field(default_factory=dict)
    splits: list[int] = field(default_factory=list)
    scratch_bytes: set[int] = field(default_factory=set)
    runner_id_by_variant: dict[int, int] = field(default_factory=dict)
    resolved_columns: dict[int, int] = field(default_factory=dict)
    all_definitions: dict[int, str] = field(default_factory=dict)
    runners: dict[int, GemmRunnerSpec] = field(default_factory=dict)
    live_variants: tuple[int, ...] = ()
    definitions: tuple[str, ...] = ()
    dynamic_rows: tuple[int, ...] = ()
    smem_alloc: GemmSharedMemoryAllocation = field(default_factory=GemmSharedMemoryAllocation)


@dataclass
class _BodyState:
    """Mutable lowering state for device-body variants, runners, and FlashDecode."""

    variants: dict[tuple[Any, ...], tuple[str, int, Any]] = field(default_factory=dict)
    body_definitions: list[tuple[str, str]] = field(default_factory=list)
    flash_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    flash_choices_by_symbol: dict[str, Any] = field(default_factory=dict)
    flash_indices: dict[str, int] = field(default_factory=dict)
    flash_index_of_phase: dict[int, int] = field(default_factory=dict)
    hoisted_flash: list[HoistedFlashEntry] = field(default_factory=list)
    flash_desc_slots: dict[int, int] = field(default_factory=dict)
    runner_id_by_key: dict[tuple[Any, ...], int] = field(default_factory=dict)
    non_gemm_runners: dict[int, NonGemmRunnerSpec] = field(default_factory=dict)
    phase_records: list[PhaseEmission | None] = field(default_factory=list)
    emitted_by_phase: dict[int, tuple[str, int, str]] = field(default_factory=dict)
    resolved_columns: dict[int, int] = field(default_factory=dict)
    representative_phases: list[ScheduledPhase] = field(default_factory=list)
    scratch_elements: dict[int, int] = field(default_factory=dict)
    phase_scratch: dict[int, tuple[int, int]] = field(default_factory=dict)
    staged_head_dim: int = 0
    batchable_u1_runners: set[int] = field(default_factory=set)
    split_k_contractions: set[int] = field(default_factory=set)

    def register_body_variant(
        self, generated: Any, key: tuple[Any, ...], symbol: str | None = None
    ) -> tuple[str, int]:
        if key not in self.variants:
            symbol = symbol or f"_body_{len(self.variants)}"
            self.variants[key] = (symbol, len(self.variants), generated)
            self.body_definitions.append((symbol, _rename_jit_body(generated.source, symbol)))
        symbol, variant_id, _ = self.variants[key]
        return symbol, variant_id


@dataclass
class _TableState:
    """Mutable lowering state for the packed phase table, sync, and TMA slots."""

    phase_rows: list[MutablePhaseRow] = field(default_factory=list)
    float_elements: int = 0
    counter_count: int = 0
    turnstiles: TurnstileTablePlan = field(default_factory=TurnstileTablePlan)
    tma: TmaPlan = field(default_factory=TmaPlan)
    barrier_epochs: int = 0
    schema: PhaseTableSchema | None = None
    phase_table: tuple[tuple[int, ...], ...] = ()
    has_batched_u1: bool = False
    phase_row_sources: tuple[tuple[int, ...], ...] = ()
    resolved_slots: tuple[int, ...] = ()
    dynamic_slots: tuple[int, ...] = ()
    used_runner_ids: frozenset[int] = frozenset()


# ---------------------------------------------------------------------------
# Pass 1: Read-only unpack of CudaExecutionPlan + tensor argument table
# ---------------------------------------------------------------------------


def _prepare_env(plan: KernelPlan, ex: CudaExecutionPlan) -> _LoweringEnv:
    from ..backend import flash_adapter as lookup_flash_adapter
    from ..backend import table_gemm_adapter as lookup_gemm_adapter

    gemm_adapter: TableGemmAdapter | None = (
        lookup_gemm_adapter(ex.gemm_provider) if ex.gemm_provider else None
    )
    if gemm_adapter is None:
        gemm_adapter = next(
            (
                adapter
                for phase in plan.phases
                if (adapter := lookup_gemm_adapter(phase.body.provider)) is not None
            ),
            None,
        )
    flash_adapter: FlashDecodeAdapter | None = next(
        (
            adapter
            for phase in plan.phases
            if (adapter := lookup_flash_adapter(phase.body.provider)) is not None
        ),
        None,
    )

    tensor_arguments = tuple(
        TensorArgument(
            f"tensor_{index}",
            binding.value_id,
            binding.storage_id,
            binding.kind,
            binding.layout or _value_layout(plan, binding.value_id),
            binding.binding_name,
            binding.region_ids,
        )
        for index, binding in enumerate(plan.storage.bindings)
    )
    tensor_by_value: dict[str, list[TensorArgument]] = {}
    tensor_index_by_name: dict[str, int] = {}
    for index, argument in enumerate(tensor_arguments):
        tensor_by_value.setdefault(argument.value_id, []).append(argument)
        tensor_index_by_name[argument.name] = index

    phase_by_index = {phase.index: phase for phase in plan.phases}
    wr_groups = ex.sibling_groups_of("warp_row")
    quack_groups = ex.sibling_groups_of("quack_gemm") or ex.sibling_groups_of("quack")
    grouped_leaders = {
        g.leader_phase: [phase_by_index[m] for m in g.member_phases] for g in wr_groups
    }
    grouped_followers = ex.sibling_followers("warp_row")

    return _LoweringEnv(
        plan=plan,
        execution=ex,
        target=plan.selection.target,
        target_options=getattr(plan.selection, "target_options", None),
        gemm_adapter=gemm_adapter,
        flash_adapter=flash_adapter,
        has_gemm=bool(ex.has_gemm or gemm_adapter is not None),
        body_threads=ex.body_threads or plan.launch.threads_per_worker,
        selected=ex.selected,
        tensor_arguments=tensor_arguments,
        tensor_by_value=tensor_by_value,
        tensor_index_by_name=tensor_index_by_name,
        phase_by_index=phase_by_index,
        phase_pos_by_index={phase.index: pos for pos, phase in enumerate(plan.phases)},
        grouped_contraction_leaders=grouped_leaders,
        grouped_contraction_followers=grouped_followers,
        warp_row_siblings=wr_groups,
        quack_siblings=quack_groups,
    )


# ---------------------------------------------------------------------------
# Pass 2: Mechanical per-phase body & GEMM variant lowering
# ---------------------------------------------------------------------------


def _resolve_gemm_decision(
    env: _LoweringEnv,
    phase: ScheduledPhase,
    program: Any,
    adapter: TableGemmAdapter,
) -> tuple[
    tuple[int, int],
    int,
    bool,
    bool,
    bool,
    bool,
    int | None,
    bool,
    bool,
    int,
    tuple[int, ...] | None,
    int,
    int,
    tuple[int, int, int, bool],
]:
    rows, columns = program.store.shape
    reduction = next(
        domain.size for domain in program.iteration_domains if domain.axis in program.reduction_axes
    )
    dec: GemmPhaseDecision | None = env.execution.gemm_decisions.get(phase.index)
    if dec is None:
        tile, splits, bias, fused, paired, swap_ab = adapter.codegen_config(phase.body, program)
        c_operand = None
        add_to_output = False
        stream_k = False
        stream_k_slices = 0
        hybrid_tail: tuple[int, ...] | None = None
        row_shape = (
            (columns, rows, reduction, True) if swap_ab else (rows, columns, reduction, False)
        )
        default_tiles = (
            -(-columns // tile[0]) * -(-rows // tile[1])
            if swap_ab
            else -(-rows // tile[0]) * -(-columns // tile[1])
        )
        base_out_tiles = default_tiles
        out_tiles = default_tiles
    else:
        tile = dec.tile
        splits = dec.splits
        bias = dec.bias
        fused = dec.fused
        paired = dec.paired
        swap_ab = dec.swap_ab
        c_operand = dec.c_operand
        add_to_output = dec.add_to_output
        stream_k = dec.stream_k
        stream_k_slices = dec.stream_k_slices
        hybrid_tail = dec.hybrid_tail_spec
        row_shape = dec.row_shape
        base_out_tiles = dec.base_out_tiles
        out_tiles = dec.out_tiles

    workers = env.plan.launch.worker_count
    if stream_k and stream_k_slices <= 0 and out_tiles > 0:
        stream_k_slices = -(-workers // out_tiles) + 1
    return (
        tile,
        splits,
        bias,
        fused,
        paired,
        swap_ab,
        c_operand,
        add_to_output,
        stream_k,
        stream_k_slices,
        hybrid_tail,
        base_out_tiles,
        out_tiles,
        row_shape,
    )


def _lower_gemm_phase(
    env: _LoweringEnv,
    gemm: _GemmState,
    bodies: _BodyState,
    table: _TableState,
    phase: ScheduledPhase,
    selection: SelectedBody,
) -> None:
    adapter = env.gemm_adapter
    if adapter is None:
        raise UnsupportedCodegen(f"no TableGemmAdapter registered for {phase.body.provider!r}")
    program = selection.program
    rows, columns = program.store.shape
    reduction = next(
        domain.size for domain in program.iteration_domains if domain.axis in program.reduction_axes
    )
    (
        tile,
        splits,
        bias,
        fused,
        paired,
        swap_ab,
        c_operand,
        add_to_output,
        stream_k,
        stream_k_slices,
        hybrid_tail,
        base_out_tiles,
        out_tiles,
        row_shape,
    ) = _resolve_gemm_decision(env, phase, program, adapter)

    gemm.scratch_bytes.add(phase.body.scratch.size_bytes)
    fused_loads = adapter.epilogue_loads(program) if fused else ()
    fused_layouts = tuple(
        env.tensor_arguments[env.tensor_slot(load.value_id, phase.region_id, "input")].layout
        for load in fused_loads
    )

    gemm_key = (
        tile,
        phase.body.scratch.size_bytes,
        rows,
        columns,
        reduction,
        splits,
        bias,
        paired,
        c_operand,
        add_to_output,
        stream_k,
        stream_k_slices,
        hybrid_tail,
    )
    if gemm_key not in gemm.variants:
        gemm_variant = len(gemm.variants)
        gemm.variants[gemm_key] = gemm_variant
        gemm.kernel_tiles[gemm_variant] = (2 * tile[0], tile[1]) if paired else tile
        if paired:
            gemm.paired_variants.add(gemm_variant)
        gemm.shapes.append(row_shape)
        gemm.splits.append(splits)
        gemm.template_phases.append(phase.index)
        symbol = f"_gemm_{gemm_variant}"
        bodies.variants[("table_gemm", gemm_key)] = (symbol, len(bodies.variants), None)
        gemm.variant_specs[gemm_variant] = {
            "symbol": symbol,
            "scratch": phase.body.scratch.size_bytes,
            "splits": splits,
            "bias_features": columns if bias else 0,
            "swap_ab": swap_ab,
            "bias": bias,
            "paired": paired,
            "c_operand": c_operand,
            "add_to_output": add_to_output,
            "mnk": row_shape[:3],
            "stream_k": stream_k,
            "stream_k_slices": stream_k_slices,
            "hybrid_tail": hybrid_tail,
            "base_out_tiles": base_out_tiles,
        }

    gemm_variant = gemm.variants[gemm_key]
    epilogue_kind = 0
    if fused:
        canonical_epilogue = adapter.epilogue_source(
            program, phase.body, symbol="_epilogue", c_operand=c_operand, paired=paired
        )
        entry = (canonical_epilogue, tuple(_layout_key(layout) for layout in fused_layouts))
        kinds = gemm.variant_epilogues.setdefault(gemm_variant, [])
        known = [
            (source, tuple(_layout_key(layout) for layout in layouts)) for source, layouts in kinds
        ]
        if entry not in known:
            kinds.append((entry[0], fused_layouts))
            gemm.epilogue_definitions.append(
                adapter.epilogue_source(
                    program,
                    phase.body,
                    symbol=f"_epilogue_{gemm_variant}_{len(kinds)}",
                    c_operand=c_operand,
                    paired=paired,
                )
            )
            known.append(entry)
        epilogue_kind = known.index(entry) + 1

    body_symbol, body_variant_id, _ = bodies.variants[("table_gemm", gemm_key)]
    gemm_slots = [env.tensor_slot(load.value_id, phase.region_id, "input") for load in program.loads]
    dropped_fused = 1 if add_to_output else len(fused_loads)
    fused_slots = () if add_to_output else tuple(gemm_slots[len(program.loads) - dropped_fused :])
    del gemm_slots[len(program.loads) - dropped_fused :]
    second_a_slot = gemm_slots.pop() + 1 if paired else 0
    bias_slot = gemm_slots.pop() + 1 if bias else 0
    if swap_ab:
        gemm_slots = [gemm_slots[1], gemm_slots[0], *gemm_slots[2:]]
    gemm_slots.append(env.tensor_slot(selection.outputs[0], phase.region_id, "output"))

    gemm_index = len(gemm.rows)
    gemm.of_phase[phase.index] = gemm_index
    gemm.rows.append(
        MutableGemmRow(
            variant=gemm_variant,
            slot_a=gemm_slots[0],
            slot_b=gemm_slots[1],
            slot_c=gemm_slots[2],
            bias_slot=bias_slot,
            second_a_slot=second_a_slot,
            epilogue_kind=epilogue_kind,
            fused_slots=fused_slots,
        )
    )
    gemm.row_mnk.append(row_shape)

    if stream_k:
        bodies.phase_scratch[phase.index] = (
            out_tiles * max(1, stream_k_slices - 1) * tile[0] * tile[1],
            out_tiles,
        )
    elif hybrid_tail is not None:
        bodies.phase_scratch[phase.index] = (
            hybrid_tail[2] * max(1, hybrid_tail[3] - 1) * 2 * tile[0] * tile[1],
            hybrid_tail[2],
        )
    elif splits > 1:
        output_tiles = -(-gemm.shapes[gemm_variant][0] // tile[0]) * -(
            -gemm.shapes[gemm_variant][1] // tile[1]
        )
        if adapter.uses_shared_capacity:
            bodies.phase_scratch[phase.index] = (output_tiles * tile[0] * tile[1], output_tiles)
        else:
            bodies.phase_scratch[phase.index] = (
                output_tiles * splits * tile[0] * tile[1] * (2 if paired else 1),
                output_tiles,
            )

    runner_key = ("table_gemm", gemm_variant)
    if runner_key not in bodies.runner_id_by_key:
        bodies.representative_phases.append(phase)
        bodies.runner_id_by_key[runner_key] = len(bodies.runner_id_by_key)
        gemm.runner_id_by_variant[gemm_variant] = bodies.runner_id_by_key[runner_key]
    runner_id = bodies.runner_id_by_key[runner_key]
    gemm_resolved = (
        gemm_slots[-1],
        *((bias_slot - 1,) if bias_slot else ()),
        *fused_slots,
    )
    gemm.resolved_columns[phase.index] = len(gemm_resolved)
    table.phase_rows.append(
        MutablePhaseRow(
            variant=runner_id,
            barrier=int(phase.barrier is not None),
            slots=[gemm_index, epilogue_kind, *gemm_resolved],
        )
    )
    bodies.emitted_by_phase[phase.index] = (
        f"{body_symbol}.run_table",
        body_variant_id,
        phase.body.name,
    )
    bodies.phase_records.append(
        PhaseEmission(
            phase.index,
            phase.region_id,
            f"{body_symbol}.run_table",
            body_variant_id,
            phase.body.provider,
            phase.body.name,
            phase.work_item_count,
            phase.work_item_count,
            phase.barrier.id if phase.barrier else None,
        )
    )


def _lower_grouped_contraction_phase(
    env: _LoweringEnv,
    bodies: _BodyState,
    table: _TableState,
    phase: ScheduledPhase,
    selection: SelectedBody,
) -> None:
    ex = env.execution
    if phase.index in env.grouped_contraction_followers:
        leader_idx = env.grouped_contraction_followers[phase.index]
        l_sym, l_var_id, l_name = bodies.emitted_by_phase[leader_idx]
        bodies.resolved_columns[phase.index] = 0
        table.phase_rows.append(MutablePhaseRow(variant=0, barrier=int(phase.barrier is not None)))
        bodies.phase_records.append(
            PhaseEmission(
                phase.index,
                phase.region_id,
                l_sym,
                l_var_id,
                phase.body.provider,
                l_name,
                phase.work_item_count,
                0,
                phase.barrier.id if phase.barrier else None,
            )
        )
        return

    grp_phases = env.grouped_contraction_leaders[phase.index]
    grp_progs = [env.selected[gp.region_id].program for gp in grp_phases]
    norm_prog = env.selected[ex.norm_folds[phase.index]].program if phase.index in ex.norm_folds else None
    generated = emit_grouped_warp_row_body(
        grp_progs,
        selection.body,
        env.plan.launch.worker_count,
        norm=norm_prog,
        turnstile_wait=ex.wr_turnstile_eligible,
        target=env.target,
    )
    expected_units = ex.phase_units[phase.index]
    if generated.tile_count != expected_units:
        raise UnsupportedCodegen(
            f"grouped contraction phase {phase.index} emitted tile_count={generated.tile_count} "
            f"!= CudaExecutionPlan phase_units={expected_units}"
        )
    bodies.scratch_elements[phase.index] = generated.scratch_elements
    step = generated.work_step
    body_symbol, body_variant_id = bodies.register_body_variant(
        generated,
        ("contraction_grouped", tuple(gp.body.name for gp in grp_phases), generated.source),
    )
    bodies.emitted_by_phase[phase.index] = (body_symbol, body_variant_id, selection.body.name)
    slots = [env.tensor_slot(grp_progs[0].loads[0].value_id, phase.region_id, "input")]
    for gp, gprog in zip(grp_phases, grp_progs, strict=True):
        slots.append(env.tensor_slot(gprog.loads[1].value_id, gp.region_id, "input"))
        slots.append(env.tensor_slot(env.selected[gp.region_id].outputs[0], gp.region_id, "output"))
    if phase.index in ex.norm_folds:
        norm_region = ex.norm_folds[phase.index]
        slots.extend(
            env.tensor_slot(value_id, norm_region, "input")
            for value_id in dict.fromkeys(
                load.value_id for load in env.selected[norm_region].program.loads
            )
        )
    runner_key = (
        (
            (
                body_symbol,
                tuple(_layout_key(env.tensor_arguments[slot].layout) for slot in slots),
                step,
            ),
        ),
        phase.body.scratch.size_bytes,
        bodies.scratch_elements.get(phase.index),
        None,
    )
    if runner_key not in bodies.runner_id_by_key:
        runner_id = len(bodies.runner_id_by_key)
        bodies.runner_id_by_key[runner_key] = runner_id
        bodies.representative_phases.append(phase)
        scratch_name = f"_scratch_{phase.index}" if phase.body.scratch.size_bytes else "None"
        bodies.non_gemm_runners[runner_id] = NonGemmRunnerSpec(
            runner_id=runner_id,
            body_symbol=body_symbol,
            slot_layouts=tuple(env.tensor_arguments[slot].layout for slot in slots),
            scratch_name=scratch_name,
            extra_kind="wr_turnstile" if ex.wr_turnstile_eligible else "none",
            wr_turnstile_eligible=ex.wr_turnstile_eligible,
        )
    runner_id = bodies.runner_id_by_key[runner_key]
    bodies.resolved_columns[phase.index] = len(slots)
    table.phase_rows.append(
        MutablePhaseRow(variant=runner_id, barrier=int(phase.barrier is not None), slots=list(slots))
    )
    bodies.phase_records.append(
        PhaseEmission(
            phase.index,
            phase.region_id,
            body_symbol,
            body_variant_id,
            phase.body.provider,
            selection.body.name,
            phase.work_item_count,
            generated.tile_count,
            phase.barrier.id if phase.barrier else None,
        )
    )


def _lower_body_phase(
    env: _LoweringEnv,
    bodies: _BodyState,
    table: _TableState,
    phase: ScheduledPhase,
    selection: SelectedBody,
) -> None:
    ex = env.execution
    if phase.index in ex.folded_norm_phases or phase.index in ex.folded_argmax_phases:
        bodies.resolved_columns[phase.index] = 0
        table.phase_rows.append(MutablePhaseRow(variant=0, barrier=int(phase.barrier is not None)))
        bodies.phase_records.append(None)
        return

    counted = ex.counted
    wr_dec = ex.warp_row_decisions.get(phase.index)
    counting: dict[str, Any] = {}
    if phase.index in counted.wait_blocks:
        counting["wait_block"] = counted.wait_blocks[phase.index]
    if phase.index in counted.publish_bases and is_self_publishing(phase.body):
        counting["publish_tile"] = True
    if phase.index in counted.head_publish_bases:
        counting["publish_heads"] = True
    if phase.index in ex.norm_folds:
        counting["norm"] = env.selected[ex.norm_folds[phase.index]].program
    if phase.index in ex.argmax_folds:
        counting["argmax_fused"] = True

    if selection.body.provider == "contraction":
        counting["target"] = env.target
        if ex.wr_turnstile_eligible:
            counting["turnstile_wait"] = True
            if wr_dec is not None and wr_dec.epilogue_only_turnstile:
                counting["epilogue_only_turnstile"] = True
        if wr_dec is not None and wr_dec.split_k > 1:
            counting["split_k"] = int(wr_dec.split_k)
    attn_dec = ex.attention_decisions.get(phase.index)
    flash_choice = attn_dec.flash_choice if attn_dec is not None else None
    if selection.body.provider in {"attention", "flash_decode"}:
        if ex.wr_turnstile_eligible:
            counting["turnstile_wait"] = True
        if flash_choice is not None:
            counting["flash_choice"] = flash_choice
    if selection.body.provider == "flash_decode":
        counting["hoist_descriptors"] = True

    workers = ex.phase_workers.get(
        phase.index, 1 if phase.recompute else env.plan.launch.worker_count
    )
    generated = _generate_device_body(
        selection, workers=workers, target_spec=env.target, **counting
    )
    expected_units = ex.phase_units[phase.index]
    if generated.tile_count != expected_units:
        raise UnsupportedCodegen(
            f"phase {phase.index} ({selection.body.provider}/{selection.body.name}) emitted "
            f"tile_count={generated.tile_count} != CudaExecutionPlan phase_units={expected_units}"
        )

    flash = getattr(generated, "flash", None)
    flash_kv_cols = getattr(generated, "flash_kv_columns", None)
    if flash is not None:
        flash_symbol, flash_spec = flash
        if flash_symbol not in bodies.flash_indices:
            bodies.flash_indices[flash_symbol] = len(bodies.flash_specs)
            bodies.flash_specs[flash_symbol] = flash_spec
            if flash_choice is not None:
                bodies.flash_choices_by_symbol[flash_symbol] = flash_choice
        bodies.flash_index_of_phase[phase.index] = bodies.flash_indices[flash_symbol]
        if flash_kv_cols is not None:
            bodies.flash_desc_slots[phase.index] = len(bodies.hoisted_flash)
            bodies.hoisted_flash.append(
                HoistedFlashEntry(
                    phase_index=phase.index,
                    symbol=flash_symbol,
                    flash_index=bodies.flash_indices[flash_symbol],
                    k_col=flash_kv_cols[0],
                    v_col=flash_kv_cols[1],
                )
            )
    if getattr(generated, "staging", False):
        bodies.staged_head_dim = max(bodies.staged_head_dim, selection.program.store.shape[-1])
    scratch_floats = getattr(generated, "phase_floats", 0)
    scratch_counters = getattr(generated, "phase_counters", 0)
    if (
        selection.body.provider == "contraction"
        and scratch_floats > 0
        and phase.index not in ex.argmax_folds
    ):
        bodies.split_k_contractions.add(phase.index)
    if scratch_floats or scratch_counters:
        bodies.phase_scratch[phase.index] = (scratch_floats, scratch_counters)
    if getattr(generated, "__dataclass_fields__", {}).get("scratch_elements") is not None:
        bodies.scratch_elements[phase.index] = generated.scratch_elements
    elif selection.body.scratch.size_bytes > phase.body.scratch.size_bytes:
        widened_elems = -(
            -selection.body.scratch.size_bytes // DTYPE_BYTES[selection.program.accumulator_dtype]
        )
        if selection.body.provider in {"attention", "flash_decode"}:
            bodies.scratch_elements[phase.index] = widened_elems

    step = generated.work_step
    body_symbol, body_variant_id = bodies.register_body_variant(
        generated, (phase.body.provider, phase.body.name, generated.source)
    )
    bodies.emitted_by_phase[phase.index] = (body_symbol, body_variant_id, selection.body.name)
    program_input_ids = (
        attention_input_value_ids(selection.program)
        if selection.program.family == "attention"
        else tuple(dict.fromkeys(load.value_id for load in selection.program.loads))
    )
    slots = [env.tensor_slot(value_id, phase.region_id, "input") for value_id in program_input_ids]
    if phase.index in ex.argmax_folds:
        am_phase = env.phase_by_index[ex.argmax_folds[phase.index]]
        am_out = env.selected[am_phase.region_id].outputs[0]
        slots.append(env.tensor_slot(am_out, am_phase.region_id, "output"))
    elif isinstance(selection.program, TileBlockProgram):
        for store in selection.program.stores:
            slots.append(env.tensor_slot(store.value_id, phase.region_id, "output"))
    else:
        slots.append(env.tensor_slot(selection.outputs[0], phase.region_id, "output"))
    if phase.index in ex.norm_folds:
        norm_region = ex.norm_folds[phase.index]
        slots.extend(
            env.tensor_slot(value_id, norm_region, "input")
            for value_id in dict.fromkeys(
                load.value_id for load in env.selected[norm_region].program.loads
            )
        )

    flash_index = bodies.flash_index_of_phase.get(phase.index)
    runner_key = (
        (
            (
                body_symbol,
                tuple(_layout_key(env.tensor_arguments[slot].layout) for slot in slots),
                step,
            ),
        ),
        phase.body.scratch.size_bytes,
        bodies.scratch_elements.get(phase.index),
        flash_index,
    )
    scratch_name = (
        f"_scratch_{phase.index}"
        if (phase.body.scratch.size_bytes or bodies.scratch_elements.get(phase.index, 0))
        else "None"
    )
    if runner_key not in bodies.runner_id_by_key:
        runner_id = len(bodies.runner_id_by_key)
        bodies.runner_id_by_key[runner_key] = runner_id
        bodies.representative_phases.append(phase)
        if phase.index in ex.argmax_folds or phase.index in bodies.split_k_contractions:
            extra_kind = "argmax_or_split_k"
        elif phase.index in counted.wait_blocks or (
            phase.index in counted.publish_bases and is_self_publishing(phase.body)
        ):
            extra_kind = "counted"
        elif ex.wr_turnstile_eligible and phase.body.provider == "contraction":
            extra_kind = "wr_turnstile"
        elif getattr(generated, "phase_floats", 0) or getattr(generated, "phase_counters", 0):
            extra_kind = "phase_scratch"
        else:
            extra_kind = "none"
        bodies.non_gemm_runners[runner_id] = NonGemmRunnerSpec(
            runner_id=runner_id,
            body_symbol=body_symbol,
            slot_layouts=tuple(env.tensor_arguments[slot].layout for slot in slots),
            scratch_name=scratch_name,
            extra_kind=extra_kind,
            wr_turnstile_eligible=ex.wr_turnstile_eligible and phase.body.provider == "contraction",
            has_head_publish=phase.index in counted.head_publish_bases,
            has_staging=bool(getattr(generated, "staging", False)),
            flash_index=flash_index,
            has_flash_desc=flash_index is not None and phase.index in bodies.flash_desc_slots,
            internal_turnstile=bool(getattr(generated, "internal_turnstile", False)),
        )
    runner_id = bodies.runner_id_by_key[runner_key]
    if phase.index in ex.batchable_u1_phases:
        bodies.batchable_u1_runners.add(runner_id)
    bodies.resolved_columns[phase.index] = len(slots)
    table.phase_rows.append(
        MutablePhaseRow(variant=runner_id, barrier=int(phase.barrier is not None), slots=list(slots))
    )
    bodies.phase_records.append(
        PhaseEmission(
            phase.index,
            phase.region_id,
            body_symbol,
            body_variant_id,
            phase.body.provider,
            selection.body.name,
            phase.work_item_count,
            generated.tile_count,
            phase.barrier.id if phase.barrier else None,
        )
    )


def _link_folded_phase_records(env: _LoweringEnv, bodies: _BodyState) -> None:
    """Point folded norm/argmax phases' source-map records to the fused host body."""
    ex = env.execution
    norm_host_by_region: dict[str, int] = {}
    for consumer_idx, norm_region in ex.norm_folds.items():
        host = env.grouped_contraction_followers.get(consumer_idx, consumer_idx)
        norm_host_by_region.setdefault(norm_region, host)
    argmax_host_by_phase: dict[int, int] = {
        am_idx: c_idx for c_idx, am_idx in ex.argmax_folds.items()
    }
    for pos, phase in enumerate(env.plan.phases):
        if bodies.phase_records[pos] is not None:
            continue
        host_idx = (
            norm_host_by_region.get(phase.region_id)
            if phase.index in ex.folded_norm_phases
            else argmax_host_by_phase.get(phase.index)
        )
        assert host_idx is not None and host_idx in bodies.emitted_by_phase
        sym, var_id, name = bodies.emitted_by_phase[host_idx]
        bodies.phase_records[pos] = PhaseEmission(
            phase.index,
            phase.region_id,
            sym,
            var_id,
            phase.body.provider,
            name,
            phase.work_item_count,
            0,
            phase.barrier.id if phase.barrier else None,
        )


# ---------------------------------------------------------------------------
# Pass 3: Phase scratch offsets & counted publish/wait columns
# ---------------------------------------------------------------------------


def _assign_phase_scratch_and_counted(
    env: _LoweringEnv, bodies: _BodyState, table: _TableState
) -> None:
    counted = env.execution.counted
    float_elements = 0
    base_counters = STALL_COUNTER_SLOTS + counted.wait_counters
    counter_count = base_counters
    float_offset, counter_offset = 0, base_counters
    for index, phase in enumerate(env.plan.phases):
        floats, counters = bodies.phase_scratch.get(phase.index, (0, 0))
        if floats or counters:
            if floats:
                float_offset = _round_up(float_offset, 4)
            row = table.phase_rows[index]
            row.aux0 = float_offset
            row.aux1 = counter_offset
            float_offset += floats
            counter_offset += counters
            float_elements = max(float_elements, float_offset)
            counter_count = max(counter_count, counter_offset)
        if phase.barrier is not None:
            float_offset, counter_offset = 0, base_counters

    for index, phase in enumerate(env.plan.phases):
        if phase.index in counted.publish_bases and phase.index in counted.wait_bases:
            raise UnsupportedCodegen(f"phase {phase.index} would both publish and wait")
        if phase.index in counted.publish_bases:
            row = table.phase_rows[index]
            row.aux0 = 1
            row.aux1 = counted.publish_bases[phase.index]
        if phase.index in counted.wait_bases:
            row = table.phase_rows[index]
            if row.aux0 or row.aux1:
                raise UnsupportedCodegen(f"counted GEMV phase {phase.index} has phase scratch")
            row.aux0 = 2
            row.aux1 = counted.wait_bases[phase.index]

    table.float_elements = float_elements
    table.counter_count = counter_count


# ---------------------------------------------------------------------------
# Pass 4: Mechanical Quack sibling variant table from CudaExecutionPlan
# ---------------------------------------------------------------------------


def _build_quack_sibling_variants(
    env: _LoweringEnv, gemm: _GemmState, bodies: _BodyState, table: _TableState
) -> None:
    for grp in env.quack_siblings:
        leader_idx = grp.leader_phase
        first_pos = env.phase_pos_by_index[leader_idx]
        member_rows = [gemm.rows[gemm.of_phase[m]] for m in grp.member_phases]
        member_mnks = [gemm.row_mnk[gemm.of_phase[m]] for m in grp.member_phases]
        first_variant = member_rows[0].variant
        scratch_b = gemm.variant_specs[first_variant]["scratch"]
        tile_m, tile_n = gemm.kernel_tiles[first_variant]
        n_val = member_mnks[0][1]
        k_val = member_mnks[0][2]
        leader_dec = env.execution.gemm_decisions.get(leader_idx)
        seg_tiles = (
            leader_dec.segment_tiles
            if (leader_dec is not None and leader_dec.segment_tiles)
            else tuple(mnk[0] // tile_m for mnk in member_mnks)
        )
        max_m = max(mnk[0] for mnk in member_mnks)
        grouped_key = (
            "grouped",
            (tile_m, tile_n),
            scratch_b,
            n_val,
            max_m,
            k_val,
            seg_tiles,
        )
        if grouped_key not in gemm.variants:
            grouped_variant = len(gemm.variants)
            gemm.variants[grouped_key] = grouped_variant
            gemm.kernel_tiles[grouped_variant] = (tile_m, tile_n)
            gemm.shapes.append((max_m, n_val, k_val, True))
            gemm.grouped_template_variant[grouped_variant] = next(
                r.variant
                for r, mnk in zip(member_rows, member_mnks, strict=True)
                if mnk[0] == max_m
            )
            symbol = f"_gemm_{grouped_variant}"
            bodies.variants[("table_gemm", grouped_key)] = (symbol, len(bodies.variants), None)
            gemm.variant_specs[grouped_variant] = {
                "symbol": symbol,
                "scratch": scratch_b,
                "splits": 1,
                "bias_features": 0,
                "swap_ab": True,
                "bias": False,
                "paired": False,
                "c_operand": None,
                "add_to_output": False,
                "mnk": (max_m, n_val, k_val),
                "stream_k": False,
                "segment_tiles": seg_tiles,
            }
            r_key = ("table_gemm", grouped_variant)
            bodies.runner_id_by_key[r_key] = len(bodies.runner_id_by_key)
            gemm.runner_id_by_variant[grouped_variant] = bodies.runner_id_by_key[r_key]
        grouped_variant = gemm.variants[grouped_key]
        for row in member_rows:
            gemm.grouped_sibling_alias.setdefault(row.variant, grouped_variant)
        table.phase_rows[first_pos].variant = gemm.runner_id_by_variant[grouped_variant]


# ---------------------------------------------------------------------------
# Pass 5: Apply rotations & L0 turnstile plan (read-only)
# ---------------------------------------------------------------------------


def _apply_rotations_and_sync(
    env: _LoweringEnv, bodies: _BodyState, table: _TableState
) -> None:
    ex = env.execution
    for pos, phase in enumerate(env.plan.phases):
        table.phase_rows[pos].rotation = ex.rotations.get(pos, ex.rotations.get(phase.index, 0))

    sync = ex.sync
    if sync.count > 0:
        arrived_slot = table.counter_count
        epoch_slot = table.counter_count + sync.count
        table.counter_count += sync.count + 1
    else:
        arrived_slot = -1
        epoch_slot = -1

    for pos in sync.cleared_barriers:
        table.phase_rows[pos].barrier = 0
        rec = bodies.phase_records[pos]
        if rec is not None:
            bodies.phase_records[pos] = replace(rec, barrier=None)

    pre_body_runners = frozenset(
        table.phase_rows[env.phase_pos_by_index[p_idx]].variant
        for p_idx in sync.pre_body_wait_phases
        if p_idx in env.phase_pos_by_index
    )
    table.turnstiles = TurnstileTablePlan(
        edges=sync.edges,
        signals=dict(sync.signals),
        waits=dict(sync.waits),
        cleared_barriers=sync.cleared_barriers,
        pre_body_runners=pre_body_runners,
        arrived_slot=arrived_slot,
        epoch_slot=epoch_slot,
        count=sync.count,
    )


# ---------------------------------------------------------------------------
# Pass 6: GEMM SMEM capacity, persistent mbarriers & GemmRunnerSpec records
# ---------------------------------------------------------------------------


def _plan_gemm_smem_and_runners(
    env: _LoweringEnv, gemm: _GemmState, bodies: _BodyState
) -> None:
    adapter = env.gemm_adapter
    gemm.smem_alloc = plan_gemm_shared_memory(
        env.plan,
        target=env.target,
        has_gemm=env.has_gemm,
        gemm_adapter=adapter,
        representative_phases=bodies.representative_phases,
        scratch_elements=bodies.scratch_elements,
        kernel_tiles=gemm.kernel_tiles,
        variant_specs=gemm.variant_specs,
    )

    publish_bases = env.execution.counted.publish_bases
    for gemm_variant, spec in gemm.variant_specs.items():
        kinds = tuple(gemm.variant_epilogues.get(gemm_variant, ()))
        epilogues = "".join(
            f"_epilogue_{gemm_variant}_{kind}, " for kind in range(1, len(kinds) + 1)
        )
        assert adapter is not None
        gemm.all_definitions[gemm_variant] = adapter.table_definition(
            spec, gemm.kernel_tiles[gemm_variant], epilogues
        )
        runner_id = gemm.runner_id_by_variant[gemm_variant]
        gemm.runners[runner_id] = GemmRunnerSpec(
            runner_id=runner_id,
            gemm_variant=gemm_variant,
            symbol=spec["symbol"],
            tile=gemm.kernel_tiles[gemm_variant],
            spec=spec,
            epilogue_kinds=kinds,
            has_publish=bool(
                publish_bases and spec["splits"] == 1 and adapter.uses_shared_capacity
            ),
            is_grouped=bool(spec.get("segment_tiles")),
        )


# ---------------------------------------------------------------------------
# Pass 7: Pack phase_table, prune zero-unit rows, batch u=1 rows & TMA slots
# ---------------------------------------------------------------------------


def _finalize_phase_table_and_slots(
    env: _LoweringEnv, gemm: _GemmState, bodies: _BodyState, table: _TableState
) -> None:
    plan = env.plan
    ex = env.execution
    ts = table.turnstiles
    base_width = max(row.base_width for row in table.phase_rows)

    has_tma_descriptors = bool(env.has_gemm or bodies.hoisted_flash)
    cache_tma_desc = has_tma_descriptors
    tma_valid_slot = tma_rebuild_slot = tma_gemm_rebuild_slot = tma_bar_slot = tma_epoch_slot = 0
    if cache_tma_desc:
        tma_valid_slot = table.counter_count
        tma_rebuild_slot = table.counter_count + 1
        tma_gemm_rebuild_slot = table.counter_count + 2
        tma_bar_slot = table.counter_count + 3
        tma_epoch_slot = table.counter_count + 4
        table.counter_count += 5

    phase_epoch_offset = 1 if (not has_tma_descriptors or cache_tma_desc) else 2
    ordinal = phase_epoch_offset
    for index, phase in enumerate(plan.phases):
        if phase.barrier is not None and index not in ts.cleared_barriers:
            table.phase_rows[index].barrier = ordinal
            ordinal += 1
    table.barrier_epochs = ordinal

    schema = PhaseTableSchema.build(base_width, has_worker_cap=bool(ex.partitions))
    table.schema = schema
    desc_per_gemm = env.descriptors_per_gemm

    phase_table = tuple(
        row.to_base_tuple(base_width)
        + (
            min(ex.phase_units[plan.phases[index].index], ex.partitions[plan.phases[index].index][0])
            if plan.phases[index].index in ex.partitions
            else ex.phase_units[plan.phases[index].index],
        )
        + (ex.counted.head_publish_bases.get(plan.phases[index].index, 0),)
        + (
            (ex.partitions.get(plan.phases[index].index, (0, 0))[0],)
            if schema.has_worker_cap
            else ()
        )
        + (ex.strides.get(plan.phases[index].index, 0),)
        + (
            (
                len(gemm.rows) * desc_per_gemm
                + bodies.flash_desc_slots[plan.phases[index].index] * 2
            )
            * 16
            if plan.phases[index].index in bodies.flash_desc_slots
            else 0,
        )
        + (ts.signals.get(index, 0),)
        + (ts.waits.get(plan.phases[index].index, 0),)
        for index, row in enumerate(table.phase_rows)
    )

    live_phase_indices = list(range(len(phase_table)))
    if not cta_timer_enabled() and not phase_timer_slots() and stall_inject_phase() is None:
        live_phase_indices = [
            idx
            for idx, pt_row in enumerate(phase_table)
            if not (
                pt_row[schema.units] == 0
                and pt_row[schema.barrier] == 0
                and pt_row[schema.rotation] != -2
                and pt_row[schema.ts_signal] == 0
                and pt_row[schema.ts_wait] == 0
            )
        ]
        if not live_phase_indices:
            live_phase_indices = [0]
    if len(live_phase_indices) != len(phase_table):
        old_to_new_phase = {old_i: new_i for new_i, old_i in enumerate(live_phase_indices)}
        phase_table = tuple(phase_table[i] for i in live_phase_indices)
        bodies.hoisted_flash = [
            replace(entry, phase_index=old_to_new_phase[entry.phase_index])
            for entry in bodies.hoisted_flash
            if entry.phase_index in old_to_new_phase
        ]

    has_batched_u1 = False
    phase_row_sources: list[tuple[int, ...]] = [(idx,) for idx in live_phase_indices]
    if (
        not cta_timer_enabled()
        and not phase_timer_slots()
        and stall_inject_phase() is None
        and ex.batchable_u1_phases
        and bodies.batchable_u1_runners
        and not env.has_gemm
    ):
        batched_rows: list[tuple[int, ...]] = []
        batched_sources: list[tuple[int, ...]] = []
        i_b = 0
        n_pt = len(phase_table)
        workers_b = plan.launch.worker_count

        def _can_batch_row(table_idx: int, variant: int | None = None) -> bool:
            row = phase_table[table_idx]
            orig_phase_idx = plan.phases[live_phase_indices[table_idx]].index
            return (
                orig_phase_idx in ex.batchable_u1_phases
                and (
                    row[schema.variant] == variant
                    if variant is not None
                    else row[schema.variant] in bodies.batchable_u1_runners
                )
                and row[schema.units] == 1
                and row[schema.barrier] == 0
                and row[schema.rotation] >= 0
                and row[schema.aux0] == 0
                and row[schema.aux1] == 0
                and row[schema.ts_signal] == 0
                and row[schema.ts_wait] == 0
                and row[schema.stride] == 0
            )

        while i_b < n_pt:
            r_b = phase_table[i_b]
            if _can_batch_row(i_b):
                j_b = i_b + 1
                while (
                    j_b < n_pt
                    and j_b - i_b < workers_b
                    and _can_batch_row(j_b, r_b[schema.variant])
                ):
                    j_b += 1
                run_len = j_b - i_b
                if run_len >= 2:
                    has_batched_u1 = True
                    new_row = list(r_b)
                    new_row[schema.rotation] = 0
                    new_row[schema.slot_row] = i_b
                    new_row[schema.aux0] = 1
                    new_row[schema.units] = run_len
                    batched_rows.append(tuple(new_row))
                    batched_sources.append(tuple(live_phase_indices[i_b:j_b]))
                    i_b = j_b
                    continue
            new_row = list(r_b)
            new_row[schema.slot_row] = i_b
            batched_rows.append(tuple(new_row))
            batched_sources.append((live_phase_indices[i_b],))
            i_b += 1
        if has_batched_u1:
            phase_table = tuple(batched_rows)
            phase_row_sources = batched_sources

    table.phase_table = phase_table
    table.has_batched_u1 = has_batched_u1
    table.phase_row_sources = tuple(phase_row_sources)

    def _resolves(pos: int, column: int) -> bool:
        p_idx = plan.phases[pos].index
        if p_idx in gemm.resolved_columns:
            first = GEMM_PHASE_SLOT_COLUMN
            return first <= column < first + gemm.resolved_columns[p_idx]
        return column < bodies.resolved_columns.get(p_idx, 0)

    resolved = [
        table.phase_rows[pos].slots[column] if _resolves(pos, column) else None
        for pos in live_phase_indices
        for column in range(schema.slot_width)
    ]
    table.resolved_slots = tuple(0 if slot is None else slot for slot in resolved)
    gemm_row_width = max((row.width for row in gemm.rows), default=0)
    gemm.table = tuple(row.to_tuple(gemm_row_width) for row in gemm.rows)

    graph_for_slots = plan.graph
    binding_kinds_by_val: dict[str, set[str]] = {}
    for b in plan.storage.bindings:
        binding_kinds_by_val.setdefault(b.value_id, set()).add(b.kind)

    def _is_dynamic_argument(argument: TensorArgument) -> bool:
        if argument.layout is None:
            return False
        if argument.kind in {"input", "state", "output"}:
            return True
        if argument.kind != "alias":
            return False
        if graph_for_slots is None:
            return True
        root_id = root_storage_id(graph_for_slots.values, argument.value_id)
        root_kinds = binding_kinds_by_val.get(root_id)
        if not root_kinds:
            return True
        return bool(root_kinds & {"input", "state", "output"})

    boundary_slots = tuple(
        index
        for index, argument in enumerate(env.tensor_arguments)
        if _is_dynamic_argument(argument)
    )
    boundary = set(boundary_slots)
    raw_dynamic_slots = boundary_slots + tuple(
        len(env.tensor_arguments) + position
        for position, slot in enumerate(resolved)
        if slot is not None and slot in boundary
    )
    raw_dynamic_set = set(raw_dynamic_slots)
    gemm_tma_slots: set[int] = set()
    dynamic_gemm_row_indices: list[int] = []
    for g_idx, g_row in enumerate(gemm.rows):
        g_var = g_row.variant
        row_slots = {g_row.slot_a, g_row.slot_b, g_row.slot_c}
        if g_var in gemm.paired_variants and g_row.second_a_slot > 0:
            row_slots.add(g_row.second_a_slot - 1)
        c_op = gemm.variant_specs[g_var].get("c_operand")
        if c_op is not None and c_op < len(g_row.fused_slots):
            row_slots.add(g_row.fused_slots[c_op])
        gemm_tma_slots.update(row_slots)
        if row_slots & raw_dynamic_set:
            dynamic_gemm_row_indices.append(g_idx)

    num_base_args = len(env.tensor_arguments)
    flash_tma_slots: set[int] = set()
    for entry in bodies.hoisted_flash:
        flash_tma_slots.add(num_base_args + entry.phase_index * schema.slot_width + entry.k_col)
        flash_tma_slots.add(num_base_args + entry.phase_index * schema.slot_width + entry.v_col)
    tma_used_slots = gemm_tma_slots | flash_tma_slots
    base_tma_slots: set[int] = set()
    for slot in tma_used_slots:
        if 0 <= slot < num_base_args:
            base_tma_slots.add(slot)
        elif slot >= num_base_args:
            pos = slot - num_base_args
            if pos < len(resolved) and resolved[pos] is not None:
                base_tma_slots.add(int(resolved[pos]))
    gemm.dynamic_rows = tuple(dynamic_gemm_row_indices)

    if cache_tma_desc:
        tma_flash_dyn = tuple(s for s in raw_dynamic_slots if s in flash_tma_slots)
        tma_gemm_only_dyn = tuple(
            s for s in raw_dynamic_slots if s in gemm_tma_slots and s not in flash_tma_slots
        )
        other_dyn = tuple(s for s in raw_dynamic_slots if s not in tma_used_slots)
        table.dynamic_slots = tma_flash_dyn + tma_gemm_only_dyn + other_dyn
        tma_flash_dynamic_count = len(tma_flash_dyn)
        tma_dynamic_count = len(tma_flash_dyn) + len(tma_gemm_only_dyn)
    else:
        table.dynamic_slots = raw_dynamic_slots
        tma_flash_dynamic_count = 0
        tma_dynamic_count = 0

    table.tma = TmaPlan(
        has_descriptors=has_tma_descriptors,
        cache_descriptors=cache_tma_desc,
        slots=tuple(sorted(base_tma_slots)),
        dynamic_count=tma_dynamic_count,
        flash_dynamic_count=tma_flash_dynamic_count,
        valid_slot=tma_valid_slot,
        rebuild_slot=tma_rebuild_slot,
        gemm_rebuild_slot=tma_gemm_rebuild_slot,
        bar_slot=tma_bar_slot,
        epoch_slot=tma_epoch_slot,
    )

    table.used_runner_ids = frozenset(
        row[schema.variant] for row in phase_table if row[schema.units] > 0
    )
    live_gemm_variants = tuple(
        sorted(
            spec.gemm_variant
            for runner_id, spec in gemm.runners.items()
            if runner_id in table.used_runner_ids
        )
    )
    if env.has_gemm and not live_gemm_variants:
        live_gemm_variants = tuple(range(len(gemm.shapes)))
    gemm.live_variants = live_gemm_variants
    live_gemm_set = set(live_gemm_variants)
    gemm.definitions = tuple(
        gemm.all_definitions[v] for v in gemm.variant_specs if v in live_gemm_set
    )


# ---------------------------------------------------------------------------
# Main mechanical lowering entry point: KernelPlan -> CudaTableSchedule
# ---------------------------------------------------------------------------


def lower_to_cuda_schedule(plan: KernelPlan) -> CudaTableSchedule:
    """Mechanically lower an authoritative ``KernelPlan`` (with
    ``plan.target_execution``) into an immutable ``CudaTableSchedule``."""
    from ..backend import is_table_gemm

    if plan.target_execution is None:
        from ..planning.scheduler import plan_cuda_execution

        plan = plan_cuda_execution(plan)

    ex: CudaExecutionPlan = plan.target_execution
    assert isinstance(ex, CudaExecutionPlan)

    env = _prepare_env(plan, ex)
    gemm = _GemmState()
    bodies = _BodyState()
    table = _TableState()

    for phase in plan.phases:
        selection = env.selected[phase.region_id]
        if is_table_gemm(phase.body.provider):
            _lower_gemm_phase(env, gemm, bodies, table, phase, selection)
        elif (
            phase.index in env.grouped_contraction_followers
            or phase.index in env.grouped_contraction_leaders
        ):
            _lower_grouped_contraction_phase(env, bodies, table, phase, selection)
        else:
            _lower_body_phase(env, bodies, table, phase, selection)

    _link_folded_phase_records(env, bodies)
    _assign_phase_scratch_and_counted(env, bodies, table)
    _build_quack_sibling_variants(env, gemm, bodies, table)
    _apply_rotations_and_sync(env, bodies, table)
    _plan_gemm_smem_and_runners(env, gemm, bodies)
    _finalize_phase_table_and_slots(env, gemm, bodies, table)

    smem, flash_realizations = plan_shared_memory(
        plan,
        target=env.target,
        representative_phases=bodies.representative_phases,
        scratch_elements=bodies.scratch_elements,
        has_gemm=env.has_gemm,
        gemm_adapter=env.gemm_adapter,
        gemm_scratch_bytes=gemm.scratch_bytes,
        gemm_alloc=gemm.smem_alloc,
        live_gemm_variants=gemm.live_variants,
        gemm_kernel_tiles=gemm.kernel_tiles,
        gemm_variant_specs=gemm.variant_specs,
        staged_head_dim=bodies.staged_head_dim,
        flash_specs=bodies.flash_specs,
        flash_choices_by_symbol=bodies.flash_choices_by_symbol,
        flash_adapter=env.flash_adapter,
    )

    assert table.schema is not None
    records = tuple(r for r in bodies.phase_records if r is not None)
    return CudaTableSchedule(
        plan=plan,
        execution=ex,
        body_threads=env.body_threads,
        launch_threads=env.body_threads,
        selected=env.selected,
        folded_norm_phases=ex.folded_norm_phases,
        folded_argmax_phases=ex.folded_argmax_phases,
        warp_row_siblings=env.warp_row_siblings,
        table=TableLayout(
            schema=table.schema,
            phase_table=table.phase_table,
            phase_units=ex.phase_units,
            phase_records=records,
            phase_row_sources=table.phase_row_sources,
            tensor_arguments=env.tensor_arguments,
            resolved_slots=table.resolved_slots,
            dynamic_slots=table.dynamic_slots,
            barrier_epochs=table.barrier_epochs,
            has_batched_u1=table.has_batched_u1,
            batchable_u1_runners=frozenset(bodies.batchable_u1_runners),
            float_elements=table.float_elements,
            counter_count=table.counter_count,
            wait_counters=ex.counted.wait_counters,
            has_split_k_contraction=bool(bodies.split_k_contractions),
        ),
        runners=RunnerRegistry(
            used_runner_ids=table.used_runner_ids,
            non_gemm_runners=bodies.non_gemm_runners,
            gemm_runners=gemm.runners,
            body_definitions=tuple(bodies.body_definitions),
            body_variant_count=len(bodies.variants),
            phase_runner_count=len(bodies.runner_id_by_key),
        ),
        gemm=GemmTablePlan(
            has_gemm=env.has_gemm,
            adapter=env.gemm_adapter,
            epilogue_definitions=tuple(gemm.epilogue_definitions),
            gemm_definitions=gemm.definitions,
            gemm_rows=gemm.table,
            gemm_shapes=tuple(gemm.shapes),
            gemm_splits=tuple(gemm.splits),
            gemm_template_phases=tuple(gemm.template_phases),
            gemm_variant_specs=gemm.variant_specs,
            paired_variants=frozenset(gemm.paired_variants),
            live_gemm_variants=gemm.live_variants,
            grouped_template_variant=gemm.grouped_template_variant,
            grouped_sibling_alias=gemm.grouped_sibling_alias,
            quack_siblings=env.quack_siblings,
            dynamic_gemm_rows=gemm.dynamic_rows,
        ),
        flash=FlashTablePlan(
            adapter=env.flash_adapter,
            specs=bodies.flash_specs,
            hoisted=tuple(bodies.hoisted_flash),
            realizations=flash_realizations,
        ),
        tma=table.tma,
        smem=smem,
        turnstiles=table.turnstiles,
        stall_timeout_ns=stall_timeout_ns(),
        stall_inject_phase=stall_inject_phase(),
    )


__all__ = ["lower_to_cuda_schedule"]
