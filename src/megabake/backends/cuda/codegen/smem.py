"""Single-source-of-truth CTA shared-memory, staging, persistent mbarrier,
and ``@cute.struct`` / ``@cute.union`` rendering planner.

Owns:
- ``projected_leaf_memory_bytes`` (used by ``CudaTargetBackend`` during plan search);
- ``plan_gemm_shared_memory`` (GEMM ring capacity, union eligibility, persistent mbarrier pool);
- ``plan_shared_memory`` (total SMEM, attention staging modes, FlashDecode instantiations);
- ``render_smem_code`` (``CodeWriter``-backed SMEM structs, staging pointers, and Flash defs).

Communicates exclusively through ``TableGemmAdapter`` and ``FlashDecodeAdapter``
protocols — zero direct imports of ``bodies/sm90/*`` or ``bodies/sm100/*``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ....codegen import UnsupportedCodegen
from ....memory import _round_up
from ....plan import KernelPlan
from ....safety import barrier_intervals
from ...interface import BodyConfig, ScratchContract
from ..bodies.attention.common import DECODE_STAGED_KEYS, DECODE_STAGED_MAX, DECODE_STAGED_MIN
from ..bodies.writer import CodeWriter
from ..config import (
    CTA_TIMER_PHASES,
    CTA_TIMER_WORKERS,
    cta_timer_enabled,
    flash_tile_n_override,
)
from ..interface import FlashDecodeAdapter, TableGemmAdapter
from .ir import CudaTableSchedule, FlashInstantiation, SharedMemoryPlan
from .scratch import (
    DEFAULT_SMEM_BUDGET_BYTES,
    SMEM_UNION_THRESHOLD_BYTES,
    _generic_scratch_bytes,
    _phase_has_scratch_fields,
    _phase_scratch_bytes,
    _representative_scratch_plan,
    _scratch_prelude_lines,
    _shared_scratch_source,
)


@dataclass(frozen=True)
class GemmSharedMemoryAllocation:
    """Result of planning shared capacity and persistent mbarrier pools for GEMM variants."""

    quack_capacity: int | None = None
    shared_union: bool = False
    persistent_mbar: bool = False
    next_mbar: int = 0
    next_flag: int = 0


@dataclass(frozen=True)
class SmemRendered:
    """Pre-rendered ``@cute.struct``/``@cute.union``, staging, and Flash definitions."""

    shared_source: str
    scratch_prelude: tuple[str, ...]
    gemm_scratch_line: str
    flash_mbar_alloc: str
    attention_staging_lines: tuple[str, ...]
    persistent_mbar_init: tuple[str, ...]
    flash_definitions: tuple[str, ...]


def _pooled_bytes(bodies: Sequence[BodyConfig]) -> int | None:
    pools: dict[str, dict[tuple[Any, ...], ScratchContract]] = {}
    for body in bodies:
        scratch = body.scratch
        if not scratch.pool:
            continue
        variant = (
            body.provider,
            body.tiles.worker_tile_shape[:2],
            body.tiles.group_shape[:2],
            scratch.size_bytes,
        )
        pools.setdefault(scratch.pool, {})[variant] = scratch
    if not pools:
        return None
    total = 0
    for variants in pools.values():
        sizes = [scratch.size_bytes for scratch in variants.values()]
        if all(scratch.pool_mode == "max" for scratch in variants.values()):
            total += max(sizes)
        else:
            total += sum(sizes)
    return total


def projected_leaf_memory_bytes(plan_or_selection: Any) -> int:
    """Single source of truth for CTA shared-memory projection during plan search."""
    if hasattr(plan_or_selection, "phases"):
        bodies = [phase.body for phase in plan_or_selection.phases]
        pooled = _pooled_bytes(bodies)
        if pooled is None:
            return plan_or_selection.launch.dynamic_scratch_bytes
        phase_sizes = {
            phase_layout.region_id: phase_layout.size_bytes
            for phase_layout in plan_or_selection.storage.worker_scratch.phases
        }
        union_bytes = max(
            (
                phase_sizes.get(phase.region_id, 0)
                for phase in plan_or_selection.phases
                if not phase.body.scratch.pool
            ),
            default=0,
        )
    else:
        bodies = [selected.body for selected in plan_or_selection.selections]
        pooled = _pooled_bytes(bodies)
        if pooled is None:
            return 0
        union_bytes = max(
            (
                selected.resources.scratch_bytes
                for selected in plan_or_selection.selections
                if not selected.body.scratch.pool
            ),
            default=0,
        )
    if union_bytes > SMEM_UNION_THRESHOLD_BYTES and all(
        b.scratch.pool_mode == "max" for b in bodies if b.scratch.pool
    ):
        return max(pooled, union_bytes)
    return pooled + union_bytes


def plan_gemm_shared_memory(
    plan: KernelPlan,
    *,
    target: Any,
    has_gemm: bool,
    gemm_adapter: TableGemmAdapter | None,
    representative_phases: Sequence[Any],
    scratch_elements: Mapping[int, int],
    kernel_tiles: Mapping[int, tuple[int, int]],
    variant_specs: Mapping[int, dict[str, Any]],
) -> GemmSharedMemoryAllocation:
    """Plan table-GEMM shared ring capacity, union eligibility, and persistent
    mbarrier/flag pool offsets (mutating per-variant ``capacity``/``mbar_offset``/``flag_offset``)."""
    from ..backend import is_table_gemm

    quack_capacity: int | None = None
    shared_union = False
    persistent_mbar = False
    next_mbar = 0
    next_flag = 0

    if gemm_adapter is not None and gemm_adapter.uses_shared_capacity:
        budget = (
            target.max_shared_memory_per_cta
            if target is not None
            else DEFAULT_SMEM_BUDGET_BYTES
        )
        scratch_plan_check = _representative_scratch_plan(plan, representative_phases)
        generic_bytes = _generic_scratch_bytes(scratch_plan_check, scratch_elements)
        can_union = generic_bytes > SMEM_UNION_THRESHOLD_BYTES and all(
            not p.body.pipeline.descriptors
            for p in scratch_plan_check.phases
            if not is_table_gemm(p.body.provider)
        )
        if can_union:
            for iv_slice in barrier_intervals(plan.phases):
                has_iv_gemm = any(is_table_gemm(p.body.provider) for p in iv_slice)
                has_iv_generic = any(
                    not is_table_gemm(p.body.provider)
                    and not p.recompute
                    and (_phase_has_scratch_fields(p) or p.index in scratch_elements)
                    for p in iv_slice
                )
                if has_iv_gemm and has_iv_generic:
                    can_union = False
                    break
        try:
            if can_union:
                quack_capacity = gemm_adapter.shared_capacity(budget - 1024)
                shared_union = True
            else:
                quack_capacity = gemm_adapter.shared_capacity(budget - generic_bytes - 1024)
        except ValueError as error:
            raise UnsupportedCodegen(str(error)) from error
        for spec in variant_specs.values():
            spec["capacity"] = quack_capacity

    if (
        has_gemm
        and quack_capacity is not None
        and not shared_union
        and gemm_adapter is not None
        and gemm_adapter.max_mbarriers > 0
        and gemm_adapter.max_flags > 0
        and not any(spec.get("c_operand") is not None for spec in variant_specs.values())
    ):
        max_mbars = int(gemm_adapter.max_mbarriers)
        max_flags = int(gemm_adapter.max_flags)
        pool_offsets: dict[tuple[tuple[int, int], bool], tuple[int, int]] = {}
        fits_all = True
        for v, spec in variant_specs.items():
            sig = (kernel_tiles[v], bool(spec.get("paired")))
            if sig not in pool_offsets:
                tm_k, tn_k = sig[0]
                stage_bytes = (tm_k * 64 + tn_k * 64) * 2
                max_ab_stage = min(24, max(1, (quack_capacity + 1024) // max(1, stage_bytes)))
                need_mbars = 2 * max_ab_stage
                if next_mbar + need_mbars > max_mbars or next_flag + 4 > max_flags:
                    fits_all = False
                    break
                pool_offsets[sig] = (next_mbar, next_flag)
                next_mbar += need_mbars
                next_flag += 4
        if fits_all and pool_offsets:
            persistent_mbar = True
            for v, spec in variant_specs.items():
                sig = (kernel_tiles[v], bool(spec.get("paired")))
                m_off, f_off = pool_offsets[sig]
                spec["mbar_offset"] = m_off
                spec["flag_offset"] = f_off

    return GemmSharedMemoryAllocation(
        quack_capacity=quack_capacity,
        shared_union=shared_union,
        persistent_mbar=persistent_mbar,
        next_mbar=next_mbar,
        next_flag=next_flag,
    )


def plan_shared_memory(
    plan: KernelPlan,
    *,
    target: Any,
    representative_phases: Sequence[Any],
    scratch_elements: Mapping[int, int],
    has_gemm: bool,
    gemm_adapter: TableGemmAdapter | None,
    gemm_scratch_bytes: set[int],
    gemm_alloc: GemmSharedMemoryAllocation,
    live_gemm_variants: Sequence[int],
    gemm_kernel_tiles: Mapping[int, tuple[int, int]],
    gemm_variant_specs: Mapping[int, Mapping[str, Any]],
    staged_head_dim: int,
    flash_specs: Mapping[str, Mapping[str, Any]],
    flash_choices_by_symbol: Mapping[str, Any],
    flash_adapter: FlashDecodeAdapter | None,
) -> tuple[SharedMemoryPlan, tuple[dict[str, Any], ...]]:
    """Compute CTA shared-memory totals, staging unions, persistent mbarrier
    pools, and FlashDecode instantiations."""
    quack_capacity = gemm_alloc.quack_capacity
    shared_union = gemm_alloc.shared_union
    persistent_mbar = gemm_alloc.persistent_mbar

    scratch_plan = _representative_scratch_plan(plan, representative_phases)
    has_shared_scratch = bool(_shared_scratch_source(scratch_plan, scratch_elements))
    generic_scratch_bytes = _generic_scratch_bytes(scratch_plan, scratch_elements)
    shared_memory_bytes = max(plan.launch.dynamic_scratch_bytes, generic_scratch_bytes + 1024)

    if has_gemm:
        if len(gemm_scratch_bytes) != 1:
            raise UnsupportedCodegen("table-launched GEMMs must share one shared-memory layout")
        if shared_union:
            assert gemm_adapter is not None and quack_capacity is not None
            shared_memory_bytes = (
                max(gemm_adapter.shared_bytes(quack_capacity), generic_scratch_bytes) + 1024
            )
        elif quack_capacity is not None:
            assert gemm_adapter is not None
            shared_memory_bytes = (
                gemm_adapter.shared_bytes(quack_capacity) + generic_scratch_bytes + 1024
            )
        else:
            shared_memory_bytes = next(iter(gemm_scratch_bytes)) + generic_scratch_bytes + 1024

    workers = plan.launch.worker_count
    if cta_timer_enabled() and (
        len(plan.phases) > CTA_TIMER_PHASES or workers > CTA_TIMER_WORKERS
    ):
        raise UnsupportedCodegen(
            f"CTA timer holds {CTA_TIMER_PHASES} phases of {CTA_TIMER_WORKERS} CTAs"
        )

    persistent_mbar_gemm_variants: list[int] = []
    if persistent_mbar:
        seen_pools: set[tuple[tuple[int, int], bool]] = set()
        for v in live_gemm_variants:
            sig = (gemm_kernel_tiles[v], bool(gemm_variant_specs[v].get("paired")))
            if sig not in seen_pools:
                seen_pools.add(sig)
                persistent_mbar_gemm_variants.append(v)

    attention_staging_bytes = 0
    attention_staging_offset: int | None = None
    attention_staging_mode: Literal[
        "none", "gemm_union", "gemm_direct", "worker_union", "standalone"
    ] = "none"
    attention_staging_union_bytes = 0

    if quack_capacity is not None:
        if shared_union:
            attn_scratch = _max_attention_scratch(scratch_plan, scratch_elements)
            attn_offset = _round_up(attn_scratch, 1024)
            attention_staging_offset = attn_offset
            attention_staging_bytes = max(0, quack_capacity - attn_offset)
            attention_staging_mode = "gemm_union"
        else:
            attention_staging_bytes = quack_capacity
            attention_staging_mode = "gemm_direct"

    if not attention_staging_bytes and staged_head_dim:
        stage_bytes = DECODE_STAGED_KEYS * staged_head_dim * 2
        budget = (
            target.max_shared_memory_per_cta
            if target is not None
            else DEFAULT_SMEM_BUDGET_BYTES
        )
        if has_shared_scratch:
            attn_scratch = _max_attention_scratch(scratch_plan, scratch_elements)
            attn_offset = _round_up(attn_scratch, 1024)
            max_union_staging = max(0, budget - attn_offset - (2560 if flash_specs else 1024))
            want_bytes = max(
                min(
                    max(128 * 1024 if flash_specs else 0, DECODE_STAGED_MAX * stage_bytes),
                    max_union_staging,
                ),
                min(max(0, generic_scratch_bytes - attn_offset), max_union_staging),
            )
            stages = want_bytes // stage_bytes
            if stages >= DECODE_STAGED_MIN:
                attention_staging_offset = attn_offset
                attention_staging_bytes = stages * stage_bytes
                attention_staging_union_bytes = attn_offset + attention_staging_bytes
                attention_staging_mode = "worker_union"
                shared_memory_bytes = max(shared_memory_bytes, attention_staging_union_bytes + 1024)
        else:
            stages = min(DECODE_STAGED_MAX, (budget - shared_memory_bytes - 1024) // stage_bytes)
            if stages >= DECODE_STAGED_MIN:
                attention_staging_bytes = stages * stage_bytes
                attention_staging_mode = "standalone"
                shared_memory_bytes += attention_staging_bytes + 128

    flash_instantiations: list[FlashInstantiation] = []
    flash_persist_symbols: list[str] = []
    flash_mbar_standalone = False
    flash_realizations: list[dict[str, Any]] = []
    flash_max_mbars = 0
    flash_max_flags = 0

    if flash_specs:
        if flash_adapter is None:
            raise UnsupportedCodegen("FlashDecode phases require a registered FlashDecodeAdapter")
        flash_max_mbars = int(flash_adapter.max_mbarriers)
        flash_max_flags = int(flash_adapter.max_flags)
        mapping = getattr(plan, "mapping", None)
        flash_tree = getattr(mapping, "profile", None) or getattr(mapping, "tree", None)
        allow_standalone_mbar = not has_gemm and not persistent_mbar
        pool_max_mbars = (
            int(gemm_adapter.max_mbarriers)
            if (gemm_adapter is not None and not allow_standalone_mbar and gemm_adapter.max_mbarriers > 0)
            else flash_max_mbars
        )
        pool_max_flags = (
            int(gemm_adapter.max_flags)
            if (gemm_adapter is not None and not allow_standalone_mbar and gemm_adapter.max_flags > 0)
            else flash_max_flags
        )
        forced_tile_n = flash_tile_n_override()
        cur_mbar = gemm_alloc.next_mbar
        cur_flag = gemm_alloc.next_flag

        for symbol, spec in flash_specs.items():
            f_choice = flash_choices_by_symbol.get(symbol)
            tile_n, num_stages = flash_adapter.knobs(
                attention_staging_bytes,
                spec,
                workers,
                flash_tree,
                flash_choice=f_choice,
            )
            want_swap_qk = bool(
                (
                    (getattr(f_choice, "swap_qk", True) and f_choice.split_mode in (0, 1))
                    if f_choice is not None
                    else True
                )
                and spec["query_heads"] // spec["kv_heads"] <= 8
                and spec["head_dim"] in (64, 128, 256)
            )
            if want_swap_qk and tile_n % 64 != 0 and forced_tile_n == 0:
                tile_n = (tile_n // 64) * 64
            if tile_n < 64:
                raise UnsupportedCodegen(
                    "flash decode needs at least 64 keys per K/V stage of lent shared memory"
                )
            swap_qk_flag = want_swap_qk and tile_n % 64 == 0
            mbar_off: int | None = None
            flag_off: int | None = None
            if (
                swap_qk_flag
                and (persistent_mbar or allow_standalone_mbar)
                and cur_mbar + num_stages <= pool_max_mbars
                and cur_flag + 2 <= pool_max_flags
            ):
                mbar_off = cur_mbar
                flag_off = cur_flag
                cur_mbar += num_stages
                cur_flag += 2
                flash_persist_symbols.append(symbol)
                if allow_standalone_mbar:
                    flash_mbar_standalone = True
            flash_instantiations.append(
                FlashInstantiation(
                    symbol=symbol,
                    spec=spec,
                    tile_n=tile_n,
                    num_stages=num_stages,
                    swap_qk=swap_qk_flag,
                    mbar_offset=mbar_off,
                    flag_offset=flag_off,
                )
            )
            sp_info = flash_adapter.split_decode_plan(
                spec["batch"],
                spec["kv_heads"],
                spec["capacity"],
                workers,
                flash_choice=f_choice,
            )
            flash_realizations.append(
                {
                    "symbol": symbol,
                    "tile_n": int(tile_n),
                    "num_stages": int(num_stages),
                    "swap_qk": bool(swap_qk_flag),
                    "split_mode": int(sp_info["mode"]),
                    "s_uniform": int(sp_info["q_lo"]) if sp_info["mode"] == 1 else 1,
                }
            )

    if flash_persist_symbols and flash_mbar_standalone:
        shared_memory_bytes += 1536

    return (
        SharedMemoryPlan(
            shared_memory_bytes=shared_memory_bytes,
            shared_union=shared_union,
            has_shared_scratch=has_shared_scratch,
            quack_capacity=quack_capacity,
            attention_staging_bytes=attention_staging_bytes,
            attention_staging_offset=attention_staging_offset,
            attention_staging_mode=attention_staging_mode,
            attention_staging_union_bytes=attention_staging_union_bytes,
            persistent_mbar=persistent_mbar,
            persistent_mbar_gemm_variants=tuple(persistent_mbar_gemm_variants),
            flash_mbar_standalone=flash_mbar_standalone,
            flash_max_mbarriers=flash_max_mbars,
            flash_max_flags=flash_max_flags,
            flash_persist_symbols=tuple(flash_persist_symbols),
            flash_instantiations=tuple(flash_instantiations),
            scratch_elements=dict(scratch_elements),
            scratch_plan=scratch_plan,
        ),
        tuple(flash_realizations),
    )


def _render_struct(name: str, fields: Sequence[str]) -> str:
    w = CodeWriter()
    w.line("@cute.struct")
    with w.block(f"class {name}:"):
        for decl in fields:
            w.line(decl)
    return w.render(trailing_newline=False)


def render_smem_code(schedule: CudaTableSchedule) -> SmemRendered:
    """Render all SMEM structs, staging bindings, persistent mbarrier init lines,
    and FlashDecode module definitions using ``CodeWriter`` and target adapters."""
    smem = schedule.smem
    extra_scratch_structs: list[str] = []
    extra_union_fields: list[str] = []

    flash_definitions: list[str] = []
    if smem.flash_instantiations:
        flash_adapter = schedule.flash.adapter
        if flash_adapter is None:
            raise UnsupportedCodegen("FlashDecode instantiations require a FlashDecodeAdapter")
        for inst in smem.flash_instantiations:
            flash_definitions.append(
                flash_adapter.flash_definition(
                    inst.symbol,
                    inst.spec,
                    tile_n=inst.tile_n,
                    num_stages=inst.num_stages,
                    swap_qk=inst.swap_qk,
                    mbar_offset=inst.mbar_offset,
                    flag_offset=inst.flag_offset,
                )
            )

    gemm_mbar_init_lines = [
        f"_gemm_{v}.init_persistent_mbar(_gemm_scratch)"
        for v in smem.persistent_mbar_gemm_variants
    ]

    if smem.attention_staging_mode == "gemm_union":
        assert schedule.gemm.adapter is not None
        attention_staging_lines = (
            f"_attention_staging = {schedule.gemm.adapter.staging_pointer()} + {smem.attention_staging_offset}",
        )
    elif smem.attention_staging_mode == "gemm_direct":
        assert schedule.gemm.adapter is not None
        attention_staging_lines = (f"_attention_staging = {schedule.gemm.adapter.staging_pointer()}",)
    elif smem.attention_staging_mode == "worker_union":
        extra_scratch_structs.append(
            _render_struct(
                "_AttnStagingScratch",
                (
                    f"data: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, {smem.attention_staging_union_bytes}], 1024]",
                ),
            )
        )
        extra_union_fields.append("_attn_staging_union: _AttnStagingScratch")
        attention_staging_lines = (
            f"_attention_staging = _worker_scratch._attn_staging_union.data.data_ptr() + {smem.attention_staging_offset}",
        )
    elif smem.attention_staging_mode == "standalone":
        attention_staging_lines = (
            "_attention_staging = cutlass.memory.SmemAllocator().allocate_tensor(",
            f"    cutlass.Int8, cute.make_layout({smem.attention_staging_bytes}), 128",
            ").iterator",
        )
    else:
        attention_staging_lines = ("_attention_staging = None",)

    flash_mbar_alloc = ""
    persistent_mbar_init: list[str] = []
    if smem.flash_persist_symbols:
        if smem.flash_mbar_standalone:
            extra_scratch_structs.insert(
                0,
                _render_struct(
                    "_FlashMbarStorage",
                    (
                        f"mbar: cute.struct.MemRange[cutlass.Int64, {smem.flash_max_mbarriers}]",
                        f"flag: cute.struct.MemRange[cutlass.Int32, {smem.flash_max_flags}]",
                    ),
                ),
            )
            flash_mbar_alloc = (
                "_flash_mbar = cutlass.memory.SmemAllocator().allocate(_FlashMbarStorage)"
            )
            persistent_mbar_init.extend(
                f"{sym}.init_persistent_mbar(_flash_mbar)" for sym in smem.flash_persist_symbols
            )
            persistent_mbar_init.append("cute.arch.mbarrier_init_fence()")
            persistent_mbar_init.append("cute.arch.sync_threads()")
        elif gemm_mbar_init_lines:
            persistent_mbar_init.extend(gemm_mbar_init_lines)
            persistent_mbar_init.extend(
                f"{sym}.init_persistent_mbar(_gemm_scratch)" for sym in smem.flash_persist_symbols
            )
            persistent_mbar_init.append("cute.arch.mbarrier_init_fence()")
    elif gemm_mbar_init_lines:
        persistent_mbar_init.extend(gemm_mbar_init_lines)
        persistent_mbar_init.append("cute.arch.mbarrier_init_fence()")

    first_live_gemm_symbol = (
        f"_gemm_{schedule.gemm.live_gemm_variants[0]}"
        if schedule.gemm.live_gemm_variants
        else "_gemm_0"
    )
    if smem.shared_union and smem.has_shared_scratch:
        extra_union_fields.insert(0, f"_gemm_union: {first_live_gemm_symbol}.shared_storage")
        gemm_scratch_line = "_gemm_scratch = _worker_scratch._gemm_union"
    else:
        gemm_scratch_line = (
            f"_gemm_scratch = cutlass.memory.SmemAllocator().allocate({first_live_gemm_symbol}.shared_storage)"
            if schedule.gemm.has_gemm
            else ""
        )

    assert smem.scratch_plan is not None
    scratch_prelude = _scratch_prelude_lines(
        smem.scratch_plan, smem.scratch_elements, shared_union=smem.shared_union
    )
    shared_source = (
        _shared_scratch_source(
            smem.scratch_plan,
            smem.scratch_elements,
            extra_structs=extra_scratch_structs,
            extra_union_fields=extra_union_fields,
        )
        if smem.has_shared_scratch
        else ("\n\n".join(extra_scratch_structs) if extra_scratch_structs else "")
    )
    return SmemRendered(
        shared_source=shared_source,
        scratch_prelude=scratch_prelude,
        gemm_scratch_line=gemm_scratch_line,
        flash_mbar_alloc=flash_mbar_alloc,
        attention_staging_lines=attention_staging_lines,
        persistent_mbar_init=tuple(persistent_mbar_init),
        flash_definitions=tuple(flash_definitions),
    )


def _max_attention_scratch(
    scratch_plan: KernelPlan, scratch_elements: Mapping[int, int]
) -> int:
    return max(
        (
            _phase_scratch_bytes(scratch_plan, phase, scratch_elements)
            for phase in scratch_plan.phases
            if phase.body.provider in {"flash_decode", "attention"}
        ),
        default=0,
    )


__all__ = [
    "GemmSharedMemoryAllocation",
    "SmemRendered",
    "plan_gemm_shared_memory",
    "plan_shared_memory",
    "projected_leaf_memory_bytes",
    "render_smem_code",
]
