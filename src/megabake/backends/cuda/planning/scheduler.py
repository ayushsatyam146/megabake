"""Unified, typed CUDA persistent-CTA execution scheduler.

Linear pipeline producing a frozen ``CudaExecutionPlan`` verified against core
``safety.verify_barrier_elisions``:

1. Body widening, interval retiling, and counted producer/consumer partitioning.
2. Table-GEMM phase decisions (``GemmPhaseDecision``) via ``TableGemmAdapter``
   (including canonical analytical costing) and free-CTA attention/TileBlock
   co-scheduling (``WarpRowPhaseDecision``).
3. Counted producer/consumer publish-wait planning (``CountedSyncPlan``).
4. Norm/argmax folding and horizontal sibling grouping (delegated to ``folds.py``),
   single-source-of-truth ``BodyProvider.plan_body(...)`` queries for exact
   ``phase_units``, ``phase_workers``, ``AttentionPhaseDecision``, and u=1 batching.
5. Worker rotations, L0 atomic turnstiles & folded-barrier elision (delegated to
   ``turnstiles.py``), and strided CTA placement.
6. Attach ``target_execution`` + ``barrier_elisions`` onto ``KernelPlan`` and
   validate via ``safety.verify_barrier_elisions``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from ....graph import root_storage_id
from ....plan import KernelPlan, SelectedBody
from ....safety import (
    PhysicalWorkspaceAnalyzer,
    barrier_intervals,
    verify_barrier_elisions,
)
from ....schedule import ScheduledPhase
from ...interface import BodyPlan
from ...registry import provider as lookup_provider
from ..bodies.attention.common import _attention_sequence_length
from ..bodies.contraction.provider import (
    WARP_ROW_PARTITION_MAX_ROWS,
    interval_warp_row_columns,
    is_warp_row_body,
    post_code,
    reduction_size,
    warp_row_counted_stages,
    warp_row_free_cta_max_rows,
    warp_row_with_columns,
)
from ..bodies.contraction.provider import paired as contraction_paired
from ..config import quack_gemm_enabled
from ..hardware.device import DeviceTree, tree_for_target
from ..interface import CudaTuningOptions, TableGemmAdapter, as_cuda_tuning_options
from ..runtime.state import STALL_COUNTER_SLOTS, cta_timer_enabled, stall_inject_phase
from .execution_ir import (
    AttentionPhaseDecision,
    CountedSyncPlan,
    CudaExecutionPlan,
    GemmPhaseDecision,
    SiblingGroup,
    TurnstileSyncPlan,
    WarpRowPhaseDecision,
)
from .folds import (
    allows_strided_placement,
    binding_layout,
    counted_attention_producer,
    counter_block,
    find_argmax_folds,
    find_horizontal_sibling_groups,
    find_norm_folds,
    find_table_gemm_sibling_groups,
    find_warp_row_sibling_groups,
    is_self_publishing,
    prev_interval_outputs,
    resolve_binding,
)
from .turnstiles import (
    elide_folded_barriers,
    plan_quack_turnstiles,
    plan_warp_row_turnstiles,
)


def _interval_row_columns(
    selections: list[SelectedBody],
    workers: int,
    max_rows: int | None = None,
    target: Any = None,
    threads: int | None = None,
) -> int | None:
    columns = [selection.program.store.shape[1] for selection in selections]
    eff_threads = (
        threads
        if threads is not None
        else (selections[0].body.participants.participating_threads if selections else 256)
    )
    return interval_warp_row_columns(
        columns,
        workers,
        any("_paired" in selection.body.name for selection in selections),
        max_rows=max_rows,
        target=target,
        threads=eff_threads,
    )


# --------------------------------------------------------------------------
# Stage 1: Widening, warp-row retiling, and counted partitioning


def _widen_and_retile_warp_rows(
    plan: KernelPlan,
    body_threads: int,
    target: Any,
    tuning: CudaTuningOptions | None,
) -> dict[str, SelectedBody]:
    from ..backend import BACKEND

    workers = plan.launch.worker_count
    selected: dict[str, SelectedBody] = {}
    for selection in plan.selection.selections:
        body = selection.body
        if BACKEND.is_table_gemm(body.provider) or body.participants.participating_threads == body_threads:
            selected[selection.region_id] = selection
        else:
            prov = (
                lookup_provider(body.provider, target=target)
                if target is not None
                else BACKEND.provider_by_name(body.provider)
            )
            widened = prov.widen(selection.program, body, body_threads) if prov is not None else body
            selected[selection.region_id] = replace(selection, body=widened)

    for iv in barrier_intervals(plan.phases):
        members = [
            item
            for item in iv.phases
            if is_warp_row_body(item.body) and not item.recompute and not item.counted
        ]
        if len(members) < 2 or len({item.body.provider for item in members}) != 1:
            continue
        sib_choice = None
        if tuning is not None:
            tot_cols = sum(selected[item.region_id].program.store.shape[1] for item in members)
            k_val = reduction_size(selected[members[0].region_id].program)
            sib_choice = tuning.warp_row_choice_for(("sibling_group", tot_cols, k_val))
        if sib_choice is not None and sib_choice.rows_per_warp > 0:
            warps = selected[members[0].region_id].body.participants.participating_threads // 32
            rows = sib_choice.rows_per_warp * warps
        else:
            rows = _interval_row_columns(
                [selected[item.region_id] for item in members],
                workers,
                target=target,
                threads=body_threads,
            )
        if rows is None:
            continue
        for item in members:
            current = selected[item.region_id]
            cur_cols = current.body.tiles.worker_tile_shape[1]
            if rows != cur_cols and (sib_choice is not None or rows > cur_cols):
                selected[item.region_id] = replace(
                    current, body=warp_row_with_columns(current.body, rows, target=target)
                )

    if tuning is not None and tuning.warp_row_choices:
        wr_consumers = {
            p.counted[0]: p for p in plan.phases if p.counted and len(p.counted) == 1
        }
        for p in plan.phases:
            if not is_warp_row_body(p.body) or p.body.provider != "contraction" or p.recompute:
                continue
            sel = selected[p.region_id]
            prog = sel.program
            warps = sel.body.participants.participating_threads // 32
            red = reduction_size(prog)
            cols = prog.store.shape[1]
            want_r = 0
            if p.counted and len(p.counted) == 1:
                prod_sel = selected[p.counted[0]]
                if prod_sel.program.family == "contraction":
                    p_red = reduction_size(prod_sel.program)
                    wr_choice = tuning.warp_row_choice_for(
                        ("counted_pair", prod_sel.program.store.shape[1], p_red, cols, red)
                    )
                    if wr_choice is not None and wr_choice.counted_mode != "partition":
                        want_r = wr_choice.consumer_rows_per_warp
                elif prod_sel.program.family == "attention":
                    g = getattr(getattr(prod_sel.body.semantic, "semantics", None), "grouping", None)
                    if g is not None:
                        wr_choice = tuning.warp_row_choice_for(
                            ("attn_consumer", g.batch * g.kv_heads, cols, red)
                        )
                        if wr_choice is not None and wr_choice.counted_mode != "free_cta":
                            want_r = wr_choice.consumer_rows_per_warp
            elif p.region_id in wr_consumers:
                cons_sel = selected[wr_consumers[p.region_id].region_id]
                c_red = reduction_size(cons_sel.program)
                wr_choice = tuning.warp_row_choice_for(
                    ("counted_pair", cols, red, cons_sel.program.store.shape[1], c_red)
                )
                if wr_choice is not None:
                    want_r = wr_choice.rows_per_warp
            else:
                wr_choice = tuning.warp_row_choice_for(
                    ("single", cols, red, contraction_paired(prog))
                )
                if wr_choice is not None:
                    want_r = wr_choice.rows_per_warp
            if want_r > 0 and want_r * warps != sel.body.tiles.worker_tile_shape[1]:
                selected[p.region_id] = replace(
                    sel,
                    body=warp_row_with_columns(
                        sel.body, want_r * warps, max_rows=want_r, target=target
                    ),
                )
    return selected


def _partition_counted_intervals(
    plan: KernelPlan,
    selected: dict[str, SelectedBody],
    tuning: CudaTuningOptions | None,
) -> dict[int, tuple[int, int]]:
    if tuning is None or not any(c.counted_mode == "partition" for _, c in tuning.warp_row_choices):
        return {}
    workers = plan.launch.worker_count
    partitions: dict[int, tuple[int, int]] = {}
    for iv in barrier_intervals(plan.phases):
        distributed = [item for item in iv.phases if not item.recompute]
        if len(distributed) != 2:
            continue
        producer, consumer = distributed
        if consumer.counted != (producer.region_id,) or producer.counted:
            continue
        if not (is_warp_row_body(producer.body) and is_warp_row_body(consumer.body)):
            continue
        if producer.body.provider != "contraction" or consumer.body.provider != "contraction":
            continue
        made, used = selected[producer.region_id], selected[consumer.region_id]
        produced = made.program.store.shape[1]
        if -(-produced // made.body.tiles.worker_tile_shape[1]) <= workers:
            continue

        def _weight_bytes(sel: SelectedBody) -> int:
            ways = 2 if "_paired" in sel.body.name else 1
            return ways * sel.program.store.shape[1] * sel.body.tiles.reduction_tile[0] * 2

        p_red = reduction_size(made.program)
        c_red = reduction_size(used.program)
        pair_choice = tuning.warp_row_choice_for(
            ("counted_pair", made.program.store.shape[1], p_red, used.program.store.shape[1], c_red)
        )
        if pair_choice is not None and pair_choice.counted_mode != "partition":
            continue

        if pair_choice is not None and pair_choice.consumer_ctas > 0:
            consumer_ctas = min(workers - 1, max(1, int(pair_choice.consumer_ctas)))
        else:
            share = _weight_bytes(used) / (_weight_bytes(made) + _weight_bytes(used))
            consumer_ctas = min(workers - 8, max(8, round(workers * share)))
        columns = used.program.store.shape[1]
        warps = used.body.participants.participating_threads // 32
        per_warp = -(-columns // (consumer_ctas * warps))
        if per_warp > WARP_ROW_PARTITION_MAX_ROWS:
            continue
        body = warp_row_with_columns(used.body, per_warp * warps, max_rows=per_warp)
        consumer_ctas = -(-columns // body.tiles.worker_tile_shape[1])
        selected[consumer.region_id] = replace(used, body=body)
        producer_ctas = workers - consumer_ctas
        partitions[producer.index] = (producer_ctas, 0)
        partitions[consumer.index] = (consumer_ctas, producer_ctas)
    return partitions


# --------------------------------------------------------------------------
# Stage 2: Table-GEMM phase decisions & BodyPlan queries


def _plan_gemm_phase_decision(
    plan: KernelPlan,
    phase: ScheduledPhase,
    selection: SelectedBody,
    adapter: TableGemmAdapter,
    bindings_by_value: Mapping[str, Sequence[Any]],
    tuning: CudaTuningOptions | None,
    device_tree: DeviceTree | None,
) -> GemmPhaseDecision:
    program = selection.program
    rows, columns = program.store.shape
    reduction = reduction_size(program)
    tile, splits, bias, fused, paired, swap_ab = adapter.codegen_config(phase.body, program)
    fused_loads = adapter.epilogue_loads(program) if fused else ()
    fused_layouts = tuple(
        binding_layout(plan, resolve_binding(bindings_by_value, ld.value_id, phase.region_id, "input"))
        for ld in fused_loads
    )
    c_operand = (
        adapter.c_operand_index(fused_loads, fused_layouts, rows, columns, paired)
        if fused
        else None
    )
    add_to_output = False
    if c_operand is not None and adapter.run_table_add and quack_gemm_enabled():
        res_bnd = resolve_binding(
            bindings_by_value, fused_loads[c_operand].value_id, phase.region_id, "input"
        )
        out_bnd = resolve_binding(bindings_by_value, selection.outputs[0], phase.region_id, "output")
        res_layout = binding_layout(plan, res_bnd)
        out_layout = binding_layout(plan, out_bnd)
        if (
            res_bnd is not None
            and out_bnd is not None
            and res_bnd.storage_id == out_bnd.storage_id
            and res_layout is not None
            and out_layout is not None
            and res_layout.dtype == out_layout.dtype
            and res_layout.same_dense_memory(out_layout)
        ):
            add_to_output = True
            fused = False
            c_operand = None

    base_out_tiles = (
        -(-columns // tile[0]) * -(-rows // tile[1])
        if swap_ab
        else -(-rows // tile[0]) * -(-columns // tile[1])
    )
    out_tiles = base_out_tiles
    k_tiles = reduction // 64
    tiles_n = -(-rows // tile[1]) if swap_ab else -(-columns // tile[1])
    supports_quack_modes = adapter.run_table_add and adapter.uses_shared_capacity

    q_choice: Any = None
    if supports_quack_modes and tuning is not None:
        q_choice = tuning.quack_choice_for(base_out_tiles, k_tiles, paired, add_to_output, False)
        if q_choice is not None and swap_ab:
            new_tm = (
                int(q_choice.tile_m)
                if (
                    not paired
                    and q_choice.tile_m in (64, 128)
                    and columns % int(q_choice.tile_m) == 0
                )
                else tile[0]
            )
            new_tn = (
                int(q_choice.tile_n)
                if (q_choice.tile_n in (16, 32, 64) and q_choice.tile_n <= tile[1])
                else tile[1]
            )
            if (new_tm, new_tn) != tile:
                tile = (new_tm, new_tn)
                out_tiles = -(-columns // tile[0]) * -(-rows // tile[1])
                tiles_n = -(-rows // tile[1])

    token_rows_tile = tile[1] if swap_ab else tile[0]
    workers = plan.launch.worker_count
    if q_choice is None and supports_quack_modes:
        if add_to_output and not paired and 0 < out_tiles < workers:
            q_choice = adapter.select_analytical_choice(
                out_tiles,
                k_tiles,
                token_rows_tile,
                workers,
                device_tree,
                paired=False,
                residual_add=True,
            )
        elif (
            paired
            and splits == 1
            and c_operand is None
            and not bias
            and swap_ab
            and tiles_n == 1
            and out_tiles > workers
            and (out_tiles % workers) > 0
        ):
            q_choice = adapter.select_analytical_choice(
                out_tiles,
                k_tiles,
                token_rows_tile,
                workers,
                device_tree,
                paired=True,
                residual_add=False,
                tiles_n=tiles_n,
            )

    stream_k = bool(
        supports_quack_modes
        and add_to_output
        and splits == 1
        and not paired
        and q_choice is not None
        and q_choice.mode == "stream_k"
        and 0 < out_tiles < workers
        and k_tiles >= 2
        and -(-(out_tiles * k_tiles) // workers) < k_tiles
    )
    stream_k_slices = (
        (
            int(q_choice.splits)
            if (q_choice is not None and q_choice.mode == "stream_k" and q_choice.splits > 1)
            else -(-workers // out_tiles) + 1
        )
        if stream_k
        else 0
    )

    hybrid_tail_spec: tuple[int, int, int, int] | None = None
    if (
        supports_quack_modes
        and paired
        and splits == 1
        and c_operand is None
        and not bias
        and swap_ab
        and q_choice is not None
        and q_choice.mode == "hybrid_tail"
    ):
        tail_rem = out_tiles % workers
        t_splits = int(q_choice.splits)
        if (
            tiles_n == 1
            and out_tiles > workers
            and tail_rem > 0
            and 2 <= t_splits <= min(k_tiles, workers // tail_rem)
        ):
            hybrid_tail_spec = (out_tiles // workers, workers, tail_rem, t_splits)

    row_shape = (columns, rows, reduction, True) if swap_ab else (rows, columns, reduction, False)
    return GemmPhaseDecision(
        tile=tile,
        splits=splits,
        bias=bias,
        fused=fused,
        paired=paired,
        swap_ab=swap_ab,
        c_operand=c_operand,
        add_to_output=add_to_output,
        stream_k=stream_k,
        stream_k_slices=stream_k_slices,
        hybrid_tail_spec=hybrid_tail_spec,
        row_shape=row_shape,
        base_out_tiles=base_out_tiles,
        out_tiles=out_tiles,
        scratch_bytes=phase.body.scratch.size_bytes,
        strided_ctas=bool(q_choice.strided_ctas) if q_choice is not None else None,
    )


def _flash_choice_for_phase(
    selection: SelectedBody, tuning: CudaTuningOptions | None
) -> Any:
    if tuning is None:
        return None
    att = getattr(selection.body.semantic, "semantics", None)
    grouping = getattr(att, "grouping", None)
    if grouping is None:
        return None
    k_load = next((ld for ld in selection.program.loads if ld.id == "attention:k"), None)
    k_len = _attention_sequence_length(k_load) if k_load is not None else None
    if k_len is None:
        return None
    return tuning.flash_choice_for(
        grouping.batch, grouping.query_heads, grouping.kv_heads, grouping.head_dim, k_len
    )


def _plan_body_for_phase(
    selection: SelectedBody,
    workers: int,
    *,
    target: Any = None,
    wait_block: int = 0,
    publish_tile: bool = False,
    publish_heads: bool = False,
    norm: Any = None,
    turnstile_wait: bool = False,
    argmax_fused: bool = False,
    split_k: int = 1,
    flash_choice: Any = None,
) -> BodyPlan | None:
    """Single source of truth querying ``BodyProvider.plan_body(...) -> BodyPlan``."""
    from ..backend import BACKEND

    prov = (
        lookup_provider(selection.body.provider, target=target)
        if target is not None
        else BACKEND.provider_by_name(selection.body.provider)
    )
    if prov is None:
        return None
    return prov.plan_body(
        selection.program,
        selection.body,
        workers=workers,
        target=target,
        wait_block=wait_block,
        publish_tile=publish_tile,
        publish_heads=publish_heads,
        norm=norm,
        turnstile_wait=turnstile_wait,
        argmax_fused=argmax_fused,
        split_k=split_k,
        flash_choice=flash_choice,
    )


# --------------------------------------------------------------------------
# Stage 3: Counted sync plan


def _plan_counted_sync(
    plan: KernelPlan,
    selected: Mapping[str, SelectedBody],
    partitions: Mapping[int, tuple[int, int]],
    wr_turnstile_eligible: bool,
) -> CountedSyncPlan:
    publish_bases: dict[int, int] = {}
    head_publish_bases: dict[int, int] = {}
    sync_pair_overrides: dict[int, int] = {}
    wait_bases: dict[int, int] = {}
    wait_blocks: dict[int, int] = {}
    wait_counters = 0
    phase_of_region = {phase.region_id: phase for phase in plan.phases}

    for phase in plan.phases:
        if not phase.counted:
            continue
        sync = phase.body.sync
        if not sync.supports_counted_wait or len(phase.counted) != 1:
            continue
        producer = selected[phase.counted[0]]
        producer_index = phase_of_region[phase.counted[0]].index
        offset = STALL_COUNTER_SLOTS + wait_counters
        block = counter_block(producer)
        column_tiles = producer.program.family == "contraction" and block > 0
        if (
            column_tiles
            and sync.wait_mechanism == "self"
            and wr_turnstile_eligible
            and producer.body.provider == "contraction"
            and phase.body.provider == "contraction"
            and producer_index not in partitions
            and phase.index not in partitions
        ):
            sync_pair_overrides[producer_index] = phase.index
            continue
        if column_tiles or is_self_publishing(producer.body):
            publish_bases[producer_index] = offset
        elif counted_attention_producer(producer):
            head_publish_bases[producer_index] = offset
        else:
            continue
        wait_bases[phase.index] = offset
        wait_blocks[phase.index] = block
        wait_counters += (
            -(-producer.program.store.shape[-1] // block)
            if column_tiles
            else -(-math.prod(producer.program.store.shape) // block)
        )

    return CountedSyncPlan(
        publish_bases=publish_bases,
        head_publish_bases=head_publish_bases,
        sync_pair_overrides=sync_pair_overrides,
        wait_bases=wait_bases,
        wait_blocks=wait_blocks,
        wait_counters=wait_counters,
    )


# --------------------------------------------------------------------------
# Stage 4: Sibling groups, rotations & strided CTA placement


def _find_warp_row_siblings(
    plan: KernelPlan,
    selected: Mapping[str, SelectedBody],
    bindings_by_value: Mapping[str, Sequence[Any]],
    binding_index: Mapping[int, int],
    norm_folds: Mapping[int, str],
    counted: CountedSyncPlan,
    partitions: Mapping[int, tuple[int, int]],
    target: Any,
    tuning: CudaTuningOptions | None,
) -> list[SiblingGroup]:
    if plan.launch.worker_count <= 1:
        return []

    def _wr_sib_key(cand: ScheduledPhase, prog: Any) -> tuple[Any, ...]:
        bnd = resolve_binding(bindings_by_value, prog.loads[0].value_id, cand.region_id, "input")
        x_key = binding_index[id(bnd)] if bnd is not None else prog.loads[0].value_id
        w_stride = dict(zip(prog.loads[1].axes, prog.loads[1].strides, strict=True))["o1"]
        return (
            x_key,
            reduction_size(prog),
            prog.loads[0].dtype,
            prog.store.dtype,
            w_stride,
            norm_folds.get(cand.index),
            post_code(prog),
        )

    excluded = (
        frozenset(partitions)
        | frozenset(counted.wait_blocks)
        | frozenset(counted.publish_bases)
    )
    groups: list[SiblingGroup] = []
    for grp in find_warp_row_sibling_groups(
        barrier_intervals(plan.phases),
        selected,
        _wr_sib_key,
        excluded_phases=excluded,
        target=target,
    ):
        tot_cols = sum(selected[gp.region_id].program.store.shape[1] for gp in grp)
        k_val = reduction_size(selected[grp[0].region_id].program)
        if tuning is not None:
            sib_choice = tuning.warp_row_choice_for(("sibling_group", tot_cols, k_val))
            if sib_choice is not None and not sib_choice.group_siblings:
                continue
        groups.append(
            SiblingGroup(
                kind="warp_row",
                leader_phase=grp[0].index,
                member_phases=tuple(gp.index for gp in grp),
            )
        )
    return groups


def _find_table_gemm_siblings(
    plan: KernelPlan,
    selected: Mapping[str, SelectedBody],
    gemm_adapter: TableGemmAdapter | None,
    gemm_decisions: Mapping[int, GemmPhaseDecision],
    bindings_by_value: Mapping[str, Sequence[Any]],
    binding_index: Mapping[int, int],
    counted: CountedSyncPlan,
    partitions: Mapping[int, tuple[int, int]],
) -> list[SiblingGroup]:
    if gemm_adapter is None or not gemm_adapter.run_table_add:
        return []
    graph_vals = plan.graph.values if plan.graph is not None else {}

    gemm_ordinal: dict[int, int] = {}
    for p in plan.phases:
        if p.index in gemm_decisions:
            gemm_ordinal[p.index] = len(gemm_ordinal)

    def _desc_dict(phase: ScheduledPhase) -> dict[str, Any] | None:
        dec = gemm_decisions.get(phase.index)
        if (
            dec is None
            or phase.recompute
            or phase.counted
            or phase.index in partitions
            or phase.index in counted.publish_bases
        ):
            return None
        prog = selected[phase.region_id].program
        b_bnd = resolve_binding(bindings_by_value, prog.loads[0].value_id, phase.region_id, "input")
        b_slot = binding_index[id(b_bnd)] if b_bnd is not None else -1
        return {
            "ordinal": gemm_ordinal[phase.index],
            "tile": dec.tile,
            "splits": dec.splits,
            "bias": dec.bias,
            "fused": dec.fused,
            "paired": dec.paired,
            "swap_ab": dec.swap_ab,
            "c_operand": dec.c_operand,
            "add_to_output": dec.add_to_output,
            "stream_k": dec.stream_k,
            "row_shape": dec.row_shape,
            "scratch": dec.scratch_bytes,
            "b_slot": b_slot,
        }

    def _phase_info(phase: ScheduledPhase) -> tuple[Any, ...] | None:
        info = _desc_dict(phase)
        if info is None:
            return None
        return (info["ordinal"], info)

    def _compatible(prev: tuple[Any, ...], cur: tuple[Any, ...]) -> bool:
        return cur[0] == prev[0] + 1 and gemm_adapter.can_group_siblings(prev[1], cur[1])

    raw = find_table_gemm_sibling_groups(
        barrier_intervals(plan.phases),
        selected,
        lambda vid: root_storage_id(graph_vals, vid),
        phase_info=_phase_info,
        compatible=_compatible,
    )
    return [
        SiblingGroup(
            kind="quack_gemm",
            leader_phase=grp[0].index,
            member_phases=tuple(gp.index for gp in grp),
        )
        for grp in raw
    ]


def _compute_interval_rotations(
    plan: KernelPlan,
    phase_units: Mapping[int, int],
    partitions: Mapping[int, tuple[int, int]],
    warp_row_decisions: Mapping[int, WarpRowPhaseDecision],
    recompute_fence_indices: frozenset[int],
) -> dict[int, int]:
    workers = max(1, plan.launch.worker_count)
    rotations: dict[int, int] = {}
    offset = 0
    for pos, phase in enumerate(plan.phases):
        if pos == 0 or plan.phases[pos - 1].barrier is not None:
            offset = 0
        if phase.recompute:
            rotations[pos] = -2 if phase.index in recompute_fence_indices else -1
            continue
        if phase.index in partitions:
            _cap, first = partitions[phase.index]
            rotations[pos] = (offset + first) % workers
            continue
        wr_dec = warp_row_decisions.get(phase.index)
        if wr_dec is not None and wr_dec.free_attn_rotation is not None:
            rotations[pos] = int(wr_dec.free_attn_rotation) % workers
            offset += phase_units.get(phase.index, 0)
            continue
        rotations[pos] = offset % workers
        offset += phase_units.get(phase.index, 0)
    return rotations


def _plan_strided_placement(
    plan: KernelPlan,
    phase_units: Mapping[int, int],
    gemm_decisions: Mapping[int, GemmPhaseDecision],
    partitions: dict[int, tuple[int, int]],
    rotations: dict[int, int],
    sync: TurnstileSyncPlan,
    supports_strided: bool,
    tuning: CudaTuningOptions | None,
) -> dict[int, int]:
    strides: dict[int, int] = {}
    stride_default = supports_strided and quack_gemm_enabled()
    if not (stride_default or (tuning is not None and tuning.quack_choices)):
        return strides

    workers = plan.launch.worker_count

    def _want_stride(phase: ScheduledPhase) -> bool:
        dec = gemm_decisions.get(phase.index)
        if dec is None or dec.segment_tiles:
            return False
        if dec.strided_ctas is not None:
            return dec.strided_ctas
        if tuning is not None:
            k_v = dec.row_shape[2]
            qc = tuning.quack_choice_for(
                dec.base_out_tiles, k_v // 64, dec.paired, dec.add_to_output, False
            )
            if qc is not None:
                return bool(qc.strided_ctas)
        return stride_default

    def _close_stride(grp_items: list[tuple[int, ScheduledPhase]]) -> None:
        active = [(pos, p) for pos, p in grp_items if phase_units.get(p.index, 0) > 0]
        if len(active) == 1:
            pos, phase = active[0]
            units = phase_units[phase.index]
            if (
                phase.index in gemm_decisions
                and not phase.recompute
                and phase.index not in partitions
                and phase.index not in sync.waits
                and allows_strided_placement(units, workers)
                and _want_stride(phase)
            ):
                strides[phase.index] = workers // units
                rotations[pos] = 0
        elif len(active) == 2:
            (pos_n, p_norm), (pos_g, p_gemm) = active
            ts_sig = sync.signals.get(pos_n, 0)
            if (
                ts_sig > 0
                and sync.waits.get(p_gemm.index, 0) == ts_sig
                and p_gemm.index in gemm_decisions
                and not p_gemm.recompute
                and p_gemm.index not in partitions
                and p_norm.index in partitions
                and _want_stride(p_gemm)
            ):
                units_g = phase_units[p_gemm.index]
                units_n = phase_units[p_norm.index]
                if allows_strided_placement(units_g, workers):
                    s = workers // units_g
                    if s >= 2 and 1 + (units_n - 1) * s < workers:
                        partitions.pop(p_norm.index, None)
                        strides[p_gemm.index] = s
                        strides[p_norm.index] = s
                        rotations[pos_g] = 0
                        rotations[pos_n] = 1

    group: list[tuple[int, ScheduledPhase]] = []
    for pos, phase in enumerate(plan.phases):
        group.append((pos, phase))
        if phase.barrier is not None and pos not in sync.signals:
            _close_stride(group)
            group = []
    _close_stride(group)
    return strides


# --------------------------------------------------------------------------
# Top-level linear CUDA execution planner


def plan_cuda_execution(
    plan: KernelPlan, device_profile: DeviceTree | None = None
) -> KernelPlan:
    """Build, attach, and verify a frozen ``CudaExecutionPlan`` for ``plan``."""
    from ..backend import BACKEND

    target = plan.selection.target
    raw_options = getattr(plan.selection, "target_options", None)
    tuning = as_cuda_tuning_options(raw_options)
    tree = device_profile
    if tree is None and plan.mapping is not None:
        tree = getattr(plan.mapping, "profile", None)
    if tree is None and target is not None:
        try:
            tree = tree_for_target(target)
        except Exception:  # noqa: BLE001
            tree = None

    workers = plan.launch.worker_count
    body_threads = plan.launch.threads_per_worker

    gemm_adapter: TableGemmAdapter | None = next(
        (
            adapter
            for phase in plan.phases
            if (adapter := BACKEND.table_gemm_adapter(phase.body.provider)) is not None
        ),
        None,
    )
    has_gemm = gemm_adapter is not None
    gemm_provider = gemm_adapter.provider_name if gemm_adapter is not None else None
    supports_quack_modes = bool(
        gemm_adapter is not None and gemm_adapter.run_table_add and gemm_adapter.uses_shared_capacity
    )
    wr_turnstile_eligible = bool(
        not has_gemm and not cta_timer_enabled() and stall_inject_phase() is None
    )

    # 1. Body widening, warp-row retiling, and counted partitioning.
    selected = _widen_and_retile_warp_rows(plan, body_threads, target, tuning)
    partitions = _partition_counted_intervals(plan, selected, tuning)

    bindings_by_value: dict[str, list[Any]] = {}
    binding_index: dict[int, int] = {}
    for idx, bnd in enumerate(plan.storage.bindings):
        bindings_by_value.setdefault(bnd.value_id, []).append(bnd)
        binding_index[id(bnd)] = idx

    # 2. Table-GEMM phase decisions, flash choices, & free-CTA attention/TileBlock co-scheduling.
    gemm_decisions: dict[int, GemmPhaseDecision] = {}
    warp_row_decisions: dict[int, WarpRowPhaseDecision] = {}
    flash_choices: dict[int, Any] = {}

    for phase in plan.phases:
        sel = selected[phase.region_id]
        adapter = BACKEND.table_gemm_adapter(phase.body.provider)
        if adapter is not None:
            gemm_decisions[phase.index] = _plan_gemm_phase_decision(
                plan, phase, sel, adapter, bindings_by_value, tuning, tree
            )
        elif sel.program.family == "attention":
            f_choice = _flash_choice_for_phase(sel, tuning)
            if f_choice is not None:
                flash_choices[phase.index] = f_choice

    phase_of_region = {p.region_id: p for p in plan.phases}
    counted_producers = {p.counted[0] for p in plan.phases if p.counted and len(p.counted) == 1}
    for phase in plan.phases:
        sel = selected[phase.region_id]
        if (
            is_warp_row_body(phase.body)
            and phase.counted
            and selected[phase.counted[0]].program.family in {"attention", "tile_block"}
        ):
            attn_phase = phase_of_region[phase.counted[0]]
            attn_sel = selected[phase.counted[0]]
            attn_workers = (
                1
                if attn_phase.recompute
                else partitions.get(attn_phase.index, (workers, 0))[0]
            )
            attn_bp = _plan_body_for_phase(
                attn_sel,
                attn_workers,
                target=target,
                publish_heads=(
                    attn_sel.region_id in counted_producers
                    and counted_attention_producer(attn_sel)
                ),
                flash_choice=flash_choices.get(attn_phase.index),
            )
            producer_tiles = attn_bp.tile_count if attn_bp is not None else attn_phase.work_item_count
            g = getattr(getattr(attn_sel.body.semantic, "semantics", None), "grouping", None)
            short_attn_ctas = (
                g.batch * g.query_heads
                if (g is not None and attn_sel.body.provider == "attention")
                else producer_tiles
            )
            eff_producer_tiles = min(producer_tiles, short_attn_ctas)
            free_eff = workers - eff_producer_tiles
            ac_choice = (
                tuning.warp_row_choice_for(
                    (
                        "attn_consumer",
                        g.batch * g.kv_heads,
                        sel.program.store.shape[1],
                        reduction_size(sel.program),
                    )
                )
                if (tuning is not None and g is not None)
                else None
            )
            want_free = (
                ac_choice.counted_mode == "free_cta"
                if ac_choice is not None
                else (free_eff * 2 >= workers)
            )
            if want_free and free_eff > 0:
                max_rows = warp_row_free_cta_max_rows(target, threads=body_threads)
                rows = _interval_row_columns(
                    [sel], free_eff, max_rows=max_rows, target=target, threads=body_threads
                )
                if rows is not None:
                    free_rot = (
                        eff_producer_tiles
                        if (eff_producer_tiles < producer_tiles or attn_sel.program.family == "tile_block")
                        else None
                    )
                    warp_row_decisions[phase.index] = WarpRowPhaseDecision(
                        free_attention_workers=free_eff,
                        free_attn_producer_ctas=eff_producer_tiles,
                        free_attn_rotation=free_rot,
                    )
                    if rows > sel.body.tiles.worker_tile_shape[1]:
                        sel = replace(
                            sel,
                            body=warp_row_with_columns(
                                sel.body, rows, max_rows=max_rows, target=target
                            ),
                        )
                        selected[phase.region_id] = sel

        if phase.counted and is_warp_row_body(phase.body) and phase.body.provider == "contraction":
            prod_sel = selected[phase.counted[0]]
            prod_idx = phase_of_region[phase.counted[0]].index
            block = counter_block(prod_sel)
            overridden_to_ts = (
                prod_sel.program.family == "contraction"
                and block > 0
                and phase.body.sync.wait_mechanism == "self"
                and wr_turnstile_eligible
                and prod_sel.body.provider == "contraction"
                and prod_idx not in partitions
                and phase.index not in partitions
            )
            if not overridden_to_ts:
                deeper = warp_row_counted_stages(sel.body, target=target)
                if deeper is not sel.body:
                    selected[phase.region_id] = replace(sel, body=deeper)

    recompute_fence_indices = frozenset(
        p.index
        for iv in barrier_intervals(plan.phases)
        if any(BACKEND.is_table_gemm(cand.body.provider) for cand in iv.phases)
        for p in iv.phases
        if p.recompute
    )

    # 3. Counted producer/consumer sync plan.
    counted = _plan_counted_sync(plan, selected, partitions, wr_turnstile_eligible)

    # 4. Norm folds, sibling groups (warp_row & quack_gemm), argmax folds, phase_units, u1 batching.
    norm_folds, folded_norm_phases = find_norm_folds(plan, selected, target_options=raw_options)
    wr_siblings = _find_warp_row_siblings(
        plan,
        selected,
        bindings_by_value,
        binding_index,
        norm_folds,
        counted,
        partitions,
        target,
        tuning,
    )
    wr_sib_members = {idx for grp in wr_siblings for idx in grp.member_phases}

    argmax_excluded = (
        wr_sib_members
        | set(counted.publish_bases)
        | set(counted.wait_blocks)
        | set(partitions)
        | set(counted.sync_pair_overrides)
    )
    argmax_folds, folded_argmax_phases = find_argmax_folds(
        plan, selected, excluded=argmax_excluded
    )

    gemm_siblings = _find_table_gemm_siblings(
        plan,
        selected,
        gemm_adapter,
        gemm_decisions,
        bindings_by_value,
        binding_index,
        counted,
        partitions,
    )
    sibling_groups = (*wr_siblings, *gemm_siblings)

    wr_leaders = {g.leader_phase: g.member_phases for g in wr_siblings}
    gemm_leaders = {g.leader_phase: g.member_phases for g in gemm_siblings}
    followers = {m for g in sibling_groups for m in g.member_phases[1:]}
    prev_outs_map = prev_interval_outputs(plan, selected)
    graph_vals = plan.graph.values if plan.graph is not None else {}
    phase_by_index = {p.index: p for p in plan.phases}

    phase_units: dict[int, int] = {}
    phase_workers: dict[int, int] = {}
    attention_decisions: dict[int, AttentionPhaseDecision] = {}
    batchable_u1: set[int] = set()

    for phase in plan.phases:
        idx = phase.index
        if idx in folded_norm_phases or idx in folded_argmax_phases or idx in followers:
            phase_units[idx] = 0
            phase_workers[idx] = 0
            continue
        if idx in gemm_decisions:
            g_dec = gemm_decisions[idx]
            phase_workers[idx] = workers
            if idx in gemm_leaders:
                members = gemm_leaders[idx]
                tile_m, tile_n = g_dec.tile
                n_val = g_dec.row_shape[1]
                seg_tiles = tuple(gemm_decisions[m].row_shape[0] // tile_m for m in members)
                gemm_decisions[idx] = replace(g_dec, segment_tiles=seg_tiles)
                phase_units[idx] = sum(seg_tiles) * -(-n_val // tile_n)
            elif g_dec.stream_k or g_dec.hybrid_tail:
                phase_units[idx] = workers
            else:
                phase_units[idx] = (
                    -(-g_dec.row_shape[0] // g_dec.tile[0])
                    * -(-g_dec.row_shape[1] // g_dec.tile[1])
                    * g_dec.splits
                )
            continue
        if idx in wr_leaders:
            phase_units[idx] = workers
            phase_workers[idx] = workers
            continue

        sel = selected[phase.region_id]
        wr_dec = warp_row_decisions.get(idx)
        ep_only_ts = False
        wr_sk = 1
        if sel.body.provider == "contraction":
            if (
                wr_turnstile_eligible
                and not phase.recompute
                and not phase.counted
                and idx not in counted.wait_blocks
                and idx not in norm_folds
                and idx not in argmax_folds
                and not contraction_paired(sel.program)
                and len(sel.program.loads) >= 3
            ):
                prev_outs = prev_outs_map.get(idx, set())
                kw_storages = {
                    root_storage_id(graph_vals, sel.program.loads[0].value_id),
                    root_storage_id(graph_vals, sel.program.loads[1].value_id),
                }
                ep_storages = {
                    root_storage_id(graph_vals, ld.value_id) for ld in sel.program.loads[2:]
                }
                if prev_outs and not (prev_outs & kw_storages) and (prev_outs & ep_storages):
                    ep_only_ts = True
            if (
                tuning is not None
                and is_warp_row_body(sel.body)
                and not contraction_paired(sel.program)
                and idx not in counted.wait_blocks
                and idx not in counted.publish_bases
                and idx not in argmax_folds
                and idx not in norm_folds
            ):
                mlp_prod_idx = next(
                    (p_i for p_i, c_i in counted.sync_pair_overrides.items() if c_i == idx),
                    None,
                )
                if mlp_prod_idx is not None:
                    p_sel = selected[phase_by_index[mlp_prod_idx].region_id]
                    wc_mlp = tuning.warp_row_choice_for(
                        (
                            "counted_pair",
                            p_sel.program.store.shape[1],
                            reduction_size(p_sel.program),
                            sel.program.store.shape[1],
                            reduction_size(sel.program),
                        )
                    )
                    if wc_mlp is not None and wc_mlp.consumer_split_k > 1:
                        wr_sk = int(wc_mlp.consumer_split_k)
                else:
                    wc_single = tuning.warp_row_choice_for(
                        ("single", sel.program.store.shape[1], reduction_size(sel.program), False)
                    )
                    if wc_single is not None and wc_single.split_k > 1:
                        wr_sk = int(wc_single.split_k)
            if ep_only_ts or wr_sk > 1:
                base_wr = wr_dec if wr_dec is not None else WarpRowPhaseDecision()
                wr_dec = replace(base_wr, epilogue_only_turnstile=ep_only_ts, split_k=wr_sk)
                warp_row_decisions[idx] = wr_dec

        eff_workers = (
            1
            if phase.recompute
            else (
                partitions[idx][0]
                if idx in partitions
                else (
                    wr_dec.free_attention_workers
                    if wr_dec is not None and wr_dec.free_attention_workers is not None
                    else workers
                )
            )
        )
        phase_workers[idx] = eff_workers
        wb = counted.wait_blocks.get(idx, 0)
        pub_tile = idx in counted.publish_bases and is_self_publishing(phase.body)
        pub_heads = idx in counted.head_publish_bases
        norm_prog = selected[norm_folds[idx]].program if idx in norm_folds else None
        f_choice = flash_choices.get(idx)

        bp = _plan_body_for_phase(
            sel,
            eff_workers,
            target=target,
            wait_block=wb,
            publish_tile=pub_tile,
            publish_heads=pub_heads,
            norm=norm_prog,
            turnstile_wait=wr_turnstile_eligible,
            argmax_fused=(idx in argmax_folds),
            split_k=wr_sk,
            flash_choice=f_choice,
        )
        units_val = bp.tile_count if bp is not None else phase.work_item_count
        phase_units[idx] = units_val

        if sel.program.family == "attention":
            details = bp.details if bp is not None else None
            if BACKEND.flash_adapter(sel.body.provider) is not None and details is not None:
                internal_ts = bool(wr_turnstile_eligible and getattr(details, "use_swap_qk", False))
            else:
                internal_ts = bool(wr_turnstile_eligible and getattr(details, "is_split_decode", False))
            attention_decisions[idx] = AttentionPhaseDecision(
                internal_turnstile=internal_ts,
                flash_choice=f_choice,
            )

        if (
            sel.body.provider == "generic"
            and not phase.recompute
            and not phase.counted
            and units_val == 1
            and phase.body.scratch.size_bytes == 0
            and (bp is None or bp.scratch_bytes == 0)
            and (bp is None or not getattr(bp.details, "phase_floats", 0))
            and (bp is None or not getattr(bp.details, "phase_counters", 0))
        ):
            batchable_u1.add(idx)

    batchable_u1_phases = frozenset(batchable_u1)

    # 5. Rotations, L0 atomic turnstiles, folded barrier elisions, & strided CTA placement.
    rotations = _compute_interval_rotations(
        plan, phase_units, partitions, warp_row_decisions, recompute_fence_indices
    )
    leader_maps: dict[str, dict[int, tuple[int, ...]]] = {}
    for grp in sibling_groups:
        leader_maps.setdefault(grp.kind, {})[grp.leader_phase] = grp.member_phases
    analyzer = PhysicalWorkspaceAnalyzer(plan, selected, *leader_maps.values())

    turnstile_on = tuning.norm_turnstile if tuning is not None else True
    if (
        turnstile_on
        and supports_quack_modes
        and not cta_timer_enabled()
        and stall_inject_phase() is None
    ):
        sync = plan_quack_turnstiles(
            plan,
            selected,
            phase_units,
            gemm_decisions,
            bindings_by_value,
            partitions,
            rotations,
            analyzer,
        )
    elif wr_turnstile_eligible:
        sync = plan_warp_row_turnstiles(
            plan,
            selected,
            phase_units,
            partitions,
            sibling_groups,
            counted,
            warp_row_decisions,
            attention_decisions,
            batchable_u1_phases,
            analyzer,
        )
    else:
        sync = TurnstileSyncPlan()

    extra_cleared = elide_folded_barriers(
        plan, argmax_folds, phase_units, sync.cleared_barriers, analyzer, sync=sync
    )
    if extra_cleared:
        sync = replace(sync, cleared_barriers=sync.cleared_barriers | extra_cleared)

    strides = _plan_strided_placement(
        plan,
        phase_units,
        gemm_decisions,
        partitions,
        rotations,
        sync,
        supports_quack_modes,
        tuning,
    )

    # 6. Assemble frozen CudaExecutionPlan, derive BarrierElisionSpec, and verify safety.
    cuda_exec = CudaExecutionPlan(
        selected=dict(selected),
        phase_units=dict(phase_units),
        body_threads=body_threads,
        has_gemm=has_gemm,
        gemm_provider=gemm_provider,
        wr_turnstile_eligible=wr_turnstile_eligible,
        recompute_fence_indices=recompute_fence_indices,
        norm_folds=dict(norm_folds),
        folded_norm_phases=folded_norm_phases,
        argmax_folds=dict(argmax_folds),
        folded_argmax_phases=folded_argmax_phases,
        sibling_groups=sibling_groups,
        partitions=dict(partitions),
        strides=dict(strides),
        rotations=dict(rotations),
        phase_workers=dict(phase_workers),
        counted=counted,
        sync=sync,
        gemm_decisions=dict(gemm_decisions),
        warp_row_decisions=dict(warp_row_decisions),
        attention_decisions=dict(attention_decisions),
        batchable_u1_phases=batchable_u1_phases,
    )
    elisions = cuda_exec.to_barrier_elision_spec()
    updated = replace(plan, target_execution=cuda_exec, barrier_elisions=elisions)
    verify_barrier_elisions(updated, updated.barrier_elisions)
    return updated


__all__ = [
    "allows_strided_placement",
    "find_argmax_folds",
    "find_horizontal_sibling_groups",
    "find_norm_folds",
    "find_table_gemm_sibling_groups",
    "find_warp_row_sibling_groups",
    "plan_cuda_execution",
    "prev_interval_outputs",
]
