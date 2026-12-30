"""Bytes and FLOPs each scheduled phase must move.

Derived strictly from the plan so analytical cost models can rank plans before
any code runs:
- Every distinct input value is read once, every output written once.
- Bounded slice reads (decode K/V) count only up to ``kv_valid_length``.
- Absorbed scatters write only their active rows.
- Gather reads at most as many table bytes as it writes.
- Contractions count ``2 * prod(iteration_domains) * accumulators`` FLOPs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from .graph import DTYPE_BYTES, storage_roots
from .ir import Accumulator, RegionProgram, TensorProgram, iter_expr
from .plan import KernelPlan, SelectedBody
from .schedule import ScheduledPhase


@dataclass(frozen=True)
class PhaseTraffic:
    bytes_read: int
    bytes_written: int
    flops: int
    weight_bytes: int

    @property
    def bytes_moved(self) -> int:
        return self.bytes_read + self.bytes_written


def _itemsize(dtype: str | None) -> int:
    if dtype is None:
        return 0
    return DTYPE_BYTES.get(dtype, 0)


def _value_bytes(plan: KernelPlan, value_id: str) -> int:
    if plan.graph is None:
        return 0
    value = plan.graph.values.get(value_id)
    if value is None or value.shape is None:
        return 0
    return math.prod(value.shape) * _itemsize(value.dtype)


def _is_parameter(plan: KernelPlan, value_id: str) -> bool:
    """True when ``value_id`` is a model parameter or aliases/views one."""
    graph = plan.graph
    if graph is None:
        return False
    values = graph.values
    value = values.get(value_id)
    if value is None:
        return False
    if value.kind == "parameter":
        return True
    for root_id in storage_roots(values, value_id):
        root = values.get(root_id)
        if root is not None and root.kind == "parameter":
            return True
    cur_id = value_id
    seen: set[str] = set()
    while cur_id not in seen:
        seen.add(cur_id)
        cur = values.get(cur_id)
        if cur is None or cur.producer is None:
            return False
        op = graph.ops.get(cur.producer)
        if (
            op is None
            or not op.operands
            or not isinstance(op.tensor_program, TensorProgram)
            or op.tensor_program.family != "view"
        ):
            return False
        cur_id = op.operands[0]
        parent = values.get(cur_id)
        if parent is not None and parent.kind == "parameter":
            return True
        for root_id in storage_roots(values, cur_id):
            root = values.get(root_id)
            if root is not None and root.kind == "parameter":
                return True
    return False


def _contraction_flops(program: RegionProgram) -> int:
    if program.family != "contraction":
        return 0
    points = math.prod(domain.size for domain in program.iteration_domains)
    if isinstance(program, TensorProgram):
        acc_indices = {
            node.index
            for root in (program.post, program.combine)
            if root is not None
            for node in iter_expr(root)
            if isinstance(node, Accumulator)
        }
        accumulators = max(1, len(acc_indices))
    else:
        accumulators = 1
    return 2 * points * accumulators


def phase_traffic(
    plan: KernelPlan,
    phase: ScheduledPhase,
    kv_valid_length: int | None = None,
    *,
    selection_by_region: Mapping[str, SelectedBody] | None = None,
) -> PhaseTraffic:
    """Bytes and FLOPs of one phase. ``kv_valid_length`` caps bounded reads."""
    if selection_by_region is not None:
        selection = selection_by_region[phase.region_id]
    else:
        selection = next(s for s in plan.selection.selections if s.region_id == phase.region_id)
    program = selection.program
    inputs = list(dict.fromkeys(selection.inputs))
    outputs = list(dict.fromkeys(selection.outputs))
    read = written = weights = flops = 0

    bounded_reads_bytes: dict[str, int] = {}
    loads = {load.id: load for load in getattr(program, "loads", ())}
    for bounded in getattr(program, "bounded_reads", ()) or ():
        load = loads.get(bounded.load_id)
        if load is None or not bounded.capacity:
            continue
        valid = (
            bounded.capacity
            if kv_valid_length is None
            else min(kv_valid_length, bounded.capacity)
        )
        bounded_reads_bytes[load.value_id] = (
            _value_bytes(plan, load.value_id) * valid // bounded.capacity
        )
    if plan.graph is not None:
        for scatter in getattr(program, "absorbed_scatters", ()) or ():
            target = plan.graph.values.get(scatter.target_value_id)
            if target is None or target.shape is None:
                continue
            written += (
                _value_bytes(plan, scatter.target_value_id)
                * scatter.rows
                // target.shape[scatter.axis]
            )

    gather = (
        getattr(program, "family", "") == "gather"
        or phase.body.semantic.operation_family == "gather"
    )
    output_bytes = sum(_value_bytes(plan, value_id) for value_id in outputs)
    for value_id in inputs:
        if value_id in bounded_reads_bytes:
            read += bounded_reads_bytes[value_id]
            continue
        size = _value_bytes(plan, value_id)
        is_weight = _is_parameter(plan, value_id)
        if gather and is_weight:
            size = min(size, output_bytes)
        read += size
        if is_weight:
            weights += size
    written += output_bytes

    if getattr(program, "family", "") == "contraction":
        flops = _contraction_flops(program)
    elif getattr(program, "family", "") == "attention":
        domains = {d.axis: d.size for d in getattr(program, "iteration_domains", ())}
        batch_heads = domains.get("bh", domains.get("b", 1) * domains.get("h", 1))
        q_len = domains.get("s", 1)
        kv_cap = domains.get("k", 0)
        head_dim = domains.get("d", 0)
        visible_kv = kv_cap if kv_valid_length is None else min(kv_valid_length, kv_cap)
        flops = 4 * batch_heads * q_len * visible_kv * head_dim
    return PhaseTraffic(read, written, flops, weights)


def plan_traffic(plan: KernelPlan, kv_valid_length: int | None = None) -> list[PhaseTraffic]:
    selection_by_region = {s.region_id: s for s in plan.selection.selections}
    return [
        phase_traffic(plan, phase, kv_valid_length, selection_by_region=selection_by_region)
        for phase in plan.phases
    ]
