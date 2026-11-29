"""Bytes and FLOPs each scheduled phase must move (X0.1).

This is the numerator of a speed-of-light time: what the phase cannot avoid
moving through HBM, with every byte counted once. It is derived from the
plan only, so the same numbers can rank plans (X2.3) before anything runs.

Rules:

- Every distinct input value is read once, every output written once.
- A bounded slice read (``TensorProgram.bounded_reads``, a decode's K/V) is
  read only up to its bound, not at its capacity, and an absorbed scatter
  (``TensorProgram.absorbed_scatters``) writes only the rows of its source.
- A gather (embedding lookup) reads as many table bytes as it writes.
- A contraction costs two FLOPs per iteration point of its einsum and
  accumulator (``2·M·N·K`` for a GEMM, twice that for a paired one);
  everything else is counted as bandwidth only (decode-sized elementwise
  FLOPs are negligible next to their bytes).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .plan import KernelPlan
from .schedule import ScheduledPhase


@dataclass(frozen=True)
class PhaseTraffic:
    bytes_read: int
    bytes_written: int
    flops: int
    weight_bytes: int  # the part of bytes_read that is parameters
    kv_bytes: int  # the part of bytes_read/written that is KV cache

    @property
    def bytes_moved(self) -> int:
        return self.bytes_read + self.bytes_written


def _itemsize(dtype: str | None) -> int:
    if dtype is None:
        return 0
    name = dtype.removeprefix("torch.")
    return torch.empty((), dtype=getattr(torch, name)).element_size()


def _value_bytes(plan: KernelPlan, value_id: str) -> int:
    value = plan.graph.values[value_id]
    if value.shape is None:
        return 0
    return math.prod(value.shape) * _itemsize(value.dtype)


def _is_parameter(plan: KernelPlan, value_id: str, depth: int = 0) -> bool:
    """A parameter, or a view (permute/view/expand) of one."""
    graph = plan.graph
    value = graph.values[value_id]
    if value.kind == "parameter":
        return True
    if depth > 8 or value.producer is None or value.producer not in graph.ops:
        return False
    op = graph.ops[value.producer]
    view_like = op.attributes.get("target", "") if isinstance(op.attributes, dict) else ""
    operands = [operand for operand in op.operands if operand in graph.values]
    if len(operands) != 1:
        return False
    if view_like and not any(name in str(view_like) for name in ("permute", "view", "expand", "t.", "transpose", "reshape", "alias")):
        return False
    return _is_parameter(plan, operands[0], depth + 1)


def phase_traffic(
    plan: KernelPlan, phase: ScheduledPhase, kv_valid_length: int | None = None
) -> PhaseTraffic:
    """Bytes and FLOPs of one phase. ``kv_valid_length`` is the number of
    cached keys the call attends over (None: the full capacity)."""
    selection = next(s for s in plan.selection.selections if s.region_id == phase.region_id)
    program = selection.program
    inputs = list(dict.fromkeys(selection.inputs))
    outputs = list(dict.fromkeys(selection.outputs))
    read = written = weights = kv = flops = 0

    kv_reads: dict[str, int] = {}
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
        kv_reads[load.value_id] = _value_bytes(plan, load.value_id) // bounded.capacity * valid
    for scatter in getattr(program, "absorbed_scatters", ()) or ():
        source = loads.get(scatter.source_load_id)
        target = plan.graph.values[scatter.target_value_id]
        if source is None or target.shape is None:
            continue
        # The rows written: the source's extent along the scatter axis.
        rows = source.source_shape[scatter.axis] if source.source_shape else 1
        kv_written = _value_bytes(plan, scatter.target_value_id) // target.shape[scatter.axis] * rows
        written += kv_written
        kv += kv_written

    gather = phase.body.name.startswith("generic_gather") or getattr(program, "family", "") == "gather"
    output_bytes = sum(_value_bytes(plan, value_id) for value_id in outputs)
    for value_id in inputs:
        if value_id in kv_reads:
            read += kv_reads[value_id]
            kv += kv_reads[value_id]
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
        # One multiply-add per iteration point and accumulator; a paired
        # (gate·up) body keeps two accumulators.
        from .einsum import einsum_view

        flops = einsum_view(program).flops
    return PhaseTraffic(read, written, flops, weights, kv)


def plan_traffic(plan: KernelPlan, kv_valid_length: int | None = None) -> list[PhaseTraffic]:
    return [phase_traffic(plan, phase, kv_valid_length) for phase in plan.phases]
