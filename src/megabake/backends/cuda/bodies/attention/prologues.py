"""Prologue evaluation and shared-scratch staging for CUDA decode attention.

Evaluates absorbed elementwise / per-head reduction prologue stages (such as
RMSNorm + RoPE) directly inside the decode attention body before score
computation. Uses explicit ``load_exprs`` on ``expr_emit.emit_expression``
with zero global ``ContextVar`` state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from .....ir import (
    Accumulator,
    Binary,
    Cast,
    IndexedLoad,
    Load,
    Unary,
    Where,
    expr_load_ids,
)
from .....ops import Prologue
from .....ops.attention_prologues import (
    dense_axes,
    output_axes,
    reduction_witnesses,
    row_axes,
)
from ..expr_emit import (
    cast_expression,
    cutlass_dtype,
    emit_axis_expr,
    emit_expression,
    emit_load_access,
)
from ..vector_emit import emit_warp_bfly_reduce


class _PrologueEmitter:
    """Statements evaluating a prologue's stages inside the decode body.

    A stage is evaluated where its result is read: a load of an earlier
    stage becomes that stage's expression at the coordinates the load
    addresses (storage offset, then the stage's dense axes), zero where the
    load is out of bounds, and rounded as the stage stores. A reduction stage
    reads its row's statistic from ``stats``.
    """

    def __init__(self, prologue: Prologue, program: Any, name: str) -> None:
        from .common import attention_bindings

        self.stats: dict[int, str] = {}
        self.prologue = prologue
        indices, _ = attention_bindings(program)
        self.bindings = {
            load.value_id: indices[load.id]
            for load in program.loads
            if load.id != "attention:write_pos"
        }
        self.name = name
        self.count = 0

    def fresh(self) -> str:
        self.count += 1
        return f"{self.name}_{self.count}"

    def unravel(
        self, element: str, stage: int, lines: list[str], indent: str
    ) -> dict[str, str]:
        program = self.prologue.stages[stage].program
        axes = dense_axes(program.store)
        assert axes is not None
        coordinates: dict[str, str] = {}
        for axis, (stride, size) in zip(output_axes(program), axes, strict=True):
            if not stride:
                coordinates[axis] = "0"
                continue
            name = self.fresh()
            lines.append(f"{indent}{name} = {element} // {stride} % {size}\n")
            coordinates[axis] = name
        return coordinates

    def operand(
        self, b: str, head: str, d: str, lines: list[str], indent: str
    ) -> dict[str, str]:
        """Coordinates of the last stage at operand element ``(b, 0, head, d)``
        for BSHD or ``(b, head, 0, d)`` for BHSD."""
        op_axes = self.prologue.operand.axes
        coords = (
            (b, head, "0", d)
            if len(op_axes) == 4 and op_axes[2] in {0, "s", "k"}
            else (b, "0", head, d)
        )
        terms = [
            f"({value}) * {stride}"
            for value, stride in zip(coords, self.prologue.operand.strides, strict=True)
            if stride and value != "0"
        ]
        element = self.fresh()
        lines.append(f"{indent}{element} = {' + '.join([str(self.prologue.offset), *terms])}\n")
        return self.unravel(element, len(self.prologue.stages) - 1, lines, indent)

    def translate(
        self,
        stage: int,
        load: Any,
        coordinates: Mapping[str, str],
        lines: list[str],
        indent: str,
    ) -> tuple[dict[str, str], str | None]:
        """Coordinates of the stage ``load`` reads, and its bounds condition."""
        current = self.prologue.stages[stage]
        values = [emit_axis_expr(axis, coordinates, ()) for axis in load.axes]
        bounds = [
            f"0 <= ({value}) < {size}"
            for axis, value, size in zip(load.axes, values, load.source_shape, strict=True)
            if not isinstance(axis, int)
        ]
        terms = [
            f"({value}) * {stride}"
            for value, stride in zip(values, load.strides, strict=True)
            if stride
        ]
        element = " + ".join([str(current.offsets[load.id]), *terms])
        condition = " and ".join(bounds) or None
        name = self.fresh()
        # Out of bounds reads element 0, so the inner loads stay in range.
        lines.append(
            f"{indent}{name} = {element}\n"
            if condition is None
            else f"{indent}{name} = ({element}) if ({condition}) else 0\n"
        )
        return self.unravel(name, current.inputs[load.id], lines, indent), condition

    def evaluate(
        self,
        stage: int,
        expression: Any,
        coordinates: Mapping[str, str],
        accumulator: str | None,
        lines: list[str],
        indent: str,
        dtype: str | None,
    ) -> str:
        """Emit a variable holding ``expression`` of ``stage`` at ``coordinates``
        (``accumulator`` names the reduction's statistic or running sum),
        cast to ``dtype`` when given."""
        current = self.prologue.stages[stage]
        program = current.program
        expression = _accumulator_as_load(expression)
        referenced = _referenced_loads(expression)
        loads = (
            *program.loads,
            IndexedLoad(
                "prologue:accumulator",
                "",
                (),
                (),
                program.accumulator_dtype or "torch.float32",
            ),
        )
        indices = {load.id: index for index, load in enumerate(loads)}
        hoisted: dict[str, str] = {}
        for load in program.loads:
            if load.id not in referenced:
                continue
            name = self.fresh()
            if load.id in current.inputs:
                inner_coordinates, condition = self.translate(
                    stage, load, coordinates, lines, indent
                )
                inner_program = self.prologue.stages[current.inputs[load.id]].program
                inner = self.evaluate(
                    current.inputs[load.id],
                    inner_program.post if inner_program.reduction_axes else inner_program.combine,
                    inner_coordinates,
                    self.stats.get(current.inputs[load.id]),
                    lines,
                    indent,
                    inner_program.store.dtype,
                )
                lines.append(
                    f"{indent}{name} = {inner}\n"
                    if condition is None
                    else (
                        f"{indent}{name} = {inner} if ({condition}) else "
                        f"{cutlass_dtype(load.dtype)}(0)\n"
                    )
                )
            else:
                access = emit_load_access(
                    load, self.bindings[load.value_id], program.loads, coordinates
                )
                lines.append(f"{indent}{name} = {access.code}\n")
            hoisted[load.id] = name
        if accumulator is not None:
            hoisted["prologue:accumulator"] = accumulator
        value = emit_expression(
            expression, indices, coordinates, loads, load_exprs=hoisted
        )
        if dtype is not None:
            value = cast_expression(value, dtype)
        name = self.fresh()
        lines.append(f"{indent}{name} = {value.code}\n")
        return name


def _accumulator_as_load(expression: Any) -> Any:
    if isinstance(expression, Accumulator):
        return Load("prologue:accumulator", expression.dtype)
    if isinstance(expression, Binary):
        return replace(
            expression,
            lhs=_accumulator_as_load(expression.lhs),
            rhs=_accumulator_as_load(expression.rhs),
        )
    if isinstance(expression, (Unary, Cast)):
        return replace(expression, operand=_accumulator_as_load(expression.operand))
    if isinstance(expression, Where):
        return replace(
            expression,
            condition=_accumulator_as_load(expression.condition),
            true_value=_accumulator_as_load(expression.true_value),
            false_value=_accumulator_as_load(expression.false_value),
        )
    return expression


def _referenced_loads(expression: Any) -> set[str]:
    return expr_load_ids(expression)


def prologue_staging(
    targets: Sequence[tuple[str, Prologue, str, str, int]],
    program: Any,
    batch: int,
    head_dim: int,
    threads: int,
    warps: int,
    partial_base: int,
    sync_stmt: str = "cute.arch.sync_threads()",
    scratch_prefix: str = "",
) -> str:
    """Staging lines for ``targets`` (name, prologue, head expression, FP32
    shared-scratch row offset expression, heads of that operand): first each
    reduction stage's statistic for the head's row, summed by the whole CTA
    (per-warp partials at ``partial_base``, combined in warp order, so every
    CTA computing a row gets the same value), then each operand row."""
    from .common import UnsupportedAttentionBody

    indent = "            "
    inner = indent + "    "
    lines: list[str] = []
    emitters: list[_PrologueEmitter] = []
    tasks: list[tuple[_PrologueEmitter, int, str, dict[str, str]]] = []
    for name, prologue, head, _, heads in targets:
        emitter = _PrologueEmitter(prologue, program, name)
        emitters.append(emitter)
        witnesses = reduction_witnesses(prologue, heads, batch, head_dim)
        if witnesses is None:
            raise UnsupportedAttentionBody("a prologue reduction reads several rows per head")
        for stage, (d, path) in sorted(witnesses.items()):
            coordinates = emitter.operand("b", head, str(d), lines, indent)
            current = len(prologue.stages) - 1
            for load_id in path:
                load = next(
                    item
                    for item in prologue.stages[current].program.loads
                    if item.id == load_id
                )
                coordinates, _ = emitter.translate(current, load, coordinates, lines, indent)
                current = prologue.stages[current].inputs[load_id]
            assert current == stage
            reduction = prologue.stages[stage].program
            rows = row_axes(reduction)
            row = {
                axis: (coordinates[axis] if axis in rows else "0")
                for axis in output_axes(reduction)
            }
            tasks.append((emitter, stage, f"{name}_stat_{stage}", row))
    if len(tasks) > head_dim:
        raise UnsupportedAttentionBody("too many prologue statistics for the warp scratch")
    if tasks:
        for _task, (emitter, stage, stat, row) in enumerate(tasks):
            reduction = emitter.prologue.stages[stage].program
            axis = reduction.reduction_axes[0]
            width = next(
                domain.size for domain in reduction.iteration_domains if domain.axis == axis
            )
            init = reduction.init.value if reduction.init is not None else 0
            lines.append(f"{indent}{stat} = cutlass.Float32({float(init)!r})\n")
            lines.append(f"{indent}for {stat}_r in cutlass.range(thread, {width}, {threads}):\n")
            body: list[str] = []
            value = emitter.evaluate(
                stage,
                reduction.combine,
                {**row, axis: f"{stat}_r"},
                stat,
                body,
                inner,
                "torch.float32",
            )
            lines.extend(body)
            lines.append(f"{inner}{stat} = {value}\n")
            lines.extend(
                f"{line}\n"
                for line in emit_warp_bfly_reduce(stat, "add", (16, 8, 4, 2, 1), indent=indent)
            )
        lines.append(f"{indent}if lane == 0:\n")
        for task, (_, _, stat, _) in enumerate(tasks):
            lines.append(
                f"{inner}scratch[{scratch_prefix}{partial_base} + warp * {len(tasks)} + {task}] = {stat}\n"
            )
        lines.append(f"{indent}{sync_stmt}\n")
        for task, (emitter, stage, stat, _) in enumerate(tasks):
            lines.append(f"{indent}{stat} = scratch[{scratch_prefix}{partial_base + task}]\n")
            lines.append(f"{indent}for {stat}_w in cutlass.range_constexpr(1, {warps}):\n")
            lines.append(
                f"{inner}{stat} = {stat} + "
                f"scratch[{scratch_prefix}{partial_base} + {stat}_w * {len(tasks)} + {task}]\n"
            )
            emitter.stats[stage] = stat
    for emitter, (_name, prologue, head, target, _) in zip(emitters, targets, strict=True):
        lines.append(f"{indent}for d in cutlass.range(thread, {head_dim}, {threads}):\n")
        last = len(prologue.stages) - 1
        stage_program = prologue.stages[last].program
        coordinates = emitter.operand("b", head, "d", lines, inner)
        value = emitter.evaluate(
            last,
            stage_program.post if stage_program.reduction_axes else stage_program.combine,
            coordinates,
            emitter.stats.get(last),
            lines,
            inner,
            stage_program.store.dtype,
        )
        lines.append(
            f"{inner}scratch[{scratch_prefix}{target} + d] = ({value}).to(cutlass.Float32)\n"
        )
    return "".join(lines)


_prologue_staging = prologue_staging

__all__ = [
    "_PrologueEmitter",
    "_accumulator_as_load",
    "_prologue_staging",
    "_referenced_loads",
    "prologue_staging",
]
