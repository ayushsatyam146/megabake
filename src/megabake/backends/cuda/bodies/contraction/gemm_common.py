"""Shared contraction and epilogue helpers used across cross-arch, SM90, and SM100 GEMMs."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from .....ir import AxisAffine, IndexedLoad
from ...platform import from_dlpack
from ..expr_emit import (
    UnsupportedExpression,
    cast_expression,
    emit_expression,
    epilogue_loads,
    paired_contraction_loads,
)


def paired_contraction(program: Any) -> bool:
    """Whether ``program`` multiplies one left operand by two right operands
    (loads 1 and 2), with ``program.post`` reading ``Accumulator(index=1)``."""
    return paired_contraction_loads(program)


def epilogue_source(program: Any, symbol: str) -> str:
    """Emit a ``@cute.jit`` epilogue callable evaluating ``program.post`` at ``(o0, o1)``."""
    loads: tuple[IndexedLoad, ...] = epilogue_loads(program)
    value = cast_expression(
        emit_expression(
            program.post,
            {load.id: index for index, load in enumerate(loads)},
            {"o0": "o0", "o1": "o1"},
            loads,
        ),
        program.store.dtype,
    )
    return (
        "@cute.jit\n"
        f"def {symbol}(accumulator, accumulator_1, o0, o1, tensor_bindings):\n"
        f"    return {value.code}\n"
    )


def epilogue_rejection(program: Any) -> str | None:
    """Validate fused epilogue operand layouts and expression emitability."""
    if paired_contraction(program):
        first, second = program.loads[1:3]
        if (first.axes, first.strides, first.dtype, first.source_shape) != (
            second.axes,
            second.strides,
            second.dtype,
            second.source_shape,
        ):
            return "paired operands must share one layout"
    for load in epilogue_loads(program):
        for axis in load.axes:
            references = (
                (axis,)
                if isinstance(axis, str)
                else tuple(term.axis for term in axis.terms)
                if isinstance(axis, AxisAffine)
                else ()
                if isinstance(axis, int)
                else None
            )
            if references is None or not set(references) <= {"o0", "o1"}:
                return "epilogue operands must be indexed by the output coordinates"
    try:
        epilogue_source(program, "_epilogue")
    except UnsupportedExpression as error:
        return f"epilogue expression is not supported: {error}"
    return None


def split_k_from_name(name: str, *, prefix: str | None = None) -> int:
    """Parse ``_k<N>`` split-K count from a body config name (1 when absent)."""
    if prefix is not None and not name.startswith(prefix):
        return 1
    match = re.search(r"_k(\d+)(?=_|$)", name)
    return int(match.group(1)) if match else 1


def arrange_operands(
    activation: Any,
    weights: Sequence[Any],
    output: Any,
    *,
    swap_ab: bool = True,
) -> tuple[Any, ...]:
    """Order ``(activation, *weights, output)`` for swapAB or standard CUTLASS GEMM."""
    if swap_ab:
        # swapAB: CUTLASS A is the weight, B the activation, D the output^T.
        return (*weights, activation, output.t())
    return (activation, *weights, output)


def cute_gemm_tensors(a: Any, b: Any, c: Any, splits: int = 1) -> tuple[Any, Any, Any]:
    """CuTe ``(A, B, C)`` views with an L mode (or K-split L mode for ``splits > 1``)."""
    if a.ndim > 2:
        a = a.reshape(-1, a.shape[-1])
    if b.ndim > 2:
        b = b.reshape(-1, b.shape[-1])
    if any(tensor.data_ptr() % 16 for tensor in (a, b, c)):
        raise ValueError("GEMM tensor base addresses must be 16-byte aligned")

    def view(tensor: Any) -> Any:
        leading_dim = next(index for index, stride in enumerate(tensor.stride()) if stride == 1)
        return from_dlpack(tensor.unsqueeze(-1), assumed_align=16).mark_layout_dynamic(
            leading_dim=leading_dim
        )

    def split_view(tensor: Any) -> Any:
        rows, reduction = tensor.shape
        chunk = reduction // splits
        split = tensor.as_strided((rows, chunk, splits), (tensor.stride(0), 1, chunk))
        return from_dlpack(split, assumed_align=16).mark_layout_dynamic(leading_dim=1)

    if splits > 1:
        return split_view(a), split_view(b), view(c)
    return view(a), view(b), view(c)


__all__ = [
    "arrange_operands",
    "cute_gemm_tensors",
    "epilogue_loads",
    "epilogue_rejection",
    "epilogue_source",
    "paired_contraction",
    "split_k_from_name",
]
