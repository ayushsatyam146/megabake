"""Unit tests for IR canonicalization, typed OpEffects, canonical storage-root
resolution, and IR verification in ``megabake``."""

from __future__ import annotations

import torch
from torch import nn

from megabake import (
    canonicalize_graph,
    form_regions,
    import_fx,
    lower_semantics,
    make_backend,
)
from megabake.canonicalize import canonicalize_expr
from megabake.graph import OpEffects, op_written_storages, root_storage_id, storage_roots
from megabake.ir import Binary, Constant, Load, Unary


def test_canonicalize_expr_normalizes_pow_bool_and_comparisons() -> None:
    x = Load("l0", "torch.float32")
    sq = canonicalize_expr(Binary("pow", x, Constant(2, "torch.int64"), "torch.float32"))
    assert sq == Binary("mul", x, x, "torch.float32")

    a = Load("l0", "torch.int64")
    b = Load("l1", "torch.int64")
    ge = canonicalize_expr(Binary("ge", a, b, "torch.bool"))
    assert ge == Binary("le", b, a, "torch.bool")

    # True & ~l2 simplifies directly to ~l2 via boolean identity folding!
    band = canonicalize_expr(
        Binary(
            "bitwise_and",
            Constant(True, "torch.bool"),
            Unary("bitwise_not", Load("l2", "torch.bool"), "torch.bool"),
            "torch.bool",
        )
    )
    assert band == Unary("logical_not", Load("l2", "torch.bool"), "torch.bool")

    # Algebraic identities: 1/sqrt(x) -> rsqrt(x), neg(neg(x)) -> x, Where(not(c), a, b)
    inv_sqrt = canonicalize_expr(
        Binary("div", Constant(1.0, "torch.float32"), Unary("sqrt", x, "torch.float32"), "torch.float32")
    )
    assert inv_sqrt == Unary("rsqrt", x, "torch.float32")
    assert canonicalize_expr(Unary("neg", Unary("neg", x, "torch.float32"), "torch.float32")) == x


def test_canonicalize_unit_select_scatter_into_fill() -> None:
    class _UnitScatter(nn.Module):
        def forward(self, v: torch.Tensor) -> torch.Tensor:
            out = torch.zeros(1, 4, 1, 8, dtype=v.dtype)
            out[:, :, 0] = v
            return out

    cap = make_backend(compile_kernel=False, cache=False)
    x = torch.randn(1, 4, 8)
    torch._dynamo.reset()
    with torch.no_grad():
        torch.compile(_UnitScatter().eval(), backend=cap, fullgraph=True, dynamic=False)(x)
    prepared = cap.megabake_last_prepared
    lowered = lower_semantics(import_fx(prepared.graph, prepared.context))
    canon = canonicalize_graph(lowered)

    # Dead constant fill is eliminated via range-aware folding + fixpoint DCE;
    # select_scatter simplifies to single-load passthrough with zero magic strings.
    assert len(canon.ops) < len(lowered.ops)
    for op in canon.ops.values():
        prog = op.tensor_program
        if getattr(prog, "source_target", "") == "aten.select_scatter.default":
            assert len(prog.loads) == 1
            assert isinstance(prog.combine, Load)
            assert prog.combine.load_id == prog.loads[0].id
            assert len(op.operands) == 1


def test_op_effects_and_storage_roots_handle_may_mutate_inputs() -> None:
    eff = OpEffects(unknown=True, may_mutate_inputs=True)
    assert eff.has_side_effects is True

    class _Mut(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            v = x.view(-1)
            v.copy_(y.view(-1))
            return x + 1.0

    cap = make_backend(compile_kernel=False, cache=False)
    torch._dynamo.reset()
    with torch.no_grad():
        torch.compile(_Mut().eval(), backend=cap, fullgraph=True, dynamic=False)(
            torch.randn(2, 4), torch.randn(2, 4)
        )
    prepared = cap.megabake_last_prepared
    graph = form_regions(canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context))))
    copy_ops = [op for op in graph.ops.values() if op.effects.mutates_inputs]
    assert copy_ops
    written = op_written_storages(graph.values, copy_ops[0])
    assert root_storage_id(graph.values, graph.inputs[0]) in written
    assert storage_roots(graph.values, copy_ops[0].operands[0]) & written


def test_canonicalize_dce_preserves_verify_compute_graph_and_ir_verify_checks() -> None:
    import pytest

    from megabake.graph import verify_compute_graph
    from megabake.ir import (
        AxisIndex,
        ExprIndex,
        IndexedLoad,
        IterationDomain,
        TensorProgram,
        TensorStore,
        UnsupportedLowering,
        reduction_identity,
    )
    from megabake.ir_verify import verify_program

    # DCE must prune dead source_fx_ids so verify_compute_graph stays valid.
    class _UnitScatter(nn.Module):
        def forward(self, v: torch.Tensor) -> torch.Tensor:
            out = torch.zeros(1, 4, 1, 8, dtype=v.dtype)
            out[:, :, 0] = v
            return out

    cap = make_backend(compile_kernel=False, cache=False)
    torch._dynamo.reset()
    with torch.no_grad():
        torch.compile(_UnitScatter().eval(), backend=cap, fullgraph=True, dynamic=False)(
            torch.randn(1, 4, 8)
        )
    prepared = cap.megabake_last_prepared
    lowered = lower_semantics(import_fx(prepared.graph, prepared.context))
    canon = canonicalize_graph(lowered)
    assert len(canon.ops) < len(lowered.ops)
    verify_compute_graph(canon)

    # Integer minimum reduction identity must use INT_MAX, and unsupported dtype raises.
    assert reduction_identity("torch.int32", "minimum") == Constant((1 << 31) - 1, "torch.int32")
    assert reduction_identity("torch.uint8", "minimum") == Constant(255, "torch.uint8")
    with pytest.raises(UnsupportedLowering):
        reduction_identity("torch.complex64", "minimum")

    # verify_program(op=None) must validate ExprIndex.expr and reduction invariants.
    out_vid = next(iter(canon.outputs))
    out_val = canon.values[out_vid]
    bad_expr_prog = TensorProgram(
        family="elementwise",
        source_target="test.bad_expr",
        decomposition="test",
        iteration_domains=tuple(IterationDomain(f"o{i}", s) for i, s in enumerate(out_val.shape or ())),
        reduction_axes=(),
        loads=(
            IndexedLoad(
                "l0",
                canon.inputs[0],
                (ExprIndex(Binary("add", Load("missing_load", "torch.int64"), AxisIndex("o0", "torch.int64"), "torch.int64")), *(f"o{i}" for i in range(1, len(out_val.shape or ())))),
                out_val.strides or (),
                out_val.dtype or "torch.float32",
                out_val.shape,
            ),
        ),
        init=None,
        combine=Load("l0", out_val.dtype or "torch.float32"),
        post=None,
        accumulator_dtype=None,
        store=TensorStore(
            out_vid,
            out_val.shape or (),
            out_val.dtype or "torch.float32",
            out_val.strides or (),
            True,
        ),
    )
    with pytest.raises(UnsupportedLowering):
        verify_program(bad_expr_prog, canon)
