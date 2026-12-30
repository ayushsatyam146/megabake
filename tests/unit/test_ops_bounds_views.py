"""Unit tests for canonical ops/views, ops/bounds, ops/flex_mod, ops/rope,
ops/norm, and ops/conv1d safety in ``megabake``."""

from __future__ import annotations

import torch
from torch import nn

from megabake import canonicalize_graph, form_regions, import_fx, lower_semantics, make_backend
from megabake.ir import AxisIndex, Binary, Constant, Load, TileBlockProgram
from megabake.ops.bounds import merge_bounds, solve_expr_bounds
from megabake.ops.flex_mod import flex_key_bounds
from megabake.ops.matching import has_illegal_effects
from megabake.ops.rope import Rope
from megabake.ops.views import is_cast_op


def test_flex_key_bounds_tightens_multiple_upper_bounds() -> None:
    kv = AxisIndex("k", "torch.int64")
    q = AxisIndex("s", "torch.int64")
    # k <= s + 5 AND k <= s + 2 -> must tighten to causal offset +2, NOT keep first (+5)!
    c1 = Binary("le", kv, Binary("add", q, Constant(5, "torch.int64"), "torch.int64"), "torch.bool")
    c2 = Binary("le", kv, Binary("add", q, Constant(2, "torch.int64"), "torch.int64"), "torch.bool")
    conj = Binary("logical_and", c1, c2, "torch.bool")

    res, rem = solve_expr_bounds(conj, (), kv_length=64, query_length=16)
    assert res.causal == 2
    assert rem is None

    kb = flex_key_bounds(conj, (), kv_length=64, query_length=16)
    assert kb.causal == 2 or kb.window == 2
    assert kb.exact is True

    r1, _ = solve_expr_bounds(c1, (), kv_length=64, query_length=16)
    r2, _ = solve_expr_bounds(c2, (), kv_length=64, query_length=16)
    merged = merge_bounds(r1, r2)
    assert merged.causal == 2


def test_split_halves_rope_supports_fp16_and_broadcast_cos_sin() -> None:
    class _SplitHalvesRope(nn.Module):
        def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            d = x.shape[-1] // 2
            x1, x2 = x[..., :d], x[..., d:]
            return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    cap = make_backend(compile_kernel=False, cache=False)
    x = torch.randn(1, 4, 8, 64, dtype=torch.float16)
    cos = torch.randn(1, 1, 8, 32, dtype=torch.float16)
    sin = torch.randn(1, 1, 8, 32, dtype=torch.float16)
    torch._dynamo.reset()
    with torch.no_grad():
        torch.compile(_SplitHalvesRope().eval(), backend=cap, fullgraph=True, dynamic=False)(
            x, cos, sin
        )
    prepared = cap.megabake_last_prepared
    graph = form_regions(canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context))))
    rope_cands = [
        cand
        for region in graph.regions
        for cand in region.fusion_candidates
        if isinstance(cand.semantics, Rope) and cand.executable
    ]
    assert rope_cands, "Expected FP16 broadcast split_halves RoPE to match cleanly"


def test_has_illegal_effects_checks_may_mutate_inputs() -> None:
    from megabake.graph import LoweringStatus, Op, OpEffects

    op = Op(
        id="op:mystery",
        source_fx_ids=("fx:mystery",),
        operands=(),
        results=(),
        attributes={"target": "custom.mystery"},
        tensor_program=None,
        effects=OpEffects(may_mutate_inputs=True),
        lowering=LoweringStatus(),
    )
    assert has_illegal_effects(op) is True
    assert is_cast_op(op) is False


def test_depthwise_conv1d_sliding_window_builds_verified_tile_block() -> None:
    class _DecodeConv1d(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(16, 1, 4, dtype=torch.bfloat16))

        def forward(self, state: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            cat = torch.cat([state, x], dim=-1)
            state.copy_(cat[..., 1:])
            y = torch.nn.functional.conv1d(cat, self.w, groups=16)[..., 1:2]
            return torch.nn.functional.silu(y)

    cap = make_backend(compile_kernel=False, cache=False)
    state = torch.randn(1, 16, 4, dtype=torch.bfloat16)
    x = torch.randn(1, 16, 1, dtype=torch.bfloat16)
    torch._dynamo.reset()
    with torch.no_grad():
        torch.compile(_DecodeConv1d().eval(), backend=cap, fullgraph=True, dynamic=False)(state, x)
    prepared = cap.megabake_last_prepared
    graph = form_regions(canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context))))
    tb_cands = [
        cand
        for region in graph.regions
        for cand in region.fusion_candidates
        if isinstance(cand.tensor_program, TileBlockProgram) and cand.executable
    ]
    assert tb_cands, "Expected depthwise sliding-window conv1d + SiLU to emit TileBlockProgram"
    assert isinstance(Load("l0", "torch.float32"), Load)


def test_enforce_convexity_catches_war_storage_hazard_and_bounds_where() -> None:
    from megabake.graph import ComputeGraph, LoweringStatus, Op, OpEffects, StorageRelation, Value
    from megabake.ops.bounds import solve_graph_cond_bounds
    from megabake.ops.tile_block_builder import enforce_convexity

    # Build a graph where op:read1 reads state (pos 0), op:mut writes state in-place (pos 1),
    # and op:read2 reads state (pos 2). {op:read1, op:read2} spans op:mut via WAR -> RAW edges.
    vals = {
        "v:state": Value(id="v:state", name="state", kind="input", source_fx_id="fx:state", shape=(8,), dtype="torch.float32", device="cpu", strides=(1,), users=("op:read1", "op:mut", "op:read2"), storage_relation=StorageRelation(storage_id="v:state")),
        "v:x": Value(id="v:x", name="x", kind="input", source_fx_id="fx:x", shape=(8,), dtype="torch.float32", device="cpu", strides=(1,), users=("op:mut",), storage_relation=StorageRelation(storage_id="v:x")),
        "v:r1": Value(id="v:r1", name="r1", kind="output", source_fx_id="fx:r1", shape=(8,), dtype="torch.float32", device="cpu", strides=(1,), producer="op:read1", storage_relation=StorageRelation(storage_id="v:r1")),
        "v:m": Value(id="v:m", name="m", kind="intermediate", source_fx_id="fx:m", shape=(8,), dtype="torch.float32", device="cpu", strides=(1,), producer="op:mut", storage_relation=StorageRelation(storage_id="v:state", aliases=("v:state",))),
        "v:r2": Value(id="v:r2", name="r2", kind="output", source_fx_id="fx:r2", shape=(8,), dtype="torch.float32", device="cpu", strides=(1,), producer="op:read2", storage_relation=StorageRelation(storage_id="v:r2")),
    }
    ops = {
        "op:read1": Op("op:read1", ("fx:r1",), ("v:state",), ("v:r1",), {}, None, OpEffects(), LoweringStatus()),
        "op:mut": Op("op:mut", ("fx:m",), ("v:state", "v:x"), ("v:m",), {}, None, OpEffects(mutates_inputs=True, mutated_operands=("v:state",)), LoweringStatus()),
        "op:read2": Op("op:read2", ("fx:r2",), ("v:state",), ("v:r2",), {}, None, OpEffects(), LoweringStatus()),
    }
    war_graph = ComputeGraph(vals, ops, ("v:state", "v:x"), ("v:r1", "v:r2"), ("v:r1", "v:r2"), None, None, {}, {})
    assert enforce_convexity({"op:read1", "op:read2"}, war_graph) != {"op:read1", "op:read2"}

    # solve_graph_cond_bounds honors allow_scalar_loads=False for prefill.
    class _PrefillMask(nn.Module):
        def forward(self, vlen: torch.Tensor) -> torch.Tensor:
            q = torch.arange(4).view(1, 1, 4, 1)
            k = torch.arange(8).view(1, 1, 1, 8)
            return (k <= q) & (k < vlen)

    cap2 = make_backend(compile_kernel=False, cache=False)
    torch._dynamo.reset()
    with torch.no_grad():
        torch.compile(_PrefillMask().eval(), backend=cap2, fullgraph=True, dynamic=False)(
            torch.tensor([4], dtype=torch.int64)
        )
    p2 = cap2.megabake_last_prepared
    g2 = canonicalize_graph(lower_semantics(import_fx(p2.graph, p2.context)))
    out_vid = g2.outputs[0]
    assert (
        solve_graph_cond_bounds(out_vid, 8, g2, q_len=4, allow_q_lower=True, allow_scalar_loads=False)
        is None
    )
    prefill_p = solve_graph_cond_bounds(
        out_vid, 8, g2, q_len=4, allow_q_lower=True, allow_scalar_loads=False, partial=True
    )
    assert prefill_p is not None and prefill_p.causal == 0 and prefill_p.upper is None
    dec_p = solve_graph_cond_bounds(
        out_vid, 8, g2, q_len=4, allow_q_lower=True, allow_scalar_loads=True, partial=True
    )
    assert dec_p is not None and dec_p.upper is not None
