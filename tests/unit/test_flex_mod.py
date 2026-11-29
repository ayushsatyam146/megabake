"""``flex_attention``'s score and mask mods as scalar IR (ops.flex_mod): every
mod lowers, prefill and decode alike, with its buffer reads as loads, and the
key bounds a mask implies bound the bodies' key loops without leaving it."""

from __future__ import annotations

import pytest
import torch

from megabake import canonicalize_semantics, form_regions, import_fx, make_backend
from megabake.ir import AxisIndex, Binary, ExprIndex, Load, Unary
from megabake.ops import RAW_SCORE, Attention

flex = pytest.importorskip("torch.nn.attention.flex_attention")


class _Flex(torch.nn.Module):
    """flex_attention with a soft cap and an ALiBi slope per head (score_mod
    buffer reads), a causal mask, a 2-D padding mask buffer and, when
    ``window``, a sliding window."""

    def __init__(self, window: int = 0, decode: bool = False):
        super().__init__()
        self.window = window
        self.decode = decode

    def forward(self, query, key, value, slopes, padding, position):
        window, decode = self.window, self.decode

        def score_mod(score, b, h, q_idx, kv_idx):
            score = 30.0 * torch.tanh(score / 30.0)
            return score + slopes[h] * (kv_idx - q_idx)

        def mask_mod(b, h, q_idx, kv_idx):
            # Decode: one query at the cache position; prefill: query q_idx.
            query_position = q_idx + position if decode else q_idx
            visible = (kv_idx <= query_position) & padding[b, kv_idx]
            if window:
                visible = visible & (kv_idx > query_position - window)
            return visible

        block_mask = flex.create_block_mask(
            mask_mod, query.shape[0], 1, query.shape[2], key.shape[2], device=query.device
        )
        return flex.flex_attention(query, key, value, score_mod=score_mod, block_mask=block_mask)


def _inputs(query_length: int, keys: int = 48):
    torch.manual_seed(5)
    query = torch.randn(2, 4, query_length, 16)
    key, value = torch.randn(2, 4, keys, 16), torch.randn(2, 4, keys, 16)
    slopes = torch.tensor([0.5, 0.25, 0.125, 0.0625])
    padding = torch.ones(2, keys, dtype=torch.bool)
    padding[1, 30:] = False
    return query, key, value, slopes, padding, torch.tensor(20)


def _attention(model, inputs, mode):
    torch._dynamo.reset()
    backend = make_backend(mode=mode, compile_kernel=False, cache=False)
    with torch.no_grad():
        torch.compile(model, backend=backend, fullgraph=True)(*inputs)
    prepared = backend.megabake_last_prepared
    graph = form_regions(canonicalize_semantics(import_fx(prepared.graph, prepared.context)))
    unresolved = [op.id for op in graph.ops.values() if op.tensor_program is None]
    assert not unresolved, unresolved
    found = [
        candidate
        for region in graph.regions
        for candidate in region.fusion_candidates
        if isinstance(candidate.semantics, Attention)
    ]
    assert found, "flex_attention formed no attention region"
    return graph, found[0]


def _walk(expression):
    pending = [expression]
    while pending:
        node = pending.pop()
        yield node
        for name in ("lhs", "rhs", "operand", "condition", "true_value", "false_value"):
            child = getattr(node, name, None)
            if child is not None:
                pending.append(child)


@pytest.mark.parametrize("window", [0, 8])
def test_prefill_mods_lower_with_buffer_reads(window):
    graph, candidate = _attention(_Flex(window), _inputs(12), "prefill")
    attention = candidate.semantics
    program = candidate.tensor_program
    # The soft cap and the ALiBi slope read: the slope buffer indexed by the
    # query head, over the scaled score.
    score = attention.score_mod_expr
    nodes = list(_walk(score))
    assert Load(RAW_SCORE, "torch.float32") in nodes
    assert any(isinstance(node, Unary) and node.operator == "tanh" for node in nodes)
    loads = {load.id: load for load in program.loads}
    slope_loads = [load for load in loads.values() if load.id.startswith("attention:score_mod")]
    assert len(slope_loads) == 1 and slope_loads[0].source_shape == (4,)
    # The causal bound bounds the key loop; the padding read (and the
    # window's lower bound) stay in the mask expression.
    assert attention.mask.kind == "typed_where" and attention.mask.causal_offset == 0
    mask_nodes = list(_walk(attention.mask_mod_expr))
    padding_loads = [load for load in loads.values() if load.id.startswith("attention:mask_mod")]
    assert [load.source_shape for load in padding_loads] == [(2, 48)]
    assert padding_loads[0].axes[1] == "k"
    assert any(isinstance(node, Binary) and node.operator in {"gt", "lt"} for node in mask_nodes) == bool(window)
    # Every mod value scores in FP32, the working precision of flex's mods.
    assert not any(
        getattr(node, "dtype", None) in {"torch.bfloat16", "torch.float16"}
        for node in nodes
        if not isinstance(node, Load)
    )


@pytest.mark.parametrize("window", [0, 8])
def test_decode_bounds_keys_and_keeps_the_rest_of_the_mask(window):
    graph, candidate = _attention(_Flex(window, decode=True), _inputs(1), "decode")
    attention = candidate.semantics
    loads = {load.id for load in candidate.tensor_program.loads}
    # kv_idx <= position bounds the keys the decode body reads (valid length
    # position + 1), the window too; only the padding read stays to test.
    assert attention.mask.kind == "stateful_causal"
    assert attention.mask.valid_length_offset == 1
    assert attention.mask.window_offsets == ((1 - window, 0) if window else None)
    assert "attention:valid_length" in loads
    assert {read.load_id for read in candidate.tensor_program.bounded_reads} == {
        "attention:k",
        "attention:v",
    }
    mask_nodes = list(_walk(attention.mask_mod_expr))
    assert [node for node in mask_nodes if isinstance(node, Load)]
    assert not any(isinstance(node, AxisIndex) and node.axis == "s" for node in mask_nodes)


def test_computed_buffer_index_is_an_expr_index():
    from megabake.ops.flex_mod import translate_flex_mod_subgraph

    from megabake.graph import StorageRelation, Value

    graph = torch.fx.symbolic_trace(lambda score, b, h, q, kv, bias: score + bias[kv - q + 47])
    bias = Value(
        id="value:bias", name="bias", source_fx_id="fx:bias", shape=(95,), dtype="torch.float32",
        device="cpu", strides=(1,), storage_relation=StorageRelation(storage_id="value:bias"),
        kind="input",
    )
    expression, loads = translate_flex_mod_subgraph(graph, "score", [bias])
    (load,) = loads
    (axis,) = load.axes
    assert isinstance(axis, ExprIndex)
    assert {node.axis for node in _walk(axis.expr) if isinstance(node, AxisIndex)} == {"k", "s"}
    assert isinstance(expression, Binary) and expression.operator == "add"


def test_identity_mods_translate_to_nothing():
    from megabake.ops.flex_mod import translate_flex_mod_subgraph

    score = torch.fx.symbolic_trace(lambda score, b, h, q, kv: score)
    assert translate_flex_mod_subgraph(score, "score", []) == (None, ())
    always = torch.fx.symbolic_trace(lambda b, h, q, kv: True)
    assert translate_flex_mod_subgraph(always, "mask", []) == (None, ())
