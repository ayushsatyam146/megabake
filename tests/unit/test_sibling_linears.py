"""prepare.fuse_sibling_linears: Q/K/V-style siblings become one GEMM over
concatenated weights; gate/up pairs that meet in SiLU*up stay apart."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from megabake.prepare import ABSORBED_WEIGHT, fuse_sibling_linears

HIDDEN = 128


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q = torch.nn.Linear(HIDDEN, 2 * HIDDEN, bias=False)
        self.k = torch.nn.Linear(HIDDEN, 64, bias=False)
        self.v = torch.nn.Linear(HIDDEN, 64, bias=False)
        self.gate = torch.nn.Linear(HIDDEN, 192, bias=False)
        self.up = torch.nn.Linear(HIDDEN, 192, bias=False)

    def forward(self, x):
        q = self.q(x).view(x.shape[0], 1, -1, 64)
        k = self.k(x).view(x.shape[0], 1, -1, 64)
        v = self.v(x).view(x.shape[0], 1, -1, 64)
        mlp = torch.nn.functional.silu(self.gate(x)) * self.up(x)
        return q.sum(-1), k.sum(-1), v, mlp


@dataclass(frozen=True)
class Prepared:
    graph: Any
    example_inputs: tuple
    context: Any


def _prepared(tokens: int):
    torch.manual_seed(0)
    module = Block().to(torch.bfloat16).eval()
    params = dict(module.named_parameters())
    names = list(params)

    def forward(*args):
        weights = dict(zip(names, args[:-1], strict=True))
        return torch.func.functional_call(module, weights, (args[-1],))

    x = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16)
    inputs = (*params.values(), x)
    graph = make_fx(forward, tracing_mode="fake", pre_dispatch=False)(*inputs)
    context = SimpleNamespace(
        input_specs=tuple(SimpleNamespace(kind="parameter") for _ in names)
        + (SimpleNamespace(kind="user_input"),)
    )
    return Prepared(graph, inputs, context), inputs, forward


def _mms(graph):
    return [node for node in graph.graph.nodes if node.target is torch.ops.aten.mm.default]


@pytest.mark.parametrize("tokens", [1, 32])
def test_fuses_qkv_and_keeps_gate_up(tokens, monkeypatch):
    monkeypatch.delenv("MEGABAKE_FUSE_SIBLING_LINEARS", raising=False)
    prepared, inputs, forward = _prepared(tokens)
    assert len(_mms(prepared.graph)) == 5
    expected = forward(*inputs)
    fused, count = fuse_sibling_linears(prepared)
    assert count == 1
    mms = _mms(fused.graph)
    # q/k/v -> one GEMM of 256 + 64 + 64 features; gate and up untouched.
    assert sorted(tuple(node.meta["val"].shape) for node in mms) == sorted(
        [(tokens, 384), (tokens, 192), (tokens, 192)]
    )
    cats = [node for node in fused.graph.graph.nodes if node.target is torch.ops.aten.cat.default]
    assert len(cats) == 1 and cats[0].meta[ABSORBED_WEIGHT]
    slices = [node for node in fused.graph.graph.nodes if node.target is torch.ops.aten.slice.Tensor]
    assert [node.meta["val"].storage_offset() for node in slices] == [0, 256, 320]
    assert all(node.meta["val"].stride() == (384, 1) for node in slices)
    # Every view reachable from the slices became a reshape.
    for node in slices:
        for user in node.users:
            assert user.target is not torch.ops.aten.view.default
    actual = fused.graph(*inputs)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want)


def test_disabled_by_environment(monkeypatch):
    monkeypatch.setenv("MEGABAKE_FUSE_SIBLING_LINEARS", "0")
    prepared, _, _ = _prepared(4)
    fused, count = fuse_sibling_linears(prepared)
    assert count == 0 and fused is prepared
    assert len(_mms(prepared.graph)) == 5
