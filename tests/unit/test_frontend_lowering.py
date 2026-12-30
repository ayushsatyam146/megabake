"""Frontend FX preparation, parameter hoisting, semantic lowering, and region formation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from megabake import (
    canonicalize_graph,
    dump_lowering_graph,
    dump_region_graph,
    form_regions,
    import_fx,
    lower_semantics,
    make_backend,
)
from megabake.graph import dump_compute_graph
from megabake.hoist import hoist_prepared


class _MiniTransformerBlock(nn.Module):
    def __init__(self, hidden: int = 64, heads: int = 4, kv_heads: int = 2, ffn: int = 128) -> None:
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = hidden // heads
        self.norm1_w = nn.Parameter(torch.ones(hidden))
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.norm2_w = nn.Parameter(torch.ones(hidden))
        self.gate_proj = nn.Linear(hidden, ffn, bias=False)
        self.up_proj = nn.Linear(hidden, ffn, bias=False)
        self.down_proj = nn.Linear(ffn, hidden, bias=False)

    def _rms_norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._rms_norm(x, self.norm1_w)
        b, s, _ = h.shape
        q = self.q_proj(h).view(b, s, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        x = x + self.o_proj(attn.transpose(1, 2).reshape(b, s, -1))
        h2 = self._rms_norm(x, self.norm2_w)
        mlp = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp


def _capture_prepared(
    module: nn.Module, *inputs: torch.Tensor, mode: str = "decode", hoist_params: bool = True
):
    torch._dynamo.reset()
    cap = make_backend(mode=mode, compile_kernel=False, cache=False, hoist_params=hoist_params)
    with torch.no_grad():
        torch.compile(module, backend=cap, fullgraph=True, dynamic=False)(*inputs)
    return cap.megabake_last_prepared


def test_frontend_lowering_and_region_pipeline_on_transformer_block(tmp_path) -> None:
    torch.manual_seed(0)
    model = _MiniTransformerBlock().to(torch.bfloat16).eval()
    x = torch.randn(1, 4, 64, dtype=torch.bfloat16)

    prepared = _capture_prepared(model, x, mode="prefill")
    graph = import_fx(prepared.graph, prepared.context)
    lowering = canonicalize_graph(lower_semantics(graph))
    regions = form_regions(lowering)

    assert len(graph.ops) > 0
    families = {op.tensor_program.family for op in lowering.ops.values() if op.tensor_program}
    assert {"contraction", "sdpa", "elementwise"} <= families

    assert len(regions.regions) > 0
    dump_compute_graph(graph, tmp_path / "compute.txt")
    dump_lowering_graph(lowering, tmp_path / "lowering.txt")
    dump_region_graph(regions, tmp_path / "regions.txt")
    assert (tmp_path / "compute.txt").read_text()
    assert (tmp_path / "lowering.txt").read_text()
    assert (tmp_path / "regions.txt").read_text()


def test_parameter_hoisting_extracts_pure_weight_preprocessing() -> None:
    class _ScaledWeightLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(32, 32, dtype=torch.bfloat16))
            self.scale = nn.Parameter(torch.full((32, 1), 0.5, dtype=torch.bfloat16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w_eff = (self.w * self.scale).t()
            return x @ w_eff

    model = _ScaledWeightLinear().eval()
    x = torch.randn(1, 32, dtype=torch.bfloat16)
    prepared = _capture_prepared(model, x, mode="decode", hoist_params=False)
    hoisted_prepared, hoisted = hoist_prepared(prepared)

    assert hoisted is not None
    assert hoisted.hoisted_nodes >= 1
    ref = model(x)
    got = hoisted_prepared.graph(*hoisted_prepared.example_inputs)
    got_t = got[0] if isinstance(got, (tuple, list)) else got
    torch.testing.assert_close(got_t, ref, atol=1e-2, rtol=1e-2)


def test_conv1d_semantic_lowering() -> None:
    class _DepthwiseConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(16, 16, kernel_size=4, padding=3, groups=16, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x)[..., : x.shape[-1]]

    model = _DepthwiseConv().to(torch.bfloat16).eval()
    x = torch.randn(1, 16, 8, dtype=torch.bfloat16)
    prepared = _capture_prepared(model, x, mode="decode")
    graph = import_fx(prepared.graph, prepared.context)
    lowering = canonicalize_graph(lower_semantics(graph))
    assert any(
        op.tensor_program and op.tensor_program.family == "contraction"
        for op in lowering.ops.values()
    )
