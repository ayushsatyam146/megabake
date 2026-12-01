"""The apples-to-apples gate (benchmark_harness.verify_apples_to_apples) and
the shared post-grad graph digest."""

from __future__ import annotations

import pytest
import torch

from megabake.benchmark_harness import (
    ApplesToApplesError,
    copy_post_grad,
    inductor_fallback_calls,
    inductor_vendor_calls,
    post_grad_sha256,
    verify_apples_to_apples,
)


@torch.library.custom_op("megabake::injected_probe", mutates_args=())
def _injected(x: torch.Tensor) -> torch.Tensor:
    return x.clone()


@_injected.register_fake
def _(x):
    return torch.empty_like(x)


def _graph(function, *inputs) -> torch.fx.GraphModule:
    from torch.fx.experimental.proxy_tensor import make_fx

    return make_fx(function)(*inputs)


def test_gate_accepts_a_pure_aten_graph():
    graph = _graph(lambda x: torch.relu(x) + 1, torch.randn(4))
    assert verify_apples_to_apples(graph, None, None, "sdpa") == {"fx_purity": "ok"}


def test_gate_rejects_an_injected_megabake_op():
    graph = _graph(lambda x: torch.ops.megabake.injected_probe(x) * 2, torch.randn(4))
    with pytest.raises(ApplesToApplesError, match="not pure FX"):
        verify_apples_to_apples(graph, None, None, "sdpa")


def test_gate_rejects_call_module():
    class Outer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = torch.nn.ReLU()

        def forward(self, x):
            return self.inner(x)

    graph = torch.fx.symbolic_trace(Outer())
    assert any(node.op == "call_module" for node in graph.graph.nodes)
    with pytest.raises(ApplesToApplesError, match="call_module"):
        verify_apples_to_apples(graph, None, None, "eager")


def test_gate_rejects_inductor_wrappers_that_fall_back_or_name_megabake():
    class Compiled:
        def __init__(self, source):
            self.source_code = source

    graph = _graph(lambda x: x + 1, torch.randn(4))
    clean = "triton_poi_fused_add_0.run(buf0)\nextern_kernels.mm(a, b, out=c)\n"
    assert verify_apples_to_apples(graph, Compiled(clean), None, "eager")["inductor_fallback_ops"] == 0
    # SDPA's vendor kernels are Inductor's own lowering, reported apart.
    vendor = "buf1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(q, k, v, bias, False)\n"
    report = verify_apples_to_apples(graph, Compiled(vendor), None, "sdpa")
    assert report["inductor_vendor_kernels"] == ["aten._scaled_dot_product_efficient_attention"]
    eager_flex = "buf2 = torch.ops.higher_order.flex_attention(q, k, v, score, mask, 0.125)\n"
    assert inductor_fallback_calls(eager_flex) == ["higher_order.flex_attention"]
    with pytest.raises(ApplesToApplesError, match="eager ops"):
        verify_apples_to_apples(graph, Compiled(eager_flex), None, "flex_attention")
    with pytest.raises(ApplesToApplesError, match="no Triton flex-attention"):
        verify_apples_to_apples(graph, Compiled(clean), None, "flex_attention")
    with pytest.raises(ApplesToApplesError, match="names MegaBake"):
        verify_apples_to_apples(graph, Compiled(clean + "# megabake\n"), None, "eager")
    assert inductor_vendor_calls(clean) == []


def test_gate_compares_outputs_and_written_state():
    class Clean:
        source_code = "triton_poi_fused_0.run()\n"

    state = torch.zeros(4)

    def step(variant):
        state[1] = {"eager": 1.0, "inductor": 1.1, "megabake": 1.0005}[variant]
        return torch.ones(3) * (1.001 if variant == "megabake" else 1.0)

    graph = _graph(lambda x: x + 1, torch.randn(4))
    report = verify_apples_to_apples(graph, Clean(), object(), None, step=step, state_tensors=(state,))
    assert report["relative_l2_vs_eager"]["megabake"] < 0.01
    assert report["state_relative_l2"] < 0.01
    assert torch.equal(state, torch.zeros(4))  # restored after every step

    def far(variant):
        return torch.ones(3) * (2.0 if variant == "megabake" else 1.0)

    with pytest.raises(ApplesToApplesError, match="megabake is"):
        verify_apples_to_apples(graph, Clean(), object(), None, step=far)

    def stray_write(variant):
        state[2] = 5.0 if variant == "megabake" else 1.0
        return torch.ones(3)

    with pytest.raises(ApplesToApplesError, match="written state"):
        verify_apples_to_apples(graph, Clean(), object(), None, step=stray_write, state_tensors=(state,))


def test_post_grad_digest_is_stable_and_copies_are_independent():
    graph = _graph(lambda x: torch.relu(x) * 2, torch.randn(4))
    copied = copy_post_grad(graph)
    assert post_grad_sha256(copied) == post_grad_sha256(graph)
    node = next(n for n in copied.graph.nodes if n.op == "call_function")
    with copied.graph.inserting_after(node):
        extra = copied.graph.call_function(torch.ops.aten.neg.default, (node,))
    node.replace_all_uses_with(extra, delete_user_cb=lambda user: user is not extra)
    copied.recompile()
    assert post_grad_sha256(copied) != post_grad_sha256(graph)
    assert sum(1 for n in graph.graph.nodes if n.op == "call_function") == 2


def test_gate_rejects_unexpected_eager_ops_and_allows_flex_block_sort():
    class Compiled:
        def __init__(self, source):
            self.source_code = source

    graph = _graph(lambda x: x + 1, torch.randn(4))
    nonzero = "buf3 = torch.ops.aten.nonzero.default(buf2)\n"
    with pytest.raises(ApplesToApplesError, match="aten.nonzero"):
        verify_apples_to_apples(graph, Compiled(nonzero), None, "eager")
    sort = "buf4 = torch.ops.aten.sort.default(buf1)\ntriton_tem_fused_0.run()\n"
    report = verify_apples_to_apples(graph, Compiled(sort), None, "flex_attention")
    assert report["inductor_block_mask_ops"] == ["aten.sort"]
    assert report["inductor_fallback_ops"] == 1
    with pytest.raises(ApplesToApplesError, match="aten.sort"):
        verify_apples_to_apples(graph, Compiled(sort), None, "sdpa")


def test_argmax_near_ties_accepts_rounding_flips_only():
    from megabake.benchmark_harness import argmax_near_ties

    torch.manual_seed(0)
    fp32 = torch.randn(8, 1, 64)
    fp32[:, :, 3] = 10.0
    fp32[:, :, 5] = 10.0 - 0.1  # row-wise runner-up 0.1 below the top
    bf16 = fp32 + 0.05 * torch.randn_like(fp32)  # RMS noise ~0.05: limit ~0.2
    reference = fp32.argmax(-1)
    assert argmax_near_ties(reference, reference, bf16, fp32)["rows"] == 0
    # One row picks the runner-up: within 4x the noise of the FP32 top.
    flipped = reference.clone()
    flipped[2] = 5
    report = argmax_near_ties(flipped, reference, bf16, fp32)
    assert report["rows"] == 1 and report["detail"][0]["row"] == 2
    # A token far below the top is a real error.
    wrong = reference.clone()
    wrong[2] = 7
    with pytest.raises(ApplesToApplesError, match="beyond a near-tie"):
        argmax_near_ties(wrong, reference, bf16, fp32)
    # Near-ties on more than a quarter of the rows are not rounding.
    many = reference.clone()
    many[:3] = 5
    with pytest.raises(ApplesToApplesError, match="at most 2"):
        argmax_near_ties(many, reference, bf16, fp32)
    # Rows where the BF16 reference flipped and MegaBake kept FP32's argmax
    # do not count against the cap.
    drifted = reference.clone()
    drifted[:3] = 5
    report = argmax_near_ties(reference, drifted, bf16, fp32)
    assert report["rows"] == 3 and all(e["fp32_gap"] == 0.0 for e in report["detail"])
