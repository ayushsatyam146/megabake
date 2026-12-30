"""``aten.argmax`` compiled into a megakernel matches ``torch.argmax``
exactly: lowest index among equal values, NaN above every number, and a
fused producer evaluated rather than skipped."""

from __future__ import annotations

import pytest
import torch

import megabake

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _compile(model, *inputs):
    torch._dynamo.reset()
    backend = megabake.make_backend(compile_kernel=True, cache=False)
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        result = compiled(*inputs)
    regions = [selected.region_id for selected in backend.megabake_last_compiled.plan.selection.selections]
    return result, regions


class _Last(torch.nn.Module):
    def forward(self, value):
        return value.argmax(dim=-1)


class _FirstKeep(torch.nn.Module):
    def forward(self, value):
        return value.argmax(dim=0, keepdim=True)


class _Negated(torch.nn.Module):
    def forward(self, value):
        return (-value).argmax(dim=-1)


def _assert_exact(model, value):
    result, regions = _compile(model, value)
    expected = model(value)
    assert result.dtype == expected.dtype and result.shape == expected.shape
    assert torch.equal(result, expected), (result, expected)
    return regions


def test_argmax_over_a_vocabulary_row():
    torch.manual_seed(0)
    # Llama-3.2-1B decode logits: one 128,256-entry row.
    _assert_exact(_Last(), torch.randn(1, 1, 128256, device="cuda", dtype=torch.bfloat16))


def test_argmax_keeps_the_lowest_index_of_equal_values():
    torch.manual_seed(1)
    value = torch.randn(3, 50000, device="cuda", dtype=torch.bfloat16)
    value[0, [31, 129, 40000]] = 9.0  # another thread and warp: 31 wins
    value[1, [4097, 49999]] = 9.0
    value[2] = -float("inf")
    value[2, [700, 300]] = -1e30
    _assert_exact(_Last(), value)


def test_argmax_orders_nan_and_signed_zero_as_torch():
    value = torch.full((4, 3000), -1.0, device="cuda")
    value[0, [2500, 1700]] = float("nan")  # the first NaN wins over infinity
    value[0, 3] = float("inf")
    value[1, 5] = -float("nan")
    value[2, 300] = 0.0
    value[2, 200] = -0.0  # equal to +0.0, so the lower index wins
    value[3] = -torch.rand(3000, device="cuda") - 1.0
    _assert_exact(_Last(), value)


def test_argmax_over_a_strided_leading_axis():
    torch.manual_seed(2)
    _assert_exact(_FirstKeep(), torch.randn(777, 6, device="cuda", dtype=torch.float16))


def test_argmax_evaluates_a_fused_producer():
    torch.manual_seed(3)
    regions = _assert_exact(_Negated(), torch.randn(4, 5000, device="cuda", dtype=torch.bfloat16))
    assert any(region.endswith(":prologue") for region in regions), regions


class _ArgmaxBesideGemv(torch.nn.Module):
    """Argmax next to an independent wide GEMV, which fills the table
    launch's grid: each argmax row then splits across spare CTAs."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(8192, 2048, device="cuda", dtype=torch.bfloat16) / 45)

    def forward(self, logits, source):
        return logits.argmax(dim=-1), source @ self.weight.t()


def test_split_argmax_keeps_each_row_apart(monkeypatch):
    """Batched decode logits (4 rows of 128,256), each row reduced by many
    CTAs: every row's partials and arrival counter stay its own, so each row
    gets its own index (row 3, the largest, must not leak into the others)."""
    torch.manual_seed(4)
    logits = torch.randn(4, 1, 128256, device="cuda", dtype=torch.bfloat16)
    for row, (index, peak) in enumerate(((198, 15.0), (662, 16.0), (90001, 17.0), (5, 18.0))):
        logits[row, 0, index] = peak
    source = torch.randn(1, 2048, device="cuda", dtype=torch.bfloat16)
    model = _ArgmaxBesideGemv()
    torch._dynamo.reset()
    backend = megabake.make_backend(compile_kernel=True, cache=False, mode="decode")
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        for _ in range(3):
            indices, _ = compiled(logits, source)
            assert indices.flatten().tolist() == [198, 662, 90001, 5]
    generated = backend.megabake_last_compiled.generated
    assert generated.launch.launch_policy == "megabake_cooperative_table"
    assert "split_arrive_is_last(" in generated.source  # the split body ran


class _LinearArgmax(torch.nn.Module):
    """Single-row vocabulary projection followed directly by argmax(dim=-1),
    exercising fused warp-row Contraction -> Argmax epilogue lowering."""

    def __init__(self, hidden: int = 2048, vocab: int = 16384):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(vocab, hidden, device="cuda", dtype=torch.bfloat16) / (hidden**0.5)
        )

    def forward(self, x):
        return (x @ self.weight.t()).argmax(dim=-1)


def test_argmax_folds_into_warp_row_contraction():
    """Single-row decode lm_head -> argmax folds into the warp-row contraction
    body, writing only the final Int64 index with exact BF16 tie-breaking."""
    torch.manual_seed(5)
    model = _LinearArgmax(hidden=2048, vocab=16384).eval()
    # Force an exact tie at two rows across different CTAs so lowest-index
    # ordering is exercised end-to-end.
    with torch.no_grad():
        model.weight[7123].copy_(model.weight[19])
        model.weight[19].mul_(20.0)
        model.weight[7123].mul_(20.0)
    x = torch.randn(1, 2048, device="cuda", dtype=torch.bfloat16)
    torch._dynamo.reset()
    backend = megabake.make_backend(
        compile_kernel=True, cache=False, mode="decode"
    )
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        expected = model(x)
        for _ in range(3):
            actual = compiled(x)
            assert actual.dtype == torch.int64 and actual.shape == expected.shape
            assert torch.equal(actual, expected), (actual, expected)
    from megabake.backends.cuda.runtime.metadata import cuda_metadata

    generated = backend.megabake_last_compiled.generated
    assert generated.launch.launch_policy == "megabake_cooperative_table"
    # The standalone argmax phase is folded into the contraction epilogue.
    assert "phase_floats" in generated.source
    assert "split_arrive_is_last(" in generated.source
    assert sum(1 for row in cuda_metadata(generated.launch).phase_table if row[1] != 0) == 0

