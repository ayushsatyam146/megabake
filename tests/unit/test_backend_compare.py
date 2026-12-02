"""The decode cache-write check of benchmarks/backend_compare.py: what a
compiled backend wrote into the StaticCache and the logits it returned,
against the fp32 reference, with bf16 eager's distance as the noise floor."""

from __future__ import annotations

import torch

from benchmarks.backend_compare import compare_decode

CONTEXT, STEPS, CAPACITY, VOCAB = 4, 3, 10, 256


def _start() -> list[torch.Tensor]:
    """Two cache tensors ([batch, kv_heads, capacity, head_dim]): a filled
    context, empty slots after it."""
    generator = torch.Generator().manual_seed(0)
    tensors = []
    for _ in range(2):
        tensor = torch.zeros(1, 2, CAPACITY, 8)
        tensor[:, :, :CONTEXT] = torch.randn(1, 2, CONTEXT, 8, generator=generator)
        tensors.append(tensor)
    return tensors


def _reference(start) -> dict:
    """A replay that wrote a random row into slots CONTEXT .. CONTEXT + STEPS;
    step ``s``'s top token (index ``s``) leads the runner-up (5 + s) by 0.01."""
    generator = torch.Generator().manual_seed(1)
    cache = [tensor.clone() for tensor in start]
    for tensor in cache:
        tensor[:, :, CONTEXT : CONTEXT + STEPS] = torch.randn(1, 2, STEPS, 8, generator=generator)
    logits = []
    for step in range(STEPS):
        row = torch.randn(1, VOCAB, generator=generator)
        row[0, step], row[0, 5 + step] = 10.0, 9.99
        logits.append(row)
    return {"logits": logits, "cache": cache}


def _noisy(run: dict, scale: float, seed: int) -> dict:
    """``run`` with bf16-like noise on what it wrote and returned."""
    generator = torch.Generator().manual_seed(seed)
    cache = [tensor.clone() for tensor in run["cache"]]
    for tensor in cache:
        written = tensor[:, :, CONTEXT : CONTEXT + STEPS]
        written += scale * torch.randn(written.shape, generator=generator)
    logits = [row + scale * torch.randn(row.shape, generator=generator) for row in run["logits"]]
    return {"logits": logits, "cache": cache}


def _cell():
    start = _start()
    reference = _reference(start)
    eager = _noisy(reference, 0.01, seed=2)  # bf16 eager: the noise floor
    return start, reference, eager


def _copy(run: dict) -> dict:
    return {"logits": [row.clone() for row in run["logits"]], "cache": [tensor.clone() for tensor in run["cache"]]}


def test_a_replay_within_the_noise_passes():
    start, reference, eager = _cell()
    report = compare_decode(reference, eager, _noisy(reference, 0.01, seed=3), start, CONTEXT)
    assert report["passed"], report.get("failures")
    assert report["context_intact"] and report["empty_slots_untouched"] and report["wrong_tokens"] == []


def test_a_skipped_cache_write_fails():
    start, reference, eager = _cell()
    compiled = _copy(reference)
    compiled["cache"][1][:, :, CONTEXT + 1] = 0  # the second step never wrote tensor 1
    report = compare_decode(reference, eager, compiled, start, CONTEXT)
    assert not report["passed"]
    assert report["max_slot_rel_l2"] >= 0.99
    assert report["worst_slot"] == {"cache_tensor": 1, "slot": CONTEXT + 1}


def test_a_misplaced_write_fails():
    start, reference, eager = _cell()
    compiled = _copy(reference)
    for tensor, expected in zip(compiled["cache"], reference["cache"], strict=True):  # every write one slot late
        tensor[:, :, CONTEXT + 1 : CONTEXT + STEPS + 1] = expected[:, :, CONTEXT : CONTEXT + STEPS]
        tensor[:, :, CONTEXT] = 0
    report = compare_decode(reference, eager, compiled, start, CONTEXT)
    assert not report["passed"] and not report["empty_slots_untouched"]


def test_an_overwritten_context_fails():
    start, reference, eager = _cell()
    compiled = _copy(reference)
    compiled["cache"][0][:, :, 0] += 1e-3
    report = compare_decode(reference, eager, compiled, start, CONTEXT)
    assert not report["passed"] and not report["context_intact"]


def test_logits_beyond_the_noise_fail():
    start, reference, eager = _cell()
    compiled = _copy(reference)
    compiled["logits"][1] = compiled["logits"][1] * 1.5
    report = compare_decode(reference, eager, compiled, start, CONTEXT)
    assert not report["passed"] and "logits" in report["failures"][0]


def test_a_near_tie_token_passes_a_wrong_token_fails():
    start, reference, eager = _cell()
    compiled = _copy(reference)
    compiled["logits"][0][0, 5] = 10.01  # the fp32 runner-up edges ahead: a near-tie
    report = compare_decode(reference, eager, compiled, start, CONTEXT)
    assert report["passed"] and [t["step"] for t in report["near_tie_tokens"]] == [0]
    compiled["logits"][1][0, 200] = 10.5  # a token far below fp32's top
    report = compare_decode(reference, eager, compiled, start, CONTEXT)
    assert not report["passed"] and [t["step"] for t in report["wrong_tokens"]] == [1]
