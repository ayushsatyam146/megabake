"""Unit tests for pure-legality Hopper candidate generation, top_k_joins,
frontend max-autotune forwarding, and Hopper autotuner disk caching."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from megabake.bodies import SelectionPolicy, TargetFacts
from megabake.bodies.cuda.contraction import (
    warp_row_max_legal_rows,
    warp_row_max_shared_bytes,
    warp_row_wave_candidates,
)
from megabake.bodies.cuda.sm90.autotune import (
    IntervalClassSpec,
    _representative_candidates,
    implementation_digest,
    load_cache,
    save_cache,
)
from megabake.bodies.cuda.sm90.flash_decode import (
    enumerate_flash_decode_choices,
    flash_decode_interval_seconds,
    split_decode_plan,
)
from megabake.bodies.cuda.sm90.gemm import (
    FlashDecodeChoice,
    HopperLaunchOptions,
    QuackShapeChoice,
    WarpRowChoice,
    legal_quack_choices,
    quack_interval_seconds,
)
from megabake.bodies.cuda.device import load_spec
from megabake.frontend import _validate_options
from megabake.bodies.cuda.search import Candidate, ShapeClass, top_k_joins

H200_60 = load_spec("h200-mig-3g71gb")
H100_132 = load_spec("h100")


def _target(sms: int) -> TargetFacts:
    return TargetFacts("sm90a", 32, 1024, 232_448, 255, sms, True, True)


def test_top_k_joins_preserves_register_smem_pareto_tradeoffs():
    attn = ShapeClass(
        "attn",
        16,
        (
            Candidate("fast_hi_reg", 40e-6, {"smem": 180_000, "regs": 239}),
            Candidate("slower_lo_reg", 42e-6, {"smem": 160_000, "regs": 192}),
            Candidate("dominated", 50e-6, {"smem": 180_000, "regs": 239}),
        ),
    )
    gemm = ShapeClass(
        "gemm",
        16,
        (
            Candidate("stream_k", 12e-6, {"smem": 160_000, "regs": 168}),
        ),
    )
    joins = top_k_joins((attn, gemm), capacity={"smem": 232_448, "regs": 255}, k=3, margin=0.0)
    assert len(joins) == 2
    assert joins[0].choices["attn"] == "fast_hi_reg"
    assert joins[0].reservations["regs"] == 239
    assert joins[1].choices["attn"] == "slower_lo_reg"
    assert joins[1].reservations["regs"] == 192
    # Capacity constraint filters out the high-register choice.
    capped = top_k_joins((attn, gemm), capacity={"smem": 232_448, "regs": 216}, k=3, margin=0.0)
    assert len(capped) == 1
    assert capped[0].choices["attn"] == "slower_lo_reg"


def test_legal_quack_choices_has_no_magic_cutoffs_on_60sm():
    # o_proj (32, 32) residual-aliased: previously blocked by k_tiles>=64 and bw_ratio<0.78!
    o_choices = legal_quack_choices(32, 32, 60, paired=False, residual_add=True)
    assert any(c.mode == "stream_k" and c.splits == 3 for c in o_choices)
    assert any(c.mode == "unsplit" and not c.strided_ctas for c in o_choices)
    # Strided CTAs are offered when out_tiles * 2 < workers (e.g. 24 tiles on 60 SMs).
    s_choices = legal_quack_choices(24, 32, 60, paired=False, residual_add=True)
    assert any(c.mode == "unsplit" and c.strided_ctas for c in s_choices)

    # down_proj (32, 128) residual-aliased: previously blocked by bw_ratio=0.814 >= 0.78!
    d_choices = legal_quack_choices(32, 128, 60, paired=False, residual_add=True)
    assert any(c.mode == "stream_k" and c.splits == 3 for c in d_choices)

    # paired gate_up (128, 32) on 60 SMs: tail_rem=8 -> t_splits up to 7 (56/60 SMs)!
    gu_choices = legal_quack_choices(128, 32, 60, paired=True, residual_add=False, tiles_n=1)
    ht_splits = sorted(c.splits for c in gu_choices if c.mode == "hybrid_tail")
    assert ht_splits == [2, 3, 4, 5, 6, 7]

    # Same shapes on 132 SMs: still works without model/SM-specific logic.
    d_132 = legal_quack_choices(32, 128, 132, paired=False, residual_add=True)
    assert any(c.mode == "stream_k" and c.splits == 6 for c in d_132)


def test_flash_decode_enumerates_tail_split_kv_and_b1_free_cta_splits():
    lent = 160 * 1024
    # b=32, ctx=1024 on 60 SMs: 256 items, tail_items=16 (26.7% > old 25% cutoff).
    b32_choices = enumerate_flash_decode_choices(
        32, 8, 64, 1123, lent, 60, valid_keys=1024, allow_non_flash=False
    )
    assert any(
        c.use_flash and c.split_mode == 2 and c.q_lo == 3 and c.q_hi == 4 and c.c_lo == 4 and c.c_hi == 12
        for c in b32_choices
    )
    plan_m2 = split_decode_plan(
        32, 8, 1123, 60, flash_choice=FlashDecodeChoice(True, 64, 2, 2, 3, 4, 4, 12)
    )
    assert plan_m2["mode"] == 2
    assert plan_m2["num_tasks"] == 240 + 60
    assert plan_m2["partial_slots"] == 60

    # Analytical model prefers wide-tile grid-filling mode=2 (tile_n=128) over
    # both unsplit mode=0 and narrow-tile mode=2 (tile_n=64) for b=32 ctx=1024 on 60 SMs.
    unsplit = FlashDecodeChoice(True, 128, 2, 0, 1, 1, 0, 0)
    tail_128 = FlashDecodeChoice(True, 128, 2, 2, 3, 4, 4, 12)
    tail_64 = FlashDecodeChoice(True, 64, 2, 2, 3, 4, 4, 12)
    t_unsplit = flash_decode_interval_seconds(unsplit, 32, 32, 8, 64, 1024, H200_60)
    t_tail_128 = flash_decode_interval_seconds(tail_128, 32, 32, 8, 64, 1024, H200_60)
    t_tail_64 = flash_decode_interval_seconds(tail_64, 32, 32, 8, 64, 1024, H200_60)
    assert t_tail_128 < t_unsplit
    assert t_tail_128 < t_tail_64

    # b=1, ctx=1024 on 60 SMs: S=3 and S=4 both enumerated so free-CTA o_proj fits in 1 wave.
    b1_choices = enumerate_flash_decode_choices(
        1, 8, 64, 1123, lent, 60, valid_keys=1024, allow_non_flash=False
    )
    s_values = sorted(c.q_lo for c in b1_choices if c.split_mode == 1)
    assert 3 in s_values and 4 in s_values and 7 in s_values

    # b=32, ctx=16 (valid_keys=16, cap=115): stateful_decode_rows competes with FlashDecode.
    ctx16_choices = enumerate_flash_decode_choices(
        32, 8, 64, 115, lent, 60, valid_keys=16, allow_non_flash=True
    )
    assert any(not c.use_flash for c in ctx16_choices)
    assert any(c.use_flash for c in ctx16_choices)


def test_warp_row_wave_candidates_unlock_one_wave_down_proj():
    target = _target(60)
    max_smem = warp_row_max_shared_bytes(target)
    assert max_smem >= 140 * 1024
    max_r = warp_row_max_legal_rows(1, 8192, max_smem)
    assert max_r >= 5
    down_rs = warp_row_wave_candidates(2048, 1, 8192, 60, max_smem)
    # R=5 gives ceil(2048 / 40) = 52 tiles <= 60 SMs (1.00 wave)!
    assert 5 in down_rs
    assert -(-2048 // (8 * 5)) <= 60


def test_frontend_validates_autotune_option():
    assert _validate_options({})["autotune"] == "auto"
    assert _validate_options({"autotune": True})["autotune"] is True
    assert _validate_options({"autotune": False})["autotune"] is False
    with pytest.raises(ValueError):
        _validate_options({"autotune": "invalid"})


def test_autotune_disk_cache_roundtrip_and_invalidation(tmp_path, monkeypatch):
    monkeypatch.setenv("MEGABAKE_AUTOTUNE_CACHE", str(tmp_path))
    sha = implementation_digest()
    entries = {"sig_a": {"stream_k:3:0": {"interval_us": 16.5, "regs": 128, "smem": 163840, "local_bytes": 0}}}
    save_cache("dev1", sha, entries)
    assert load_cache("dev1", sha) == entries
    # Invalidated on implementation digest mismatch or device mismatch.
    assert load_cache("dev1", sha + "x") == {}
    assert load_cache("dev2", sha) == {}


def test_representative_candidates_include_diverse_regimes():
    target = _target(60)
    # b=32 down_proj
    down_spec = IntervalClassSpec(
        "quack_single",
        (32, 128, False, True, False),
        16,
        (
            ("m_tokens", 32), ("k", 8192), ("n", 2048), ("tile_n", 32),
            ("out_tiles", 32), ("k_tiles", 128), ("tiles_n", 1),
            ("paired", False), ("residual_add", True),
        ),
    )
    reps = _representative_candidates(down_spec, target, H200_60, max_probes=3)
    modes = {c.mode for _, c, _ in reps}
    assert {"unsplit", "stream_k"} <= modes

    # b=1 attention + o_proj at ctx=1024 keeps free_cta option.
    attn_pair = IntervalClassSpec(
        "wr_attn_pair",
        ("attn_consumer", 8, 2048, 2048),
        16,
        (
            ("batch", 1), ("query_heads", 32), ("kv_heads", 8), ("head_dim", 64),
            ("capacity", 1123), ("valid_keys", 1024), ("cons_cols", 2048), ("cons_k", 2048),
        ),
    )
    ap_reps = _representative_candidates(attn_pair, target, H200_60, max_probes=3)
    assert any(wc.counted_mode == "free_cta" for _, (_, wc), _ in ap_reps)

    # Sub-tile active context (ctx=16 < 64) needs 0 probes for both flash_attn and wr_attn_pair.
    short_attn = IntervalClassSpec(
        "flash_attn",
        (32, 32, 8, 64, 115),
        16,
        (
            ("batch", 32), ("query_heads", 32), ("kv_heads", 8), ("head_dim", 64),
            ("capacity", 115), ("valid_keys", 16),
        ),
    )
    short_reps = _representative_candidates(short_attn, target, H200_60, max_probes=3)
    assert len(short_reps) == 1
    assert not short_reps[0][1].use_flash

    # wr_counted_pair concurrent partition shares read_bandwidth(workers) proportionally.
    cp_spec = IntervalClassSpec(
        "wr_counted_pair",
        ("counted_pair", 8192, 2048, 2048, 8192),
        16,
        (
            ("prod_cols", 8192), ("prod_k", 2048),
            ("cons_cols", 2048), ("cons_k", 8192),
            ("paired", True),
        ),
    )
    cp_reps = _representative_candidates(cp_spec, target, H200_60, max_probes=3)
    assert len(cp_reps) == 2
    p_bytes = 2.0 * 8192 * 2048 * 2.0
    c_bytes = 2048 * 8192 * 2.0
    floor_s = (p_bytes + c_bytes) / H200_60.read_bandwidth(60)
    assert all(est_s >= floor_s for _, _, est_s in cp_reps)


def _trace_stateful_block(batch: int, capacity: int, position: int):
    import torch
    from tests.fixtures import StatefulTransformerBlock
    from megabake import make_backend
    from megabake.compiler import _infer_kv_valid_length
    from megabake.graph import import_fx
    from megabake.lowering import canonicalize_semantics
    from megabake.regions import form_regions

    hidden, heads, kv_heads, inter = 256, 4, 2, 512
    head_dim = hidden // heads
    model = StatefulTransformerBlock(
        hidden_size=hidden,
        heads=heads,
        key_value_heads=kv_heads,
        intermediate_size=inter,
        device="cpu",
        dtype=torch.bfloat16,
    ).eval()

    class _OnlyHidden(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, *args):
            return self.inner(*args)[0]

    wrapped = _OnlyHidden(model).eval()
    inputs = (
        torch.randn(batch, 1, hidden, device="cpu", dtype=torch.bfloat16),
        torch.randn(batch, 1, hidden, device="cpu", dtype=torch.bfloat16),
        torch.randn(batch, 1, heads, head_dim, device="cpu", dtype=torch.bfloat16),
        torch.randn(batch, 1, heads, head_dim, device="cpu", dtype=torch.bfloat16),
        torch.randn(batch, 1, kv_heads, head_dim, device="cpu", dtype=torch.bfloat16),
        torch.randn(batch, 1, kv_heads, head_dim, device="cpu", dtype=torch.bfloat16),
        torch.randn(batch, kv_heads, capacity, head_dim, device="cpu", dtype=torch.bfloat16),
        torch.randn(batch, kv_heads, capacity, head_dim, device="cpu", dtype=torch.bfloat16),
        torch.tensor([position], device="cpu", dtype=torch.int64),
    )
    torch._dynamo.reset()
    backend = make_backend(mode="decode", compile_kernel=False, cache=False, scheduler="phase", autotune=False)
    compiled = torch.compile(wrapped, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        compiled(*inputs)
    prepared = backend.megabake_last_prepared
    graph = form_regions(canonicalize_semantics(import_fx(prepared.graph, prepared.context)))
    kv_bucket = _infer_kv_valid_length(graph, prepared.example_inputs)
    return graph, kv_bucket


def test_infer_kv_valid_length_and_post_fusion_extraction_b1_and_b32(monkeypatch):
    from megabake.bodies.cuda.sm90.autotune import extract_interval_classes
    from megabake.bodies.cuda.sm90.gemm import HopperLaunchOptions

    monkeypatch.setenv("MEGABAKE_QUACK_GEMM", "1")
    monkeypatch.setenv("MEGABAKE_FLASH_DECODE", "1")

    # 1) B=1 warp-row post-fusion extraction (ctx=1024 inside cap=1123).
    g1, kv1 = _trace_stateful_block(batch=1, capacity=1123, position=1023)
    assert kv1 == 1024
    t60 = _target(60)
    opts_b1 = HopperLaunchOptions(swap_ab=True, swap_ab_rows=16)
    pol_b1 = SelectionPolicy(
        mode="decode",
        table_launch=True,
        target_options=opts_b1,
        device=H200_60,
        kv_valid_length=kv1,
    )
    specs_b1 = extract_interval_classes(g1, t60, pol_b1, 16, kv_valid_length=kv1)
    kinds_b1 = {s.kind for s in specs_b1}
    assert "wr_sibling_group" in kinds_b1
    assert "wr_attn_pair" in kinds_b1
    assert "wr_counted_pair" in kinds_b1

    # 2) B=32 Quack + Flash post-fusion extraction (ctx=16 -> 16, ctx=1024 -> 1024).
    g32_short, kv32_short = _trace_stateful_block(batch=32, capacity=128, position=15)
    assert kv32_short == 16

    g32, kv32 = _trace_stateful_block(batch=32, capacity=1123, position=1023)
    assert kv32 == 1024
    # workers=6 makes gate_up (8 tiles) > 6 and o_proj/down_proj (4 tiles) < 6.
    t6 = _target(6)
    opts_b32 = HopperLaunchOptions(swap_ab=True, swap_ab_rows=32)
    pol_b32 = SelectionPolicy(
        mode="decode",
        table_launch=True,
        target_options=opts_b32,
        device=H200_60,
        kv_valid_length=kv32,
    )
    specs_b32 = extract_interval_classes(g32, t6, pol_b32, 32, kv_valid_length=kv32)
    kinds_b32 = {s.kind for s in specs_b32}
    assert "quack_single" in kinds_b32
    assert "quack_paired" in kinds_b32
    assert "flash_attn" in kinds_b32
    # [Q, K, V] sibling group (q=4, k=2, v=2) must NOT appear as quack_single;
    # it is extracted as quack_sibling instead.
    q_single_tiles = {s.param("out_tiles") for s in specs_b32 if s.kind == "quack_single"}
    assert 2 not in q_single_tiles
    assert all(s.param("residual_add") for s in specs_b32 if s.kind == "quack_single")
    assert "quack_sibling" in kinds_b32


def test_mig_and_full_h200_candidate_portability():
    # 60-SM MIG vs 132-SM full H200 with zero SM-hardcoded branches.
    t60 = _target(60)
    t132 = _target(132)
    down_spec = IntervalClassSpec(
        "quack_single",
        (32, 128, False, True, False),
        16,
        (
            ("m_tokens", 32), ("k", 8192), ("n", 2048), ("tile_n", 32),
            ("out_tiles", 32), ("k_tiles", 128), ("tiles_n", 1),
            ("paired", False), ("residual_add", True),
        ),
    )
    sib_spec = IntervalClassSpec(
        "quack_sibling",
        (48, 32, False, False, True),
        16,
        (
            ("m_tokens", 32), ("cols", (2048, 512, 512)), ("k", 2048), ("tile_n", 32),
            ("out_tiles", 48), ("k_tiles", 32), ("tiles_n", 1),
        ),
    )
    flash_spec = IntervalClassSpec(
        "flash_attn",
        (32, 32, 8, 64, 1123),
        16,
        (
            ("batch", 32), ("query_heads", 32), ("kv_heads", 8), ("head_dim", 64),
            ("capacity", 1123), ("valid_keys", 1024),
        ),
    )

    # 60-SM MIG: 32*2 > 60 so split_k isn't legal; sibling 48*2 > 60 so only grouped;
    # flash keeps both mode=2 tail split and diverse mode=0 tile_n.
    assert {c.mode for _, c, _ in _representative_candidates(down_spec, t60, H200_60, max_probes=3)} == {
        "unsplit",
        "stream_k",
    }
    assert [c.mode for _, c, _ in _representative_candidates(sib_spec, t60, H200_60, max_probes=3)] == [
        "grouped"
    ]
    f60 = _representative_candidates(flash_spec, t60, H200_60, max_probes=3)
    assert any(c.split_mode == 2 for _, c, _ in f60)
    assert len({c.tile_n for _, c, _ in f60 if c.split_mode == 0}) >= 2

    # 132-SM H200: down_proj offers all 3 regimes; sibling offers grouped vs split_k=2;
    # flash spreads across distinct tile_n tiers so register pressure is probed.
    assert {c.mode for _, c, _ in _representative_candidates(down_spec, t132, H100_132, max_probes=3)} == {
        "unsplit",
        "split_k",
        "stream_k",
    }
    assert {c.mode for _, c, _ in _representative_candidates(sib_spec, t132, H100_132, max_probes=3)} == {
        "grouped",
        "split_k",
    }
    f132 = _representative_candidates(flash_spec, t132, H100_132, max_probes=3)
    assert len(f132) == 3
    assert len({c.tile_n for _, c, _ in f132}) == 3


def test_quack_wide_tile_m128_and_narrow_tile_n16_candidates():
    t132 = _target(132)
    # Wide plain GEMM (e.g. LM head: 2004 64-row tiles > 132 workers) offers tile_m=128.
    wide_spec = IntervalClassSpec(
        "quack_wide",
        (2004, 32, False, False, False),
        1,
        (
            ("m_tokens", 32), ("k", 2048), ("n", 128256), ("tile_n", 32),
            ("out_tiles", 2004), ("k_tiles", 32), ("tiles_n", 1),
            ("paired", False), ("residual_add", False),
        ),
    )
    wide_reps = _representative_candidates(wide_spec, t132, H100_132, max_probes=4)
    assert [c.tile_m for _, c, _ in wide_reps] == [64, 128]
    # Narrow GEMM with m_tokens=32 offers tile_n=16 candidates alongside tile_n=32 when max_probes >= 4.
    o_spec = IntervalClassSpec(
        "quack_single",
        (32, 32, False, True, False),
        16,
        (
            ("m_tokens", 32), ("k", 2048), ("n", 2048), ("tile_n", 32),
            ("out_tiles", 32), ("k_tiles", 32), ("tiles_n", 1),
            ("paired", False), ("residual_add", True),
        ),
    )
    o_reps = _representative_candidates(o_spec, t132, H100_132, max_probes=4)
    assert len(o_reps) == 4
    assert any(c.tile_n == 16 for _, c, _ in o_reps)


def test_flash_swap_qk_candidates_and_partition_cap_guard():
    from megabake.bodies.cuda.codegen import _partition_source

    t132 = _target(132)
    flash_spec = IntervalClassSpec(
        "flash_attn",
        (32, 32, 8, 64, 1123),
        16,
        (
            ("batch", 32), ("query_heads", 32), ("kv_heads", 8), ("head_dim", 64),
            ("capacity", 1123), ("valid_keys", 1024),
        ),
    )
    f4 = _representative_candidates(flash_spec, t132, H100_132, max_probes=4)
    assert len(f4) == 4
    sq_tns = {c.tile_n for _, c, _ in f4 if c.swap_qk}
    assert {64, 128} <= sq_tns

    # Guard against out-of-cap CTAs entering partitioned phases.
    src = _partition_source(10)
    assert "if _rotated >= _cap:" in src
    assert "_rotated = _units" in src
