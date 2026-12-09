"""Planner and layout rules of the decode speed-of-light work: quack's split
planning, the worker scratch laid over quack's storage, and the priced fold
limits."""

from __future__ import annotations

from dataclasses import replace

from megabake.bodies.cuda.sm90 import quack_table
from megabake.bodies.cuda.sm90.gemm import plan_splits
from megabake.device import load_spec
from megabake.plan import _combined_shared_bytes
from megabake.schedule import _fold_round_limits

from tests.unit.test_search import TREE, _program

H200_SHARED = 232448


def test_quack_splits_each_class_on_its_own_margin(monkeypatch):
    # quack has no producer ring at stake: a splittable class (576 features,
    # 128 K tiles) splits even beside a class too wide to split, whose
    # unsplit time would otherwise dilute a launch-wide comparison.
    monkeypatch.setenv("MEGABAKE_QUACK_GEMM", "1")
    slow_leaves = replace(load_spec("mi300x"), bodies=TREE.bodies, sync=TREE.sync)
    programs = [_program(1, 576, 8192)] * 30 + [_program(1, 131072, 2048)] * 4
    splits = dict(plan_splits(programs, 16, slow_leaves))
    assert splits[(9, 128)] > 1
    assert (2048, 32) not in splits


def test_worker_scratch_lies_over_the_quack_storage_tail():
    # Small worker scratch: quack keeps its whole stage capacity and decode
    # attention the bytes in front of the worker scratch.
    capacity, storage, offset = quack_table.shared_layout(H200_SHARED, 20_000)
    assert capacity == quack_table.MAX_CAPACITY
    assert offset % 1024 == 0 and storage - offset >= 20_000
    assert offset >= capacity - 1024
    assert quack_table.shared_bytes(storage) + 1024 <= H200_SHARED
    # Wide warp-row bodies: the worker scratch overlaps quack's stages.
    capacity, storage, offset = quack_table.shared_layout(H200_SHARED, 112 * 1024)
    assert capacity == quack_table.MAX_CAPACITY
    assert offset < capacity and storage - offset >= 112 * 1024
    assert quack_table.shared_bytes(storage) + 1024 <= H200_SHARED


def test_overlapping_pools_take_the_larger_not_the_sum():
    assert _combined_shared_bytes(150_000, 60_000, True) == 150_000
    assert _combined_shared_bytes(150_000, 60_000, False) == 210_000


def test_fold_limits_are_priced_on_a_device(monkeypatch):
    assert _fold_round_limits(None, None) == (2, 6)
    # An H100/H200 barrier, skew and body start (~1.2 us) buy about one
    # 1 us round: no more than the default limits.
    assert _fold_round_limits(load_spec("h100"), 132) == (2, 6)
    # A device with slow barriers folds more, up to four rounds a phase.
    slow = replace(load_spec("h100"), sync=replace(load_spec("h100").sync, interval_skew_s=3.0e-6))
    assert _fold_round_limits(slow, 132) == (4, 8)
    monkeypatch.setenv("MEGABAKE_FOLD_PRICED", "0")
    assert _fold_round_limits(slow, 132) == (2, 6)


def test_unified_counted_env_switch(monkeypatch):
    from megabake.schedule import counted_gemm_enabled, counted_gemv_enabled

    monkeypatch.delenv("MEGABAKE_COUNTED_GEMM", raising=False)
    monkeypatch.delenv("MEGABAKE_COUNTED_GEMV", raising=False)
    monkeypatch.setenv("MEGABAKE_COUNTED", "0")
    assert not counted_gemm_enabled() and not counted_gemv_enabled()
    monkeypatch.setenv("MEGABAKE_COUNTED_GEMM", "1")
    assert counted_gemm_enabled() and not counted_gemv_enabled()
    monkeypatch.setenv("MEGABAKE_COUNTED", "1")
    monkeypatch.setenv("MEGABAKE_COUNTED_GEMV", "0")
    assert counted_gemm_enabled() and not counted_gemv_enabled()


def test_device_tree_drives_split_and_stream_k_across_sm_counts():
    from megabake.bodies.cuda.sm90.flash_attention import flash_decode_split_plan
    from megabake.costmodel import Interval, gemm_work, interval_time, stream_k_work

    h100 = load_spec("h100")
    mig = load_spec("h200-mig-3g71gb")
    assert h100.workers == 132 and mig.workers == 60

    split_h100 = flash_decode_split_plan(
        batch=8, query_heads=32, kv_heads=8, capacity=2048, head_dim=64, workers=h100.workers, tree=h100
    )
    split_mig = flash_decode_split_plan(
        batch=8, query_heads=32, kv_heads=8, capacity=2048, head_dim=64, workers=mig.workers, tree=mig
    )
    assert split_h100 != split_mig and split_h100[0] >= split_mig[0]

    # Stream-K spreads tiles across tree.workers and beats unsplit DP when tiles < workers.
    tile_bytes = 64 * 8192 * 2
    tile_flops = 2.0 * 32 * 64 * 8192
    for tree in (h100, mig):
        dp = gemm_work("dp", tree, tiles=32, tile_bytes=tile_bytes, tile_flops=tile_flops)
        sk = stream_k_work("sk", tree, tiles=32, tile_bytes=tile_bytes, tile_flops=tile_flops)
        assert sk.items == tree.workers and dp.items == 32
        dp_t = interval_time(Interval((dp,), tree.workers, "none"), tree).critical_s
        sk_t = interval_time(Interval((sk,), tree.workers, "none"), tree).critical_s
        assert sk_t < dp_t

    sk_h100 = interval_time(
        Interval((stream_k_work("sk", h100, tiles=32, tile_bytes=tile_bytes, tile_flops=tile_flops),), h100.workers, "none"),
        h100,
    ).critical_s
    sk_mig = interval_time(
        Interval((stream_k_work("sk", mig, tiles=32, tile_bytes=tile_bytes, tile_flops=tile_flops),), mig.workers, "none"),
        mig,
    ).critical_s
    assert sk_h100 < sk_mig
