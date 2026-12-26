"""Pruning and joining candidates, the split planner, the staging planner,
and the mapping of a planned graph."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from megabake.bodies import SelectionPolicy, TargetFacts
from megabake.bodies.cuda.sm90.gemm import (
    HopperLaunchOptions,
    plan_splits,
    plan_token_tile,
    split_variants,
    swap_ab_rows,
)
from megabake.bodies.cuda.costmodel import Interval, gemm_work, generic_work
from megabake.bodies.cuda.device import Edge, Mechanism, load_spec, tree_for_target
from megabake.frontend import prepare_fx_graph
from megabake.graph import import_fx
from megabake.lowering import canonicalize_semantics
from megabake.plan import SearchBudget, search_plans
from megabake.regions import form_regions
from megabake.bodies.cuda.search import MARGIN, Candidate, ShapeClass, best_of, join, pareto
from megabake.bodies.cuda.staging import MIN_PAGES, plan_staging

TREE = load_spec("h200-mig-3g71gb")
PAGE, PAGE_WEIGHTS = 10240, 8192


def _slow_leaf_tree():
    return replace(
        TREE,
        name="synthetic-wide",
        levels=(
            TREE.levels[0],
            replace(TREE.levels[-1], fanout=304),
        ),
        edges=(
            Edge(
                source=TREE.levels[0].name,
                target=TREE.levels[-1].name,
                read_bytes_per_s={1.0: 30.0e9, 304.0: 5.3e12},
                write_bytes_per_s={1.0: 30.0e9, 304.0: 5.3e12},
                mechanisms={"thread_load": Mechanism(latency_s=0.14e-6, occupies_compute=True)},
            ),
        ),
        provenance={**TREE.provenance, "edges": "assumed"},
    )


def test_pareto_keeps_what_nothing_beats_on_time_and_reservations():
    fast_big = Candidate("fast", 1.0, {"smem": 200})
    slow_small = Candidate("small", 2.0, {"smem": 50})
    dominated = Candidate("worse", 2.5, {"smem": 200})
    assert pareto((fast_big, slow_small, dominated)) == (fast_big, slow_small)


def test_join_respects_a_shared_capacity():
    gemm = ShapeClass("gemm", 10, (Candidate("deep", 4.0, {"smem": 100}), Candidate("deeper", 3.0, {"smem": 180})))
    attention = ShapeClass("attention", 10, (Candidate("rows", 2.0, {"smem": 60}),))
    unlimited = join((gemm, attention))
    assert unlimited.choices == {"gemm": "deeper", "attention": "rows"}
    assert unlimited.time_s == pytest.approx(50.0)
    assert unlimited.reservations == {"smem": 180}
    # The faster GEMM does not fit: the kernel takes the other one.
    limited = join((gemm, attention), {"smem": 150})
    assert limited.choices["gemm"] == "deep"
    assert join((gemm, attention), {"smem": 50}) is None


def test_a_candidate_must_beat_the_default_by_the_margin():
    slightly = ShapeClass("a", 1, (Candidate("default", 1.0), Candidate("other", 1.0 - MARGIN / 2)))
    clearly = ShapeClass("a", 1, (Candidate("default", 1.0), Candidate("other", 1.0 - 2 * MARGIN)))
    assert join((slightly,)).choices == {"a": "default"}
    assert join((clearly,)).choices == {"a": "other"}
    kernels = {"default": join((slightly,)), "other": replace(join((slightly,)), time_s=0.99)}
    assert best_of(kernels) == "default"
    assert best_of({**kernels, "other": replace(kernels["other"], time_s=0.5)}) == "other"


def _program(rows: int, columns: int, k: int):
    """What plan_splits reads of a contraction program."""
    from megabake.ir import IndexedLoad, IterationDomain, TensorProgram, TensorStore

    return TensorProgram(
        family="contraction", source_target="mm", decomposition="",
        iteration_domains=(IterationDomain("o0", rows), IterationDomain("o1", columns), IterationDomain("r0", k)),
        reduction_axes=("r0",),
        loads=(
            IndexedLoad("load:0", "a", ("o0", "r0"), (k, 1), "torch.bfloat16", (rows, k)),
            IndexedLoad("load:1", "b", ("r0", "o1"), (1, k), "torch.bfloat16", (k, columns)),
        ),
        init=None, combine=None, post=None, accumulator_dtype="torch.float32",
        store=TensorStore("c", (rows, columns), "torch.bfloat16", (columns, 1), True),
        predicates=(),
    )


def test_split_planner_keeps_decode_gemms_whole_on_the_slice():
    # SmolLM-135M, Qwen2-0.5B and Llama-1B shapes: measured slower split.
    programs = [_program(1, 576, 576)] * 30 + [_program(1, 896, 896)] * 24 + [_program(1, 2048, 8192)] * 16
    assert plan_splits(programs, 16, TREE) == ()


def test_split_planner_splits_where_few_leaves_leave_the_edge_idle(monkeypatch):
    # The same kernel on a device whose leaves each pull little of the edge,
    # with no producer to lose: the model's split choice applies.
    monkeypatch.setenv("MEGABAKE_PRODUCER_WARP", "0")
    slow_leaves = _slow_leaf_tree()
    splits = dict(plan_splits([_program(1, 576, 8192)] * 30, 16, slow_leaves))
    assert splits[(9, 128)] > 1


def test_split_planner_keeps_the_producer_without_ring_splits(monkeypatch):
    # MEGABAKE_RING_SPLIT=0: a split GEMM takes the producer from every GEMM;
    # its run-ahead is not in the per-interval model, and keeping it measured
    # 12.5% faster on Llama-1B decode at 132 SMs. So decode GEMMs stay whole.
    monkeypatch.setenv("MEGABAKE_RING_SPLIT", "0")
    slow_leaves = _slow_leaf_tree()
    assert plan_splits([_program(1, 576, 8192)] * 30, 16, slow_leaves) == ()


def test_split_planner_splits_ring_gemms_where_the_edge_is_idle():
    # The ring takes split items, so a split keeps the producer and the
    # model's choice applies with it.
    slow_leaves = _slow_leaf_tree()
    assert dict(plan_splits([_program(1, 576, 8192)] * 30, 16, slow_leaves))[(9, 128)] > 1


def test_split_variants_move_one_shape_class_at_a_time():
    # Llama-1B o (32 tiles, 32 K tiles) split 4 ways and down (32, 128) whole:
    # each variant changes one class to another split that fits 132 SMs.
    graph = SimpleNamespace(
        ops={
            "o": SimpleNamespace(tensor_program=_program(64, 2048, 2048)),
            "down": SimpleNamespace(tensor_program=_program(64, 2048, 8192)),
        }
    )
    options = HopperLaunchOptions(swap_ab=True, swap_ab_rows=64, splits=(((32, 32), 4),))
    assert {variant.splits for variant in split_variants(options, graph, 132)} == {
        (),
        (((32, 32), 2),),
        (((32, 32), 4), ((32, 128), 2)),
        (((32, 32), 4), ((32, 128), 4)),
    }


def _layer(tree, tile_bytes: float):
    gemm = lambda name, tiles: gemm_work(  # noqa: E731
        name, tree, tiles=tiles, tile_bytes=tile_bytes, staged=True, paged=True
    )
    idle = generic_work("attention", tree, items=9, rounds=5)
    return [Interval((idle,), 60), Interval((gemm("o", 9),), 60), Interval((gemm("down", 9),), 60)]


def test_staging_sizes_the_ring_from_in_flight_bytes_and_run_ahead():
    free = TREE.leaf.capacity_bytes
    small = plan_staging(_layer(TREE, 16 * 1024), TREE, free_bytes=free, page_bytes=PAGE, staged_bytes_per_page=PAGE_WEIGHTS)
    large = plan_staging(_layer(TREE, 512 * 1024), TREE, free_bytes=free, page_bytes=PAGE, staged_bytes_per_page=PAGE_WEIGHTS)
    in_flight = TREE.read_share(1) * TREE.mechanism().latency_s
    assert small.producer and large.producer
    # Small tiles: what stays in flight, plus one tile of run-ahead.
    assert small.ring_pages * PAGE_WEIGHTS >= in_flight + 16 * 1024
    assert small.ring_pages < large.ring_pages
    # Large tiles: as deep as the leaf's memory allows.
    assert large.ring_pages == free // PAGE // 2 * 2
    assert small.ring_pages % 2 == 0 and small.ring_pages >= MIN_PAGES


def test_staging_needs_room_and_paged_work():
    no_room = plan_staging(_layer(TREE, 512 * 1024), TREE, free_bytes=4 * PAGE, page_bytes=PAGE, staged_bytes_per_page=PAGE_WEIGHTS)
    assert not no_room.producer and "fit" in no_room.reason
    unpaged = [Interval((generic_work("norm", TREE, items=1, rounds=1),), 60)]
    assert not plan_staging(unpaged, TREE, free_bytes=1 << 20, page_bytes=PAGE, staged_bytes_per_page=PAGE_WEIGHTS).producer


def test_a_faster_edge_or_slower_copy_wants_a_deeper_ring():
    from megabake.bodies.cuda.device import with_copy_latency

    base = plan_staging(_layer(TREE, 16 * 1024), TREE, free_bytes=1 << 20, page_bytes=PAGE, staged_bytes_per_page=PAGE_WEIGHTS)
    slow_copy = with_copy_latency(TREE, 2 * TREE.mechanism().latency_s)
    deeper = plan_staging(_layer(slow_copy, 16 * 1024), slow_copy, free_bytes=1 << 20, page_bytes=PAGE, staged_bytes_per_page=PAGE_WEIGHTS)
    assert deeper.ring_pages > base.ring_pages


def _target(sms: int, architecture: str = "sm90a") -> TargetFacts:
    return TargetFacts(architecture, 32, 1024, 232_448, 255, sms, True, architecture == "sm90a")


def _graph(model, *inputs):
    prepared = prepare_fx_graph(torch.export.export(model, inputs).graph_module, inputs)
    return form_regions(canonicalize_semantics(import_fx(prepared.graph, prepared.context)))


@pytest.mark.parametrize("sms", [60, 132])
def test_a_planned_graph_carries_its_mapping_on_any_hopper_tree(sms):
    class Model(torch.nn.Module):
        def forward(self, source, weight):
            return torch.relu(source @ weight.T)

    source = torch.randn(128, 256, dtype=torch.bfloat16)
    weight = torch.randn(512, 256, dtype=torch.bfloat16)
    target = _target(sms)
    tree = tree_for_target(target)
    result = search_plans(
        _graph(Model(), source, weight), target, SelectionPolicy(device=tree), SearchBudget(evaluator=None)
    )
    plans = [candidate.plan for candidate in result.candidates if candidate.plan is not None]
    assert plans
    mapping = plans[0].mapping
    assert mapping.device == tree.name
    assert mapping.staging is not None
    bounds = mapping.estimate.bounds
    assert 0 < bounds.b0 <= bounds.b2 <= bounds.b3 <= mapping.estimate.total_s
    assert mapping.report()["predicted_us"] == pytest.approx(mapping.estimate.total_s * 1e6)
    # Without a tree the plan is as before.
    plain = search_plans(_graph(Model(), source, weight), target, SelectionPolicy(), SearchBudget(evaluator=None))
    assert all(candidate.plan is None or candidate.plan.mapping is None for candidate in plain.candidates)


def test_only_a_calibrated_tree_changes_the_kernel(monkeypatch):
    from megabake.bodies.cuda.sm90.gemm import launch_options

    # The model decides splits only without a producer (see above).
    monkeypatch.setenv("MEGABAKE_PRODUCER_WARP", "0")
    # A shape the slow-leaf device splits (see above), as a launch's graph.
    graph = SimpleNamespace(
        ops={f"op:{index}": SimpleNamespace(tensor_program=_program(1, 576, 8192)) for index in range(30)}
    )
    slow_leaves = _slow_leaf_tree()
    assert not slow_leaves.measured
    # A spec tree's rates are assumptions: the tested default stays.
    assert launch_options(graph, True, slow_leaves).splits == ()
    calibrated = replace(slow_leaves, provenance={**slow_leaves.provenance, "edges": "measured"})
    assert dict(launch_options(graph, True, calibrated).splits)[(9, 128)] > 1
    # No tree: as before the planner existed.
    assert launch_options(graph, True).splits == ()


def test_token_tile_planner_keeps_the_smallest_legal_tile_on_any_hopper():
    programs = (
        [_program(32, 2048, 2048)] * 16
        + [_program(32, 2048, 8192)] * 16
        + [_program(32, 3072, 2048)] * 16
    )
    default = swap_ab_rows([tuple(program.store.shape) for program in programs])
    assert default == 32
    assert plan_token_tile(programs, TREE, default) == default
    assert plan_token_tile(programs, load_spec("h100"), default) == default
