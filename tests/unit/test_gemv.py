"""The batch-1 decode GEMV body (bodies/cuda/sm90/gemv.py): which GEMMs it
takes, how it tiles them, and what source it emits. CPU only."""

from __future__ import annotations

import ast
from types import SimpleNamespace

import pytest

from megabake.bodies.cuda.sm90.gemv import GemvBodyProvider, emit_gemv_body, gemv_config, gemv_rejection, gemv_rows
from megabake.bodies.interface import SelectionPolicy, TargetFacts
from megabake.ir import Accumulator, Cast, IndexedLoad, IterationDomain, TensorProgram, TensorStore


def _target(sms: int = 132) -> TargetFacts:
    return TargetFacts("sm90a", 32, 1024, 232_448, 255, sms, True, True)


def _policy(mode: str = "decode") -> SelectionPolicy:
    return SelectionPolicy(mode=mode, table_launch=True)


def _program(rows: int, columns: int, k: int, dtype: str = "torch.bfloat16") -> TensorProgram:
    return TensorProgram(
        family="contraction", source_target="mm", decomposition="",
        iteration_domains=(IterationDomain("o0", rows), IterationDomain("o1", columns), IterationDomain("r0", k)),
        reduction_axes=("r0",),
        loads=(
            IndexedLoad("load:0", "a", ("o0", "r0"), (k, 1), dtype, (rows, k)),
            IndexedLoad("load:1", "b", ("r0", "o1"), (1, k), dtype, (k, columns)),
        ),
        init=None, combine=None,
        post=Cast(Accumulator("torch.float32"), "torch.bfloat16", "round_nearest_even"),
        accumulator_dtype="torch.float32",
        store=TensorStore("c", (rows, columns), "torch.bfloat16", (columns, 1), True),
        predicates=(),
    )


def _region(program: TensorProgram):
    return SimpleNamespace(id="region:mm", source_op_ids=("op:mm",), tensor_programs=(program,))


def test_gemv_takes_narrow_one_row_decode_gemms():
    # Llama-3.2-1B's q, k/v, o and down projections on a 132-SM H200.
    for columns, k in ((2048, 2048), (512, 2048), (2048, 8192)):
        assert gemv_rejection(_program(1, columns, k), _target(), _policy()) is None


def test_gemv_leaves_wide_prefill_and_non_bf16_gemms_alone():
    assert "fill half the SMs" in gemv_rejection(_program(1, 128256, 2048), _target(), _policy())
    # Beam DFlash2's 5,120-wide projections: 80 of 132 SMs already busy.
    assert "fill half the SMs" in gemv_rejection(_program(1, 5120, 5120), _target(), _policy())
    assert "decode" in gemv_rejection(_program(1, 2048, 2048), _target(), _policy("prefill"))
    assert "one output row" in gemv_rejection(_program(16, 2048, 2048), _target(), _policy())
    assert "BF16" in gemv_rejection(_program(1, 2048, 2048, "torch.float16"), _target(), _policy())
    assert "multiple of 8" in gemv_rejection(_program(1, 2048, 2044), _target(), _policy())


def test_gemv_tiles_one_round_over_the_sms():
    assert gemv_rows(2048, 132) == 16
    assert gemv_rows(512, 132) == 8  # the minimum
    assert gemv_rows(2048, 60) == 24  # the maximum
    assert all(gemv_rows(columns, 132) % 4 == 0 for columns in (576, 896, 1536, 2048))


def test_gemv_is_on_unless_turned_off(monkeypatch):
    region = _region(_program(1, 2048, 2048))
    monkeypatch.setenv("MEGABAKE_GEMV", "0")
    assert not GemvBodyProvider().get_candidates(region, _target(), _policy()).configurations
    monkeypatch.delenv("MEGABAKE_GEMV")
    (config,) = GemvBodyProvider().get_candidates(region, _target(), _policy()).configurations
    assert config.provider == "gemv" and config.tiles.cta_shape == (1, 16)


@pytest.mark.parametrize("k", [576, 2048, 8192])
def test_gemv_source_parses_and_covers_every_column(k):
    program = _program(1, 2048, k)
    generated = emit_gemv_body(program, gemv_config(_region(program), program, 132))
    ast.parse(generated.source)
    assert generated.tile_count * 16 >= 2048 > (generated.tile_count - 1) * 16
    assert generated.scratch_elements == (256 // 32) * 16
    assert "def run(" in generated.source and "warp_reduction_sum" in generated.source


@pytest.mark.parametrize("k", [2048, 8192])
def test_counted_gemv_loads_weights_before_waiting_on_its_blocks(k):
    program = _program(1, 2048, k)
    source = emit_gemv_body(program, gemv_config(_region(program), program, 132), wait_block=64).source
    ast.parse(source)
    assert "counters, wait_mode, wait_base = epilogue" in source
    lines = source.splitlines()
    weights = next(i for i, line in enumerate(lines) if "w_0_0 =" in line)
    wait = next(i for i, line in enumerate(lines) if "if wait_mode == 2:" in line)
    activation = next(i for i, line in enumerate(lines) if "x_0 =" in line)
    assert weights < wait < activation
    assert "wait_base + c_0 * 8 // 64" in source
    # Without a wait block the body is the plain GEMV.
    assert "wait_mode" not in emit_gemv_body(program, gemv_config(_region(program), program, 132)).source


def test_interval_rows_give_each_cta_one_gemv():
    from megabake.bodies.cuda.sm90.gemv import gemv_with_rows, interval_gemv_rows

    # Llama-3.2-1B's q, k and v on 132 SMs: 24 rows makes 86 + 22 + 22 tiles.
    assert interval_gemv_rows([2048, 512, 512], 132) == 24
    assert sum(-(-columns // 24) for columns in (2048, 512, 512)) <= 132
    # o_proj on the 100 CTAs that short-context attention leaves free.
    assert interval_gemv_rows([2048], 100) == 24
    # No row count within bounds fits: the per-phase rows stay.
    assert interval_gemv_rows([2048, 2048], 132) is None
    program = _program(1, 512, 2048)
    config = gemv_with_rows(gemv_config(_region(program), program, 132), 24)
    assert config.name == "gemv_r24" and config.tiles.cta_shape == (1, 24)
    assert config.scratch.size_bytes == (256 // 32) * 24 * 4
    assert emit_gemv_body(program, config).tile_count == 22


def _paired_program(columns: int, k: int) -> TensorProgram:
    """gate.up as one paired contraction: x times W_gate and W_up (loads 1
    and 2), the post multiplying the two accumulators."""
    from megabake.ir import Binary

    program = _program(1, columns, k)
    second = IndexedLoad("load:2", "b2", ("r0", "o1"), (1, k), "torch.bfloat16", (k, columns))
    product = Binary(
        "mul", Accumulator("torch.float32"), Accumulator("torch.float32", index=1), "torch.float32"
    )
    return TensorProgram(
        **{
            **program.__dict__,
            "loads": (*program.loads, second),
            "post": Cast(product, "torch.bfloat16", "round_nearest_even"),
        }
    )


def test_paired_gemv_streams_both_weights_and_reduces_two_accumulators(monkeypatch):
    from megabake.bodies.cuda.sm90.gemv import GEMV_PAIRED_MAX_ROWS, gemv_with_rows

    # Paired GEMVs are opt-in: the ring-fed WGMMA body takes them by default.
    monkeypatch.setenv("MEGABAKE_GEMV_PAIRED", "1")
    program = _paired_program(1536, 576)
    config = gemv_config(_region(program), program, 60)
    rows = config.tiles.cta_shape[1]
    assert "_paired" in config.name and rows <= GEMV_PAIRED_MAX_ROWS
    generated = emit_gemv_body(program, config)
    ast.parse(generated.source)
    assert "w2_base = tensor_bindings[2].iterator" in generated.source
    assert "w1_0_0 =" in generated.source and "accumulator_1 =" in generated.source
    assert generated.scratch_elements == (256 // 32) * rows * 2
    # Interval re-tiling keeps the paired bound.
    assert gemv_with_rows(config, 24).tiles.cta_shape == (1, GEMV_PAIRED_MAX_ROWS)


def test_gemv_producer_publishes_a_counter_per_tile():
    program = _program(1, 2048, 2048)
    config = gemv_config(_region(program), program, 132)
    source = emit_gemv_body(program, config, publish_tile=True).source
    ast.parse(source)
    assert "counters, wait_mode, wait_base = epilogue" in source
    assert "if wait_mode == 1:" in source
    assert 'wait_base + cutlass.Int32(tile), cutlass.Int32(1), op="add"' in source
    assert "wait_mode" not in emit_gemv_body(program, config).source


@pytest.mark.parametrize(("block", "split"), [(64, False), (16, False), (12, True), (20, True)])
def test_counted_gemv_waits_on_every_block_a_vector_reads(block, split):
    # A GEMV producer's 12- or 20-column tiles split some 8-element vectors
    # across two counters; the consumer waits on both.
    program = _program(1, 2048, 2048)
    source = emit_gemv_body(
        program, gemv_config(_region(program), program, 132), wait_block=block
    ).source
    ast.parse(source)
    assert f"wait_base + c_0 * 8 // {block}" in source
    assert (f"wait_base + (c_0 * 8 + 7) // {block}" in source) == split
