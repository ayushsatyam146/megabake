"""Hopper decode attention on FlashAttention's CuTe-DSL kernel.

``FlashDecodeBodyProvider`` serves one-token decode over a static KV cache
in the table launch with ``flash_decode.FlashDecodeSm90``: FlashAttention's
Hopper forward (upstream ``flash_attn.cute`` package: WGMMA Q K^T and P V, TMA K/V
stages, online softmax, PackGQA) run inside the megakernel's attention phase.
The body around it is MegaBake's:

1. a pre-pass over the phase's (batch, KV head) items, each CTA taking the
   items FlashAttention's scheduler will give it: the item's query rows (the
   RoPE prologue evaluated, rounded as its producer stores them) go to a
   global BF16 query buffer in phase scratch, and with an absorbed StaticCache
   scatter warp 0 writes the new key and value rows to slot ``write_pos``;
2. a proxy fence and CTA barrier, so the TMA (async proxy) and cp.async reads
   of those rows by the same CTA see them;
3. ``FlashDecodeSm90.phase``: K/V stages in the shared memory the table
   launch lends attention (the producer ring's B slots and epilogue stages),
   Q/O tiles and pipeline barriers in the phase's shared scratch, the output
   stored straight to the attention output.

Numerics are FlashAttention's: FP32 scores and softmax, the unnormalized
``exp(s - max)`` rounded to BF16 as the P V operand, normalization last. It
serves the captured policies in ``FLASH_NUMERICS`` only (SDPA's and
flex_attention's, see there); others (HF eager's BF16 scores) stay on the
``attention`` provider, as do windows, flex mods and bound masks.

MEGABAKE_FLASH_DECODE=0 (read when candidates are listed) turns it off.
"""

from __future__ import annotations

import hashlib
import os
import textwrap
from dataclasses import replace
from math import ceil
from typing import Any

from ....graph import Region
from ....ops.attention import (
    FLEX_NUMERICS,
    SDPA_NUMERICS,
    Attention,
    NumericalPolicy,
    absorbed_kv_scatters,
)
from ...interface import (
    BodyConfig,
    CandidateSet,
    ParticipantContract,
    ProviderRejection,
    ScratchContract,
    SelectionPolicy,
    SyncContract,
    TargetFacts,
)
from ..attention_common import (
    ATTENTION_STAGING_SYMBOL,
    AttentionProviderBase,
    GeneratedAttentionBody,
    UnsupportedAttentionBody,
    _attention_sequence_length,
    _bindings,
    _DecodeScratch,
    _prologue_staging,
    _split_length_preamble,
    _write_position_preamble,
    attention_sync_contract,
    decode_window,
)

FLASH_THREADS = 256
FLASH_BODY_NAME = "attention_flash_decode"
# Head dims FlashDecodeSm90 is built and checked for.
FLASH_HEAD_DIMS = (64, 128)
# K/V tile keys at most (two stages each of K and V must fit the lent memory).
FLASH_MAX_TILE_N = 208
FLASH_MIN_TILE_N = 64


# The captured numerics policies FlashDecodeSm90 may serve. It keeps Q K^T,
# the softmax statistics and the P V accumulator in FP32, and rounds only the
# P V operand, the unnormalized exp(s - max), to BF16; normalization is last.
# - SDPA_NUMERICS: PyTorch's fused SDPA kernels round exactly so.
# - FLEX_NUMERICS: the same FP32 scores, statistics and accumulator; only the
#   P V operand differs. flex's uncompiled reference rounds the normalized
#   probability to BF16, while compiled flex (Inductor's flex_attention and
#   flex_decoding templates: ``tl.dot(p.to(MATMUL_PRECISION), v)`` then
#   ``acc / l_i``) rounds the unnormalized exp(s - max) as FlashAttention does.
#   One BF16 rounding of a value in [0, 1] either way, so the error is the same
#   size; decode is checked against an FP32 truth (backend_compare.py).
# A policy outside this set is refused even where FlashAttention would be at
# least as precise (HF eager's BF16 scores): admitting one means adding it here
# with its reason, not loosening the comparison.
FLASH_NUMERICS: frozenset[NumericalPolicy] = frozenset({SDPA_NUMERICS, FLEX_NUMERICS})


def flash_numerics_rejection(numerics: NumericalPolicy) -> str | None:
    """Why FlashDecodeSm90's rounding cannot stand in for ``numerics``, or None."""
    if numerics in FLASH_NUMERICS:
        return None
    return (
        "FlashAttention decode serves PyTorch SDPA's and flex_attention's numerics only "
        f"(captured: scores {numerics.score_dtype}, statistics {numerics.statistics_dtype}, "
        f"probabilities {numerics.probability_dtype}, accumulator {numerics.accumulator_dtype})"
    )


def flash_decode_enabled() -> bool:
    return os.environ.get("MEGABAKE_FLASH_DECODE", "1") == "1"


def flash_tile_n(lent_bytes: int, head_dim: int) -> int:
    """Keys per K/V stage: the most (a multiple of 16) whose two K and two V
    stages fit ``lent_bytes``; 0 when not even FLASH_MIN_TILE_N do."""
    tile = min(FLASH_MAX_TILE_N, lent_bytes // (4 * head_dim * 2)) // 16 * 16
    forced = int(os.environ.get("MEGABAKE_FLASH_TILE_N", "0"))  # A/B knob
    if forced:
        tile = min(tile, forced)
    return tile if tile >= FLASH_MIN_TILE_N else 0


FLASH_STAGE_COUNTS = (2, 3, 4, 5)


def stage_depth_seconds(tree: Any, num_stages: int) -> float:
    """Extra per-item cost of running a flash-decode pipeline deeper than the
    two-stage default (its K/V stages compete for shared memory and issue)."""
    return max(0, num_stages - 2) * tree.body("flash_decode").get("stage_s", 0.0)


def forced_flash_stages() -> int | None:
    """MEGABAKE_FLASH_STAGES fixes the K/V pipeline depth (an A/B knob)."""
    value = os.environ.get("MEGABAKE_FLASH_STAGES")
    return int(value) if value else None


def flash_decode_knobs(
    lent_bytes: int, spec: dict, workers: int, tree: Any | None = None, *, flash_choice: Any = None
) -> tuple[int, int]:
    """The ``(tile_n, num_stages)`` FlashDecodeSm90 should run.

    Honors explicit ``MEGABAKE_FLASH_TILE_N`` / ``MEGABAKE_FLASH_STAGES`` env
    overrides first, then a declarative ``FlashDecodeChoice`` chosen by the
    compiler planner/autotuner, then the calibrated ``DeviceTree`` model.
    """
    head_dim = int(spec["head_dim"])
    default = flash_tile_n(lent_bytes, head_dim)
    forced_stages = forced_flash_stages()
    if os.environ.get("MEGABAKE_FLASH_TILE_N"):
        return default, forced_stages or 2
    if forced_stages is not None:
        tile = min(FLASH_MAX_TILE_N, lent_bytes // (2 * forced_stages * head_dim * 2)) // 16 * 16
        return (tile if tile >= FLASH_MIN_TILE_N else default), forced_stages
    if flash_choice is not None and flash_choice.use_flash:
        stages = int(flash_choice.num_stages) if flash_choice.num_stages in FLASH_STAGE_COUNTS else 2
        max_for_stages = min(FLASH_MAX_TILE_N, lent_bytes // (2 * stages * head_dim * 2)) // 16 * 16
        if max_for_stages >= FLASH_MIN_TILE_N:
            wanted_tile = int(flash_choice.tile_n) if flash_choice.tile_n else max_for_stages
            tile = min(max_for_stages, wanted_tile) // 16 * 16
            if tile >= FLASH_MIN_TILE_N:
                return tile, stages
    if default < FLASH_MIN_TILE_N or tree is None or workers < 1:
        return default, 2

    batch = int(spec["batch"])
    kv_heads = int(spec["kv_heads"])
    if workers > 0 and batch * kv_heads < workers and default >= 64:
        # Regime 1 Split-KV: small 64-key blocks divide split ranges evenly and
        # keep WGMMA register pressure well below the megakernel's 255-reg ceiling.
        return 64, 2
    query_heads = int(spec["query_heads"])
    keys = int(spec["capacity"])
    rows = batch * kv_heads
    group = max(1, query_heads // kv_heads)
    if rows < 1 or keys < 1:
        return default, 2

    def widest(stages: int) -> int:
        tile = min(FLASH_MAX_TILE_N, lent_bytes // (2 * stages * head_dim * 2)) // 16 * 16
        return tile if tile >= FLASH_MIN_TILE_N else 0

    active = max(1, min(workers, rows))
    waves = ceil(rows / workers)
    share = tree.read_bandwidth(active) / active
    stream = keys * head_dim * 2 * 2 / share
    compute = 4 * group * head_dim * keys / tree.flops_per_s("bfloat16")
    fixed = tree.body("attention_decode").get("item_fixed_s", 0.0)
    latency = tree.mechanism().latency_s
    barrier = tree.barrier_s(workers)

    def seconds(tile: int, stages: int) -> float:
        fill = ceil(keys / tile) * latency
        depth = stage_depth_seconds(tree, stages)
        return waves * (max(stream, compute) + fixed + fill + depth) + barrier

    from ....search import Candidate, ShapeClass, join

    options: list[tuple[int, int]] = [(default, 2)]
    seen = set(options)
    for stages in FLASH_STAGE_COUNTS:
        widest_tile = widest(stages)
        for tile in range(widest_tile, FLASH_MIN_TILE_N - 1, -16):
            option = (tile, stages)
            if option not in seen:
                seen.add(option)
                options.append(option)
    joined = join(
        (
            ShapeClass(
                "flash_decode",
                1,
                tuple(Candidate(option, seconds(*option)) for option in options),
            ),
        )
    )
    return joined.choices["flash_decode"] if joined is not None else (default, 2)


def _flash_rejection(program: Any, attention: Attention, policy: SelectionPolicy) -> str | None:
    """Why FlashDecodeSm90 cannot run this attention region, or None."""
    grouping = attention.grouping
    loads = {load.id: load for load in program.loads}
    # A prologued Q (RoPE, q-norm) reads through its stage's operand; the raw
    # access map is the producer's value, not the BF16 the prologue stores.
    loads.update(
        {load_id: prologue.operand for load_id, prologue in attention.prologues.items()}
    )
    if not policy.table_launch:
        return "FlashAttention decode runs in the table launch only"
    numerics = flash_numerics_rejection(attention.numerics)
    if numerics is not None:
        return numerics
    if program.store.dtype != "torch.bfloat16" or any(
        loads[load_id].dtype != "torch.bfloat16" for load_id in ("attention:q", "attention:k", "attention:v")
    ):
        return "FlashAttention decode is built for BF16"
    if _attention_sequence_length(attention.q) != 1 or "attention:valid_length" not in loads:
        return "FlashAttention decode serves one-token decode over a valid length"
    if attention.mask.kind not in {"none", "stateful_causal"}:
        return "FlashAttention decode masks by the valid length only"
    if decode_window(attention):
        return "FlashAttention decode has no sliding window"
    if attention.score_mod_expr is not None or attention.mask_mod_expr is not None:
        return "FlashAttention decode applies no flex score_mod or mask_mod"
    if attention.outputs != (program.store.value_id,):
        return "FlashAttention decode stores the attention output only"
    if grouping.head_dim not in FLASH_HEAD_DIMS:
        return f"FlashAttention decode is built for head_dim {FLASH_HEAD_DIMS}"
    if 64 % grouping.group_size:
        return "PackGQA needs a KV head's query heads in one 64-row tile"
    if not isinstance(attention.scale, (int, float)):
        return "attention scale must be static"
    kv_length = _attention_sequence_length(loads["attention:k"])
    for load_id in ("attention:k", "attention:v"):
        load = loads[load_id]
        if not _kv_contiguous(load, grouping.kv_heads, kv_length, grouping.head_dim):
            return "FlashAttention decode reads a contiguous (batch, kv_heads, keys, head_dim) cache"
    if not _output_row_major(program, attention):
        return "FlashAttention decode stores (batch, query_heads, head_dim) row-major output"
    scatters = absorbed_kv_scatters(program)
    if scatters:
        if not {"attention:new_k", "attention:new_v"} <= set(scatters):
            return "absorbed K/V scatters lack their new rows"
        k, v = scatters["attention:new_k"], scatters["attention:new_v"]
        if (k.index_load_id, k.index_offset) != (v.index_load_id, v.index_offset):
            return "absorbed K and V scatters write different slots"
    return None


def _kv_contiguous(load: Any, kv_heads: int, kv_length: int | None, head_dim: int) -> bool:
    if kv_length is None or len(load.axes) != 4 or load.axes[2] != "k" or load.strides is None:
        return False
    return tuple(load.strides) == (kv_heads * kv_length * head_dim, kv_length * head_dim, head_dim, 1)


def _output_row_major(program: Any, attention: Attention) -> bool:
    """Whether the output is (batch, query_heads, head_dim) row-major, the
    one query position aside: FlashAttention's (batch, 1, heads, dim) O. The
    store is (batch, heads, 1, dim) or (batch * heads, 1, dim)."""
    grouping = attention.grouping
    shape, strides = tuple(program.store.shape), tuple(program.store.strides or ())
    if len(shape) == 4 and len(strides) == 4:
        return (strides[0], strides[1], strides[3]) == (grouping.query_heads * grouping.head_dim, grouping.head_dim, 1)
    if len(shape) == 3 and len(strides) == 3:
        return (strides[0], strides[2]) == (grouping.head_dim, 1)
    return False


def flash_scratch_bytes(group_size: int, head_dim: int) -> int:
    """Shared scratch of the flash decode body: the pre-pass's query rows,
    new-key row and prologue statistics (``_DecodeScratch`` for eight warps),
    then FlashDecodeSm90's Q and O tiles and pipeline barriers."""
    from .flash_decode import FlashDecodeSm90

    staging = -(-_DecodeScratch(FLASH_THREADS // 32, group_size, head_dim).bytes() // 16) * 16
    flash = FlashDecodeSm90.shared_bytes_for(head_dim, max(FLASH_STAGE_COUNTS))
    return staging + flash


class FlashDecodeBodyProvider(AttentionProviderBase):
    """One-token decode attention on FlashAttention's Hopper kernel."""

    provider_name = "flash_decode"

    staged_rows = True

    def decode_item_extra_s(self, config: BodyConfig, tree: Any) -> float:
        return stage_depth_seconds(tree, forced_flash_stages() or 2)

    def target_supported(self, target: TargetFacts) -> str | None:
        if target.architecture != "sm90a" or not target.supports_wgmma:
            return "provider targets WGMMA-capable sm90a only"
        return None

    def get_candidates(
        self, region: Region, target: TargetFacts, policy: SelectionPolicy
    ) -> CandidateSet:
        def reject(reason: str) -> CandidateSet:
            return CandidateSet((), (ProviderRejection(self.provider_name, reason),))

        if not flash_decode_enabled():
            return reject("MEGABAKE_FLASH_DECODE=0")
        # The attention provider's checks (shapes, cache policy, prologues).
        base = super().get_candidates(region, target, policy)
        if not base.configurations:
            return base
        program = region.tensor_programs[0]
        attention = region.semantics
        reason = _flash_rejection(program, attention, policy)
        if reason is not None:
            return reject(reason)
        loads_by_id = {load.id: load for load in program.loads}
        loads_by_id.update(
            {load_id: prologue.operand for load_id, prologue in attention.prologues.items()}
        )
        kv_length = _attention_sequence_length(loads_by_id["attention:k"])
        grouping = attention.grouping
        min_kv = int(os.environ.get("MEGABAKE_FLASH_MIN_KV", str(FLASH_MIN_TILE_N)))
        forced_flash = os.environ.get("MEGABAKE_FLASH_DECODE") == "1" or bool(
            os.environ.get("MEGABAKE_FLASH_TILE_N")
        )
        chosen = None
        if (
            kv_length is not None
            and not forced_flash
            and getattr(policy, "target_options", None) is not None
            and hasattr(policy.target_options, "flash_choice_for")
        ):
            chosen = policy.target_options.flash_choice_for(
                grouping.batch,
                grouping.query_heads,
                grouping.kv_heads,
                grouping.head_dim,
                kv_length,
            )
        if chosen is not None:
            if not chosen.use_flash:
                return reject("planner selected attention_stateful_decode_rows")
            if kv_length is not None and kv_length < FLASH_MIN_TILE_N:
                return reject(
                    f"short context ({kv_length} < {FLASH_MIN_TILE_N}) uses attention_stateful_decode_rows"
                )
        elif not forced_flash:
            effective_kv = (
                min(kv_length, policy.kv_valid_length)
                if kv_length is not None and policy.kv_valid_length is not None
                else kv_length
            )
            if effective_kv is not None and effective_kv < min_kv:
                return reject(
                    f"short context ({effective_kv} < {min_kv}) uses attention_stateful_decode_rows"
                )
        config = base.configurations[0]
        scratch_bytes = flash_scratch_bytes(grouping.group_size, grouping.head_dim)
        return CandidateSet(
            (
                replace(
                    config,
                    name=FLASH_BODY_NAME,
                    sync=(
                        attention_sync_contract(program, "attention_stateful_decode_rows")
                        if grouping.batch == 1
                        else SyncContract()
                    ),
                    tiles=replace(
                        config.tiles,
                        work_partition="one (batch, KV head) item per CTA, all keys",
                        mma_family="wgmma",
                    ),
                    participants=ParticipantContract(
                        participating_threads=FLASH_THREADS,
                        waiting_threads=0,
                        warp_roles=("FlashAttention MMA warpgroup: WGMMA, online softmax, O store",) * 4
                        + ("FlashAttention producer warpgroup: Q cp.async, K/V TMA",) * 4,
                        registers_per_thread=config.participants.registers_per_thread,
                    ),
                    scratch=ScratchContract(owner="cta", size_bytes=scratch_bytes, alignment_bytes=16),
                    evidence=replace(
                        config.evidence,
                        measured=False,
                        source="FlashAttention CuTe-DSL Hopper forward (flash_attn/cute/flash_fwd_sm90.py)",
                        revision="vllm@12a114c0028b878e9386fc234c53e6109b853d16 vllm_flash_attn/cute",
                        resources={
                            **config.evidence.resources,
                            "threads": FLASH_THREADS,
                            "shared_bytes": scratch_bytes,
                        },
                    ),
                    # Ahead of the attention provider's bodies wherever it applies.
                    selection_priority=-1,
                ),
            ),
            (),
        )

    def widen(self, program: Any, config: BodyConfig, threads: int) -> BodyConfig:
        # Exactly two warpgroups (emit refuses others).
        return config

    def emit(
        self,
        program: Any,
        config: BodyConfig,
        *,
        workers: int | None = None,
        publish_heads: bool = False,
        hoist_descriptors: bool = True,
        flash_choice: Any = None,
    ) -> GeneratedAttentionBody:
        if workers is None:
            raise UnsupportedAttentionBody("the flash decode body runs in the table launch only")
        return emit_flash_decode_body(
            program,
            config,
            workers,
            publish_heads=publish_heads,
            hoist_descriptors=hoist_descriptors,
            flash_choice=flash_choice,
        )


def _reindent(text: str, indent: int) -> str:
    """Generated lines (staging helpers emit at a fixed indent) at ``indent``."""
    return textwrap.indent(textwrap.dedent(text), " " * indent) if text else ""


def _flat_value(prologue: Any, program: Any, name: str, head: str, indent: str) -> tuple[str, str] | None:
    """Lines evaluating an elementwise prologue (RoPE) at operand element
    (b, head, d), and the expression of its value rounded as its producer
    stores it; None for a prologue with a row reduction (its statistic needs
    the whole CTA, _prologue_staging)."""
    from ..attention_common import _PrologueEmitter

    if any(stage.program.reduction_axes for stage in prologue.stages):
        return None
    emitter = _PrologueEmitter(prologue, program, name)
    lines: list[str] = []
    last = len(prologue.stages) - 1
    stage = prologue.stages[last].program
    coordinates = emitter.operand("b", head, "d", lines, indent)
    value = emitter.evaluate(last, stage.combine, coordinates, None, lines, indent, stage.store.dtype)
    return "".join(lines), value


def _extract_rope_bindings(prologue: Any, program: Any, head_dim: int):
    """Match a 1-stage BF16 ``rotate_half`` RoPE prologue and return
    ``(x_idx, cos_idx, sin_idx, x_strides, cos_batch_stride)`` or ``None``."""
    from ....ir import AxisAffine, Binary, Load, Where

    if len(prologue.stages) != 1:
        return None
    stage = prologue.stages[0].program
    if (
        stage.source_target != "rope"
        or stage.reduction_axes
        or head_dim < 16
        or head_dim % 16 != 0
        or stage.store.dtype != "torch.bfloat16"
    ):
        return None
    half = head_dim // 2
    by_id = {ld.id: ld for ld in stage.loads}
    # Walk top-level add(x * cos, where(i < half, -x_hi, x_lo) * sin)
    root = stage.combine
    if not isinstance(root, Binary) or root.operator != "add":
        return None

    def _find_load_ids(expr):
        if isinstance(expr, Load):
            return {expr.load_id}
        if isinstance(expr, Binary):
            return _find_load_ids(expr.lhs) | _find_load_ids(expr.rhs)
        if isinstance(expr, Where):
            return _find_load_ids(expr.condition) | _find_load_ids(expr.true_value) | _find_load_ids(expr.false_value)
        if hasattr(expr, "operand"):
            return _find_load_ids(expr.operand)
        return set()

    def _has_where(expr):
        if isinstance(expr, Where):
            return True
        if isinstance(expr, Binary):
            return _has_where(expr.lhs) or _has_where(expr.rhs)
        if hasattr(expr, "operand"):
            return _has_where(expr.operand)
        return False

    if _has_where(root.lhs) == _has_where(root.rhs):
        return None
    rot_branch, main_branch = (root.lhs, root.rhs) if _has_where(root.lhs) else (root.rhs, root.lhs)
    main_loads = [by_id[i] for i in _find_load_ids(main_branch) if i in by_id]
    rot_loads = [by_id[i] for i in _find_load_ids(rot_branch) if i in by_id]
    if len(main_loads) != 2 or len(rot_loads) < 2:
        return None
    x_candidates = [ld for ld in main_loads if not isinstance(ld.axes[-1], AxisAffine) and ld.source_shape and len(ld.source_shape) == 4]
    rot_affine_values = {ld.value_id for ld in rot_loads if isinstance(ld.axes[-1], AxisAffine) and abs(ld.axes[-1].offset) == half}
    x_matches = [ld for ld in x_candidates if ld.value_id in rot_affine_values]
    if len(x_matches) != 1:
        return None
    x_load = x_matches[0]
    cos_matches = [ld for ld in main_loads if ld.value_id != x_load.value_id]
    sin_matches = [ld for ld in rot_loads if ld.value_id != x_load.value_id]
    if len(cos_matches) != 1 or len(sin_matches) != 1:
        return None
    cos_load, sin_load = cos_matches[0], sin_matches[0]
    if (
        x_load.dtype != "torch.bfloat16"
        or cos_load.dtype != "torch.bfloat16"
        or sin_load.dtype != "torch.bfloat16"
        or not x_load.strides or x_load.strides[-1] != 1
        or not cos_load.strides or cos_load.strides[-1] != 1
        or not sin_load.strides or sin_load.strides[-1] != 1
        or cos_load.source_shape is None or len(cos_load.source_shape) != 4
        or sin_load.source_shape is None or len(sin_load.source_shape) != 4
        or cos_load.source_shape[1:3] != (1, 1)
        or sin_load.source_shape[1:3] != (1, 1)
        or cos_load.source_shape[-1] != head_dim
        or sin_load.source_shape[-1] != head_dim
    ):
        return None
    indices, _ = _bindings(program)
    bindings = {ld.value_id: indices[ld.id] for ld in program.loads if ld.id in indices}
    if any(v not in bindings for v in (x_load.value_id, cos_load.value_id, sin_load.value_id)):
        return None
    dom_axes = tuple(d.axis for d in stage.iteration_domains)
    if len(dom_axes) != 4:
        return None
    b_ax, h_ax, _s_ax, d_ax = dom_axes
    if (
        x_load.source_shape[2] != 1
        or (x_load.axes[0] != b_ax and not (x_load.source_shape[0] == 1 and x_load.axes[0] == 0))
        or (x_load.axes[1] != h_ax and not (x_load.source_shape[1] == 1 and x_load.axes[1] == 0))
        or x_load.axes[3] != d_ax
        or cos_load.axes[-1] != d_ax
        or sin_load.axes[-1] != d_ax
    ):
        return None
    cos_bs = cos_load.strides[0] if cos_load.source_shape[0] > 1 else 0
    sin_bs = sin_load.strides[0] if sin_load.source_shape[0] > 1 else 0
    # Only handle broadcast-across-batch or per-batch cos/sin cleanly
    if cos_bs != sin_bs or (cos_bs != 0 and (cos_load.axes[0] != b_ax or sin_load.axes[0] != b_ax)):
        return None
    return (
        bindings[x_load.value_id],
        bindings[cos_load.value_id],
        bindings[sin_load.value_id],
        tuple(x_load.strides),
        int(cos_bs),
    )


def _try_emit_vectorized_rope_prepass(
    prologues: Any,
    program: Any,
    batch: int,
    query_heads: int,
    kv_heads: int,
    group: int,
    head_dim: int,
    items: int,
    k_index: int,
    v_index: int,
    new_v_index: int | None,
    scatters: Any,
    scalar_prepass: str,
    *,
    num_threads: int = FLASH_THREADS,
    direct_smem: bool = False,
    s_uniform: int = 1,
) -> str:
    """Wrap ``scalar_prepass`` with a 128-bit vectorized BF16 ``rotate_half``
    RoPE fast path when Q (and K if scattered) match standard HF layout.
    When ``direct_smem=True`` (single-item CTA on ``swap_qk``), Q is written
    directly into ``swap_qk``'s SMEM ``sQ`` buffer and new K/V are mirrored
    into SMEM ``sTailK``/``sTailV``, eliminating the GMEM round-trip."""
    if "attention:q" not in prologues:
        return scalar_prepass
    q_info = _extract_rope_bindings(prologues["attention:q"], program, head_dim)
    if q_info is None:
        return scalar_prepass
    k_info = None
    if scatters:
        if "attention:new_k" not in prologues or new_v_index is None:
            return scalar_prepass
        k_info = _extract_rope_bindings(prologues["attention:new_k"], program, head_dim)
        if k_info is None:
            return scalar_prepass
    qx_i, qc_i, qs_i, qx_st, q_cbs = q_info
    # Expect x layout (b, h, 1, D) where axes[1] is head
    half = head_dim // 2
    vecs_per_half = half // 8
    total_tasks = items * s_uniform
    local = f"((cutlass.Int32({total_tasks}) - block + workers - 1) // workers)"
    align_slots = [qx_i, qc_i, qs_i]
    if k_info is not None:
        kx_i, kc_i, ks_i, kx_st, k_cbs = k_info
        align_slots.extend([kx_i, kc_i, ks_i, k_index, v_index, new_v_index])
    align_expr = " | ".join(f"tensor_bindings[{idx}].iterator.toint()" for idx in dict.fromkeys(align_slots))
    q_store_lines = (
        [
            f"            _gq_r = (_vp // {vecs_per_half}) % {group}",
            f"            cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sq_base + (_gq_r * {head_dim} + _d_lo) * 2, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8)).store(_qo_lo.load())",
            f"            cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sq_base + (_gq_r * {head_dim} + _d_hi) * 2, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8)).store(_qo_hi.load())",
        ]
        if direct_smem
        else [
            f"            _qr_off = cutlass.Int64(_b) * {query_heads * head_dim} + cutlass.Int64(_head) * {head_dim}",
            "            cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (query_rows.iterator + _qr_off + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).store(_qo_lo.load())",
            "            cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (query_rows.iterator + _qr_off + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).store(_qo_hi.load())",
        ]
    )
    q_item_expr = (
        f"            _task_q = block + _vp // {group * vecs_per_half} * workers\n"
        f"            _item = _task_q // {s_uniform}"
        if s_uniform > 1
        else f"            _item = block + _vp // {group * vecs_per_half} * workers"
    )
    fast = [
        f"    _rope_misaligned = cute.arch.make_warp_uniform(({align_expr}) & cutlass.Int64(15))",
        "    if _rope_misaligned == cutlass.Int64(0):",
        f"        for _vp in cutlass.range(thread, {local} * {group * vecs_per_half}, {num_threads}, unroll=1):",
        q_item_expr,
        f"            _b = _item // {kv_heads}",
        f"            _head = (_item % {kv_heads}) * {group} + (_vp // {vecs_per_half}) % {group}",
        f"            _d_lo = (_vp % {vecs_per_half}) * 8",
        f"            _d_hi = _d_lo + {half}",
        f"            _qx_off = cutlass.Int64(_b) * {qx_st[0]} + cutlass.Int64(_head) * {qx_st[1]}",
        f"            _qcs_off = cutlass.Int64(_b) * {q_cbs}" if q_cbs else "            _qcs_off = cutlass.Int64(0)",
        f"            _q_lo = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{qx_i}].iterator + _qx_off + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()",
        f"            _q_hi = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{qx_i}].iterator + _qx_off + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()",
        f"            _qc_lo = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{qc_i}].iterator + _qcs_off + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()",
        f"            _qc_hi = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{qc_i}].iterator + _qcs_off + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()",
        f"            _qs_lo = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{qs_i}].iterator + _qcs_off + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()",
        f"            _qs_hi = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{qs_i}].iterator + _qcs_off + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()",
        "            _qo_lo = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)",
        "            _qo_hi = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)",
        "            for _j in cutlass.range_constexpr(8):",
        "                _ql = _q_lo[_j].to(cutlass.Float32)",
        "                _qh = _q_hi[_j].to(cutlass.Float32)",
        "                _qo_lo[_j] = ((_ql * _qc_lo[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32) + ((-_q_hi[_j]).to(cutlass.Float32) * _qs_lo[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)).to(cutlass.BFloat16)",
        "                _qo_hi[_j] = ((_qh * _qc_hi[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32) + (_ql * _qs_hi[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)).to(cutlass.BFloat16)",
        *q_store_lines,
    ]
    if k_info is not None:
        k_load = next(ld for ld in program.loads if ld.id == "attention:k")
        k_st = tuple(k_load.strides)
        v_load = next(ld for ld in program.loads if ld.id == "attention:v")
        v_st = tuple(v_load.strides)
        nv_load = next(ld for ld in program.loads if ld.id == "attention:new_v")
        nv_st = tuple(nv_load.strides)
        if k_st[-1] != 1 or v_st[-1] != 1 or nv_st[-1] != 1:
            return scalar_prepass
        k_loop_lines = [
            f"        for _vp in cutlass.range(thread, {local} * {vecs_per_half}, {num_threads}, unroll=1):",
            *(
                [
                    f"            _task_k = block + _vp // {vecs_per_half} * workers",
                    f"            if (_task_k % {s_uniform}) == 0:",
                    f"                _item = _task_k // {s_uniform}",
                ]
                if s_uniform > 1
                else [f"            _item = block + _vp // {vecs_per_half} * workers"]
            ),
        ]
        k_body_ind = "                " if s_uniform > 1 else "            "
        kv_smem_mirror = (
            [
                f"{k_body_ind}cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sq_base + 2304 + _d_lo * 2, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8)).store(_ko_lo.load())",
                f"{k_body_ind}cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sq_base + 2304 + _d_hi * 2, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8)).store(_ko_hi.load())",
                f"{k_body_ind}cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sq_base + 2560 + _d_lo * 2, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8)).store(_vv_lo)",
                f"{k_body_ind}cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sq_base + 2560 + _d_hi * 2, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8)).store(_vv_hi)",
            ]
            if direct_smem
            else []
        )
        fast.extend([
            *k_loop_lines,
            f"{k_body_ind}_b = _item // {kv_heads}",
            f"{k_body_ind}_kh = _item % {kv_heads}",
            f"{k_body_ind}_d_lo = (_vp % {vecs_per_half}) * 8",
            f"{k_body_ind}_d_hi = _d_lo + {half}",
            f"{k_body_ind}_kx_off = cutlass.Int64(_b) * {kx_st[0]} + cutlass.Int64(_kh) * {kx_st[1]}",
            f"{k_body_ind}_kcs_off = cutlass.Int64(_b) * {k_cbs}" if k_cbs else f"{k_body_ind}_kcs_off = cutlass.Int64(0)",
            f"{k_body_ind}_k_lo = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{kx_i}].iterator + _kx_off + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()",
            f"{k_body_ind}_k_hi = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{kx_i}].iterator + _kx_off + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()",
            f"{k_body_ind}_kc_lo = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{kc_i}].iterator + _kcs_off + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()",
            f"{k_body_ind}_kc_hi = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{kc_i}].iterator + _kcs_off + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()",
            f"{k_body_ind}_ks_lo = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{ks_i}].iterator + _kcs_off + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()",
            f"{k_body_ind}_ks_hi = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{ks_i}].iterator + _kcs_off + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()",
            f"{k_body_ind}_ko_lo = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)",
            f"{k_body_ind}_ko_hi = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)",
            f"{k_body_ind}for _j in cutlass.range_constexpr(8):",
            f"{k_body_ind}    _kl = _k_lo[_j].to(cutlass.Float32)",
            f"{k_body_ind}    _khv = _k_hi[_j].to(cutlass.Float32)",
            f"{k_body_ind}    _ko_lo[_j] = ((_kl * _kc_lo[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32) + ((-_k_hi[_j]).to(cutlass.Float32) * _ks_lo[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)).to(cutlass.BFloat16)",
            f"{k_body_ind}    _ko_hi[_j] = ((_khv * _kc_hi[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32) + (_kl * _ks_hi[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)).to(cutlass.BFloat16)",
            f"{k_body_ind}_kdst = cutlass.Int64(_b) * {k_st[0]} + cutlass.Int64(_kh) * {k_st[1]} + cutlass.Int64(write_pos) * {k_st[2]}",
            f"{k_body_ind}cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{k_index}].iterator + _kdst + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).store(_ko_lo.load())",
            f"{k_body_ind}cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{k_index}].iterator + _kdst + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).store(_ko_hi.load())",
            f"{k_body_ind}_nv_off = cutlass.Int64(_b) * {nv_st[0]} + cutlass.Int64(_kh) * {nv_st[1]}",
            f"{k_body_ind}_vdst = cutlass.Int64(_b) * {v_st[0]} + cutlass.Int64(_kh) * {v_st[1]} + cutlass.Int64(write_pos) * {v_st[2]}",
            f"{k_body_ind}_vv_lo = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{new_v_index}].iterator + _nv_off + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()",
            f"{k_body_ind}_vv_hi = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{new_v_index}].iterator + _nv_off + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()",
            f"{k_body_ind}cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{v_index}].iterator + _vdst + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).store(_vv_lo)",
            f"{k_body_ind}cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{v_index}].iterator + _vdst + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).store(_vv_hi)",
            *kv_smem_mirror,
        ])
    fast.append("    else:")
    fast.append(textwrap.indent(scalar_prepass, "    ").rstrip("\n"))
    return "\n".join(fast) + "\n"


def flash_symbol(spec: dict[str, Any]) -> str:
    digest = hashlib.sha1(repr(sorted(spec.items())).encode()).hexdigest()[:10]
    return f"_flash_decode_{digest}"


def emit_flash_decode_body(
    program: Any,
    config: BodyConfig,
    workers: int,
    *,
    publish_heads: bool = False,
    hoist_descriptors: bool = True,
    flash_choice: Any = None,
) -> GeneratedAttentionBody:
    attention = config.semantic.semantics
    grouping = attention.grouping
    batch, query_heads, kv_heads = grouping.batch, grouping.query_heads, grouping.kv_heads
    group, head_dim = grouping.group_size, grouping.head_dim
    loads, output_index = _bindings(program)
    k_index, v_index = loads["attention:k"], loads["attention:v"]
    kv_length = _attention_sequence_length(next(load for load in program.loads if load.id == "attention:k"))
    threads = config.participants.participating_threads
    if threads != FLASH_THREADS:
        # FlashDecodeSm90 splits the body threads into its producer and MMA
        # warpgroups, and syncs them all (barrier 0, the kernel's CTA sync).
        raise UnsupportedAttentionBody("the flash decode body runs on exactly two warpgroups")
    warps = FLASH_THREADS // 32
    layout = _DecodeScratch(warps, group, head_dim)
    staging_floats = -(-layout.bytes() // 16) * 4
    spec = {
        "batch": batch,
        "query_heads": query_heads,
        "kv_heads": kv_heads,
        "capacity": kv_length,
        "head_dim": head_dim,
        "softmax_scale": float(attention.scale),
    }
    symbol = flash_symbol(spec)

    # Pre-pass: query rows to the global query buffer; new K/V rows to the cache.
    prologues = attention.prologues
    q_index = loads["attention:q"]
    q_load = next(load for load in program.loads if load.id == "attention:q")
    q_bhsd = len(q_load.axes) == 4 and q_load.axes[2] == "s"
    staging = "".join(f"            head_{g} = head_base + {g}\n" for g in range(group))
    targets = []
    for g in range(group):
        if "attention:q" in prologues:
            targets.append(
                (f"query_{g}", prologues["attention:q"], f"head_{g}", str(layout.query_rows + g * head_dim), query_heads)
            )
        else:
            q_elem = (
                f"tensor_bindings[{q_index}][b, head_{g}, 0, d]"
                if q_bhsd
                else f"tensor_bindings[{q_index}][b, 0, head_{g}, d]"
            )
            staging += (
                f"            for d in cutlass.range(thread, {head_dim}, {FLASH_THREADS}):\n"
                f"                scratch[{layout.query_rows + g * head_dim} + d] = {q_elem}.to(cutlass.Float32)\n"
            )
    scatters = absorbed_kv_scatters(program)
    kv_write = None
    write_rows = ""
    new_k_index = new_v_index = None
    if scatters:
        write = scatters["attention:new_k"]
        kv_write = (write.index_load_id, write.index_offset)
        new_k_index = loads.get("attention:new_k", k_index)
        new_v_index = loads.get("attention:new_v", v_index)
        if "attention:new_k" in prologues:
            targets.append(("key", prologues["attention:new_k"], "kv_head", str(layout.key_row), kv_heads))
            written_key = f"scratch[{layout.key_row} + d].to(cutlass.BFloat16)"
        else:
            written_key = f"tensor_bindings[{new_k_index}][b, kv_head, 0, d]"
        write_rows = (
            "            if warp == 0:\n"
            f"                for d in cutlass.range(lane, {head_dim}, 32):\n"
            f"                    tensor_bindings[{k_index}][b, kv_head, write_pos, d] = {written_key}\n"
            f"                    tensor_bindings[{v_index}][b, kv_head, write_pos, d] = "
            f"tensor_bindings[{new_v_index}][b, kv_head, 0, d]\n"
        )
    if targets:
        staging += _prologue_staging(targets, program, batch, head_dim, FLASH_THREADS, warps, layout.values)

    # This CTA's items are block, block + workers, ...: FlashDecodeSm90's
    # scheduler gives it the same ones, so it reads only rows it wrote.
    items = batch * kv_heads
    flat_q = (
        _flat_value(prologues["attention:q"], program, "query", "head", "            ")
        if "attention:q" in prologues
        else ("", f"tensor_bindings[{q_index}][" + ("b, head, 0, d]" if q_bhsd else "b, 0, head, d]"))
    )
    flat_k = None
    if scatters:
        flat_k = (
            _flat_value(prologues["attention:new_k"], program, "key", "kv_head", "            ")
            if "attention:new_k" in prologues
            else ("", f"tensor_bindings[{new_k_index}][b, kv_head, 0, d]")
        )
    if flat_q is not None and (not scatters or flat_k is not None):
        if items <= workers and group * head_dim == FLASH_THREADS:
            prepass = (
                f"    if block < {items}:\n"
                f"        b = block // {kv_heads}\n"
                f"        kv_head = block % {kv_heads}\n"
                f"        head = kv_head * {group} + thread // {head_dim}\n"
                f"        d = thread % {head_dim}\n"
                + _reindent(flat_q[0], 8)
                + f"        query_rows[b, head, d] = ({flat_q[1]}).to(cutlass.BFloat16)\n"
            )
            if scatters:
                prepass += (
                    f"        if thread < {head_dim}:\n"
                    f"            d = thread\n"
                    + _reindent(flat_k[0], 12)
                    + f"            tensor_bindings[{k_index}][b, kv_head, write_pos, d] = ({flat_k[1]}).to(cutlass.BFloat16)\n"
                    f"            tensor_bindings[{v_index}][b, kv_head, write_pos, d] = "
                    f"tensor_bindings[{new_v_index}][b, kv_head, 0, d]\n"
                )
        else:
            # One pass over every (row, dimension) element of the CTA's items,
            # each thread evaluating its element's prologue (RoPE reads the
            # partner dimension itself), then one fence and barrier.
            local = f"((cutlass.Int32({items}) - block + workers - 1) // workers)"
            prepass = (
                f"    for e in cutlass.range(thread, {local} * {group * head_dim}, {FLASH_THREADS}, unroll=1):\n"
                f"        item = block + e // {group * head_dim} * workers\n"
                f"        b = item // {kv_heads}\n"
                f"        head = item % {kv_heads} * {group} + e // {head_dim} % {group}\n"
                f"        d = e % {head_dim}\n"
                + _reindent(flat_q[0], 8)
                + f"        query_rows[b, head, d] = ({flat_q[1]}).to(cutlass.BFloat16)\n"
            )
            if scatters:
                prepass += (
                    f"    for e in cutlass.range(thread, {local} * {head_dim}, {FLASH_THREADS}, unroll=1):\n"
                    f"        item = block + e // {head_dim} * workers\n"
                    f"        b = item // {kv_heads}\n"
                    f"        kv_head = item % {kv_heads}\n"
                    f"        d = e % {head_dim}\n"
                    + _reindent(flat_k[0], 8)
                    + f"        tensor_bindings[{k_index}][b, kv_head, write_pos, d] = ({flat_k[1]}).to(cutlass.BFloat16)\n"
                    f"        tensor_bindings[{v_index}][b, kv_head, write_pos, d] = "
                    f"tensor_bindings[{new_v_index}][b, kv_head, 0, d]\n"
                )
    else:
        # A prologue with a row statistic: each item's rows staged by the
        # whole CTA (_prologue_staging), then stored.
        prepass = (
            f"    for item in cutlass.range(block, {items}, workers, unroll=1):\n"
            f"        b = item // {kv_heads}\n"
            f"        kv_head = item % {kv_heads}\n"
            f"        head_base = kv_head * {group}\n"
            + _reindent(staging, 8)
            + "        cute.arch.sync_threads()\n"
            f"        for e in cutlass.range(thread, {group * head_dim}, {FLASH_THREADS}):\n"
            f"            query_rows[b, head_base + e // {head_dim}, e % {head_dim}] = "
            f"scratch[{layout.query_rows} + e].to(cutlass.BFloat16)\n"
            + _reindent(write_rows, 8)
            + "        cute.arch.sync_threads()\n"
        )
    from .flash_decode import split_decode_plan

    split_info = split_decode_plan(
        batch, kv_heads, kv_length, workers, publish_heads=publish_heads, flash_choice=flash_choice
    )
    use_split = split_info["mode"] > 0
    zero_permit_uniform = split_info["mode"] == 1
    if not zero_permit_uniform and flat_q is not None and (not scatters or flat_k is not None):
        prepass = _try_emit_vectorized_rope_prepass(
            prologues,
            program,
            batch,
            query_heads,
            kv_heads,
            group,
            head_dim,
            items,
            k_index,
            v_index,
            new_v_index,
            scatters,
            prepass,
        )
    num_tasks = split_info["num_tasks"]
    dp_items = split_info["dp_items"]
    num_merges = split_info["num_merges"]
    partial_slots = split_info["partial_slots"]
    s_uniform = split_info["q_lo"]
    split_cfg = (
        dp_items,
        num_tasks,
        split_info["c_lo"],
        split_info["q_lo"],
        split_info["c_hi"],
        split_info["q_hi"],
        partial_slots,
    )
    if zero_permit_uniform and flat_q is not None and (not scatters or flat_k is not None):
        # Each split CTA computes its own Q into its private task slot and only
        # the split whose key range contains write_pos writes (new_k, new_v):
        # zero cross-CTA permits or barriers before TMA.
        if num_tasks <= workers and group * head_dim == FLASH_THREADS:
            prepass = (
                f"    if block < {num_tasks}:\n"
                f"        item = block // {s_uniform}\n"
                f"        split_idx = block % {s_uniform}\n"
                f"        b = item // {kv_heads}\n"
                f"        kv_head = item % {kv_heads}\n"
                f"        g_q_idx = thread // {head_dim}\n"
                f"        head = kv_head * {group} + g_q_idx\n"
                f"        d = thread % {head_dim}\n"
                + _reindent(flat_q[0], 8)
                + f"        query_rows[block, g_q_idx, d] = ({flat_q[1]}).to(cutlass.BFloat16)\n"
            )
            if scatters:
                prepass += (
                    f"        _tn = cutlass.Int32({symbol}.tile_n)\n"
                    f"        _nb = (keys + _tn - cutlass.Int32(1)) // _tn\n"
                    f"        _as = cutlass.min(cutlass.Int32({s_uniform}), cutlass.max(cutlass.Int32(1), _nb))\n"
                    f"        _wkv = cutlass.Int32(0)\n"
                    f"        if split_idx < _as:\n"
                    f"            _bb = _nb // _as\n"
                    f"            _rb = _nb - _bb * _as\n"
                    f"            _nmin = split_idx * _bb + cutlass.min(split_idx, _rb)\n"
                    f"            _nmax = _nmin + _bb + (cutlass.Int32(1) if split_idx < _rb else cutlass.Int32(0))\n"
                    f"            if write_pos >= _nmin * _tn and write_pos < _nmax * _tn:\n"
                    f"                _wkv = cutlass.Int32(1)\n"
                    f"        if split_idx == cutlass.Int32(0) and (write_pos < cutlass.Int32(0) or write_pos >= _nb * _tn):\n"
                    f"            _wkv = cutlass.Int32(1)\n"
                    f"        if _wkv != cutlass.Int32(0) and thread < {head_dim}:\n"
                    f"            d = thread\n"
                    + _reindent(flat_k[0], 12)
                    + f"            tensor_bindings[{k_index}][b, kv_head, write_pos, d] = ({flat_k[1]}).to(cutlass.BFloat16)\n"
                    f"            tensor_bindings[{v_index}][b, kv_head, write_pos, d] = "
                    f"tensor_bindings[{new_v_index}][b, kv_head, 0, d]\n"
                    f"        if _wkv != cutlass.Int32(0):\n"
                    f'            cute.arch.fence_proxy("async.global")\n'
                )
        else:
            prepass = (
                f"    for _task in cutlass.range(block, {num_tasks}, workers, unroll=1):\n"
                f"        item = _task // {s_uniform}\n"
                f"        split_idx = _task % {s_uniform}\n"
                f"        b = item // {kv_heads}\n"
                f"        kv_head = item % {kv_heads}\n"
                f"        for e in cutlass.range(thread, {group * head_dim}, {FLASH_THREADS}, unroll=1):\n"
                f"            g_q_idx = e // {head_dim}\n"
                f"            head = kv_head * {group} + g_q_idx\n"
                f"            d = e % {head_dim}\n"
                + _reindent(flat_q[0], 12)
                + f"            query_rows[_task, g_q_idx, d] = ({flat_q[1]}).to(cutlass.BFloat16)\n"
            )
            if scatters:
                prepass += (
                    f"        _tn = cutlass.Int32({symbol}.tile_n)\n"
                    f"        _nb = (keys + _tn - cutlass.Int32(1)) // _tn\n"
                    f"        _as = cutlass.min(cutlass.Int32({s_uniform}), cutlass.max(cutlass.Int32(1), _nb))\n"
                    f"        _wkv = cutlass.Int32(0)\n"
                    f"        if split_idx < _as:\n"
                    f"            _bb = _nb // _as\n"
                    f"            _rb = _nb - _bb * _as\n"
                    f"            _nmin = split_idx * _bb + cutlass.min(split_idx, _rb)\n"
                    f"            _nmax = _nmin + _bb + (cutlass.Int32(1) if split_idx < _rb else cutlass.Int32(0))\n"
                    f"            if write_pos >= _nmin * _tn and write_pos < _nmax * _tn:\n"
                    f"                _wkv = cutlass.Int32(1)\n"
                    f"        if split_idx == cutlass.Int32(0) and (write_pos < cutlass.Int32(0) or write_pos >= _nb * _tn):\n"
                    f"            _wkv = cutlass.Int32(1)\n"
                    f"        if _wkv != cutlass.Int32(0):\n"
                    f"            for d in cutlass.range(thread, {head_dim}, {FLASH_THREADS}, unroll=1):\n"
                    + _reindent(flat_k[0], 16)
                    + f"                tensor_bindings[{k_index}][b, kv_head, write_pos, d] = ({flat_k[1]}).to(cutlass.BFloat16)\n"
                    f"                tensor_bindings[{v_index}][b, kv_head, write_pos, d] = "
                    f"tensor_bindings[{new_v_index}][b, kv_head, 0, d]\n"
                    f'            cute.arch.fence_proxy("async.global")\n'
                )
    elif zero_permit_uniform:
        zero_permit_uniform = False
    if zero_permit_uniform:
        q_bytes = (num_tasks * group * head_dim * 2 + 127) // 128 * 128
        query_layout_code = (
            f"cute.make_layout(({num_tasks}, {group}, {head_dim}), "
            f"stride=({group * head_dim}, {head_dim}, 1))"
        )
    else:
        q_bytes = (batch * query_heads * head_dim * 2 + 127) // 128 * 128
        query_layout_code = (
            f"cute.make_layout(({batch}, {query_heads}, {head_dim}), "
            f"stride=({query_heads * head_dim}, {head_dim}, 1))"
        )
    _sq_env = os.environ.get("MEGABAKE_FLASH_SWAP_QK")
    use_swap_qk = bool(
        (not use_split or zero_permit_uniform)
        and (
            (_sq_env == "1")
            if _sq_env is not None
            else (flash_choice is not None and getattr(flash_choice, "swap_qk", False))
        )
        and group <= 8
        and head_dim in (64, 128)
    )
    part_o_elem_bytes = 4 if (use_swap_qk and zero_permit_uniform) else 2
    part_o_bytes = (partial_slots * group * head_dim * part_o_elem_bytes + 127) // 128 * 128 if use_split else 0
    part_lse_bytes = ((partial_slots + (items if dp_items > 0 else 0)) * group * 4 + 127) // 128 * 128 if use_split else 0
    inline_desc_bytes = 0 if hoist_descriptors else (128 + workers * 256)
    phase_floats = (128 + q_bytes + part_o_bytes + part_lse_bytes + inline_desc_bytes) // 4
    phase_counters = (num_merges if zero_permit_uniform else 2 * num_merges) if use_split else 0
    permit_release = ""
    if use_split and not zero_permit_uniform:
        permit_release = (
            "    if thread == 0:\n"
            f"        for _p_item in cutlass.range(block, {items}, workers, unroll=1):\n"
            f"            if _p_item >= cutlass.Int32({dp_items}):\n"
            f"                cute.arch.atomic_exch(counters.iterator + counter_base + {num_merges} + (_p_item - cutlass.Int32({dp_items})), cutlass.Int32(1), sem=\"release\", scope=\"gpu\")\n"
        )
    pub_part = ", publish_base" if publish_heads else ""
    desc_part = ", flash_desc_address" if hoist_descriptors else ""
    epilogue_unpack = (
        f"floats, counters, float_base, counter_base{pub_part}, staging_memory, flash_prepared{desc_part}, mbar_storage = epilogue"
    )
    if hoist_descriptors:
        inline_desc_setup = ""
        desc_arg = "flash_desc_address"
        shared_desc_arg = "True"
    else:
        inline_desc_setup = (
            f"    descriptors = query_address + cutlass.Int64({q_bytes + part_o_bytes + part_lse_bytes})\n"
            f"    {symbol}.phase_descriptors(\n"
            "        flash_prepared,\n"
            f"        tensor_bindings[{k_index}].iterator.toint(),\n"
            f"        tensor_bindings[{v_index}].iterator.toint(),\n"
            "        descriptors,\n"
            "        block,\n"
            "    )\n"
        )
        desc_arg = "descriptors"
        shared_desc_arg = "False"
    pub_arg = "publish_base" if publish_heads else "cutlass.Int32(0)"
    if use_split:
        permit_off_arg = "counter_base" if zero_permit_uniform else f"counter_base + cutlass.Int32({num_merges})"
        phase_call = f"""    part_o_address = query_address + cutlass.Int64({q_bytes})
    part_lse_address = part_o_address + cutlass.Int64({part_o_bytes})
    {symbol}.phase_split(
        flash_prepared,
        query_address,
        tensor_bindings[{output_index}].iterator.toint(),
        part_o_address,
        part_lse_address,
        keys,
        {desc_arg},
        scratch.iterator + {staging_floats},
        staging_memory,
        counters,
        counter_base,
        counters,
        {permit_off_arg},
        block,
        workers,
        {split_cfg!r},
        {pub_arg},
        q_per_task={zero_permit_uniform!r},
        need_permit={not zero_permit_uniform!r},
        shared_descriptors={shared_desc_arg},
    )"""
    else:
        wp_arg = ",\n        write_pos=write_pos" if (use_swap_qk and scatters) else ""
        phase_call = f"""    {symbol}.phase(
        flash_prepared,
        query_address,
        tensor_bindings[{output_index}].iterator.toint(),
        tensor_bindings[{k_index}].iterator.toint(),
        tensor_bindings[{v_index}].iterator.toint(),
        keys,
        {desc_arg},
        scratch.iterator + {staging_floats},
        staging_memory,
        block,
        workers,
        descriptors_ready=True,
        shared_descriptors={shared_desc_arg}{wp_arg},
    )"""
    unsplit_publish = (
        "    if publish_base != cutlass.Int32(0) and thread == 0:\n"
        f"        for _pub_item in cutlass.range(block, {items}, workers, unroll=1):\n"
        f"            _pub_b = _pub_item // {kv_heads}\n"
        f"            _pub_h = (_pub_item % {kv_heads}) * {group}\n"
        f"            for _g in cutlass.range_constexpr({group}):\n"
        f"                cute.arch.red(counters.iterator + publish_base + _pub_b * {query_heads} + _pub_h + _g, cutlass.Int32(1), op=\"add\", dtype=\"s32\", sem=\"release\", scope=\"gpu\")\n"
        if (not use_split and publish_heads)
        else ""
    )
    _, output_index = _bindings(program)
    binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1))
    if zero_permit_uniform:
        pre_async_fence = ""
    elif use_swap_qk and scatters:
        # swap_qk reads Q via generic loads and folds write_pos == keys - 1
        # directly from L1, so TMA only reads keys < write_pos (already published).
        pre_async_fence = '    if write_pos != keys - cutlass.Int32(1):\n        cute.arch.fence_proxy("async.global")\n'
    elif use_swap_qk:
        pre_async_fence = ""
    else:
        pre_async_fence = '    cute.arch.fence_proxy("async.global")\n'
    can_overlap_rope = bool(
        use_swap_qk
        and scatters
        and hoist_descriptors
        and flat_q is not None
        and flat_k is not None
    )
    if can_overlap_rope and zero_permit_uniform:
        # Uniform Split-KV swap_qk: WG1 warp 4 streams each split's disjoint
        # K/V blocks immediately while WG0 computes Q directly into SMEM sQ
        # (and split 0 scatters K/V[write_pos] + mirrors to sTailK/sTailV).
        direct_smem = num_tasks <= workers
        local_wg0 = f"((cutlass.Int32({num_tasks}) - block + workers - 1) // workers)"
        if direct_smem:
            scalar_wg0 = (
                f"    for e in cutlass.range(thread, {local_wg0} * {group * head_dim}, 128, unroll=1):\n"
                f"        _task_q = block + e // {group * head_dim} * workers\n"
                f"        item = _task_q // {s_uniform}\n"
                f"        b = item // {kv_heads}\n"
                f"        _gq_r = e // {head_dim} % {group}\n"
                f"        head = item % {kv_heads} * {group} + _gq_r\n"
                f"        d = e % {head_dim}\n"
                + _reindent(flat_q[0], 8)
                + f"        cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sq_base + (_gq_r * {head_dim} + d) * 2, cute.AddressSpace.smem, assumed_align=2), cute.make_layout(1))[0] = ({flat_q[1]}).to(cutlass.BFloat16)\n"
                + f"    for e in cutlass.range(thread, {local_wg0} * {head_dim}, 128, unroll=1):\n"
                f"        _task_k = block + e // {head_dim} * workers\n"
                f"        if (_task_k % {s_uniform}) == 0:\n"
                f"            item = _task_k // {s_uniform}\n"
                f"            b = item // {kv_heads}\n"
                f"            kv_head = item % {kv_heads}\n"
                f"            d = e % {head_dim}\n"
                + _reindent(flat_k[0], 12)
                + f"            _k_val = ({flat_k[1]}).to(cutlass.BFloat16)\n"
                + f"            _v_val = tensor_bindings[{new_v_index}][b, kv_head, 0, d]\n"
                + f"            tensor_bindings[{k_index}][b, kv_head, write_pos, d] = _k_val\n"
                + f"            tensor_bindings[{v_index}][b, kv_head, write_pos, d] = _v_val\n"
                + "            cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sq_base + 2304 + d * 2, cute.AddressSpace.smem, assumed_align=2), cute.make_layout(1))[0] = _k_val\n"
                + "            cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sq_base + 2560 + d * 2, cute.AddressSpace.smem, assumed_align=2), cute.make_layout(1))[0] = _v_val\n"
            )
        else:
            scalar_wg0 = prepass
        prepass_wg0 = _try_emit_vectorized_rope_prepass(
            prologues,
            program,
            batch,
            query_heads,
            kv_heads,
            group,
            head_dim,
            items,
            k_index,
            v_index,
            new_v_index,
            scatters,
            scalar_wg0,
            num_threads=128,
            direct_smem=direct_smem,
            s_uniform=s_uniform,
        )
        sq_setup = (
            f"                    _sq_base = ((scratch.iterator + {staging_floats}).toint() + cutlass.Int32(1023)) // cutlass.Int32(1024) * cutlass.Int32(1024)\n"
            if direct_smem
            else ""
        )
        q_in_smem_arg = (
            "                    q_in_smem=cutlass.Int32(1) if _fast_overlap else cutlass.Int32(0),\n"
            if direct_smem
            else "                    q_in_smem=cutlass.Int32(0),\n"
        )
        seq_fallback = (
            f"{inline_desc_setup}"
            f"    if thread < {FLASH_THREADS}:\n"
            f"{textwrap.indent(prepass, '    ')}"
            f"{pre_async_fence}    cute.arch.fence_proxy(\"async.shared\", space=\"cta\")\n"
            f"    cute.arch.sync_threads()\n"
            f"{permit_release}    if thread < {FLASH_THREADS}:\n"
            f"{textwrap.indent(phase_call, '    ')}\n"
            f"    cute.arch.sync_threads()\n"
        )
        guard_open = f"        if block < cutlass.Int32({num_tasks}):\n" if direct_smem else "        if True:\n"
        overlap_body = (
            "    if cutlass.const_expr(mbar_storage is not None):\n"
            f"{guard_open}"
            "            _fast_overlap = write_pos >= cutlass.Int32(0) and write_pos == keys - cutlass.Int32(1)\n"
            f"            part_o_address = query_address + cutlass.Int64({q_bytes})\n"
            f"            part_lse_address = part_o_address + cutlass.Int64({part_o_bytes})\n"
            "            if not _fast_overlap:\n"
            f"                if thread < {FLASH_THREADS}:\n"
            f"{textwrap.indent(prepass, '                ')}"
            '                cute.arch.fence_proxy("async.global")\n'
            '                cute.arch.fence_proxy("async.shared", space="cta")\n'
            "                cute.arch.sync_threads()\n"
            "            if warp == cutlass.Int32(4):\n"
            "                if _fast_overlap:\n"
            '                    cute.arch.fence_proxy("async.shared", space="cta")\n'
            f"                {symbol}.produce_swap_qk_split(\n"
            "                    flash_prepared,\n"
            f"                    tensor_bindings[{k_index}].iterator.toint(),\n"
            f"                    tensor_bindings[{v_index}].iterator.toint(),\n"
            "                    keys,\n"
            "                    write_pos,\n"
            f"                    {desc_arg},\n"
            "                    mbar_storage,\n"
            "                    staging_memory,\n"
            "                    block,\n"
            "                    workers,\n"
            f"                    {s_uniform},\n"
            f"                    shared_descriptors={shared_desc_arg},\n"
            "                )\n"
            "            elif warp < cutlass.Int32(4):\n"
            "                if _fast_overlap:\n"
            f"{sq_setup}"
            f"{textwrap.indent(prepass_wg0, '                ')}"
            f"                {symbol}.consume_swap_qk_split(\n"
            "                    flash_prepared,\n"
            "                    query_address,\n"
            f"                    tensor_bindings[{output_index}].iterator.toint(),\n"
            "                    part_o_address,\n"
            "                    part_lse_address,\n"
            f"                    tensor_bindings[{k_index}].iterator.toint(),\n"
            f"                    tensor_bindings[{v_index}].iterator.toint(),\n"
            "                    keys,\n"
            "                    write_pos,\n"
            "                    counters,\n"
            "                    counter_base,\n"
            "                    mbar_storage,\n"
            f"                    scratch.iterator + {staging_floats},\n"
            "                    staging_memory,\n"
            "                    block,\n"
            "                    workers,\n"
            f"                    {s_uniform},\n"
            f"                    publish_base={pub_arg},\n"
            f"{q_in_smem_arg}"
            "                    q_per_task=True,\n"
            "                )\n"
            "            cute.arch.sync_threads()\n"
            "    else:\n"
            f"{textwrap.indent(seq_fallback, '    ')}"
        )
    elif can_overlap_rope:
        # Build WG0-only (128-thread) RoPE + KV-scatter prepass so WG1 warp 4
        # can stream cold-HBM K/V TMA stages concurrently at t=0. When each CTA
        # owns at most one item (items <= workers), write Q directly to SMEM sQ
        # and mirror new K/V into sTailK/sTailV to eliminate the GMEM bounce.
        direct_smem = items <= workers
        local_wg0 = f"((cutlass.Int32({items}) - block + workers - 1) // workers)"
        if direct_smem:
            scalar_wg0 = (
                f"    for e in cutlass.range(thread, {local_wg0} * {group * head_dim}, 128, unroll=1):\n"
                f"        item = block + e // {group * head_dim} * workers\n"
                f"        b = item // {kv_heads}\n"
                f"        _gq_r = e // {head_dim} % {group}\n"
                f"        head = item % {kv_heads} * {group} + _gq_r\n"
                f"        d = e % {head_dim}\n"
                + _reindent(flat_q[0], 8)
                + f"        cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sq_base + (_gq_r * {head_dim} + d) * 2, cute.AddressSpace.smem, assumed_align=2), cute.make_layout(1))[0] = ({flat_q[1]}).to(cutlass.BFloat16)\n"
                + f"    for e in cutlass.range(thread, {local_wg0} * {head_dim}, 128, unroll=1):\n"
                f"        item = block + e // {head_dim} * workers\n"
                f"        b = item // {kv_heads}\n"
                f"        kv_head = item % {kv_heads}\n"
                f"        d = e % {head_dim}\n"
                + _reindent(flat_k[0], 8)
                + f"        _k_val = ({flat_k[1]}).to(cutlass.BFloat16)\n"
                + f"        _v_val = tensor_bindings[{new_v_index}][b, kv_head, 0, d]\n"
                + f"        tensor_bindings[{k_index}][b, kv_head, write_pos, d] = _k_val\n"
                + f"        tensor_bindings[{v_index}][b, kv_head, write_pos, d] = _v_val\n"
                + "        cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sq_base + 2304 + d * 2, cute.AddressSpace.smem, assumed_align=2), cute.make_layout(1))[0] = _k_val\n"
                + "        cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sq_base + 2560 + d * 2, cute.AddressSpace.smem, assumed_align=2), cute.make_layout(1))[0] = _v_val\n"
            )
        else:
            scalar_wg0 = (
                f"    for e in cutlass.range(thread, {local_wg0} * {group * head_dim}, 128, unroll=1):\n"
                f"        item = block + e // {group * head_dim} * workers\n"
                f"        b = item // {kv_heads}\n"
                f"        head = item % {kv_heads} * {group} + e // {head_dim} % {group}\n"
                f"        d = e % {head_dim}\n"
                + _reindent(flat_q[0], 8)
                + f"        query_rows[b, head, d] = ({flat_q[1]}).to(cutlass.BFloat16)\n"
                + f"    for e in cutlass.range(thread, {local_wg0} * {head_dim}, 128, unroll=1):\n"
                f"        item = block + e // {head_dim} * workers\n"
                f"        b = item // {kv_heads}\n"
                f"        kv_head = item % {kv_heads}\n"
                f"        d = e % {head_dim}\n"
                + _reindent(flat_k[0], 8)
                + f"        tensor_bindings[{k_index}][b, kv_head, write_pos, d] = ({flat_k[1]}).to(cutlass.BFloat16)\n"
                f"        tensor_bindings[{v_index}][b, kv_head, write_pos, d] = "
                f"tensor_bindings[{new_v_index}][b, kv_head, 0, d]\n"
            )
        prepass_wg0 = _try_emit_vectorized_rope_prepass(
            prologues,
            program,
            batch,
            query_heads,
            kv_heads,
            group,
            head_dim,
            items,
            k_index,
            v_index,
            new_v_index,
            scatters,
            scalar_wg0,
            num_threads=128,
            direct_smem=direct_smem,
        )
        sq_setup = (
            f"                _sq_base = ((scratch.iterator + {staging_floats}).toint() + cutlass.Int32(1023)) // cutlass.Int32(1024) * cutlass.Int32(1024)\n"
            if direct_smem
            else ""
        )
        wg0_barrier = (
            ""
            if direct_smem
            else "                cute.arch.barrier(barrier_id=1, number_of_threads=128)\n"
        )
        q_in_smem_arg = (
            "                q_in_smem=cutlass.Int32(1) if _fast_overlap else cutlass.Int32(0),\n"
            if direct_smem
            else ""
        )
        seq_fallback = (
            f"{inline_desc_setup}"
            f"    if thread < {FLASH_THREADS}:\n"
            f"{textwrap.indent(prepass, '    ')}"
            f"{pre_async_fence}    cute.arch.fence_proxy(\"async.shared\", space=\"cta\")\n"
            f"    cute.arch.sync_threads()\n"
            f"{permit_release}    if thread < {FLASH_THREADS}:\n"
            f"{textwrap.indent(phase_call, '    ')}\n"
            f"    cute.arch.sync_threads()\n"
        )
        overlap_body = (
            "    if cutlass.const_expr(mbar_storage is not None):\n"
            "        _fast_overlap = write_pos >= cutlass.Int32(0) and write_pos == keys - cutlass.Int32(1)\n"
            "        if not _fast_overlap:\n"
            f"            if thread < {FLASH_THREADS}:\n"
            f"{textwrap.indent(prepass, '            ')}"
            '            cute.arch.fence_proxy("async.global")\n'
            '            cute.arch.fence_proxy("async.shared", space="cta")\n'
            "            cute.arch.sync_threads()\n"
            "        if warp == cutlass.Int32(4):\n"
            "            if _fast_overlap:\n"
            '                cute.arch.fence_proxy("async.shared", space="cta")\n'
            f"            {symbol}.produce_swap_qk(\n"
            "                flash_prepared,\n"
            f"                tensor_bindings[{k_index}].iterator.toint(),\n"
            f"                tensor_bindings[{v_index}].iterator.toint(),\n"
            "                keys,\n"
            "                write_pos,\n"
            f"                {desc_arg},\n"
            "                mbar_storage,\n"
            "                staging_memory,\n"
            "                block,\n"
            "                workers,\n"
            f"                shared_descriptors={shared_desc_arg},\n"
            "            )\n"
            "        elif warp < cutlass.Int32(4):\n"
            "            if _fast_overlap:\n"
            f"{sq_setup}"
            f"{textwrap.indent(prepass_wg0, '            ')}"
            f"{wg0_barrier}"
            f"            {symbol}.consume_swap_qk(\n"
            "                flash_prepared,\n"
            "                query_address,\n"
            f"                tensor_bindings[{output_index}].iterator.toint(),\n"
            f"                tensor_bindings[{k_index}].iterator.toint(),\n"
            f"                tensor_bindings[{v_index}].iterator.toint(),\n"
            "                keys,\n"
            "                write_pos,\n"
            "                mbar_storage,\n"
            f"                scratch.iterator + {staging_floats},\n"
            "                staging_memory,\n"
            "                block,\n"
            "                workers,\n"
            f"{q_in_smem_arg}"
            "            )\n"
            "        cute.arch.sync_threads()\n"
            "    else:\n"
            f"{textwrap.indent(seq_fallback, '    ')}"
        )
    else:
        overlap_body = (
            f"{inline_desc_setup}"
            f"    if thread < {FLASH_THREADS}:\n"
            f"{textwrap.indent(prepass, '    ')}"
            f"    # The rows' generic stores come before this CTA's TMA (async proxy)\n"
            f"    # reads of them; the lent memory's last GEMM use (TMA, WGMMA) before\n"
            f"    # its K/V stages.\n"
            f"{pre_async_fence}    cute.arch.fence_proxy(\"async.shared\", space=\"cta\")\n"
            f"    cute.arch.sync_threads()\n"
            f"{permit_release}    if thread < {FLASH_THREADS}:\n"
            f"{textwrap.indent(phase_call, '    ')}\n"
            f"    cute.arch.sync_threads()\n"
        )
    source = f"""import cutlass
import cutlass.cute as cute
from megabake.bodies.cuda.runtime_ops import trap_if

# Shared memory the enclosing kernel lends for K/V stages (none standalone).
{ATTENTION_STAGING_SYMBOL} = 0
# FlashDecodeSm90({spec!r}) of the enclosing kernel; its prepared TMA
# templates are in the epilogue argument.
{symbol} = None


@cute.kernel
def run(
    work_iterator: cute.Tensor,
    tensor_bindings: tuple[{binding_type}],
    scratch: cute.Tensor,
    epilogue,
):
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    workers, _, _ = cute.arch.grid_dim()
    {epilogue_unpack}
{_split_length_preamble(program, loads["attention:valid_length"], kv_length, attention.mask.valid_length_offset)}
{_write_position_preamble(program, loads, kv_write, kv_length) if kv_write is not None else ""}    warp = thread // 32
    lane = thread % 32
    # Phase scratch: the query buffer (and Split-KV partial O/LSE when enabled).
    query_address = (
        (floats.iterator + float_base).toint() + cutlass.Int64(127)
    ) // cutlass.Int64(128) * cutlass.Int64(128)
    query_rows = cute.make_tensor(
        cute.make_ptr(cutlass.BFloat16, query_address, cute.AddressSpace.gmem, assumed_align=128),
        {query_layout_code},
    )
{overlap_body}{unsplit_publish}    # The next GEMM phase's TMA loads reuse the lent memory.
    cute.arch.fence_proxy("async.shared", space="cta")
"""
    return GeneratedAttentionBody(
        source=source,
        threads_per_cta=threads,
        tile_count=num_tasks,
        work_iterator_encoding="one (batch, KV head) item or Split-KV task per CTA tile",
        phase_floats=phase_floats,
        phase_counters=phase_counters,
        staging=True,
        flash=(symbol, spec),
        flash_kv_columns=(k_index, v_index) if hoist_descriptors else None,
    )
