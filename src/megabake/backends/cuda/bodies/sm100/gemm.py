"""Blackwell GEMM bodies, including the SM100 tcgen05 TMA table path and
warp-MMA baseline."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .....graph import Region
from .....ir import Accumulator, Binary, Cast, Constant, Load, TensorProgram
from .....ops import GemmEpilogue
from ....interface import (
    BodyConfig,
    BodyPlan,
    CandidateSet,
    ParticipantContract,
    ProviderRejection,
    ResourceEvidence,
    SelectionPolicy,
    TileContract,
    validate_body_config,
)
from ...config import env_str
from ...interface import (
    FlashDecodeAdapter,
    TableGemmAdapter,
    TargetFacts,
    WorkContext,
    widened_participants,
)
from ...runtime.primitives import format_jit_body
from ..contraction import GeneratedContractionBody
from ..contraction.gemm_common import epilogue_rejection, split_k_from_name
from ..expr_emit import cutlass_dtype
from ..generic import generic_config, layouts_for_program
from ..writer import CodeWriter

BLACKWELL_ARCHITECTURES = frozenset({"sm100", "sm103", "sm120", "sm121"})


@dataclass(frozen=True)
class BlackwellLaunchOptions:
    tma_gemm: bool = True


def split_k(body: BodyConfig) -> int:
    """K splits of an SM100 table GEMM body (1 without split-K)."""
    return split_k_from_name(body.name)


def _sm100_tma_candidate(
    program: TensorProgram,
    base: BodyConfig,
    target: TargetFacts,
    policy: SelectionPolicy,
    paired: bool,
    fused: bool = False,
) -> BodyConfig | None:
    """Return the SM100 tcgen05 TMA table body when its contracts hold."""
    mode_enabled = policy.mode == "prefill" or (
        policy.mode == "decode" and env_str("MEGABAKE_SM100_TCGEN_DECODE", "1") != "0"
    )
    if (
        paired
        or target.architecture != "sm100"
        or not target.supports_tma
        or env_str("MEGABAKE_SM100_TCGEN", "1") != "1"
        or (
            isinstance(policy.target_options, BlackwellLaunchOptions)
            and not policy.target_options.tma_gemm
        )
        or not policy.table_launch
        or not mode_enabled
        or program.store.dtype != "torch.bfloat16"
    ):
        return None
    rows, columns = program.store.shape
    reduction = next(d.size for d in program.iteration_domains if d.axis == "r0")
    left, right = program.loads[:2]
    left_strides = dict(zip(left.axes, left.strides, strict=True))
    right_strides = dict(zip(right.axes, right.strides, strict=True))
    tile_setting = env_str("MEGABAKE_SM100_TCGEN_TILE", "auto")
    feature_tile = (
        64 if tile_setting == "64" or (tile_setting == "auto" and columns % 128 != 0) else 128
    )
    token_setting = env_str("MEGABAKE_SM100_TOKEN_TILE", "8")
    token_tile = int(token_setting) if token_setting in {"8", "16", "32"} else 8
    row_setting = env_str("MEGABAKE_SM100_TCGEN_MAX_ROWS", "128")
    max_rows = int(row_setting) if row_setting in {"32", "64", "128", "256"} else 128
    if (
        not 1 <= rows <= max_rows
        or columns < 128
        or columns % feature_tile != 0
        or reduction % 64 != 0
        or left_strides != {"o0": reduction, "r0": 1}
        or right_strides != {"r0": 1, "o1": reduction}
        or program.store.strides != (columns, 1)
    ):
        return None
    split_setting = env_str("MEGABAKE_SM100_SPLIT_K", "8")
    split_limit = int(split_setting) if split_setting in {"2", "4", "8"} else 1
    output_tiles = ((rows + token_tile - 1) // token_tile) * (columns // feature_tile)
    splits = 1
    for count in (2, 4, 8):
        if (
            count <= split_limit
            and reduction % (64 * count) == 0
            and output_tiles * count <= target.multiprocessor_count
        ):
            splits = count
    acc_stages = 2 if env_str("MEGABAKE_SM100_PERSISTENT_STAGES") == "2" else 1
    shared_bytes = 73_728 if token_tile == 8 else 86_016

    return replace(
        base,
        provider="sm100_tma",
        selection_priority=-2,
        name=(
            f"sm100_tma_swapab_{token_tile}x{feature_tile}_persistent{acc_stages}_fork"
            + (f"_k{splits}" if splits > 1 else "")
            + ("_epilogue" if fused else "")
        ),
        layouts=layouts_for_program(program, alignment_bytes=16),
        tiles=TileContract(
            worker_tile_shape=(token_tile, feature_tile),
            group_shape=(1, 1),
            work_partition=f"persistent range of transposed {feature_tile}x{token_tile} output tiles",
            accelerator_op_family="tcgen05",
            reduction_tile=(64,),
            reduction_splits=splits,
        ),
        participants=ParticipantContract(
            participating_threads=256,
            waiting_threads=256,
            participant_roles=("epilogue",) * 4 + ("mma", "tma", "idle", "idle"),
            private_state_per_thread=128,
        ),
        pipeline=replace(
            base.pipeline,
            stage_count=4,
            barriers=("tma_umma", "umma_epilogue"),
            descriptors={"A": "TMA weight", "B": "TMA activation"},
        ),
        scratch=replace(
            base.scratch,
            size_bytes=shared_bytes,
            alignment_bytes=128,
            pool="table_gemm",
            pool_mode="sum",
            memory_space="smem",
        ),
        evidence=ResourceEvidence(
            measured=False,
            source="SM100 persistent tcgen05 pipeline",
            revision="cutlass-4.8.0-persistent",
            resources={
                "threads": 256,
                "shared_bytes": shared_bytes,
            },
            measurements={},
        ),
    )


def _epilogue_rejection(program: TensorProgram, policy: SelectionPolicy) -> str | None:
    if not policy.table_launch:
        return "fused epilogues require a table launch"
    return epilogue_rejection(program)


class BlackwellGemmBodyProvider:
    """Blackwell GEMM provider emitting SM100 tcgen05 TMA table bodies and
    warp-MMA fallback bodies across sm100/sm103/sm120/sm121."""

    provider_name = "blackwell_mma"

    @property
    def supports_table_launch(self) -> bool:
        return True

    def table_gemm_adapter(self) -> TableGemmAdapter:
        from .table import SM100_TABLE_ADAPTER

        return SM100_TABLE_ADAPTER

    def flash_adapter(self) -> FlashDecodeAdapter | None:
        return None

    def plan_body(
        self,
        program: TensorProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
        **options: Any,
    ) -> BodyPlan:
        del workers, options
        rows, columns = program.store.shape[:2]
        if config.provider == "sm100_tma":
            tile_rows, tile_cols = config.tiles.worker_tile_shape[:2]
            splits = config.tiles.reduction_splits
            tile_count = -(-rows // tile_rows) * -(-columns // tile_cols) * splits
            return BodyPlan(
                tile_count=tile_count,
                threads_per_worker=config.participants.participating_threads,
                scratch_bytes=config.scratch.size_bytes,
                work_step=1,
            )
        tile_count = ((rows + 15) // 16) * ((columns + 31) // 32)
        return BodyPlan(
            tile_count=tile_count,
            threads_per_worker=config.participants.participating_threads,
            scratch_bytes=0,
            work_step=1,
        )

    def describe_work(
        self, program: TensorProgram, config: BodyConfig, ctx: WorkContext
    ) -> Any:
        from ...planning.costmodel import gemm_work

        del program
        splits = config.tiles.reduction_splits if config.provider == "sm100_tma" else 1
        depth = config.pipeline.stage_count * (64 * 64 * 2) if config.provider == "sm100_tma" else 0
        items = ctx.items
        return gemm_work(
            ctx.region_id,
            ctx.tree,
            tiles=items,
            tile_bytes=ctx.bytes_moved / items,
            tile_flops=ctx.flops / items,
            splits=splits,
            staged=False,
            depth_bytes=depth,
        )

    def emit(
        self,
        program: TensorProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
        **options: Any,
    ) -> GeneratedContractionBody:
        del workers, options
        if config.provider == "sm100_tma":
            raise NotImplementedError("SM100 TMA GEMMs are emitted with the enclosing table module")
        return emit_blackwell_gemm(
            program, config, threads=config.participants.participating_threads
        )

    def widen(self, program: TensorProgram, config: BodyConfig, threads: int) -> BodyConfig:
        del program
        if config.provider == "sm100_tma" or threads == config.participants.participating_threads:
            return config
        if threads != 256 or config.participants.participating_threads != 128:
            raise ValueError("the warp-MMA GEMM body requires 128 active threads")
        participants = widened_participants(config, threads)
        return replace(
            config,
            participants=replace(
                participants,
                participant_roles=config.participants.participant_roles + ("idle",) * 4,
            ),
        )

    def get_candidates(
        self, region: Region, target: TargetFacts, policy: SelectionPolicy
    ) -> CandidateSet:
        def reject(reason: str) -> CandidateSet:
            return CandidateSet((), (ProviderRejection(self.provider_name, reason),))

        if target.architecture not in BLACKWELL_ARCHITECTURES:
            return reject("provider requires a Blackwell target")
        if not policy.allow_tuned:
            return reject("tuned providers disabled")
        if len(region.tensor_programs) != 1:
            return reject("provider requires a single tensor program")
        program = region.tensor_programs[0]
        if not isinstance(program, TensorProgram):
            return reject("provider requires a TensorProgram")
        paired = isinstance(region.semantics, GemmEpilogue) and region.semantics.paired
        if paired:
            return reject("paired GEMM is not supported by BlackwellGemmBodyProvider")
        if (
            program.family != "contraction"
            or len(program.loads) < 2
            or len(program.store.shape) != 2
            or program.reduction_axes != ("r0",)
        ):
            return reject("provider supports plain 2-D GEMM only")
        if any(domain.size < 1 for domain in program.iteration_domains):
            return reject("provider requires nonempty GEMM dimensions")
        dtype = program.store.dtype
        if dtype not in {"torch.float16", "torch.bfloat16"} or any(
            load.dtype != dtype for load in program.loads[:2]
        ):
            return reject("provider requires matching FP16 or BF16 operands and output")
        left, right = program.loads[:2]
        if left.axes != ("o0", "r0") or right.axes not in {("r0", "o1"), ("o1", "r0")}:
            return reject("provider requires plain GEMM indexing")
        if any(stride < 0 for load in program.loads for stride in load.strides):
            return reject("negative operand strides are unsupported")
        acc = Accumulator("torch.float32")
        product = Binary(
            "mul",
            Cast(Load(left.id, dtype), "torch.float32", "round_nearest_even"),
            Cast(Load(right.id, dtype), "torch.float32", "round_nearest_even"),
            "torch.float32",
        )
        if (
            program.accumulator_dtype != "torch.float32"
            or program.init != Constant(0.0, "torch.float32")
            or program.combine != Binary("add", acc, product, "torch.float32")
        ):
            return reject("provider requires an unscaled FP32 accumulation and result cast")
        fused = len(program.loads) != 2 or program.post != Cast(acc, dtype, "round_nearest_even")
        if fused:
            epilogue_default = "1" if target.architecture == "sm100" else "0"
            if env_str("MEGABAKE_SM100_EPILOGUE", epilogue_default) != "1":
                return reject("experimental SM100 fused epilogue is disabled")
            reason = _epilogue_rejection(program, policy)
            if reason is not None:
                return reject(reason)
        base = generic_config(region, program)
        mma = replace(
            base,
            provider=self.provider_name,
            name="blackwell_mma_16x32x16",
            tiles=TileContract(
                worker_tile_shape=(16, 32),
                group_shape=(1, 1),
                work_partition="persistent range of output tiles",
                accelerator_op_family="mma.sync",
                reduction_tile=(16,),
            ),
            participants=ParticipantContract(
                participating_threads=128,
                waiting_threads=128,
                participant_roles=("mma",) * 4,
                private_state_per_thread=64,
            ),
            evidence=ResourceEvidence(
                measured=False,
                source="megabake Blackwell warp MMA baseline",
                revision="blackwell-mma-v1",
                resources={"threads": 128, "shared_bytes": 0},
                measurements={},
            ),
        )
        tma = _sm100_tma_candidate(program, base, target, policy, paired, fused)
        if fused:
            return (
                CandidateSet((tma,), ())
                if tma is not None
                else reject("SM100 fused epilogues require the compatible TMA body")
            )
        return CandidateSet((tma, mma) if tma is not None else (mma,), ())


def emit_blackwell_gemm(
    program: TensorProgram, config: BodyConfig, *, threads: int = 128
) -> GeneratedContractionBody:
    """Emit a synchronous 16x32 CTA tile with predicated M/N/K tails."""
    validate_body_config(config)
    if config.provider != "blackwell_mma" or config.tiles.worker_tile_shape != (16, 32):
        raise ValueError("Blackwell GEMM requires the 16x32 warp MMA body contract")
    rows, columns = program.store.shape
    reduction = next(d.size for d in program.iteration_domains if d.axis == "r0")
    dtype = cutlass_dtype(program.store.dtype)
    right_index = "(k, n)" if program.loads[1].axes == ("r0", "o1") else "(n, k)"
    ntiles = (columns + 31) // 32
    tile_count = ((rows + 15) // 16) * ntiles

    w = CodeWriter(initial_level=1)

    def _emit_body() -> None:
        w.line(
            f"mma = cute.make_tiled_mma(cute.nvgpu.warp.MmaF16BF16Op({dtype}, cutlass.Float32, (16, 8, 16)), (1, 4, 1))"
        )
        w.line("thr_mma = mma.get_slice(thread)")
        w.line("ca = thr_mma.partition_A(cute.make_identity_tensor((16, 16)))")
        w.line("cb = thr_mma.partition_B(cute.make_identity_tensor((32, 16)))")
        w.line("cc = thr_mma.partition_C(cute.make_identity_tensor((16, 32)))")
        w.line(f"fa = cute.make_rmem_tensor(ca.shape, {dtype})")
        w.line(f"fb = cute.make_rmem_tensor(cb.shape, {dtype})")
        w.line("fc = cute.make_rmem_tensor(cc.shape, cutlass.Float32)")
        with w.block(f"for tile in cutlass.range(block, {tile_count}, workers):"):
            w.line("tile_id = cutlass.Int32(cutlass.Int64(tile) * 1)")
            w.line(f"row_base = (tile_id // {ntiles}) * 16")
            w.line(f"col_base = (tile_id % {ntiles}) * 32")
            w.line("fc.fill(0.0)")
            with w.block(f"for kbase in cutlass.range(0, {reduction}, 16):"):
                with w.block("for i in cutlass.range_constexpr(cute.size(fa)):"):
                    w.line("m = row_base + ca[i][0]")
                    w.line("k = kbase + ca[i][1]")
                    w.line(f"fa[i] = {dtype}(0.0)")
                    with w.block(f"if m < {rows} and k < {reduction}:"):
                        w.line("fa[i] = tensor_bindings[0][m, k]")
                with w.block("for i in cutlass.range_constexpr(cute.size(fb)):"):
                    w.line("n = col_base + cb[i][0]")
                    w.line("k = kbase + cb[i][1]")
                    w.line(f"fb[i] = {dtype}(0.0)")
                    with w.block(f"if n < {columns} and k < {reduction}:"):
                        w.line(f"fb[i] = tensor_bindings[1][{right_index}]")
                w.line("cute.gemm(mma, fc, fa, fb, fc)")
            with w.block("for i in cutlass.range_constexpr(cute.size(fc)):"):
                w.line("m = row_base + cc[i][0]")
                w.line("n = col_base + cc[i][1]")
                with w.block(f"if m < {rows} and n < {columns}:"):
                    w.line(f"tensor_bindings[2][m, n] = {dtype}(fc[i])")

    if threads == 256:
        with w.block("if thread < 128:"):
            _emit_body()
    else:
        _emit_body()

    source = format_jit_body(
        w.render(),
        binding_type="cute.Tensor, cute.Tensor, cute.Tensor",
    )
    return GeneratedContractionBody(
        source=source,
        threads_per_worker=threads,
        tile_count=tile_count,
        work_step=1,
    )


__all__ = [
    "BLACKWELL_ARCHITECTURES",
    "BlackwellGemmBodyProvider",
    "BlackwellLaunchOptions",
    "emit_blackwell_gemm",
    "split_k",
]
