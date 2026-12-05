"""POC B: run quack's UNMODIFIED GemmSm90 kernel body inside a megakernel-like
outer kernel, by trace-time interception only.

  MODE=standalone   quack as shipped (its own grid, setmaxnreg 40/232, PDL)
  MODE=sandbox      quack's host code untouched; GemmSm90.kernel is replaced by an
                    outer @cute.kernel that
                      - launches a 1-D grid of GRID CTAs x 384 threads (MegaBake's shape),
                      - owns PREFIX_KB of shared memory of its own (the megakernel's
                        other phases' buffers),
                      - sets MegaBake's register split (216 body / 64 producer) itself,
                    then traces quack's raw kernel function inline with:
                      - setmaxnreg calls no-op'd (the megakernel already split registers),
                      - PDL off,
                      - block_idx/grid_dim remapped x -> z for quack's static scheduler,
                      - stage count computed against capacity - PREFIX_KB.
                    PHASES>1 inlines the body that many times in one launch (separate
                    phases of a megakernel; a grid barrier between them).

Env: SHAPE (o_proj|qkv|gate_up|down), TILE_M, TILE_N, SPLIT_K, SWAP (1/0),
     GRID (60), PREFIX_KB (0), PHASES (1), REGS (216/64 or none)
Prints kernel time per call (cold weights, torch.profiler) and max rel error.
"""
import os

os.environ.setdefault("QUACK_CACHE_ENABLED", "0")

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
import cutlass.utils  # noqa: E402
from cutlass import Int32, const_expr  # noqa: E402

from quack.gemm_config import GemmConfig  # noqa: E402
from quack.gemm_interface import gemm_tuned as _tuned  # noqa: E402
from quack.gemm_sm90 import GemmSm90  # noqa: E402

MODE = os.environ.get("MODE", "sandbox")
SHAPES = {"o_proj": (32, 2048, 2048), "qkv": (32, 2048, 3072),
          "gate_up": (32, 2048, 16384), "down": (32, 8192, 2048)}
SHAPE = os.environ.get("SHAPE", "o_proj")
TILE_M = int(os.environ.get("TILE_M", 64))
TILE_N = int(os.environ.get("TILE_N", 32))
SPLIT_K = int(os.environ.get("SPLIT_K", 1))
SWAP = os.environ.get("SWAP", "1") == "1"
GRID = int(os.environ.get("GRID", 60))
PREFIX_KB = int(os.environ.get("PREFIX_KB", 0))
PHASES = int(os.environ.get("PHASES", 1))
# One shared-memory arena that every inlined phase allocates from at offset 0,
# instead of the compiler giving each inlined copy its own buffers.
ARENA = os.environ.get("ARENA", "1" if PHASES > 1 else "0") == "1"
SMEM_CAPACITY = 232448  # sm_90, bytes
ARENA_MARGIN = 8 * 1024  # 1 KiB rounding of each allocation
REGS = os.environ.get("REGS", "216/64")
HBM = 2.31e12

_orig_block_idx = cute.arch.block_idx
_orig_grid_dim = cute.arch.grid_dim
_orig_dec = cute.arch.setmaxregister_decrease
_orig_inc = cute.arch.setmaxregister_increase
RAW_KERNEL = GemmSm90.__dict__["kernel"].__wrapped__
INNER = cute.jit(RAW_KERNEL)


_OrigAllocator = cutlass.utils.SmemAllocator


class ArenaAllocator(cutlass.memory.SmemAllocator):
    """Bump allocator over a caller-owned smem buffer (what a megakernel would lend a phase)."""

    base = None
    size = 0

    def __init__(self, *a, **k):
        self.offset = 0

    def _smem_alloca(self, layout, dtype, byte_alignment, swizzle=None, struct_fields=None, *,
                     partition=None, loc=None, ip=None):
        dtype = cutlass.Int8 if dtype is cutlass.Boolean else dtype
        nbytes = cute.cosize(layout) * dtype.width // 8
        offset = -(-self.offset // 1024) * 1024
        self.offset = offset + nbytes
        assert self.offset <= ArenaAllocator.size, (self.offset, ArenaAllocator.size)
        ptr = ArenaAllocator.base + offset
        sw = swizzle if swizzle is not None else None
        return cute.recast_ptr(ptr, sw, dtype=dtype, loc=loc, ip=ip)


class _Patched:
    """Trace-time patches, active only while quack's body is being traced."""

    def __enter__(self):
        cute.arch.setmaxregister_decrease = lambda *a, **k: None
        cute.arch.setmaxregister_increase = lambda *a, **k: None

        def block_idx(*a, **k):
            x = _orig_block_idx(*a, **k)
            return (Int32(0), Int32(0), x[0])

        def grid_dim(*a, **k):
            x = _orig_grid_dim(*a, **k)
            return (Int32(1), Int32(1), x[0])

        cute.arch.block_idx = block_idx
        cute.arch.grid_dim = grid_dim
        if ARENA:
            cutlass.utils.SmemAllocator = ArenaAllocator

    def __exit__(self, *exc):
        cute.arch.setmaxregister_decrease = _orig_dec
        cute.arch.setmaxregister_increase = _orig_inc
        cute.arch.block_idx = _orig_block_idx
        cute.arch.grid_dim = _orig_grid_dim
        cutlass.utils.SmemAllocator = _OrigAllocator


def _enter():
    _Patched.active = _Patched()
    _Patched.active.__enter__()


def _exit():
    _Patched.active.__exit__(None, None, None)


@cute.kernel
def sandbox_kernel(
    self, tiled_mma, tma_atom_a, mA_mkl, tma_atom_b, mB_nkl, tma_atom_sfa, mSFA_mkl,
    tma_atom_sfb, mSFB_nkl, tma_atom_d, mD_mnl, tma_atom_c, mC_mnl, epilogue_params,
    varlen_params, cluster_layout_mnk, a_smem_layout, b_smem_layout, sfa_smem_layout,
    sfb_smem_layout, epi_smem_layout, epi_c_smem_layout, tma_atom_aux_a, mAuxA_mkl,
    aux_a_smem_layout, tile_sched_params, TileSchedulerCls: cutlass.Constexpr,
):
    # The megakernel's own shared memory (other phases' buffers, ring, flags).
    if const_expr(PREFIX_KB > 0):
        own = cutlass.utils.SmemAllocator()
        prefix = own.allocate_tensor(Int32, cute.make_layout(PREFIX_KB * 256), byte_alignment=1024)
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < 32:
            prefix[tidx] = tidx  # keep it live
    if const_expr(ARENA):
        arena_bytes = SMEM_CAPACITY - PREFIX_KB * 1024 - 1024
        ArenaAllocator.size = arena_bytes
        ArenaAllocator.base = _OrigAllocator()._smem_alloca(
            cute.make_layout(arena_bytes), cutlass.Int8, 1024)
    # The megakernel's role split, done once at kernel entry.
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    if const_expr(REGS != "none"):
        body_regs, producer_regs = (int(v) for v in REGS.split("/"))
        if warp_idx >= 8:
            _orig_dec(producer_regs)
        else:
            _orig_inc(body_regs)
    for _phase in cutlass.range_constexpr(PHASES):
        _enter()
        INNER(
            self, tiled_mma, tma_atom_a, mA_mkl, tma_atom_b, mB_nkl, tma_atom_sfa, mSFA_mkl,
            tma_atom_sfb, mSFB_nkl, tma_atom_d, mD_mnl, tma_atom_c, mC_mnl, epilogue_params,
            varlen_params, cluster_layout_mnk, a_smem_layout, b_smem_layout, sfa_smem_layout,
            sfb_smem_layout, epi_smem_layout, epi_c_smem_layout, tma_atom_aux_a, mAuxA_mkl,
            aux_a_smem_layout, tile_sched_params, TileSchedulerCls,
        )
        _exit()
        # Generic-proxy writes of this phase (epilogue smem) before the next
        # phase's TMA (async proxy) writes into the same arena bytes.
        cute.arch.fence_proxy("async.shared", space="cta")
        # Phases of a megakernel are separated by a grid barrier; within this
        # POC each phase recomputes the same output, so a CTA barrier suffices
        # to order the reuse of this CTA's own pipeline barriers and buffers.
        cute.arch.sync_threads()


class _Launcher:
    def __init__(self, inner):
        self.inner = inner

    def launch(self, **kw):
        kw["grid"] = [GRID, 1, 1]
        kw["use_pdl"] = False
        return self.inner.launch(**kw)


def install_sandbox():
    def kernel(self, *args):
        self.use_pdl = False
        return _Launcher(sandbox_kernel(self, *args))

    GemmSm90.kernel = kernel
    compute = GemmSm90.__dict__["_compute_stages"].__func__

    def _compute_stages(cls, *args, **kw):
        args = list(args)
        args[7] -= PREFIX_KB * 1024 + (ARENA_MARGIN if ARENA else 0)  # the megakernel keeps PREFIX_KB
        return compute(cls, *args, **kw)

    GemmSm90._compute_stages = classmethod(_compute_stages)


def gpu_us(fn, calls=40):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            fn()
        torch.cuda.synchronize()
    events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
              and "Memset" not in e.name and "Memcpy" not in e.name]
    names = sorted({e.name[:60] for e in events})
    return sum(e.device_time_total for e in events) / calls, names


def main():
    if MODE == "sandbox":
        install_sandbox()
    gemm = _tuned.fn
    M, K, N = SHAPES[SHAPE]
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    copies = max(2, -(-512 * 2**20 // (N * K * 2)))
    ws = [torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02 for _ in range(copies)]
    bs = [w.t() for w in ws]
    turn = [0]

    def next_b():
        turn[0] = (turn[0] + 1) % copies
        return bs[turn[0]]

    cfg = GemmConfig(tile_m=TILE_M, tile_n=TILE_N, pingpong=False, is_dynamic_persistent=False,
                     cluster_m=1, cluster_n=1, split_k=SPLIT_K, swap_ab=SWAP)
    out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    gemm(a, bs[0], out, config=cfg, split_k=None)
    torch.cuda.synchronize()
    ref = a.float() @ bs[0].float()
    err = (out.float() - ref).abs().max().item() / ref.abs().max().item()
    us, names = gpu_us(lambda: gemm(a, next_b(), out, config=cfg, split_k=None))
    sol = (N * K + M * K + M * N) * 2 / HBM * 1e6
    per_phase = us / PHASES
    print(f"RESULT mode={MODE} shape={SHAPE} tile=({TILE_M},{TILE_N}) split_k={SPLIT_K} swap={SWAP} "
          f"arena={ARENA} grid={GRID if MODE == 'sandbox' else 'quack'} prefix_kb={PREFIX_KB} regs={REGS} phases={PHASES} "
          f"| {us:.2f} us/call, {per_phase:.2f} us/phase, SOL {sol:.1f} us, rel err {err:.1e} | kernels {names}")


if __name__ == "__main__":
    main()
