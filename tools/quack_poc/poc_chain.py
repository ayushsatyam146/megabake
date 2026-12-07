"""POC B, layer scale: one Llama-3.2-1B layer's four decode GEMMs (qkv, o_proj,
gate_up, down at batch 32) run by quack's UNMODIFIED GemmSm90 body as four
phases of ONE persistent 60-CTA x 384-thread launch, separated by MegaBake's
own counting_grid_barrier; weights rotate per launch (cold, from HBM).

  PREFETCH_ROWS_BYTES=N   between a CTA's barrier arrival and its wait, its
                          producer warpgroup prefetches into L2 the first N bytes
                          of each weight row of its first tile of the next phase
                          (the cheap stand-in for MegaBake's smem ring that B can
                          do without touching quack's body). 0 = off.
  CHAIN=standalone        time the same four GEMMs as four quack launches instead.

Env also: GRID (60), PREFIX_KB (0), REGS (216/64).
"""
import importlib.util
import os
import sys
import textwrap

os.environ["ARENA"] = "1"
os.environ.setdefault("QUACK_CACHE_ENABLED", "0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
import quack.gemm as qgemm  # noqa: E402
import quack.gemm_tvm_ffi_utils as U  # noqa: E402
from quack.gemm_config import GemmConfig  # noqa: E402
from quack.gemm_interface import gemm_tuned as _tuned  # noqa: E402
from quack.gemm_sm90 import GemmSm90  # noqa: E402

import poc_sandbox as P  # noqa: E402

sys.modules.setdefault("poc_chain", sys.modules[__name__])

CHAIN = os.environ.get("CHAIN", "megakernel")
PREFETCH = int(os.environ.get("PREFETCH_ROWS_BYTES", 0))
COPIES = int(os.environ.get("COPIES", 6))
# name: (M, K, N, tile_m, tile_n) - the standalone sweep's best quack config per shape
LAYER = [("qkv", 32, 2048, 3072, 128, 32), ("o_proj", 32, 2048, 2048, 64, 32),
         ("gate_up", 32, 2048, 16384, 64, 32), ("down", 32, 8192, 2048, 64, 32)]
if os.environ.get("ONLY"):
    LAYER = [x for x in LAYER if x[0] in os.environ["ONLY"].split(",")]
gemm = _tuned.fn


def cfg_for(tile_m, tile_n):
    return GemmConfig(tile_m=tile_m, tile_n=tile_n, pingpong=False, is_dynamic_persistent=False,
                      cluster_m=1, cluster_n=1, split_k=1, swap_ab=True)


def make_data():
    torch.manual_seed(0)
    data = []
    for name, M, K, N, tm, tn in LAYER:
        a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        ws = [torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02 for _ in range(COPIES)]
        out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        data.append(dict(name=name, a=a, ws=ws, out=out, cfg=cfg_for(tm, tn), tile_m=tm, K=K, N=N))
    return data


# ---------------------------------------------------------------- capture
RECORDS = []  # per quack call: {"obj", "args" (compile-time fakes), "rt" (runtime args)}


class _CuteProxy:
    def __getattr__(self, name):
        return getattr(cute, name)

    def compile(self, fn, *args, options=None):
        rec = {"obj": fn, "args": args}
        RECORDS.append(rec)

        def fake_compiled(*rt):
            rec["rt"] = rt

        return fake_compiled


def capture(d, copy):
    """Run quack's own host path for one GEMM; record its compile args + runtime args."""
    qgemm._gemm_plan_cache.clear() if hasattr(qgemm, "_gemm_plan_cache") else None
    n = len(RECORDS)
    gemm(d["a"], d["ws"][copy].t(), d["out"], config=d["cfg"], split_k=None)
    assert len(RECORDS) == n + 1, "quack did not compile a fresh kernel"
    return RECORDS[-1]


KERNEL_ARGS = []  # filled while chain_host traces each quack __call__


class _NoLaunch:
    def launch(self, **kw):
        pass


def _capture_kernel(self, *args):
    self.use_pdl = False
    KERNEL_ARGS.append((self, args))
    return _NoLaunch()


# ---------------------------------------------------------------- codegen
def generate(n_gemm: int, prefetch: int) -> str:
    kparams, host_params, host_calls = [], [], []
    for i in range(n_gemm):
        kparams.append(f"s{i}: cutlass.Constexpr")
        kparams += [f"g{i}_{j}" for j in range(26)]
        kparams.append(f"T{i}: cutlass.Constexpr")
        kparams.append(f"w{i}: cute.Tensor")
        host_params += [f"h{i}_{j}" for j in range(7)] + [f"w{i}: cute.Tensor"]
        host_calls.append(f"    GEMMS[{i}](" + ", ".join(f"h{i}_{j}" for j in range(7)) + ", stream, None, None)")
    body = []
    for i in range(n_gemm):
        args = ", ".join([f"s{i}"] + [f"g{i}_{j}" for j in range(26)] + [f"T{i}"])
        body.append(f"""
    P._enter()
    P.INNER({args})
    P._exit()
    cute.arch.fence_proxy("async.shared", space="cta")""")
        if i < n_gemm - 1:
            body.append(f"""
    counting_grid_arrive(ready, Int32(P.GRID))""")
            if prefetch:
                body.append(f"""
    if warp_idx >= 8:
        prefetch_rows(w{i + 1}, ROW_TILE[{i + 1}], {prefetch})""")
            body.append(f"""
    counting_grid_wait(ready, Int32(P.GRID), ordinal + {i})""")
    host_launch = ", ".join(
        f"KA[{i}][0], " + ", ".join(f"KA[{i}][1][{j}]" for j in range(26)) + f", KA[{i}][1][26], w{i}"
        for i in range(n_gemm)
    )
    return f'''
import cutlass
import cutlass.cute as cute
from cutlass import Int32, const_expr
from megabake.bodies.cuda.runtime_ops import counting_grid_arrive, counting_grid_wait
import poc_sandbox as P
import poc_chain as C

GEMMS = None
ROW_TILE = None


@cute.jit
def prefetch_rows(w: cute.Tensor, row_tile: cutlass.Constexpr, nbytes: cutlass.Constexpr):
    """L2-prefetch the first nbytes of each weight row of this CTA's first tile."""
    tidx, _, _ = cute.arch.thread_idx()
    t = tidx - 256
    bx, _, _ = cute.arch.block_idx()
    lines = nbytes // 128
    rows = cute.size(w, mode=[0])
    for idx in cutlass.range(t, row_tile * lines, 128):
        row = bx * row_tile + idx // lines
        if row < rows:
            col = (idx % lines) * 64
            ptr = (w.iterator + row * cute.size(w, mode=[1]) + col)
            cute.arch.prefetch(ptr.llvm_ptr, cache_level="L2")


@cute.kernel
def chain_kernel(ready: cute.Tensor, ordinal: Int32, {", ".join(kparams)}):
    arena_bytes = P.SMEM_CAPACITY - P.PREFIX_KB * 1024 - 1024
    P.ArenaAllocator.size = arena_bytes
    P.ArenaAllocator.base = P._OrigAllocator()._smem_alloca(cute.make_layout(arena_bytes), cutlass.Int8, 1024)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    if const_expr(P.REGS != "none"):
        if warp_idx >= 8:
            P._orig_dec(int(P.REGS.split("/")[1]))
        else:
            P._orig_inc(int(P.REGS.split("/")[0]))
{"".join(body)}


@cute.jit
def chain_host(ready: cute.Tensor, ordinal: Int32, {", ".join(host_params)}, stream):
    C.KERNEL_ARGS.clear()
{chr(10).join(host_calls)}
    KA = C.KERNEL_ARGS
    chain_kernel(ready, ordinal, {host_launch}).launch(
        grid=[P.GRID, 1, 1], block=[384, 1, 1], cluster=[1, 1, 1], stream=stream)
'''


def load_generated(src):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_chain.py")
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("gen_chain", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gen_chain"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    data = make_data()
    sol = sum((d["N"] * d["K"] + 32 * d["K"] + 32 * d["N"]) * 2 for d in data) / P.HBM * 1e6
    refs = [d["a"].float() @ d["ws"][0].float().t() for d in data]
    copy_turn = [0]

    def nxt():
        copy_turn[0] = (copy_turn[0] + 1) % COPIES
        return copy_turn[0]

    if CHAIN == "standalone":
        def run():
            c = nxt()
            for d in data:
                gemm(d["a"], d["ws"][c].t(), d["out"], config=d["cfg"], split_k=None)
        for d in data:
            gemm(d["a"], d["ws"][0].t(), d["out"], config=d["cfg"], split_k=None)
        torch.cuda.synchronize()
        errs = [((d["out"].float() - r).abs().max() / r.abs().max()).item() for d, r in zip(data, refs)]
        us, names = P.gpu_us(run)
        print(f"RESULT chain=standalone (4 quack launches) | {us:.2f} us/layer, SOL {sol:.1f} us, errs {[f'{e:.1e}' for e in errs]}")
        return

    # 1. Capture quack's host-side compile + runtime args per GEMM and weight copy.
    qgemm._compile_gemm = qgemm._compile_gemm.__wrapped__
    U.cute = _CuteProxy()
    recs = []  # [gemm][copy] -> record
    for d in data:
        recs.append([capture(d, c) for c in range(COPIES)])
    U.cute = cute
    # 2. Generate + compile one launch for the layer.
    GemmSm90.kernel = _capture_kernel
    GemmSm90._compute_stages = classmethod(
        lambda cls, *a, **k: P_compute(cls, *a, **k))
    gen = load_generated(generate(len(data), PREFETCH))
    gen.GEMMS = [r[0]["obj"] for r in recs]
    gen.ROW_TILE = [d["tile_m"] for d in data]
    from cutlass.cute.runtime import from_dlpack
    ready = torch.zeros(P.GRID + 8, dtype=torch.int32, device="cuda")
    weights = [[from_dlpack(w, assumed_align=16) for w in d["ws"]] for d in data]
    compile_args = []
    for i, r in enumerate(recs):
        compile_args += list(r[0]["args"][:7]) + [weights[i][0]]
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled = cute.compile(gen.chain_host, from_dlpack(ready), cutlass.Int32(0), *compile_args, stream,
                            options="--enable-tvm-ffi")
    ordinal = [0]

    def run(copy=None):
        c = nxt() if copy is None else copy
        rt = []
        for i, r in enumerate(recs):
            rt += list(r[c]["rt"][:7]) + [data[i]["ws"][c]]
        compiled(ready, ordinal[0], *rt)
        ordinal[0] += len(data) - 1

    run(0)
    torch.cuda.synchronize()
    errs = [((d["out"].float() - r).abs().max() / r.abs().max()).item() for d, r in zip(data, refs)]
    us, names = P.gpu_us(run)
    print(f"RESULT chain=megakernel prefetch={PREFETCH} prefix_kb={P.PREFIX_KB} regs={P.REGS} | {us:.2f} us/layer "
          f"(1 launch, 4 phases, 3 grid barriers), SOL {sol:.1f} us, errs {[f'{e:.1e}' for e in errs]} | {names}")


_compute = GemmSm90.__dict__["_compute_stages"].__func__


def P_compute(cls, *args, **kw):
    args = list(args)
    args[7] -= P.PREFIX_KB * 1024 + P.ARENA_MARGIN
    return _compute(cls, *args, **kw)


if __name__ == "__main__":
    main()
