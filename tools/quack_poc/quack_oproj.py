"""Standalone decode GEMM timing on this slice: quack GemmSm90 configs vs cuBLAS.

Shapes are Llama-3.2-1B decode at batch 32. Times are GPU kernel time per call
(torch.profiler, all kernels of the call summed: split-K reductions included).
"""
import itertools
import sys

import torch
from torch.profiler import ProfilerActivity, profile

from quack.gemm_config import GemmConfig
from quack.gemm_interface import gemm_tuned as _tuned

gemm_tuned = _tuned.fn  # the untuned function: explicit config, no autotuning

SHAPES = {  # name: (M, K, N)
    "o_proj": (32, 2048, 2048),
    "qkv(fused)": (32, 2048, 3072),
    "gate_up(fused)": (32, 2048, 16384),
    "down": (32, 8192, 2048),
}
HBM = 2.31e12  # bytes/s, this 60-SM slice (calibrated machine model)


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
    return sum(e.device_time_total for e in events) / calls


def main():
    names = sys.argv[1:] or list(SHAPES)
    torch.manual_seed(0)
    for name in names:
        M, K, N = SHAPES[name]
        a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        # Enough distinct weights (>= 512 MB) that every call reads its weight
        # from HBM, as in decode, not from L2.
        copies = max(2, -(-512 * 2**20 // (N * K * 2)))
        ws = [torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02 for _ in range(copies)]
        bs = [w.t() for w in ws]  # (K, N), K-major like nn.Linear weights in memory
        w, b = ws[0], bs[0]
        ref = (a.float() @ b.float())
        turn = [0]

        def next_b():
            turn[0] = (turn[0] + 1) % copies
            return turn[0]
        sol_us = (N * K + M * K + M * N) * 2 / HBM * 1e6
        cublas = gpu_us(lambda: torch.nn.functional.linear(a, ws[next_b()]))
        print(f"\n== {name} M={M} K={K} N={N}  SOL {sol_us:.1f} us   cuBLAS {cublas:.1f} us")
        results = []
        for swap, tile_m, tile_n, split in itertools.product(
            (True, False), (64, 128), (16, 32, 64, 128), (1, 2, 4, 8)
        ):
            cfg = GemmConfig(tile_m=tile_m, tile_n=tile_n, pingpong=False, is_dynamic_persistent=False,
                             cluster_m=1, cluster_n=1, split_k=split, swap_ab=swap)
            out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
            try:
                gemm_tuned(a, b, out, config=cfg, split_k=None)
                torch.cuda.synchronize()
                err = (out.float() - ref).abs().max().item() / ref.abs().max().item()
                if err > 2e-2:
                    results.append((float("inf"), cfg, f"WRONG rel err {err:.2e}"))
                    continue
                us = gpu_us(lambda: gemm_tuned(a, bs[next_b()], out, config=cfg, split_k=None))
                results.append((us, cfg, ""))
            except Exception as error:  # noqa: BLE001 - invalid configs are expected
                results.append((float("inf"), cfg, f"{type(error).__name__}: {str(error).splitlines()[0][:70]}"))
        valid = sorted(r for r in results if r[0] != float("inf"))
        for us, cfg, _ in valid[:6]:
            print(f"  {us:7.1f} us ({100 * sol_us / us:4.0f}% SOL)  swap_ab={cfg.swap_ab} tile=({cfg.tile_m},{cfg.tile_n}) split_k={cfg.split_k}")
        failed = [r for r in results if r[0] == float("inf")]
        print(f"  {len(valid)} configs ran, {len(failed)} rejected/failed"
              + (f"; e.g. {failed[0][2]}" if failed else ""))


if __name__ == "__main__":
    main()
