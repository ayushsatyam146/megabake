"""Step 1 of docs/quack-gemm-integration.md: MegaBake's G0 GEMM per phase on a
stack of LAYERS distinct (K -> N) linears at batch M, in the table launch.

Weights total > L2, so every phase reads its weight from HBM, as in decode.
Prints MegaBake kernel time / LAYERS (one phase + one grid barrier each).
Compare with quack: tools/quack_poc/poc_sandbox.py (o_proj: 6.3 us).

Env: M (32), K (2048), N (2048), LAYERS (16); MegaBake knobs pass through
(MEGABAKE_SPLIT_K, MEGABAKE_SWAP_AB_MAX_ROWS, ...).
"""
import os

import torch
from torch.profiler import ProfilerActivity, profile

M = int(os.environ.get("M", 32))
K = int(os.environ.get("K", 2048))
N = int(os.environ.get("N", 2048))
LAYERS = int(os.environ.get("LAYERS", 16))


class Stack(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(K, N, bias=False) for _ in range(LAYERS))

    def forward(self, x):
        acc = self.layers[0](x)
        for layer in self.layers[1:]:  # one GEMM phase each, residual add in its epilogue
            acc = acc + layer(x)
        return acc


def main():
    from megabake import compiler, make_backend

    compiler._TABLE_LAUNCH_OPS = 0
    os.environ.setdefault("MEGABAKE_GEMV", "0")
    torch.manual_seed(0)
    model = Stack().cuda().to(torch.bfloat16).eval()
    for layer in model.layers:
        layer.weight.data.mul_(0.02)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    backend = make_backend(mode="decode", compile_kernel=True, cache=False, scheduler="phase")
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        out = compiled(x)
        ref = model(x)
        torch.cuda.synchronize()
        err = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
        for _ in range(3):
            compiled(x)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(20):
                compiled(x)
            torch.cuda.synchronize()
    events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    by = {}
    for e in events:
        by.setdefault(e.name[:70], []).append(e.device_time_total)
    plan = backend.megabake_last_compiled.plan
    bodies = sorted({(p.body.provider, p.body.name) for p in plan.phases})
    for name, ts in sorted(by.items(), key=lambda kv: -sum(kv[1])):
        print(f"  {sum(ts) / 20:9.2f} us/call  x{len(ts) // 20}  {name}")
    mega = max(by.items(), key=lambda kv: sum(kv[1]))
    print(f"RESULT M={M} K={K} N={N} layers={LAYERS} | megakernel {sum(mega[1]) / 20:.1f} us/call, "
          f"{sum(mega[1]) / 20 / LAYERS:.2f} us/GEMM phase | rel err {err:.1e} | bodies {bodies}")


if __name__ == "__main__":
    main()
