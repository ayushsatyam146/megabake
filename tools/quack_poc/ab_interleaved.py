"""Interleaved G0-vs-quack A/B with a live HBM stream-SOL probe.

Compiles both builds for each context, measures a live HBM read rate, then
alternates profiled calls until the per-context time budget expires. Reports
median kernel time and the speed-of-light floor from the measured bandwidth.

    HF_HOME=... .venv/bin/python tools/quack_poc/ab_interleaved.py \
        --model meta-llama/Llama-3.2-1B --contexts 16 1024 --seconds 30
"""
import argparse, os, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch
from torch.profiler import ProfilerActivity, profile

from benchmarks.backend_compare import _sol_floor, calls_needed, decode_capacity, decode_setup
from megabake import make_backend


def hbm_stream_gbps(read_bytes: int = 512 << 20, repeats: int = 7) -> float:
    """Median HBM read rate from a large streaming reduction (live, not a constant)."""
    elements = read_bytes // 4
    tensor = torch.empty(elements, dtype=torch.float32, device="cuda").normal_()
    for _ in range(2):
        tensor.sum()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        tensor.sum()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    del tensor
    torch.cuda.empty_cache()
    return read_bytes / (statistics.median(times) * 1e-3) / 1e9


def build(model, quack: bool, tag: str, dump: Path):
    os.environ["MEGABAKE_QUACK_GEMM"] = "1" if quack else "0"
    if quack:
        os.environ.setdefault("MEGABAKE_QUACK_PREFETCH", "1")
        os.environ.setdefault("MEGABAKE_QUACK_PREFETCH_ROW_BYTES", "512")
    torch._dynamo.reset()
    backend = make_backend(
        mode="decode", compile_kernel=True, cache=False, dump_dir=dump / tag, scheduler="phase"
    )
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    return compiled


def kernel_us(fn, kwargs, calls: int = 5) -> float:
    with torch.no_grad():
        for _ in range(2):
            fn(**kwargs)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        with torch.no_grad():
            for _ in range(calls):
                fn(**kwargs)
        torch.cuda.synchronize()
    return sum(
        event.device_time_total
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
        and "megabake_kernel" in event.name
    ) / calls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--attention", default="flex_attention")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--contexts", type=int, nargs="+", default=[16, 1024])
    parser.add_argument("--seconds", type=float, default=30.0, help="measurement budget per context")
    parser.add_argument("--calls", type=int, default=5, help="profiled calls per round")
    parser.add_argument("--dump", type=Path, default=Path("/tmp/megabake_ab"))
    args = parser.parse_args()

    for context in args.contexts:
        calls = calls_needed(2, args.calls, args.calls)
        capacity = decode_capacity(context, calls)
        setup = decode_setup(
            args.model, None, args.attention, context, capacity, args.batch, calls
        )
        kwargs = setup.call_kwargs(0)
        g0 = build(setup.model, False, f"g0_{context}", args.dump)
        quack = build(setup.model, True, f"quack_{context}", args.dump)
        with torch.no_grad():
            g0(**kwargs)
            quack(**kwargs)
        torch.cuda.synchronize()

        floor = _sol_floor(setup.model, "decode", 1, context, args.batch)
        traffic = floor["param_bytes"] + floor["active_kv_bytes"]
        probe = hbm_stream_gbps()
        runs = {"g0": [], "quack": []}
        deadline = time.monotonic() + args.seconds
        orders = [("g0", g0), ("quack", quack)]
        while time.monotonic() < deadline:
            for name, fn in orders:
                runs[name].append(kernel_us(fn, kwargs, args.calls))
            orders.reverse()
        probe = (probe + hbm_stream_gbps()) / 2
        sol_us = traffic / (probe * 1e9) * 1e6
        med = {name: statistics.median(values) for name, values in runs.items()}
        print(
            f"ctx={context} hbm={probe/1000:.2f} TB/s traffic={traffic/2**20:.0f} MiB "
            f"sol={sol_us:.0f} us rounds={len(runs['g0'])} | "
            f"G0 {med['g0']:.1f} us | quack {med['quack']:.1f} us | "
            f"delta {med['quack']-med['g0']:+.1f} us ({100*(med['quack']-med['g0'])/med['g0']:+.2f}%) | "
            f"G0 {100*sol_us/med['g0']:.1f}% SOL, quack {100*sol_us/med['quack']:.1f}% SOL",
            flush=True,
        )


if __name__ == "__main__":
    main()
