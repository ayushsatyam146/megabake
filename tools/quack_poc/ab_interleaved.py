"""Fresh-process G0-vs-quack A/B with a live HBM stream-SOL probe.

Two compiled MegaBake builds cannot share one process safely (the second
compile's cached graph collides with the first: ctx16 launched with a bad
graph). This tool runs each build in its own process, alternating G0/quack per
context, and reports median CUDA-event kernel time plus the SOL floor from a
live 512 MiB HBM read probe.

    HF_HOME=... .venv/bin/python tools/quack_poc/ab_interleaved.py \
        --model meta-llama/Llama-3.2-1B --contexts 16 1024 --seconds 30
"""
import argparse, json, os, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch

from benchmarks.backend_compare import _sol_floor, calls_needed, decode_capacity, decode_setup
from megabake import make_backend


def hbm_stream_gbps(read_bytes: int = 512 << 20, repeats: int = 7) -> float:
    """Median HBM read rate from a large streaming reduction (live probe)."""
    tensor = torch.empty(read_bytes // 4, dtype=torch.float32, device="cuda").normal_()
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
    return read_bytes / (statistics.median(times) * 1e-3) / 1e9


def build(model, quack: bool, tag: str, dump: Path):
    os.environ["MEGABAKE_QUACK_GEMM"] = "1" if quack else "0"
    if quack:
        os.environ.setdefault("MEGABAKE_QUACK_PREFETCH", "1")
        os.environ.setdefault("MEGABAKE_QUACK_PREFETCH_ROW_BYTES", "512")
    torch._dynamo.reset()
    import megabake  # noqa: F401 - registers backend="megabake"
    return torch.compile(
        model, backend="megabake", fullgraph=True, dynamic=False, mode="max-autotune"
    )


def kernel_us(fn, setup, calls: int) -> float:
    """Event time per call over positions 0..calls-1, resetting the cache
    counters once per round (backend_compare's pattern)."""
    setup.reset_counters()
    with torch.no_grad():
        for _ in range(2):
            torch.compiler.cudagraph_mark_step_begin()
            fn(**setup.call_kwargs(0))
    torch.cuda.synchronize()
    setup.reset_counters()
    pairs = []
    with torch.no_grad():
        for index in range(calls):
            torch.compiler.cudagraph_mark_step_begin()
            start, end = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            fn(**setup.call_kwargs(index))
            end.record()
            pairs.append((start, end))
    torch.cuda.synchronize()
    return sum(start.elapsed_time(end) for start, end in pairs) * 1e3 / calls


def worker(args) -> None:
    calls = calls_needed()
    capacity = decode_capacity(args.context, calls)
    setup = decode_setup(
        args.model, None, args.attention, args.context, capacity, args.batch, calls
    )
    if os.environ.get("AB_PROBE", "1") == "1":
        probe = hbm_stream_gbps()
    else:
        probe = 4390.0
    compiled = build(setup.model, args.build == "quack", f"{args.build}_{args.context}", args.dump)
    setup.reset_counters()
    torch.compiler.cudagraph_mark_step_begin()
    with torch.no_grad():
        compiled(**setup.call_kwargs(0))
    torch.cuda.synchronize()
    samples = []
    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        samples.append(kernel_us(compiled, setup, args.calls))
    floor = _sol_floor(setup.model, "decode", 1, args.context, args.batch)
    traffic = floor["param_bytes"] + floor["active_kv_bytes"]
    result = {
        "kernel_us": statistics.median(samples),
        "rounds": len(samples),
        "hbm_gbps": probe,
        "traffic_bytes": traffic,
        "sol_us": traffic / (probe * 1e9) * 1e6,
    }
    Path(args.out).write_text(json.dumps(result))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--attention", default="flex_attention")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--contexts", type=int, nargs="+", default=[16, 1024])
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--calls", type=int, default=5)
    parser.add_argument("--dump", type=Path, default=Path("/tmp/megabake_ab"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--build", choices=("g0", "quack"), help=argparse.SUPPRESS)
    parser.add_argument("--context", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--out", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    for context in args.contexts:
        rows = {}
        for build_name in ("g0", "quack"):
            out = args.dump / f"{build_name}_{context}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    sys.executable, __file__, "--worker", "--build", build_name,
                    "--context", str(context), "--out", str(out),
                    "--model", args.model, "--attention", args.attention,
                    "--batch", str(args.batch), "--seconds", str(args.seconds),
                    "--calls", str(args.calls), "--dump", str(args.dump),
                ],
                check=True,
            )
            rows[build_name] = json.loads(out.read_text())
        g0, quack = rows["g0"], rows["quack"]
        probe = (g0["hbm_gbps"] + quack["hbm_gbps"]) / 2
        sol = g0["sol_us"]
        print(
            f"ctx={context} hbm={probe/1000:.2f} TB/s traffic={g0['traffic_bytes']/2**20:.0f} MiB "
            f"sol={sol:.0f} us rounds={g0['rounds']}/{quack['rounds']} | "
            f"G0 {g0['kernel_us']:.1f} us | quack {quack['kernel_us']:.1f} us | "
            f"delta {quack['kernel_us']-g0['kernel_us']:+.1f} us "
            f"({100*(quack['kernel_us']-g0['kernel_us'])/g0['kernel_us']:+.2f}%) | "
            f"G0 {100*sol/g0['kernel_us']:.1f}% SOL, quack {100*sol/quack['kernel_us']:.1f}% SOL",
            flush=True,
        )


if __name__ == "__main__":
    main()
