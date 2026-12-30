"""Command-line entry point for MegaBake."""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch

from .backends.registry import default_device_name
from .canonicalize import canonicalize_graph
from .doctor import format_checks, run_checks
from .frontend import make_backend
from .graph import dump_compute_graph, import_fx
from .lowering import dump_lowering_graph, lower_semantics
from .regions import dump_region_graph, form_regions


def _backend(args: argparse.Namespace) -> Any:
    return make_backend(
        mode=getattr(args, "mode", "prefill"),
        fallback=getattr(args, "fallback", "error"),
        cache=not getattr(args, "no_cache", False),
        dump_dir=getattr(args, "dump_dir", "fx_traces"),
        model_name=getattr(args, "model_name", "model"),
    )


def _summary(result: Any) -> str:
    if isinstance(result, torch.Tensor):
        return f"tensor(shape={tuple(result.shape)}, dtype={result.dtype}, device={result.device})"
    if isinstance(result, (tuple, list)):
        return f"{type(result).__name__}({', '.join(_summary(value) for value in result)})"
    return type(result).__name__


def _run_demo(args: argparse.Namespace) -> int:
    device = torch.device(args.device)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8, device=device),
        torch.nn.GELU(),
        torch.nn.Linear(8, 3, device=device),
    ).eval()
    inputs = (torch.randn(5, 4, device=device),)
    backend = _backend(args)
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    with torch.no_grad():
        expected = model(*inputs)
        actual = compiled(*inputs)
    torch.testing.assert_close(actual, expected)
    print(f"demo: PASS {_summary(actual)}")
    print(
        f"capture: phase={backend.megabake_contexts[-1].phase} "
        f"cache_state={backend.megabake_contexts[-1].cache_state}"
    )
    return 0


def _load_causal_lm(model_name: str, revision: str | None, device: str) -> torch.nn.Module:
    """The unmodified Hugging Face causal LM, cache-free, in inference mode."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision)
    model.config.use_cache = False
    return model.to(device).eval()


def _run_transformers(args: argparse.Namespace) -> int:
    device = args.device
    input_ids = torch.tensor([args.input_ids], device=device)
    backend = _backend(args)
    model = _load_causal_lm(args.model_name, args.revision, device)
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    with torch.no_grad():
        output = compiled(input_ids, use_cache=False, return_dict=False)
    capture = backend.megabake_last_prepared
    compute_graph_path = None
    lowering_graph_path = None
    region_graph_path = None
    if (
        getattr(args, "dump_compute_graph", False)
        or getattr(args, "dump_lowering_graph", False)
        or getattr(args, "dump_region_graph", False)
    ):
        compute_graph = import_fx(capture.graph, capture.context)
        safe_model_name = re.sub(r"[^A-Za-z0-9_.-]+", "__", args.model_name).strip("._")
        output_directory = Path(args.dump_dir or "fx_traces") / (safe_model_name or "model")
        if getattr(args, "dump_compute_graph", False):
            compute_graph_path = dump_compute_graph(
                compute_graph, output_directory / "compute_graph.txt"
            )
        canonical_graph = (
            canonicalize_graph(lower_semantics(compute_graph))
            if (
                getattr(args, "dump_lowering_graph", False)
                or getattr(args, "dump_region_graph", False)
            )
            else None
        )
        if getattr(args, "dump_lowering_graph", False):
            assert canonical_graph is not None
            lowering_graph_path = dump_lowering_graph(
                canonical_graph, output_directory / "lowering_graph.txt"
            )
        if getattr(args, "dump_region_graph", False):
            assert canonical_graph is not None
            region_graph = form_regions(canonical_graph)
            region_graph_path = dump_region_graph(
                region_graph, output_directory / "region_graph.txt"
            )
    print(f"transformers: PASS {_summary(output)}")
    print(
        f"capture: phase={capture.context.phase} "
        f"cache_state={capture.context.cache_state} "
        f"inputs={len(capture.context.input_order)}"
    )
    if compute_graph_path is not None:
        print(f"compute graph: {compute_graph_path}")
    if lowering_graph_path is not None:
        print(f"lowering graph: {lowering_graph_path}")
    if region_graph_path is not None:
        print(f"region graph: {region_graph_path}")
    return 0


def _run_doctor(args: argparse.Namespace) -> int:
    checks = run_checks(require_device=args.strict)
    print(format_checks(checks))
    return 1 if any(check.status == "fail" for check in checks) else 0


def _package_version() -> str:
    try:
        return version("megabake")
    except PackageNotFoundError:
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--mode", choices=("prefill", "decode"), default=argparse.SUPPRESS)
    common.add_argument("--fallback", choices=("error", "inductor"), default=argparse.SUPPRESS)
    common.add_argument("--no-cache", action="store_true", default=argparse.SUPPRESS)
    common.add_argument("--dump-dir", default=argparse.SUPPRESS)
    parser = argparse.ArgumentParser(prog="megabake", parents=[common])
    parser.add_argument("--version", action="version", version=f"megabake {_package_version()}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    default_dev = default_device_name()
    demo = subparsers.add_parser("demo", parents=[common])
    demo.add_argument("--device", default=default_dev)
    demo.add_argument("--model-name", default="demo")
    demo.set_defaults(handler=_run_demo)

    transformers_parser = subparsers.add_parser("transformers", parents=[common])
    transformers_parser.add_argument("--model-name", default="HuggingFaceTB/SmolLM-135M")
    transformers_parser.add_argument("--revision")
    transformers_parser.add_argument("--device", default=default_dev)
    transformers_parser.add_argument(
        "--input-ids",
        type=lambda value: [int(item) for item in value.split(",")],
        default="1,2,3,4",
    )
    transformers_parser.add_argument("--dump-compute-graph", action="store_true", default=False)
    transformers_parser.add_argument("--dump-lowering-graph", action="store_true", default=False)
    transformers_parser.add_argument("--dump-region-graph", action="store_true", default=False)
    transformers_parser.set_defaults(handler=_run_transformers)

    doctor_parser = subparsers.add_parser(
        "doctor", help="check Python, PyTorch, and accelerator backend setup"
    )
    doctor_parser.add_argument(
        "--strict",
        action="store_true",
        help="treat missing accelerator backend pieces as failures, not warnings",
    )
    doctor_parser.set_defaults(handler=_run_doctor)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
