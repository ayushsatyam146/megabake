"""Guardrail: zero hardware, CUDA, CuTe, SM-generation, or os.environ leaks
outside ``bodies/<target>/``.

Core compiler modules and the target-agnostic ``bodies/{__init__,interface,backend}.py``
boundary must remain completely independent of any specific accelerator so new
targets (e.g. a TPU backend under ``bodies/tpu/``) plug in cleanly.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "megabake"
EXEMPT_DIRS = {"bodies"}

# Target-agnostic interface modules inside bodies/ that must also stay free of
# hardware/CUDA imports and literals.
AGNOSTIC_BODY_FILES = (
    SRC_ROOT / "bodies" / "__init__.py",
    SRC_ROOT / "bodies" / "interface.py",
    SRC_ROOT / "bodies" / "backend.py",
)

FORBIDDEN_IMPORT_PREFIXES = (
    "cuda",
    "cutlass",
    "triton",
    "quack",
    "flash_attn",
    "megabake.bodies.cuda",
    "megabake.cudagraphs",
    "torch._inductor.cudagraph_trees",
)

FORBIDDEN_STRING_LITERALS = frozenset(
    {
        "g0_range",
        "quack_sm90",
        "flash_decode",
        "sm80",
        "sm86",
        "sm89",
        "sm90",
        "sm90a",
        "sm100",
        "sm103",
        "sm120",
        "sm121",
        "MEGABAKE_QUACK_GEMM",
        "MEGABAKE_FLASH_DECODE",
        "MEGABAKE_RING_PAGES",
        "MEGABAKE_RING_SPLIT",
        "MEGABAKE_SPLIT_SPREAD",
        "MEGABAKE_WR_TURNSTILE",
    }
)


def _core_python_files() -> list[Path]:
    return [
        path
        for path in sorted(SRC_ROOT.rglob("*.py"))
        if not (set(path.relative_to(SRC_ROOT).parts) & EXEMPT_DIRS)
    ]


def _all_agnostic_files() -> list[Path]:
    return [*_core_python_files(), *(p for p in AGNOSTIC_BODY_FILES if p.exists())]


def _is_forbidden_module(module: str) -> bool:
    return any(
        module == prefix or module.startswith(prefix + ".") for prefix in FORBIDDEN_IMPORT_PREFIXES
    )


def test_no_hardware_imports_outside_target_backends() -> None:
    violations: list[str] = []
    for path in _all_agnostic_files():
        rel = path.relative_to(SRC_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_forbidden_module(alias.name):
                        violations.append(f"{rel}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                relative_cuda = node.level >= 1 and (
                    module == "bodies.cuda"
                    or module.startswith("bodies.cuda.")
                    or (rel.parts[0] == "bodies" and (module == "cuda" or module.startswith("cuda.")))
                )
                if (node.level == 0 and _is_forbidden_module(module)) or relative_cuda:
                    violations.append(
                        f"{rel}:{node.lineno} from {'.' * node.level}{module} import ..."
                    )
    assert not violations, "Hardware imports leaked into target-agnostic code:\n" + "\n".join(
        violations
    )


def test_no_provider_or_sm_literals_outside_target_backends() -> None:
    violations: list[str] = []
    for path in _all_agnostic_files():
        rel = path.relative_to(SRC_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value in FORBIDDEN_STRING_LITERALS or node.value.startswith(
                    "g0_range_swapab"
                ):
                    violations.append(f"{rel}:{node.lineno} literal {node.value!r}")
    assert not violations, "Hardware/provider literals leaked into target-agnostic code:\n" + "\n".join(
        violations
    )


def test_no_torch_cuda_outside_target_backends() -> None:
    violations: list[str] = []
    for path in _all_agnostic_files():
        rel = path.relative_to(SRC_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "cuda"
                and isinstance(node.value, ast.Name)
                and node.value.id == "torch"
            ):
                violations.append(f"{rel}:{node.lineno} torch.cuda")
            elif isinstance(node, ast.Import):
                violations.extend(
                    f"{rel}:{node.lineno} imports {alias.name}"
                    for alias in node.names
                    if alias.name == "torch.cuda" or alias.name.startswith("torch.cuda.")
                )
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                module = node.module or ""
                if module == "torch.cuda" or module.startswith("torch.cuda.") or (
                    module == "torch" and any(alias.name == "cuda" for alias in node.names)
                ):
                    violations.append(f"{rel}:{node.lineno} from {module} import ...")
    assert not violations, "torch.cuda leaked into target-agnostic code:\n" + "\n".join(violations)


def test_no_os_environ_in_core_compiler() -> None:
    """Core compiler decisions must come from target descriptors, autotuning,
    and explicit options—never hidden os.environ flags."""
    violations: list[str] = []
    for path in _all_agnostic_files():
        rel = path.relative_to(SRC_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr in {"environ", "getenv"}
                and isinstance(node.value, ast.Name)
                and node.value.id == "os"
            ):
                violations.append(f"{rel}:{node.lineno} os.{node.attr}")
    assert not violations, "os.environ leaked into core compiler:\n" + "\n".join(violations)
