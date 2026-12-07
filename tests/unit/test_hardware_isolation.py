"""Guardrail: zero hardware, CUDA, CuTe, or SM-generation leaks outside bodies/ and devices/."""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "megabake"
EXEMPT_DIRS = {"bodies", "devices"}

FORBIDDEN_IMPORT_PREFIXES = (
    "cuda",
    "cutlass",
    "triton",
    "quack",
    "flash_attn",
    "megabake.bodies.cuda",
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
    }
)


def _core_python_files() -> list[Path]:
    return [
        path
        for path in sorted(SRC_ROOT.rglob("*.py"))
        if not (set(path.relative_to(SRC_ROOT).parts) & EXEMPT_DIRS)
    ]


def _is_forbidden_module(module: str) -> bool:
    return any(
        module == prefix or module.startswith(prefix + ".") for prefix in FORBIDDEN_IMPORT_PREFIXES
    )


def test_no_hardware_imports_outside_bodies_and_devices() -> None:
    violations: list[str] = []
    for path in _core_python_files():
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
                    module == "bodies.cuda" or module.startswith("bodies.cuda.")
                )
                if (node.level == 0 and _is_forbidden_module(module)) or relative_cuda:
                    violations.append(
                        f"{rel}:{node.lineno} from {'.' * node.level}{module} import ..."
                    )
    assert not violations, "Hardware imports leaked into core:\n" + "\n".join(violations)


def test_no_provider_or_sm_literals_outside_bodies_and_devices() -> None:
    violations: list[str] = []
    for path in _core_python_files():
        rel = path.relative_to(SRC_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value in FORBIDDEN_STRING_LITERALS or node.value.startswith(
                    "g0_range_swapab"
                ):
                    violations.append(f"{rel}:{node.lineno} literal {node.value!r}")
    assert not violations, "Hardware/provider literals leaked into core:\n" + "\n".join(violations)
