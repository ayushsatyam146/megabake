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
    "megabake.cudagraphs",
    "torch._inductor.cudagraph_trees",
)

# The one core access to ``torch.cuda`` allowed: the CLI's ``--device`` default.
ALLOWED_TORCH_CUDA = frozenset({("main.py", "is_available")})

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


def _torch_cuda_member(node: ast.Attribute, parents: dict[ast.AST, ast.AST]) -> str | None:
    """The member of ``torch.cuda`` that ``node`` (``torch.cuda``) is used
    for: ``"is_available"`` in ``torch.cuda.is_available()``."""
    parent = parents.get(node)
    return parent.attr if isinstance(parent, ast.Attribute) and parent.value is node else None


def test_no_torch_cuda_outside_bodies_and_devices() -> None:
    violations: list[str] = []
    for path in _core_python_files():
        rel = path.relative_to(SRC_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "cuda"
                and isinstance(node.value, ast.Name)
                and node.value.id == "torch"
            ):
                member = _torch_cuda_member(node, parents)
                if (rel.as_posix(), member) not in ALLOWED_TORCH_CUDA:
                    violations.append(f"{rel}:{node.lineno} torch.cuda.{member or ''}")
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
    assert not violations, "torch.cuda leaked into core:\n" + "\n".join(violations)
