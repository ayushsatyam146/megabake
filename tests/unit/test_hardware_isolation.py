"""Strict guardrail: zero hardware, CUDA, CuTe, GPU-schema, or os.environ leaks
outside ``backends/<target>/``, and zero reverse imports from ``backends/cuda/``
infrastructure into ``bodies/sm90/*``.

Everything outside ``backends/<target>/``—including the target-agnostic
contract modules ``backends/{__init__,interface,base,registry}.py``—must remain
100% accelerator-agnostic.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "megabake"
EXEMPT_DIRS = {"backends"}

AGNOSTIC_BACKEND_FILES = (
    SRC_ROOT / "backends" / "__init__.py",
    SRC_ROOT / "backends" / "interface.py",
    SRC_ROOT / "backends" / "base.py",
    SRC_ROOT / "backends" / "registry.py",
)

FORBIDDEN_IMPORT_PREFIXES = (
    "cuda",
    "cutlass",
    "triton",
    "quack",
    "flash_attn",
    "megabake.backends.cuda",
    "megabake.bodies.cuda",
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
        "MEGABAKE_WR_TURNSTILE",
        "triton.cudagraphs",
        "cudagraphs",
        "free_attn_rotation",
        "recompute_fence_indices",
        "gemm_table",
        "tma_descriptors",
        "producer_warp",
        "TargetFacts",
        "emit_cute",
        "GeneratedCuTeModule",
        "require_cuda",
    }
)

FORBIDDEN_IDENTIFIERS = frozenset(
    {
        "TargetFacts",
        "emit_cute",
        "GeneratedCuTeModule",
        "require_cuda",
        "max_registers_per_thread",
        "threads_per_warp",
        "max_active_clusters",
        "phase_table",
        "dynamic_slots",
        "resolved_slots",
        "grid_size",
        "threads_per_block",
        "dynamic_shared_memory_bytes",
        "active_blocks_per_sm",
        "cta_shape",
        "mma_family",
        "warp_roles",
        "recurring_gpu_operations",
        "cudagraphs",
    }
)


def _core_python_files() -> list[Path]:
    return [
        path
        for path in sorted(SRC_ROOT.rglob("*.py"))
        if not (set(path.relative_to(SRC_ROOT).parts) & EXEMPT_DIRS)
    ]


def _all_agnostic_files() -> list[Path]:
    return [*_core_python_files(), *(p for p in AGNOSTIC_BACKEND_FILES if p.exists())]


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
                    module == "backends.cuda"
                    or module.startswith("backends.cuda.")
                    or (rel.parts[0] == "backends" and (module == "cuda" or module.startswith("cuda.")))
                )
                if (node.level == 0 and _is_forbidden_module(module)) or relative_cuda:
                    violations.append(
                        f"{rel}:{node.lineno} from {'.' * node.level}{module} import ..."
                    )
    assert not violations, "Hardware imports leaked into target-agnostic code:\n" + "\n".join(violations)


def test_no_provider_or_sm_literals_outside_target_backends() -> None:
    violations: list[str] = []
    for path in _all_agnostic_files():
        rel = path.relative_to(SRC_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value in FORBIDDEN_STRING_LITERALS:
                    violations.append(f"{rel}:{node.lineno} literal {node.value!r}")
    assert not violations, "Hardware/provider literals leaked into core:\n" + "\n".join(violations)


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


def test_cuda_env_reads_routed_through_config_py() -> None:
    cuda_root = SRC_ROOT / "backends" / "cuda"
    if not cuda_root.exists():
        return
    violations: list[str] = []
    for path in sorted(cuda_root.rglob("*.py")):
        if path.name == "config.py":
            continue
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
    assert not violations, (
        "Direct os.environ reads in backends/cuda/ must use backends/cuda/config.py:\n"
        + "\n".join(violations)
    )


def test_no_gpu_identifiers_in_core_compiler() -> None:
    violations: list[str] = []
    for path in _all_agnostic_files():
        rel = path.relative_to(SRC_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Name):
                names.append(node.id)
            elif isinstance(node, ast.Attribute):
                names.append(node.attr)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.append(node.name)
            elif isinstance(node, ast.arg):
                names.append(node.arg)
            for name in names:
                if name in FORBIDDEN_IDENTIFIERS:
                    violations.append(f"{rel}:{getattr(node, 'lineno', 0)} {name}")
    assert not violations, "GPU-specific identifiers leaked into core:\n" + "\n".join(violations)


def test_no_benchmarks_or_tools_imports_in_src() -> None:
    violations: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in {"benchmarks", "tools"}:
                        violations.append(f"{rel}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                if (node.module or "").split(".")[0] in {"benchmarks", "tools"}:
                    violations.append(f"{rel}:{node.lineno} from {node.module} import ...")
    assert not violations, "Library code must not import benchmarks or tools:\n" + "\n".join(violations)

