"""CUDA environment checks behind ``megabake doctor``: PyTorch CUDA build,
compute capability, CUDA toolkit (nvcc), and the CUTLASS DSL."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import torch

from ...doctor import Check, Status
from .config import cuda_home

REQUIRED_CUDA_TOOLKIT = (13, 0)

# Ampere (cp.async + warp MMA), Ada, Hopper, and Blackwell datacenter and
# consumer parts: every target the universal contraction and warp-MMA
# attention bodies run on (TMA/WGMMA/tcgen05 bodies need their generations).
SUPPORTED_CAPABILITIES = frozenset(
    {(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0), (12, 1)}
)


def _check_torch_cuda(required: Status) -> Check:
    if torch.version.cuda is None:
        return Check("torch CUDA build", required, "CPU-only build")
    return Check("torch CUDA build", "ok", f"CUDA {torch.version.cuda}")


def _check_gpu(required: Status) -> Check:
    if not torch.cuda.is_available():
        return Check("GPU", required, "no CUDA device visible")
    index = torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(index)
    detail = f"{torch.cuda.get_device_name(index)} (sm_{capability[0]}{capability[1]})"
    if capability in SUPPORTED_CAPABILITIES:
        return Check("GPU", "ok", detail)
    supported = ", ".join(f"sm_{major}{minor}" for major, minor in sorted(SUPPORTED_CAPABILITIES))
    return Check("GPU", required, f"{detail}; megakernels need one of {supported}")


def _find_nvcc() -> str | None:
    home = cuda_home()
    if home:
        candidate = Path(home) / "bin" / "nvcc"
        if candidate.is_file():
            return str(candidate)
    return shutil.which("nvcc")


def _check_nvcc(required: Status) -> Check:
    nvcc = _find_nvcc()
    if nvcc is None:
        return Check("nvcc", required, "not found (set CUDA_HOME or add it to PATH)")
    try:
        output = subprocess.run(
            [nvcc, "--version"], capture_output=True, text=True, timeout=30, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        return Check("nvcc", required, f"{nvcc} failed to run: {error}")
    match = re.search(r"release (\d+)\.(\d+)", output)
    if match is None:
        return Check("nvcc", required, f"{nvcc}: cannot parse version")
    version = (int(match.group(1)), int(match.group(2)))
    detail = f"{version[0]}.{version[1]} ({nvcc})"
    if version >= REQUIRED_CUDA_TOOLKIT:
        return Check("nvcc", "ok", detail)
    need = f"{REQUIRED_CUDA_TOOLKIT[0]}.{REQUIRED_CUDA_TOOLKIT[1]}+"
    return Check("nvcc", required, f"{detail}; need {need}")


def _check_cutlass(required: Status) -> Check:
    from . import platform

    if platform.HAS_CUTLASS:
        version = getattr(platform.cutlass, "__version__", "unknown version")
        return Check("CUTLASS DSL", "ok", str(version))
    return Check(
        "CUTLASS DSL", required, "not installed (Linux only; installed with megabake there)"
    )


def run_checks(required: Status) -> list[Check]:
    return [
        _check_torch_cuda(required),
        _check_gpu(required),
        _check_nvcc(required),
        _check_cutlass(required),
    ]


__all__ = ["REQUIRED_CUDA_TOOLKIT", "SUPPORTED_CAPABILITIES", "run_checks"]
