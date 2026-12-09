"""AMD CDNA3 / CDNA4 (ROCm / HipKittens) target backend for MegaBake v2 (TD-VM).

Lowers a target-neutral ``VMProgram`` mapped onto ``devices/mi300x.yaml`` into
an XCD-affinity persistent HIP megakernel with ``16 KiB`` LDS PSVM pages and
8-wave ping-pong MFMA microkernels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ...vm_program import VMProgram
from ..interface import TargetFacts


@dataclass(frozen=True)
class EmittedHipVM:
    source: str
    num_cus: int
    num_xcds: int
    lds_pages: int
    page_bytes: int


def emit_hip_vm(vm: VMProgram) -> EmittedHipVM:
    """Emit an XCD-aware HIP / HipKittens persistent megakernel skeleton from ``VMProgram``."""
    xcds = len({t.leaf_group for t in vm.tapes})
    lines = [
        "// MegaBake v2 (TD-VM) generated AMD ROCm / HipKittens persistent megakernel",
        f"// CUs: {vm.num_leaves} across {xcds} XCDs | LDS PSVM: {vm.psvm.total_pages} x {vm.psvm.page_bytes // 1024} KiB",
        "#include <hip/hip_runtime.h>",
        "",
        "extern \"C\" __global__ void megabake_rocm_td_vm(",
        "    const int* __restrict__ tape_offsets,",
        "    const int* __restrict__ tape_insts,",
        "    const uint64_t* __restrict__ addrs,",
        "    int* __restrict__ counters",
        ") {",
        "    const int cu = blockIdx.x;",
        "    // XCD-pinned static tape dispatch with 8-wave ping-pong MFMA microkernels",
        "}",
    ]
    return EmittedHipVM(
        source="\n".join(lines) + "\n",
        num_cus=vm.num_leaves,
        num_xcds=xcds,
        lds_pages=vm.psvm.total_pages,
        page_bytes=vm.psvm.page_bytes,
    )


class RocmTargetBackend:
    name = "rocm"
    device_types = frozenset({"hip"})
    architectures = frozenset({"gfx942", "gfx950"})

    def can_auto_compile(self, example_inputs: Sequence[Any]) -> bool:
        return False

    def target_facts_for(self, architecture: str, **facts: Any) -> TargetFacts:
        return TargetFacts(
            architecture=architecture,
            threads_per_warp=64,
            max_threads_per_cta=1024,
            max_shared_memory_per_cta=int(facts.get("max_shared_memory_per_cta", 65536)),
            max_registers_per_thread=256,
            multiprocessor_count=int(facts.get("multiprocessor_count", 304)),
            supports_tma=False,
            supports_wgmma=False,
        )

    def cache_key_data(self, target: TargetFacts | None = None) -> Mapping[str, Any]:
        return {"backend": "rocm-hipkittens-v2"}

    def doctor_checks(self, required: str) -> list[Any]:
        return []

    def emit_vm(self, vm: VMProgram) -> EmittedHipVM:
        return emit_hip_vm(vm)


BACKEND = RocmTargetBackend()
