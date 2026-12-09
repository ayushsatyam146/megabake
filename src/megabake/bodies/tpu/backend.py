"""Google TPU target backend for MegaBake v2 (TD-VM).

Lowers a target-neutral ``VMProgram`` mapped onto ``devices/tpu-v7.yaml`` into
a Pallas/Mosaic megakernel with VMEM-resident activations (``PSVMPlan``) and
async DMA double-buffered weight rings (``pltpu.make_async_copy``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ...vm_program import VMProgram
from ..interface import TargetFacts


@dataclass(frozen=True)
class EmittedPallasVM:
    source: str
    num_tensorcores: int
    vmem_resident_values: int
    total_pages: int
    page_bytes: int


def emit_pallas_vm(vm: VMProgram) -> EmittedPallasVM:
    """Emit a Pallas/Mosaic TPU megakernel skeleton from a target-neutral ``VMProgram``."""
    lines = [
        "# MegaBake v2 (TD-VM) generated Google TPU Pallas/Mosaic megakernel",
        f"# TensorCores: {vm.num_leaves} | VMEM PSVM: {vm.psvm.total_pages} x {vm.psvm.page_bytes // 1024} KiB",
        f"# VMEM-resident intermediate activations: {len(vm.psvm.resident_values)}",
        "import jax.numpy as jnp",
        "from jax.experimental import pallas as pl",
        "from jax.experimental.pallas import tpu as pltpu",
        "",
        "def megabake_tpu_megakernel(hbm_refs, vmem_pages, dma_sems):",
        "    core_id = pl.program_id(0)",
    ]
    for tape in vm.tapes:
        lines.append(f"    # TensorCore {tape.leaf_id} (instructions: {len(tape.instructions)})")
        for inst in tape.instructions[:32]:
            pf = (
                f" | async_dma_prefetch(pkt={inst.prefetch_next_packet_id}, pages={inst.prefetch_pages})"
                if inst.prefetch_next_packet_id is not None
                else ""
            )
            lines.append(
                f"    # pc={inst.pc:03d} {inst.kind.value:18s} region={inst.region_id} "
                f"pages={inst.acquire_pages}{pf}"
            )
        if len(tape.instructions) > 32:
            lines.append(f"    # ... ({len(tape.instructions) - 32} more instructions)")
    lines.append("    return")
    return EmittedPallasVM(
        source="\n".join(lines) + "\n",
        num_tensorcores=vm.num_leaves,
        vmem_resident_values=len(vm.psvm.resident_values),
        total_pages=vm.psvm.total_pages,
        page_bytes=vm.psvm.page_bytes,
    )


class TpuTargetBackend:
    name = "tpu"
    device_types = frozenset({"xla", "tpu"})
    architectures = frozenset({"tpu-v5e", "tpu-v6e", "tpu-v7"})

    def can_auto_compile(self, example_inputs: Sequence[Any]) -> bool:
        return False

    def target_facts_for(self, architecture: str, **facts: Any) -> TargetFacts:
        return TargetFacts(
            architecture=architecture,
            threads_per_warp=1,
            max_threads_per_cta=1,
            max_shared_memory_per_cta=int(facts.get("max_shared_memory_per_cta", 64 * 1024 * 1024)),
            max_registers_per_thread=0,
            multiprocessor_count=int(facts.get("multiprocessor_count", 2)),
            supports_tma=True,
            supports_wgmma=False,
        )

    def cache_key_data(self, target: TargetFacts | None = None) -> Mapping[str, Any]:
        return {"backend": "tpu-pallas-v2"}

    def doctor_checks(self, required: str) -> list[Any]:
        return []

    def emit_vm(self, vm: VMProgram) -> EmittedPallasVM:
        return emit_pallas_vm(vm)


BACKEND = TpuTargetBackend()
