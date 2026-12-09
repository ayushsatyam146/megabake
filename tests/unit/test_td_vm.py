"""End-to-end tests for MegaBake v2 (TD-VM):
- Hardware-agnostic FX -> TPDG (Stream-K / Stream-KV) -> PSVM -> VMProgram across
  NVIDIA H200 MIG (60 SMs), H100 (132 SMs), AMD MI300X (8 XCDs / 304 CUs), and
  Google TPU v7 (2 TensorCores / 64 MiB VMEM).
- Single-kernel CUDA TD-VM compilation (zero register spills) and GPU execution
  verification against eager PyTorch.
"""

from __future__ import annotations

import pytest
import torch

from megabake import (
    EpilogueFlags,
    PacketKind,
    compile_vm_program,
    form_regions,
    import_fx,
    load_spec,
    make_backend,
    prepare_fx_graph,
)
from megabake.bodies.rocm import emit_hip_vm
from megabake.bodies.tpu import emit_pallas_vm
from megabake.lowering import canonicalize_semantics


class _TwoLinearResidual(torch.nn.Module):
    def __init__(self, hidden: int = 896, inter: int = 2048):
        super().__init__()
        self.w1 = torch.nn.Linear(hidden, inter, bias=False)
        self.w2 = torch.nn.Linear(inter, hidden, bias=False)

    def forward(self, x):
        return x + self.w2(self.w1(x))


def _lower_model(model: torch.nn.Module, x: torch.Tensor):
    from megabake.fx_handler.export import capture_exported_program

    capture = capture_exported_program(torch.export.export(model, (x,)), args=(x,), model=model)
    return form_regions(canonicalize_semantics(import_fx(capture.graph, capture.context)))


def test_td_vm_lowers_same_fx_graph_across_nvidia_amd_and_tpu():
    torch.manual_seed(0)
    model = _TwoLinearResidual(hidden=896, inter=2048).to(torch.bfloat16).eval()
    x = torch.randn(32, 896, dtype=torch.bfloat16)
    graph = _lower_model(model, x)

    # 1. NVIDIA H200 MIG (60 SMs): narrow 896-col (14 tiles) and 2048-col (32 tiles) trigger Stream-K!
    mig = load_spec("h200-mig-3g71gb")
    vm_mig = compile_vm_program(graph, mig)
    assert vm_mig.num_leaves == 60
    assert len(vm_mig.tpdg.stream_k_regions) >= 1
    assert vm_mig.psvm.page_bytes == 16 * 1024
    assert not vm_mig.psvm.activations_stay_on_chip
    assert vm_mig.roles.has_async_dma_role and vm_mig.roles.max_regs_compute == 232

    # 2. NVIDIA H100 (132 SMs): same FX graph scales to 132 leaves purely from DeviceTree.
    h100 = load_spec("h100")
    vm_h100 = compile_vm_program(graph, h100)
    assert vm_h100.num_leaves == 132
    assert vm_h100.total_instructions != vm_mig.total_instructions

    # 3. AMD MI300X (304 CUs across 8 XCDs): XCD groups + thread-issued loads + HIP emitter.
    mi300x = load_spec("mi300x")
    vm_amd = compile_vm_program(graph, mi300x)
    assert vm_amd.num_leaves == 304
    assert not vm_amd.roles.has_async_dma_role
    hip = emit_hip_vm(vm_amd)
    assert hip.num_cus == 304 and hip.num_xcds == 8
    assert "megabake_rocm_td_vm" in hip.source

    # 4. Google TPU v7 (2 TensorCores, 64 MiB VMEM): PSVM keeps intermediate activations on-chip!
    tpu = load_spec("tpu-v7")
    vm_tpu = compile_vm_program(graph, tpu)
    assert vm_tpu.num_leaves == 2
    assert vm_tpu.psvm.page_bytes == 256 * 1024
    assert vm_tpu.psvm.activations_stay_on_chip
    assert vm_tpu.workspace.total_bytes == 0  # Zero HBM activation spills on TPU!
    pallas = emit_pallas_vm(vm_tpu)
    assert pallas.num_tensorcores == 2 and pallas.vmem_resident_values >= 1
    assert "pltpu" in pallas.source


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_td_vm_compiles_and_executes_single_persistent_cuda_kernel():
    torch.manual_seed(7)
    model = _TwoLinearResidual(hidden=256, inter=512).to(device="cuda", dtype=torch.bfloat16).eval()
    x = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        expected = model(x)

    backend = make_backend(compile_kernel=True, cache=False)
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        actual = compiled(x)
    torch.cuda.synchronize()

    rec = backend.megabake_last_compiled
    assert rec is not None
    assert rec.emitted.local_bytes == 0  # Zero register spills via __noinline__ firewall!
    artifact_path = getattr(rec.emitted, "so_path", None) or getattr(rec.emitted, "source_path", None)
    assert artifact_path is not None and artifact_path.exists()
    rel_l2 = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert rel_l2 < 1e-2, f"TD-VM GPU output mismatch: rel_l2={rel_l2:.5f}"
