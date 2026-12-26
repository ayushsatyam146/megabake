"""The TPU Test: verify that a radically different accelerator (systolic MXU +
persistent 2D-tiled VMEM + async DMA semaphores, zero warps/CTAs/TMA/WGMMA)
plugs cleanly into MegaBake's core compiler via ``TargetBackend`` without
modifying a single line outside ``bodies/``.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from megabake import (
    assign_storage,
    derive_dependencies,
    emit_cute,
    form_regions,
    import_fx,
    lower_semantics,
    make_backend,
    make_phase_schedule,
    select_bodies,
    verify_plan,
)
from megabake.bodies import (
    BodyConfig,
    CandidateSet,
    MemorySpace,
    SelectionPolicy,
    TargetDescriptor,
    register_backend,
    unregister_backend,
)
from megabake.bodies.interface import (
    CompletionContract,
    LayoutContract,
    MemoryContract,
    ParticipantContract,
    PipelineContract,
    ResourceEvidence,
    ScratchContract,
    SemanticContract,
    TensorLayout,
    TileContract,
    access_effects,
)
from megabake.codegen import GeneratedKernelModule, LaunchMetadata
from megabake.schedule import derive_sync_edges


class _MiniLlamaBlock(nn.Module):
    """Small RMSNorm + GQA Attention + SwiGLU block in BF16."""

    def __init__(self, hidden: int = 128, heads: int = 4, kv_heads: int = 2, inter: int = 256):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = hidden // heads
        self.norm1_w = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))
        self.norm2_w = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))
        self.q_proj = nn.Linear(hidden, heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(hidden, kv_heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(hidden, kv_heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.gate_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(inter, hidden, bias=False, dtype=torch.bfloat16)

    def _rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)).to(x.dtype) * w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self._rms(x, self.norm1_w)
        q = self.q_proj(h).view(b, s, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        k = k.unsqueeze(2).expand(b, self.kv_heads, self.heads // self.kv_heads, s, self.head_dim).reshape(b, self.heads, s, self.head_dim)
        v = v.unsqueeze(2).expand(b, self.kv_heads, self.heads // self.kv_heads, s, self.head_dim).reshape(b, self.heads, s, self.head_dim)
        attn = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = self.o_proj(attn.transpose(1, 2).contiguous().view(b, s, d))
        x = x + out
        h2 = self._rms(x, self.norm2_w)
        mlp = self.down_proj(torch.nn.functional.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp


def _tpu_descriptor(vmem_bytes: int = 64 << 20) -> TargetDescriptor:
    return TargetDescriptor(
        backend="mock_tpu",
        architecture="tpu_v5p",
        parallel_units=2,
        memory_spaces={
            "hbm": MemorySpace(
                name="hbm",
                capacity_bytes=None,
                persistent_across_ops=True,
                supported_layouts=("tiled_8x128", "row_major"),
                alignment_bytes=128,
            ),
            "vmem": MemorySpace(
                name="vmem",
                capacity_bytes=vmem_bytes,
                persistent_across_ops=True,
                supported_layouts=("tiled_8x128", "tiled_128x128"),
                alignment_bytes=128,
            ),
        },
        capabilities=frozenset({"mxu_128x128", "vpu_8x128", "async_dma", "splash_attention"}),
        min_buffer_alignment_bytes=128,
        max_threads_per_unit=1,
    )


class _MockTpuProvider:
    """Minimal TPU provider placing intermediate activations in persistent VMEM."""

    provider_name = "mock_tpu_pallas"

    def get_candidates(self, region, target, policy):
        if not region.tensor_programs:
            return CandidateSet((), ())
        program = region.tensor_programs[0]
        in_layouts = {
            load.value_id: TensorLayout(
                dtype=load.dtype,
                axes=load.axes,
                strides=load.strides,
                alignment_bytes=128,
                shape=load.source_shape,
                memory_space="vmem",
            )
            for load in program.loads
        }
        out_axes = tuple(
            d.axis for d in program.iteration_domains if d.axis not in program.reduction_axes
        ) or ("o0",)
        out_shape = program.store.shape or (1,)
        out_strides = program.store.strides or (1,)
        out_layouts = {
            program.store.value_id: TensorLayout(
                dtype=program.store.dtype,
                axes=out_axes[: len(out_shape)],
                strides=out_strides,
                alignment_bytes=128,
                shape=out_shape,
                memory_space="vmem",
            )
        }
        tile_shape = tuple(min(dim, 128) for dim in out_shape)
        config = BodyConfig(
            provider=self.provider_name,
            name=f"tpu_{program.family}",
            semantic=SemanticContract(
                operation_family=program.family,
                source_op_ids=region.source_op_ids,
                numerical_policy=policy.numerical_policy,
                expression_hooks=(),
                access_effects=access_effects(program),
                semantics=region.semantics,
            ),
            layouts=LayoutContract(inputs=in_layouts, outputs=out_layouts),
            tiles=TileContract(
                cta_shape=tile_shape,
                cluster_shape=(1, 1),
                work_partition="mxu_vpu_tile",
                mma_family="mxu_128x128" if program.family == "contraction" else None,
                reduction_tile=(128,),
            ),
            participants=ParticipantContract(
                participating_threads=1,
                waiting_threads=1,
                warp_roles=("tpu_scalar_core",),
                registers_per_thread=0,
            ),
            pipeline=PipelineContract(
                stage_count=2,
                barriers=("dma_sem",),
                async_operations=("async_dma",),
                drain_rule="dma_wait before next MXU/VPU step",
            ),
            scratch=ScratchContract(owner="core", size_bytes=0, alignment_bytes=128, memory_space="vmem"),
            completion=CompletionContract(
                outputs_ready="vmem tile stored",
                scratch_reusable="dma_sem released",
                register_fragments="none",
            ),
            evidence=ResourceEvidence(
                measured=False, source="mock_tpu", revision="1", resources={}, measurements={}
            ),
            memory=MemoryContract(
                inplace_output_accumulation=False,
                preferred_output_space="vmem",
            ),
        )
        return CandidateSet((config,), ())

    def emit(self, program, config, *, workers=None):
        raise NotImplementedError

    def widen(self, program, config, threads):
        return config


@dataclass
class _MockTpuBackend:
    name: str = "mock_tpu"
    architectures: frozenset[str] = frozenset({"tpu_v5p"})
    device_types: frozenset[str] = frozenset({"xla"})
    preserved_block_masks: int = 0

    def can_auto_compile(self, example_inputs):
        return False

    def input_device(self, example_inputs):
        return torch.device("cpu")

    def default_device_name(self):
        return None

    def probe_target(self, device):
        return _tpu_descriptor()

    def target_facts_for(self, architecture, **facts):
        return _tpu_descriptor(vmem_bytes=facts.get("vmem_bytes", 64 << 20))

    def cache_key_data(self, target=None):
        return {"backend": "mock_tpu", "pallas": "mock-1"}

    def doctor_checks(self, required):
        return []

    def fx_device_context(self, graph):
        return contextlib.nullcontext()

    def prepare_fx_graph(self, graph_module, example_inputs):
        # TPU SplashAttention preserves flex BlockMask indices (no CUDA pruning!).
        self.preserved_block_masks += 1

    def providers(self, target):
        return (_MockTpuProvider(),)

    def launch_options(self, graph, target, table_launch, device_profile=None, *, kv_valid_length=None):
        return None

    def autotune_options(self, graph, target, policy, example_inputs=()):
        return ()

    def option_variants(self, target, options, graph, workers):
        return ()

    def describe_work(self, program, config, ctx):
        return None

    def device_profile(self, target):
        return None

    def should_autotune(self, graph, target, policy, *, requested=None):
        return False

    def map_plan(self, plan, device_profile, kv_valid_length=None):
        return plan

    def update_emitted_plan(self, plan, generated):
        return plan

    def projected_leaf_memory_bytes(self, plan):
        return plan.storage.bytes_for_space("vmem")

    def projected_selection_memory_bytes(self, selection):
        return 0

    def estimate_margin(self):
        return 0.05

    def emit(self, plan, output_dir, *, table=True):
        edges = derive_sync_edges(plan.selection, plan.dependencies)
        lines = [
            f"# Pallas/Mosaic program for {plan.target.architecture}",
            f"# steps={len(plan.phases)} sync_edges={len(edges)} vmem_bytes={plan.storage.bytes_for_space('vmem')} hbm_bytes={plan.storage.bytes_for_space('hbm')}",
        ]
        for phase in plan.phases:
            lines.append(f"step_{phase.index}: {phase.body.name}({phase.region_id})")
        source = "\n".join(lines) + "\n"
        out_dir = Path(output_dir) if output_dir is not None else Path("/tmp")
        return GeneratedKernelModule(
            source=source,
            module_name="mock_tpu_kernel",
            source_path=out_dir / "mock_tpu.py",
            source_map_path=out_dir / "mock_tpu.json",
            source_map=(),
            launch=LaunchMetadata(
                kernel_name="mock_tpu_kernel",
                launch_function_name="launch",
                grid_size=plan.launch.grid_size,
                threads_per_block=plan.launch.threads_per_block,
                cooperative=True,
                shared_memory_bytes=plan.storage.bytes_for_space("vmem"),
                architecture=plan.launch.architecture,
                arguments=(),
                work_iterators=(),
                tensors=(),
                phases=(),
                launch_policy="tpu_pallas_persistent",
            ),
        )


def test_llama_block_compiles_cleanly_through_tpu_backend_with_persistent_vmem(tmp_path):
    backend = _MockTpuBackend()
    register_backend(backend)
    try:
        model = _MiniLlamaBlock().eval()
        x = torch.randn(1, 16, 128, dtype=torch.bfloat16)
        torch._dynamo.reset()
        cap = make_backend(mode="prefill", compile_kernel=False, cache=False)
        with torch.no_grad():
            torch.compile(model, backend=cap, fullgraph=True, dynamic=False)(x)
        prepared = cap.megabake_last_prepared

        # Pure target-agnostic pipeline: import -> lower -> regions -> plan -> schedule -> memory -> emit
        graph = form_regions(lower_semantics(import_fx(prepared.graph, prepared.context)))

        # 1) Generous 64 MiB VMEM: every intermediate stays resident in persistent VMEM!
        tpu_64m = _tpu_descriptor(vmem_bytes=64 << 20)
        selection = select_bodies(graph, tpu_64m, SelectionPolicy(mode="prefill"))
        assert selection.report.complete
        assert all(s.body.provider == "mock_tpu_pallas" for s in selection.selections)

        deps = derive_dependencies(selection)
        sync_edges = derive_sync_edges(selection, deps)
        assert len(sync_edges) > 0

        schedule = make_phase_schedule(selection, deps, worker_count=tpu_64m.worker_count)
        plan = assign_storage(schedule)
        verify_plan(plan)

        assert plan.storage.bytes_for_space("vmem") > 0
        assert plan.storage.bytes_for_space("hbm") == 0
        assert plan.storage.spaces == ("vmem",)

        generated = emit_cute(plan, tmp_path)
        assert generated.launch.launch_policy == "tpu_pallas_persistent"
        assert "Pallas/Mosaic program for tpu_v5p" in generated.source

        # 2) Tight VMEM (8 KiB): memory.py automatically spills excess buffers to HBM!
        tpu_tiny = _tpu_descriptor(vmem_bytes=8 * 1024)
        sel_tiny = select_bodies(graph, tpu_tiny, SelectionPolicy(mode="prefill"))
        sched_tiny = make_phase_schedule(sel_tiny, derive_dependencies(sel_tiny), worker_count=2)
        plan_tiny = assign_storage(sched_tiny)
        verify_plan(plan_tiny)
        assert plan_tiny.storage.bytes_for_space("vmem") <= 8 * 1024
        assert plan_tiny.storage.bytes_for_space("hbm") > 0
    finally:
        unregister_backend("mock_tpu")
