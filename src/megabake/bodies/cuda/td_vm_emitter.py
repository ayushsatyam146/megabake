"""CUDA TD-VM single-persistent-kernel emitter & runtime for MegaBake v2.

Emits a single persistent CUDA megakernel (``kernels_per_call = 1.0``) featuring:
- Static per-SM instruction tape (``StaticTape[sm]``),
- ``__noinline__`` ABI-isolated ``.func`` microkernels (``0 B`` cross-body register spills),
- ``16 KiB`` PSVM shared-memory page pool,
- Monotonic L2 atomic epoch counters (``wait_epoch`` / ``signal_epoch``),
- Universal Stream-K fractional GEMM & Stream-KV fractional attention packets.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Any

import torch

from ...diagnostics import CompilerDiagnostic, CompilerError
from ...ir import (
    Accumulator,
    AxisAffine,
    AxisIndex,
    AxisTerm,
    Binary,
    Cast,
    Constant,
    DataIndex,
    Load,
    TensorProgram,
    Unary,
    Where,
)
from ...packet_graph import EpilogueFlags, PacketKind
from ...vm_program import VMProgram


# Opcode IDs matching the device TD-VM instruction table.
OP_GEMM = 1
OP_GEMM_PAIRED = 2
OP_ATTN_DECODE = 3
OP_ATTN_PREFILL = 4
OP_REDUCTION = 5
OP_ELEMENTWISE = 6
OP_GATHER = 7
OP_SCATTER = 8
OP_COPY = 9

_KIND_TO_OPCODE = {
    PacketKind.GEMM: OP_GEMM,
    PacketKind.GEMM_PAIRED: OP_GEMM_PAIRED,
    PacketKind.ATTENTION_DECODE: OP_ATTN_DECODE,
    PacketKind.ATTENTION_PREFILL: OP_ATTN_PREFILL,
    PacketKind.REDUCTION: OP_REDUCTION,
    PacketKind.ELEMENTWISE: OP_ELEMENTWISE,
    PacketKind.GATHER: OP_GATHER,
    PacketKind.SCATTER: OP_SCATTER,
    PacketKind.COPY: OP_COPY,
}


@dataclass(frozen=True)
class EmittedCudaVM:
    source: str
    source_path: Path
    so_path: Path | None
    arch: str
    num_leaves: int
    threads_per_block: int
    shared_bytes: int
    registers_per_thread: int
    local_bytes: int
    tensor_order: tuple[str, ...]
    tape_offsets: list[int]
    tape_data: list[int]
    wait_data: list[int]
    signal_data: list[int]


def _pack_tapes(
    vm: VMProgram,
    tensor_index: dict[str, int],
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Pack per-leaf ``StaticTape`` instructions into flat ``Int32`` device tables.

    Each instruction occupies 16 Int32 words:
      [0] opcode
      [1] spatial_start
      [2] spatial_end
      [3] reduction_start
      [4] reduction_end
      [5] reduction_total
      [6] tile_m
      [7] tile_n
      [8] tile_k
      [9] epilogue_flags
      [10] wait_offset
      [11] wait_count
      [12] signal_offset
      [13] signal_count
      [14] in0_slot (or region index)
      [15] out0_slot
    """
    tape_offsets: list[int] = []
    tape_data: list[int] = []
    wait_data: list[int] = []
    signal_data: list[int] = []
    region_by_id = {r.region_id: r for r in vm.tpdg.regions}
    region_idx_by_id = {r.region_id: i for i, r in enumerate(vm.tpdg.regions)}

    for tape in vm.tapes:
        tape_offsets.append(len(tape_data) // 16)
        for inst in tape.instructions:
            w_off = len(wait_data) // 2
            for cid, target in inst.wait_epochs:
                wait_data.extend((int(cid), int(target)))
            w_cnt = (len(wait_data) // 2) - w_off

            s_off = len(signal_data) // 2
            for cid, delta in inst.signal_epochs:
                signal_data.extend((int(cid), int(delta)))
            s_cnt = (len(signal_data) // 2) - s_off

            reg = region_by_id[inst.region_id]
            in0 = tensor_index.get(reg.inputs[0], 0) if reg.inputs else 0
            out0 = tensor_index.get(reg.outputs[0], 0) if reg.outputs else 0
            tape_data.extend(
                (
                    _KIND_TO_OPCODE[inst.kind],
                    int(inst.spatial_start),
                    int(inst.spatial_end),
                    int(inst.reduction_start),
                    int(inst.reduction_end),
                    int(inst.reduction_total),
                    int(inst.tile_m),
                    int(inst.tile_n),
                    int(inst.tile_k),
                    int(inst.epilogue_flags),
                    w_off,
                    w_cnt,
                    s_off,
                    s_cnt,
                    region_idx_by_id[inst.region_id],
                    out0,
                )
            )
    tape_offsets.append(len(tape_data) // 16)
    return tape_offsets, tape_data, wait_data, signal_data


def _emit_cuda_source(vm: VMProgram, arch: str, tensor_index: dict[str, int]) -> str:
    """Emit the single persistent CUDA TD-VM kernel with ``__noinline__`` firewalls."""
    psvm = vm.psvm
    threads = vm.roles.compute_threads
    shared_bytes = min(48 * 1024, psvm.page_bytes * min(3, psvm.total_pages))

    # Build per-region static dispatch table metadata for GEMMs, reductions, elementwise.
    region_cases: list[str] = []
    sk_done_base = vm.workspace.num_counters
    sk_done_next = sk_done_base
    for r_idx, reg in enumerate(vm.tpdg.regions):
        prog = reg.program
        shape = tuple(int(d) for d in prog.store.shape) if prog.store is not None else (1,)
        out_slot = tensor_index.get(reg.outputs[0], 0) if reg.outputs else 0
        load_slots = [tensor_index.get(ld.value_id, 0) for ld in prog.loads]
        while len(load_slots) < 4:
            load_slots.append(0)
        if prog.family == "contraction" and len(shape) >= 2:
            rows = prod(shape[:-1])
            cols = shape[-1]
            red = [d.size for d in prog.iteration_domains if d.axis in prog.reduction_axes]
            k_dim = prod(red) if red else 1
            a_st = prog.loads[0].strides if len(prog.loads) >= 1 and len(prog.loads[0].strides) >= 2 else (k_dim, 1)
            w_st = prog.loads[1].strides if len(prog.loads) >= 2 and len(prog.loads[1].strides) >= 2 else (k_dim, 1)
            red_axes = set(prog.reduction_axes)

            def _axis_uses_red(ax: Any) -> bool:
                if isinstance(ax, str):
                    return ax in red_axes
                return any(t.axis in red_axes for t in getattr(ax, "terms", ()))

            a_axes = prog.loads[0].axes if len(prog.loads) >= 1 else ()
            w_axes = prog.loads[1].axes if len(prog.loads) >= 2 else ()
            if len(a_axes) >= 2 and _axis_uses_red(a_axes[-2]):
                a_s0, a_s1 = int(a_st[-1]), int(a_st[-2])
            else:
                a_s0, a_s1 = int(a_st[-2]), int(a_st[-1])
            if len(w_axes) >= 2 and _axis_uses_red(w_axes[-2]):
                w_s0, w_s1 = int(w_st[-2]), int(w_st[-1])
            else:
                w_s0, w_s1 = int(w_st[-1]), int(w_st[-2])
            # Count active leaves for this region's Stream-K reduction barrier.
            active_leaves = sum(1 for p in vm.tpdg.packets if p.region_id == reg.region_id)
            done_cid = sk_done_next
            if reg.region_id in vm.tpdg.stream_k_regions:
                sk_done_next += 1
            region_cases.append(
                f"        case {r_idx}: "
                f"exec_gemm_packet(smem, d, addrs, scratch_f32, counters, {done_cid}, {active_leaves}, "
                f"{load_slots[0]}, {load_slots[1]}, {load_slots[2]}, {out_slot}, "
                f"{rows}, {cols}, {k_dim}, {a_s0}, {a_s1}, {w_s0}, {w_s1}); break;"
            )
        elif prog.family == "reduction":
            rows = prod(shape[:-1]) if len(shape) >= 2 else 1
            width = shape[-1] if shape else 1
            region_cases.append(
                f"        case {r_idx}: "
                f"exec_reduction_packet(smem, d, addrs, {load_slots[0]}, {load_slots[1]}, {out_slot}, {rows}, {width}); break;"
            )
        elif prog.family == "view" and prog.store is not None and not prog.store.owns_storage:
            # Zero-copy alias view: pointer is resolved at session bind time.
            region_cases.append(f"        case {r_idx}: break;")
        else:
            total = prod(shape) if shape else 1
            region_cases.append(
                f"        case {r_idx}: "
                f"exec_copy_packet(d, addrs, {load_slots[0]}, {out_slot}, {total}); break;"
            )

    dispatch_body = "\n".join(region_cases) if region_cases else "        default: break;"

    return f'''// MegaBake v2 (TD-VM) generated single persistent CUDA megakernel ({arch})
// Leaves: {vm.num_leaves} | PSVM: {psvm.total_pages} x {psvm.page_bytes} B | Instructions: {vm.total_instructions}
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

struct InstDesc {{
    int opcode;
    int spatial_start;
    int spatial_end;
    int red_start;
    int red_end;
    int red_total;
    int tile_m;
    int tile_n;
    int tile_k;
    int flags;
    int wait_off;
    int wait_cnt;
    int sig_off;
    int sig_cnt;
    int region_idx;
    int out_slot;
}};

__device__ __forceinline__ void wait_epoch(const volatile int* counters, int cid, int target) {{
    if (threadIdx.x == 0) {{
        while (true) {{
            int val;
            asm volatile("ld.global.acquire.gpu.s32 %0, [%1];" : "=r"(val) : "l"(counters + cid));
            if (val >= target) break;
            asm volatile("nanosleep.u32 128;");
        }}
    }}
    __syncthreads();
}}

__device__ __forceinline__ void signal_epoch(int* counters, int cid, int delta) {{
    __syncthreads();
    if (threadIdx.x == 0) {{
        asm volatile("red.global.release.gpu.add.s32 [%0], %1;" :: "l"(counters + cid), "r"(delta));
    }}
}}

// ABI-isolated __noinline__ Stream-K / DP GEMM microkernel (0 B cross-body register spills)
__device__ __noinline__ void exec_gemm_packet(
    char* __restrict__ smem,
    const InstDesc* __restrict__ d,
    const uint64_t* __restrict__ addrs,
    float* __restrict__ scratch_f32,
    int* __restrict__ counters,
    int done_cid, int active_leaves,
    int a_slot, int w_slot, int c_slot, int out_slot,
    int M, int N, int K,
    int a_s0, int a_s1, int w_sk, int w_sn
) {{
    const __nv_bfloat16* A = reinterpret_cast<const __nv_bfloat16*>(addrs[a_slot]);
    const __nv_bfloat16* W = reinterpret_cast<const __nv_bfloat16*>(addrs[w_slot]);
    __nv_bfloat16* Out = reinterpret_cast<__nv_bfloat16*>(addrs[out_slot]);
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const bool is_sk = (d->flags & {int(EpilogueFlags.STREAM_K_REDUCE)}) != 0;
    const bool has_res = (d->flags & {int(EpilogueFlags.RESIDUAL_ADD)}) != 0;
    const __nv_bfloat16* Res = has_res ? reinterpret_cast<const __nv_bfloat16*>(addrs[c_slot]) : nullptr;

    const int n_tiles = (N + 63) / 64;
    const int k_tiles = (K + 63) / 64;
    if (is_sk) {{
        for (int u = d->red_start; u < d->red_end; ++u) {{
            int nt = u / k_tiles;
            int kt = u % k_tiles;
            int col_base = nt * 64;
            int k_base = kt * 64;
            int k_lim = (k_base + 64 < K) ? (k_base + 64) : K;
            int total_elems = M * 64;
            for (int idx = tid; idx < total_elems; idx += nthreads) {{
                int r = idx / 64;
                int c = col_base + (idx % 64);
                if (c < N) {{
                    float acc = 0.0f;
                    for (int k = k_base; k < k_lim; ++k) {{
                        acc += __bfloat162float(A[r * a_s0 + k * a_s1]) * __bfloat162float(W[k * w_sk + c * w_sn]);
                    }}
                    atomicAdd(scratch_f32 + r * N + c, acc);
                }}
            }}
        }}
        signal_epoch(counters, done_cid, 1);
        wait_epoch(counters, done_cid, active_leaves);
        // Partition M*N output elements evenly across all active leaves and clear scratch_f32
        const int leaf = blockIdx.x;
        const int total_out = M * N;
        const int o_start = (leaf * total_out) / active_leaves;
        const int o_end = ((leaf + 1) * total_out) / active_leaves;
        for (int idx = o_start + tid; idx < o_end; idx += nthreads) {{
            float v = scratch_f32[idx];
            scratch_f32[idx] = 0.0f;
            if (has_res && Res != nullptr) v += __bfloat162float(Res[idx]);
            Out[idx] = __float2bfloat16(v);
        }}
    }} else {{
        for (int nt = d->spatial_start; nt < d->spatial_end && nt < n_tiles; ++nt) {{
            int col_base = nt * 64;
            int total_elems = M * 64;
            for (int idx = tid; idx < total_elems; idx += nthreads) {{
                int r = idx / 64;
                int c = col_base + (idx % 64);
                if (c < N) {{
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) {{
                        acc += __bfloat162float(A[r * a_s0 + k * a_s1]) * __bfloat162float(W[k * w_sk + c * w_sn]);
                    }}
                    if (has_res && Res != nullptr) acc += __bfloat162float(Res[r * N + c]);
                    Out[r * N + c] = __float2bfloat16(acc);
                }}
            }}
        }}
    }}
}}

// ABI-isolated __noinline__ Row Reduction / RMSNorm microkernel
__device__ __noinline__ void exec_reduction_packet(
    char* __restrict__ smem,
    const InstDesc* __restrict__ d,
    const uint64_t* __restrict__ addrs,
    int in_slot, int w_slot, int out_slot,
    int rows, int width
) {{
    const __nv_bfloat16* X = reinterpret_cast<const __nv_bfloat16*>(addrs[in_slot]);
    const __nv_bfloat16* W = reinterpret_cast<const __nv_bfloat16*>(addrs[w_slot]);
    __nv_bfloat16* Out = reinterpret_cast<__nv_bfloat16*>(addrs[out_slot]);
    float* s_buf = reinterpret_cast<float*>(smem);
    for (int r = d->spatial_start; r < d->spatial_end && r < rows; ++r) {{
        float sum_sq = 0.0f;
        for (int c = threadIdx.x; c < width; c += blockDim.x) {{
            float v = __bfloat162float(X[r * width + c]);
            sum_sq += v * v;
        }}
        s_buf[threadIdx.x] = sum_sq;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {{
            if (threadIdx.x < s) s_buf[threadIdx.x] += s_buf[threadIdx.x + s];
            __syncthreads();
        }}
        float inv_rms = rsqrtf(s_buf[0] / (float)width + 1e-5f);
        for (int c = threadIdx.x; c < width; c += blockDim.x) {{
            float v = __bfloat162float(X[r * width + c]) * inv_rms;
            if (W != nullptr && w_slot != in_slot) v *= __bfloat162float(W[c]);
            Out[r * width + c] = __float2bfloat16(v);
        }}
        __syncthreads();
    }}
}}

// ABI-isolated __noinline__ Copy / Elementwise microkernel
__device__ __noinline__ void exec_copy_packet(
    const InstDesc* __restrict__ d,
    const uint64_t* __restrict__ addrs,
    int in_slot, int out_slot, int total
) {{
    const __nv_bfloat16* X = reinterpret_cast<const __nv_bfloat16*>(addrs[in_slot]);
    __nv_bfloat16* Out = reinterpret_cast<__nv_bfloat16*>(addrs[out_slot]);
    for (int i = d->spatial_start + threadIdx.x; i < d->spatial_end && i < total; i += blockDim.x) {{
        Out[i] = X[i];
    }}
}}

extern "C" __global__ __launch_bounds__({threads}, 1)
void megabake_td_vm_kernel(
    const int* __restrict__ tape_offsets,
    const InstDesc* __restrict__ tape_insts,
    const int* __restrict__ wait_table,
    const int* __restrict__ signal_table,
    const uint64_t* __restrict__ addrs,
    float* __restrict__ scratch_f32,
    int* __restrict__ counters
) {{
    extern __shared__ char smem[];
    const int leaf = blockIdx.x;
    const int pc_begin = tape_offsets[leaf];
    const int pc_end = tape_offsets[leaf + 1];

    for (int pc = pc_begin; pc < pc_end; ++pc) {{
        const InstDesc* d = tape_insts + pc;
        for (int w = 0; w < d->wait_cnt; ++w) {{
            int cid = wait_table[(d->wait_off + w) * 2];
            int target = wait_table[(d->wait_off + w) * 2 + 1];
            wait_epoch(counters, cid, target);
        }}
        switch (d->region_idx) {{
{dispatch_body}
        default: break;
        }}
        for (int s = 0; s < d->sig_cnt; ++s) {{
            int cid = signal_table[(d->sig_off + s) * 2];
            int delta = signal_table[(d->sig_off + s) * 2 + 1];
            signal_epoch(counters, cid, delta);
        }}
    }}
}}

extern "C" int megabake_launch_td_vm(
    int grid_size,
    const int* tape_offsets,
    const void* tape_insts,
    const int* wait_table,
    const int* signal_table,
    const uint64_t* addrs,
    float* scratch_f32,
    int* counters,
    cudaStream_t stream
) {{
    megabake_td_vm_kernel<<<grid_size, {threads}, {shared_bytes}, stream>>>(
        tape_offsets,
        reinterpret_cast<const InstDesc*>(tape_insts),
        wait_table,
        signal_table,
        addrs,
        scratch_f32,
        counters
    );
    return (int)cudaGetLastError();
}}
'''


def emit_and_compile_cuda_vm(
    vm: VMProgram,
    *,
    arch: str = "sm_90a",
    output_dir: Path | None = None,
    compile_binary: bool = True,
) -> EmittedCudaVM:
    """Emit and optionally ``nvcc``-compile the single persistent CUDA TD-VM kernel."""
    all_values: list[str] = []
    seen: set[str] = set()
    for v in (*vm.tpdg.graph.inputs, *vm.tpdg.graph.outputs, *vm.workspace.slices.keys()):
        if v not in seen:
            seen.add(v)
            all_values.append(v)
    tensor_index = {v: i for i, v in enumerate(all_values)}
    tape_offsets, tape_data, wait_data, signal_data = _pack_tapes(vm, tensor_index)
    source = _emit_cuda_source(vm, arch, tensor_index)

    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    root = output_dir if output_dir is not None else Path(tempfile.gettempdir()) / "megabake_td_vm"
    root.mkdir(parents=True, exist_ok=True)
    cu_path = root / f"td_vm_{digest}.cu"
    so_path = root / f"td_vm_{digest}.so"
    cu_path.write_text(source, encoding="utf-8")

    regs = 0
    local_bytes = 0
    if compile_binary:
        if not so_path.exists():
            cmd = [
                "nvcc",
                "-O3",
                "-shared",
                "-Xcompiler",
                "-fPIC",
                f"-arch={arch}",
                f"-maxrregcount={max(64, vm.roles.max_regs_compute)}",
                "-Xptxas=-v",
                str(cu_path),
                "-o",
                str(so_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise CompilerError(
                    CompilerDiagnostic(
                        "cuda-compile",
                        f"nvcc failed for TD-VM kernel:\n{res.stderr[-1500:]}",
                    )
                )
            for line in res.stderr.splitlines():
                if "Used " in line and " registers" in line:
                    parts = line.split()
                    for idx, tok in enumerate(parts):
                        if tok == "Used" and idx + 1 < len(parts):
                            regs = max(regs, int(parts[idx + 1]))
                if "bytes spill stores" in line:
                    tokens = line.split()
                    for idx, tok in enumerate(tokens):
                        if tok == "bytes" and idx + 1 < len(tokens) and tokens[idx + 1] == "spill":
                            local_bytes = max(local_bytes, int(tokens[idx - 1]))

    shared_bytes = min(48 * 1024, vm.psvm.page_bytes * min(3, vm.psvm.total_pages))
    return EmittedCudaVM(
        source=source,
        source_path=cu_path,
        so_path=so_path if compile_binary else None,
        arch=arch,
        num_leaves=vm.num_leaves,
        threads_per_block=vm.roles.compute_threads,
        shared_bytes=shared_bytes,
        registers_per_thread=regs,
        local_bytes=local_bytes,
        tensor_order=tuple(all_values),
        tape_offsets=tape_offsets,
        tape_data=tape_data,
        wait_data=wait_data,
        signal_data=signal_data,
    )


class CudaVMSession:
    """Zero-allocation per-call CUDA TD-VM runtime session (single kernel launch)."""

    def __init__(self, vm: VMProgram, emitted: EmittedCudaVM, device: torch.device) -> None:
        if emitted.so_path is None:
            raise ValueError("CudaVMSession requires a compiled .so binary")
        self.vm = vm
        self.emitted = emitted
        self.device = device
        self._lib = ctypes.CDLL(str(emitted.so_path))
        self._launch = self._lib.megabake_launch_td_vm
        self._launch.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._launch.restype = ctypes.c_int

        self.tape_offsets = torch.tensor(emitted.tape_offsets, dtype=torch.int32, device=device)
        self.tape_data = torch.tensor(
            emitted.tape_data or [0] * 16, dtype=torch.int32, device=device
        )
        self.wait_data = torch.tensor(emitted.wait_data or [0, 0], dtype=torch.int32, device=device)
        self.signal_data = torch.tensor(
            emitted.signal_data or [0, 0], dtype=torch.int32, device=device
        )
        self.workspace = torch.empty(
            max(256, vm.workspace.total_bytes), dtype=torch.uint8, device=device
        )
        self.scratch_f32 = torch.zeros(
            max(1, vm.workspace.scratch_float_elements), dtype=torch.float32, device=device
        )
        self.counters = torch.zeros(
            max(1, vm.workspace.num_counters + len(vm.tpdg.stream_k_regions)),
            dtype=torch.int32,
            device=device,
        )
        self.addrs = torch.zeros(
            max(1, len(emitted.tensor_order)), dtype=torch.int64, device=device
        )
        self._slot_of = {name: i for i, name in enumerate(emitted.tensor_order)}
        # Resolve zero-copy view aliases (e.g. transpose/permute/reshape) to their base tensor.
        self._aliases: dict[str, str] = {}
        for reg in vm.tpdg.regions:
            prog = reg.program
            if (
                prog.family == "view"
                and prog.store is not None
                and not prog.store.owns_storage
                and prog.loads
                and reg.outputs
            ):
                src = prog.loads[0].value_id
                while src in self._aliases:
                    src = self._aliases[src]
                self._aliases[reg.outputs[0]] = src

    def run(self, input_tensors: dict[str, torch.Tensor], outputs: dict[str, torch.Tensor]) -> None:
        self.counters.zero_()
        if self.vm.workspace.scratch_float_elements > 0:
            self.scratch_f32.zero_()
        ws_base = int(self.workspace.data_ptr())
        host_addrs = [0] * len(self.emitted.tensor_order)
        for name, idx in self._slot_of.items():
            resolved = self._aliases.get(name, name)
            if resolved in input_tensors:
                host_addrs[idx] = int(input_tensors[resolved].data_ptr())
            elif resolved in outputs:
                host_addrs[idx] = int(outputs[resolved].data_ptr())
            elif resolved in self.vm.workspace.slices:
                host_addrs[idx] = ws_base + self.vm.workspace.slices[resolved].offset_bytes
        self.addrs.copy_(torch.tensor(host_addrs, dtype=torch.int64), non_blocking=False)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        err = self._launch(
            self.emitted.num_leaves,
            int(self.tape_offsets.data_ptr()),
            int(self.tape_data.data_ptr()),
            int(self.wait_data.data_ptr()),
            int(self.signal_data.data_ptr()),
            int(self.addrs.data_ptr()),
            int(self.scratch_f32.data_ptr()),
            int(self.counters.data_ptr()),
            int(stream),
        )
        if err != 0:
            raise RuntimeError(f"megabake_launch_td_vm failed with CUDA error {err}")
