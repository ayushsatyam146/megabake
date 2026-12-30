# MegaBake Architecture

**MegaBake compiles unmodified PyTorch inference graphs into a single persistent megakernel—eliminating kernel-launch gaps, intermediate HBM round-trips, and idle compute units—while keeping the core compiler 100% hardware-agnostic.**

Every hardware-specific concept (NVIDIA CUDA, CuTe DSL, SM generations, warps, CTAs, TMA, WGMMA, device calibration, cost modeling, persistent CTA scheduling, and CUDA Graphs) is strictly isolated inside `src/megabake/backends/<target>/`, with pure target DSL kernel bodies under `src/megabake/backends/<target>/bodies/`. Everything outside `backends/<target>/` operates purely on tensor mathematics, semantic regions, abstract memory spaces, and point-to-point dependency edges—so bringing in a radically different accelerator such as a **TPU** (systolic MXUs, persistent 2D-tiled VMEM, async DMA semaphores) requires adding a new backend package under `backends/tpu/` and **zero changes** to the core compiler.

---

## 1. Design Principles & Non-Negotiable Invariants

1. **The captured PyTorch graph is the sole source of truth.** Models run unmodified through `torch.compile(model, backend="megabake")`. No model monkeypatching, no hardcoded model-name branches, and no silent precision rewrites: explicit source casts, mutations, and aliases are preserved verbatim.
2. **Strict hardware isolation (`backends/<target>/` boundary).** No module outside `src/megabake/backends/<target>/` may import a vendor library (`cuda`, `cutlass`, `triton`, `quack`, `flash_attn`, `torch.cuda`), reference an architecture literal (`sm90a`, `quack_sm90`), or assume SIMT threads/warps/CTAs. Pure kernel bodies under `backends/<target>/bodies/` contain only DSL emitters and never import backend planning/runtime/codegen infrastructure. Automated AST guardrails in `tests/unit/test_hardware_isolation.py` and the end-to-end mock TPU test in `tests/unit/test_tpu_backend_isolation.py` enforce this on every run.
3. **Zero `os.environ` or magic hardware constants in the core compiler.** All core compilation choices come from typed target descriptors (`TargetDescriptor`, `MemorySpace`), explicit options, and target-owned autotuning/cost models—never hidden environment variables or model-specific thresholds. All CUDA env knobs are read exclusively through `backends/cuda/config.py`.
4. **Generic coverage first, semantic fusion as an optimization.** Every core ATen op lowers into a small, closed `TensorProgram` IR (`elementwise`, `reduction`, `contraction`, `view`, `copy`, `gather`, `scatter`, `pad`) followed by algebraic canonicalization (`canonicalize.py`). Named semantic matchers (`RMSNorm`, `Rope`, `Attention`, `GemmEpilogue`, `TileBlock`) fuse hot patterns without ever being required for correctness.
5. **Memory safety by construction.** Inter-op buffer reuse is computed from proven phase lifetimes across declared `MemorySpace`s (`memory.py`), and any target-level barrier elision (such as Hopper L0 atomic turnstiles) MUST pass core `safety.verify_barrier_elisions` (`PhysicalWorkspaceAnalyzer`) so no write-after-read (WAR) race can slip past allocation.

---

## 2. System Overview & Module Map

```mermaid
flowchart TD
    subgraph Core["Target-Agnostic Core Compiler (src/megabake/ outside backends/<target>/)"]
        S1["1. Capture & Parameter Hoisting (frontend.py, hoist.py, fx_aliases.py)"]
        S2["2. Graph Import, IR, Verification & Canonicalization (graph.py, ir.py, ir_verify.py, affine.py, canonicalize.py, lowering.py, flex_lowering.py)"]
        S3["3. Semantic Region Recognition (regions.py, ops/*)"]
        S4["4. Body Selection & Pareto Search (planner.py, plan.py, search.py)"]
        S5["5. Dependency DAG, Multi-Space Memory & Safety (schedule.py, memory.py, safety.py)"]
        S6["6. Driver, Cache, Verification & Binding (compiler.py, cache.py, binding.py, verification.py, codegen.py, runtime.py)"]

        S1 --> S2 --> S3 --> S4 --> S5 --> S6
    end

    subgraph Boundary["Target-Agnostic Contract (src/megabake/backends/)"]
        IF["interface.py (MemorySpace, TargetDescriptor, BodyPlan, SyncContract) | base.py (TargetBackend) | registry.py"]
    end

    subgraph CUDA["CUDA Target Backend (src/megabake/backends/cuda/)"]
        C1["backend.py, interface.py, config.py, platform.py, doctor.py, hardware/{devices/*.yaml,device,machine,calibration}.py"]
        C2["planning/{execution_ir,folds,turnstiles,costmodel,mapping,scheduler}.py + planning/autotune/{cache,probes,runner}.py"]
        C3["bodies/{writer,expr_emit,vector_emit,generic,tile_block}.py + bodies/{contraction,attention,sm80,sm90,sm100}/"]
        C4["codegen/{writer,ir,scratch,smem,passes,emitter}.py + runtime/{primitives,state,metadata,session,cudagraphs}.py"]
        C1 --> C2 --> C3 --> C4
    end

    subgraph TPU["Future TPU Backend (src/megabake/backends/tpu/)"]
        T1["TargetDescriptor (2 TensorCores, 64 MiB persistent VMEM + HBM)"]
        T2["Preserves BlockMask for SplashAttention + 2D tiled MXU/VPU bodies under backends/tpu/bodies/"]
        T3["Lowers DependencyPlan & SyncContracts to async HBM-VMEM DMAs + hardware semaphores"]
        T1 --> T2 --> T3
    end

    Core <--> Boundary
    Boundary <--> CUDA
    Boundary -.-> TPU
```

### Exact File Ownership

| Layer | Directory / Files | Responsibility | Hardware Knowledge? |
| --- | --- | --- | --- |
| **1. Capture & Hoisting** | `frontend.py`, `hoist.py`, `fx_aliases.py` | `torch.compile` Dynamo entry point, AOT/post-grad FX capture (`online_softmax=False`), static-shape guards, CSE, hoisting parameter-only math (`1 + w`, `-exp(A_log)`) into cached parameter inputs. | **None.** Delegates FX device context, target FX rewrites (e.g. CUDA `BlockMask` pruning), and graph replay (`wrap_execution`) to `TargetBackend`. |
| **2. IR, Canonicalization & Lowering** | `graph.py`, `ir.py`, `ir_verify.py`, `affine.py`, `canonicalize.py`, `lowering.py`, `flex_lowering.py` | `ComputeGraph` (`Value`, `Op`, typed `OpEffects` & `LoweringStatus`), canonical affine coordinate algebra (`affine.py`), IR operator traits (`BINARY_OP_TRAITS`/`UNARY_OP_TRAITS`), `TensorProgram` / `TileBlockProgram` / `SdpaProgram` / `FlexAttentionProgram` / `AttributeProgram` IR, structural verifiers (`ir_verify.py`), algebraic `canonicalize_graph` pass (constant folding, identities, domain-1 axis folding, view/Flex/TileBlock canonicalization, fixpoint DCE), and declarative ATen/prims + Flex subgraph lowerers. | **None.** Pure tensor math and explicit cast/rounding semantics. |
| **3. Semantic Regions** | `regions.py`, `ops/{matching,views,bounds,flex_mod,elementwise,prologue,norm,rope,gemm,attention,attention_eager,attention_prologues,tile_block_builder,tile_block,conv1d}.py` | Recognizes fusible semantic families (`TileBlock`, `RMSNorm`, `Rope`, `Attention` from SDPA/Flex/eager + absorbed `StaticCache` scatters + decode prologues, `GemmEpilogue` including paired `gate+up` & residual add, `ScalarChain`), using unified `ScalarExpression` bound solving (`ops/bounds.py`) and shared view/builder helpers. | **None.** Emits typed descriptors and verified `TensorProgram` / `TileBlockProgram`s. |
| **4. Planning & Selection** | `planner.py`, `plan.py`, `search.py` | Queries `backends.registry.get_candidates(region, target, policy)` to cover every graph op, builds tile grids, provides target-agnostic Pareto search (`search.py`), and coordinates bounded plan search (`search_plans`). | **None.** Delegates costing, `plan_target_execution`, on-chip memory projection, and autotuning to `TargetBackend`. |
| **5. Scheduling, Memory & Safety** | `schedule.py`, `memory.py`, `safety.py` | Computes exact SSA-aware RAW/WAR/WAW `DependencyPlan`, topological phase levels, small-interval folding, single sweep-line $O(W \log W)$ lifetime interval allocation across every persistent `MemorySpace` declared by `target` (`memory.py`), and target-agnostic barrier-elision verification (`safety.py`: `BarrierInterval`, `PhysicalWorkspaceAnalyzer`, `BarrierElisionSpec`, `verify_barrier_elisions`). | **None.** Operates on abstract `worker_count`, `MemorySpace`, and `SyncContract`. |
| **6. Orchestration & Cache** | `compiler.py`, `binding.py`, `verification.py`, `cache.py`, `codegen.py`, `runtime.py`, `accounting.py`, `diagnostics.py`, `doctor.py`, `main.py` | Compiles plans via `TargetBackend`, binds runtime inputs (`InputBinder`, `BoundMegakernel`), caches compiled artifacts via streaming SHA-256 over graph + target + `backend.cache_key_data()`, runs post-call cache-state & teacher-forced verification when tolerances require it, and admits/executes compiled programs. | **None.** Zero `os.environ`, zero CUDA calls, target-neutral `worker_count`/`threads_per_worker`/`scratch_bytes` fields. |
| **7. Target Boundary** | `backends/{__init__,interface,base,registry}.py` | Defines `MemorySpace`, `TargetDescriptor`, `TargetSpec` (Protocol), `BodyPlan` (single source of truth between planning and codegen), `SyncContract`, `BodyConfig`, `BodyProvider`, `TargetBackend`, `RuntimeSession`, and lazy target-backend discovery (`registry.py` scans `backends/<target>/backend.py` without importing CUDA until needed). | **None** across all four modules (enforced by `tests/unit/test_hardware_isolation.py`). |
| **8. CUDA Target Backend** | `backends/cuda/{backend,interface,config,platform,doctor}.py`, `hardware/{devices/*.yaml,device,machine,calibration}.py`, `planning/{execution_ir,folds,turnstiles,costmodel,mapping,scheduler}.py`, `planning/autotune/{cache,probes,runner}.py`, `codegen/{writer,ir,scratch,smem,passes,emitter}.py`, `runtime/{primitives,state,metadata,session,cudagraphs}.py` | Complete NVIDIA GPU backend: `TargetFacts` + `CudaTuningOptions` + CUDA `Generation`/`WorkContext`, centralized typed knob registry (`config.py`), calibrated `DeviceTree` & `MachineModel`, Hopper interval autotuner, typed persistent-CTA `CudaExecutionPlan` scheduler (`planning/{folds,turnstiles,scheduler}.py`, calling core `safety.verify_barrier_elisions` on all barrier elisions), unified SMEM planner (`codegen/smem.py`), mechanical `CodeWriter`-based CuTe codegen backed by `@cute.jit` control-flow primitives (`runtime/primitives.py`), `CudaRuntimeSession`, and a single direct-ring `torch.cuda.CUDAGraph` replay engine (`runtime/cudagraphs.py`) with clean non-graphed fallback. | **100% isolated here.** |
| **9. Pure CUDA Kernel Bodies** | `backends/cuda/bodies/{writer,expr_emit,vector_emit,generic,tile_block}.py`, `bodies/contraction/{gemm_common,provider,emit}.py`, `bodies/attention/{common,prologues,rope_prepass,decode,prefill}.py`, `bodies/sm80/`, `bodies/sm90/{quack_gemm,gemm,quack_table,flash_plan,flash_decode,flash_attention}.py`, `bodies/sm100/{cutlass_gemm,gemm,table}.py` | Pure CuTe DSL kernel body providers and emitters (warp-row GEMVs, Hopper TMA/WGMMA `QuackGemmSm90`, unified 8-warp `swap_qk` `FlashDecodeSm90`, tri-mode `TileBlock`, generic 128-bit maps/reductions, SM80/SM100 adapters). Zero imports from CUDA planning, codegen, or runtime orchestration. | **Pure target DSL bodies.** |

---

## 3. Core Abstractions That Make Any Accelerator First-Class

### 3.1 `MemorySpace` and `TargetDescriptor` (`backends/interface.py`)

Instead of assuming every accelerator is a CUDA GPU with flat HBM and transient per-CTA shared memory, a target describes its memory hierarchy and compute units explicitly:

```python
@dataclass(frozen=True)
class MemorySpace:
    name: str                                  # e.g. "hbm", "smem", "vmem", "cmem"
    capacity_bytes: int | None = None          # None for off-chip HBM; e.g. 64 MiB for TPU VMEM
    persistent_across_ops: bool = False        # False for CUDA SMEM; True for TPU VMEM/CMEM
    supported_layouts: tuple[str, ...] = ("row_major",)
    alignment_bytes: int = 16

@dataclass(frozen=True)
class TargetDescriptor:
    backend: str                               # "cuda" | "tpu" | ...
    architecture: str                          # "sm90a" | "tpu_v5p" | ...
    parallel_units: int                        # 132 SMs (H200) | 2 TensorCores (TPU v5p)
    memory_spaces: Mapping[str, MemorySpace]
    capabilities: frozenset[str]               # Opaque strings queried only by that target's providers
    min_buffer_alignment_bytes: int = 128
    max_threads_per_unit: int = 1
```

- **CUDA (`TargetFacts` in `backends/cuda/interface.py`)** implements the `TargetSpec` protocol and declares `parallel_units = multiprocessor_count` (e.g. `132` SMs on H200) with two spaces: `hbm` (`persistent_across_ops=True`) and `smem` (`capacity_bytes=228 KiB`, `persistent_across_ops=False`).
- **TPU (`TargetDescriptor`)** declares `parallel_units = 2` TensorCores with `hbm` (`persistent_across_ops=True`) and `vmem` (`capacity_bytes=64 MiB`, `persistent_across_ops=True`, `supported_layouts=("tiled_8x128", "tiled_128x128")`).
- **`memory.py`** inspects `target.persistent_on_chip_spaces()` and each body's `MemoryContract.preferred_output_space`. On a GPU, inter-phase intermediates land in `hbm` and per-phase `smem` is unioned transiently. On a TPU, inter-phase intermediates are automatically lifetime-colored inside persistent `vmem` and spilled to `hbm` only when live working sets exceed `vmem.capacity_bytes`.

### 3.2 `DependencyPlan` & `SyncContract` (`backends/interface.py`, `schedule.py`)

`derive_dependencies(graph, selection)` computes exact SSA-aware RAW/WAR/WAW `RegionDependency` edges, and each body's `SyncContract` declares how it publishes outputs (`publish_block_elements`, `wait_mechanism`):

- **CUDA** lowers full-tensor dependencies to either cooperative grid barriers or L0 cross-barrier atomic turnstiles (letting the next projection preload weights from HBM before polling the epoch counter), and lowers `publish_block_elements` contracts to per-head / per-tile GPU-scope release/acquire counters (allowing free CTAs to stream `W_o` while attention runs).
- **TPU** lowers `DependencyPlan` edges and `SyncContract`s to explicit async `HBM <-> VMEM` DMA transfers paired with hardware semaphore `signal`/`wait` barriers.

### 3.3 `TargetBackend` (`backends/base.py`, `backends/registry.py`)

Every backend registers itself with `backends.registry.register_backend(backend)`. Core compiler stages never import CUDA modules; they call `backends.registry` to discover the `TargetBackend` and invoke its methods directly:

- **Frontend hooks**: `fx_device_context(graph)` and `prepare_fx_graph(graph_module, inputs)` (CUDA prunes unused Triton `BlockMask` index tables here; a TPU backend keeps `BlockMask` intact for SplashAttention).
- **Planning & autotuning hooks**: `providers(target)`, `device_profile(target)`, `planning_kv_length(...)`, `launch_options(...)`, `should_autotune(...)`, `autotune_options(...)`, `plan_target_execution(...)`, `projected_leaf_memory_bytes(...)`, `estimate_margin()`.
- **Codegen, execution & caching hooks**: `emit(...)`, `compile_module(...)`, `create_session(...)`, `query_resources(...)`, `make_ready(...)`, `verify_runtime_device(...)`, `wrap_execution(...)` (CUDAGraphs on CUDA; PJRT/XLA executable wrapper on TPU), and `cache_key_data(...)`.

### 3.4 `TileBlockProgram` & Structural Multi-Stage Fusion (`ir.py`, `ops/tile_block.py`, `backends/cuda/bodies/tile_block.py`)

Linear-attention and recurrent-state-space decode layers (Gated DeltaNet, GLA, Mamba-2, RetNet) execute multi-stage DAGs of maps, outer-axis reductions over `K`, and in-place state mutations (`state.copy_(new_state)`) over a shared 2D tile `(K, V)` per head. Adding bespoke ops per architecture does not scale; executing each op separately wastes `5–10×` HBM traffic materializing intermediate `[B, H, K, V]` tensors.

Instead, MegaBake adds a target-agnostic **`TileBlockProgram`** IR (`ir.py`) and structural matcher (`ops/tile_block.py`):

- **Structural recognition (zero model-specific logic)**: Anchors on any outer-axis reduction (`reduction_axis` preceding a trailing parallel axis `V`), propagates canonical `(outer..., tk, tv)` axis roles (`scalar`, `vec_k`, `vec_v`, `mat_kv`) through maps, views (`permute`/`unsqueeze`/`select`), unit `select_scatter`, reductions over `K` (`reduce_k`) or trailing per-tile reductions over `V` (`reduce_v`), and in-place `copy_` mutations, enforces DAG convexity and connectedness, atomically absorbs trailing per-tile `V`-axis `norm_candidates` (keeping global hidden-dim `RMSNorm`s untouched), and fuses full diamond post-activations (such as `SiLU`/`GELU` + cast) into 1D depthwise sliding-window `conv1d` state updates.
- **Multi-output & in-place storage (`planner.py`, `memory.py`, `schedule.py`)**: `SelectedBody.outputs` carries every live store (e.g. `(out_bf16, state_copy_)`), `memory.py` resolves per-output layouts and verifies in-place targets never enter reusable workspace, and `schedule.py` forbids multi-CTA recompute on non-owning in-place mutations (`not program.store.owns_storage`).
- **Multi-mode CUDA lowering & fine-grained sync (`backends/cuda/bodies/tile_block.py`, `backends/cuda/codegen/`)**: Dynamically chooses between three CuTe DSL execution modes (`thread_1d`, `cta_wide`, `warp_autonomous`) from `(shape, TargetFacts)` via one shared `_choose_tile_plan` helper:
  - **`thread_1d`** (`size_v == 1`, small `K`): zero-SMEM, zero-barrier thread-parallel sliding-window state update + dot product + diamond post-activation (`conv1d + SiLU`).
  - **`cta_wide`** (`total_tiles <= multiprocessor_count`, or `v_tiles_per_outer == 1` when `reduce_v` is present): spreads `(outer, v_tile)` tiles across all SMs with 128-bit vectorized loads/stores, liveness-recycled register/SMEM slots, and intra-warp butterfly `reduce_v` (zero extra SMEM or CTA barriers when `v_threads <= 32`, e.g. `V=128, vec=4`).
  - **`warp_autonomous`** (`total_tiles > multiprocessor_count` without `reduce_v`): each warp independently executes a `(outer, v_tile)` tile using pure warp-shuffle butterfly reductions with **zero `cute.arch.sync_threads()`** inside the tile loop—eliminating 1-CTA/SM barrier stalls in persistent megakernels.
  - **Self-publishing `SyncContract` & L0 turnstile overlap**: Declares `SyncContract(publish_block_elements=plan.tile_v, wait_mechanism="self")` for contiguous single-output tiles (unlocking `tile_slice` counted consumers and `free_cta` co-scheduling), participates as both signaler and waiter in L0 atomic turnstiles, and lets downstream `gemm_epilogue` projections whose matmul operands are already ready (`epilogue_only_turnstile`, e.g. `in_proj_z`) execute their full K-loop on free CTAs concurrently with `TileBlock` before polling the turnstile right before reading the epilogue tensor.
- **TPU lowering**: `TileBlockProgram` carries zero GPU concepts; on TPU, `TileBlock` intermediates bind directly to persistent VMEM (`tests/unit/test_tpu_backend_isolation.py` verifies 0 HBM state spills on a recurrent `TileBlockProgram`).

---

## 4. End-to-End Walkthrough: A Llama Decoder Block From Tracing to Megakernel

To make the entire architecture concrete, let's trace **one Llama-3.2-1B-style decode step** through every single stage of MegaBake:

- **Model slice**: 1 decoder layer (`hidden = 2048`, `intermediate = 8192`, `q_heads = 32`, `kv_heads = 8`, `group_size = 4`, `head_dim = 64`, `dtype = torch.bfloat16`).
- **Workload**: 1-token decode (`batch = 1`, `q_len = 1`, active `context = 1024` inside a `StaticCache` of capacity `2048`).
- **Target**: NVIDIA H200 (`sm90a`, `132` SMs, `228 KiB` opt-in SMEM/SM, calibrated HBM read bandwidth `4.39 TB/s`).

```python
# Unmodified PyTorch / Hugging Face decode step:
# Inputs: x [1, 1, 2048], cos/sin [1, 1, 64], k_cache/v_cache [1, 8, 2048, 64], cache_position [1]
h = rms_norm(x, w_in)                                  # RMSNorm #1
q = linear(h, W_q).view(1, 1, 32, 64).transpose(1, 2)  # [1, 32, 1, 64]
k = linear(h, W_k).view(1, 1, 8, 64).transpose(1, 2)   # [1, 8, 1, 64]
v = linear(h, W_v).view(1, 1, 8, 64).transpose(1, 2)   # [1, 8, 1, 64]
q, k = apply_rotary_pos_emb(q, k, cos, sin)            # rotate_half RoPE
k_cache.index_copy_(2, cache_position, k)              # in-place StaticCache write
v_cache.index_copy_(2, cache_position, v)              # in-place StaticCache write
attn = F.scaled_dot_product_attention(q, repeat_kv(k_cache), repeat_kv(v_cache), attn_mask=mask)
x1 = x + linear(attn.transpose(1, 2).reshape(1, 1, 2048), W_o)
h2 = rms_norm(x1, w_post)                              # RMSNorm #2
mlp = linear(F.silu(linear(h2, W_gate)) * linear(h2, W_up), W_down)
out = x1 + mlp
```

---

### Stage 1: Capture & Parameter Hoisting (`frontend.py`, `hoist.py`)

1. The caller invokes `torch.compile(model, backend="megabake", fullgraph=True, dynamic=False, mode="max-autotune")`.
2. `_infer_graph_mode` sees in-place `index_copy_` writes into inputs and automatically selects `mode = "decode"`.
3. `aot_module_simplified` runs PyTorch AOTAutograd with `keep_inference_input_mutations=True`, `online_softmax=False` (so standalone `F.softmax` always decomposes cleanly), and `view_to_reshape` + post-grad inference passes inside `backend.fx_device_context(graph)`.
4. `split_to_slices`, `backend.prepare_fx_graph` (which on CUDA prunes unused Triton `BlockMask` tables if `flex_attention` was used), and `eliminate_common_subexpressions` canonicalize the ~45 post-grad ATen nodes:
   - `x` -> `convert_element_type(fp32)` -> `pow(2)` -> `mean(-1)` -> `add(eps)` -> `rsqrt` -> `mul` -> `convert_element_type(bf16)` -> `mul(w_in)`
   - `mm(h, W_q.T)`, `mm(h, W_k.T)`, `mm(h, W_v.T)`
   - `slice` / `neg` / `cat` / `mul(cos)` / `mul(sin)` / `add` for `q` and `k`
   - `index_copy_(k_cache, pos, k)`, `index_copy_(v_cache, pos, v)`
   - `unsqueeze -> expand -> reshape` (GQA repeat) -> `_scaled_dot_product_efficient_attention` -> `getitem(0)`
   - `mm(attn, W_o.T)` -> `add(x)`
   - `RMSNorm #2` -> `mm(h2, W_gate.T)`, `mm(h2, W_up.T)` -> `sigmoid` -> `mul` -> `mul` -> `mm(..., W_down.T)` -> `add(x1)`
5. `hoist.py` scans for parameter-only subgraphs (for instance Gemma's `1 + weight` or Qwen3.5's `-exp(A_log)`). On Llama there are none; on models that have them, `hoist_prepared` moves them out of the graph into cached extra parameter placeholders so they never burn kernel phases.

---

### Stage 2: Graph Import & `TensorProgram` IR Lowering (`graph.py`, `ir.py`, `lowering.py`)

1. `import_fx` converts every FX node into an immutable `Op` and `Value` in `ComputeGraph`, recording exact static shapes, strides, dtypes, `StorageRelation` aliases (via ATen `_schema`), and mutation effects (`k_cache` and `v_cache` marked `effects["inplace_scatter"] = True`).
2. `lower_semantics` translates every ATen `Op` into a declarative `TensorProgram`:
   - **Map op** (e.g. `mul`): `iteration_domains=(o0:1, o1:2048)`, `loads=(x[o0, o1], w[o1])`, `combine=Binary("mul", Load("l0"), Load("l1"))`, `store=TensorStore(...)`.
   - **Reduction op** (e.g. `mean`): `iteration_domains=(o0:1, r0:2048)`, `reduction_axes=("r0",)`, `init=0.0`, `combine=add(acc, load)`, `post=div(acc, 2048)`.
   - **Contraction op** (e.g. `mm` for `W_q`): `iteration_domains=(o0:1, o1:2048, r0:2048)`, `reduction_axes=("r0",)`, `loads=(h[o0, r0], W_q[o1, r0])`, `accumulator_dtype="torch.float32"`, `post=Cast(Accumulator(0), "torch.bfloat16")`.
   - **Scatter op** (`index_copy_` on `k_cache`): `family="scatter"`, `store.owns_storage=False`, `store.axes=(o0, o1, DataIndex("pos"), o3)` targeting `k_cache` directly.
   - **SDPA op**: `CanonicalProgram(family="attention")` capturing Q/K/V, scale, causal/valid-length bounds, and numerical policy.

Notice that up to this point, the IR is **pure tensor math**: no threads, no tile sizes, no shared memory, no GPU concepts.

---

### Stage 3: Semantic Region Recognition (`regions.py`, `ops/*`)

`form_regions` starts with 1 region per op and attaches typed fusion candidates from `ops/`:

| Ops Collapsed | Matcher (`ops/*`) | Resulting Semantic Region & Composed `TensorProgram` |
| --- | --- | --- |
| 8 ops (`cast -> pow -> mean -> add -> rsqrt -> mul -> cast -> mul`) | `ops/norm.py` | **`RMSNorm #1`**: 1 `family="reduction"` program (`source_target="rms_norm"`), single reduction over `r0=2048` with `gamma` applied in `post`. |
| `reshape -> mm(h, W_q/k/v)` | `ops/gemm.py` | **3 Contraction regions** (`q_proj [1, 2048]`, `k_proj [1, 512]`, `v_proj [1, 512]`) sharing activation input `h`. |
| `RoPE(q)` + `RoPE(k)` + `index_copy_(k_cache)` + `index_copy_(v_cache)` + GQA views + `SDPA` (~18 ops!) | `ops/rope.py` + `ops/attention.py` | **1 Fused `Attention` region**: `Attention(grouping=(B=1, QH=32, KVH=8, D=64), cache=stateful)` with `absorbed_scatters` for `new_k`/`new_v`, `BoundedSliceRead(bound=cache_position + 1)` over `k_cache`/`v_cache`, and 1-stage BF16 `rotate_half` `Prologue`s attached to `attention:q` and `attention:new_k`. |
| `mm(attn, W_o) + x` | `ops/gemm.py` | **`GemmEpilogue` (`o_proj + residual`)**: 1 contraction `[1, 2048]` whose `post` adds `x[o0, o1]` directly in registers before storing. |
| 8 ops (`RMSNorm #2`) | `ops/norm.py` | **`RMSNorm #2`**: 1 `family="reduction"` program (`r0=2048`). |
| `mm(h2, W_gate)` + `mm(h2, W_up)` + `silu(gate) * up` (5 ops) | `ops/gemm.py` | **1 Paired `GemmEpilogue` (`gate+up SwiGLU`)**: 1 paired contraction `[1, 8192]` with `Accumulator(0)` (`gate`) and `Accumulator(1)` (`up`) fused into `post = silu(acc0) * acc1` in registers—zero intermediate `[1, 8192]` buffers written to HBM! |
| `mm(mlp, W_down) + x1` | `ops/gemm.py` | **`GemmEpilogue` (`down_proj + residual`)**: 1 contraction `[1, 2048]` (`K=8192`) fusing `+ x1` in registers. |

~45 raw ATen operations have collapsed into **9 clean semantic regions** (which the CUDA backend will compress even further to **4 overlapped waves**!).

---

### Stage 4: Body Selection & Target Autotuning (`planner.py`, `plan.py`, `backends/cuda/planning/autotune/`)

1. `compile_post_grad` probes the H200 via `CudaTargetBackend.probe_target` -> `TargetFacts(sm90a, 132 SMs, 228 KiB SMEM)` and loads the calibrated `DeviceTree` (`4.39 TB/s` HBM read, `0.75 µs` grid barrier).
2. `compiler.py` infers the live active KV length bucket (`kv_valid_length = 1024`) from `cache_position` (`[1023]`).
3. `CudaTargetBackend.should_autotune` triggers the Hopper interval autotuner (`backends/cuda/planning/autotune/`), which extracts unique shape classes (so a 16-layer Llama model tunes only 1 layer's shape classes, cached on disk by device + implementation hash!) and measures cold-L2 candidates (`3 × L2 = 150 MB` stacked micro-probes).
4. `select_bodies` asks `backends.registry.get_candidates(region, target, policy)` for each region:
   - **`q_proj`, `k_proj`, `v_proj`, `o_proj`, paired `gate+up`, `down_proj`** (`M = 1`, 2D BF16): `UniversalContractionProvider` (`backends/cuda/bodies/contraction/`, `selection_preference = -2`) wins all 6 projections with **warp-row CUDA-core GEMVs** (8 warps / 256 threads, 16-byte `cp.async.cg` streaming or `direct_ldg` straight-to-register loads—zero WGMMA `M=64` row waste!).
   - **`Attention`** (`B=1, QH=32, KVH=8, D=64, ctx=1024`):
     - At `ctx <= 256` (`<= 128` for `D=128`), autotuning selects **`fast_short`** (`backends/cuda/bodies/attention/`, 32 active CTAs + 100 free CTAs).
     - At `ctx = 1024`, autotuning selects **`FlashDecodeSm90` with unified 8-warp `swap_qk = True` (`tile_n = 128`) and Split-KV (`s_uniform = 2` or `4`)**: all 8 warps compute transposed warp-MMA `mma.sync.m16n8k16` (`K @ Q^T`, `V^T @ P^T`) with in-register probability packing (`pack_p_bfrag_i32x2`, zero `sP` SMEM) and inline warp-0 persistent-mbar 2D-swizzled TMA K/V streaming (0 idle warps, 0 register spills, 1 GPU-scope release counter per KV head), leaving **`100–116` free CTAs**!
   - **`RMSNorm #1`, `RMSNorm #2`**: `GenericBodyProvider` (`backends/cuda/bodies/generic.py`, 128-bit vectorized reduction with `RecomputeContract(allow_worker_recompute=True)`).

*(At larger batch sizes such as `2 <= B <= 64`, `UniversalContractionProvider` rejects `M > 1` and `QuackGemmBodyProvider` (`backends/cuda/bodies/sm90/quack_gemm.py`) takes over with Hopper TMA/WGMMA swapAB, Stream-K / Hybrid Tail-Split-K, and hardware TMA reduce-add residual aliasing!)*

---

### Stage 5: Dependency DAG, `SyncContract`s & Phase Scheduling (`schedule.py`)

1. `derive_dependencies` builds the exact SSA-aware RAW/WAR/WAW DAG across the 9 selected regions, paired with each body's `SyncContract`:
   - `RMSNorm #1 -> [q_proj, k_proj, v_proj]`: recomputable small producer
   - `[q_proj, k_proj, v_proj] -> Attention`: full tensor
   - `Attention -> o_proj`: counted tile-slice hand-off (`publish_block_elements = group_size * head_dim`, 1 release counter per KV head!)
   - `o_proj -> RMSNorm #2 -> paired(gate+up)`: recomputable small producer
   - `paired(gate+up) -> down_proj`: counted tile-slice hand-off (`publish_block_elements = columns_per_tile`)
2. `make_phase_schedule` runs topological level scheduling:
   - **Interval Folding**: `RMSNorm #1` and `RMSNorm #2` are tiny (`1` row of `2048` elements) and marked `allow_worker_recompute=True`. Rather than paying a `0.75 µs` grid barrier, `schedule.py` folds them directly into their consumers' intervals (`phase.recompute = True`).
   - **Counted Hand-Offs**: `o_proj` joins `Attention`'s interval (dropping the grid barrier between them) and `down_proj` joins `gate+up`'s interval (dropping the grid barrier between them).
   - **Sinking Scalar Updates**: Any `StaticCache` `cumulative_length += 1` `copy_` mutations are sunk to the final schedule level.

---

### Stage 6: Multi-Space Lifetime Memory Allocation & Verification (`memory.py`)

`assign_storage` maps every non-boundary intermediate value onto `target`'s persistent `MemorySpace`s (`hbm` on CUDA):

1. For each intermediate `value_id` (`q`, `k`, `v`, `attn_out`, `x1`, `mlp_act`), `memory.py` computes its exact lifetime `[producer_phase, end_phase)` where `end_phase` is the barrier closing its last reader.
2. **In-Place Residual Aliasing**: On `QuackGemmSm90` (`add_to_output=True`), a dying residual buffer (`x1`) is aliased directly as the output storage of `down_proj + x1`—eliminating both the residual read and a separate output allocation.
3. Interval coloring packs non-overlapping lifetimes into a compact workspace buffer (just a few hundred KiB total across all 16 layers!).
4. `verify_plan` proves complete op coverage, dependency monotonicity, zero overlapping live ranges in every `MemorySpace`, legal on-chip scratch bounds, and valid launch requirements.

---

### Stage 7: CUDA Megakernel Lowering & Execution (`backends/cuda/codegen/`, `runtime/session.py`, `runtime/cudagraphs.py`)

`CudaTargetBackend.emit` transforms the verified `KernelPlan` into **one persistent cooperative CuTe DSL kernel** (`grid = 132 CTAs`, `block = 256 threads`):

1. **Folded 128-Bit Vectorized RMSNorm (`contraction.py`)**: Because `RMSNorm #1` and `#2` are recomputed and `K = 2048 <= warp_row_single_chunk_max(target)` (`32768` on Hopper/Blackwell, `16384` on smaller-SMEM GPUs), they are folded straight into the SMEM activation-staging prologue of `[Q, K, V]` and `gate+up`—writing **zero bytes** to HBM!
2. **Horizontal `[Q, K, V]` Sibling Grouping**: `q_proj (2048) + k_proj (512) + v_proj (512) = 3072` output columns merge into **1 phase** (`pass_r = 3` rows/warp across `1,056` warps), staging normalized `x` once while `direct_ldg` streams all 4 K-steps directly into registers.
3. **Free-CTA Co-Scheduling (`Attention` + `o_proj`)**:
   - **Active Attention CTAs** (`8 × s`, e.g. `16–32` CTAs) execute unified 8-warp `FlashDecodeSm90(swap_qk)`: warp 0 pre-issues cold-HBM historical K/V 2D-swizzled TMA stages at `t = 0` **before** waiting on QKV's turnstile, all 256 threads execute a single 128-bit vectorized fused `[norm +] rotate_half` RoPE prepass directly into SMEM `sQ`/`sTailK`/`sTailV` + `k_cache`/`v_cache`, the parallel tail key dot-product runs before the first `mbarrier_wait_parity`, all 8 warps compute `mma.sync.m16n8k16` with in-register `pack_p_bfrag_i32x2` (zero `sP` SMEM, zero empty mbarriers, zero `producer_tail`), and each completed KV head publishes **1** GPU-scope release counter (4× fewer atomics).
   - **Free CTAs** (`100–116` CTAs) **skip attention completely** and immediately preload `W_o` from HBM into SMEM (`212 KiB` counted budget), with only Warp 0's unfinished lanes (`warp0_poll`, across both single- and multi-chunk `K`) polling the KV-head counters right before multiplying!
4. **L0 Cross-Barrier Atomic Turnstiles (With Physical WAR Hazard Verification)**:
   - Grid barriers between `[Q,K,V] -> Attn`, `o_proj -> gate+up`, `gate+up -> down_proj`, `down_proj -> next layer [Q,K,V]`, and hybrid SSM chains (`in_proj -> conv1d+SiLU -> DeltaNet+RMSNorm -> in_proj_z -> out_proj`) are replaced by a monotonic cache-line-padded atomic epoch counter (`ts_epoch_slot`).
   - Every consumer issues its weight loads **before** polling `ld.acquire.gpu(ts_epoch_slot)` (and `epilogue_only_turnstile` projections whose matmul inputs are already ready run their full pass-0 K-loop before polling right ahead of the epilogue load), hiding producer tail latency behind HBM weight streaming.
   - Before clearing any grid barrier, `_has_physical_war_hazard` verifies across all open cleared barriers since the last real grid barrier that no non-waiting phase writes to physical workspace bytes released at any earlier cleared barrier.
5. **Balanced Multi-Wave Epilogues & Fused `Contraction → Argmax` (`contraction.py`, `codegen.py`)**:
   - Single-wave residual projections (`o_proj`, `down_proj`) preload `lane == 0` residual values before the K-loop and fuse the add in registers; multi-wave projections (`gate+up`, `lm_head`) partition rows across all CTAs at `pass_r` granularity and emit coalesced 32/64-bit stores.
   - When a single-row warp-row contraction (`lm_head`) feeds a terminal `argmax` (`DecodeStep`), `_warp_row_argmax_folds` folds the exact BF16/FP16-rounded IEEE total-order `argmax` reduction directly into the contraction's register/SMEM epilogue—writing zero logits to HBM and clearing the intervening barrier (**0 grid barriers** across the entire 16-layer decode kernel).
6. **Persistent Mbarriers, Cached TMA Descriptors & Batched `u=1` Counter Updates**:
   - All TMA mbarriers initialize once in the kernel prologue (`init_persistent_mbar`).
   - Static KV TMA descriptors are cached in device memory (`cache_tma_desc`) across replays.
   - All 16 layers' `StaticCache` counter updates execute in **1 parallel `u=1` phase** at kernel exit.
7. **Zero-Copy Steady-State CUDAGraph Dispatch (`session.py`, `cudagraphs.py`)**:
   - `CudaRuntimeSession` uploads immutable weight/KV pointers once into a static device address table and only updates dynamic boundary pointers via a 64-slot pinned host ring.
   - With `cudagraphs=True` (`mode="max-autotune"`), steady-state direct CUDAGraph replay patches non-aliased small dynamic inputs (`input_ids`, `position_ids`, `cache_position`) straight into the 64-slot pinned host-mapped ring with per-slot CUDA event guards—eliminating pre-replay `Memcpy DtoD` calls and replaying **1 single kernel launch** with zero Python overhead.

#### Resulting Layer Execution Timeline (132 H200 SMs, `B=1, ctx=1024`)

```text
Time ───────────────────────────────────────────────────────────────────────────────────────────────►

CTAs 0..31   : [ Norm1 + QKV (direct_ldg) ]─ts─►[ FlashDecode swap_qk + RoPE + KV write (32 CTAs) ]─┐
                                                                                                    ├─►[ Norm2 + Gate+Up (132 CTAs, balanced) ]─ts─►[ Down + Res (132 CTAs) ]─ts─► Next Layer
CTAs 32..131 : [ Norm1 + QKV (direct_ldg) ]────►[ Preload 100% W_o ──► warp0_poll(8 KV heads) ──► O+Res ]┘
                                                ▲                                                   ▲
                                                │ zero grid barrier! 100 idle CTAs hide W_o loads   │ zero grid barrier!
```

On an NVIDIA H200, this executes full 16-layer `Llama-3.2-1B-Instruct` decode (`B=1, ctx=1024`) in **1 kernel per token** at **`~827 µs` GPU time** (`~67.0%` kernel SOL / `~64.7%` pipelined SOL including full 128k-vocab logits, and **`~70.3%` kernel SOL** at `ctx=16`), and 36-layer `Qwen/Qwen3-4B` decode (`B=1, ctx=1024`) at **`~2,571 µs` GPU time** (`~70.5%` kernel SOL / `~69.4%` pipelined SOL, ~90% of H200's empirical cold-HBM roof).

---

## 5. "The TPU Test": Compiling the Exact Same Llama Block for a TPU

Suppose you add `src/megabake/backends/tpu/` for a TPU v5p / v6e (2 TensorCores per chip, `$128 \times 128$` systolic MXU, `$8 \times 128$` VPU, 64 MiB persistent 2D-tiled VMEM, async HBM↔VMEM DMAs + hardware semaphores, Pallas/Mosaic codegen).

Here is what happens when the **exact same Llama block** from Section 4 compiles for TPU—with **zero modifications** to any file outside `backends/tpu/`:

| Compiler Stage | CUDA Backend (`backends/cuda/`) | TPU Backend (`backends/tpu/`) | Core Code Changed? |
| --- | --- | --- | --- |
| **1. `frontend.py`** | `prepare_fx_graph` prunes Triton `BlockMask` sparse indices; `fx_device_context` enters CUDA fake context. | `prepare_fx_graph` **preserves `BlockMask`** (`kv_num_blocks`, `kv_indices`) so SplashAttention skips masked `$128 \times 128$` tiles on the MXU! | **Zero.** |
| **2. `graph.py` / `lowering.py`** | Lowers ATen ops to `TensorProgram` IR. | Identical `TensorProgram` IR. | **Zero.** |
| **3. `regions.py` / `ops/*`** | Matches `RMSNorm`, `Attention`, `Rope`, paired `gate+up`, `GemmEpilogue`. | Identical semantic regions! | **Zero.** |
| **4. `planner.py`** | `TargetFacts(132 SMs, hbm + transient smem)` selects `contraction` / `quack_sm90` / `flash_decode`. | `TargetDescriptor(2 TensorCores, hbm + persistent 64 MiB vmem)` selects TPU MXU matmul + SplashAttention + VPU norm bodies declaring `preferred_output_space="vmem"`. | **Zero.** |
| **5. `schedule.py`** | Lowers `DependencyPlan` & `SyncContract`s to cooperative grid barriers, tile counters, and L0 atomic turnstiles. | Lowers `DependencyPlan` & `SyncContract`s to overlapped async `HBM <-> VMEM` weight DMAs + hardware semaphore `signal`/`wait`. | **Zero.** |
| **6. `memory.py`** | Allocates inter-phase workspaces in `hbm` (`bytes_for_space("hbm")`) and transient `smem` per CTA. | Allocates inter-phase activations directly in **persistent `vmem`** (`bytes_for_space("vmem")`), lifetime-reusing VMEM tiles across ops and spilling to `hbm` only if live bytes exceed 64 MiB! | **Zero.** |
| **7. `codegen.py` / `compiler.py`** | Emits CuTe DSL Python module, compiles via `cute.compile`, wraps in `CudaRuntimeSession` + CUDAGraph. | Emits Pallas/Mosaic MLIR module, compiles via XLA/PJRT, wraps in PJRT executable runner. | **Zero.** |

This exact flow is verified continuously on CPU CI by **`tests/unit/test_tpu_backend_isolation.py`**, which registers a mock `tpu_v5p` backend (`TargetDescriptor` with 2 cores and persistent `vmem`), compiles a full Llama transformer block end-to-end, verifies persistent VMEM allocation with 0 HBM intermediates when VMEM is 64 MiB, and verifies automatic HBM spill when VMEM is constrained to 8 KiB.

---

## 6. Verification, Numerics & Model Generalization Status

### 6.1 Correctness & Verification

- **Explicit rounding preservation**: Source casts (`fp32 -> bf16`, `bf16 -> fp32`) are explicit IR nodes preserved in every body.
- **Two-tier verification**: Compiled candidates must pass global relative-L2 tolerance against eager PyTorch (`1%` small graphs, `2%` deep table models). If BF16 accumulation-order amplification in a deep model pushes logits beyond `2%`, **`_TeacherForcedCheck`** reruns the exact compiled kernel with `distinct_workspace(plan)` (proving bit-identical output without workspace reuse—catching any memory aliasing or race bug) and checks every single region independently against eager PyTorch on the candidate's own inputs (`< 1%` relative L2).
- **Tools**: `tools/phase_profile.py` (global-timer & per-CTA SOL breakdown), `tools/plan_report.py` (interval-by-interval cost-model diagnostics), `tools/dump_megakernels.py` (generated CuTe source, phase table, address table, workspace layout), `tools/diff_intermediates.py` (first divergent region locator), and `tools/calibrate.py` (one-time per-GPU HBM/barrier/tensor calibration).

### 6.2 Generalization Across Models & Regimes (Current Capabilities vs. Known Boundaries)

The clean-room architecture separates every layer cleanly: target-agnostic core compiler (`frontend.py`, `hoist.py`, `graph.py`, `ir.py`, `ir_verify.py`, `canonicalize.py`, `lowering.py`, `regions.py`, `ops/*`, `planner.py`, `plan.py`, `search.py`, `schedule.py`, `memory.py`, `safety.py`, `compiler.py`, `binding.py`, `verification.py`, `cache.py`), target backend contract (`backends/{interface,base,registry}.py` with `BodyPlan` as the single source of truth), CUDA backend (`backends/cuda/{hardware,planning,codegen,runtime}/`, with typed `CudaExecutionPlan` scheduling verified through core `safety.verify_barrier_elisions`, mechanical `CodeWriter`-based CuTe emission with explicit `load_exprs`, centralized `config.py`, and single direct-ring `CUDAGraph` replay), and pure CUDA kernel bodies (`backends/cuda/bodies/{generic,tile_block,contraction,attention,sm80,sm90,sm100}/`).

Current coverage boundaries to plan around:

| Dimension | Supported & Fast Today | Not Yet Tuned / Unsupported |
| --- | --- | --- |
| **Dense Llama-style Decode (`B=1..64`, BF16, `StaticCache`)** | `B=1` warp-row GEMV (`cp.async` balanced single/multi-wave with vectorized lane-0 epilogue stores, `direct_ldg` including `k_tail`, dynamic single-pass `[Q,K,V]` grouping, generalized intra-CTA warp-split-K `wpr in (4, 2)` down to `K=512`, target-SMEM-derived single-chunk activation staging up to `K=32768` on Hopper/Blackwell, deterministic inter-CTA Split-K for arbitrary `N`, full-weight `212 KiB` counted SMEM preloading with multi-chunk unfinished-lane `warp0_poll`) + `fast_short` / unified `swap_qk` FlashDecode (`head_dim in (64, 128, 256)` with 8-warp D-split at `tile_n=64, head_dim>=128`, in-register `pack_p_bfrag_i32x2`, inline warp-0 2D-swizzled TMA with internal turnstile prefetching for `direct_smem` (`num_tasks <= workers`) + hidden tail dot-product, single-prepass 128-bit vectorized fused `[norm +] rotate_half` RoPE for arbitrary per-head norms such as `Qwen3`/`OLMo-2`/`Gemma-3`, L2-coherent 128-bit vectorized Split-KV `part_o` across both `swap_qk` and wide-GQA PackGQA merges, 1 GPU-scope release atomic per KV head, non-power-of-2 GQA groups `1..8`, and chained `wr_attn_pair` SOL-gap-driven autotuning); `B=2..64` `QuackGemmSm90` (`tile_m=128` on wide plain/residual/multi-N GEMMs, `stream_k` cold-HBM `A`-preload overlapping `norm_wait`) + `FlashDecodeSm90` (`~52–58%` SOL at `B=32`) with zero-copy dynamic output ring patching and event-swept ring keepalive cleanup; 128-bit vectorized `generic.py` map bodies and vectorized `TileBlock` (`vec_v` & `thread_1d` `vec_k`) external stores. | Sliding window / softcap fall back to `attention_common.py`; 2-stage Q/K-norm prologues skip `fast_short` (using unified `swap_qk` FlashDecode instead). |
| **Large Batches (`B > 64`) & Long-Context Prefill** | Compiles and runs accurately via unified `QuackGemmSm90` (`swap_ab=False` dynamically tiled `128x128` / `128x64` / `64x128` / `64x64` TMA/WGMMA GEMMs with unpaired fused epilogues and hardware TMA reduce-add residual aliasing) + 1-pass online-softmax double-buffered `cp.async` FlashAttention-2 tensor-core prefill (`attention_common.py`, up to 8 compute warps, `exp2` + `rcp_approx`, preserving exact 2-pass semantics when BF16 probability rounding is requested). | Hopper prefill does not yet use `128x256` 2-WG pingpong WGMMA GEMM or FA3/FA4 TMA/WGMMA prefill attention. |
| **Serving Features & Exotic Architectures** | `StaticCache` uniform-length decode; hybrid linear-attention + full-attention decode (`Qwen3.5-0.8B`, `Qwen3.8-27B` Gated DeltaNet, GLA, recurrent SSMs) compiled into 1 persistent megakernel via `TileBlockProgram` (2D `cta_wide`/`warp_autonomous` with fused `reduce_v` per-head RMSNorm + self-publishing `SyncContract` + 1D `thread_1d` fused sliding-window `conv1d + SiLU` + `tile_block` L0 turnstiles & `epilogue_only_turnstile` overlap with `in_proj_z`), partial `rotate_half` RoPE fusion, coalesced 2D outer reductions, `hoist.py`, and in-place `copy_` decode inference. | Dynamic/symbolic shapes; Paged KV / ragged continuous batching; MoE (`topk`, `argsort`, `_grouped_mm`); FP8/INT4 quantized GEMM/GEMV; multi-GPU Tensor Parallelism (`all_reduce`); DeepSeek MLA (`qk_dim != v_dim`); chunked linear-attention/SSM prefill (`ScanRegion` / `O(S^2)` `cumsum`). |
| **Non-Hopper GPUs** | SM80/SM100 `B=1` warp-row GEMVs and SM100 non-paired `tcgen05` GEMMs (`M <= 128`). | SM80 lacks a tensor-core GEMM provider for `M >= 2`; SM100 lacks paired `gate+up` `tcgen05` and Blackwell TMA/`tcgen05` attention. |
