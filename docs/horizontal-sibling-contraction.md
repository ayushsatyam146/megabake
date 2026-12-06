# Horizontal sibling-contraction pass

Status: design. Off by default; no code yet.

## Motivation

A transformer block projects one activation through several independent
weight matrices. Llama-3.2-1B is the canonical shape: after the input norm,
its exported graph contains three plain `aten.mm` ops that read the same
`view` of the hidden state and write `(tokens, 2048)`, `(tokens, 512)` and
`(tokens, 512)` (Q, K, V). The gate/up pair has the same "one left operand,
two right operands" shape, but its outputs are combined by SiLU·mul and are
already fused by `_pairs_with` / `GemmEpilogue`.

Today Q/K/V become three regions and three phases. They share a barrier
interval, and `sibling_splits` (bodies/cuda/sm90/gemm.py:778) gives them a
joint split so their tiles can share one wave. They still pay three phase
fixed costs, three descriptor rows, and three independent tails. A merged
phase would concatenate their tile lists and expose one tail.

The absorption experiment from 7ff2a53 is a useful warning: an epilogue cost
measured per GEMM (quack's `colvec_scale`, ~1.25 µs × 65) was almost the
whole RMSNorm phase it replaced. A sibling pass must likewise be selected by
a cost model, not by graph shape alone.

## What already exists

- `_pairs_with` (ops/gemm.py:442) is the G=2 case. It requires both programs
  to have identical `iteration_domains`, `store.shape`, `store.dtype`,
  `combine`, `post`, and right-operand layout, and the same left operand
  storage/offset/axes/strides/dtype/shape. That is exactly gate/up; Q/K/V
  fail because their output-feature extents differ.
- `GemmEpilogue` (ops/gemm.py:70) stores at most two contraction ids and
  assumes the consumer chain combines them into one store.
- `sibling_splits` already groups programs by `program.loads[0].value_id`
  for scheduling. It does not change the IR; it only chooses a common wave
  and per-shape K splits.
- `GemmEpilogue`'s paired path stacks two 64-row weights into one 128-row A
  tile in quack (`paired=True`, `quack_gemm.py`). It is the existing proof
  that a G-way A stack is practical, but its output is the combined product,
  not G independent outputs.

## quack's grouped paths do not directly fit

quack 0.6.5 has two grouped/batched modes:

- **Dense batch L** (`TileScheduler`): A/B/D all carry a batch mode `L` and
  all batches must have the same M, N, K. Q/K/V have different M in the
  swapAB orientation (2048, 512, 512), so this needs padding/waste.
- **varlen-M/K** (`VarlenMTileScheduler`, `VarlenManager`): groups along the
  M axis with a per-group B and A/D in one concatenated buffer (MoE). In
  MegaBake's natural orientation M is the token axis, not the sibling axis;
  in swapAB M is the output-feature axis but B is the shared activation, and
  varlen's `offset_batch_B` picks a different B per group. There is no
  varlen-N for the sibling axis.

So quack's mainloop and epilogue are reusable, but the grouping axis,
descriptor selection and outputs are MegaBake shell work. Two lowerings are
possible; the second is the general target.

## Lowering A (lazy prototype): one stacked-M plain GEMM

Rewrite the G graph nodes into one contraction:

1. Detect G `mm`/`linear` nodes that share their activation (through views)
   and have the same token extent, reduction extent, dtypes and plain
   accumulator cast. Exclude any member whose result participates in a
   cross-member scalar chain (gate/up), and exclude biased/uncommon posts
   in the first version.
2. Concatenate the right operands along the output-feature axis
   (`cat(..., dim=1)` for `mm`, `dim=0` for a linear weight), mark the
   result as a grouped weight, and let `hoist.py` compute it once. For
   Llama-3.2-1B QKV this is 12.6 MB per layer, 201 MB for 16 layers, so it
   needs either the hoist budget or a `megabake_grouped_weight` exemption
   like `megabake_absorbed_weight`.
3. Replace the G contractions with one `mm` over the packed weight, then
   recover the original values with `aten.slice.Tensor` views. Keep the
   original output values as slices so consumers and liveness do not change.
4. If a consumer requires a contiguous result (many HF `.view`/`reshape`
   ops do), materialize the slices with a small copy phase or fall back to
   lowering B. Slice views along the feature axis are not contiguous when
   the packed output is `(tokens, sum(features))`.

This reuses every existing body, split-K rule, descriptor, memory planner
and test. It loses per-segment split counts and per-segment epilogues, and
the packed weights plus non-contiguous slices are the costs. It is the right
first experiment for validating the scheduling gain; it is not the general
answer.

## Lowering B (target): multi-segment grouped phase

Keep G independent outputs and G weight storages. Add a grouped region that
runs one phase over the concatenation of the segments' tile lists.

### Region and predicate

- Extend `GemmEpilogue` to `GroupedGemm(contractions)` (G >= 2), or add a
  sibling `GroupedGemm` semantics; `paired` becomes the G=2 case whose
  epilogue combines the results.
- Add `grouped_candidates(graph)` beside `epilogue_candidates`. Reuse the
  left-operand part of `_pairs_with`; relax only the feature-axis checks:
  same `r0` size, same `o0` size, same left load, same K-major right layout,
  same dtype and plain post. The output feature extents may differ.
- A grouped candidate's source ops are all G contractions, with the last in
  graph order as the tail. It has G live outputs. This requires
  `RegionCandidate`/`Region` to carry more than one `TensorProgram`/store, or
  a `GroupedGemm` payload holding the segment programs. That structural
  change is the main IR cost.
- Do not form a group when any member already has a fused epilogue with
  another member, when a result is a graph output that cannot become a
  separate output, or when the cost model says separate + `sibling_splits`
  is faster.

### Shell and scheduler

- `MegakernelTileScheduler` (quack_gemm.py:99) currently returns
  `(pid_m, pid_n, split, batch=0)`. Encode a global tile index over
  per-segment prefixes: static `tiles_m[g]`, shared `tiles_n` and K, and a
  segment id in the batch slot. Decode the segment from the same prefix, then
  run quack's normal `(pid_m, pid_n, split)` work loop. G is static per
  variant, so codegen can emit an unrolled prefix search.
- Keep one A descriptor and one D descriptor per segment, and one shared B
  descriptor. `table_descriptor` (sm90/gemm.py:54) indexes
  `gemm * TABLE_DESCRIPTORS_PER_GEMM + operand`; give a grouped phase G
  descriptor rows (or a segment stride) and select `base + segment` in
  `run_table`. `build_quack_table_descriptors` (quack_gemm.py:982) writes
  each segment's A/D shapes and the same B address.
- `run_table` (quack_gemm.py:662) selects the segment's A/D/B descriptors and
  the segment's post expression. The first version allows only the plain
  accumulator cast (and optionally a shared epilogue), so no per-segment
  epilogue tensors are needed. A later version can carry per-segment
  epilogue kinds, which is what makes Q RoPE, K RoPE and the KV-cache write
  fusable per segment.
- Split-K is per segment: either require one common split for all segments,
  or add segment-local semaphore/partial offsets and per-segment tile
  prefixes. Start with split = 1 or an equal split; otherwise fall back to
  the separate phases plus `sibling_splits`.

### Cost model and selection

`costmodel.py` already models a phase as work items on leaves. Compare:

- separate: G `gemm_work` entries with the current per-shape splits (the
  `sibling_splits` plan), plus G phase-start costs;
- grouped: `sum(M_g)` output tiles as one work entry with one phase start
  and one tail, with the chosen common split or segment-local splits.

B bytes do not drop per tile: each output tile still loads its activation
tile, though the extra segments' B loads hit L2. The gain is the phase fixed
cost, descriptor/table overhead and, most importantly, merging G tails into
one. Use the calibrated `start_s` / tail terms, not a roofline. Gate the
whole pass with `MEGABAKE_GROUP_SIBLINGS=0` by default and emit a plan reason
when it declines.

## Correctness and verification

- Rows of a GEMM are independent and the K reduction order is unchanged, so
  each segment's output is bit-identical to the separate GEMM; packing
  weights with `cat` performs no arithmetic.
- Multi-segment descriptors must preserve each segment's exact A/D
  addresses and row strides; B must be the same storage for every segment.
- Add unit tests for: the group predicate, QKV grouping (G=3) versus eager
  FP32, gate/up rejection, different-left-operand rejection, and the cost
  model declining when separate + sibling splits is faster.
- On GPU, compare a grouped QKV build with the interleaved G0/quack
  fresh-process A/B used for the absorption check, and run the existing
  `tests/gpu/test_quack_gemm.py` plus a QKV model's teacher-forced check.
  Keep the pass off until the A/B is net-positive at b1 and b32.

## Rollout

1. Detection + cost model only, no lowering; log would-be groups.
2. Lowering A for QKV, plain post, split = 1, hoisted packed weights; measure
   the scheduling ceiling.
3. Lowering B G=3, shared B descriptor, per-segment A/D, plain post.
4. Per-segment epilogues (RoPE, cache write) and segment-local split-K.
5. Revisit gate/up: they stay paired epilogues, not grouped siblings.
