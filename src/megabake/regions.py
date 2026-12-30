"""Region formation: one region per lowered op, each carrying the fusion
candidates that end at it. The ``ops`` families recognize the candidates;
the planner chooses among them via weighted DAG covering."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .graph import ComputeGraph, Region, RegionCandidate
from .ir import RegionProgram
from .ir_verify import verify_program
from .ops import (
    attention,
    attention_eager,
    attention_prologues,
    elementwise,
    gemm,
    norm,
    prologue,
    rope,
    tile_block,
)
from .ops.matching import external_inputs_of, live_outputs_of


def form_regions(graph: ComputeGraph) -> ComputeGraph:
    candidates_by_tail = _fusion_candidates(graph)
    regions = tuple(
        Region(
            id=f"region:{operation.id.removeprefix('op:')}",
            source_op_ids=(operation.id,),
            external_inputs=external_inputs_of((operation,), graph),
            live_outputs=live_outputs_of((operation,), graph),
            semantics=gemm.view_semantics(operation, graph),
            tensor_programs=(
                (operation.tensor_program,) if operation.tensor_program is not None else ()
            ),
            fusion_candidates=candidates_by_tail.get(operation.id, ()),
        )
        for operation in graph.ops.values()
    )
    result = replace(graph, regions=regions)
    _verify_regions(result)
    return result


def dump_region_graph(graph: ComputeGraph, path: str | Path) -> Path:
    operation_regions = {
        operation_id: region for region in graph.regions for operation_id in region.source_op_ids
    }
    lines = [
        "# RegionGraph",
        (
            f"values={len(graph.values)} operations={len(graph.ops)} "
            f"regions={len(graph.regions)} inputs={len(graph.inputs)} "
            f"outputs={len(graph.outputs)}"
        ),
        "",
        "## Regions",
    ]
    for region in graph.regions:
        lines.append(
            f"{region.id} source_ops={list(region.source_op_ids)} "
            f"external_inputs={list(region.external_inputs)} "
            f"live_outputs={list(region.live_outputs)} "
            f"semantics={region.semantics!r}"
        )
        for candidate in region.fusion_candidates:
            lines.append(
                f"  candidate={candidate.id} source_ops={list(candidate.source_op_ids)} "
                f"executable={candidate.executable} rejections={list(candidate.rejections)}"
            )

    lines.extend(["", "## Dependencies"])
    for consumer in graph.regions:
        for input_id in consumer.external_inputs:
            producer_id = graph.values[input_id].producer
            if producer_id is None:
                continue
            producer = operation_regions[producer_id]
            lines.append(f"{producer.id} -> {consumer.id} value={input_id}")

    lines.extend(["", "## Graph Outputs"])
    for output_id in graph.outputs:
        producer_id = graph.values[output_id].producer
        region_id = operation_regions[producer_id].id if producer_id else "boundary"
        lines.append(f"{region_id} -> output value={output_id}")

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _fusion_candidates(graph: ComputeGraph) -> dict[str, tuple[RegionCandidate, ...]]:
    """Collect each op's fusion candidates; weighted DAG covering in ``planner.py``
    arbitrates all overlapping candidates."""
    rope_candidates = rope.candidates(graph)
    norm_candidates = norm.candidates(graph)
    tile_block_candidates = tile_block.candidates(graph)

    reserved = frozenset(
        operation_id
        for candidate in (*rope_candidates, *norm_candidates, *tile_block_candidates)
        for operation_id in candidate.source_op_ids
    )
    reserved_for_gemm = frozenset(
        operation_id
        for candidate in (*rope_candidates, *norm_candidates)
        for operation_id in candidate.source_op_ids
    )

    chain_candidates = elementwise.candidates(graph, reserved)
    prologue_candidates = prologue.candidates(graph)
    flex_cands = attention.flex_candidates(graph)
    sdpa_cands = attention.sdpa_candidates(graph)
    pattern_cands = attention_eager.pattern_candidates(graph)
    attn_prologue_cands = attention_prologues.prologue_candidates(
        graph,
        (*rope_candidates, *norm_candidates, *chain_candidates),
        (*flex_cands, *sdpa_cands, *pattern_cands),
    )

    candidates: dict[str, list[RegionCandidate]] = {}
    for candidate in (
        *tile_block_candidates,
        *chain_candidates,
        *prologue_candidates,
        *gemm.epilogue_candidates(graph, reserved_for_gemm),
        *norm_candidates,
        *rope_candidates,
        *attn_prologue_cands,
        *flex_cands,
        *sdpa_cands,
        *pattern_cands,
    ):
        candidates.setdefault(candidate.source_op_ids[-1], []).append(candidate)
    return {tail: tuple(values) for tail, values in candidates.items()}


def _verify_regions(graph: ComputeGraph) -> None:
    source_ids = list(graph.ops)
    region_ids = [region.id for region in graph.regions]
    covered_ids = [
        operation_id for region in graph.regions for operation_id in region.source_op_ids
    ]
    if len(set(region_ids)) != len(region_ids) or covered_ids != source_ids:
        raise ValueError("Regions do not cover every source operation exactly once")

    candidate_ids = [
        candidate.id for region in graph.regions for candidate in region.fusion_candidates
    ]
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("Fusion candidate IDs are not unique")
    if set(candidate_ids).intersection(region_ids):
        raise ValueError("Fusion candidate IDs collide with region IDs")

    for region in graph.regions:
        for candidate in region.fusion_candidates:
            if not set(candidate.source_op_ids).issubset(graph.ops):
                raise ValueError(f"Candidate {candidate.id} references an unknown operation")
            if candidate.source_op_ids[-1] not in region.source_op_ids:
                raise ValueError(f"Candidate {candidate.id} is not attached to its tail region")
            for value_id in (*candidate.external_inputs, *candidate.live_outputs):
                if value_id not in graph.values:
                    raise ValueError(f"Candidate {candidate.id} references an unknown value")
            if any(
                graph.values[value_id].producer not in candidate.source_op_ids
                for value_id in candidate.live_outputs
            ):
                raise ValueError(f"Candidate {candidate.id} outputs a foreign value")
            if any(
                graph.values[value_id].producer in candidate.source_op_ids
                for value_id in candidate.external_inputs
            ):
                raise ValueError(f"Candidate {candidate.id} marks an internal value external")

            program = candidate.tensor_program
            if program is not None:
                if isinstance(program, RegionProgram):
                    stored_ids = {store.value_id for store in program.all_stores}
                else:
                    stored_ids = {program.store.value_id}
                if not stored_ids.issubset(candidate.live_outputs):
                    raise ValueError(
                        f"Candidate {candidate.id} does not output all program results"
                    )
                if not candidate.rejections:
                    if not set(candidate.live_outputs).issubset(stored_ids):
                        raise ValueError(
                            f"Candidate {candidate.id} drops live outputs "
                            f"{sorted(set(candidate.live_outputs) - stored_ids)}"
                        )
                    verify_program(program, graph)


__all__ = ["dump_region_graph", "form_regions"]
