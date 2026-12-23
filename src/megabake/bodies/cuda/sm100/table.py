"""SM100 GEMM launch and code-generation helpers."""

import inspect
import os

from . import gemm

PROVIDER_NAME = "sm100_tma"


def _acc_stages() -> int:
    return 2 if os.environ.get("MEGABAKE_SM100_PERSISTENT_STAGES") == "2" else 1


def widen_selection(selection, threads):
    return selection


def descriptor_splits(splits):
    return tuple(1 for _ in splits)


def arrange_operands(activation, weights, output):
    return (*weights, activation, output.t())


def codegen_config(body, program):
    if gemm.paired_contraction(program):
        raise ValueError("SM100 table GEMM does not support paired contractions")
    rows, columns = body.tiles.cta_shape[:2]
    return (
        (columns, rows),
        gemm.split_k(body),
        False,
        body.name.endswith("_epilogue"),
        False,
        True,
    )


def table_import():
    return (
        "from megabake.bodies.cuda.sm100.cutlass_gemm import (\n"
        "    Sm100CutlassForkGemm,\n"
        "    build_sm100_table_descriptors as build_table_descriptors,\n"
        ")\n"
        "from megabake.bodies.cuda.sm100.descriptors import table_descriptors\n"
    )


def table_definition(spec, tile, epilogues):
    stages = _acc_stages()
    return (
        f"{spec['symbol']} = Sm100CutlassForkGemm({tile[0]}, {spec['splits']}, {tile[1]}"
        f", acc_stages={stages}"
        + (f", epilogues=({epilogues})" if epilogues else "")
        + ")"
    )


def source_object():
    from .cutlass_gemm import PersistentDenseGemmKernel

    return inspect.unwrap(PersistentDenseGemmKernel.table_kernel)
