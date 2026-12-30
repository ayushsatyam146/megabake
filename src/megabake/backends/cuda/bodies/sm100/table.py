"""SM100 GEMM table-launch adapter (``sm100_tma``).

Implements ``TableGemmAdapter`` directly on ``Sm100TableAdapter`` without
1:1 duplicating module-level wrapper functions or ``cute_gemm_tensors``.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from typing import Any

from ....interface import BodyConfig
from ...config import env_str
from ...runtime.primitives import DESCRIPTORS_PER_GEMM
from ..contraction.gemm_common import (
    arrange_operands,
    cute_gemm_tensors,
    epilogue_loads,
    epilogue_source,
    paired_contraction,
)
from . import gemm

PROVIDER_NAME = "sm100_tma"


def _acc_stages() -> int:
    return 2 if env_str("MEGABAKE_SM100_PERSISTENT_STAGES") == "2" else 1


class Sm100TableAdapter:
    """``TableGemmAdapter`` implementation for Blackwell ``sm100_tma``."""

    provider_name: str = PROVIDER_NAME
    max_mbarriers: int = 0
    max_flags: int = 0
    descriptors_per_gemm: int = DESCRIPTORS_PER_GEMM
    run_table_add: bool = False
    uses_shared_capacity: bool = False

    def arrange_operands(
        self,
        activation: Any,
        weights: Sequence[Any],
        output: Any,
        *,
        swap_ab: bool = True,
    ) -> tuple[Any, ...]:
        return arrange_operands(activation, weights, output, swap_ab=swap_ab)

    def codegen_config(
        self, body: BodyConfig, program: Any
    ) -> tuple[tuple[int, int], int, bool, bool, bool, bool]:
        if paired_contraction(program):
            raise ValueError("SM100 table GEMM does not support paired contractions")
        rows, columns = body.tiles.worker_tile_shape[:2]
        return (
            (columns, rows),
            gemm.split_k(body),
            False,
            body.name.endswith("_epilogue"),
            False,
            True,
        )

    def c_operand_index(
        self,
        fused_loads: Sequence[Any],
        fused_layouts: Sequence[Any],
        rows: int,
        columns: int,
        paired: bool,
    ) -> int | None:
        del fused_loads, fused_layouts, rows, columns, paired
        return None

    def shared_capacity(self, free_bytes: int) -> int:
        del free_bytes
        return 0

    def shared_bytes(self, capacity: int) -> int:
        return capacity

    def staging_pointer(self) -> str:
        return ""

    def table_import_spec(self) -> str:
        return (
            "from megabake.backends.cuda.bodies.sm100.cutlass_gemm import (\n"
            "    Sm100CutlassForkGemm,\n"
            "    build_sm100_table_descriptors as build_table_descriptors,\n"
            ")\n"
            "from megabake.backends.cuda.runtime.primitives import table_descriptors\n"
        )

    def table_definition(
        self, spec: Mapping[str, Any], tile: tuple[int, int], epilogues: str
    ) -> str:
        stages = _acc_stages()
        return (
            f"{spec['symbol']} = Sm100CutlassForkGemm({tile[0]}, {spec['splits']}, {tile[1]}"
            f", acc_stages={stages}"
            + (f", epilogues=({epilogues})" if epilogues else "")
            + ")"
        )

    def variant_key(self, spec: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            PROVIDER_NAME,
            tuple(spec.get("tile", ())),
            int(spec.get("splits", 1)),
            bool(spec.get("fused", False)),
            _acc_stages(),
        )

    def can_group_siblings(self, leader: Any, follower: Any) -> bool:
        del leader, follower
        return False

    def epilogue_loads(self, program: Any) -> tuple[Any, ...]:
        return epilogue_loads(program)

    def epilogue_source(
        self,
        program: Any,
        body: BodyConfig,
        *,
        symbol: str,
        c_operand: int | None = None,
        paired: bool = False,
    ) -> str:
        del body, c_operand, paired
        return epilogue_source(program, symbol)

    def cute_gemm_tensors(self, *tensors: Any, splits: int = 1) -> tuple[Any, ...]:
        return cute_gemm_tensors(*tensors, splits=splits)

    def is_swap_ab(self, body: BodyConfig) -> bool:
        return body.provider == PROVIDER_NAME

    def select_analytical_choice(
        self,
        out_tiles: int,
        k_tiles: int,
        token_rows: int,
        workers: int,
        tree: Any,
        *,
        paired: bool = False,
        residual_add: bool = False,
        tiles_n: int = 1,
    ) -> Any:
        del out_tiles, k_tiles, token_rows, workers, tree, paired, residual_add, tiles_n
        return None

    def source_object(self) -> Any:
        from .cutlass_gemm import PersistentDenseGemmKernel

        return inspect.unwrap(PersistentDenseGemmKernel.table_kernel)


SM100_TABLE_ADAPTER = Sm100TableAdapter()
codegen_config = SM100_TABLE_ADAPTER.codegen_config
source_object = SM100_TABLE_ADAPTER.source_object
table_definition = SM100_TABLE_ADAPTER.table_definition
table_import_spec = SM100_TABLE_ADAPTER.table_import_spec
variant_key = SM100_TABLE_ADAPTER.variant_key

__all__ = [
    "PROVIDER_NAME",
    "SM100_TABLE_ADAPTER",
    "Sm100TableAdapter",
    "arrange_operands",
    "codegen_config",
    "cute_gemm_tensors",
    "source_object",
    "table_definition",
    "table_import_spec",
    "variant_key",
]
