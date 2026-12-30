"""Table-launch adapter for Hopper Quack GEMM (``quack_sm90``).

Implements ``TableGemmAdapter`` directly on ``QuackTableAdapter`` without
1:1 duplicating module-level wrapper functions.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from typing import Any

from ....interface import BodyConfig
from ...runtime.primitives import DESCRIPTORS_PER_GEMM
from ..contraction.gemm_common import (
    arrange_operands,
    cute_gemm_tensors,
    epilogue_loads,
    epilogue_source,
    paired_contraction,
    split_k_from_name,
)
from . import gemm

PROVIDER_NAME = "quack_sm90"
RUN_TABLE_ADD = True
MAX_CAPACITY = 200 * 1024


def split_k(body: BodyConfig) -> int:
    """K splits of a Quack body name; paired GEMMs stay unsplit."""
    return split_k_from_name(body.name)


def _field(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _sibling_eligible(item: Any) -> bool:
    if (
        _field(item, "splits", 1) != 1
        or _field(item, "paired", False)
        or _field(item, "add_to_output", False)
        or _field(item, "c_operand", None) is not None
        or _field(item, "bias", False)
        or not _field(item, "swap_ab", True)
        or _field(item, "stream_k", False)
        or _field(item, "fused", False)
    ):
        return False
    row_shape = _field(item, "row_shape") or _field(item, "mnk")
    tile = _field(item, "tile")
    return not (row_shape is not None and tile is not None and row_shape[0] % tile[0] != 0)


class QuackTableAdapter:
    """``TableGemmAdapter`` implementation for Hopper ``quack_sm90``."""

    provider_name: str = PROVIDER_NAME
    max_mbarriers: int = gemm.QUACK_MAX_MBARRIERS
    max_flags: int = gemm.QUACK_MAX_FLAGS
    descriptors_per_gemm: int = DESCRIPTORS_PER_GEMM
    run_table_add: bool = RUN_TABLE_ADD
    uses_shared_capacity: bool = True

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
        rows, columns = body.tiles.worker_tile_shape[:2]
        swap_ab = "swapab" in body.name
        paired = paired_contraction(program)
        if swap_ab:
            if columns != 64 or rows not in (16, 32, 64):
                raise ValueError(
                    f"Quack swapAB GEMM tile {body.tiles.worker_tile_shape} is not "
                    "64 features x 16/32/64 tokens"
                )
            tile = (columns, rows)
        else:
            if rows not in (64, 128) or columns not in (64, 128):
                raise ValueError(
                    f"Quack GEMM tile {body.tiles.worker_tile_shape} is not 64/128 x 64/128"
                )
            tile = (rows, columns)
        return (
            tile,
            1 if paired else split_k(body),
            gemm.has_bias(body),
            gemm.has_fused_epilogue(body),
            paired,
            swap_ab,
        )

    def c_operand_index(
        self,
        fused_loads: Sequence[Any],
        fused_layouts: Sequence[Any],
        rows: int,
        columns: int,
        paired: bool,
    ) -> int | None:
        if paired or len(fused_layouts) != len(fused_loads):
            return None
        for index, (load, layout) in enumerate(zip(fused_loads, fused_layouts, strict=True)):
            axes, shape, strides = tuple(load.axes), tuple(layout.shape), tuple(layout.strides)
            if len(shape) != len(axes) or not axes or axes[-1] != "o1":
                continue
            if rows == 1 and "o0" not in axes:
                token_axis = len(axes) - 2
                if token_axis < 0 or axes[token_axis] != 0:
                    continue
            elif "o0" in axes:
                token_axis = axes.index("o0")
            else:
                continue
            feature_axis = len(axes) - 1
            if (
                token_axis >= feature_axis
                or not all(axis == 0 for axis in axes[:token_axis])
                or not all(axis == 0 for axis in axes[token_axis + 1 : feature_axis])
                or any(
                    extent != 1
                    for extent in (*shape[:token_axis], *shape[token_axis + 1 : feature_axis])
                )
                or str(layout.dtype) != "torch.bfloat16"
                or shape[token_axis] != rows
                or shape[feature_axis] != columns
                or strides[feature_axis] != 1
                or (strides[token_axis] != columns and rows != 1)
            ):
                continue
            return index
        return None

    def shared_capacity(self, free_bytes: int) -> int:
        capacity = min(MAX_CAPACITY, free_bytes - 2048) // 1024 * 1024
        if capacity < 64 * 1024:
            raise ValueError(
                f"Quack GEMM needs at least 64 KiB of shared memory, {free_bytes} left"
            )
        return capacity

    def shared_bytes(self, capacity: int) -> int:
        return 1024 + capacity + 1024

    def staging_pointer(self) -> str:
        return "_gemm_scratch.data.data_ptr()"

    def table_import_spec(self) -> str:
        return (
            "from megabake.backends.cuda.bodies.sm90.quack_gemm import (\n"
            "    QuackGemmSm90,\n"
            "    build_quack_table_descriptors as build_table_descriptors,\n"
            ")\n"
            "from megabake.backends.cuda.runtime.primitives import table_descriptors\n"
        )

    def table_definition(
        self, spec: Mapping[str, Any], tile: tuple[int, int], epilogues: str
    ) -> str:
        tile_m = 64 if spec["paired"] else tile[0]
        return (
            f"{spec['symbol']} = QuackGemmSm90(\n"
            f"    {tile[1]},\n"
            + (f"    tile_m={tile_m},\n" if not spec["paired"] and tile_m != 64 else "")
            + f"    paired={bool(spec['paired'])!r},\n"
            f"    bias_features={spec['bias_features']},\n"
            + (f"    epilogues=({epilogues}),\n" if epilogues else "")
            + (f"    c_operand={spec['c_operand']},\n" if spec.get("c_operand") is not None else "")
            + ("    add_to_output=True,\n" if spec.get("add_to_output") else "")
            + f"    capacity={spec.get('capacity', gemm.QUACK_TABLE_SHARED_BYTES)},\n"
            + (f"    mnk={tuple(spec['mnk'])!r},\n" if spec.get("mnk") else "")
            + (f"    split_k={spec['splits']},\n" if spec.get("splits", 1) > 1 else "")
            + ("    stream_k=True,\n" if spec.get("stream_k") else "")
            + (
                f"    stream_k_slices={spec['stream_k_slices']},\n"
                if spec.get("stream_k_slices", 0) > 1
                else ""
            )
            + (
                f"    hybrid_tail={tuple(spec['hybrid_tail'])!r},\n"
                if spec.get("hybrid_tail")
                else ""
            )
            + (
                f"    segment_tiles={tuple(spec['segment_tiles'])!r},\n"
                if spec.get("segment_tiles")
                else ""
            )
            + (f"    mbar_offset={spec['mbar_offset']},\n" if spec.get("mbar_offset", -1) >= 0 else "")
            + (f"    flag_offset={spec['flag_offset']},\n" if spec.get("flag_offset", -1) >= 0 else "")
            + ("    swap_ab=False,\n" if not spec.get("swap_ab", True) else "")
            + ")"
        )

    def variant_key(self, spec: Mapping[str, Any]) -> tuple[Any, ...]:
        if spec.get("segment_tiles"):
            return (
                "grouped",
                tuple(spec.get("tile", ())),
                int(spec.get("scratch", 0)),
                tuple(spec.get("mnk", ())),
                tuple(spec["segment_tiles"]),
                int(spec.get("mbar_offset", -1)),
                int(spec.get("flag_offset", -1)),
            )
        hybrid = spec.get("hybrid_tail")
        return (
            PROVIDER_NAME,
            tuple(spec.get("tile", ())),
            int(spec.get("scratch", 0)),
            tuple(spec.get("mnk", ())),
            int(spec.get("splits", 1)),
            bool(spec.get("swap_ab", True)),
            bool(spec.get("bias", False)),
            bool(spec.get("paired", False)),
            spec.get("c_operand"),
            bool(spec.get("add_to_output", False)),
            bool(spec.get("stream_k", False)),
            int(spec.get("stream_k_slices", 0)),
            tuple(hybrid) if hybrid else None,
        )

    def can_group_siblings(self, leader: Any, follower: Any) -> bool:
        if not (_sibling_eligible(leader) and _sibling_eligible(follower)):
            return False
        l_shape = _field(leader, "row_shape") or _field(leader, "mnk")
        f_shape = _field(follower, "row_shape") or _field(follower, "mnk")
        if l_shape is not None and f_shape is not None:
            if (l_shape[1], l_shape[2]) != (f_shape[1], f_shape[2]):
                return False
        if _field(leader, "tile") != _field(follower, "tile"):
            return False
        if _field(leader, "scratch") != _field(follower, "scratch"):
            return False
        l_act = _field(leader, "activation_slot", _field(leader, "b_slot"))
        f_act = _field(follower, "activation_slot", _field(follower, "b_slot"))
        return not (l_act is not None and f_act is not None and l_act != f_act)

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
        return gemm.is_swap_ab(body)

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
        return gemm.analytical_quack_choice(
            out_tiles,
            k_tiles,
            token_rows,
            workers,
            tree,
            paired=paired,
            residual_add=residual_add,
            tiles_n=tiles_n,
        )

    def source_object(self) -> Any:
        from .quack_gemm import QuackGemmSm90

        return inspect.unwrap(QuackGemmSm90.run_table)


QUACK_TABLE_ADAPTER = QuackTableAdapter()
c_operand_index = QUACK_TABLE_ADAPTER.c_operand_index
can_group_siblings = QUACK_TABLE_ADAPTER.can_group_siblings
codegen_config = QUACK_TABLE_ADAPTER.codegen_config
shared_bytes = QUACK_TABLE_ADAPTER.shared_bytes
shared_capacity = QUACK_TABLE_ADAPTER.shared_capacity
source_object = QUACK_TABLE_ADAPTER.source_object
staging_pointer = QUACK_TABLE_ADAPTER.staging_pointer
table_definition = QUACK_TABLE_ADAPTER.table_definition
table_import_spec = QUACK_TABLE_ADAPTER.table_import_spec
variant_key = QUACK_TABLE_ADAPTER.variant_key

__all__ = [
    "MAX_CAPACITY",
    "PROVIDER_NAME",
    "QUACK_TABLE_ADAPTER",
    "RUN_TABLE_ADD",
    "QuackTableAdapter",
    "arrange_operands",
    "c_operand_index",
    "can_group_siblings",
    "codegen_config",
    "shared_bytes",
    "shared_capacity",
    "source_object",
    "split_k",
    "staging_pointer",
    "table_definition",
    "table_import_spec",
    "variant_key",
]
