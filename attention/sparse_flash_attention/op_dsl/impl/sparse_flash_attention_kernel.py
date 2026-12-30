# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from dataclasses import dataclass
import math
from types import SimpleNamespace
import cannbotdsl as cbd
import cannbotdsl.ops.cube as cube
import cannbotdsl.ops.reg as reg
import torch

from ..sparse_flash_attention_checks import PACKED_OUTPUT_DIM
from ..sparse_flash_attention_compile_env import (
    _PA_INPUT_ELEMS,
    _PA_LENGTH_REGION_ELEMS,
    _PA_OUTPUT_ELEMS,
    _PA_OUTPUT_WORDS,
    _PA_WINDOW_ALIGNMENT,
    WORD_BASE,
    _addr_tab_w,
    _addr_vec_mode,
    _device_pa_block_table_width,
    _pa_address_dtype,
    _pa_index_region_width,
    _pa_narrow_enabled,
    _pa_window_cols,
    _q_storage_dtype,
)

# Query hardware directly; the attention entry does not require a metadata kernel.
AIC_CORE_MAX_NUM = 36


def _get_cube_core_num(device=None):
    try:
        limits = torch.npu.get_stream_limit(torch.npu.current_stream(device))
    except (AttributeError, RuntimeError):
        limits = {}
    props = torch.npu.get_device_properties(device)
    cubes = limits.get("cube_core_num", 0) or props.cube_core_num
    vectors = limits.get("vector_core_num", 0) or props.vector_core_num
    return min(cubes, vectors // 2, AIC_CORE_MAX_NUM)


_NZ_ROW = 16
_Q_STORAGE_BYTES = 2
TILE = 64
_L0B_SLOTS = 4

# Compile-time shape contract.
D = PACKED_OUTPUT_DIM  # V/output dimension.
D_QK = 576
_ROPE_DIM = D_QK - D
TILE_N = 128  # KV tokens per S2 task.
CUBE_HEAD_TILE = 64
_VECTOR_SUBBLOCKS = 2
VECTOR_HEAD_TILE = CUBE_HEAD_TILE // _VECTOR_SUBBLOCKS
_M48_CUBE_HEADS = 48
_M48_VEC_HEADS = _M48_CUBE_HEADS // _VECTOR_SUBBLOCKS
_M48_LOWER_D = 384
_M48_UPPER_D = D_QK - _M48_LOWER_D
_QUERY_HEADS_96 = 96
_OUTPUT_HALF_D = D // 2
_OUTPUT_HALVES = 2
_PV_COLS_PER_HALF = _OUTPUT_HALF_D // TILE
_NZ_BLOCK_BYTES = _NZ_ROW * _NZ_ROW * _Q_STORAGE_BYTES
_COMMON_PAGE_SIZE = 128
_V16_LANES = 128
_V16_HALF_LANES = 64

# Compile-time layout values, passed explicitly through Constexpr to SfaKernel.
KV_LAYOUT_PA_BSND = 0
KV_LAYOUT_BSND = 1
KV_LAYOUT_TND = 2
_KV_LAYOUT_CODES = {
    "PA_BSND": KV_LAYOUT_PA_BSND,
    "BSND": KV_LAYOUT_BSND,
    "TND": KV_LAYOUT_TND,
}

# L2 policy was calibrated on the 512-channel payload. DMA includes RoPE.
_KV_PAYLOAD_BYTES = D * _Q_STORAGE_BYTES
_KV_ROW_BYTES = D_QK * _Q_STORAGE_BYTES
_KV_HALVES = 2
_KV_HALF_ROWS = TILE_N // _KV_HALVES
_KV_ROWS_PER_AIV = _KV_HALF_ROWS // _VECTOR_SUBBLOCKS
_V0_ROWS = _NZ_ROW
_V0_FRAGMENTS = _KV_ROWS_PER_AIV // _V0_ROWS
_GATHER_ROWS = 4
_P_GROUPS_PER_HALF = (TILE_N // _NZ_ROW) // _KV_HALVES
_DELAY_SLOTS = 8
_DELAY_FIELD_NAMES = (
    "local_query_row",
    "kv_tile_index",
    "tick",
    "is_last",
    "is_first",
    "sum_slot",
    "valid_kv_rows",
)
_DELAY_FIELDS = len(_DELAY_FIELD_NAMES) + 1  # Reserved trailing slot keeps stride 8.
_DELAY_CAPACITY = _DELAY_SLOTS * _DELAY_FIELDS
# Empirical midpoint for the selected-KV payload upper bound, not hardware L2
# capacity or a measured transition point.
_KV_NOALLOC_THRESHOLD_BYTES = 256 * 1024 * 1024

# Preserve the existing GM bytes per Cube: its size encodes the launch grid.
# This allocation is not used for split-query partial results.
_LAUNCH_BYTES_PER_CORE = 263168

# BF16/FP16 KV is laid out in UB then written directly to the shared L1 ring.

# Sentinel beyond every valid query index; prevents reads past the final cu_q span.
_ADDR_M_INF = 1 << 40

# L1 per AIC: KV 432 KiB + Q/reserved tail 72 KiB + bank gap 4 KiB = 508 KiB.
# KV remains live through QK/PV; P aliases the KV rope area after QK.
_KV_RING = 3  # KV slots shared by QK and PV.

# UB/GM paired-copy source stride is encoded in an unsigned 39-bit field.
_DMA_SOURCE_STRIDE_MAX_BYTES = (1 << 39) - 1


def _pa_input_view(slot, begin, count):
    return cbd.from_tensor(slot, layout=cbd.make_layout((1, _PA_INPUT_ELEMS)))[
        0:1, begin : begin + count
    ]


def _i64(gm, *idx):
    raw = gm[idx] if len(idx) > 1 else gm[idx[0]]
    # Extend int32 GM indices to int64 before physical-address multiplication.
    return cbd.dtypes.int64(raw)


class Kvcache:
    """Resolve PA_BSND block-table indices to physical pages and row offsets.

    Block-table values are global physical page indices; batch selects the table.
    Runtime page sizes need not be powers of two.
    """

    @cbd.jit
    def pa_blk_off(self, block_table_gm, logical_kv_index, batch_index, page_size):
        # Common page size avoids runtime division; all other sizes remain valid.
        logical_page = cbd.dtypes.int64(0)
        page_offset = cbd.dtypes.int64(0)
        if page_size == _COMMON_PAGE_SIZE:
            logical_page = logical_kv_index // _COMMON_PAGE_SIZE
            page_offset = logical_kv_index % _COMMON_PAGE_SIZE
        else:
            logical_page = logical_kv_index // page_size
            page_offset = logical_kv_index % page_size
        return _i64(block_table_gm, batch_index, logical_page), page_offset


def _rope_p_alias_ring(kv_ring, heads):
    """Give P a producer/consumer identity over ordinary allocated KV rope.

    No storage is allocated and no on-chip-space/manual placement is used.
    The source allocation remains owned by the KV ring, including rewind.
    The independent resource prevents auto-sync from merging QK and PV reads.
    """
    from cannbotdsl._mlir import ir
    from cannbotdsl._mlir.dialects import cannbotir
    from cannbotdsl.core.ir_transport import unwrap_operand

    slots = tuple(
        cbd.from_tensor(
            cbd.Tensor._from_ir(value),
            layout=cbd.make_layout((heads, _ROPE_DIM)),
            offset=_ROPE_DIM * D * _Q_STORAGE_BYTES,
            data_format="nz",
        )
        for value in kv_ring._slot_storage_values
    )
    alias = object.__new__(cbd.RingBuffer)
    alias._depth, alias._mem_loc = len(slots), cbd.MemLoc.L1
    alias._size_bytes = (
        ((heads + _NZ_ROW - 1) // _NZ_ROW * _NZ_ROW) * _ROPE_DIM * _Q_STORAGE_BYTES
    )
    alias._alignment = _NZ_BLOCK_BYTES
    alias._logical_layout_value = unwrap_operand(slots[0].layout)
    alias._physical_layout_value = unwrap_operand(slots[0].physical_layout)
    alias._layout_ir_value = unwrap_operand(slots[0])
    alias._resource = cannbotir.RingBufferResourceOp.build_generic(
        results=[ir.NoneType.get()], operands=[]
    ).results[0]
    bound = []
    for index, slot in enumerate(slots):
        marker = cannbotir.RingBufferSlotOp.build_generic(
            results=[unwrap_operand(slot).type],
            operands=[unwrap_operand(slot), alias._resource],
            attributes={
                "slot": ir.IntegerAttr.get(ir.IntegerType.get_signless(64), index)
            },
        )
        bound.append(unwrap_operand(marker.results[0]))
    alias._root_ir_value = alias._ir_value = cannbotir.MakeRingBufferOp.build_generic(
        operands=bound
    ).results[0]
    return alias


def _head_c_view(tensor, rows, cols):
    return cbd.from_tensor(
        tensor, layout=cbd.make_layout((rows, cols)), data_format=tensor.data_format
    )


def _head_nz_view(tensor, rows, cols):
    return cbd.from_tensor(
        tensor, layout=cbd.make_layout((rows, cols)), data_format="nz"
    )


def _qk_tail_b_operand(tensor, rows, aligned_rows, row_start):
    # Pack each D16 plane to the aligned live N pitch used by MMAD.
    aligned_row_blocks = (rows + _NZ_ROW - 1) // _NZ_ROW
    return cbd.from_tensor(
        tensor,
        layout=cbd.make_layout((rows, TILE)),
        offset=row_start * _NZ_ROW * _Q_STORAGE_BYTES,
        physical_layout=cbd.make_layout(
            (TILE // _NZ_ROW, aligned_row_blocks, _NZ_ROW, _NZ_ROW),
            stride=(
                aligned_rows * _NZ_ROW,
                _NZ_ROW * _NZ_ROW,
                _NZ_ROW,
                1,
            ),
        ),
    )


def _compute_nz_view(tensor, rows, cols):
    # Use a compact active NZ view inside a larger owned allocation.
    # Rebuild the physical pitch from active rows, never inherit the capacity pitch.
    aligned_row_blocks = (rows + _NZ_ROW - 1) // _NZ_ROW
    return cbd.from_tensor(
        tensor,
        layout=cbd.make_layout((rows, cols)),
        data_format="nz",
        physical_layout=cbd.make_layout(
            (cols // _NZ_ROW, aligned_row_blocks, _NZ_ROW, _NZ_ROW),
            stride=(
                aligned_row_blocks * _NZ_ROW * _NZ_ROW,
                _NZ_ROW * _NZ_ROW,
                _NZ_ROW,
                1,
            ),
        ),
    )


class Matmul:
    """Load Q/KV into L1, compute QK and PV, and send results through FIXPIPE.

    Q uses two head halves for M64, or D384/D192 segments for M48.
    Lower/upper KV each use three [64,576] slots, with P aliasing the rope area.
    C1/C2 share four L0A and four L0B slots. QK has one [64,128]
    accumulator; PV has eight independent [64,64] accumulators.
    """

    def __init__(self, tile_cube_m, tile_vec_m, tile_n):
        self.tile_cube_m = tile_cube_m
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n

        self.q_lower_storage = cbd.Buffer(
            cbd.MemLoc.L1,
            _q_storage_dtype(),
            cbd.make_layout((tile_vec_m, D_QK)),
            data_format="nz",
        )
        self.kv_channels = [
            cbd.RingBuffer(
                cbd.MemLoc.L1,
                _q_storage_dtype(),
                cbd.make_layout((tile_n // 2 * D_QK,)),
                data_format="nd",
                depth=_KV_RING,
            )
        ]
        # Ordinary allocation preserves rewind management and the 4 KiB bank gap.
        self._l1_bank_padding = cbd.Buffer(
            cbd.MemLoc.L1, cbd.dtypes.uint8, cbd.make_layout((4096,)), data_format="nd"
        )
        self.kv_channels.append(
            cbd.RingBuffer(
                cbd.MemLoc.L1,
                _q_storage_dtype(),
                cbd.make_layout((tile_n // 2 * D_QK,)),
                data_format="nd",
                depth=_KV_RING,
            )
        )
        self.q_upper_storage = cbd.Buffer(
            cbd.MemLoc.L1,
            _q_storage_dtype(),
            cbd.make_layout((tile_vec_m, D_QK)),
            data_format="nz",
        )
        self.p_channels = [
            _rope_p_alias_ring(channel, tile_cube_m) for channel in self.kv_channels
        ]
        self.l0a = cbd.RingBuffer(
            cbd.MemLoc.L0A,
            _q_storage_dtype(),
            cbd.make_layout((tile_cube_m, tile_n)),
            depth=4,
            data_format="nz",
            physical_layout=cbd.make_layout(
                (
                    tile_n // _NZ_ROW,
                    (tile_cube_m + _NZ_ROW - 1) // _NZ_ROW,
                    _NZ_ROW,
                    _NZ_ROW,
                ),
                stride=(
                    ((tile_cube_m + _NZ_ROW - 1) // _NZ_ROW * _NZ_ROW * _NZ_ROW),
                    _NZ_ROW * _NZ_ROW,
                    _NZ_ROW,
                    1,
                ),
            ),
        )
        self.l0b = [
            cbd.Buffer(
                cbd.MemLoc.L0B,
                dtype=_q_storage_dtype(),
                data_format="nz",
                layout=cbd.make_layout((tile_n, TILE)),
                physical_layout=cbd.make_layout(
                    (
                        TILE // _NZ_ROW,
                        tile_n // _NZ_ROW,
                        _NZ_ROW,
                        _NZ_ROW,
                    ),
                    stride=(
                        tile_n * _NZ_ROW,
                        _NZ_ROW * _NZ_ROW,
                        _NZ_ROW,
                        1,
                    ),
                ),
            )
            for _ in range(_L0B_SLOTS)
        ]
        self.l0c_pv = [
            cbd.Buffer(
                cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((tile_cube_m, TILE))
            )
            for _ in range(D // TILE)
        ]
        self.l0c_qk = cbd.Buffer(
            cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((tile_cube_m, tile_n))
        )

    @cbd.jit
    def load_q(self, q_tile_gm):
        if self.cube_heads == _M48_CUBE_HEADS:
            lower = _compute_nz_view(
                self.q_lower_storage, _M48_CUBE_HEADS, _M48_LOWER_D
            )
            upper = _compute_nz_view(
                self.q_upper_storage, _M48_CUBE_HEADS, _M48_UPPER_D
            )
            cbd.mem_copy(
                lower,
                q_tile_gm[0:_M48_CUBE_HEADS, 0:_M48_LOWER_D],
                cbd.copy_options(l2_cache_ctl=4),
            )
            cbd.mem_copy(
                upper,
                q_tile_gm[0:_M48_CUBE_HEADS, _M48_LOWER_D:D_QK],
                cbd.copy_options(l2_cache_ctl=4),
            )
        else:
            for half in cbd.range_constexpr(2):
                target = self.q_lower_storage if half == 0 else self.q_upper_storage
                lo = half * self.tile_vec_m
                hi = lo + self.tile_vec_m
                cbd.mem_copy(
                    target, q_tile_gm[lo:hi, 0:D_QK], cbd.copy_options(l2_cache_ctl=4)
                )

    @cbd.jit
    def bmm1_fanout_q(self, kv_lower_rows_l1, kv_upper_rows_l1, valid_kv_rows):
        cube.set_mmad_direction("m")
        half_rows = self.tile_n // 2
        aligned_rows = (valid_kv_rows + _NZ_ROW - 1) // _NZ_ROW * _NZ_ROW
        lower_rows = min(aligned_rows, half_rows)
        upper_rows = max(aligned_rows - half_rows, 0)
        # Read a dummy upper face to consume the AIV's ring transaction.
        upper_copy_rows = upper_rows if upper_rows > 0 else _NZ_ROW
        upper_row_start = (
            half_rows if upper_rows > 0 else aligned_rows * (TILE // _NZ_ROW)
        )
        score = _head_c_view(self.l0c_qk, self.cube_heads, valid_kv_rows)
        q_lower_m48 = _compute_nz_view(
            self.q_lower_storage, _M48_CUBE_HEADS, _M48_LOWER_D
        )
        q_upper_m48 = _compute_nz_view(
            self.q_upper_storage, _M48_CUBE_HEADS, _M48_UPPER_D
        )
        kv_lower_view = _head_nz_view(kv_lower_rows_l1, half_rows, D_QK)
        kv_upper_view = _head_nz_view(kv_upper_rows_l1, half_rows, D_QK)
        for col in cbd.range_constexpr(D_QK // TILE):
            a_raw = self.l0a.next_write()
            # The DSL infers the compact L0 pitch from the active M. An
            # explicitly calculated dynamic pitch cannot be proven by 0.8.5.
            a_slot = _head_nz_view(a_raw, self.cube_heads, TILE)
            if self.cube_heads == _M48_CUBE_HEADS:
                target = _compute_nz_view(a_raw, _M48_CUBE_HEADS, TILE)
                if cbd.const_expr(col < _M48_LOWER_D // TILE):
                    cbd.mem_copy(
                        target,
                        cbd.tile_slice(q_lower_m48, (_M48_CUBE_HEADS, TILE), (0, col)),
                    )
                else:
                    cbd.mem_copy(
                        target,
                        cbd.tile_slice(
                            q_upper_m48,
                            (_M48_CUBE_HEADS, TILE),
                            (0, col - _M48_LOWER_D // TILE),
                        ),
                    )
            else:
                target = _compute_nz_view(a_raw, self.tile_cube_m, TILE)
                cbd.mem_copy(
                    cbd.tile_slice(target, (self.tile_vec_m, TILE), (0, 0)),
                    cbd.tile_slice(
                        self.q_lower_storage, (self.tile_vec_m, TILE), (0, col)
                    ),
                )
                cbd.mem_copy(
                    cbd.tile_slice(target, (self.tile_vec_m, TILE), (1, 0)),
                    cbd.tile_slice(
                        self.q_upper_storage, (self.tile_vec_m, TILE), (0, col)
                    ),
                )
            b_raw = self.l0b[col % _L0B_SLOTS]
            kv_lower_tile = cbd.tile_slice(
                kv_lower_view,
                (half_rows, TILE),
                (0, col),
            )
            kv_upper_tile = cbd.tile_slice(
                kv_upper_view,
                (half_rows, TILE),
                (0, col),
            )
            cbd.mem_copy(
                _qk_tail_b_operand(b_raw, lower_rows, aligned_rows, 0),
                kv_lower_tile[0:lower_rows, 0:TILE],
            )
            cbd.mem_copy(
                _qk_tail_b_operand(
                    b_raw, upper_copy_rows, aligned_rows, upper_row_start
                ),
                kv_upper_tile[0:upper_copy_rows, 0:TILE],
            )
            score = cbd.matmul(
                score,
                a_slot,
                _head_nz_view(b_raw, valid_kv_rows, TILE),
                init=(col == 0),
                unit_flag=3 if col == D_QK // TILE - 1 else 2,
            )

    @cbd.jit
    def store_s(self, buf_score, valid_kv_rows):
        score = _head_c_view(self.l0c_qk, self.cube_heads, valid_kv_rows)
        cbd.mem_copy(
            buf_score[0 : self.cube_heads // 2, 0:valid_kv_rows],
            score.partition(dim=0),
            options=cbd.copy_options(unit_flag=3),
        )

    @cbd.jit
    def compute_pv_fanout(
        self, p_l1, results, kv_lower_rows_l1, kv_upper_rows_l1, is_first, valid_kv_rows,
    ):  # fmt: skip
        cube.set_mmad_direction("n")
        cube_head_count = self.cube_heads
        vec_head_count = cube_head_count // 2
        a_slot = _head_nz_view(self.l0a.next_write(), cube_head_count, self.tile_n)
        half_rows = self.tile_n // 2
        aligned_rows = (valid_kv_rows + _NZ_ROW - 1) // _NZ_ROW * _NZ_ROW
        lower_rows = min(aligned_rows, half_rows)
        upper_rows = max(aligned_rows - half_rows, 0)
        upper_copy_rows = upper_rows if upper_rows > 0 else _NZ_ROW
        kv_lower_view = _head_nz_view(kv_lower_rows_l1, half_rows, D_QK)
        kv_upper_view = _head_nz_view(kv_upper_rows_l1, half_rows, D_QK)
        for col in cbd.range_constexpr(D // TILE):
            b_raw = self.l0b[col % _L0B_SLOTS]
            kv_lower_tile = cbd.tile_slice(
                kv_lower_view,
                (half_rows, TILE),
                (0, col),
            )
            kv_upper_tile = cbd.tile_slice(
                kv_upper_view,
                (half_rows, TILE),
                (0, col),
            )
            cbd.mem_copy(
                _head_nz_view(b_raw, TILE, lower_rows),
                kv_lower_tile[0:lower_rows, 0:TILE].permute(1, 0),
            )
            # Both L1 rings still publish a slot for the tail.
            cbd.mem_copy(
                cbd.from_tensor(
                    b_raw,
                    layout=cbd.make_layout((TILE, upper_copy_rows)),
                    offset=TILE * half_rows * _Q_STORAGE_BYTES,
                    data_format="nz",
                ),
                kv_upper_tile[0:upper_copy_rows, 0:TILE].permute(1, 0),
            )
            if cbd.const_expr(col == 0):
                lo = _head_nz_view(p_l1[0], cube_head_count, half_rows)
                hi = _head_nz_view(p_l1[1], cube_head_count, half_rows)
                cbd.mem_copy(
                    a_slot[0:cube_head_count, 0:lower_rows],
                    lo[0:cube_head_count, 0:lower_rows],
                )
                cbd.mem_copy(
                    a_slot[0:cube_head_count, half_rows : half_rows + upper_copy_rows],
                    hi[0:cube_head_count, 0:upper_copy_rows],
                )
            pv = cbd.matmul(
                _head_c_view(self.l0c_pv[col], cube_head_count, TILE),
                _head_nz_view(a_slot, cube_head_count, aligned_rows),
                _head_nz_view(b_raw, TILE, aligned_rows),
                init=True,
                unit_flag=0,
            )
            result_channel = results[col // _PV_COLS_PER_HALF]
            row = (1 - is_first) * vec_head_count
            col_start = (col % _PV_COLS_PER_HALF) * TILE
            target = result_channel[
                row : row + vec_head_count, col_start : col_start + TILE
            ]
            cbd.mem_copy(
                target,
                pv.partition(dim=0),
                options=cbd.copy_options(unit_flag=0),
            )


class Vector:
    """Compute online softmax and output accumulation for this AIV head tile.

    For old state (m,l,o) and scaled scores s:
      m_new = max(m, max(s)); alpha = exp(m-m_new); p = exp(s-m_new).
      l_new = alpha*l + sum(p); o_new = alpha*o + Q_T(p) @ KV.
    Only valid columns contribute to max, exponent/P and denominator.
    Sinks seed (m=sink,l=1,o=0) without a value contribution. Final output is
    Q_T(o/l), with max/sum statistics. A zero sink still contributes exp(0)=1.
    Double-buffer max/sum by nonempty query and alpha by tick. The two 256-column
    output halves serve the two D halves of the same query; neither half may be
    reused before its copy write-back completes.
    """

    def __init__(self, tile_vec_m, tile_d):
        self.tile_vec_m = tile_vec_m
        self.tile_d = tile_d

        # Double-buffer max/sum by query and exp by task tick.
        self.sm_max_tb = [
            cbd.Buffer(
                cbd.MemLoc.UB,
                cbd.dtypes.float32,
                cbd.make_layout((tile_vec_m, 2)),
            )
            for _ in range(2)
        ]
        self.sm_sum_tb = [
            cbd.Buffer(
                cbd.MemLoc.UB,
                cbd.dtypes.float32,
                cbd.make_layout((tile_vec_m, 2)),
            )
            for _ in range(2)
        ]
        self.sm_exp_tb = [
            cbd.Buffer(
                cbd.MemLoc.UB,
                cbd.dtypes.float32,
                cbd.make_layout((tile_vec_m, 2)),
            )
            for _ in range(2)
        ]

        self.lse_ub = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((tile_vec_m, 1))
        )
        self.lse_view = cbd.from_tensor(
            self.lse_ub, layout=cbd.make_layout((tile_vec_m,))
        )
        # Main-loop output views are bound independently for each 256-column half.

        self.sinks_ub = cbd.Buffer(
            cbd.MemLoc.UB,
            cbd.dtypes.float32,
            cbd.make_layout((1, tile_vec_m)),
        )

    def bind_result(self, results):
        self.result_views = results
        self.out_halves = [
            cbd.from_tensor(
                results[half * 2 + 1],
                _q_storage_dtype(),
                layout=cbd.make_layout(
                    (self.tile_vec_m, _OUTPUT_HALF_D), stride=(D, 1)
                ),
            )
            for half in range(_OUTPUT_HALVES)
        ]

    @cbd.jit
    def softmax_rest_full(
        self, sum_slot, tick, scale, first, all_valid, buf_score, buf_p, valid_kv_rows, has_sink,
    ):  # fmt: skip
        """Update online softmax state and pack the probability tile into NZ order.

        ``sum_slot`` selects the double-buffered max/sum slot, ``tick`` selects
        the alpha slot, and ``first``/``has_sink`` seed the sink-only state.
        """
        sm_max = self.sm_max_tb[sum_slot % 2]
        sm_sum = self.sm_sum_tb[sum_slot % 2]
        sm_exp = self.sm_exp_tb[tick % 2]
        # VF softmax: reduce QK scores, update online state and pack Q_T P in NZ order.
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            mask16 = reg.full_mask(elem_bits=16)
            vec_head_count = cbd.dtypes.int32(self.vec_heads)
            state_mask, _ = reg.update_mask(2 * vec_head_count, elem_bits=32)
            heads_mask, _ = reg.update_mask(vec_head_count, elem_bits=32)
            # Keep two FP32 copies per head for the interleaved online softmax state.
            two_lanes, _ = reg.update_mask(2, elem_bits=32)
            softmax_state_offset = 0
            if cbd.const_expr(first and has_sink):
                sink = reg.vload(self.sinks_ub)
                neg_inf = reg.veqs(
                    reg.vreinterpret(sink, cbd.dtypes.uint32),
                    0xFF800000,
                    mask=heads_mask,
                )
                pos_inf = reg.veqs(
                    reg.vreinterpret(sink, cbd.dtypes.uint32),
                    0x7F800000,
                    mask=heads_mask,
                )
                unscaled_sink_reg = reg.vmuls(sink, 1.0 / scale, mask=heads_mask)
                unscaled_sink_reg = reg.vdups(
                    (-3.4028234663852886e38),
                    cbd.dtypes.float32,
                    mask=neg_inf,
                    mode="merging",
                    merge=unscaled_sink_reg,
                )
                unscaled_sink_reg = reg.vdups(
                    -(-3.4028234663852886e38),
                    cbd.dtypes.float32,
                    mask=pos_inf,
                    mode="merging",
                    merge=unscaled_sink_reg,
                )
                replicated, _ = reg.vinterleave(unscaled_sink_reg, unscaled_sink_reg)
                reg.vstore(sm_max, softmax_state_offset, replicated, state_mask)
                initial_sum = reg.vdups(1.0, cbd.dtypes.float32)
                initial_sum = reg.vdups(
                    0.0,
                    cbd.dtypes.float32,
                    mask=neg_inf,
                    mode="merging",
                    merge=initial_sum,
                )
                replicated, _ = reg.vinterleave(initial_sum, initial_sum)
                reg.vstore(sm_sum, softmax_state_offset, replicated, state_mask)
                # Order these state stores before the following state loads.
                reg.vmem_bar("vst_vld")
            if cbd.const_expr(not first or has_sink):
                old_max = reg.vload(sm_max, softmax_state_offset)
                reg.vmem_bar("vld_vst")
                old_sum = reg.vload(sm_sum, softmax_state_offset)
                old_max = reg.vmuls(old_max, scale, mask=state_mask)

            neg_inf_reg = reg.vreinterpret(
                reg.vdups(0xFF800000, cbd.dtypes.uint32), cbd.dtypes.float32
            )
            if cbd.const_expr(not all_valid):
                even_index_reg = reg.vmuls(
                    reg.varange(0, cbd.dtypes.int32), 2, mask=mask
                )
                odd_index_reg = reg.vadds(even_index_reg, 1, mask=mask)
                invalid_even = reg.vges(
                    even_index_reg, cbd.dtypes.int32(valid_kv_rows), mask=mask
                )
                invalid_odd = reg.vges(
                    odd_index_reg, cbd.dtypes.int32(valid_kv_rows), mask=mask
                )
            max_cursor = reg.vsqueeze_and_storeunalign_init(sm_max)
            # Explicit int32 loop values select the VF scalar ABI.
            for query_head_row in cbd.range(
                cbd.dtypes.int32(0),
                vec_head_count,
                cbd.dtypes.int32(1),
                unroll=1,
            ):
                score_even_reg, score_odd_reg = reg.vload_deinterleave(
                    buf_score, query_head_row * TILE_N
                )
                if cbd.const_expr(not all_valid):
                    score_even_reg = reg.vselect(
                        neg_inf_reg, score_even_reg, cond_mask=invalid_even
                    )
                    score_odd_reg = reg.vselect(
                        neg_inf_reg, score_odd_reg, cond_mask=invalid_odd
                    )
                row_max_reg = reg.vmax(
                    reg.vreduce_max(score_even_reg, mask=mask),
                    reg.vreduce_max(score_odd_reg, mask=mask),
                    mask=mask,
                )
                row_max_reg = reg.vdup(row_max_reg, mask=mask)
                if cbd.const_expr(first and not has_sink):
                    prior_max_reg = reg.vdups(
                        (-3.4028234663852886e38), cbd.dtypes.float32
                    )
                else:
                    prior_max_reg = reg.vload_broadcast(
                        sm_max, softmax_state_offset + 2 * query_head_row
                    )
                row_max_reg = reg.vmax(row_max_reg, prior_max_reg, mask=mask)
                reg.vsqueeze_and_storeunalign(
                    sm_max,
                    softmax_state_offset,
                    row_max_reg,
                    max_cursor,
                    mask=two_lanes,
                )
            reg.vsqueeze_and_storeunalign_finalize(
                sm_max, softmax_state_offset, max_cursor
            )
            reg.vmem_bar("vst_vld")
            if cbd.const_expr(not first or has_sink):
                row_max_reg = reg.vmuls(
                    reg.vload(sm_max, softmax_state_offset),
                    scale,
                    mask=state_mask,
                )
                rescale_factor_reg = reg.vexp_sub(old_max, row_max_reg, mask=state_mask)
                reg.vstore(
                    sm_exp,
                    0,
                    rescale_factor_reg,
                    state_mask,
                )
            sum_cursor = reg.vsqueeze_and_storeunalign_init(sm_sum)
            for query_head_row in cbd.range(
                cbd.dtypes.int32(0),
                vec_head_count,
                cbd.dtypes.int32(1),
                unroll=1,
            ):
                score_even_reg, score_odd_reg = reg.vload_deinterleave(
                    buf_score, query_head_row * TILE_N
                )
                if cbd.const_expr(not all_valid):
                    score_even_reg = reg.vselect(
                        neg_inf_reg, score_even_reg, cond_mask=invalid_even
                    )
                    score_odd_reg = reg.vselect(
                        neg_inf_reg, score_odd_reg, cond_mask=invalid_odd
                    )
                row_max_reg = reg.vmuls(
                    reg.vload_broadcast(
                        sm_max, softmax_state_offset + 2 * query_head_row
                    ),
                    scale,
                    mask=mask,
                )
                exp_even_reg = reg.vexp_sub(
                    reg.vmuls(score_even_reg, scale, mask=mask), row_max_reg, mask=mask
                )
                exp_odd_reg = reg.vexp_sub(
                    reg.vmuls(score_odd_reg, scale, mask=mask), row_max_reg, mask=mask
                )
                row_sum_reg = reg.vadd(
                    reg.vreduce_sum(exp_even_reg, mask=mask),
                    reg.vreduce_sum(exp_odd_reg, mask=mask),
                    mask=mask,
                )
                row_sum_reg = reg.vdup(row_sum_reg, mask=mask)
                reg.vsqueeze_and_storeunalign(
                    sm_sum,
                    softmax_state_offset,
                    row_sum_reg,
                    sum_cursor,
                    mask=two_lanes,
                )
                p_even_reg = reg.vcast(
                    exp_even_reg,
                    _q_storage_dtype(),
                    mask=mask,
                    rounding="rn",
                    reg_layout=reg.RegLayout.ZERO,
                )
                p_odd_reg = reg.vcast(
                    exp_odd_reg,
                    _q_storage_dtype(),
                    mask=mask,
                    rounding="rn",
                    reg_layout=reg.RegLayout.ONE,
                )
                packed_p_reg = reg.vadd(p_even_reg, p_odd_reg, mask=mask16)
                reg.vstore_strided(
                    buf_p,
                    query_head_row * _NZ_ROW,
                    packed_p_reg,
                    mask16,
                    block_stride=vec_head_count + 1,
                    repeat_stride=0,
                )
            reg.vsqueeze_and_storeunalign_finalize(
                sm_sum, softmax_state_offset, sum_cursor
            )
            if cbd.const_expr(not first or has_sink):
                reg.vmem_bar("vst_vld")
                row_sum_reg = reg.vmadd(
                    old_sum,
                    rescale_factor_reg,
                    reg.vload(sm_sum, softmax_state_offset),
                    mask=state_mask,
                )
                reg.vstore(sm_sum, softmax_state_offset, row_sum_reg, state_mask)

    @cbd.jit
    def finalize_softmax_state(self, sum_slot: int, scale):
        # Compact duplicated head state; retain scaled max/sum for statistics.
        sm_max = self.sm_max_tb[sum_slot]
        sm_sum = self.sm_sum_tb[sum_slot]
        with cbd.vf(mode="simd"):
            mask, _ = reg.update_mask(self.vec_heads, elem_bits=32)
            maximum = reg.vload(sm_max, 0)
            total = reg.vload(sm_sum, 0)
            maximum, _ = reg.vdeinterleave(maximum, maximum)
            total, _ = reg.vdeinterleave(total, total)
            reg.vstore(sm_max, 0, reg.vmuls(maximum, scale, mask=mask), mask)
            reg.vstore(sm_sum, 0, total, mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def update_o(
        self, half, first, last, exp_idx: int, sum_slot: int, pack_output=False,
    ):  # fmt: skip
        sm_exp = self.sm_exp_tb[exp_idx]
        sm_sum = self.sm_sum_tb[sum_slot]
        accumulator = self.result_views[half * 2]
        partial = self.result_views[half * 2 + 1]
        out = self.out_halves[half]
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            for row in range(self.vec_heads):
                alpha = reg.vdups(1.0, cbd.dtypes.float32)
                denorm = reg.vdups(1.0, cbd.dtypes.float32)
                if cbd.const_expr(not first):
                    alpha = reg.vload_broadcast(sm_exp, row * 2)
                if cbd.const_expr(last):
                    denorm = reg.vdiv(
                        reg.vdups(1.0, cbd.dtypes.float32),
                        reg.vload_broadcast(sm_sum, row),
                        mask=mask,
                    )
                for col in cbd.range_constexpr(_OUTPUT_HALF_D // TILE):
                    offset = row * _OUTPUT_HALF_D + col * TILE
                    if cbd.const_expr(first):
                        value = reg.vload(accumulator, offset)
                    else:
                        value = reg.vload(partial, offset)
                        old = reg.vmul(reg.vload(accumulator, offset), alpha, mask=mask)
                        value = reg.vadd(old, value, mask=mask)
                    if cbd.const_expr(last):
                        value = reg.vmul(value, denorm, mask=mask)
                    if cbd.const_expr(pack_output):
                        packed = reg.vcast(
                            value, _q_storage_dtype(), mask=mask, rounding="rn"
                        )
                        reg.vstore_pack(
                            out,
                            row * D + col * TILE,
                            packed,
                            mask,
                            pack_mode=reg.PackMode.B32_TO_B16,
                        )
                    else:
                        reg.vstore(accumulator, offset, value, mask)

    @cbd.jit
    def finalize_o(self, out_gm, start, half, sum_slot, lse_gm, enable_lse):
        # This output alias remains protected by the result ring.
        if cbd.const_expr(half == 0):
            if enable_lse != 0:
                self.finalize_statistics(lse_gm, start, sum_slot)
        cbd.mem_copy(
            out_gm[
                start : start + self.vec_heads,
                half * _OUTPUT_HALF_D : (half + 1) * _OUTPUT_HALF_D,
            ],
            self.out_halves[half][0 : self.vec_heads, 0:_OUTPUT_HALF_D],
            options=cbd.copy_options(l2_cache_ctl=4),
        )

    @cbd.jit
    def finalize_empty(
        self, out_gm, start, lse_gm, enable_lse, has_sink, visible,
    ):  # fmt: skip
        # ASC SFA empty-row statistics follow query visibility and optional sinks.
        empty_out = cbd.Buffer(
            cbd.MemLoc.UB, _q_storage_dtype(), cbd.make_layout((1, self.tile_d))
        )
        with cbd.vf(mode="simd"):
            full, _ = reg.update_mask(TILE_N, elem_bits=16)
            zero = reg.vdups(0.0, _q_storage_dtype(), mask=full)
            for col in range(0, self.tile_d, TILE_N):
                reg.vstore(empty_out, col, zero, full)
        for row in range(self.vec_heads):
            cbd.mem_copy(
                out_gm[start + row : start + row + 1, 0 : self.tile_d], empty_out
            )
        if enable_lse != 0:
            for statistic in cbd.range_constexpr(2):
                with cbd.vf(mode="simd"):
                    mask, _ = reg.update_mask(self.vec_heads, elem_bits=32)
                    value = reg.vdups(0.0, cbd.dtypes.float32)
                    if cbd.const_expr(has_sink):
                        if visible:
                            value = (
                                reg.vload(self.sinks_ub)
                                if cbd.const_expr(statistic == 0)
                                else reg.vdups(1.0, cbd.dtypes.float32)
                            )
                    reg.vstore(self.lse_ub, 0, value, mask)
                self.store_statistic(lse_gm, start, statistic)

    @cbd.jit
    def finalize_statistics(self, lse_gm, start, sum_slot):
        for statistic in cbd.range_constexpr(2):
            source = (
                self.sm_max_tb[sum_slot]
                if cbd.const_expr(statistic == 0)
                else self.sm_sum_tb[sum_slot]
            )
            with cbd.vf(mode="simd"):
                mask, _ = reg.update_mask(self.vec_heads, elem_bits=32)
                reg.vstore(self.lse_ub, 0, reg.vload(source, 0), mask)
            self.store_statistic(lse_gm, start, statistic)

    @cbd.jit
    def store_statistic(self, lse_gm, start, statistic):
        base = start + statistic * (lse_gm.shape[0] // 2)
        cbd.mem_copy(
            lse_gm[base : base + self.vec_heads],
            self.lse_view[0 : self.vec_heads],
        )


@cbd.datastruct
class PipelineRingState:
    clock: cbd.CArray[cbd.dtypes.int64, 1]
    metadata: cbd.CArray[cbd.dtypes.int64, _DELAY_CAPACITY]


class SlotMajorDelayLineGroup:
    def __init__(self):
        self.state = PipelineRingState(clock=[0], metadata=[0] * _DELAY_CAPACITY)
        self.fields = _DELAY_FIELD_NAMES

    def push(self, **kwargs):
        metadata_slot_offset = self.state.clock[0] % _DELAY_SLOTS * _DELAY_FIELDS
        for i, field in enumerate(self.fields):
            self.state.metadata[metadata_slot_offset + i] = cbd.dtypes.int64(
                kwargs[field]
            )

    def tap(self, lag):
        metadata_slot_offset = (
            (self.state.clock[0] + _DELAY_SLOTS - lag) % _DELAY_SLOTS * _DELAY_FIELDS
        )
        return SimpleNamespace(
            **{
                field: self.state.metadata[metadata_slot_offset + i]
                for i, field in enumerate(self.fields)
            }
        )

    def advance(self):
        self.state.clock[0] = (self.state.clock[0] + 1) % _DELAY_SLOTS


@cbd.kernel(profile=cbd.ProfileSpec(name="sparse_flash_attention"))
class SfaKernel:
    """Device attention pipeline with one fixed head tile per Cube group."""

    def __init__(self, tile_cube_m, tile_vec_m, tile_n, kv_layout, query_is_bsnd):
        self.tile_cube_m = tile_cube_m
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n
        self.tile_d = D
        self.query_is_bsnd = query_is_bsnd
        self.kv_layout = kv_layout
        # Cross-core chains: QK (AIC to AIV, depth 1), P (AIV to AIC, depth 1),
        # and PV (AIC to AIV, depth 1). UB shapes cover one AIV; P covers both halves.

        self.block_idx = cbd.get_block_idx()
        self.subblock_idx = cbd.get_subblock_id()

        self.matmul = Matmul(tile_cube_m, tile_vec_m, tile_n)
        self.kvcache = Kvcache()

    def __call__(
        self, out_gm: cbd.Tensor, query_gm: cbd.Tensor, sinks_gm: cbd.Tensor, key_gm: cbd.Tensor = None,
        block_table_gm: cbd.Tensor = None, sparse_indices_gm: cbd.Tensor = None,
        actual_query_lengths_gm: cbd.Tensor = None, lse_gm: cbd.Tensor = None,
        actual_kv_lengths_gm: cbd.Tensor = None, scale: cbd.dtypes.float32 = 1.0,
        batch_consistency: cbd.dtypes.int32 = 0, sparse_mode: cbd.dtypes.int32 = 0,
        query_s1: cbd.dtypes.int32 = 0, dynamic_flags: cbd.dtypes.int32 = 0,
        pa_address_workspace_gm: cbd.Tensor = None, pa_rows: cbd.dtypes.int32 = 1,
        pa_window: cbd.dtypes.int32 = _PA_WINDOW_ALIGNMENT,
        batch_size: cbd.dtypes.int32 = 1, kv_s2: cbd.dtypes.int32 = 0,
        num_query_heads: cbd.dtypes.int32 = CUBE_HEAD_TILE,
    ):  # fmt: skip
        # Scalar GM reads are cached. Reused allocations may contain old input
        # lines from earlier launches; invalidate before reading this invocation.
        cbd.dci()
        query_gm = query_gm.view(math.prod(query_gm.shape[:-1]), D_QK)
        if cbd.const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
            key_gm = key_gm.view(math.prod(key_gm.shape[:-1]), _KV_ROW_BYTES)
        out_gm = out_gm.view(math.prod(out_gm.shape[:-1]), D)
        if cbd.const_expr(lse_gm is not None):
            lse_gm = lse_gm.view(math.prod(lse_gm.shape))
        if cbd.const_expr(sparse_indices_gm is not None):
            sparse_indices_gm = sparse_indices_gm.view(
                math.prod(sparse_indices_gm.shape[:-1]),
                sparse_indices_gm.shape[-1],
            )
        if cbd.const_expr(sinks_gm is not None):
            sinks_gm = sinks_gm.view(1, sinks_gm.shape[0])
        self._batch_size = batch_size
        self._kv_s2 = kv_s2
        self._scale = scale
        self._batch_consistency = batch_consistency
        if cbd.const_expr(self.kv_layout == KV_LAYOUT_PA_BSND):
            self._page_size = key_gm.shape[1]
        else:
            self._page_size = cbd.dtypes.int32(0)
        self.num_query_heads = num_query_heads
        self.head_groups = (
            cbd.dtypes.int32(1)
            if num_query_heads <= self.tile_cube_m
            else cbd.dtypes.int32(2)
        )
        self._head_group = self.block_idx % self.head_groups
        self.cube_head_count = cbd.dtypes.int64(num_query_heads) // cbd.dtypes.int64(
            self.head_groups
        )
        self.head_start = self._head_group * self.cube_head_count
        # Even group sizes give 24 or 32 live rows to each vector subblock.
        self.vec_head_count = self.cube_head_count // _VECTOR_SUBBLOCKS
        self.vec_head_start = self.head_start + self.subblock_idx * self.vec_head_count
        self.matmul.cube_heads = self.cube_head_count
        self._q = query_gm
        self._sinks = sinks_gm
        self._out = out_gm
        self._lse = lse_gm

        self._actual_query_lengths = actual_query_lengths_gm
        self._query_s1 = query_s1
        self._dynamic_flags = dynamic_flags
        self._actual_kv_lengths = actual_kv_lengths_gm
        self._sparse_mode = sparse_mode

        self._key, self._block_table = key_gm, block_table_gm
        self._sparse_indices = sparse_indices_gm
        if cbd.const_expr(_addr_vec_mode() != "off"):
            self.pa_rows = pa_rows
            self.pa_window = pa_window
            self.pa_narrow = _pa_narrow_enabled()
            self.pa_cols = _addr_tab_w(self._sparse_indices.shape[1])
            self.pa_bt_width = _device_pa_block_table_width(self._block_table.shape[1])
            self.pa_index_offset = self.pa_bt_width
            self.pa_length_offset = self.pa_index_offset + _pa_index_region_width(
                pa_rows, pa_window
            )
            self.pa_input_ring = cbd.RingBuffer(
                cbd.MemLoc.UB,
                cbd.dtypes.int32,
                cbd.make_layout((1, _PA_INPUT_ELEMS)),
                depth=2,
            )
            self.pa_output_ring = cbd.RingBuffer(
                cbd.MemLoc.UB,
                cbd.dtypes.int64,
                cbd.make_layout((1, _PA_OUTPUT_ELEMS)),
                depth=2,
            )
            self._addr_tab = pa_address_workspace_gm.view(
                _pa_address_dtype(self.pa_narrow)
            ).view(self._sparse_indices.shape[0], self.pa_cols)

        # ASC arch35 InitCalcParamsEach: each query is one basic task (S2 is
        # not a scheduling weight). Split-G pairs share the same query interval.
        # Fixed ceil-sized chunks differ from metadata's quotient/remainder plan.
        if cbd.const_expr(self.query_is_bsnd):
            total_query_rows = cbd.dtypes.int64(self._sparse_indices.shape[0])
        else:
            total_query_rows = _i64(self._actual_query_lengths, self._batch_size - 1)
        logical_cores = cbd.get_block_num() // self.head_groups
        query_rows_per_core = (total_query_rows + logical_cores - 1) // logical_cores
        logical_core = self.block_idx // self.head_groups
        self._query_row_start = min(
            logical_core * query_rows_per_core, total_query_rows
        )
        query_row_end = min(
            self._query_row_start + query_rows_per_core, total_query_rows
        )
        assigned_query_rows = query_row_end - self._query_row_start
        if cbd.const_expr(_addr_vec_mode() != "off"):
            if not cbd.is_aic():
                self.pa_precompute(assigned_query_rows)
            if self.head_groups == 2:
                self._sync_all_cores_after_address_precompute()
            else:
                if cbd.is_aic():
                    aiv_done = cbd.BlockSync("block_vec_to_cube", flag_id=15)
                    aiv_done.wait(cbd.PIPE.MTE1)
                    address_ready = cbd.BlockSync("block_cube_to_vec", flag_id=9)
                    address_ready.arrive(cbd.PIPE.MTE1)
            cbd.onchip_rewind(reset_sync_id=False)

        self._setup_main_ub()

        if cbd.is_aic():
            self.pipeline_cube(assigned_query_rows)
        else:
            self.pipeline_vector(assigned_query_rows)

        # Empty queries never enter the delay line. Write their outputs after
        # draining so the shared output buffer cannot disturb pending PVs.
        for local_query_row in range(0, assigned_query_rows):
            query_row = self._global_query_row(local_query_row)
            if self._num_kv_tiles(query_row) == 0:
                start = query_row * self.num_query_heads + self.vec_head_start
                self.vector.finalize_empty(
                    self._out,
                    start,
                    self._lse,
                    (self._dynamic_flags // 2) % 2,
                    self._sinks is not None,
                    self._visible_kv_count(query_row) > 0,
                )

    @cbd.jit
    def _setup_main_ub(self):
        # Allocate only after address-prepass storage is dead. L1/L0 and their
        # cross-core protocols remain live across rewind; do not reset IDs.
        hint = cbd.dtypes.int32(0)
        if self.num_query_heads != _QUERY_HEADS_96:
            hint = self.kv_l2_hints()
        self._ori_l2_hint = hint
        tile_vec_m, tile_n = self.tile_vec_m, self.tile_n
        # 两个 256 列半区分别交接，每个 channel 的前/后 32 行为累加区/部分结果。
        self.result_channels = [
            cbd.RingBuffer(
                cbd.MemLoc.UB,
                cbd.dtypes.float32,
                cbd.make_layout((2 * tile_vec_m, _OUTPUT_HALF_D)),
                depth=1,
                data_format="nd",
            )
            for _ in range(_OUTPUT_HALVES)
        ]
        self.qk_ub = cbd.RingBuffer(
            cbd.MemLoc.UB,
            cbd.dtypes.float32,
            cbd.make_layout((tile_vec_m, tile_n)),
            depth=1,
            data_format="nd",
        )
        self.p_out = cbd.Buffer(
            cbd.MemLoc.UB,
            _q_storage_dtype(),
            cbd.make_layout(((tile_vec_m + 1) * tile_n,)),
        )
        self.vector = Vector(tile_vec_m, self.tile_d)

        if not cbd.is_aic():
            self.vector.vec_heads = self.vec_head_count
            if cbd.const_expr(self._sinks is not None):
                start = self.vec_head_start
                live = self.vec_head_count
                cbd.mem_copy(
                    self.vector.sinks_ub[0:1, 0:live],
                    self._sinks[0:1, start : start + live],
                )

        # Two 16-row fragments per AIV and half, with three slots for pipelining.
        self.raw_kv_ring = cbd.RingBuffer(
            cbd.MemLoc.UB,
            _q_storage_dtype(),
            cbd.make_layout((_V0_ROWS, D_QK)),
            depth=3,
        )
        # DMA and VF share one typed 576-column RingBuffer.
        # Do not create a second typed RingBuffer for the same slot.
        self._v0_out = cbd.RingBuffer(
            cbd.MemLoc.UB,
            _q_storage_dtype(),
            cbd.make_layout((D_QK // _NZ_ROW, _V0_ROWS + 1, _NZ_ROW)),
            depth=2,
        )

        if cbd.const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
            # Both 32-index runs of one KV block share one 64-element buffer.
            self.index_ub_ring = cbd.RingBuffer(
                cbd.MemLoc.UB,
                cbd.dtypes.int32,
                cbd.make_layout((2 * _KV_ROWS_PER_AIV,)),
                depth=2,
            )

    @cbd.jit
    def _kv_begin_and_length(self, batch_index):
        if cbd.const_expr(self.kv_layout == KV_LAYOUT_PA_BSND):
            return cbd.dtypes.int64(0), _i64(self._actual_kv_lengths, batch_index)
        elif cbd.const_expr(self.kv_layout == KV_LAYOUT_BSND):
            length = cbd.dtypes.int64(self._kv_s2)
            if cbd.const_expr(self._actual_kv_lengths is not None):
                length = _i64(self._actual_kv_lengths, batch_index)
            return cbd.dtypes.int64(batch_index) * cbd.dtypes.int64(self._kv_s2), length
        else:
            begin = cbd.dtypes.int64(0)
            if batch_index > 0:
                begin = _i64(self._actual_kv_lengths, batch_index - 1)
            return begin, _i64(self._actual_kv_lengths, batch_index) - begin

    @cbd.jit
    def _kv_partition(self, half, valid_kv_rows):
        # Partition each half across the vector subblocks in this block.
        rows = max(0, min(_KV_HALF_ROWS, valid_kv_rows - half * _KV_HALF_ROWS))
        base_rows = rows // _VECTOR_SUBBLOCKS
        remainder = rows % _VECTOR_SUBBLOCKS
        start = self.subblock_idx * base_rows + min(self.subblock_idx, remainder)
        count = base_rows + (1 if self.subblock_idx < remainder else 0)
        next_subblock = self.subblock_idx + 1
        next_count = (
            base_rows + (1 if next_subblock < remainder else 0)
            if next_subblock < _VECTOR_SUBBLOCKS
            else 0
        )
        return start, count, next_count

    @cbd.jit
    def copy_index(self, local_query_row, kv_tile_index, valid_kv_rows):
        # Writer/reader positions advance by KV task, including AIV-empty tails.
        target = self.index_ub_ring.next_write()
        query_row = self._global_query_row(local_query_row)
        for half in cbd.range_constexpr(_KV_HALVES):
            offset, count, _ = self._kv_partition(half, valid_kv_rows)
            if count > 0:
                start = kv_tile_index * self.tile_n + half * _KV_HALF_ROWS + offset
                cbd.mem_copy(
                    target[half * _KV_ROWS_PER_AIV : half * _KV_ROWS_PER_AIV + count],
                    self._sparse_indices[
                        query_row : query_row + 1, start : start + count
                    ].view(count),
                )

    # Local query rows are relative to this core. Tick increases across queries.
    # Gather and softmax use the same valid sparse prefix.
    # A KV tile starts at a sparse-index column offset.

    def _global_query_row(self, local_query_row: int):
        # Map the local query index using the kernel-computed query start.
        return self._query_row_start + local_query_row

    @cbd.jit
    def _bsnd_query_length(self, batch_index: int):
        # None actualQ uses storage S1; the placeholder values are never read.
        length = cbd.dtypes.int64(self._query_s1)
        if cbd.const_expr(self._actual_query_lengths is not None):
            length = _i64(self._actual_query_lengths, batch_index)
        return length

    @cbd.jit
    def _batch_of(self, query_row: int):
        if cbd.const_expr(self.query_is_bsnd):
            result = query_row // cbd.dtypes.int64(self._query_s1)
        else:
            lo, hi = cbd.dtypes.int64(0), cbd.dtypes.int64(self._batch_size)
            while lo < hi:
                mid = (lo + hi) // 2
                take = _i64(self._actual_query_lengths, mid) <= query_row
                lo = mid + 1 if take else lo
                hi = hi if take else mid
            result = lo
        return result

    @cbd.jit
    def _bound_after(self, batch_index: int, b_last: int):
        bound = cbd.dtypes.int64(_ADDR_M_INF)
        if batch_index < b_last:
            if cbd.const_expr(self.query_is_bsnd):
                bound = (batch_index + 1) * cbd.dtypes.int64(self._query_s1)
            else:
                bound = _i64(self._actual_query_lengths, batch_index)
        return bound

    @cbd.jit
    def _valid_sparse_count(self, query_row: int):
        return self._valid_sparse_count_for_batch(query_row, self._batch_of(query_row))

    @cbd.jit
    def _valid_sparse_count_for_batch(self, query_row: int, batch_index: int):
        # Move the former AICPU length normalization into the attention kernel.
        # Queries with an empty causal window still own a scheduling task and
        # are zeroed after the original pipeline drains.
        limit = cbd.dtypes.int64(self._sparse_indices.shape[1])
        _, visible = self._kv_begin_and_length(batch_index)
        if cbd.const_expr(self.query_is_bsnd):
            query_position = query_row - batch_index * cbd.dtypes.int64(self._query_s1)
            query_length = self._bsnd_query_length(batch_index)
            if self._sparse_mode == 3:
                visible = visible - query_length + query_position + 1
            # Keep all storage tasks; actualQ padding and mask-empty rows drain to zero.
            if query_position >= query_length:
                visible = cbd.dtypes.int64(0)
        elif self._sparse_mode == 3:
            query_begin = cbd.dtypes.int64(0)
            if batch_index > 0:
                query_begin = _i64(self._actual_query_lengths, batch_index - 1)
            query_end = _i64(self._actual_query_lengths, batch_index)
            visible = (
                visible - (query_end - query_begin) + (query_row - query_begin) + 1
            )
        limit = min(limit, visible)
        limit = max(limit, cbd.dtypes.int64(0))
        if limit > 0:
            if _i64(self._sparse_indices, query_row, limit - 1) < 0:
                lo, hi = cbd.dtypes.int64(0), limit
                while lo < hi:
                    mid = (lo + hi) // 2
                    missing = _i64(self._sparse_indices, query_row, mid) < 0
                    hi = mid if missing else hi
                    lo = lo if missing else mid + 1
                limit = lo
        return limit

    def _num_kv_tiles(self, query_row: int):
        valid_sparse_count = self._valid_sparse_count(query_row)
        return (valid_sparse_count + self.tile_n - 1) // self.tile_n

    @cbd.jit
    def _kv_nd_to_nz_vf(self, raw, out, valid_subtile_rows):
        with cbd.vf(mode="simd"):
            full, _ = reg.update_mask(_V16_LANES, elem_bits=16)
            tail, _ = reg.update_mask(_V16_HALF_LANES, elem_bits=16)
            for row in cbd.range(
                cbd.dtypes.int32(0),
                cbd.dtypes.int32(valid_subtile_rows),
                cbd.dtypes.int32(1),
                unroll=1,
            ):
                for col in cbd.range_constexpr(4):
                    value = reg.vload_strided(
                        raw,
                        row * D_QK + col * _V16_LANES,
                        full,
                        block_stride=1,
                        repeat_stride=0,
                    )
                    self._v0_store(out, row, col * _V16_LANES, value, full)
                value = reg.vload_strided(
                    raw, row * D_QK + D, tail, block_stride=1, repeat_stride=0
                )
                self._v0_store(out, row, D, value, tail)
            padded_rows = (
                (cbd.dtypes.int32(valid_subtile_rows) + _V0_ROWS - 1)
                // _V0_ROWS
                * _V0_ROWS
            )
            # PV consumes complete 16-token groups. Clear their inactive rows.
            zero = reg.vdups(0.0, _q_storage_dtype(), mask=full)
            for row in cbd.range(
                cbd.dtypes.int32(valid_subtile_rows),
                padded_rows,
                cbd.dtypes.int32(1),
                unroll=1,
            ):
                for col in cbd.range_constexpr(4):
                    self._v0_store(out, row, col * _V16_LANES, zero, full)
                self._v0_store(out, row, D, zero, tail)

    def _v0_store(self, out, i, col, val, mask):
        # Offsets are in Q dtype elements. Pad each NZ face by one row for bank skew.
        reg.vstore_strided(
            out,
            (col // 16) * ((_V0_ROWS + 1) * _NZ_ROW) + i * _NZ_ROW,
            val,
            mask,
            block_stride=_V0_ROWS + 1,
            repeat_stride=0,
        )

    @cbd.jit
    def kv_l2_hints(self):
        ori_hint = cbd.dtypes.int32(0)
        # Bound selected KV bytes from existing shapes; promote before multiplying.
        capacity = cbd.dtypes.int64(self._key.shape[0])
        if cbd.const_expr(self.kv_layout == KV_LAYOUT_PA_BSND):
            capacity = capacity * cbd.dtypes.int64(self._key.shape[1])
        selected_kv_upperbound_bytes = min(
            cbd.dtypes.int64(self._sparse_indices.shape[0])
            * cbd.dtypes.int64(self._sparse_indices.shape[1]),
            capacity,
        ) * cbd.dtypes.int64(_KV_PAYLOAD_BYTES)
        if selected_kv_upperbound_bytes >= cbd.dtypes.int64(
            _KV_NOALLOC_THRESHOLD_BYTES
        ):
            # For a large upper bound, require at most one query in every batch.
            if self._sparse_indices.shape[0] <= 1:
                ori_hint = cbd.dtypes.int32(4)
            elif cbd.dtypes.int64(self._sparse_indices.shape[0]) <= cbd.dtypes.int64(
                self._batch_size
            ):
                max_query_length = cbd.dtypes.int64(0)
                for batch_index in range(self._batch_size):
                    query_length = cbd.dtypes.int64(0)
                    if cbd.const_expr(self.query_is_bsnd):
                        query_length = self._bsnd_query_length(batch_index)
                    else:
                        query_begin = cbd.dtypes.int64(0)
                        if batch_index > 0:
                            query_begin = _i64(
                                self._actual_query_lengths, batch_index - 1
                            )
                        query_length = (
                            _i64(self._actual_query_lengths, batch_index) - query_begin
                        )
                    max_query_length = max(max_query_length, query_length)
                if max_query_length <= 1:
                    ori_hint = cbd.dtypes.int32(4)
        return ori_hint

    @cbd.jit
    def gather_batch(
        self, raw_half, half, key_gm, block_table_gm, page_size, kv_half_start: int,
        valid_fragment_rows, sparse_indices_gm=None, query_row=None, batch_index=None,
        chunk_start=0, sparse_indices_ub=None,
    ):  # fmt: skip
        """Gather up to one V0 fragment of KV rows into a raw UB slot.

        PA resolves sparse columns through the block table (or the precomputed
        address table); continuous layouts use the batch KV base plus the sparse
        index. Paired-row DMA is used only when both token addresses fit the
        source-stride field; otherwise rows are copied individually.
        """
        raw_bytes = cbd.from_tensor(
            raw_half,
            dtype=cbd.dtypes.uint8,
            layout=cbd.make_layout((_V0_ROWS, _KV_ROW_BYTES)),
        )
        if cbd.const_expr(self.kv_layout == KV_LAYOUT_PA_BSND):
            key_bytes = key_gm.view(
                (key_gm.shape[0] - 1) * key_gm.stride[0] + page_size * _KV_ROW_BYTES
            )
        else:
            key_bytes = key_gm.view(key_gm.shape[0] * _KV_ROW_BYTES)
        kv_begin = cbd.dtypes.int64(0)
        if cbd.const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
            kv_begin, _ = self._kv_begin_and_length(batch_index)
        full_chunks = valid_fragment_rows // _GATHER_ROWS
        fragment_start = kv_half_start + chunk_start * _V0_ROWS
        for chunk in range(full_chunks):
            key_addrs = []
            pair_key_lo = []
            pair_key_hi = []
            all_pairs_ok = cbd.dtypes.int32(1)
            for pair in cbd.range_constexpr(_GATHER_ROWS // 2):
                sparse_col0 = fragment_start + chunk * _GATHER_ROWS + pair * 2
                sparse_col1 = sparse_col0 + 1
                byte_addr0, byte_addr1 = cbd.dtypes.int64(0), cbd.dtypes.int64(0)
                if cbd.const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
                    local = (
                        half * _KV_ROWS_PER_AIV
                        + chunk_start * _V0_ROWS
                        + chunk * _GATHER_ROWS
                        + pair * 2
                    )
                    logical_index0, logical_index1 = (
                        _i64(sparse_indices_ub, local),
                        _i64(sparse_indices_ub, local + 1),
                    )
                    byte_addr0 = (kv_begin + logical_index0) * cbd.dtypes.int64(
                        _KV_ROW_BYTES
                    )
                    byte_addr1 = (kv_begin + logical_index1) * cbd.dtypes.int64(
                        _KV_ROW_BYTES
                    )
                elif cbd.const_expr(_addr_vec_mode() != "off"):
                    byte_addr0, byte_addr1 = self.pa_load_pair(
                        query_row, sparse_col0, sparse_col1
                    )
                else:
                    logical_index0, logical_index1 = (
                        _i64(sparse_indices_gm, query_row, sparse_col0),
                        _i64(sparse_indices_gm, query_row, sparse_col1),
                    )
                    page0, page_offset0 = self.kvcache.pa_blk_off(
                        block_table_gm, logical_index0, batch_index, page_size
                    )
                    page1, page_offset1 = self.kvcache.pa_blk_off(
                        block_table_gm, logical_index1, batch_index, page_size
                    )
                    byte_addr0, byte_addr1 = (
                        page0 * key_gm.stride[0] + page_offset0 * _KV_ROW_BYTES,
                        page1 * key_gm.stride[0] + page_offset1 * _KV_ROW_BYTES,
                    )
                # Both sides must use one token permutation.
                sorted_addr_lo = min(byte_addr0, byte_addr1)
                sorted_addr_hi = max(byte_addr0, byte_addr1)
                addr_gap_bytes = sorted_addr_hi - sorted_addr_lo - _KV_ROW_BYTES
                key_addrs.append(byte_addr0)
                key_addrs.append(byte_addr1)
                pair_key_lo.append(sorted_addr_lo)
                pair_key_hi.append(sorted_addr_hi)
                all_pairs_ok = (
                    all_pairs_ok
                    if addr_gap_bytes >= 0
                    and addr_gap_bytes <= _DMA_SOURCE_STRIDE_MAX_BYTES
                    else cbd.dtypes.int32(0)
                )
            all_pairs_ok = (
                cbd.dtypes.int32(0) if self._batch_consistency != 0 else all_pairs_ok
            )
            if all_pairs_ok != 0:
                for pair in cbd.range_constexpr(_GATHER_ROWS // 2):
                    row = chunk * _GATHER_ROWS + pair * 2
                    sorted_addr_lo = pair_key_lo[pair]
                    sorted_addr_hi = pair_key_hi[pair]
                    cbd.mem_copy(
                        raw_bytes[row : row + 2, 0:_KV_ROW_BYTES],
                        (
                            key_bytes[
                                sorted_addr_lo : sorted_addr_lo + _KV_ROW_BYTES,
                            ].view(1, _KV_ROW_BYTES),
                            key_bytes[
                                sorted_addr_hi : sorted_addr_hi + _KV_ROW_BYTES,
                            ].view(1, _KV_ROW_BYTES),
                        ),
                        cbd.copy_options(l2_cache_ctl=self._ori_l2_hint),
                    )
            else:
                for lane in cbd.range_constexpr(_GATHER_ROWS):
                    row = chunk * _GATHER_ROWS + lane
                    byte_addr = key_addrs[lane]
                    cbd.mem_copy(
                        raw_bytes[row : row + 1, 0:_KV_ROW_BYTES],
                        key_bytes[byte_addr : byte_addr + _KV_ROW_BYTES].view(
                            1, _KV_ROW_BYTES
                        ),
                        cbd.copy_options(l2_cache_ctl=self._ori_l2_hint),
                    )

        # Fewer than four rows remain. These copies use only live indices.
        for row in range(full_chunks * _GATHER_ROWS, valid_fragment_rows):
            col = fragment_start + row
            byte_addr = cbd.dtypes.int64(0)
            if cbd.const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
                local = half * _KV_ROWS_PER_AIV + chunk_start * _V0_ROWS + row
                byte_addr = (
                    kv_begin + _i64(sparse_indices_ub, local)
                ) * cbd.dtypes.int64(_KV_ROW_BYTES)
            elif cbd.const_expr(_addr_vec_mode() != "off"):
                byte_addr = cbd.dtypes.int64(self._addr_tab[query_row, col])
            else:
                index = _i64(sparse_indices_gm, query_row, col)
                page, page_offset = self.kvcache.pa_blk_off(
                    block_table_gm, index, batch_index, page_size
                )
                byte_addr = page * key_gm.stride[0] + page_offset * _KV_ROW_BYTES
            cbd.mem_copy(
                raw_bytes[row : row + 1, 0:_KV_ROW_BYTES],
                key_bytes[byte_addr : byte_addr + _KV_ROW_BYTES].view(1, _KV_ROW_BYTES),
                cbd.copy_options(l2_cache_ctl=self._ori_l2_hint),
            )

    @cbd.jit
    def copy_kv_nz_batch(
        self, raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1, offset, next_subblock_rows,
        valid_fragment_rows, chunk_start=0,
    ):  # fmt: skip
        # Consume the raw slot; chunk_start positions a V0 fragment in L1.
        v0_out = self._v0_out.next_write()
        self._kv_nd_to_nz_vf(raw_half, v0_out, valid_fragment_rows)

        # NZ faces become one regular strided UB-to-L1 copy.
        src = cbd.from_tensor(
            v0_out,
            layout=cbd.make_layout(
                (D_QK // 16, _V0_ROWS * _NZ_ROW),
                stride=((_V0_ROWS + 1) * _NZ_ROW, 1),
            ),
        )
        chunk_row = chunk_start * _V0_ROWS
        if half == 0:
            self._copy_kv_nz_fragment(
                kv_lower_rows_l1,
                src,
                offset,
                chunk_row,
                valid_fragment_rows,
                next_subblock_rows,
            )
        else:
            self._copy_kv_nz_fragment(
                kv_upper_rows_l1,
                src,
                offset,
                chunk_row,
                valid_fragment_rows,
                next_subblock_rows,
            )

    @cbd.jit
    def _copy_kv_nz_fragment(
        self, kv_l1, src, offset, chunk_row, rows, next_subblock_rows
    ):
        dst = cbd.from_tensor(
            kv_l1,
            layout=cbd.make_layout((D_QK // _NZ_ROW, self.tile_n // 2 * _NZ_ROW)),
            data_format="nd",
        )
        start = (offset + chunk_row) * _NZ_ROW
        width = _V0_ROWS * _NZ_ROW
        if rows == 0:
            # Keep the ring transaction outside the live range, even for a 1/0 split.
            dummy = (
                _KV_HALF_ROWS
                - 1
                - self.subblock_idx * _V0_FRAGMENTS
                - chunk_row // _V0_ROWS
            ) * _NZ_ROW
            cbd.mem_copy(dst[None, dummy : dummy + _NZ_ROW], src[None, 0:_NZ_ROW])
        elif self.subblock_idx + 1 < _VECTOR_SUBBLOCKS and rows < _V0_ROWS:
            # The next subblock starts immediately after this subblock's live rows.
            # Move the zero padding past the next subblock's last NZ fragment.
            live = rows * _NZ_ROW
            next_chunks = (next_subblock_rows + _V0_ROWS - 1) // _V0_ROWS
            pad = (chunk_row + next_chunks * _V0_ROWS) * _NZ_ROW
            cbd.mem_copy(dst[None, start : start + live], src[None, 0:live])
            cbd.mem_copy(dst[None, pad + live : pad + width], src[None, live:width])
        else:
            cbd.mem_copy(dst[None, start : start + width], src)

    @cbd.jit
    def _visible_kv_count(self, query_row):
        """Return the visible KV length for a query row, including sinks."""
        batch_index = self._batch_of(query_row)
        # An actual mode-0 query may normalize over the sink with zero KV.
        _, kv_length = self._kv_begin_and_length(batch_index)
        visible = max(kv_length, cbd.dtypes.int64(self._sparse_mode == 0))
        if cbd.const_expr(self.query_is_bsnd):
            query_position = query_row - batch_index * cbd.dtypes.int64(self._query_s1)
            query_length = self._bsnd_query_length(batch_index)
            if self._sparse_mode == 3:
                visible = visible - query_length + query_position + 1
            if query_position >= query_length:
                visible = cbd.dtypes.int64(0)
        elif self._sparse_mode == 3:
            query_begin = cbd.dtypes.int64(0)
            if batch_index > 0:
                query_begin = _i64(self._actual_query_lengths, batch_index - 1)
            query_end = _i64(self._actual_query_lengths, batch_index)
            visible = (
                visible - (query_end - query_begin) + (query_row - query_begin) + 1
            )
        return visible

    @cbd.jit
    def pa_load_group(
        self, first_query_row, num_group_query_rows, batch_index, first_sparse_column,
    ):  # fmt: skip
        """Stage block-table, sparse-index and window-length inputs for one PA group."""
        slot = self.pa_input_ring.next_write()
        block_table_ub = _pa_input_view(slot, 0, self._block_table.shape[1])
        cbd.mem_copy(
            block_table_ub,
            self._block_table[
                batch_index : batch_index + 1, 0 : self._block_table.shape[1]
            ],
        )
        top_k = self._sparse_indices.shape[1]
        if self.pa_window == top_k:
            indices_ub = _pa_input_view(
                slot, self.pa_index_offset, num_group_query_rows * top_k
            )
            cbd.mem_copy(
                indices_ub,
                self._sparse_indices[
                    first_query_row : first_query_row + num_group_query_rows, 0:top_k
                ].view(1, num_group_query_rows * top_k),
            )
        window_lengths_ub = _pa_input_view(
            slot, self.pa_length_offset, _PA_LENGTH_REGION_ELEMS
        )
        for row in range(num_group_query_rows):
            valid_sparse_count = self._valid_sparse_count_for_batch(
                first_query_row + row, batch_index
            )
            valid_window_count = max(
                cbd.dtypes.int64(0),
                min(
                    cbd.dtypes.int64(self.pa_window),
                    valid_sparse_count - first_sparse_column,
                ),
            )
            window_lengths_ub[0, row] = cbd.dtypes.int32(valid_window_count)
            if self.pa_window != top_k:
                copy_cols = min(
                    cbd.dtypes.int64(self.pa_window), top_k - first_sparse_column
                )
                if valid_window_count > 0:
                    indices_ub = _pa_input_view(
                        slot, self.pa_index_offset + row * self.pa_window, copy_cols
                    )
                    cbd.mem_copy(
                        indices_ub,
                        self._sparse_indices[
                            first_query_row + row : first_query_row + row + 1,
                            first_sparse_column : first_sparse_column + copy_cols,
                        ],
                    )

    def pa_store_byte_offsets(
        self, out, offset, page, in_page, stride_low, stride_high, row_bytes, mask,
    ):  # fmt: skip
        page = reg.vreinterpret(page, cbd.dtypes.uint32)
        row_offset = reg.vmuls(in_page, row_bytes, mask=mask)
        if cbd.const_expr(self.pa_narrow):
            value = reg.vadd(
                reg.vmul(page, stride_low, mask=mask), row_offset, mask=mask
            )
            reg.vstore(out, offset, value, mask)
        else:
            low, high = reg.vmull(page, stride_low, cbd.dtypes.uint32, mask=mask)
            carry, low = reg.vaddco(low, row_offset, mask=mask)
            _, high = reg.vaddc(
                high, reg.vmul(page, stride_high, mask=mask), carry, mask=mask
            )
            reg.vstore_interleave(out, offset * 2, low, high)

    @cbd.jit
    def pa_compute_store_group(
        self, first_query_row, num_group_query_rows, first_sparse_column,
    ):  # fmt: skip
        """Vectorize PA physical byte offsets and store them in the address table."""
        slot = self.pa_input_ring.next_read()
        out = self.pa_output_ring.next_write()
        words = cbd.from_tensor(
            out, dtype=cbd.dtypes.uint32, layout=cbd.make_layout((1, _PA_OUTPUT_WORDS))
        )
        indices_ub = _pa_input_view(
            slot, self.pa_index_offset, self.pa_rows * self.pa_window
        )
        window_lengths_ub = _pa_input_view(
            slot, self.pa_length_offset, _PA_LENGTH_REGION_ELEMS
        )
        block_table_ub = _pa_input_view(slot, 0, self.pa_bt_width)
        window_size = cbd.dtypes.int32(self.pa_window)
        window_cols = _pa_window_cols(window_size)
        page_size = cbd.dtypes.uint32(self._page_size)
        # ceil(2^32 / page_size) is a fixed-point reciprocal valid for the
        # validated page_size range (multiple of 16 up to 1024); the quotient
        # is corrected by at most one using the remainder check below.
        reciprocal = cbd.dtypes.uint32(
            (cbd.dtypes.int64(WORD_BASE) + self._page_size - 1) // self._page_size
        )
        page_stride_bytes = cbd.dtypes.int64(self._key.stride[0])
        klo, khi = (
            cbd.dtypes.uint32(page_stride_bytes),
            cbd.dtypes.uint32(page_stride_bytes // WORD_BASE),
        )
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            lane = reg.varange(0, cbd.dtypes.uint32)
            kl = reg.vdups(klo, cbd.dtypes.uint32)
            kh = reg.vdups(khi, cbd.dtypes.uint32)
            for row in cbd.range(
                cbd.dtypes.int32(0),
                cbd.dtypes.int32(num_group_query_rows),
                cbd.dtypes.int32(1),
                unroll=1,
            ):
                length = reg.vload_broadcast(window_lengths_ub, row)
                active = reg.vgts(length, 0, mask=mask)
                last = reg.vreinterpret(
                    reg.vadds(reg.vmaxs(length, 1, mask=mask), -1, mask=mask),
                    cbd.dtypes.uint32,
                )
                for chunk in cbd.range(
                    cbd.dtypes.int32(0),
                    window_cols // TILE,
                    cbd.dtypes.int32(1),
                    unroll=1,
                ):
                    column = reg.vmin(
                        reg.vadds(lane, chunk * TILE, mask=mask), last, mask=mask
                    )
                    source = reg.vadds(column, row * window_size, mask=mask)
                    raw = reg.vgather(indices_ub, source, mask=active)
                    logical = reg.vreinterpret(
                        reg.vmaxs(raw, 0, mask=mask), cbd.dtypes.uint32
                    )
                    logical = reg.vselect(
                        logical, reg.vdups(0, cbd.dtypes.uint32), cond_mask=active
                    )
                    page = logical
                    in_page = reg.vdups(0, cbd.dtypes.uint32)
                    if page_size != cbd.dtypes.uint32(1):
                        _, page = reg.vmull(
                            logical,
                            reg.vdups(reciprocal, cbd.dtypes.uint32),
                            cbd.dtypes.uint32,
                            mask=mask,
                        )
                        product = reg.vmuls(page, page_size, mask=mask)
                        page = reg.vselect(
                            reg.vsub(page, reg.vdups(1, cbd.dtypes.uint32), mask=mask),
                            page,
                            cond_mask=reg.vgt(product, logical, mask=mask),
                        )
                        in_page = reg.vsub(
                            logical, reg.vmuls(page, page_size, mask=mask), mask=mask
                        )
                    physical = reg.vgather(block_table_ub, page, mask=active)
                    physical = reg.vselect(
                        reg.vreinterpret(physical, cbd.dtypes.uint32),
                        reg.vdups(0, cbd.dtypes.uint32),
                        cond_mask=active,
                    )
                    self.pa_store_byte_offsets(
                        words,
                        row * window_cols + chunk * TILE,
                        physical,
                        in_page,
                        kl,
                        kh,
                        _KV_ROW_BYTES,
                        mask,
                    )
        ready = self.pa_output_ring.next_read()
        source = cbd.from_tensor(
            ready,
            dtype=_pa_address_dtype(self.pa_narrow),
            layout=cbd.make_layout((num_group_query_rows, window_cols)),
        )
        if self.pa_window == self._sparse_indices.shape[1]:
            cbd.mem_copy(
                self._addr_tab[
                    first_query_row : first_query_row + num_group_query_rows,
                    0 : self.pa_cols,
                ],
                source,
            )
        else:
            count = min(
                cbd.dtypes.int64(window_cols), self.pa_cols - first_sparse_column
            )
            cbd.mem_copy(
                self._addr_tab[
                    first_query_row : first_query_row + num_group_query_rows,
                    first_sparse_column : first_sparse_column + count,
                ],
                source[0:num_group_query_rows, 0:count],
            )

    @cbd.jit
    def _sync_all_cores_after_address_precompute(self):
        """Barrier all AICs/AIVs after both AIVs have published PA addresses."""
        cbd.cube_pipe_barrier(cbd.PIPE.ALL)
        cbd.vec_pipe_barrier(cbd.PIPE.ALL)
        vec_done = cbd.BlockSync("block_vec_to_cube", flag_id=10)
        vec_done.arrive(cbd.PIPE.MTE3)
        vec_done.wait(cbd.PIPE.S)
        cubes_done = cbd.BlockSync("all_cube_to_cube", flag_id=11)
        cubes_done.arrive(cbd.PIPE.FIXPIPE)
        cubes_done.wait(cbd.PIPE.S)
        addresses_visible = cbd.BlockSync("block_cube_to_vec", flag_id=12)
        addresses_visible.arrive(cbd.PIPE.FIXPIPE)
        addresses_visible.wait(cbd.PIPE.S)

    @cbd.jit
    def pa_precompute(self, assigned_query_rows):
        """Partition query rows across vector subblocks and build PA address tables."""
        worker = cbd.dtypes.int64(
            self._head_group * _VECTOR_SUBBLOCKS + self.subblock_idx
        )
        workers = _VECTOR_SUBBLOCKS * self.head_groups
        per, tail = assigned_query_rows // workers, assigned_query_rows % workers
        current = per * worker + min(worker, tail)
        end = (
            current
            + per
            + (cbd.dtypes.int64(1) if worker < tail else cbd.dtypes.int64(0))
        )
        while current < end:
            first_query_row = self._global_query_row(current)
            batch_index = self._batch_of(first_query_row)
            bound = self._bound_after(batch_index, cbd.dtypes.int64(self._batch_size))
            num_group_query_rows = min(
                cbd.dtypes.int64(self.pa_rows),
                min(end - current, bound - first_query_row),
            )
            first_sparse_column = cbd.dtypes.int64(0)
            while first_sparse_column < self._sparse_indices.shape[1]:
                self.pa_load_group(
                    first_query_row,
                    num_group_query_rows,
                    batch_index,
                    first_sparse_column,
                )
                self.pa_compute_store_group(
                    first_query_row, num_group_query_rows, first_sparse_column
                )
                first_sparse_column = first_sparse_column + self.pa_window
            current = current + num_group_query_rows
        if self.head_groups == 2:
            cbd.vec_pipe_barrier(cbd.PIPE.ALL)
        else:
            aiv_done = cbd.BlockSync("block_vec_to_cube", flag_id=15)
            aiv_done.arrive(cbd.PIPE.MTE3)
            address_ready = cbd.BlockSync("block_cube_to_vec", flag_id=9)
            address_ready.wait(cbd.PIPE.S)

    @cbd.jit
    def pa_load_pair(self, query_row, sparse_column0, sparse_column1):
        byte_addr0, byte_addr1 = cbd.dtypes.int64(0), cbd.dtypes.int64(0)
        if cbd.const_expr(self.pa_narrow):
            if sparse_column0 % 2 == 0 and sparse_column1 == sparse_column0 + 1:
                packed = self._addr_tab.view(cbd.dtypes.uint64).view(
                    self._sparse_indices.shape[0], self.pa_cols // 2
                )[query_row, (sparse_column0) // 2]
                byte_addr0 = cbd.dtypes.int64(cbd.dtypes.uint32(packed))
                byte_addr1 = cbd.dtypes.int64(packed // cbd.dtypes.uint64(WORD_BASE))
            else:
                byte_addr0 = cbd.dtypes.int64(self._addr_tab[query_row, sparse_column0])
                byte_addr1 = cbd.dtypes.int64(self._addr_tab[query_row, sparse_column1])
        else:
            byte_addr0 = cbd.dtypes.int64(self._addr_tab[query_row, sparse_column0])
            byte_addr1 = cbd.dtypes.int64(self._addr_tab[query_row, sparse_column1])
        return byte_addr0, byte_addr1

    @cbd.jit
    def gather_stage16(
        self, local_query_row, kv_tile_index, half, valid_kv_rows, kv_lower_rows_l1,
        kv_upper_rows_l1, sparse_indices_ub=None,
    ):  # fmt: skip
        query_row = self._global_query_row(local_query_row)
        batch_index = None
        if cbd.const_expr(_addr_vec_mode() == "off"):
            batch_index = self._batch_of(query_row)
        offset, count, next_subblock_rows = self._kv_partition(half, valid_kv_rows)
        kv_half_start = kv_tile_index * self.tile_n + half * _KV_HALF_ROWS + offset
        for chunk in range(_V0_FRAGMENTS):
            valid_fragment_rows = max(0, min(_V0_ROWS, count - chunk * _V0_ROWS))
            raw = self.raw_kv_ring.next_write()
            self.gather_batch(
                raw,
                half,
                self._key,
                self._block_table,
                self._page_size,
                kv_half_start,
                valid_fragment_rows,
                sparse_indices_gm=self._sparse_indices,
                query_row=query_row,
                batch_index=batch_index,
                chunk_start=chunk,
                sparse_indices_ub=sparse_indices_ub,
            )
        for chunk in range(_V0_FRAGMENTS):
            valid_fragment_rows = max(0, min(_V0_ROWS, count - chunk * _V0_ROWS))
            ready = self.raw_kv_ring.next_read()
            self.copy_kv_nz_batch(
                ready,
                half,
                kv_lower_rows_l1,
                kv_upper_rows_l1,
                offset,
                next_subblock_rows,
                valid_fragment_rows,
                chunk_start=chunk,
            )

    @cbd.jit
    def stage_softmax(
        self, tick: int, is_first: int, sum_slot: int, is_last: int, score, p_l1_write,
        valid_kv_rows,
    ):  # fmt: skip
        """Run one softmax stage and hand the packed P tile to the P ring."""
        if valid_kv_rows == self.tile_n:
            if is_first == 1:
                self.vector.softmax_rest_full(
                    sum_slot,
                    tick,
                    self._scale,
                    True,
                    True,
                    score,
                    self.p_out,
                    valid_kv_rows,
                    self._sinks is not None,
                )
            else:
                self.vector.softmax_rest_full(
                    sum_slot,
                    tick,
                    self._scale,
                    False,
                    True,
                    score,
                    self.p_out,
                    valid_kv_rows,
                    True,
                )
        else:
            if is_first == 1:
                self.vector.softmax_rest_full(
                    sum_slot,
                    tick,
                    self._scale,
                    True,
                    False,
                    score,
                    self.p_out,
                    valid_kv_rows,
                    self._sinks is not None,
                )
            else:
                self.vector.softmax_rest_full(
                    sum_slot,
                    tick,
                    self._scale,
                    False,
                    False,
                    score,
                    self.p_out,
                    valid_kv_rows,
                    True,
                )
        # UB->L1 strided DMA uses static pitches, so each branch keeps a
        # compile-time head count equal to the selected vec head count.
        self.copy_probability(p_l1_write, valid_kv_rows, self.vec_head_count)
        if is_last == 1:
            self.vector.finalize_softmax_state(sum_slot, self._scale)

    @cbd.jit
    def copy_probability(self, p_l1_write, valid_kv_rows, vec_head_count):
        """Copy the packed P tile from UB into the two L1 probability halves."""
        if vec_head_count == _M48_VEC_HEADS:
            self._copy_probability_static(p_l1_write, valid_kv_rows, _M48_VEC_HEADS)
        else:
            self._copy_probability_static(p_l1_write, valid_kv_rows, VECTOR_HEAD_TILE)

    @cbd.jit
    def _copy_probability_static(self, p_l1_write, valid_kv_rows, vec_head_count):
        p_groups = (valid_kv_rows + _NZ_ROW - 1) // _NZ_ROW
        live_columns = vec_head_count * _NZ_ROW
        source = cbd.from_tensor(
            self.p_out,
            layout=cbd.make_layout((self.tile_n // _NZ_ROW, live_columns + _NZ_ROW)),
        )
        for p_half in cbd.range_constexpr(_KV_HALVES):
            src = source[
                p_half * _P_GROUPS_PER_HALF : (p_half + 1) * _P_GROUPS_PER_HALF,
                0:live_columns,
            ]
            dst = cbd.tile_slice(
                cbd.from_tensor(
                    p_l1_write[p_half],
                    layout=cbd.make_layout((_P_GROUPS_PER_HALF, 2 * live_columns)),
                    data_format="nd",
                ),
                (_P_GROUPS_PER_HALF, live_columns),
                (0, self.subblock_idx),
            )
            groups = max(
                1,
                min(
                    _P_GROUPS_PER_HALF,
                    p_groups - p_half * _P_GROUPS_PER_HALF,
                ),
            )
            cbd.mem_copy(dst[0:groups, None], src[0:groups, None])

    def next_p(self, write):
        slots = (
            (
                self.matmul.p_channels[0].next_write(),
                self.matmul.p_channels[1].next_write(),
            )
            if write
            else (
                self.matmul.p_channels[0].next_read(),
                self.matmul.p_channels[1].next_read(),
            )
        )
        return slots

    def next_kv(self, write):
        return (
            (
                self.matmul.kv_channels[0].next_write(),
                self.matmul.kv_channels[1].next_write(),
            )
            if write
            else (
                self.matmul.kv_channels[0].next_read(),
                self.matmul.kv_channels[1].next_read(),
            )
        )

    def next_result_storage(self, write):
        lo = (
            self.result_channels[0].next_write()
            if write
            else self.result_channels[0].next_read()
        )
        hi = (
            self.result_channels[1].next_write()
            if write
            else self.result_channels[1].next_read()
        )
        return lo, hi

    def next_result(self, write):
        lo, hi = self.next_result_storage(write)
        vec_head_count = self.vec_head_count
        return (
            lo[0:vec_head_count, 0:_OUTPUT_HALF_D],
            lo[vec_head_count : 2 * vec_head_count, 0:_OUTPUT_HALF_D],
            hi[0:vec_head_count, 0:_OUTPUT_HALF_D],
            hi[vec_head_count : 2 * vec_head_count, 0:_OUTPUT_HALF_D],
        )

    @cbd.jit
    def matmul_qk(self, kv_lower_rows_l1, kv_upper_rows_l1, valid_kv_rows):
        self.matmul.bmm1_fanout_q(kv_lower_rows_l1, kv_upper_rows_l1, valid_kv_rows)
        self.matmul.store_s(self.qk_ub.next_write(), valid_kv_rows)

    @cbd.jit
    def cube_pv(self, kv_lower_rows_l1, kv_upper_rows_l1, is_first: int, valid_kv_rows):
        self.matmul.compute_pv_fanout(
            self.next_p(False),
            self.next_result_storage(True),
            kv_lower_rows_l1,
            kv_upper_rows_l1,
            is_first,
            valid_kv_rows,
        )

    @cbd.jit
    def next_query(self, local_query_row, assigned_query_rows):
        valid_sparse_count = cbd.dtypes.int64(0)
        while local_query_row < assigned_query_rows and valid_sparse_count == 0:
            valid_sparse_count = self._valid_sparse_count(
                self._global_query_row(local_query_row)
            )
            local_query_row = (
                local_query_row if valid_sparse_count > 0 else local_query_row + 1
            )
        return local_query_row, valid_sparse_count

    def query_view(self, local_query_row):
        start = (
            self._global_query_row(local_query_row) * self.num_query_heads
            + self.head_start
        )
        return self._q[start : start + self.cube_head_count, 0:D_QK]

    @cbd.jit
    def pipeline_cube(self, assigned_query_rows):
        """Cube-side QK/PV pipeline across the assigned local query rows.

        Loads one query tile into L1, issues QK for the current KV tile, and
        overlaps the next query's QK with PV for the previous tile through the
        shared KV/P rings. Empty queries are skipped by ``next_query``.
        """
        local_query_row, valid_sparse_count = self.next_query(
            cbd.dtypes.int64(0), assigned_query_rows
        )
        if local_query_row < assigned_query_rows:
            self.matmul.load_q(self.query_view(local_query_row))
            kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
            self.matmul_qk(
                kv_lower_rows_l1, kv_upper_rows_l1, min(self.tile_n, valid_sparse_count)
            )
            active_rows = cbd.dtypes.int64(0)
            for row in range(assigned_query_rows):
                active_rows += (
                    1
                    if self._valid_sparse_count(self._global_query_row(row)) > 0
                    else 0
                )
            for _ in range(active_rows):
                next_local_query_row, next_valid_sparse_count = self.next_query(
                    local_query_row + 1, assigned_query_rows
                )
                num_kv_tiles = (valid_sparse_count + self.tile_n - 1) // self.tile_n
                for kv_tile_index in range(num_kv_tiles - 1):
                    previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                    )
                    kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
                    valid_kv_rows = min(
                        self.tile_n,
                        valid_sparse_count - (kv_tile_index + 1) * self.tile_n,
                    )
                    self.matmul_qk(kv_lower_rows_l1, kv_upper_rows_l1, valid_kv_rows)
                    self.cube_pv(
                        previous_kv_lower_rows_l1,
                        previous_kv_upper_rows_l1,
                        1 if kv_tile_index == 0 else 0,
                        self.tile_n,
                    )
                previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                    kv_lower_rows_l1,
                    kv_upper_rows_l1,
                )
                if next_local_query_row < assigned_query_rows:
                    self.matmul.load_q(self.query_view(next_local_query_row))
                    kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
                    self.matmul_qk(
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                        min(self.tile_n, next_valid_sparse_count),
                    )
                self.cube_pv(
                    previous_kv_lower_rows_l1,
                    previous_kv_upper_rows_l1,
                    1 if num_kv_tiles == 1 else 0,
                    valid_sparse_count - (num_kv_tiles - 1) * self.tile_n,
                )
                local_query_row, valid_sparse_count = (
                    next_local_query_row,
                    next_valid_sparse_count,
                )

    @cbd.jit
    def run_vector_pipeline_step(
        self, delay, tick, draining, kv_lower_rows_l1, kv_upper_rows_l1, sparse_indices_ub,
    ):  # fmt: skip
        # Delay taps: index prefetch 0, KV 1, softmax 3, output 4.
        prefetch = delay.tap(0)
        if cbd.const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
            if not draining and prefetch.kv_tile_index >= 0:
                self.copy_index(
                    prefetch.local_query_row,
                    prefetch.kv_tile_index,
                    prefetch.valid_kv_rows,
                )
        score = self.qk_ub.next_read()
        results = self.next_result(False)
        kv_stage = delay.tap(1)
        softmax = delay.tap(3)
        update = delay.tap(4)
        if tick >= 1 and kv_stage.kv_tile_index >= 0:
            self.gather_stage16(
                kv_stage.local_query_row,
                kv_stage.kv_tile_index,
                0,
                kv_stage.valid_kv_rows,
                kv_lower_rows_l1,
                kv_upper_rows_l1,
                sparse_indices_ub,
            )
        if tick >= 3 and softmax.kv_tile_index >= 0:
            p_l1_write = self.next_p(True)
            self.stage_softmax(
                softmax.tick,
                softmax.is_first,
                softmax.sum_slot,
                softmax.is_last,
                score,
                p_l1_write,
                softmax.valid_kv_rows,
            )
        if tick >= 1 and kv_stage.kv_tile_index >= 0:
            self.gather_stage16(
                kv_stage.local_query_row,
                kv_stage.kv_tile_index,
                1,
                kv_stage.valid_kv_rows,
                kv_lower_rows_l1,
                kv_upper_rows_l1,
                sparse_indices_ub,
            )
            if cbd.const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
                # Select the next read buffer only after both 32-index runs.
                sparse_indices_ub = self.index_ub_ring.next_read()
            kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(True)
        if tick >= 4 and update.kv_tile_index >= 0:
            self.vector.bind_result(results)
            if update.is_first == 1:
                for half in cbd.range_constexpr(2):
                    with cbd.vf(mode="simd"):
                        mask, _ = reg.update_mask(1, elem_bits=32)
                        value = reg.vload(results[half * 2], 0)
                        reg.vstore(results[half * 2], 0, value, mask)
            for half in cbd.range_constexpr(2):
                self.stage_update(
                    update.tick,
                    update.local_query_row,
                    update.is_last,
                    update.is_first,
                    update.sum_slot,
                    half,
                )
        delay.advance()
        return kv_lower_rows_l1, kv_upper_rows_l1, sparse_indices_ub

    @cbd.jit
    def pipeline_vector(self, assigned_query_rows):
        """Vector-side gather/softmax/update pipeline for the assigned query rows.

        A four-tap delay line overlaps sparse-index prefetch, KV gather, softmax
        and output update. ``sum_slot`` and ``tick`` select the double-buffered
        online-softmax state; the drain tail reuses invalid metadata slots.
        """
        delay = SlotMajorDelayLineGroup()
        tick = cbd.dtypes.int64(0)
        nonempty_query_count = cbd.dtypes.int64(0)
        kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(True)
        # PA never reads this value; use an existing Tensor rather than None,
        # which the DSL cannot carry through a dynamic loop. No storage is added.
        sparse_indices_ub = self._sparse_indices
        if cbd.const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
            sparse_indices_ub = self.index_ub_ring.next_read()
        for local_query_row in range(assigned_query_rows):
            valid_sparse_count = self._valid_sparse_count(
                self._global_query_row(local_query_row)
            )
            num_kv_tiles = (valid_sparse_count + self.tile_n - 1) // self.tile_n
            for kv_tile_index in range(num_kv_tiles):
                valid_kv_rows = min(
                    self.tile_n, valid_sparse_count - kv_tile_index * self.tile_n
                )
                delay.push(
                    local_query_row=local_query_row,
                    kv_tile_index=kv_tile_index,
                    tick=tick,
                    is_last=1 if kv_tile_index == num_kv_tiles - 1 else 0,
                    is_first=1 if kv_tile_index == 0 else 0,
                    sum_slot=nonempty_query_count % 2,
                    valid_kv_rows=valid_kv_rows,
                )
                kv_lower_rows_l1, kv_upper_rows_l1, sparse_indices_ub = (
                    self.run_vector_pipeline_step(
                        delay,
                        tick,
                        False,
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                        sparse_indices_ub,
                    )
                )
                tick = tick + 1
            nonempty_query_count = nonempty_query_count + (1 if num_kv_tiles > 0 else 0)
        for _ in range(4):
            delay.push(
                local_query_row=0,
                kv_tile_index=-1,
                tick=tick,
                is_last=0,
                is_first=0,
                sum_slot=0,
                valid_kv_rows=0,
            )
            kv_lower_rows_l1, kv_upper_rows_l1, sparse_indices_ub = (
                self.run_vector_pipeline_step(
                    delay,
                    tick,
                    True,
                    kv_lower_rows_l1,
                    kv_upper_rows_l1,
                    sparse_indices_ub,
                )
            )
            tick = tick + 1

    @cbd.jit
    def stage_update(
        self, tick: int, local_query_row: int, is_last: int, is_first: int, sum_slot: int, half,
    ):  # fmt: skip
        # At the final tile, normalize O and write the complete query output.
        # Empty rows bypass the pipeline and are finalized after draining.
        exp_idx = tick % 2
        if is_last == 1:
            if is_first == 1:
                self.vector.update_o(half, True, True, exp_idx, sum_slot, True)
            else:
                self.vector.update_o(half, False, True, exp_idx, sum_slot, True)
            start = (
                self._global_query_row(local_query_row) * self.num_query_heads
                + self.vec_head_start
            )
            self.vector.finalize_o(
                self._out,
                start,
                half,
                sum_slot,
                self._lse,
                (self._dynamic_flags // 2) % 2,
            )
        elif is_first == 0:
            self.vector.update_o(half, False, False, exp_idx, sum_slot, False)
