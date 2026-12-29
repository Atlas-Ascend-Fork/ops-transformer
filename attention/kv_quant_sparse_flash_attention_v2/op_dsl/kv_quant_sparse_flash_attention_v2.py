# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import hashlib
import inspect
import json
import math
import platform
import threading
from functools import cache, lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple, Optional

import cannbotdsl as cbd
import cannbotdsl.ops.reg as reg
import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None

# Query hardware directly; the attention entry does not require a metadata kernel.
AIC_CORE_MAX_NUM = 36

_EMPTY_PARAMETER = inspect.Parameter.empty


def _surface_signature(parameters, *, include_self=False):
    def decorate(function):
        items = []
        if include_self:
            items.append(
                inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)
            )
        for name, annotation, default in parameters:
            items.append(
                inspect.Parameter(
                    name,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    default=default,
                    annotation=annotation,
                )
            )
        function.__signature__ = inspect.Signature(items)
        function.__annotations__ = {
            name: annotation for name, annotation, _ in parameters
        }
        return function

    return decorate


_QSFA_KERNEL_PARAMETERS = (
    ("out_gm", cbd.Tensor, _EMPTY_PARAMETER),
    ("q_gm", cbd.Tensor, _EMPTY_PARAMETER),
    ("sinks_gm", cbd.Tensor, _EMPTY_PARAMETER),
    ("pa_phys_gm", cbd.Tensor, None),
    ("pa_bt_gm", cbd.Tensor, None),
    ("ws_gm", cbd.Tensor, None),
    ("ori_idx_gm", cbd.Tensor, None),
    ("cu_seqlens_q", cbd.Tensor, None),
    ("softmax_lse", cbd.Tensor, None),
    ("ori_topk_length", cbd.Tensor, None),
    ("actual_kv_gm", cbd.Tensor, None),
    ("softmax_scale", cbd.dtypes.float32, 1.0),
    ("batch_consistency", cbd.dtypes.int32, 0),
    ("sparse_mode", cbd.dtypes.int32, 0),
    ("q_s1", cbd.dtypes.int32, 0),
    ("q_actual_provided", cbd.dtypes.int32, 1),
    ("dynamic_flags", cbd.dtypes.int32, 0),
    ("addr_ws_gm", cbd.Tensor, None),
    ("ori_stride_high", cbd.dtypes.uint32, 0),
    ("batch_count", cbd.dtypes.int32, 0),
    ("kv_s2", cbd.dtypes.int32, 0),
)

_QSFA_RUN_PARAMETERS = (
    ("q_gm", cbd.Tensor, _EMPTY_PARAMETER),
    ("ori_kv_gm", cbd.Tensor, _EMPTY_PARAMETER),
    ("ori_idx_gm", cbd.Tensor, _EMPTY_PARAMETER),
    ("ori_bt_gm", cbd.Tensor, _EMPTY_PARAMETER),
    ("ori_len_gm", cbd.Tensor, _EMPTY_PARAMETER),
    ("out_gm", cbd.Tensor, _EMPTY_PARAMETER),
    ("sinks_gm", cbd.Tensor, _EMPTY_PARAMETER),
    ("cu_seqlens_q", cbd.Tensor, _EMPTY_PARAMETER),
    ("actual_kv_gm", cbd.Tensor, _EMPTY_PARAMETER),
    ("workspace_gm", cbd.Tensor, _EMPTY_PARAMETER),
    ("lse_gm", cbd.Tensor, None),
    ("softmax_scale", cbd.dtypes.float32, 1.0),
    ("batch_consistency", cbd.dtypes.int32, 0),
    ("sparse_mode", cbd.dtypes.int32, 0),
    ("q_s1", cbd.dtypes.int32, 0),
    ("q_actual_provided", cbd.dtypes.int32, 1),
    ("dynamic_flags", cbd.dtypes.int32, 0),
    ("addr_ws_gm", cbd.Tensor, None),
    ("ori_stride_high", cbd.dtypes.uint32, 0),
)

_NONPA_RUN_PARAMETERS = (
    ("q", cbd.Tensor, _EMPTY_PARAMETER),
    ("kv", cbd.Tensor, _EMPTY_PARAMETER),
    ("indices", cbd.Tensor, _EMPTY_PARAMETER),
    ("out", cbd.Tensor, _EMPTY_PARAMETER),
    ("sinks", cbd.Tensor, _EMPTY_PARAMETER),
    ("actual_q", cbd.Tensor, _EMPTY_PARAMETER),
    ("actual_kv", cbd.Tensor, _EMPTY_PARAMETER),
    ("workspace", cbd.Tensor, _EMPTY_PARAMETER),
    ("stats", cbd.Tensor, _EMPTY_PARAMETER),
    ("scale", cbd.dtypes.float32, _EMPTY_PARAMETER),
    ("consistent", cbd.dtypes.int32, _EMPTY_PARAMETER),
    ("sparse_mode", cbd.dtypes.int32, _EMPTY_PARAMETER),
    ("q_s1", cbd.dtypes.int32, _EMPTY_PARAMETER),
    ("has_q", cbd.dtypes.int32, _EMPTY_PARAMETER),
    ("flags", cbd.dtypes.int32, _EMPTY_PARAMETER),
    ("batch", cbd.dtypes.int32, _EMPTY_PARAMETER),
    ("kv_s2", cbd.dtypes.int32, _EMPTY_PARAMETER),
)


class _AddrOffsetBuffers(NamedTuple):
    sparse_indices: object
    lens: object
    block_table: object
    out: object


class _AddrOffsetGeometry(NamedTuple):
    row_count: object
    width: object
    cols: object
    pa_block_rows: object
    reciprocal: object
    page_stride_low: object
    page_stride_high: object
    narrow: object


def _get_cube_core_num(device=None):
    return int(torch.npu.get_device_properties(device).cube_core_num)


_ADDR_VEC_OVERRIDE = None
_Q_DTYPE_OVERRIDE = None
_KV_DTYPE_OVERRIDE = None
_KV_LAYOUT_OVERRIDE = "PA_BSND"
_Q_LAYOUT_OVERRIDE = "TND"
# Capacity is static; actual N1 is a runtime tensor dimension.
_HEAD_CAPACITY_OVERRIDE = 64
_HEAD_CAPACITIES = (64, 128)
_MAX_QUERY_HEADS = _HEAD_CAPACITIES[-1]
_FLAG_BSND = 1
_FLAG_RETURN_STATS = 2
_FLAG_NO_SINK = 4
_ADDR_VEC_MODES = ("off", "vec32", "vec64")
_Q_DTYPES = ("bfloat16", "float16")
_KV_DTYPES = ("fp8", "int8")
_Q_LAYOUTS = ("TND", "BSND")
_QSFA_REQUIRED_SPARSE_MODES = (0, 3)
_QSFA_REQUIRED_BLOCK_SIZE = 1
_QSFA_REQUIRED_ATTENTION_MODE = 2
_QSFA_REQUIRED_QUANT_SCALE_REPO_MODE = 1
_QSFA_REQUIRED_TILE_SIZE = 128
_QSFA_REQUIRED_ROPE_HEAD_DIM = 64
_QSFA_REQUIRED_OPTIONS = (
    _QSFA_REQUIRED_BLOCK_SIZE,
    _QSFA_REQUIRED_ATTENTION_MODE,
    _QSFA_REQUIRED_QUANT_SCALE_REPO_MODE,
    _QSFA_REQUIRED_TILE_SIZE,
    _QSFA_REQUIRED_ROPE_HEAD_DIM,
)
_QSFA_REQUIRED_OPTIONS_TEXT = (
    f"block={_QSFA_REQUIRED_BLOCK_SIZE}, "
    f"MLA={_QSFA_REQUIRED_ATTENTION_MODE}, "
    f"inline scales, tile{_QSFA_REQUIRED_TILE_SIZE}, "
    f"rope{_QSFA_REQUIRED_ROPE_HEAD_DIM}"
)
_VEC_TILE_NARROW = (16, 24)
_VEC_TILE_24 = 24
_VEC_SINK_COLUMNS_24 = 64
_COMMON_PA_BLOCK_SIZE = 128
_ADDR_TABLE_MIN_ELEMS = 64
_ADDR_TABLE_ALIGN = 8
_UINT32_MODULUS = 1 << 32


# NZ face stride in BF16 elements; UB padding is skipped by copy-out.
_NZ_ROW = 16

# PA Vec0 prepass owns the full input and output rings.
_ADDR_INPUT_ELEMS = 20992
_ADDR_OUTPUT_ELEMS = 5760  # int64 per slot; twice as many uint32 offsets.
_ADDR_DEPTH = 2
_ADDR_ROWS_NARROW = 18
_ADDR_ROWS_WIDE = 9
_ADDR_LENGTH_ELEMS = 24
_ADDR_INPUT_RESERVE = 64
_ADDR_SHIFT_PAGE_BITS = 7
_ADDR_SHIFT_PAGE_ROWS = 1 << _ADDR_SHIFT_PAGE_BITS

# Compile-time shape contract.
D = 512  # V/output dimension.
D_QK = 576
N2 = 1  # KV heads; the query-to-KV head ratio is 64.
TILE_N = 128  # KV tokens per S2 task.

# ORI row: 512 FP8 E4M3FN or signed INT8 bytes, 64 Q_T rope values,
# then four inline FP32 scales (one per 128 nope values): 656 bytes total.
# Mixed-layout inputs use uint8 byte views internally; no numeric cast occurs.
KV_ROW_BYTES_ORI = 656
_ROPE_ALIAS_HEAD_DIM = D_QK - D
_ROPE_ALIAS_OFFSET_BYTES = _ROPE_ALIAS_HEAD_DIM * D * 2
_KV_SCALE_OFFSET_BYTES = D + (D_QK - D) * 2
_KV_SCALE_OFFSET_WORDS = _KV_SCALE_OFFSET_BYTES // 4
_KV_ROPE_OFFSET_ELEMS = D // 2
_QUANT_GROUP_SIZE = 128
# Empirical midpoint for the selected-KV payload upper bound, not hardware L2
# capacity or a measured transition point.
_KV_NOALLOC_THRESHOLD_BYTES = 256 * 1024 * 1024
# Empirical prefill reuse threshold per batch; cache hints do not affect math.
_KV_L2_PREFILL_MIN_QUERIES = 128

# Preserve the existing GM bytes per Cube: its size encodes the launch grid.
# This allocation is not used for split-query partial results.
_LAUNCH_BYTES_PER_CORE = 263168

# Dequantized KV is written directly from UB to the shared L1 ring.

# Raw KV input uses a padded byte-row layout.
_RAW_KV_ROW_BF16_ELEMS = 336
_RAW_KV_ROW_BYTES = _RAW_KV_ROW_BF16_ELEMS * 2

_KV_HALF_ROWS = TILE_N // 2
_KV_ROWS_PER_AIV = _KV_HALF_ROWS // 2
_GATHER_ROWS = 4  # Two DMA pairs per group; copy remaining live rows individually.
# Sentinel beyond every valid query index; prevents reads past the final cu_q span.
_ADDR_M_INF = 1 << 40


TILE = 64

# L1 per AIC: KV 432 KiB + Q/reserved tail 72 KiB + bank gap 4 KiB = 508 KiB.
# KV remains live through QK/PV; P aliases the KV rope area after QK.
_KV_RING = 3  # KV slots shared by QK and PV.


# Rank contracts and hardware limits (not tensor data values).
_TENSOR_RANK_2D = 2
_TENSOR_RANK_4D = 4
_MAX_PA_BLOCK_SIZE = 1024
_PA_BLOCK_ALIGN = 16
# UB/GM paired-copy source stride is encoded in an unsigned 39-bit field.
_DMA_SOURCE_STRIDE_MAX_BYTES = (1 << 39) - 1


def _sdk_ring_buffer_ir():
    """Return non-public IR helpers isolated for the target cannbotdsl 0.8.4."""
    ring_buffer = cbd.ring_buffer
    return ring_buffer.ir, ring_buffer.cannbotir, ring_buffer.unwrap_operand


def _sdk_native_inspection():
    """Return non-public native artifact inspection helpers for cannbotdsl 0.8.4."""
    runtime = cbd.aot.runtime
    return runtime, cbd.core.compiler.metadata._elf_metadata_section


def _addr_table_elems(table_width):
    return max(
        _ADDR_TABLE_MIN_ELEMS,
        (table_width + _ADDR_TABLE_ALIGN - 1) // _ADDR_TABLE_ALIGN * _ADDR_TABLE_ALIGN,
    )


def _expected_variant_count(nonpa):
    dtype_count = len(_Q_DTYPES) * len(_KV_DTYPES)
    if nonpa:
        return len(_HEAD_CAPACITIES) * dtype_count * (1 + 2 * 2)
    return len(_HEAD_CAPACITIES) * dtype_count * len(_Q_LAYOUTS) * len(_ADDR_VEC_MODES)


def _vec_state_rows(tile_vec_m):
    return 32 if tile_vec_m in _VEC_TILE_NARROW else tile_vec_m


def _vec_sink_columns(tile_vec_m, sinks_span):
    return _VEC_SINK_COLUMNS_24 if tile_vec_m == _VEC_TILE_24 else sinks_span


def _vec_v0_rows(tile_vec_m):
    return 32 if tile_vec_m in _VEC_TILE_NARROW else 16


def _vec_ch_batch_depth(tile_vec_m):
    return 3 if tile_vec_m in _VEC_TILE_NARROW else 2


def _vec_prefetch_gather_first(tile_vec_m):
    return tile_vec_m in _VEC_TILE_NARROW


_COMPILED_HANDLES = []
_COMPILED_KERNEL_LOCK = threading.RLock()
_PROFILED_QSFA_KERNEL = None


def _track_compiled(compiled):
    with _COMPILED_KERNEL_LOCK:
        if all(handle is not compiled for handle in _COMPILED_HANDLES):
            _COMPILED_HANDLES.append(compiled)
    return compiled


def _kv_storage_kind():
    """Original typed KV chooses the numerical decode of the byte carrier."""
    return _KV_DTYPE_OVERRIDE or "fp8"


def _q_storage_dtype():
    """ASC Q_T governs Q, dequantized KV, P and the final output."""
    return cbd.dtypes.float16 if _Q_DTYPE_OVERRIDE == "float16" else cbd.dtypes.bfloat16


def _addr_vec_mode():
    return _ADDR_VEC_OVERRIDE or "off"


def _addr_table_width(k):
    """Pad logical sparse columns to a full TILE_N-token tile."""
    return ((k + TILE_N - 1) // TILE_N) * TILE_N


def _addr_input_root(slot):
    return cbd.from_tensor(slot, layout=cbd.make_layout((1, _ADDR_INPUT_ELEMS)))


def _addr_input_view(root, begin, count):
    return root[0:1, begin : begin + count]


def _copy_addr_elements_from_gm(ch, gm, elem_off, count):
    cbd.mem_copy(
        cbd.from_tensor(ch, layout=cbd.make_layout((1, count))),
        gm.view(gm.shape[0] * gm.shape[1])[elem_off : elem_off + count,].view(1, count),
    )


def _i64(gm, *idx):
    raw = gm[idx] if len(idx) > 1 else gm[idx[0]]
    # Extend int32 GM indices to int64 before physical-address multiplication.
    return cbd.dtypes.int64(raw)


def _qk_tail_b_operand(tensor, rows, aligned_rows, row_start):
    return cbd.from_tensor(
        tensor,
        layout=cbd.make_layout((rows, 64)),
        offset=row_start * 16 * 2,
        physical_layout=cbd.make_layout(
            (4, (rows + 15) // 16, 16, 16),
            stride=(aligned_rows * 16, 256, 16, 1),
        ),
    )


class Kvcache:
    """Resolve PA_BSND block-table indices to physical pages and row offsets.

    Block-table values are global physical page indices; batch selects the table.
    Runtime page sizes need not be powers of two.
    """

    @cbd.jit
    def pa_blk_off(self, gm_block_table, s2_idx, batch_idx, pa_block_rows):
        # Common page size avoids runtime division; all other sizes remain valid.
        blk = cbd.dtypes.int64(0)
        off = cbd.dtypes.int64(0)
        if pa_block_rows == _COMMON_PA_BLOCK_SIZE:
            blk = s2_idx // _COMMON_PA_BLOCK_SIZE
            off = s2_idx % _COMMON_PA_BLOCK_SIZE
        else:
            blk = s2_idx // pa_block_rows
            off = s2_idx % pa_block_rows
        return _i64(gm_block_table, batch_idx, blk), off


def _rope_p_alias_ring(kv_ring, heads):
    """Give P a producer/consumer identity over ordinary allocated KV rope.

    No storage is allocated and no on-chip-space/manual placement is used.
    The source allocation remains owned by the KV ring, including rewind.
    The independent resource prevents auto-sync from merging QK and PV reads.
    """
    ir, cannbotir, unwrap_operand = _sdk_ring_buffer_ir()

    slots = tuple(
        cbd.from_tensor(
            cbd.Tensor._from_ir(value),
            layout=cbd.make_layout((heads, _ROPE_ALIAS_HEAD_DIM)),
            offset=_ROPE_ALIAS_OFFSET_BYTES,
            data_format="nz",
        )
        for value in kv_ring._slot_storage_values
    )
    alias = object.__new__(cbd.RingBuffer)
    alias._depth, alias._mem_loc = len(slots), cbd.MemLoc.L1
    alias._slot_storage_values = tuple(unwrap_operand(slot) for slot in slots)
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

        self.q_lower_heads_l1 = cbd.Buffer(
            cbd.MemLoc.L1,
            _q_storage_dtype(),
            cbd.make_layout((tile_cube_m, 384)),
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
        self.l1_pad = cbd.Buffer(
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
        self.q_upper_heads_l1 = cbd.Buffer(
            cbd.MemLoc.L1,
            _q_storage_dtype(),
            cbd.make_layout((tile_cube_m, 192)),
            data_format="nz",
        )
        # Preserve the N96 tail reservation. M>48 already has a full M64 Q footprint.
        if tile_cube_m % 32 != 0 and tile_cube_m <= 48:
            self.q_tail_pad = cbd.Buffer(
                cbd.MemLoc.L1,
                cbd.dtypes.uint8,
                cbd.make_layout((18432,)),
                data_format="nd",
            )
        self.p_channels = [
            _rope_p_alias_ring(channel, tile_cube_m) for channel in self.kv_channels
        ]
        self.l0a = cbd.RingBuffer(
            cbd.MemLoc.L0A,
            _q_storage_dtype(),
            cbd.make_layout((tile_cube_m, 128)),
            depth=4,
            data_format="nz",
            physical_layout=cbd.make_layout(
                (8, (tile_cube_m + 15) // 16, 16, 16),
                stride=(((tile_cube_m + 15) // 16 * 16) * 16, 256, 16, 1),
            ),
        )
        self.l0b = [
            cbd.Buffer(
                cbd.MemLoc.L0B,
                dtype=_q_storage_dtype(),
                data_format="nz",
                layout=cbd.make_layout((tile_n, 64)),
                physical_layout=cbd.make_layout(
                    (4, tile_n // 16, 16, 16), stride=(tile_n * 16, 256, 16, 1)
                ),
            )
            for _ in range(4)
        ]
        self.l0c_pv = [
            cbd.Buffer(
                cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((tile_cube_m, TILE))
            )
            for _ in range(8)
        ]
        self.l0c_qk = cbd.Buffer(
            cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((tile_cube_m, tile_n))
        )

    @cbd.jit
    def load_q(self, q_tile_gm):
        cbd.mem_copy(
            self.q_lower_heads_l1[0 : self.valid_heads, 0:384],
            q_tile_gm[self.head_start : self.head_start + self.valid_heads, 0:384],
            cbd.copy_options(l2_cache_ctl=4),
        )
        cbd.mem_copy(
            self.q_upper_heads_l1[0 : self.valid_heads, 0:192],
            q_tile_gm[self.head_start : self.head_start + self.valid_heads, 384:D_QK],
            cbd.copy_options(l2_cache_ctl=4),
        )

    @cbd.jit
    def bmm1_fanout_q(self, kv_lower_rows_l1, kv_upper_rows_l1, valid_kv_rows):
        self.bmm1_heads(
            kv_lower_rows_l1,
            kv_upper_rows_l1,
            self.valid_heads,
            valid_kv_rows,
        )

    @cbd.jit
    def bmm1_heads(
        self, kv_lower_rows_l1, kv_upper_rows_l1, actual_heads, valid_kv_rows
    ):
        """Compute QK^T for the valid heads and KV rows into L0C."""
        cbd.cube.set_mmad_direction("m")
        q_lo, q_hi = self.q_lower_heads_l1, self.q_upper_heads_l1
        aligned_rows = (valid_kv_rows + 15) // 16 * 16
        lower_rows = min(aligned_rows, self.tile_n // 2)
        upper_rows = max(aligned_rows - self.tile_n // 2, 0)
        upper_copy_rows = max(16, upper_rows)
        upper_start = self.tile_n // 2 if upper_rows > 0 else aligned_rows * 4
        kv_lower_view = _head_nz_view(kv_lower_rows_l1, self.tile_n // 2, D_QK)
        kv_upper_view = _head_nz_view(kv_upper_rows_l1, self.tile_n // 2, D_QK)
        for col in cbd.range_constexpr(9):
            a_raw = self.l0a.next_write()
            a_slot = cbd.from_tensor(
                a_raw,
                layout=cbd.make_layout((actual_heads, 64)),
                data_format="nz",
                physical_layout=cbd.make_layout(
                    (4, (actual_heads + 15) // 16, 16, 16),
                    stride=(((actual_heads + 15) // 16) * 256, 256, 16, 1),
                ),
            )
            source = q_lo if cbd.const_expr(col < 6) else q_hi
            source_col = col if cbd.const_expr(col < 6) else col - 6
            cbd.mem_copy(
                a_slot,
                cbd.tile_slice(source, (self.tile_cube_m, 64), (0, source_col))[
                    0:actual_heads, 0:64
                ],
            )
            b_raw = self.l0b[col % 4]
            lo = cbd.tile_slice(
                kv_lower_view,
                (self.tile_n // 2, 64),
                (0, col),
            )
            hi = cbd.tile_slice(
                kv_upper_view,
                (self.tile_n // 2, 64),
                (0, col),
            )
            cbd.mem_copy(
                _qk_tail_b_operand(b_raw, lower_rows, aligned_rows, 0),
                lo[0:lower_rows, 0:64],
            )
            # Consume the upper ring slot even when it has no live KV rows.
            cbd.mem_copy(
                _qk_tail_b_operand(b_raw, upper_copy_rows, aligned_rows, upper_start),
                hi[0:upper_copy_rows, 0:64],
            )
            cbd.matmul(
                _head_c_view(self.l0c_qk, actual_heads, valid_kv_rows),
                _head_nz_view(a_slot, actual_heads, 64),
                _head_nz_view(b_raw, valid_kv_rows, 64),
                init=(col == 0),
                unit_flag=3 if col == 8 else 2,
            )

    def store_s(self, buf_score, valid_kv_rows):
        view = _head_c_view(self.l0c_qk, self.valid_heads, valid_kv_rows)
        cbd.mem_copy(
            buf_score[0 : (self.valid_heads + 1) // 2, 0:valid_kv_rows],
            view.partition(dim=0),
            options=cbd.copy_options(unit_flag=3),
        )

    @cbd.jit
    def compute_pv_fanout(
        self, p_l1, results, kv_lower_rows_l1, kv_upper_rows_l1, is_first, valid_kv_rows
    ):
        self.pv_heads(
            p_l1,
            results,
            kv_lower_rows_l1,
            kv_upper_rows_l1,
            is_first,
            self.valid_heads,
            valid_kv_rows,
        )

    @cbd.jit
    def pv_heads(
        self,
        p_l1,
        results,
        kv_lower_rows_l1,
        kv_upper_rows_l1,
        is_first,
        actual_heads,
        valid_kv_rows,
    ):
        """Compute P @ KV and publish the result halves for the vector update."""
        cbd.cube.set_mmad_direction("n")
        a_slot = self.l0a.next_write()
        a_slot = cbd.from_tensor(
            a_slot,
            layout=cbd.make_layout((actual_heads, self.tile_n)),
            data_format="nz",
            physical_layout=cbd.make_layout(
                (self.tile_n // 16, (actual_heads + 15) // 16, 16, 16),
                stride=(((actual_heads + 15) // 16) * 256, 256, 16, 1),
            ),
        )
        aligned_rows = (valid_kv_rows + 15) // 16 * 16
        lower_rows = min(aligned_rows, self.tile_n // 2)
        upper_rows = max(aligned_rows - self.tile_n // 2, 0)
        upper_copy_rows = max(16, upper_rows)
        kv_lower_view = _head_nz_view(kv_lower_rows_l1, self.tile_n // 2, D_QK)
        kv_upper_view = _head_nz_view(kv_upper_rows_l1, self.tile_n // 2, D_QK)
        for col in cbd.range_constexpr(8):
            b_raw = self.l0b[col % 4]
            lo = cbd.tile_slice(
                kv_lower_view,
                (self.tile_n // 2, 64),
                (0, col),
            )
            hi = cbd.tile_slice(
                kv_upper_view,
                (self.tile_n // 2, 64),
                (0, col),
            )
            cbd.mem_copy(
                _head_nz_view(b_raw, 64, lower_rows),
                lo[0:lower_rows, 0:64].permute(1, 0),
            )
            cbd.mem_copy(
                cbd.from_tensor(
                    b_raw,
                    layout=cbd.make_layout((64, upper_copy_rows)),
                    offset=64 * (self.tile_n // 2) * 2,
                    data_format="nz",
                ),
                hi[0:upper_copy_rows, 0:64].permute(1, 0),
            )
            if cbd.const_expr(col == 0):
                pl = _head_nz_view(p_l1[0], self.tile_cube_m, self.tile_n // 2)
                ph = _head_nz_view(p_l1[1], self.tile_cube_m, self.tile_n // 2)
                cbd.mem_copy(
                    a_slot[0:actual_heads, 0:lower_rows],
                    pl[0:actual_heads, 0:lower_rows],
                )
                cbd.mem_copy(
                    a_slot[
                        0:actual_heads,
                        self.tile_n // 2 : self.tile_n // 2 + upper_copy_rows,
                    ],
                    ph[0:actual_heads, 0:upper_copy_rows],
                )
            cbd.matmul(
                _head_c_view(self.l0c_pv[col], actual_heads, 64),
                _head_nz_view(a_slot, actual_heads, aligned_rows),
                _head_nz_view(b_raw, 64, aligned_rows),
                init=True,
                unit_flag=0,
            )
            acc_target, pv_target = results[(col // 4) * 2], results[(col // 4) * 2 + 1]
            if is_first == 1:
                cbd.mem_copy(
                    cbd.tile_slice(acc_target, (self.tile_vec_m, 64), (0, col % 4))[
                        0 : (actual_heads + 1) // 2, 0:64
                    ],
                    _head_c_view(self.l0c_pv[col], actual_heads, 64).partition(dim=0),
                    options=cbd.copy_options(unit_flag=0),
                )
            else:
                cbd.mem_copy(
                    cbd.tile_slice(pv_target, (self.tile_vec_m, 64), (0, col % 4))[
                        0 : (actual_heads + 1) // 2, 0:64
                    ],
                    _head_c_view(self.l0c_pv[col], actual_heads, 64).partition(dim=0),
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
    Double-buffer max/sum by nonempty query and alpha by tick. The two output
    halves serve consecutive queries, with copy completion before reuse.
    """

    def __init__(self, tile_vec_m, tile_n, sinks_span):
        self.sinks_span = sinks_span
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n

        # Double-buffer max/sum by query and exp by task tick.
        self.sm_max_tb = [
            cbd.Buffer(
                cbd.MemLoc.UB,
                cbd.dtypes.float32,
                cbd.make_layout((_vec_state_rows(tile_vec_m), 2)),
            )
            for _ in range(2)
        ]
        self.sm_sum_tb = [
            cbd.Buffer(
                cbd.MemLoc.UB,
                cbd.dtypes.float32,
                cbd.make_layout((_vec_state_rows(tile_vec_m), 2)),
            )
            for _ in range(2)
        ]
        self.sm_exp_tb = [
            cbd.Buffer(
                cbd.MemLoc.UB,
                cbd.dtypes.float32,
                cbd.make_layout((_vec_state_rows(tile_vec_m), 2)),
            )
            for _ in range(2)
        ]

        self.lse_ub = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((tile_vec_m, 1))
        )
        self.lse_ub_view = cbd.from_tensor(
            self.lse_ub, layout=cbd.make_layout((tile_vec_m,))
        )
        # Main-loop output views are bound independently for each 256-column half.

        self.sinks_ub = cbd.Buffer(
            cbd.MemLoc.UB,
            cbd.dtypes.float32,
            cbd.make_layout((1, _vec_sink_columns(tile_vec_m, self.sinks_span))),
        )

    def bind_result(self, results):
        self.result_views = results
        self.out_halves = [
            cbd.from_tensor(
                results[half * 2 + 1],
                _q_storage_dtype(),
                layout=cbd.make_layout((self.tile_vec_m, 256), stride=(512, 1)),
            )
            for half in range(2)
        ]

    @cbd.jit
    def softmax_rest_full(
        self,
        job,
        tile,
        scale,
        first,
        all_valid,
        buf_score,
        buf_p,
        valid_tile_kv_rows,
        has_sink,
    ):
        """Update online softmax state for one KV tile and pack P into NZ layout.

        Args:
            job: Query job index selecting the double-buffered max/sum slot.
            tile: Tile tick selecting the double-buffered exp/rescale slot.
            scale: Softmax scale applied to scores and sink.
            first: 1 for the first valid tile of the query, else 0.
            all_valid: True when every column in the tile is valid.
            buf_score: UB score buffer of shape (tile_vec_m, tile_n).
            buf_p: UB P output buffer in packed NZ layout.
            valid_tile_kv_rows: Number of valid KV rows in this tile.
            has_sink: True when a sink value participates in this query.

        Returns:
            None. Updates self.sm_max_tb/sm_sum_tb/sm_exp_tb in place.
        """
        sm_max = self.sm_max_tb[job % 2]
        sm_sum = self.sm_sum_tb[job % 2]
        sm_exp = self.sm_exp_tb[tile % 2]
        # VF softmax: reduce QK scores, update online state and pack Q_T P in NZ order.
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            mask16 = reg.full_mask(elem_bits=16)
            zero_scale = reg.veqs(
                reg.vdups(self.input_scale, cbd.dtypes.float32), 0.0, mask=mask
            )
            zero_score = reg.vdups(0.0, cbd.dtypes.float32)
            state_mask, _ = reg.update_mask(2 * self.tile_vec_m, elem_bits=32)
            heads_mask, _ = reg.update_mask(self.tile_vec_m, elem_bits=32)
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
                replicated, unused = reg.vinterleave(
                    unscaled_sink_reg, unscaled_sink_reg
                )
                reg.vstore(sm_max, softmax_state_offset, replicated, state_mask)
                initial_sum = reg.vdups(1.0, cbd.dtypes.float32)
                initial_sum = reg.vdups(
                    0.0,
                    cbd.dtypes.float32,
                    mask=neg_inf,
                    mode="merging",
                    merge=initial_sum,
                )
                replicated, unused = reg.vinterleave(initial_sum, initial_sum)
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
                    even_index_reg, cbd.dtypes.int32(valid_tile_kv_rows), mask=mask
                )
                invalid_odd = reg.vges(
                    odd_index_reg, cbd.dtypes.int32(valid_tile_kv_rows), mask=mask
                )
            max_cursor = reg.vsqueeze_and_storeunalign_init(sm_max)
            # Explicit int32 loop values select the VF scalar ABI.
            for query_head_row in cbd.range(
                cbd.dtypes.int32(0),
                cbd.dtypes.int32(self.valid_heads),
                cbd.dtypes.int32(1),
                unroll=1,
            ):
                score_even_reg, score_odd_reg = reg.vload_deinterleave(
                    buf_score, query_head_row * TILE_N
                )
                score_even_reg = reg.vselect(
                    zero_score, score_even_reg, cond_mask=zero_scale
                )
                score_odd_reg = reg.vselect(
                    zero_score, score_odd_reg, cond_mask=zero_scale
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
                cbd.dtypes.int32(self.valid_heads),
                cbd.dtypes.int32(1),
                unroll=1,
            ):
                score_even_reg, score_odd_reg = reg.vload_deinterleave(
                    buf_score, query_head_row * TILE_N
                )
                score_even_reg = reg.vselect(
                    zero_score, score_even_reg, cond_mask=zero_scale
                )
                score_odd_reg = reg.vselect(
                    zero_score, score_odd_reg, cond_mask=zero_scale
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
                    block_stride=self.tile_vec_m + 1,
                    repeat_stride=0,
                )
            reg.vsqueeze_and_storeunalign_finalize(
                sm_sum, softmax_state_offset, sum_cursor
            )
            if cbd.const_expr(not first or has_sink):
                reg.vmem_bar("vst_vld")
                if cbd.const_expr(first and has_sink):
                    # Recompute the first-tile sink contribution directly in score units.
                    sink_value = reg.vload(self.sinks_ub)
                    sink_pair, unused = reg.vinterleave(sink_value, sink_value)
                    maximum = reg.vmuls(
                        reg.vload(sm_max, softmax_state_offset), scale, mask=state_mask
                    )
                    sink_weight = reg.vexp_sub(sink_pair, maximum, mask=state_mask)
                    row_sum_reg = reg.vadd(
                        reg.vload(sm_sum, softmax_state_offset),
                        sink_weight,
                        mask=state_mask,
                    )
                else:
                    row_sum_reg = reg.vmadd(
                        old_sum,
                        rescale_factor_reg,
                        reg.vload(sm_sum, softmax_state_offset),
                        mask=state_mask,
                    )
                reg.vstore(sm_sum, softmax_state_offset, row_sum_reg, state_mask)

    @cbd.jit
    def finalize_softmax_state(self, sum_idx: int, scale):
        # Compact duplicated head state; retain scaled max/sum for statistics.
        sm_max = self.sm_max_tb[sum_idx]
        sm_sum = self.sm_sum_tb[sum_idx]
        with cbd.vf(mode="simd"):
            mask, _ = reg.update_mask(self.tile_vec_m, elem_bits=32)
            maximum = reg.vload(sm_max, 0)
            total = reg.vload(sm_sum, 0)
            maximum, unused = reg.vdeinterleave(maximum, maximum)
            total, unused = reg.vdeinterleave(total, total)
            reg.vstore(sm_max, 0, reg.vmuls(maximum, scale, mask=mask), mask)
            reg.vstore(sm_sum, 0, total, mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def update_o(
        self, half, first, last, exp_idx: int, sum_idx: int, pack_output=False
    ):
        sm_exp = self.sm_exp_tb[exp_idx]
        sm_sum = self.sm_sum_tb[sum_idx]
        accumulator = self.result_views[half * 2]
        partial = self.result_views[half * 2 + 1]
        out = self.out_halves[half]
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            for row in range(self.valid_heads):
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
                for col in cbd.range_constexpr(4):
                    offset = row * 256 + col * 64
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
                            row * 512 + col * 64,
                            packed,
                            mask,
                            pack_mode=reg.PackMode.B32_TO_B16,
                        )
                    else:
                        reg.vstore(accumulator, offset, value, mask)

    @cbd.jit
    def finalize_general(self, out, start, half, sum_idx, lse, enable_lse):
        if self.valid_heads > 0:
            cbd.mem_copy(
                out[start : start + self.valid_heads, half * 256 : (half + 1) * 256],
                self.out_halves[half][0 : self.valid_heads, 0:256],
                options=cbd.copy_options(l2_cache_ctl=4),
            )
            if cbd.const_expr(half == 0):
                if enable_lse != 0:
                    for statistic in cbd.range_constexpr(2):
                        source = (
                            self.sm_max_tb[sum_idx]
                            if cbd.const_expr(statistic == 0)
                            else self.sm_sum_tb[sum_idx]
                        )
                        with cbd.vf(mode="simd"):
                            mk, _ = reg.update_mask(self.valid_heads, elem_bits=32)
                            reg.vstore(self.lse_ub, 0, reg.vload(source, 0), mk)
                        base = start + statistic * (lse.shape[0] // 2)
                        cbd.mem_copy(
                            lse[base : base + self.valid_heads,],
                            self.lse_ub_view[0 : self.valid_heads,],
                        )

    @cbd.jit
    def empty_general(self, out, start, lse, enable_lse):
        if self.valid_heads > 0:
            zero = cbd.Buffer(
                cbd.MemLoc.UB, _q_storage_dtype(), cbd.make_layout((1, 512))
            )
            with cbd.vf(mode="simd"):
                zero_mask = reg.full_mask(elem_bits=16)
                for col in range(0, 512, 128):
                    reg.vstore(
                        zero,
                        col,
                        reg.vdups(0.0, _q_storage_dtype(), mask=zero_mask),
                        zero_mask,
                    )
            for row in range(self.valid_heads):
                cbd.mem_copy(out[start + row : start + row + 1, 0:512], zero)
            if enable_lse != 0:
                for statistic in cbd.range_constexpr(2):
                    with cbd.vf(mode="simd"):
                        stats_mask, _ = reg.update_mask(self.valid_heads, elem_bits=32)
                        val = (
                            reg.vreinterpret_lanes(
                                reg.vdups(0xFF800000, cbd.dtypes.uint32),
                                cbd.dtypes.float32,
                            )
                            if cbd.const_expr(statistic == 0)
                            else reg.vdups(0.0, cbd.dtypes.float32)
                        )
                        reg.vstore(self.lse_ub, 0, val, stats_mask)
                    base = start + statistic * (lse.shape[0] // 2)
                    cbd.mem_copy(
                        lse[base : base + self.valid_heads,],
                        self.lse_ub_view[0 : self.valid_heads,],
                    )


@cbd.datastruct
class PipelineRingState:
    clock: cbd.CArray[cbd.dtypes.int64, 1]
    metadata: cbd.CArray[cbd.dtypes.int64, 64]


class SlotMajorDelayLineGroup:
    def __init__(self):
        self.state = PipelineRingState(clock=[0], metadata=[0] * 64)
        self.fields = ("m", "n", "t", "last", "first", "sum_slot", "valid", "kv_begin")

    def push(self, **kwargs):
        metadata_slot_offset = self.state.clock[0] % 8 * 8
        for i, field in enumerate(self.fields):
            self.state.metadata[metadata_slot_offset + i] = cbd.dtypes.int64(
                kwargs[field]
            )

    def tap(self, lag):
        metadata_slot_offset = (self.state.clock[0] + 8 - lag) % 8 * 8
        return SimpleNamespace(
            **{
                field: self.state.metadata[metadata_slot_offset + i]
                for i, field in enumerate(self.fields)
            }
        )

    def advance(self):
        self.state.clock[0] = (self.state.clock[0] + 1) % 8


class QsfaKernel:
    """Device attention pipeline; tensor views and launch live in _run_qsfa."""

    def __init__(
        self, tile_cube_m, tile_vec_m, tile_n, head_group_count=1, total_heads=64
    ):
        self.tile_cube_m = tile_cube_m
        self.tile_vec_m = tile_vec_m
        self.kv_layout = _KV_LAYOUT_OVERRIDE
        self.nonpa = self.kv_layout != "PA_BSND"
        self.q_layout = _Q_LAYOUT_OVERRIDE
        # A 32-row V0 fragment needs one VF pass per AIV per half.
        # Two NZ33 output slots retain one padding row per face; UB ends at 260448 B.
        self._v0_rows = _vec_v0_rows(tile_vec_m)
        self._prefetch_gather_first = _vec_prefetch_gather_first(tile_vec_m)
        self.tile_n = tile_n
        self.head_group_count = head_group_count
        self.total_heads = total_heads
        self.heads_per_group = (total_heads + head_group_count - 1) // head_group_count
        # Cross-core chains: QK (AIC to AIV, depth 1), P (AIV to AIC, depth 1),
        # and PV (AIC to AIV, depth 1). UB shapes cover one AIV; P covers both halves.

        self.block_idx = cbd.get_block_idx()
        self.subblock_idx = cbd.get_subblock_id()
        self._head_group_idx = self.block_idx % head_group_count

        self.sinks_span = tile_vec_m

        self.matmul = Matmul(tile_cube_m, tile_vec_m, tile_n)
        self.kvcache = Kvcache()

    @_surface_signature(_QSFA_KERNEL_PARAMETERS, include_self=True)
    def __call__(self, *args):
        (
            out_gm,
            q_gm,
            sinks_gm,
            pa_phys_gm,
            pa_bt_gm,
            ws_gm,
            ori_idx_gm,
            cu_seqlens_q,
            softmax_lse,
            ori_topk_length,
            actual_kv_gm,
            softmax_scale,
            batch_consistency,
            sparse_mode,
            q_s1,
            q_actual_provided,
            dynamic_flags,
            addr_ws_gm,
            ori_stride_high,
            batch_count,
            kv_s2,
        ) = args
        # Keep original input axes in the host ABI; normalize layouts inside the
        # kernel trace so the host never merges or splits tensor axes.
        if cbd.const_expr(self.q_layout == "BSND"):
            q_flat = q_gm.view(q_gm.shape[0] * q_gm.shape[1] * q_gm.shape[2], D_QK)
            out_flat = out_gm.view(
                out_gm.shape[0] * out_gm.shape[1] * out_gm.shape[2], D
            )
            ori_idx_flat = ori_idx_gm.view(
                ori_idx_gm.shape[0] * ori_idx_gm.shape[1], ori_idx_gm.shape[-1]
            )
        else:
            q_flat = q_gm.view(q_gm.shape[0] * q_gm.shape[1], D_QK)
            out_flat = out_gm.view(out_gm.shape[0] * out_gm.shape[1], D)
            ori_idx_flat = ori_idx_gm.view(ori_idx_gm.shape[0], ori_idx_gm.shape[-1])
        if cbd.const_expr(self.nonpa):
            if cbd.const_expr(self.kv_layout == "BSND"):
                kv_rows = (
                    pa_phys_gm.shape[0] * pa_phys_gm.shape[1] * pa_phys_gm.shape[2]
                )
            else:
                kv_rows = pa_phys_gm.shape[0] * pa_phys_gm.shape[1]
            ori_pool = pa_phys_gm.view(kv_rows, KV_ROW_BYTES_ORI)
        else:
            ori_pool = pa_phys_gm
        sinks_k = sinks_gm.view(1, sinks_gm.shape[0])
        if cbd.const_expr(cu_seqlens_q is not None):
            cu_q = cu_seqlens_q.view(1, cu_seqlens_q.shape[0])
        else:
            cu_q = None
        if cbd.const_expr(ori_topk_length is not None):
            ori_len_flat = ori_topk_length.view(
                ori_topk_length.shape[0] * ori_topk_length.shape[1]
            )
        else:
            ori_len_flat = None
        if cbd.const_expr(softmax_lse is not None):
            lse_flat = softmax_lse.view(
                softmax_lse.shape[0] * softmax_lse.shape[1] * softmax_lse.shape[2]
            )
        else:
            lse_flat = None
            # Scalar GM reads are cached. Reused allocations may contain old input
            # lines from earlier launches; invalidate before reading this invocation.
        cbd.dci()
        # Workspace capacity encodes the launch grid.
        self._b_rt = batch_count if cbd.const_expr(self.nonpa) else cu_q.shape[1]
        self._kv_s2 = kv_s2
        # Zero scale makes every live QK score zero. Use a unit internal
        # scale to avoid reciprocal-of-zero and zero times masked -inf.
        self._input_scale = softmax_scale
        self._scale = 1.0 if softmax_scale == 0.0 else softmax_scale
        self._batch_consistency = batch_consistency
        self._ori_page_stride = ori_pool.stride[0]
        if cbd.const_expr(_addr_vec_mode() == "vec64"):
            self._ori_stride_high = ori_stride_high
            self._ori_page_stride = cbd.dtypes.int64(
                ori_stride_high
            ) * cbd.dtypes.int64(_UINT32_MODULUS) + cbd.dtypes.int64(
                cbd.dtypes.uint32(self._ori_page_stride)
            )
        self._pa_block_rows = ori_pool.shape[1]
        if cbd.const_expr(self.nonpa):
            storage_bytes = cbd.dtypes.int64(ori_pool.shape[0]) * KV_ROW_BYTES_ORI
        else:
            storage_bytes = (
                ori_pool.shape[0] - 1
            ) * self._ori_page_stride + self._pa_block_rows * KV_ROW_BYTES_ORI
        self._kv_bytes = ori_pool.view(storage_bytes)
        # Sinks carry the actual head extent for this invocation. Buffer capacity
        # and head-group count remain static within a compiled variant.
        self.total_heads = sinks_k.shape[1]
        self.heads_per_group = (
            self.total_heads + self.head_group_count - 1
        ) // self.head_group_count
        self.head_start = self._head_group_idx * self.heads_per_group
        self.valid_cube_heads = min(
            self.heads_per_group, self.total_heads - self.head_start
        )
        self.vec_heads = (self.valid_cube_heads + 1) // 2
        self.vec_head_start = self.head_start + self.subblock_idx * self.vec_heads
        self.valid_vec_heads = max(
            0,
            min(
                self.vec_heads,
                self.valid_cube_heads - self.subblock_idx * self.vec_heads,
            ),
        )
        self.matmul.head_start = self.head_start
        self.matmul.valid_heads = self.valid_cube_heads
        self._q = q_flat
        self._sinks = sinks_k
        self._out = out_flat
        self._lse = lse_flat
        self._ori_topk_length = ori_len_flat

        self._cu_q = cu_q
        self._q_s1 = q_s1
        self._q_actual_provided = q_actual_provided
        self._bsnd_flag = (dynamic_flags // _FLAG_BSND) % 2
        self._return_stats = (dynamic_flags // _FLAG_RETURN_STATS) % 2
        self._no_sink = (dynamic_flags // _FLAG_NO_SINK) % 2
        self._actual_kv = actual_kv_gm
        self._sparse_mode = sparse_mode

        self._pa_phys, self._pa_bt = ori_pool, pa_bt_gm
        self._ori_idx = ori_idx_flat
        if cbd.const_expr(_addr_vec_mode() != "off"):
            self._addr_k = self._ori_idx.shape[1]
            self._addr_cols = _addr_table_width(self._addr_k)
            self._addr_narrow = _addr_vec_mode() != "vec64"
            offset_dtype = cbd.dtypes.uint32 if self._addr_narrow else cbd.dtypes.int64
            offset_bytes = 4 if self._addr_narrow else 8
            self._addr_tab = addr_ws_gm.view(offset_dtype).view(
                addr_ws_gm.shape[0] // offset_bytes // self._addr_cols, self._addr_cols
            )
            self._addr_bar_flag = 9
            self._addr_bar_sid = 15

            # ASC arch35 InitCalcParamsEach: each query is one basic task (S2 is
            # not a scheduling weight). Split-G pairs share the same query interval.
            # Fixed ceil-sized chunks differ from metadata's quotient/remainder plan.
        total_rows = cbd.dtypes.int64(0)
        if cbd.const_expr(self.kv_layout == "BSND") or self._bsnd_flag != 0:
            total_rows = cbd.dtypes.int64(self._ori_idx.shape[0])
        else:
            total_rows = _i64(self._cu_q, 0, self._b_rt - 1)
        logical_core = self.block_idx // self.head_group_count
        m_start, m_stride, row_count = self._plan_row_partition(
            total_rows, logical_core
        )
        # Merge runtime scheduling choices before binding kernel attributes.
        # Otherwise the DSL can pair contiguous counts with interleaved rows.
        self._m_start = m_start
        self._m_stride = m_stride
        if cbd.const_expr(_addr_vec_mode() != "off"):
            active_queries = cbd.dtypes.int64(-1)
            if cbd.is_aic():
                # Continue overlapping the long-query count with the AIV prepass.
                if self._ori_idx.shape[0] >= _KV_L2_PREFILL_MIN_QUERIES * self._b_rt:
                    active_queries = cbd.dtypes.int64(0)
                    for row in range(row_count):
                        row_begin, row_end = self.query_tile_range(row, row_count)
                        active_queries += 1 if row_end > row_begin else 0
            else:
                self._addr_init_buffers()
                self._addr_precompute(row_count)
            self._addr_active_queries = active_queries
            if cbd.const_expr(self.head_group_count == 2):
                self._grid_sync()
            else:
                vec_to_cube = cbd.BlockSync(
                    "block_vec_to_cube", flag_id=self._addr_bar_sid
                )
                vec_to_cube.wait(cbd.PIPE.MTE1)
                cube_to_vec = cbd.BlockSync(
                    "block_cube_to_vec", flag_id=self._addr_bar_flag
                )
                cube_to_vec.arrive(cbd.PIPE.MTE1)
            cbd.onchip_rewind(reset_sync_id=False)

        self._setup_main_ub()

        if cbd.is_aic():
            self.pipeline_cube(row_count)
        else:
            self.pipeline_vector(row_count)

            # Empty queries never enter the delay line. Write their outputs after
            # draining so the shared output buffer cannot disturb pending PVs.
        for m_seq in range(0, row_count):
            m_idx = self._m_idx(m_seq)
            if self._n_end_rt(m_idx) == 0:
                start = m_idx * self.total_heads + self.vec_head_start
                self.vector.empty_general(
                    self._out,
                    start,
                    self._lse,
                    self._return_stats,
                )

    @cbd.jit
    def _grid_sync(self):
        if cbd.is_aic():
            cbd.cube_pipe_barrier(cbd.PIPE.ALL)
        else:
            cbd.vec_pipe_barrier(cbd.PIPE.ALL)
        vec_to_cube = cbd.BlockSync("block_vec_to_cube", flag_id=10)
        if cbd.is_aic():
            vec_to_cube.wait(cbd.PIPE.S)
        else:
            vec_to_cube.arrive(cbd.PIPE.MTE3)
        all_cube = cbd.BlockSync("all_cube_to_cube", flag_id=11)
        if cbd.is_aic():
            all_cube.arrive(cbd.PIPE.FIXPIPE)
            all_cube.wait(cbd.PIPE.S)
        all_vec = cbd.BlockSync("all_vec_to_vec", flag_id=12)
        if cbd.is_aic():
            pass
        else:
            all_vec.arrive(cbd.PIPE.MTE3)
            all_vec.wait(cbd.PIPE.S)
        cube_to_vec = cbd.BlockSync("block_cube_to_vec", flag_id=13)
        if cbd.is_aic():
            cube_to_vec.arrive(cbd.PIPE.MTE1)
        else:
            cube_to_vec.wait(cbd.PIPE.S)

    @cbd.jit
    def _setup_main_ub(self):
        # Allocate only after address-prepass storage is dead. L1/L0 and their
        # cross-core protocols remain live across rewind; do not reset IDs.
        self._ori_l2_hint = self.kv_l2_hints()
        tile_vec_m, tile_n = self.tile_vec_m, self.tile_n
        # 两个 256 列半区分别交接，每个 channel 的前/后 32 行为累加区/部分结果。
        self.result_channels = [
            cbd.RingBuffer(
                cbd.MemLoc.UB,
                cbd.dtypes.float32,
                cbd.make_layout((2 * tile_vec_m, 256)),
                depth=1,
                data_format="nd",
            )
            for half in range(2)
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
        self.vector = Vector(
            tile_vec_m,
            tile_n,
            sinks_span=self.sinks_span,
        )

        self.vector.input_scale = self._input_scale
        self.vector.valid_heads = self.valid_vec_heads
        # No sink input: never load the uninitialized shape carrier.
        if self._no_sink == 0:
            if self.valid_vec_heads > 0:
                cbd.mem_copy(
                    self.vector.sinks_ub[0:1, 0 : self.valid_vec_heads],
                    self._sinks[
                        0:1,
                        self.vec_head_start : self.vec_head_start
                        + self.valid_vec_heads,
                    ],
                )

        # The existing scalar PA path accepts runtime page sizes and does not
        # allocate an on-chip buffer proportional to the block-table capacity.
        # N96: two previous-tile halves plus the next lower half can be live.
        # Other head counts retain the original two-slot allocation and schedule.
        self.ch_batch_bytes = cbd.RingBuffer(
            cbd.MemLoc.UB,
            cbd.dtypes.uint8,
            cbd.make_layout((_KV_ROWS_PER_AIV, _RAW_KV_ROW_BYTES)),
            depth=_vec_ch_batch_depth(tile_vec_m),
        )
        # DMA and VF share one byte RingBuffer; interpret scale bits in registers.
        # Do not create a second typed RingBuffer for the same slot.
        if cbd.const_expr(self.nonpa):
            # One compact index span per half, including empty halves.
            self.index_ring = cbd.RingBuffer(
                cbd.MemLoc.UB,
                cbd.dtypes.int32,
                cbd.make_layout((2 * _KV_ROWS_PER_AIV,)),
                depth=2,
            )
        self._v0_out = cbd.RingBuffer(
            cbd.MemLoc.UB,
            _q_storage_dtype(),
            cbd.make_layout((D_QK // 16, self._v0_rows + 1, 16)),
            depth=2,
        )

        # m_seq is core-local; m_idx is global. Tick increases across queries.
        # Gather and softmax use the same valid sparse prefix.
        # S2 start values are sparse-index column offsets, not token values.

    @cbd.jit
    def _m_idx(self, m_seq: int):
        # Map the local query index using the kernel-computed query start.
        return self._m_start + m_seq * self._m_stride

    @cbd.jit
    def _plan_row_partition(self, total_rows, logical_core):
        """Plan this core's contiguous or BSND-interleaved query row interval."""
        logical_cores = cbd.get_block_num() // self.head_group_count
        rows_per_core = (total_rows + logical_cores - 1) // logical_cores
        m_start = min(logical_core * rows_per_core, total_rows)
        m_end = min(m_start + rows_per_core, total_rows)
        row_count = m_end - m_start
        m_stride = cbd.dtypes.int64(1)
        # Mixed-length BSND can leave entire contiguous core chunks padded.
        # Interleave storage rows only when actual Q lengths contain padding.
        if cbd.const_expr(self.kv_layout == "BSND"):
            if self._q_actual_provided != 0 and self._q_s1 > 16:
                valid_rows = cbd.dtypes.int64(0)
                for batch in range(self._b_rt):
                    valid_rows += self._bsnd_query_length(batch)
                if valid_rows < total_rows:
                    m_start = logical_core
                    m_stride = logical_cores
                    row_count = max(
                        cbd.dtypes.int64(0),
                        (total_rows + logical_cores - 1 - logical_core)
                        // logical_cores,
                    )
        return m_start, m_stride, row_count

    @cbd.jit
    def _bsnd_query_length(self, batch: int):
        # None actualQ uses storage S1; the placeholder values are never read.
        length = cbd.dtypes.int64(self._q_s1)
        if cbd.const_expr(self._cu_q is not None):
            if self._q_actual_provided != 0:
                length = _i64(self._cu_q, 0, batch)
        return length

    @cbd.jit
    def _batch_of(self, m_idx: int):
        result = cbd.dtypes.int64(0)
        if cbd.const_expr(self.kv_layout == "BSND") or self._bsnd_flag != 0:
            result = m_idx // cbd.dtypes.int64(self._q_s1)
        else:
            lo, hi = cbd.dtypes.int64(0), cbd.dtypes.int64(self._b_rt)
            while lo < hi:
                mid = (lo + hi) // 2
                take = _i64(self._cu_q, 0, mid) <= m_idx
                lo = mid + 1 if take else lo
                hi = hi if take else mid
            result = lo
        return result

    @cbd.jit
    def _bound_after(self, batch: int, b_last: int):
        bound = cbd.dtypes.int64(_ADDR_M_INF)
        if batch < b_last:
            if cbd.const_expr(self.kv_layout == "BSND") or self._bsnd_flag != 0:
                bound = (batch + 1) * cbd.dtypes.int64(self._q_s1)
            else:
                bound = _i64(self._cu_q, 0, batch)
        return bound

    @cbd.jit
    def resolve_kv_span(self, batch):
        begin = cbd.dtypes.int64(0)
        length = cbd.dtypes.int64(self._kv_s2)
        if cbd.const_expr(self.kv_layout == "BSND"):
            begin = cbd.dtypes.int64(batch) * cbd.dtypes.int64(self._kv_s2)
            if cbd.const_expr(self._actual_kv is not None):
                length = _i64(self._actual_kv, batch)
        elif cbd.const_expr(self.kv_layout == "TND"):
            if batch > 0:
                begin = _i64(self._actual_kv, batch - 1)
            length = _i64(self._actual_kv, batch) - begin
        else:
            length = _i64(self._actual_kv, batch)
        return begin, length

    @cbd.jit
    def _kv_partition(self, half, valid):
        # Both AIVs share the live prefix of each 64-token half.
        rows = max(0, min(_KV_HALF_ROWS, valid - half * _KV_HALF_ROWS))
        first = (rows + 1) // 2
        second = rows // 2
        offset = self.subblock_idx * first
        count = first if self.subblock_idx == 0 else second
        return offset, count, second

    @cbd.jit
    def prefetch_sparse_indices(self, m_seq, n, valid):
        slot = self.index_ring.next_write()
        row = self._m_idx(m_seq)
        for half in cbd.range_constexpr(2):
            offset, count, _ = self._kv_partition(half, valid)
            if count > 0:
                start = n * self.tile_n + half * _KV_HALF_ROWS + offset
                local = half * _KV_ROWS_PER_AIV
                cbd.mem_copy(
                    slot[local : local + count].view(1, count),
                    self._ori_idx[row, start : start + count],
                )

    @cbd.jit
    def _ori_valid_width(self, m_idx: int):
        return self._ori_width_for_batch(m_idx, self._batch_of(m_idx))

    @cbd.jit
    def _ori_width_for_batch(self, m_idx: int, batch: int):
        # Move the former AICPU length normalization into the attention kernel.
        # Queries with an empty causal window still own a scheduling task and
        # are zeroed after the original pipeline drains.
        limit = cbd.dtypes.int64(self._ori_idx.shape[1])
        kv_begin, visible = self.resolve_kv_span(batch)
        if cbd.const_expr(self.kv_layout == "BSND") or self._bsnd_flag != 0:
            q_position = m_idx - batch * cbd.dtypes.int64(self._q_s1)
            q_length = self._bsnd_query_length(batch)
            if self._sparse_mode == 3:
                visible = visible - q_length + q_position + 1
                # Keep all storage tasks; actualQ padding and mask-empty rows drain to zero.
            if q_position >= q_length:
                visible = cbd.dtypes.int64(0)
        elif self._sparse_mode == 3:
            q_begin = cbd.dtypes.int64(0)
            if batch > 0:
                q_begin = _i64(self._cu_q, 0, batch - 1)
            q_end = _i64(self._cu_q, 0, batch)
            visible = visible - (q_end - q_begin) + (m_idx - q_begin) + 1
        limit = min(limit, visible)
        if cbd.const_expr(self._ori_topk_length is not None):
            limit = min(limit, _i64(self._ori_topk_length, m_idx))
        limit = max(limit, cbd.dtypes.int64(0))
        if limit > 0:
            if _i64(self._ori_idx, m_idx, limit - 1) < 0:
                lo, hi = cbd.dtypes.int64(0), limit
                while lo < hi:
                    mid = (lo + hi) // 2
                    missing = _i64(self._ori_idx, m_idx, mid) < 0
                    hi = mid if missing else hi
                    lo = lo if missing else mid + 1
                limit = lo
        return limit

    @cbd.jit
    def _n_end_rt(self, m_idx: int):
        w = self._ori_valid_width(m_idx)
        return (w + self.tile_n - 1) // self.tile_n

    @cbd.jit
    def _antiquant_vf_quant_group128(self, kv_raw_bytes, out, rows):
        """Dequantize FP8/INT8 group-128 KV rows into the V0 16-bit output buffer.

        Args:
            kv_raw_bytes: Raw KV bytes in the padded UB row layout.
            out: Destination 16-bit (BF16/FP16) V0 UB buffer.
            rows: Number of KV rows to process.

        Returns:
            None. Writes dequantized rows into out.
        """
        scales = cbd.from_tensor(
            kv_raw_bytes,
            layout=cbd.make_layout((self._v0_rows, _RAW_KV_ROW_BYTES // 4)),
            dtype=cbd.dtypes.float32,
            data_format="nd",
        )
        rope = cbd.from_tensor(
            kv_raw_bytes,
            layout=cbd.make_layout((self._v0_rows, _RAW_KV_ROW_BF16_ELEMS)),
            dtype=_q_storage_dtype(),
            data_format="nd",
        )
        with cbd.vf(mode="simd"):
            m32, _ = reg.update_mask(64, elem_bits=32)
            m16, _ = reg.update_mask(128, elem_bits=16)
            mrope, _ = reg.update_mask(64, elem_bits=16)
            m8, _ = reg.update_mask(256, elem_bits=8)
            for i in cbd.range(
                cbd.dtypes.int32(0),
                cbd.dtypes.int32(rows),
                cbd.dtypes.int32(1),
                unroll=1,
            ):
                for j in tuple(range(4)):
                    scale = reg.vload_broadcast(
                        scales,
                        i * (_RAW_KV_ROW_BYTES // 4) + _KV_SCALE_OFFSET_WORDS + j,
                    )
                    unpacked = reg.vload_unpack(
                        kv_raw_bytes,
                        i * _RAW_KV_ROW_BYTES + j * _QUANT_GROUP_SIZE,
                        unpack_mode="b8_to_b16",
                    )
                    if cbd.const_expr(_kv_storage_kind() == "int8"):
                        # UNPACK2 places each signed byte in the low byte of
                        # a halfword. Select those bytes before the exact
                        # INT8 -> FP16 -> FP32 conversion used by ASC.
                        signed = reg.vreinterpret_lanes(unpacked, cbd.dtypes.int8)
                        half_values = reg.vcast(
                            signed,
                            cbd.dtypes.float16,
                            mask=m8,
                            reg_layout=reg.RegLayout.ZERO,
                        )
                        even = reg.vcast(
                            half_values,
                            cbd.dtypes.float32,
                            mask=m16,
                            reg_layout=reg.RegLayout.ZERO,
                        )
                        odd = reg.vcast(
                            half_values,
                            cbd.dtypes.float32,
                            mask=m16,
                            reg_layout=reg.RegLayout.ONE,
                        )
                    else:
                        fp8 = reg.vreinterpret_lanes(unpacked, cbd.dtypes.float8_e4m3fn)
                        even = reg.vcast(
                            fp8,
                            cbd.dtypes.float32,
                            mask=m8,
                            reg_layout=reg.RegLayout.ZERO,
                        )
                        odd = reg.vcast(
                            fp8,
                            cbd.dtypes.float32,
                            mask=m8,
                            reg_layout=reg.RegLayout.TWO,
                        )
                    even = reg.vmul(even, scale, mask=m32)
                    odd = reg.vmul(odd, scale, mask=m32)
                    even = reg.vcast(
                        even,
                        _q_storage_dtype(),
                        mask=m32,
                        rounding="rn",
                        reg_layout=reg.RegLayout.ZERO,
                    )
                    odd = reg.vcast(
                        odd,
                        _q_storage_dtype(),
                        mask=m32,
                        rounding="rn",
                        reg_layout=reg.RegLayout.ONE,
                    )
                    packed = reg.vadd(even, odd, mask=m16)
                    self._v0_store(out, i, j * _QUANT_GROUP_SIZE, packed, m16)
                self._v0_store(
                    out,
                    i,
                    D,
                    reg.vload_strided(
                        rope,
                        i * _RAW_KV_ROW_BF16_ELEMS + _KV_ROPE_OFFSET_ELEMS,
                        mrope,
                        block_stride=1,
                        repeat_stride=0,
                    ),
                    mrope,
                )
                # PV reads aligned groups. Initialize padding without loading extra KV.
                # An empty fragment still publishes two dummy NZ rows.
            padded = (cbd.dtypes.int32(rows) + self._v0_rows - 1) // self._v0_rows
            end = padded * (self._v0_rows - 2) + 2
            zero = reg.vdups(0.0, _q_storage_dtype(), mask=m16)
            for i in cbd.range(
                cbd.dtypes.int32(rows), end, cbd.dtypes.int32(1), unroll=1
            ):
                for j in tuple(range(4)):
                    self._v0_store(out, i, j * _QUANT_GROUP_SIZE, zero, m16)
                self._v0_store(out, i, D, zero, mrope)

    @cbd.jit
    def _v0_store(self, out, i, col, val, mask):
        # i is the token row and col the D column; offsets use 16-bit elements.
        # NZ(rows+1): each face includes one padding row to retain bank skew.
        # All stores retain the original per-row 16-bit conversion and feature order.
        reg.vstore_strided(
            out,
            (col // 16) * ((self._v0_rows + 1) * _NZ_ROW) + i * _NZ_ROW,
            val,
            mask,
            block_stride=self._v0_rows + 1,
            repeat_stride=0,
        )

    @cbd.jit
    def kv_l2_hints(self):
        ori_hint = cbd.dtypes.int32(0)
        # Bound selected KV bytes from existing shapes; promote before multiplying.
        storage_tokens = cbd.dtypes.int64(self._pa_phys.shape[0])
        if cbd.const_expr(not self.nonpa):
            storage_tokens *= cbd.dtypes.int64(self._pa_phys.shape[1])
        selected_kv_upperbound_bytes = min(
            cbd.dtypes.int64(self._ori_idx.shape[0])
            * cbd.dtypes.int64(self._ori_idx.shape[1]),
            storage_tokens,
        ) * cbd.dtypes.int64(KV_ROW_BYTES_ORI)
        if selected_kv_upperbound_bytes >= cbd.dtypes.int64(
            _KV_NOALLOC_THRESHOLD_BYTES
        ):
            # For a large upper bound, require at most one query in every batch.
            if self._ori_idx.shape[0] <= 1:
                ori_hint = cbd.dtypes.int32(4)
            elif cbd.dtypes.int64(self._ori_idx.shape[0]) <= cbd.dtypes.int64(
                self._b_rt
            ):
                longest_q = cbd.dtypes.int64(0)
                for batch in range(self._b_rt):
                    q_span = cbd.dtypes.int64(0)
                    if cbd.const_expr(self.kv_layout == "BSND") or self._bsnd_flag != 0:
                        q_span = self._bsnd_query_length(batch)
                    else:
                        q_begin = cbd.dtypes.int64(0)
                        if batch > 0:
                            q_begin = _i64(self._cu_q, 0, batch - 1)
                        q_span = _i64(self._cu_q, 0, batch) - q_begin
                    longest_q = max(longest_q, q_span)
                if longest_q <= 1:
                    ori_hint = cbd.dtypes.int32(4)
        return ori_hint

    @cbd.jit
    def _kv_byte_offset(
        self, col, local, idx_tab, idx_row, blk_table, pa_block_rows, batch
    ):
        if cbd.const_expr(self.nonpa):
            token = _i64(self._index_read, local)
            return (self._kv_begin + token) * cbd.dtypes.int64(KV_ROW_BYTES_ORI)
        elif cbd.const_expr(_addr_vec_mode() != "off"):
            return _i64(self._addr_tab, idx_row, col)
        else:
            token = _i64(idx_tab, idx_row, col)
            page, offset = self.kvcache.pa_blk_off(
                blk_table, token, batch, pa_block_rows
            )
            return page * self._ori_page_stride + offset * KV_ROW_BYTES_ORI

    @cbd.jit
    def gather_batch(
        self,
        raw_half,
        half,
        blk_table,
        pa_block_rows,
        s2_start: int,
        n_real,
        idx_tab=None,
        idx_row=None,
        batch=None,
    ):
        """Gather one half of a KV tile into a raw UB slot.

        Args:
            raw_half: Destination raw KV UB buffer for this half.
            half: Tile half index (0 or 1) selecting the subblock partition.
            blk_table: Page table tensor for PA layout (may be None for dense).
            pa_block_rows: Number of token rows in one PA page.
            s2_start: Global S2 offset of this tile.
            n_real: Number of valid KV rows in this tile.
            idx_tab: Sparse index table in GM.
            idx_row: Row index into idx_tab for the current query.
            batch: Batch index for dense layouts (may be None for PA).

        Returns:
            None. Fills raw_half with gathered KV rows.
        """
        offset, count, _ = self._kv_partition(half, n_real)
        start = s2_start + half * _KV_HALF_ROWS + offset
        local = half * _KV_ROWS_PER_AIV
        row_bytes = KV_ROW_BYTES_ORI
        kv_bytes = self._kv_bytes

        full_chunks = count // _GATHER_ROWS
        for chunk in range(full_chunks):
            addresses = []
            pair_first = []
            pair_second = []
            all_pairs_ok = cbd.dtypes.int32(1)
            for pair in cbd.range_constexpr(_GATHER_ROWS // 2):
                row = chunk * _GATHER_ROWS + pair * 2
                addr0 = self._kv_byte_offset(
                    start + row,
                    local + row,
                    idx_tab,
                    idx_row,
                    blk_table,
                    pa_block_rows,
                    batch,
                )
                addr1 = self._kv_byte_offset(
                    start + row + 1,
                    local + row + 1,
                    idx_tab,
                    idx_row,
                    blk_table,
                    pa_block_rows,
                    batch,
                )
                first, second = min(addr0, addr1), max(addr0, addr1)
                gap = second - first - row_bytes
                addresses.append(addr0)
                addresses.append(addr1)
                pair_first.append(first)
                pair_second.append(second)
                all_pairs_ok = (
                    all_pairs_ok
                    if gap >= 0 and gap <= _DMA_SOURCE_STRIDE_MAX_BYTES
                    else cbd.dtypes.int32(0)
                )
                # Preserve sparse-index order in deterministic mode.
            if all_pairs_ok != 0 and self._batch_consistency == 0:
                for pair in cbd.range_constexpr(_GATHER_ROWS // 2):
                    row = chunk * _GATHER_ROWS + pair * 2
                    first, second = pair_first[pair], pair_second[pair]
                    cbd.mem_copy(
                        raw_half[row : row + 2, 0:row_bytes],
                        (
                            kv_bytes[first : first + row_bytes,].view(1, row_bytes),
                            kv_bytes[second : second + row_bytes,].view(1, row_bytes),
                        ),
                        cbd.copy_options(l2_cache_ctl=self._ori_l2_hint),
                    )
            else:
                for lane in cbd.range_constexpr(_GATHER_ROWS):
                    row = chunk * _GATHER_ROWS + lane
                    addr = addresses[lane]
                    cbd.mem_copy(
                        raw_half[row : row + 1, 0:row_bytes],
                        kv_bytes[addr : addr + row_bytes,].view(1, row_bytes),
                        cbd.copy_options(l2_cache_ctl=self._ori_l2_hint),
                    )
        for row in range(full_chunks * _GATHER_ROWS, count):
            addr = self._kv_byte_offset(
                start + row,
                local + row,
                idx_tab,
                idx_row,
                blk_table,
                pa_block_rows,
                batch,
            )
            cbd.mem_copy(
                raw_half[row : row + 1, 0:row_bytes],
                kv_bytes[addr : addr + row_bytes,].view(1, row_bytes),
                cbd.copy_options(l2_cache_ctl=self._ori_l2_hint),
            )

    @cbd.jit
    def _copy_kv_nz_fragment(self, kv_l1, src, offset, chunk_row, rows, second):
        dst = cbd.from_tensor(
            kv_l1,
            layout=cbd.make_layout((D_QK // _NZ_ROW, _KV_HALF_ROWS * _NZ_ROW)),
            data_format="nd",
        )
        # Emit the same two L1 transfers per fragment on both AIVs. The
        # retained QK/PV channel needs a fixed producer count even on tails.
        fragment_rows = self._v0_rows
        start = offset + chunk_row
        split = max(1, min(fragment_rows - 1, rows))
        tail = start + split
        length = fragment_rows - split
        if rows == 0:
            # Two zero rows outside all active fragments keep both copies live.
            fragments = _KV_ROWS_PER_AIV // fragment_rows
            slot = self.subblock_idx * fragments + chunk_row // fragment_rows
            start = _KV_HALF_ROWS - 2 * (slot + 1)
            tail = start + 1
            length = 1
        elif self.subblock_idx == 0 and rows < fragment_rows:
            # Leave the next live row to AIV1. Only padding moves to the end.
            chunks = (second + fragment_rows - 1) // fragment_rows
            tail = chunk_row + chunks * fragment_rows + split
        cbd.mem_copy(
            dst[None, start * _NZ_ROW : (start + split) * _NZ_ROW],
            src[None, 0 : split * _NZ_ROW],
        )
        cbd.mem_copy(
            dst[None, tail * _NZ_ROW : (tail + length) * _NZ_ROW],
            src[None, split * _NZ_ROW : (split + length) * _NZ_ROW],
        )

    @cbd.jit
    def antiquant_copy_batch(
        self, raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1, valid
    ):
        offset, count, second = self._kv_partition(half, valid)
        for chunk in cbd.range_constexpr(_KV_ROWS_PER_AIV // self._v0_rows):
            chunk_row = chunk * self._v0_rows
            rows = max(0, min(self._v0_rows, count - chunk_row))
            v0_out = self._v0_out.next_write()
            rslot_bytes = cbd.tile_slice(
                raw_half, (self._v0_rows, _RAW_KV_ROW_BYTES), (chunk, 0)
            )
            self._antiquant_vf_quant_group128(rslot_bytes, v0_out, rows)
            src = cbd.from_tensor(
                v0_out,
                layout=cbd.make_layout(
                    (D_QK // _NZ_ROW, self._v0_rows * _NZ_ROW),
                    stride=((self._v0_rows + 1) * _NZ_ROW, 1),
                ),
            )
            if half == 0:
                self._copy_kv_nz_fragment(
                    kv_lower_rows_l1, src, offset, chunk_row, rows, second
                )
            else:
                self._copy_kv_nz_fragment(
                    kv_upper_rows_l1, src, offset, chunk_row, rows, second
                )

    @cbd.jit
    def _addr_init_buffers(self):
        self._addr_bt = max(
            _ADDR_TABLE_MIN_ELEMS,
            (self._pa_bt.shape[1] + _ADDR_TABLE_ALIGN - 1)
            // _ADDR_TABLE_ALIGN
            * _ADDR_TABLE_ALIGN,
        )
        input_avail = _ADDR_INPUT_ELEMS - self._addr_bt - _ADDR_INPUT_RESERVE
        output_elems = _ADDR_OUTPUT_ELEMS * (2 if self._addr_narrow else 1)
        max_rows = _ADDR_ROWS_NARROW if self._addr_narrow else _ADDR_ROWS_WIDE
        rows = min(
            max_rows, min(input_avail // self._addr_k, output_elems // self._addr_cols)
        )
        self._addr_rows = max(1, rows)
        window = min(input_avail, output_elems) // TILE_N * TILE_N
        self._addr_width = self._addr_k if rows >= 1 else min(self._addr_k, window)
        self._addr_window_cols = _addr_table_width(self._addr_width)
        aligned_rows = (
            (self._addr_rows * self._addr_width + _ADDR_TABLE_ALIGN - 1)
            // _ADDR_TABLE_ALIGN
            * _ADDR_TABLE_ALIGN
        )
        self._addr_length_offset = self._addr_bt + aligned_rows
        self._addr_input_ring = cbd.RingBuffer(
            cbd.MemLoc.UB,
            cbd.dtypes.int32,
            cbd.make_layout((1, _ADDR_INPUT_ELEMS)),
            depth=_ADDR_DEPTH,
        )
        self._addr_output_ring = cbd.RingBuffer(
            cbd.MemLoc.UB,
            cbd.dtypes.int64,
            cbd.make_layout((1, _ADDR_OUTPUT_ELEMS)),
            depth=_ADDR_DEPTH,
        )

    @cbd.jit
    def _addr_load_group(self, first, batch, row_count, col):
        slot = self._addr_input_ring.next_write()
        root = _addr_input_root(slot)
        table_width = self._pa_bt.shape[1]
        _copy_addr_elements_from_gm(
            _addr_input_view(root, 0, self._addr_bt),
            self._pa_bt,
            batch * table_width,
            table_width,
        )
        if self._addr_width == self._addr_k:
            _copy_addr_elements_from_gm(
                _addr_input_view(
                    root, self._addr_bt, self._addr_rows * self._addr_width
                ),
                self._ori_idx,
                first * self._addr_k,
                row_count * self._addr_k,
            )
        lengths = _addr_input_view(root, self._addr_length_offset, _ADDR_LENGTH_ELEMS)
        for row in range(row_count):
            query = first + row
            width = max(
                0, min(self._addr_width, self._ori_width_for_batch(query, batch) - col)
            )
            lengths[0, row] = cbd.dtypes.int32(width)
            if self._addr_width != self._addr_k and width > 0:
                count = min(self._addr_width, self._addr_k - col)
                _copy_addr_elements_from_gm(
                    _addr_input_view(
                        root, self._addr_bt + row * self._addr_width, self._addr_width
                    ),
                    self._ori_idx,
                    query * self._addr_k + col,
                    count,
                )

    @cbd.jit
    def _addr_store_offsets(
        self, out, offset, page, in_page, stride_low, stride_high, mask, narrow
    ):
        page = reg.vreinterpret(page, cbd.dtypes.uint32)
        row_offset = reg.vmuls(in_page, KV_ROW_BYTES_ORI, mask=mask)
        if cbd.const_expr(narrow):
            low = reg.vadd(reg.vmul(page, stride_low, mask=mask), row_offset, mask=mask)
            reg.vstore(out, offset, low, mask)
        else:
            low, high = reg.vmull(page, stride_low, cbd.dtypes.uint32, mask=mask)
            carry, low = reg.vaddco(low, row_offset, mask=mask)
            unused, high = reg.vaddc(
                high, reg.vmul(page, stride_high, mask=mask), carry, mask=mask
            )
            reg.vstore_interleave(out, offset * 2, low, high)

    @cbd.jit
    def _addr_compute_offsets(self, buffers, geometry):
        """Compute vectorized byte offsets for a group of rows in the address table.

        Args:
            buffers: NamedTuple (sparse_indices, lens, block_table, out) of address input/output UB buffers.
            geometry: NamedTuple of width, columns, page geometry and stride fields.

        Returns:
            None. Writes byte offsets into buffers.out.
        """
        sparse_indices, lens, block_table, out = buffers
        (
            row_count,
            width,
            cols,
            pa_block_rows,
            reciprocal,
            page_stride_low,
            page_stride_high,
            narrow,
        ) = geometry
        mask = reg.full_mask(elem_bits=32)
        lane = reg.varange(0, cbd.dtypes.uint32)
        stride_low = reg.vdups(page_stride_low, cbd.dtypes.uint32)
        stride_high = reg.vdups(page_stride_high, cbd.dtypes.uint32)
        use_page_shift = pa_block_rows == _ADDR_SHIFT_PAGE_ROWS
        for row in cbd.range(
            cbd.dtypes.int32(0),
            cbd.dtypes.int32(row_count),
            cbd.dtypes.int32(1),
            unroll=1,
        ):
            length = reg.vload_broadcast(lens, row)
            active = reg.vgts(length, 0, mask=mask)
            last = reg.vreinterpret(
                reg.vadds(reg.vmaxs(length, 1, mask=mask), -1, mask=mask),
                cbd.dtypes.uint32,
            )
            for chunk in cbd.range(
                cbd.dtypes.int32(0),
                cbd.dtypes.int32((width + TILE_N - 1) // TILE_N * 2),
                cbd.dtypes.int32(1),
                unroll=1,
            ):
                column = reg.vmin(
                    reg.vadds(lane, chunk * 64, mask=mask), last, mask=mask
                )
                source = reg.vadds(column, row * width, mask=mask)
                raw = reg.vgather(sparse_indices, source, mask=active)
                logical = reg.vreinterpret(
                    reg.vmaxs(raw, 0, mask=mask), cbd.dtypes.uint32
                )
                page = logical
                in_page = reg.vdups(0, cbd.dtypes.uint32, mask=mask)
                if use_page_shift:
                    page = reg.vshr(logical, _ADDR_SHIFT_PAGE_BITS, mask=mask)
                    in_page = reg.vbitwise_and(
                        logical,
                        reg.vdups(_ADDR_SHIFT_PAGE_ROWS - 1, cbd.dtypes.uint32),
                        mask=mask,
                    )
                elif pa_block_rows != 1:
                    unused, page = reg.vmull(
                        logical,
                        reg.vdups(reciprocal, cbd.dtypes.uint32),
                        cbd.dtypes.uint32,
                        mask=mask,
                    )
                    product = reg.vmuls(page, pa_block_rows, mask=mask)
                    page = reg.vselect(
                        reg.vsub(page, reg.vdups(1, cbd.dtypes.uint32), mask=mask),
                        page,
                        cond_mask=reg.vgt(product, logical, mask=mask),
                    )
                    in_page = reg.vsub(
                        logical, reg.vmuls(page, pa_block_rows, mask=mask), mask=mask
                    )
                physical = reg.vgather(block_table, page, mask=active)
                self._addr_store_offsets(
                    out,
                    row * cols + chunk * 64,
                    physical,
                    in_page,
                    stride_low,
                    stride_high,
                    mask,
                    narrow,
                )

    @cbd.jit
    def _addr_compute_store_group(self, first, row_count, col):
        slot = self._addr_input_ring.next_read()
        output = self._addr_output_ring.next_write()
        words = cbd.from_tensor(
            output,
            dtype=cbd.dtypes.uint32,
            layout=cbd.make_layout((1, _ADDR_OUTPUT_ELEMS * 2)),
        )
        root = _addr_input_root(slot)
        indices = _addr_input_view(
            root, self._addr_bt, self._addr_rows * self._addr_width
        )
        lengths = _addr_input_view(root, self._addr_length_offset, _ADDR_LENGTH_ELEMS)
        table = _addr_input_view(root, 0, self._addr_bt)
        pa_block_rows = self._pa_block_rows
        reciprocal = (_UINT32_MODULUS + pa_block_rows - 1) // pa_block_rows
        stride_high = cbd.dtypes.uint32(0)
        if cbd.const_expr(not self._addr_narrow):
            stride_high = self._ori_stride_high
        stride = self._ori_page_stride
        buffers = _AddrOffsetBuffers(indices, lengths, table, words)
        geometry = _AddrOffsetGeometry(
            row_count,
            self._addr_width,
            self._addr_window_cols,
            cbd.dtypes.int32(pa_block_rows),
            cbd.dtypes.uint32(reciprocal),
            cbd.dtypes.uint32(stride),
            stride_high,
            self._addr_narrow,
        )
        with cbd.vf(mode="simd"):
            self._addr_compute_offsets(buffers, geometry)
        ready = self._addr_output_ring.next_read()
        dtype = (
            cbd.dtypes.uint32 if cbd.const_expr(self._addr_narrow) else cbd.dtypes.int64
        )
        source = cbd.from_tensor(
            ready,
            dtype=dtype,
            layout=cbd.make_layout((row_count, self._addr_window_cols)),
        )
        if self._addr_width == self._addr_k:
            cbd.mem_copy(
                self._addr_tab[first : first + row_count, 0 : self._addr_cols], source
            )
        else:
            count = min(self._addr_window_cols, self._addr_cols - col)
            cbd.mem_copy(
                self._addr_tab[first : first + row_count, col : col + count],
                source[0:row_count, 0:count],
            )

    @cbd.jit
    def _addr_precompute(self, row_count):
        """Fill the GM byte-offset table for this AIV's query interval."""
        # AIVs in a head-group pair own disjoint query intervals in the shared table.
        subblock_dim = cbd.get_subblock_dim()
        worker = cbd.dtypes.int64(
            self._head_group_idx * subblock_dim + self.subblock_idx
        )
        workers = subblock_dim * self.head_group_count
        rows_per_worker, extra_workers = row_count // workers, row_count % workers
        current = rows_per_worker * worker + min(worker, extra_workers)
        end = (
            current
            + rows_per_worker
            + (cbd.dtypes.int64(1) if worker < extra_workers else cbd.dtypes.int64(0))
        )
        if current < end:
            batch = self._batch_of(self._m_idx(current))
            bound = self._bound_after(batch, cbd.dtypes.int64(self._b_rt))
            while current < end:
                first = self._m_idx(current)
                while first >= bound:
                    batch = batch + 1
                    bound = self._bound_after(batch, cbd.dtypes.int64(self._b_rt))
                group_rows = min(self._addr_rows, min(end - current, bound - first))
                col = cbd.dtypes.int64(0)
                while col < self._addr_k:
                    self._addr_load_group(first, batch, group_rows, col)
                    self._addr_compute_store_group(first, group_rows, col)
                    col = col + self._addr_width
                current = current + group_rows
        if cbd.const_expr(self.head_group_count == 2):
            cbd.vec_pipe_barrier(cbd.PIPE.ALL)
        else:
            vec_to_cube = cbd.BlockSync("block_vec_to_cube", flag_id=self._addr_bar_sid)
            vec_to_cube.arrive(cbd.PIPE.MTE3)
            cube_to_vec = cbd.BlockSync(
                "block_cube_to_vec", flag_id=self._addr_bar_flag
            )
            cube_to_vec.wait(cbd.PIPE.S)

    @cbd.jit
    def gather_quantized(self, m_seq: int, n, half, actual_n):
        # 每次选择一个32-token原始KV槽，保持原有生产游标。
        raw_half = self.ch_batch_bytes.next_write()
        m_idx = self._m_idx(m_seq)
        # Only scalar addressing needs a per-tile batch lookup.
        batch = None
        if cbd.const_expr(_addr_vec_mode() == "off"):
            batch = self._batch_of(m_idx)

        self.gather_batch(
            raw_half,
            half,
            self._pa_bt,
            self._pa_block_rows,
            n * self.tile_n,
            actual_n,
            idx_tab=self._ori_idx,
            idx_row=m_idx,
            batch=batch,
        )

    @cbd.jit
    def stage_antiquant(self, half, kv_lower_rows_l1, kv_upper_rows_l1, valid):
        # 每半块消费一次原始KV槽，保持原有流水顺序。
        raw_half = self.ch_batch_bytes.next_read()
        self.antiquant_copy_batch(
            raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1, valid
        )

    @cbd.jit
    def softmax_first_tile(self, job, tick, scale, all_valid, score, p_out, actual_n):
        # Keep the sinks Tensor as a shape carrier; bit 2 distinguishes None.
        if self._no_sink != 0:
            self.vector.softmax_rest_full(
                job, tick, scale, True, all_valid, score, p_out, actual_n, False
            )
        else:
            self.vector.softmax_rest_full(
                job, tick, scale, True, all_valid, score, p_out, actual_n, True
            )

    @cbd.jit
    def stage_softmax(
        self,
        tick: int,
        is_first: int,
        job: int,
        is_last: int,
        score,
        p_l1_write,
        actual_n,
    ):
        """Run softmax for one KV tile and publish the probability tile."""
        if actual_n == self.tile_n:
            if is_first == 1:
                self.softmax_first_tile(
                    job,
                    tick,
                    self._scale,
                    True,
                    score,
                    self.p_out,
                    actual_n,
                )
            else:
                self.vector.softmax_rest_full(
                    job,
                    tick,
                    self._scale,
                    False,
                    True,
                    score,
                    self.p_out,
                    actual_n,
                    True,
                )
        else:
            if is_first == 1:
                self.softmax_first_tile(
                    job,
                    tick,
                    self._scale,
                    False,
                    score,
                    self.p_out,
                    actual_n,
                )
            else:
                self.vector.softmax_rest_full(
                    job,
                    tick,
                    self._scale,
                    False,
                    False,
                    score,
                    self.p_out,
                    actual_n,
                    True,
                )
                # Head rows are contiguous within each 16-column NZ group. Copy the
                # complete live span once per P half instead of one DMA per head.
        if self.valid_vec_heads == 0:
            with cbd.vf(mode="simd"):
                mk, _ = reg.update_mask(128, elem_bits=16)
                reg.vstore(self.p_out, 0, reg.vdups(0.0, _q_storage_dtype()), mk)
        copy_heads = max(1, self.valid_vec_heads)
        for p_half in cbd.range_constexpr(2):
            src = cbd.from_tensor(
                self.p_out,
                layout=cbd.make_layout(
                    (4, copy_heads * 16),
                    stride=((self.tile_vec_m + 1) * 16, 1),
                ),
                offset=p_half * 4 * (self.tile_vec_m + 1) * 16 * 2,
                data_format="nd",
            )
            dst = cbd.from_tensor(
                p_l1_write[p_half],
                layout=cbd.make_layout(
                    (4, copy_heads * 16),
                    stride=(((self.tile_cube_m + 15) // 16) * 256, 1),
                ),
                offset=self.subblock_idx * self.vec_heads * 16 * 2,
                data_format="nd",
            )
            cbd.mem_copy(dst, src)
        if is_last == 1:
            self.vector.finalize_softmax_state(job, self._scale)

    @cbd.jit
    def next_p(self, write):
        return (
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

    @cbd.jit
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

    @cbd.jit
    def next_result(self, write):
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
        return (
            cbd.tile_slice(lo, (self.tile_vec_m, 256), (0, 0)),
            cbd.tile_slice(lo, (self.tile_vec_m, 256), (1, 0)),
            cbd.tile_slice(hi, (self.tile_vec_m, 256), (0, 0)),
            cbd.tile_slice(hi, (self.tile_vec_m, 256), (1, 0)),
        )

    @cbd.jit
    def matmul_qk(self, kv_lower_rows_l1, kv_upper_rows_l1, valid_kv_rows):
        self.matmul.bmm1_fanout_q(kv_lower_rows_l1, kv_upper_rows_l1, valid_kv_rows)
        self.matmul.store_s(self.qk_ub.next_write(), valid_kv_rows)

    @cbd.jit
    def cube_pv(self, kv_lower_rows_l1, kv_upper_rows_l1, is_first: int, valid_kv_rows):
        self.matmul.compute_pv_fanout(
            self.next_p(False),
            self.next_result(True),
            kv_lower_rows_l1,
            kv_upper_rows_l1,
            is_first,
            valid_kv_rows,
        )

    @cbd.jit
    def query_tile_range(self, m_seq, row_count):
        # Simple partitioning always executes complete query rows.
        return cbd.dtypes.int64(0), self._n_end_rt(self._m_idx(m_seq))

    @cbd.jit
    def next_query(self, m_seq, row_count):
        stop = row_count
        while m_seq < stop:
            begin, end = self.query_tile_range(m_seq, row_count)
            stop = m_seq if end > begin else stop
            m_seq = m_seq if end > begin else m_seq + 1
        return m_seq

    @cbd.jit
    def query_view(self, m_seq):
        start = self._m_idx(m_seq) * self.total_heads
        return self._q[start : start + self.total_heads, 0:D_QK]

    @cbd.jit
    def _tail_rows(self, m_seq, n):
        return min(
            self.tile_n, self._ori_valid_width(self._m_idx(m_seq)) - n * self.tile_n
        )

    @cbd.jit
    def pipeline_cube(self, row_count):
        """Run the Cube-side QK/PV pipeline for the assigned query rows."""
        m_seq = self.next_query(cbd.dtypes.int64(0), row_count)
        if m_seq < row_count:
            begin, end = self.query_tile_range(m_seq, row_count)
            self.matmul.load_q(self.query_view(m_seq))
            kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
            self.matmul_qk(
                kv_lower_rows_l1, kv_upper_rows_l1, self._tail_rows(m_seq, begin)
            )
            active_rows = cbd.dtypes.int64(0)
            if cbd.const_expr(_addr_vec_mode() != "off"):
                active_rows = self._addr_active_queries
                if active_rows < 0:
                    active_rows = cbd.dtypes.int64(0)
                    for row in range(row_count):
                        row_begin, row_end = self.query_tile_range(row, row_count)
                        active_rows += 1 if row_end > row_begin else 0
            else:
                for row in range(row_count):
                    row_begin, row_end = self.query_tile_range(row, row_count)
                    active_rows += 1 if row_end > row_begin else 0
            for _ in range(active_rows):
                next_m = self.next_query(m_seq + 1, row_count)
                for n in range(begin, end - 1):
                    previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                    )
                    kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
                    self.matmul_qk(
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                        self._tail_rows(m_seq, n + 1),
                    )
                    self.cube_pv(
                        previous_kv_lower_rows_l1,
                        previous_kv_upper_rows_l1,
                        1 if n == begin else 0,
                        self._tail_rows(m_seq, n),
                    )
                previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                    kv_lower_rows_l1,
                    kv_upper_rows_l1,
                )
                if next_m < row_count:
                    self.matmul.load_q(self.query_view(next_m))
                    kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
                    self.matmul_qk(
                        kv_lower_rows_l1, kv_upper_rows_l1, self._tail_rows(next_m, 0)
                    )
                self.cube_pv(
                    previous_kv_lower_rows_l1,
                    previous_kv_upper_rows_l1,
                    1 if end - begin == 1 else 0,
                    self._tail_rows(m_seq, end - 1),
                )
                m_seq = next_m
                if m_seq < row_count:
                    begin, end = self.query_tile_range(m_seq, row_count)

    @cbd.jit
    def run_nonpa_pipeline_step(
        self, delay, tick, draining, kv_lower_rows_l1, kv_upper_rows_l1
    ):
        prefetch = delay.tap(0)
        antiquant = delay.tap(1)
        softmax = delay.tap(3)
        update = delay.tap(4)
        score = self.qk_ub.next_read()
        results = self.next_result(False)
        if tick >= 1 and antiquant.n >= 0:
            # Keep the read slot and both halves in the same conditional region.
            self._index_read = self.index_ring.next_read()
            self._kv_begin = antiquant.kv_begin
            self.gather_quantized(antiquant.m, antiquant.n, 0, antiquant.valid)
            self.stage_antiquant(0, kv_lower_rows_l1, kv_upper_rows_l1, antiquant.valid)
            self.gather_quantized(antiquant.m, antiquant.n, 1, antiquant.valid)
            self.stage_antiquant(1, kv_lower_rows_l1, kv_upper_rows_l1, antiquant.valid)
            kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(True)
        if tick >= 3 and softmax.n >= 0:
            p_l1_write = self.next_p(True)
            self.stage_softmax(
                softmax.t,
                softmax.first,
                softmax.sum_slot,
                softmax.last,
                score,
                p_l1_write,
                softmax.valid,
            )
        if tick >= 4 and update.n >= 0:
            self.vector.bind_result(results)
            if update.first == 1:
                for half in cbd.range_constexpr(2):
                    with cbd.vf(mode="simd"):
                        mask, _ = reg.update_mask(1, elem_bits=32)
                        value = reg.vload(results[half * 2], 0)
                        reg.vstore(results[half * 2], 0, value, mask)
            for half in cbd.range_constexpr(2):
                self.stage_update(
                    update.t, update.m, update.last, update.first, update.sum_slot, half
                )
        if not draining and prefetch.n >= 0:
            self.prefetch_sparse_indices(prefetch.m, prefetch.n, prefetch.valid)
        delay.advance()
        return kv_lower_rows_l1, kv_upper_rows_l1

    @cbd.jit
    def run_vector_pipeline_step(
        self, delay, tick, draining, kv_lower_rows_l1, kv_upper_rows_l1
    ):
        if cbd.const_expr(self.nonpa):
            return self.run_nonpa_pipeline_step(
                delay, tick, draining, kv_lower_rows_l1, kv_upper_rows_l1
            )
            # N96 gathers t while consuming t-1; math taps remain 1/3/4.
            # The lower read frees one of three raw slots before the upper prefetch.
        prefetch = delay.tap(0)
        score = self.qk_ub.next_read()
        results = self.next_result(False)
        antiquant = delay.tap(1)
        softmax = delay.tap(3)
        update = delay.tap(4)
        if tick >= 1 and antiquant.n >= 0:
            if cbd.const_expr(not self._prefetch_gather_first):
                self.gather_quantized(antiquant.m, antiquant.n, 0, antiquant.valid)
            self.stage_antiquant(0, kv_lower_rows_l1, kv_upper_rows_l1, antiquant.valid)
        if cbd.const_expr(self._prefetch_gather_first):
            if not draining and prefetch.n >= 0:
                self.gather_quantized(prefetch.m, prefetch.n, 0, prefetch.valid)
        if tick >= 3 and softmax.n >= 0:
            p_l1_write = self.next_p(True)
            self.stage_softmax(
                softmax.t,
                softmax.first,
                softmax.sum_slot,
                softmax.last,
                score,
                p_l1_write,
                softmax.valid,
            )
        if cbd.const_expr(self._prefetch_gather_first):
            if not draining and prefetch.n >= 0:
                self.gather_quantized(prefetch.m, prefetch.n, 1, prefetch.valid)
        if tick >= 1 and antiquant.n >= 0:
            if cbd.const_expr(not self._prefetch_gather_first):
                self.gather_quantized(antiquant.m, antiquant.n, 1, antiquant.valid)
            self.stage_antiquant(1, kv_lower_rows_l1, kv_upper_rows_l1, antiquant.valid)
            kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(True)
        if tick >= 4 and update.n >= 0:
            self.vector.bind_result(results)
            if update.first == 1:
                for half in cbd.range_constexpr(2):
                    with cbd.vf(mode="simd"):
                        mask, _ = reg.update_mask(1, elem_bits=32)
                        value = reg.vload(results[half * 2], 0)
                        reg.vstore(results[half * 2], 0, value, mask)
            for half in cbd.range_constexpr(2):
                self.stage_update(
                    update.t, update.m, update.last, update.first, update.sum_slot, half
                )
        delay.advance()
        return kv_lower_rows_l1, kv_upper_rows_l1

    @cbd.jit
    def pipeline_vector(self, row_count):
        """Run the Vector-side gather/softmax/update pipeline."""
        delay = SlotMajorDelayLineGroup()
        tick = cbd.dtypes.int64(0)
        job = cbd.dtypes.int64(0)
        kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(True)
        for m_seq in range(row_count):
            m_idx = self._m_idx(m_seq)
            kv_begin = cbd.dtypes.int64(0)
            if cbd.const_expr(self.nonpa):
                # Compute the query's sparse length once on the Vector side.
                batch = self._batch_of(m_idx)
                ori_length = self._ori_width_for_batch(m_idx, batch)
                begin = cbd.dtypes.int64(0)
                end = (ori_length + self.tile_n - 1) // self.tile_n
                kv_begin, kv_length = self.resolve_kv_span(batch)
            else:
                begin, end = self.query_tile_range(m_seq, row_count)
                ori_length = self._ori_valid_width(m_idx)
            for n in range(begin, end):
                valid = min(self.tile_n, ori_length - n * self.tile_n)
                delay.push(
                    m=m_seq,
                    n=n,
                    t=tick,
                    last=1 if n == end - 1 else 0,
                    first=1 if n == begin else 0,
                    sum_slot=job % 2,
                    valid=valid,
                    kv_begin=kv_begin,
                )
                kv_lower_rows_l1, kv_upper_rows_l1 = self.run_vector_pipeline_step(
                    delay, tick, False, kv_lower_rows_l1, kv_upper_rows_l1
                )
                tick = tick + 1
            job = job + (1 if end > begin else 0)
        for _ in range(4):
            delay.push(
                m=0, n=-1, t=tick, last=0, first=0, sum_slot=0, valid=0, kv_begin=0
            )
            kv_lower_rows_l1, kv_upper_rows_l1 = self.run_vector_pipeline_step(
                delay, tick, True, kv_lower_rows_l1, kv_upper_rows_l1
            )
            tick = tick + 1

    @cbd.jit
    def stage_update(
        self, tick: int, m_seq: int, is_last: int, is_first: int, sum_slot: int, half
    ):
        # At the final tile, normalize O and write the complete query output.
        # Empty rows bypass the pipeline and are finalized after draining.
        exp_idx = tick % 2
        sum_idx = sum_slot

        m_idx = self._m_idx(m_seq)  # noqa: F841 - preserve validated DSL binding
        if is_last == 1:
            if is_first == 1:
                self.vector.update_o(half, True, True, exp_idx, sum_idx, True)
            else:
                self.vector.update_o(half, False, True, exp_idx, sum_idx, True)
            start = self._m_idx(m_seq) * self.total_heads + self.vec_head_start
            self.vector.finalize_general(
                self._out,
                start,
                half,
                sum_idx,
                self._lse,
                self._return_stats,
            )

        else:
            if is_first == 1:
                pass
            else:
                self.vector.update_o(half, False, False, exp_idx, sum_idx, False)


def _batch_consistency_enabled():
    """Enable batch consistency at torch_npu deterministic level 3.

    This selects per-row sparse KV copies instead of paired-row DMA.
    """
    if torch_npu is None:
        return False
    try:
        return int(torch_npu.npu._get_deterministic_level()) == 3
    except AttributeError:
        return False


def _validate_common_query(query, layout_query):
    if not isinstance(query, torch.Tensor):
        raise TypeError("Invalid input: query must be a torch.Tensor")
    if query.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Invalid input: query must have BF16 or FP16 dtype")
    if not query.is_contiguous():
        raise ValueError("Invalid input: query must be contiguous")
    rank = 4 if layout_query == "BSND" else 3
    if (
        query.ndim != rank
        or not 1 <= query.shape[-2] <= _MAX_QUERY_HEADS
        or query.shape[-1] != D_QK
    ):
        raise ValueError(
            f"Invalid input: query must be [B,S1,N1,{D_QK}] BSND or "
            f"[T,N1,{D_QK}] TND, N1 in 1..{_MAX_QUERY_HEADS}"
        )
    if query.numel() == 0:
        raise ValueError("Invalid input: query must be nonempty")
    heads = int(query.shape[-2])
    q_s1 = int(query.shape[1]) if layout_query == "BSND" else 0
    rows = int(query.shape[0]) * q_s1 if layout_query == "BSND" else int(query.shape[0])
    return rank, heads, query.device, q_s1, rows


def _validate_common_kv(
    key, value, rank, *, same_strides=False, require_contiguous=False
):
    if not isinstance(key, torch.Tensor):
        raise TypeError("Invalid input: key must be a torch.Tensor")
    if key.dtype not in (torch.float8_e4m3fn, torch.int8):
        raise ValueError("Invalid input: key must be a typed FP8 E4M3FN or INT8 Tensor")
    if key.ndim != rank or tuple(key.shape[-2:]) != (N2, KV_ROW_BYTES_ORI):
        raise ValueError("Invalid input: invalid KV shape")
    for size in key.shape:
        if type(size) is not int or size <= 0:
            raise ValueError("Invalid input: invalid KV shape")
    if not isinstance(value, torch.Tensor):
        raise TypeError("Invalid input: value must be a torch.Tensor")
    if value.dtype != key.dtype or value.shape != key.shape:
        raise ValueError("Invalid input: MLA key/value dtype and shape must match")
    if same_strides and value.stride() != key.stride():
        raise ValueError(
            "Invalid input: MLA value must have the same dtype, shape and strides as key"
        )
    if require_contiguous and (not key.is_contiguous() or not value.is_contiguous()):
        raise ValueError("Invalid input: non-PA KV must be contiguous")


def _validate_sparse_indices(sparse_indices, query, rank):
    if not isinstance(sparse_indices, torch.Tensor):
        raise TypeError("Invalid input: sparse_indices must be a torch.Tensor")
    if sparse_indices.dtype != torch.int32:
        raise ValueError("Invalid input: sparse_indices must be an int32 Tensor")
    if not sparse_indices.is_contiguous():
        raise ValueError("Invalid input: sparse_indices must be contiguous")
    if sparse_indices.ndim != rank or tuple(sparse_indices.shape[:-1]) != tuple(
        query.shape[:-2]
    ) + (N2,):
        raise ValueError(
            "Invalid input: sparse_indices must be [B,S1,1,K] BSND or [T,1,K] TND"
        )
    if type(sparse_indices.shape[-1]) is not int or sparse_indices.shape[-1] <= 0:
        raise ValueError(
            "Invalid input: sparse_indices last dimension must be positive"
        )


def _validate_seq_lengths(lengths, batch, device, name):
    if lengths is None:
        return
    if not isinstance(lengths, torch.Tensor):
        raise TypeError(f"Invalid input: {name} must be a Tensor or None")
    if not lengths.is_contiguous():
        raise ValueError(f"Invalid input: {name} must be contiguous")
    if (
        lengths.dtype != torch.int32
        or tuple(lengths.shape) != (batch,)
        or lengths.device != device
    ):
        raise ValueError(f"Invalid input: {name} must be int32[B] on the query device")


def _validate_sinks(sinks, heads, device):
    if sinks is None:
        return
    if not isinstance(sinks, torch.Tensor):
        raise TypeError("Invalid input: sinks must be a torch.Tensor")
    if not sinks.is_contiguous():
        raise ValueError("Invalid input: sinks must be contiguous")
    if (
        sinks.dtype != torch.float32
        or tuple(sinks.shape) != (heads,)
        or sinks.device != device
    ):
        raise ValueError("Invalid input: sinks must be FP32[N1] on the query device")


def qsfa_v2_route_options_supported(
    sparse_mode,
    key_quant_mode,
    value_quant_mode,
    sparse_block_size,
    attention_mode,
    quant_scale_repo_mode,
    tile_size,
    rope_head_dim,
):
    """Return whether host options match this DSL variant's fixed contract."""
    return (
        sparse_mode in _QSFA_REQUIRED_SPARSE_MODES
        and key_quant_mode == 2
        and value_quant_mode == 2
        and (
            sparse_block_size,
            attention_mode,
            quant_scale_repo_mode,
            tile_size,
            rope_head_dim,
        )
        == _QSFA_REQUIRED_OPTIONS
    )


def _validate_common_options(options):
    (
        key_quant_mode,
        value_quant_mode,
        sparse_block_size,
        sparse_mode,
        pre_tokens,
        next_tokens,
        attention_mode,
        quant_scale_repo_mode,
        tile_size,
        rope_head_dim,
        return_softmax_lse,
        scale_value,
        key_dequant_scale,
        value_dequant_scale,
        key_dtype,
        value_dtype,
    ) = options
    for name, parameter in (
        ("key_quant_mode", key_quant_mode),
        ("value_quant_mode", value_quant_mode),
        ("sparse_block_size", sparse_block_size),
        ("sparse_mode", sparse_mode),
        ("pre_tokens", pre_tokens),
        ("next_tokens", next_tokens),
        ("attention_mode", attention_mode),
        ("quant_scale_repo_mode", quant_scale_repo_mode),
        ("tile_size", tile_size),
        ("rope_head_dim", rope_head_dim),
    ):
        if not isinstance(parameter, int) or isinstance(parameter, bool):
            raise TypeError(f"Invalid input: {name} must be int")
    if not isinstance(return_softmax_lse, bool):
        raise TypeError("Invalid input: return_softmax_lse must be bool")
    if pre_tokens != _QSFA_INT64_MAX or next_tokens != _QSFA_INT64_MAX:
        raise ValueError(
            "Invalid input: pre_tokens and next_tokens must equal INT64_MAX"
        )
    if (
        sparse_mode not in _QSFA_REQUIRED_SPARSE_MODES
        or (
            sparse_block_size,
            attention_mode,
            quant_scale_repo_mode,
            tile_size,
            rope_head_dim,
        )
        != _QSFA_REQUIRED_OPTIONS
    ):
        raise ValueError(
            f"Invalid input: requires sparse_mode=0/3, {_QSFA_REQUIRED_OPTIONS_TEXT}"
        )
    if key_quant_mode != 2 or value_quant_mode != 2:
        raise ValueError("Invalid input: QSFA inline group128 quant mode must be 2")
    if not isinstance(scale_value, (int, float)) or isinstance(scale_value, bool):
        raise TypeError("Invalid input: scale_value must be float")
    if not math.isfinite(float(scale_value)) or float(scale_value) < 0:
        raise ValueError("Invalid input: scale_value must be finite and nonnegative")
    if key_dequant_scale is not None or value_dequant_scale is not None:
        raise ValueError("Invalid input: scales must be inline FP32 group128")
    _validate_qsfa_dtype_overrides(key_dtype, value_dtype)


def _validate_pa_side(kv, block_table, *, name, row_bytes):
    if not isinstance(kv, torch.Tensor) or not isinstance(block_table, torch.Tensor):
        raise TypeError(f"Invalid input: {name} and block_table must be torch.Tensor")
    kv_meta_ok = kv.dtype == torch.uint8 and kv.dim() == _TENSOR_RANK_4D
    if kv_meta_ok:
        kv_meta_ok = int(kv.shape[2]) == N2 and int(kv.shape[-1]) == row_bytes
    if not kv_meta_ok:
        side = "FP8/INT8"
        raise ValueError(
            f"Invalid input: {name} must be a uint8 [blocknum, blocksize, 1, {row_bytes}] "
            f"tensor ({side} byte view); got shape {tuple(kv.shape)}, "
            f"dtype {kv.dtype}"
        )
    if int(kv.shape[0]) <= 0 or int(kv.shape[1]) <= 0:
        raise ValueError(f"Invalid input: {name} must be non-empty")
    bt_meta_ok = (
        block_table.dtype == torch.int32 and block_table.dim() == _TENSOR_RANK_2D
    )
    if bt_meta_ok:
        bt_meta_ok = int(block_table.shape[0]) > 0 and int(block_table.shape[1]) > 0
    if not bt_meta_ok:
        raise ValueError(
            "Invalid input: block_table must be a non-empty int32 "
            "[batch, num_blocks] tensor"
        )
    pa_block_rows = int(kv.shape[1])
    strides = tuple(kv.stride())
    page_stride = int(
        kv.stride(0)
    )  # The uint8 page stride is measured in bytes, independently of page length.
    if strides[1:] != (N2 * row_bytes, row_bytes, 1):
        raise ValueError(
            f"Invalid input: {name} only supports axis-0 non-contiguity; "
            f"page dimensions must be contiguous, got strides {strides}"
        )
    if page_stride < pa_block_rows * N2 * row_bytes:
        raise ValueError(
            f"Invalid input: {name} page stride must be at least "
            f"{pa_block_rows * N2 * row_bytes} bytes "
            "(positive, non-overlapping pages)"
        )
    if (
        pa_block_rows < _PA_BLOCK_ALIGN
        or pa_block_rows > _MAX_PA_BLOCK_SIZE
        or pa_block_rows % _PA_BLOCK_ALIGN != 0
    ):
        raise ValueError(
            f"Invalid input: PA block size must be a multiple of {_PA_BLOCK_ALIGN} in "
            f"[{_PA_BLOCK_ALIGN}, {_MAX_PA_BLOCK_SIZE}], got {pa_block_rows}"
        )


def _validate_lengths(x, *, name, rows):
    if x is None:
        return
    if not isinstance(x, torch.Tensor) or x.dtype != torch.int32:
        raise ValueError(f"Invalid input: {name} must be an int32 torch.Tensor")
    if not x.is_contiguous():
        raise ValueError(f"Invalid input: {name} must be contiguous")
    if x.dim() != _TENSOR_RANK_2D or int(x.shape[0]) != rows or int(x.shape[1]) != N2:
        raise ValueError(f"Invalid input: {name} must be int32 with shape [T1, 1]")


def _construct_workspace(device_tensor, addr_bytes=0):
    # Preserve the launch-grid encoding in the per-Cube workspace allocation.
    blocks = _get_cube_core_num(device_tensor.device)
    if not 0 < blocks <= AIC_CORE_MAX_NUM:
        raise ValueError(
            f"Invalid input: core count must be in 1..{AIC_CORE_MAX_NUM}, got {blocks}"
        )
    ws_bytes = blocks * _LAUNCH_BYTES_PER_CORE
    # Allocation only: avoid a zeros device op during ACLGraph capture.
    # Append the prepass row-index table to the same device allocation.
    # The kernel writes and reads the table without host staging or H2D copies.
    return torch.empty(
        ws_bytes + addr_bytes, dtype=torch.uint8, device=device_tensor.device
    )


def _head_capacity(heads):
    if not 1 <= heads <= _MAX_QUERY_HEADS:
        raise ValueError(
            f"Invalid input: QSFA requires 1..{_MAX_QUERY_HEADS} Q heads, got {heads}"
        )
    return _HEAD_CAPACITIES[0] if heads <= _HEAD_CAPACITIES[0] else _HEAD_CAPACITIES[1]


def _head_extent(capacity):
    return cbd.Dim(
        "N1_RUNTIME",
        min=1 if capacity == _HEAD_CAPACITIES[0] else _HEAD_CAPACITIES[0] + 1,
        max=capacity,
    )


def _kernel_head_tile(total_heads):
    heads = (
        total_heads + _kernel_head_group_count(total_heads) - 1
    ) // _kernel_head_group_count(total_heads)
    return heads


def _kernel_head_group_count(total_heads):
    return 2 if total_heads > _HEAD_CAPACITIES[0] else 1


@cbd.host
@_surface_signature(_QSFA_RUN_PARAMETERS)
def _run_qsfa(*args):
    """Launch the device kernel from a host entry using the original input axes."""
    (
        q_gm,
        ori_kv_gm,
        ori_idx_gm,
        ori_bt_gm,
        ori_len_gm,
        out_gm,
        sinks_gm,
        cu_seqlens_q,
        actual_kv_gm,
        workspace_gm,
        lse_gm,
        softmax_scale,
        batch_consistency,
        sparse_mode,
        q_s1,
        q_actual_provided,
        dynamic_flags,
        addr_ws_gm,
        ori_stride_high,
    ) = args
    # Keep the original input axes in the host ABI; the kernel normalizes
    # layouts internally so the host never merges or splits tensor axes.
    op = _PROFILED_QSFA_KERNEL(
        tile_cube_m=_kernel_head_tile(_HEAD_CAPACITY_OVERRIDE),
        tile_vec_m=(_kernel_head_tile(_HEAD_CAPACITY_OVERRIDE) + 1) // 2,
        tile_n=TILE_N,
        head_group_count=_kernel_head_group_count(_HEAD_CAPACITY_OVERRIDE),
        total_heads=_HEAD_CAPACITY_OVERRIDE,
    )
    # Preserve the per-Cube workspace unit used to recover the dynamic launch grid.
    blocks = workspace_gm.shape[0] // _LAUNCH_BYTES_PER_CORE
    op[blocks](
        out_gm,
        q_gm,
        sinks_gm,
        ori_kv_gm,
        ori_bt_gm,
        workspace_gm,
        ori_idx_gm,
        cu_seqlens_q,
        lse_gm,
        ori_len_gm,
        actual_kv_gm,
        softmax_scale,
        batch_consistency,
        sparse_mode,
        q_s1,
        q_actual_provided,
        dynamic_flags,
        addr_ws_gm,
        ori_stride_high,
    )


def _clear_caches():
    """Close cached executables."""
    with _COMPILED_KERNEL_LOCK:
        for handle in _COMPILED_HANDLES:
            handle.close()
        _COMPILED_HANDLES.clear()
        _get_compiled_variant_by_capacity.cache_clear()
        _get_nonpa_variant_by_capacity.cache_clear()
        _compile_qsfa.cache_clear()
        _compile_nonpa.cache_clear()


def _select_addr_mode(kv, block_table):
    """Select byte-offset width using physical extent; paging can have gaps."""
    pages, pa_block_rows, _, _ = kv.shape
    table_width = block_table.shape[1]
    table_elems = _addr_table_elems(table_width)
    span = (pages - 1) * kv.stride(0) + pa_block_rows * KV_ROW_BYTES_ORI
    if (
        table_elems + _ADDR_INPUT_RESERVE + TILE_N > _ADDR_INPUT_ELEMS
        or span >= 1 << 63
    ):
        return "off"
    if span > 1 << 32:
        return "vec64"
    return "vec32"


@cache
def _get_compiled_variant_by_capacity(
    has_ori_length,
    addr_mode,
    capacity,
    q_dtype,
    kv_dtype,
    q_layout,
):
    key = (has_ori_length, addr_mode, capacity, q_dtype, kv_dtype, q_layout)
    with _COMPILED_KERNEL_LOCK:
        global \
            _ADDR_VEC_OVERRIDE, \
            _Q_DTYPE_OVERRIDE, \
            _KV_DTYPE_OVERRIDE, \
            _Q_LAYOUT_OVERRIDE
        previous_mode = _ADDR_VEC_OVERRIDE
        previous_q_dtype = _Q_DTYPE_OVERRIDE
        previous_kv_dtype = _KV_DTYPE_OVERRIDE
        previous_q_layout = _Q_LAYOUT_OVERRIDE
        _ADDR_VEC_OVERRIDE = addr_mode
        _Q_DTYPE_OVERRIDE = q_dtype
        _KV_DTYPE_OVERRIDE = kv_dtype
        _Q_LAYOUT_OVERRIDE = q_layout
        try:
            # CANNBotDSL resolves packaged resources through its compile hook.
            # The same signature is observed during collection and runtime.
            return _track_compiled(_compile_qsfa(*key))
        finally:
            _ADDR_VEC_OVERRIDE = previous_mode
            _Q_DTYPE_OVERRIDE = previous_q_dtype
            _KV_DTYPE_OVERRIDE = previous_kv_dtype
            _Q_LAYOUT_OVERRIDE = previous_q_layout


def _get_compiled_variant(
    has_ori_length,
    addr_mode,
    num_heads_q=64,
    q_dtype="bfloat16",
    kv_dtype="fp8",
    q_layout="TND",
):
    """Share dynamic compilation, caching and address-mode lifetime."""
    if addr_mode not in _ADDR_VEC_MODES:
        raise ValueError(f"Unsupported address mode: {addr_mode}")
    if q_dtype not in _Q_DTYPES:
        raise ValueError(f"Unsupported Q dtype: {q_dtype}")
    if kv_dtype not in _KV_DTYPES:
        raise ValueError(f"Unsupported KV dtype: {kv_dtype}")
    if q_layout not in _Q_LAYOUTS:
        raise ValueError(f"Unsupported Q layout: {q_layout}")
    capacity = _head_capacity(num_heads_q)
    return _get_compiled_variant_by_capacity(
        has_ori_length, addr_mode, capacity, q_dtype, kv_dtype, q_layout
    )


def _qsfa_profile(has_ori_length, addr_mode):
    # Keep each role in kernel parameter order. None arguments have no shape.
    inputs = (
        "q_gm",
        "sinks_gm",
        "pa_phys_gm",
        "pa_bt_gm",
        "ws_gm",
        "ori_idx_gm",
        "cu_seqlens_q",
        *(("ori_topk_length",) if has_ori_length else ()),
        "actual_kv_gm",
    )
    return cbd.ProfileSpec(
        name="kv_quant_sparse_flash_attention",
        inputs=inputs,
        outputs=("out_gm", "softmax_lse"),
        inouts=("addr_ws_gm",) if addr_mode != "off" else (),
    )


@cache
def _compile_qsfa(
    has_ori_length,
    addr_mode,
    head_capacity=64,
    q_dtype="bfloat16",
    kv_dtype="fp8",
    q_layout="TND",
):
    """Compile one capacity family; actual N1 is a runtime dimension."""
    num_heads_q = _head_extent(head_capacity)
    rows = cbd.Dim("T1", min=1)
    batch = cbd.Dim("B", min=1)
    q_s1_dim = cbd.Dim("Q_S1", min=1)
    pa_block_rows = cbd.Dim("ORI_BS", min=1, max=_MAX_PA_BLOCK_SIZE)
    ori_table_width = cbd.Dim("ORI_BT", min=1)
    ori_slots = cbd.Dim("K1", min=1)
    # Static KV/addr configurations share the byte-view ABI. Carry their
    # identity in the symbolic extent name so OpKit emits distinct symbols.
    ori_pages = cbd.Dim(f"ORI_PAGES_{kv_dtype}_{addr_mode}", min=1)
    ori_stride = cbd.Dim("ORI_STRIDE", min=1)
    # Divisibility lets the kernel recover its runtime launch grid.
    workspace_bytes = cbd.Dim(
        "WORKSPACE_BYTES",
        min=_LAUNCH_BYTES_PER_CORE,
        multiple_of=_LAUNCH_BYTES_PER_CORE,
    )
    i32 = cbd.dtypes.int32
    if q_layout == "BSND":
        q_shape = (batch, q_s1_dim, num_heads_q, D_QK)
        idx_shape = (batch, q_s1_dim, N2, ori_slots)
        out_shape = (batch, q_s1_dim, num_heads_q, D)
    else:
        q_shape = (rows, num_heads_q, D_QK)
        idx_shape = (rows, N2, ori_slots)
        out_shape = (rows, num_heads_q, D)
        # Argument order matches _run_qsfa, including absent optional tensors.
    specs = (
        cbd.TensorSpec(q_shape, _q_storage_dtype()),
        cbd.TensorSpec(
            (ori_pages, pa_block_rows, N2, KV_ROW_BYTES_ORI),
            cbd.dtypes.uint8,
            stride=(ori_stride, KV_ROW_BYTES_ORI, KV_ROW_BYTES_ORI, 1),
        ),
        cbd.TensorSpec(idx_shape, i32),
        cbd.TensorSpec((batch, ori_table_width), i32),
        cbd.TensorSpec((rows, N2), i32) if has_ori_length else None,
        cbd.TensorSpec(out_shape, _q_storage_dtype()),
        cbd.TensorSpec((num_heads_q,), cbd.dtypes.float32),
        cbd.TensorSpec((batch,), i32),
        cbd.TensorSpec((batch,), i32),
        cbd.TensorSpec((workspace_bytes,), cbd.dtypes.uint8),
        cbd.TensorSpec(
            (2, cbd.Dim("LSE_ROWS", min=1), num_heads_q), cbd.dtypes.float32
        ),
        cbd.dtypes.float32,
        i32,
        i32,
        i32,
        i32,
        i32,
        cbd.TensorSpec((cbd.Dim("ADDR_WS_BYTES", min=1),), cbd.dtypes.uint8)
        if addr_mode != "off"
        else None,
        cbd.dtypes.uint32,
    )
    # The caller holds the compilation lock, like the dtype/address overrides.
    # Bind a public kernel launcher for the actual optional-Tensor signature.
    global _PROFILED_QSFA_KERNEL, _HEAD_CAPACITY_OVERRIDE
    previous_capacity = _HEAD_CAPACITY_OVERRIDE
    _HEAD_CAPACITY_OVERRIDE = head_capacity
    previous_kernel = _PROFILED_QSFA_KERNEL
    _PROFILED_QSFA_KERNEL = cbd.kernel(
        profile=_qsfa_profile(has_ori_length, addr_mode)
    )(QsfaKernel)
    try:
        return cbd.compile(_run_qsfa, *specs)
    finally:
        _PROFILED_QSFA_KERNEL = previous_kernel
        _HEAD_CAPACITY_OVERRIDE = previous_capacity

        # ASC's Optional[int] enum bridge; actual Tensor storage still selects FP8.


_QSFA_ACL_DTYPE_OFFSET = 256
_QSFA_ACL_HIFLOAT8 = 34
_QSFA_INT64_MIN = -(1 << 63)
_QSFA_INT64_MAX = (1 << 63) - 1
_QSFA_ATEN_NUM_OPTIONS = 47
# Only non-UNDEFINED entries in the current ASC ATen-to-ACL table.
_QSFA_ATEN_TO_ACL_DTYPE = {
    0: 4,  # Byte -> ACL_UINT8
    1: 2,  # Char -> ACL_INT8
    2: 6,  # Short -> ACL_INT16
    3: 3,  # Int -> ACL_INT32
    4: 9,  # Long -> ACL_INT64
    5: 1,  # Half -> ACL_FLOAT16
    6: 0,  # Float -> ACL_FLOAT
    7: 11,  # Double -> ACL_DOUBLE
    8: 33,  # ComplexHalf -> ACL_COMPLEX32
    9: 16,  # ComplexFloat -> ACL_COMPLEX64
    10: 17,  # ComplexDouble -> ACL_COMPLEX128
    11: 12,  # Bool -> ACL_BOOL (the marker must still not be a Python bool)
    15: 27,  # BFloat16 -> ACL_BF16
    23: 35,  # Float8_e5m2 -> ACL_FLOAT8_E5M2
    24: 36,  # Float8_e4m3fn -> ACL_FLOAT8_E4M3FN
    27: 7,  # UInt16 -> ACL_UINT16
    28: 8,  # UInt32 -> ACL_UINT32
    29: 10,  # UInt64 -> ACL_UINT64
    44: 37,  # Float8_e8m0fnu -> ACL_FLOAT8_E8M0
    45: 40,  # Float4_e2m1fn_x2 -> ACL_FLOAT4_E2M1
}


def _validate_qsfa_optional_int64(name, marker):
    """Validate an Optional[int64] marker without resolving its dtype value."""
    if marker is None:
        return
    if isinstance(marker, bool) or not isinstance(marker, int):
        raise TypeError(
            f"Invalid input: {name} must be an int or None; bool is not accepted"
        )
    if marker < _QSFA_INT64_MIN or marker > _QSFA_INT64_MAX:
        raise OverflowError(f"Invalid input: {name} must fit signed int64")


def _qsfa_acl_dtype_from_marker(marker):
    """Mirror GetAclDataType for a previously validated non-None marker.

    For t<256 C++ first converts to the fixed int8_t ATen enum, then validates
    its index. Preserve that conversion even for unusual negative integers.
    The >=256 path deliberately has no ACL enum validity whitelist, as in ASC.
    """
    if marker >= _QSFA_ACL_DTYPE_OFFSET:
        return marker - _QSFA_ACL_DTYPE_OFFSET
    aten_dtype = ((marker + 128) % 256) - 128
    if aten_dtype < 0 or aten_dtype > _QSFA_ATEN_NUM_OPTIONS:
        raise ValueError(
            f"Invalid input: key_dtype ATen enum {aten_dtype} is out of range"
        )
    if aten_dtype not in _QSFA_ATEN_TO_ACL_DTYPE:
        raise ValueError(
            f"Invalid input: key_dtype ATen enum {aten_dtype} is not supported by ASC"
        )
    return _QSFA_ATEN_TO_ACL_DTYPE[aten_dtype]


def _validate_qsfa_dtype_overrides(key_dtype=None, value_dtype=None):
    """Validate marker arguments; leave FP8 selection to actual Tensors.

    Non-HIF key markers do not override either Tensor's dtype in ASC. Only
    their schema type/range is relevant to value_dtype on the ordinary path;
    do not parse it or require agreement with key_dtype or the input Tensor.
    HIFLOAT8 requests are explicit unsupported functionality in this DSL port.
    """
    _validate_qsfa_optional_int64("key_dtype", key_dtype)
    _validate_qsfa_optional_int64("value_dtype", value_dtype)
    if key_dtype is None:
        return
    if _qsfa_acl_dtype_from_marker(key_dtype) == _QSFA_ACL_HIFLOAT8:
        raise NotImplementedError(
            "Invalid input: HIFLOAT8 key_dtype is not supported by DSL QSFA"
        )


def kv_quant_sparse_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale_value: float,
    key_quant_mode: int,
    value_quant_mode: int,
    *,
    key_dequant_scale: Optional[torch.Tensor] = None,
    value_dequant_scale: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    actual_seq_lengths_query: Optional[torch.Tensor] = None,
    actual_seq_lengths_kv: Optional[torch.Tensor] = None,
    sparse_block_size: int = 1,
    layout_query: str = "BSND",
    layout_kv: str = "BSND",
    sparse_mode: int = 3,
    pre_tokens: int = _QSFA_INT64_MAX,
    next_tokens: int = _QSFA_INT64_MAX,
    attention_mode: int = 0,
    quant_scale_repo_mode: int = 1,
    tile_size: int = 128,
    rope_head_dim: int = 64,
    key_dtype: Optional[int] = None,
    value_dtype: Optional[int] = None,
    sinks: Optional[torch.Tensor] = None,
    return_softmax_lse: bool = False,
):
    """ASC-shaped MLA interface with BSND/TND/PA_BSND BF16/FP16 Q and FP8/INT8 KV.

    Supported KV layouts are BSND and TND (dense, contiguous) and PA_BSND
    (paged with axis-0 page stride). TND actualQ is cumulative ends[B]; BSND
    actualQ is independent lengths[B], or None for full storage S1. No host
    value preprocessing, padding or crop is performed. Returns
    (attention_out, softmax_max, softmax_sum); the statistics tensors are empty
    when return_softmax_lse is False, and inputs are not modified in place.
    """
    return _kv_quant_sparse_flash_attention_impl(
        query,
        key,
        value,
        sparse_indices,
        scale_value,
        key_quant_mode,
        value_quant_mode,
        key_dequant_scale=key_dequant_scale,
        value_dequant_scale=value_dequant_scale,
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        sparse_block_size=sparse_block_size,
        layout_query=layout_query,
        layout_kv=layout_kv,
        sparse_mode=sparse_mode,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens,
        attention_mode=attention_mode,
        quant_scale_repo_mode=quant_scale_repo_mode,
        tile_size=tile_size,
        rope_head_dim=rope_head_dim,
        key_dtype=key_dtype,
        value_dtype=value_dtype,
        sinks=sinks,
        return_softmax_lse=return_softmax_lse,
        ori_topk_length=None,
    )


def _runtime_flags(layout, return_stats, has_sink):
    return (
        (_FLAG_BSND if layout == "BSND" else 0)
        | (_FLAG_RETURN_STATS if return_stats else 0)
        | (0 if has_sink else _FLAG_NO_SINK)
    )


class _QsfaValidationOptions(NamedTuple):
    key_quant_mode: object
    value_quant_mode: object
    sparse_block_size: object
    sparse_mode: object
    pre_tokens: object
    next_tokens: object
    attention_mode: object
    quant_scale_repo_mode: object
    tile_size: object
    rope_head_dim: object
    return_softmax_lse: object
    scale_value: object
    key_dequant_scale: object
    value_dequant_scale: object
    key_dtype: object
    value_dtype: object


class _PaValidationTensors(NamedTuple):
    key: object
    value: object
    block_table: object
    sparse_indices: object
    ori_topk_length: object
    actual_seq_lengths_query: object
    actual_seq_lengths_kv: object
    sinks: object


class _PaValidationResult(NamedTuple):
    num_heads_q: object
    device: object
    q_s1: object
    rows: object
    key_bytes: object
    batch: object
    q_actual_provided: object


def _validate_tensor_devices(device, named_tensors):
    for name, tensor in named_tensors:
        if tensor.device != device:
            raise ValueError(f"Invalid input: {name} must be on the query device")


def _validate_pa_inputs(query, layout_query, layout_kv, options, tensors):
    (
        key,
        value,
        block_table,
        sparse_indices,
        ori_topk_length,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        sinks,
    ) = tensors
    if not isinstance(layout_query, str) or not isinstance(layout_kv, str):
        raise TypeError("Invalid input: layout_query and layout_kv must be str")
    if layout_query not in ("TND", "BSND") or layout_kv != "PA_BSND":
        raise ValueError(
            "Invalid input: layout_query must be TND or BSND and "
            "layout_kv must be PA_BSND"
        )
    _validate_common_options(options)
    rank, num_heads_q, device, q_s1, rows = _validate_common_query(query, layout_query)
    _validate_common_kv(key, value, 4, same_strides=True)
    if not isinstance(block_table, torch.Tensor):
        raise TypeError("Invalid input: block_table must be a torch.Tensor")
    if not block_table.is_contiguous():
        raise ValueError("Invalid input: block_table must be contiguous")
    key_bytes = key.view(torch.uint8)
    _validate_pa_side(key_bytes, block_table, name="key", row_bytes=KV_ROW_BYTES_ORI)
    batch = int(block_table.shape[0])
    if layout_query == "BSND" and int(query.shape[0]) != batch:
        raise ValueError("Invalid input: BSND query batch must match block_table batch")
    _validate_sparse_indices(sparse_indices, query, rank)
    _validate_lengths(ori_topk_length, name="ori_topk_length", rows=rows)
    if ori_topk_length is not None and ori_topk_length.device != device:
        raise ValueError("Invalid input: ori_topk_length must be on the query device")
    _validate_tensor_devices(
        device,
        (
            ("key", key),
            ("value", value),
            ("block_table", block_table),
            ("sparse_indices", sparse_indices),
        ),
    )
    q_actual_provided = actual_seq_lengths_query is not None
    if layout_query == "TND" and not q_actual_provided:
        raise ValueError(
            "Invalid input: TND actual_seq_lengths_query int32[B] "
            "cumulative ends are required"
        )
    if actual_seq_lengths_kv is None:
        raise ValueError(
            "Invalid input: PA actual_seq_lengths_kv int32[B] "
            "independent lengths are required"
        )
    _validate_seq_lengths(
        actual_seq_lengths_query, batch, device, "actual_seq_lengths_query"
    )
    _validate_seq_lengths(actual_seq_lengths_kv, batch, device, "actual_seq_lengths_kv")
    _validate_sinks(sinks, num_heads_q, device)
    return _PaValidationResult(
        num_heads_q, device, q_s1, rows, key_bytes, batch, q_actual_provided
    )


def _kv_quant_sparse_flash_attention_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale_value: float,
    key_quant_mode: int,
    value_quant_mode: int,
    *,
    key_dequant_scale: Optional[torch.Tensor] = None,
    value_dequant_scale: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    actual_seq_lengths_query: Optional[torch.Tensor] = None,
    actual_seq_lengths_kv: Optional[torch.Tensor] = None,
    sparse_block_size: int = 1,
    layout_query: str = "BSND",
    layout_kv: str = "BSND",
    sparse_mode: int = 3,
    pre_tokens: int = _QSFA_INT64_MAX,
    next_tokens: int = _QSFA_INT64_MAX,
    attention_mode: int = 0,
    quant_scale_repo_mode: int = 1,
    tile_size: int = 128,
    rope_head_dim: int = 64,
    key_dtype: Optional[int] = None,
    value_dtype: Optional[int] = None,
    sinks: Optional[torch.Tensor] = None,
    return_softmax_lse: bool = False,
    ori_topk_length: Optional[torch.Tensor] = None,
):
    """Private legacy topk-length lane; public entry always supplies None."""
    if layout_kv in ("BSND", "TND"):
        return _run_nonpa_torch(
            query,
            key,
            value,
            sparse_indices,
            scale_value,
            key_quant_mode,
            value_quant_mode,
            key_dequant_scale=key_dequant_scale,
            value_dequant_scale=value_dequant_scale,
            block_table=block_table,
            actual_seq_lengths_query=actual_seq_lengths_query,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
            sparse_block_size=sparse_block_size,
            layout_query=layout_query,
            layout_kv=layout_kv,
            sparse_mode=sparse_mode,
            pre_tokens=pre_tokens,
            next_tokens=next_tokens,
            attention_mode=attention_mode,
            quant_scale_repo_mode=quant_scale_repo_mode,
            tile_size=tile_size,
            rope_head_dim=rope_head_dim,
            key_dtype=key_dtype,
            value_dtype=value_dtype,
            sinks=sinks,
            return_softmax_lse=return_softmax_lse,
        )
    validation = _validate_pa_inputs(
        query,
        layout_query,
        layout_kv,
        _QsfaValidationOptions(
            key_quant_mode,
            value_quant_mode,
            sparse_block_size,
            sparse_mode,
            pre_tokens,
            next_tokens,
            attention_mode,
            quant_scale_repo_mode,
            tile_size,
            rope_head_dim,
            return_softmax_lse,
            scale_value,
            key_dequant_scale,
            value_dequant_scale,
            key_dtype,
            value_dtype,
        ),
        _PaValidationTensors(
            key,
            value,
            block_table,
            sparse_indices,
            ori_topk_length,
            actual_seq_lengths_query,
            actual_seq_lengths_kv,
            sinks,
        ),
    )
    num_heads_q = validation.num_heads_q
    device = validation.device
    q_s1 = validation.q_s1
    rows = validation.rows
    key_bytes = validation.key_bytes
    batch = validation.batch
    q_actual_provided = validation.q_actual_provided
    has_sink = sinks is not None
    if sinks is None:
        # Uninitialized shape carrier only; the absent-sink flag guards every data read.
        sinks = torch.empty((num_heads_q,), dtype=torch.float32, device=device)
        # TND uses the original cumulative ends directly. BSND None uses only the
        # required actualKV tensor's shape as a placeholder; its values are not read.
    cu_q = actual_seq_lengths_query if q_actual_provided else actual_seq_lengths_kv
    mode = _select_addr_mode(key_bytes, block_table)
    # Match ASC IS_SPLIT_G: N64 stays on one Cube; N96/N128 use adjacent pairs.
    out = torch.empty(tuple(query.shape[:-1]) + (D,), dtype=query.dtype, device=device)
    stats = (
        torch.empty((2, rows, num_heads_q), dtype=torch.float32, device=device)
        if return_softmax_lse
        else None
    )
    columns = _addr_table_width(sparse_indices.shape[-1])
    addr_bytes = rows * columns * (8 if mode == "vec64" else 4) if mode != "off" else 0
    workspace_full = _construct_workspace(query, addr_bytes)
    workspace = workspace_full[:-addr_bytes] if addr_bytes else workspace_full
    addr_ws = workspace_full[-addr_bytes:] if addr_bytes else None
    compiled = _get_compiled_variant(
        ori_topk_length is not None,
        mode,
        num_heads_q,
        q_dtype="float16" if query.dtype == torch.float16 else "bfloat16",
        kv_dtype="int8" if key.dtype == torch.int8 else "fp8",
        q_layout=layout_query,
    )
    tensors = (
        query,
        key_bytes,
        sparse_indices,
        block_table,
        ori_topk_length,
        out,
        sinks,
        cu_q,
        actual_seq_lengths_kv,
        workspace,
        stats
        if stats is not None
        else workspace_full[: 2 * num_heads_q * 4]
        .view(torch.float32)
        .view(2, 1, num_heads_q),
        float(scale_value),
        int(_batch_consistency_enabled()),
        int(sparse_mode),
        q_s1,
        int(q_actual_provided),
        addr_ws,
    )
    compiled(
        *(item for item in tensors[:11] if item is not None),
        *tensors[11:16],
        _runtime_flags(layout_query, return_softmax_lse, has_sink),
        *([addr_ws] if addr_ws is not None else []),
        key_bytes.stride(0) >> 32 if mode == "vec64" else 0,
    )
    if stats is None:
        empty_max = torch.empty((0,), dtype=torch.float32, device=device)
        empty_sum = torch.empty((0,), dtype=torch.float32, device=device)
        return out, empty_max, empty_sum
    lse_shape = (
        (batch, N2, q_s1, num_heads_q)
        if layout_query == "BSND"
        else (N2, rows, num_heads_q)
    )
    return out, stats[0].view(lse_shape), stats[1].view(lse_shape)


@lru_cache(maxsize=8)
def _v2_native_bundle_installed(roots, nonpa=False):
    """Recognize the complete QSFA bundle published by this export."""
    _runtime, _elf_metadata_section = _sdk_native_inspection()
    arch = platform.machine()
    for root in roots:
        root = Path(root)
        for relative in (
            f"op_host/lib/linux/{arch}/libophost_transformer.so",
            f"op_tiling/lib/linux/{arch}/libcust_opmaster_rt2.0.so",
        ):
            library = root / relative
            if not library.is_file():
                continue
            raw = _elf_metadata_section(library.read_bytes())
            if raw is None:
                continue
            bundle = json.loads(raw)
            if (
                nonpa
                and bundle.get("target") == "dav-3510"
                and sum(
                    "qsfa_nonpa" in entry["operators"]
                    for entry in bundle.get("entries", ())
                )
                == _expected_variant_count(True)
            ):
                return True
            if (
                not nonpa
                and bundle.get("target") == "dav-3510"
                and sum(
                    "qsfa" in entry["operators"] for entry in bundle.get("entries", ())
                )
                == _expected_variant_count(False)
            ):
                return True
    return False


def _v2_native_directory_installed(nonpa=False):
    """Recognize complete directory publications as well as embedded OPP bundles."""
    _runtime, _ = _sdk_native_inspection()
    catalog = _runtime._discover()
    roots = {}
    for key, entries in catalog.items():
        for root, manifest, _ in entries:
            if manifest.get("target") == "dav-3510":
                roots.setdefault(root, (manifest, set()))[1].add(key)
    operator = "qsfa_nonpa" if nonpa else "qsfa"
    factory = _compile_nonpa if nonpa else _compile_qsfa
    expected = _expected_variant_count(nonpa)
    relative = f"operators/{operator}/operator.json"
    for root, (manifest, keys) in roots.items():
        digest = manifest["files"].get(relative)
        if digest is None:
            continue
        raw = (root / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("QSFA Native operator metadata checksum mismatch")
        metadata = json.loads(raw)
        factory_identity = getattr(factory, "identity", None)
        bindings = metadata.get("factory_bindings", ())
        if factory_identity is not None:
            bindings = [
                entry for entry in bindings if entry.get("factory") == factory_identity
            ]
        binary_keys = (
            {entry["binary_key"] for entry in bindings}
            if bindings
            else set(metadata.get("variants", ()))
        )
        if len(binary_keys) == expected and binary_keys <= keys:
            return True
    return False


def v2_has_native_profile(key_dtype, layout_kv="PA_BSND"):
    runtime, _ = _sdk_native_inspection()

    try:
        _validate_qsfa_dtype_overrides(key_dtype)
    except (TypeError, ValueError, NotImplementedError):
        return False
    if runtime.mode() == "off":
        return False
    nonpa = layout_kv != "PA_BSND"
    return _v2_native_directory_installed(nonpa) or _v2_native_bundle_installed(
        runtime._opp_roots(), nonpa
    )


@cbd.aot.export("qsfa")
def export_qsfa():
    """Collect the static profiles used by the QSFA V2 Torch adapter."""
    _clear_caches()
    try:
        for num_heads in _HEAD_CAPACITIES:
            for q_dtype in _Q_DTYPES:
                for kv_dtype in _KV_DTYPES:
                    for q_layout in _Q_LAYOUTS:
                        for mode in _ADDR_VEC_MODES:
                            _get_compiled_variant(
                                False,
                                mode,
                                num_heads,
                                q_dtype=q_dtype,
                                kv_dtype=kv_dtype,
                                q_layout=q_layout,
                            )
    finally:
        _clear_caches()


@cbd.host
@_surface_signature(_NONPA_RUN_PARAMETERS)
def _run_nonpa(*args):
    """Launch the non-PA device kernel using the original input axes."""
    (
        q,
        kv,
        indices,
        out,
        sinks,
        actual_q,
        actual_kv,
        workspace,
        stats,
        scale,
        consistent,
        sparse_mode,
        q_s1,
        has_q,
        flags,
        batch,
        kv_s2,
    ) = args
    op = _PROFILED_QSFA_KERNEL(
        tile_cube_m=_kernel_head_tile(_HEAD_CAPACITY_OVERRIDE),
        tile_vec_m=(_kernel_head_tile(_HEAD_CAPACITY_OVERRIDE) + 1) // 2,
        tile_n=TILE_N,
        head_group_count=_kernel_head_group_count(_HEAD_CAPACITY_OVERRIDE),
        total_heads=_HEAD_CAPACITY_OVERRIDE,
    )
    op[workspace.shape[0] // _LAUNCH_BYTES_PER_CORE](
        out,
        q,
        sinks,
        kv,
        None,
        workspace,
        indices,
        actual_q,
        stats,
        None,
        actual_kv,
        scale,
        consistent,
        sparse_mode,
        q_s1,
        has_q,
        flags,
        None,
        cbd.dtypes.uint32(0),
        batch,
        kv_s2,
    )


@cache
def _get_nonpa_variant_by_capacity(capacity, q_dtype, kv_dtype, layout, has_q, has_kv):
    with _COMPILED_KERNEL_LOCK:
        return _track_compiled(
            _compile_nonpa(capacity, q_dtype, kv_dtype, layout, has_q, has_kv)
        )


def _get_nonpa_variant(heads, q_dtype, kv_dtype, layout, has_q, has_kv):
    capacity = _head_capacity(heads)
    return _get_nonpa_variant_by_capacity(
        capacity, q_dtype, kv_dtype, layout, has_q, has_kv
    )


@cache
def _compile_nonpa(capacity, q_dtype, kv_dtype, layout, has_q, has_kv):
    """Publish and load one non-PA capacity family through the AOT factory."""
    global _KV_LAYOUT_OVERRIDE, _Q_DTYPE_OVERRIDE, _KV_DTYPE_OVERRIDE
    global _ADDR_VEC_OVERRIDE, _PROFILED_QSFA_KERNEL, _HEAD_CAPACITY_OVERRIDE
    global _Q_LAYOUT_OVERRIDE
    previous = (
        _KV_LAYOUT_OVERRIDE,
        _Q_DTYPE_OVERRIDE,
        _KV_DTYPE_OVERRIDE,
        _ADDR_VEC_OVERRIDE,
        _PROFILED_QSFA_KERNEL,
        _HEAD_CAPACITY_OVERRIDE,
        _Q_LAYOUT_OVERRIDE,
    )
    _KV_LAYOUT_OVERRIDE, _Q_DTYPE_OVERRIDE, _KV_DTYPE_OVERRIDE = (
        layout,
        q_dtype,
        kv_dtype,
    )
    _Q_LAYOUT_OVERRIDE = layout
    _ADDR_VEC_OVERRIDE = "off"
    _HEAD_CAPACITY_OVERRIDE = capacity
    heads = _head_extent(capacity)
    inputs = (
        "q_gm",
        "sinks_gm",
        "pa_phys_gm",
        "ws_gm",
        "ori_idx_gm",
        *(("cu_seqlens_q",) if has_q else ()),
        *(("actual_kv_gm",) if has_kv else ()),
    )
    _PROFILED_QSFA_KERNEL = cbd.kernel(
        profile=cbd.ProfileSpec(
            name="kv_quant_sparse_flash_attention_nonpa",
            inputs=inputs,
            outputs=("out_gm", "softmax_lse"),
        )
    )(QsfaKernel)
    try:
        rows, batch = cbd.Dim("T_NONPA", min=1), cbd.Dim("B_NONPA", min=1)
        tokens = cbd.Dim(f"KV_{layout}_{kv_dtype}_{int(has_q)}_{int(has_kv)}", min=1)
        width = cbd.Dim("K_NONPA", min=1)
        sq_dim = cbd.Dim("S_NONPA", min=1)
        sk_dim = cbd.Dim(f"KV_S_{layout}_{kv_dtype}_{int(has_q)}_{int(has_kv)}", min=1)
        ws = cbd.Dim(
            "WS_NONPA", min=_LAUNCH_BYTES_PER_CORE, multiple_of=_LAUNCH_BYTES_PER_CORE
        )
        if layout == "BSND":
            q_shape = (batch, sq_dim, heads, D_QK)
            kv_shape = (batch, sk_dim, N2, KV_ROW_BYTES_ORI)
            idx_shape = (batch, sq_dim, N2, width)
            out_shape = (batch, sq_dim, heads, D)
        else:
            q_shape = (rows, heads, D_QK)
            kv_shape = (tokens, N2, KV_ROW_BYTES_ORI)
            idx_shape = (rows, N2, width)
            out_shape = (rows, heads, D)
        specs = (
            cbd.TensorSpec(q_shape, _q_storage_dtype()),
            cbd.TensorSpec(kv_shape, cbd.dtypes.uint8),
            cbd.TensorSpec(idx_shape, cbd.dtypes.int32),
            cbd.TensorSpec(out_shape, _q_storage_dtype()),
            cbd.TensorSpec((heads,), cbd.dtypes.float32),
            cbd.TensorSpec((batch,), cbd.dtypes.int32) if has_q else None,
            cbd.TensorSpec((batch,), cbd.dtypes.int32) if has_kv else None,
            cbd.TensorSpec((ws,), cbd.dtypes.uint8),
            cbd.TensorSpec(
                (2, cbd.Dim("NONPA_LSE_ROWS", min=1), heads), cbd.dtypes.float32
            ),
            cbd.dtypes.float32,
            *([cbd.dtypes.int32] * 7),
        )
        return cbd.compile(_run_nonpa, *specs)
    finally:
        (
            _KV_LAYOUT_OVERRIDE,
            _Q_DTYPE_OVERRIDE,
            _KV_DTYPE_OVERRIDE,
            _ADDR_VEC_OVERRIDE,
            _PROFILED_QSFA_KERNEL,
            _HEAD_CAPACITY_OVERRIDE,
            _Q_LAYOUT_OVERRIDE,
        ) = previous


def _run_nonpa_torch(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    key_quant_mode,
    value_quant_mode,
    *,
    key_dequant_scale=None,
    value_dequant_scale=None,
    block_table=None,
    actual_seq_lengths_query=None,
    actual_seq_lengths_kv=None,
    sparse_block_size=1,
    layout_query="BSND",
    layout_kv="BSND",
    sparse_mode=3,
    pre_tokens=_QSFA_INT64_MAX,
    next_tokens=_QSFA_INT64_MAX,
    attention_mode=0,
    quant_scale_repo_mode=1,
    tile_size=128,
    rope_head_dim=64,
    key_dtype=None,
    value_dtype=None,
    sinks=None,
    return_softmax_lse=False,
):
    layout = layout_kv
    if layout_query != layout:
        raise ValueError("Invalid input: non-PA query and KV layouts must match")
    if layout not in ("BSND", "TND"):
        raise ValueError(f"Invalid input: unsupported layout_kv {layout}")
    if block_table is not None:
        raise ValueError(
            f"Invalid input: When layout_kv is {layout}, block_table must be None"
        )
    _validate_common_options(
        _QsfaValidationOptions(
            key_quant_mode,
            value_quant_mode,
            sparse_block_size,
            sparse_mode,
            pre_tokens,
            next_tokens,
            attention_mode,
            quant_scale_repo_mode,
            tile_size,
            rope_head_dim,
            return_softmax_lse,
            scale_value,
            key_dequant_scale,
            value_dequant_scale,
            key_dtype,
            value_dtype,
        )
    )
    rank, heads, device, sq, rows = _validate_common_query(query, layout)
    _validate_common_kv(key, value, rank, require_contiguous=True)
    aq, ak = actual_seq_lengths_query, actual_seq_lengths_kv
    if layout == "TND":
        if not isinstance(aq, torch.Tensor) or not isinstance(ak, torch.Tensor):
            raise ValueError(
                "Invalid input: TND requires cumulative actualQ and actualKV"
            )
        batch, sq, sk = aq.numel(), 0, 0
    else:
        batch, sq, sk = int(query.shape[0]), int(query.shape[1]), int(key.shape[1])
        if key.shape[0] != batch:
            raise ValueError("Invalid input: BSND query and KV batches must match")
    if batch <= 0:
        raise ValueError("Invalid input: batch must be positive")
    _validate_seq_lengths(aq, batch, device, "actualQ")
    _validate_seq_lengths(ak, batch, device, "actualKV")
    _validate_sparse_indices(sparse_indices, query, rank)
    _validate_tensor_devices(
        device,
        (
            ("key", key),
            ("value", value),
            ("sparse_indices", sparse_indices),
        ),
    )
    _validate_sinks(sinks, heads, device)
    has_sink = sinks is not None
    if sinks is None:
        # Uninitialized shape carrier only; the absent-sink flag guards every data read.
        sinks = torch.empty(heads, dtype=torch.float32, device=device)
    q = query
    kv = key.view(torch.uint8)
    indices = sparse_indices
    out = torch.empty((*query.shape[:-1], D), dtype=query.dtype, device=query.device)
    workspace = _construct_workspace(query, 0)
    stats = (
        torch.empty((2, rows, heads), dtype=torch.float32, device=query.device)
        if return_softmax_lse
        else workspace[: 2 * heads * 4].view(torch.float32).view(2, 1, heads)
    )
    compiled = _get_nonpa_variant(
        heads,
        "float16" if query.dtype == torch.float16 else "bfloat16",
        "int8" if key.dtype == torch.int8 else "fp8",
        layout,
        aq is not None,
        ak is not None,
    )
    args = (
        q,
        kv,
        indices,
        out,
        sinks,
        aq,
        ak,
        workspace,
        stats,
    )
    # Non-PA does not allocate a GM address table.
    compiled(
        *(x for x in args if x is not None),
        float(scale_value),
        int(_batch_consistency_enabled()),
        sparse_mode,
        sq,
        int(aq is not None),
        _runtime_flags(layout, return_softmax_lse, has_sink),
        batch,
        sk,
    )
    if not return_softmax_lse:
        empty_max = torch.empty(0, dtype=torch.float32, device=query.device)
        empty_sum = torch.empty(0, dtype=torch.float32, device=query.device)
        return out, empty_max, empty_sum
    shape = (batch, 1, sq, heads) if layout == "BSND" else (1, rows, heads)
    return out, stats[0].view(shape), stats[1].view(shape)


@cbd.aot.export("qsfa_nonpa")
def export_qsfa_nonpa():
    """Collect all non-PA static profiles for AOT publication."""
    _clear_caches()
    try:
        for heads in _HEAD_CAPACITIES:
            for q_dtype in _Q_DTYPES:
                for kv_dtype in _KV_DTYPES:
                    _get_nonpa_variant(heads, q_dtype, kv_dtype, "TND", True, True)
                    for has_q in (False, True):
                        for has_kv in (False, True):
                            _get_nonpa_variant(
                                heads, q_dtype, kv_dtype, "BSND", has_q, has_kv
                            )
    finally:
        _clear_caches()
