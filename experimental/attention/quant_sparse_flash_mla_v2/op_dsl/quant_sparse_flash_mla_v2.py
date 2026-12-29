# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Metadata-scheduled HiFloat8 quant sparse flash MLA kernels for N1 <= 64."""

from .quant_sparse_flash_mla_v2_checks import (
    QuantSparseN64RawInputs,
    _BASE_TILE_SIZE,
    _BSND_RANK,
    _HEAD_DIM,
    _MASK_CAUSAL,
    _MASK_SLIDING_WINDOW,
    _QUERY_HEAD_TILE_SIZE,
    _require,
    quant_sparse_n64_checker,
)
from .quant_sparse_flash_mla_v2_compile_env import _compilation_environment
from itertools import product
import math
import os
from dataclasses import dataclass
import torch
import cannbotdsl
from cannbotdsl import aot
from cannbotdsl.aot import export
from cannbotdsl import (
    Dim,
    MemLoc,
    Tensor,
    TensorSpec,
    copy_options,
    datastruct,
    dtypes,
    host,
    is_aic,
)
from cannbotdsl.ops.cube import set_mmad_direction
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.ops.arch import get_subblock_id, get_block_idx
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops import matmul
from cannbotdsl.tensor import tile_slice
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.sync import (
    PIPE,
    onchip_rewind,
    global_sync_all,
    cube_sync_block_arrive,
    cube_sync_intra_wait,
    vec_sync_block_wait,
    vec_sync_intra_arrive,
)
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr

from cannbotdsl import Array
from cannbotdsl.buffer import Buffer
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import make_layout
from cannbotdsl import from_tensor


_BATCH_CONSISTENCY_LEVEL = 3
_BITS_PER_BYTE = 8
_F32_BITS = 32
_F16_BITS = 16
_I32_BITS = 32
_VECTOR_REGISTER_BITS = 2048
_F32_BYTES = _F32_BITS // _BITS_PER_BYTE
_FD_METADATA_STRIDE = 8
_GATHER_TILE_ROWS = 16
# A 2048-bit vector holds 64 float32 values.
_FP32_VECTOR_LENGTH = _VECTOR_REGISTER_BITS // _F32_BITS
# Fixed 8-bit specialization and Cube/NZ tile dimensions.
_VECTOR_SUBBLOCKS = 2
_NZ_ROW = 16
_NZ_COL = 32
_INPUT_BYTES = 1
_B8_VECTOR_LENGTH = _VECTOR_REGISTER_BITS // _BITS_PER_BYTE
_NZ_FACE = _NZ_ROW * _NZ_COL
_NZ_PADDED_ROWS = _GATHER_TILE_ROWS + 1
_NZ_FRAGMENT_ELEMS = _NZ_PADDED_ROWS * _HEAD_DIM
_NZ_VECTOR_STRIDE = _NZ_PADDED_ROWS * _B8_VECTOR_LENGTH
# Each AIV reuses a 16 KiB BF16 tile for at most two zero stores per Q row.
_ZERO_TILE_HEADS = 16
_PROBABILITY_SCALE = 16.0
_INVERSE_PROBABILITY_SCALE = 1.0 / _PROBABILITY_SCALE
_UB_VIEW_ALIGNMENT_BYTES = 32
# A DAV-3510 vector register is 2048 bits wide.
_FP16_VECTOR_LENGTH = _VECTOR_REGISTER_BITS // _F16_BITS
_KV_ROWS_PER_VECTOR = _BASE_TILE_SIZE // _VECTOR_SUBBLOCKS
_GATHER_CHUNKS = 2
_GATHER_PAIRS = _GATHER_TILE_ROWS // 2
_GATHER_ELEMS = _GATHER_TILE_ROWS * _HEAD_DIM
_RESULT_HALF_COLS = _HEAD_DIM // 2
_PV_ROWS = _QUERY_HEAD_TILE_SIZE // _VECTOR_SUBBLOCKS
_PV_ACC_BYTES = _PV_ROWS * _RESULT_HALF_COLS * _F32_BYTES
_PV_STRIDE = _RESULT_HALF_COLS + 32
_PV_OFFSET_BYTES = _PV_ACC_BYTES + 128
_PV_SLOT_ELEMS = (
    _PV_OFFSET_BYTES // _F32_BYTES + (_PV_ROWS - 1) * _PV_STRIDE + _RESULT_HALF_COLS
)
_PROBABILITY_UB_ELEMS = (_PV_ROWS + 1) * _BASE_TILE_SIZE
_KV_SLOT_ELEMS = _KV_ROWS_PER_VECTOR * _HEAD_DIM
_KV_RING_DEPTH = 4
_L0A_RING_DEPTH = 4
# Q remains in the first four L0B slots for an entire query. V rotates in the rest.
_QK_D_TILE = 128
_Q_L0B_SLOTS = _HEAD_DIM // _QK_D_TILE
_PV_L0B_SLOTS = 4
_PV_TILES_PER_HALF = _RESULT_HALF_COLS // _FP32_VECTOR_LENGTH
_D_F32_TILES = _HEAD_DIM // _FP32_VECTOR_LENGTH
# Physical memory arenas for this kernel; their used ranges are checked below.
_UB_ARENA_BYTES = 256 * 1024
# Load indices at tick 0, gather at 1, normalize at 3 and update at 5.
# A power-of-two metadata ring avoids division in the circular index.
_VEC0_PIPELINE_DELAY = 1
_VEC1_PIPELINE_DELAY = 3
_VEC2_PIPELINE_DELAY = 5
_PIPELINE_SLOTS = 8
# Each slot stores pipeline metadata in the order declared by the delay-line fields.
_PIPELINE_FIELDS_PER_SLOT = 14
_F32_POS_INF_BITS = 0x7F800000
_F32_MIN = -3.4028234663852886e38
_BATCH_MODE_SINGLE = 0
_BATCH_MODE_BSND = 1
_BATCH_MODE_TND = 2
_KV_MODE_LINEAR = 0
_KV_MODE_PA = 1
_KV_MODE_PA_SEGMENTED = 2
_PA_PAGE_WINDOW = 16384
_METADATA_STRIDE = 9
_METADATA_LAST_BATCH = 4
_METADATA_LAST_QUERY = 5
# Storage alignment and device instruction options.
_UB_CAPACITY_ALIGNMENT_BYTES = 8
_KV_COPY_L2_CACHE_CONTROL = 4
_MMAD_FINAL_UNIT_FLAG = 3
# PA byte-offset prepass owns UB before the attention pipeline is allocated.
# The three fixed regions are reused by ORI and CMP, then released by rewind.
_PA_SYNC_ID = 9
_PA_SECOND_VECTOR_SYNC_OFFSET = 16
# PA prepass capacity: 164 KiB input + 90 KiB output = 254 KiB.
_PA_INPUT_ELEMS = 20992
_PA_OUTPUT_ELEMS = 5760
_PA_DEPTH = 2
_PA_SHIFT_PAGE_BITS = 7
_PA_SHIFT_PAGE_ROWS = 1 << _PA_SHIFT_PAGE_BITS
_PA_ROWS_NARROW = 18
_PA_ROWS_WIDE = 9
_PA_DMA_STRIDE_MAX = (1 << 39) - 1


def _pa_input_view(slot, begin, count):
    return from_tensor(slot, layout=make_layout((1, _PA_INPUT_ELEMS)))[
        0:1, begin : begin + count
    ]


_STORAGE_DTYPE_LABELS = {torch.uint8: "hif8"}
_DSL_DTYPE_BY_LABEL = {"hif8": dtypes.hifloat8}
_BATCH_MODE_BY_LABEL = {
    "single": _BATCH_MODE_SINGLE,
    "bsnd": _BATCH_MODE_BSND,
    "tnd": _BATCH_MODE_TND,
}
_KV_MODE_BY_LABEL = {
    "linear": _KV_MODE_LINEAR,
    "pa": _KV_MODE_PA,
    "pa_segmented": _KV_MODE_PA_SEGMENTED,
}


def _storage_dtype_label(dtype):
    try:
        return _STORAGE_DTYPE_LABELS[dtype]
    except KeyError as error:
        raise ValueError("HiFloat8 (uint8) query and KV dtypes are required") from error


@jit
def scalar_select(condition, yes, no):
    return dtypes.int64(yes) if condition else dtypes.int64(no)


def view_nz(tensor, rows, cols):
    return from_tensor(tensor, layout=make_layout((rows, cols)), data_format="nz")


def get_nz_column_tile(tensor, rows, column_tile):
    matrix = view_nz(tensor, rows, math.prod(tensor.shape) // rows)
    return tile_slice(matrix, (rows, _FP32_VECTOR_LENGTH), (0, column_tile))


def get_bmm1_tail_operand(tensor, rows, aligned_rows, row_start):
    # The load, rather than reinterpret alone, packs each NZ column at tail pitch.
    return from_tensor(
        tensor,
        layout=make_layout((rows, _QK_D_TILE)),
        offset=row_start * _NZ_COL * _INPUT_BYTES,
        physical_layout=make_layout(
            (_QK_D_TILE // _NZ_COL, (rows + _NZ_ROW - 1) // _NZ_ROW, _NZ_ROW, _NZ_COL),
            stride=(aligned_rows * _NZ_COL, _NZ_FACE, _NZ_COL, 1),
        ),
    )


def view_padded_nz_columns(tensor, columns, rows, row_capacity):
    return tensor.view(columns // _NZ_COL, row_capacity * _NZ_COL)[
        None, 0: rows * _NZ_COL
    ]  # fmt: skip


def allocate_buffer(loc, element_count, dtype, shape=None, cross=False):
    tensor_shape = shape or (element_count,)
    if cross:
        return RingBuffer(
            loc, dtype, make_layout(tensor_shape), depth=1, data_format="nd"
        )
    return Buffer(loc, dtype, make_layout(tensor_shape), data_format="nd")


def build_ub_buffer_plan():
    # Reserve UB for the fixed M tile; actual N1 only controls active views.
    subblock_query_head_count = _QUERY_HEAD_TILE_SIZE // _VECTOR_SUBBLOCKS
    fields = [
        ("kv_in_ub_bufs", 2 * _GATHER_CHUNKS * _GATHER_ELEMS, dtypes.uint8),
        ("kv_out_ub_bufs", _GATHER_CHUNKS * _NZ_FRAGMENT_ELEMS, dtypes.uint8),
        ("attention_acc_ub", subblock_query_head_count * _HEAD_DIM, dtypes.float32),
        (
            "bmm2_res_ub",
            2 * (_PV_SLOT_ELEMS - _PV_ACC_BYTES // _F32_BYTES),
            dtypes.float32,
        ),
        (
            "bmm1_res_ub_ring",
            subblock_query_head_count * _BASE_TILE_SIZE,
            dtypes.float32,
        ),
        ("vec1_res_ub", _PROBABILITY_UB_ELEMS, dtypes.uint8),
        ("out_lo", subblock_query_head_count * _RESULT_HALF_COLS, dtypes.bfloat16),
        ("out_hi", subblock_query_head_count * _RESULT_HALF_COLS, dtypes.bfloat16),
        ("sinks_ub", subblock_query_head_count, dtypes.float32),
        ("softmax_max_ub", 2 * _FP32_VECTOR_LENGTH, dtypes.float32),
        ("softmax_sum_ub", 2 * _FP32_VECTOR_LENGTH, dtypes.float32),
        ("softmax_rescale_ub", 2 * 2 * _FP32_VECTOR_LENGTH, dtypes.float32),
        ("sparse_indices_ub_bufs", _BASE_TILE_SIZE, dtypes.int32),
        ("zero_attention_out_ub", _ZERO_TILE_HEADS * _HEAD_DIM, dtypes.bfloat16),
        # LSE writes at most one FP32 value for each head owned by this subblock.
        ("zero_softmax_lse_ub", subblock_query_head_count, dtypes.float32),
    ]
    offset = 0
    plan = {}
    for name, element_count, dtype in fields:
        elem_bytes = dtype.width // _BITS_PER_BYTE
        # Empty-output MTE3 writes require whole 32-byte blocks.
        alignment = (
            _UB_VIEW_ALIGNMENT_BYTES
            if name in ("zero_attention_out_ub", "zero_softmax_lse_ub")
            else elem_bytes
        )
        offset = (offset + alignment - 1) // alignment * alignment
        plan[name] = (element_count, dtype)
        offset += element_count * elem_bytes
    # The arena capacity check rounds total UB usage up to an 8-byte boundary.
    if (
        offset + (_UB_CAPACITY_ALIGNMENT_BYTES - 1)
    ) // _UB_CAPACITY_ALIGNMENT_BYTES * _UB_CAPACITY_ALIGNMENT_BYTES > _UB_ARENA_BYTES:
        raise ValueError("UB plan exceeds the reserved arena")
    return plan


class HighPerfQsmlaStorage:
    # Shared physical buffer layout.

    def __init__(self, dtype):
        # PA prepass storage was reclaimed at the phase boundary.  Keep all
        # main-pipeline storage allocator-owned so onchip_rewind remains legal.
        query_head_tile_size = _QUERY_HEAD_TILE_SIZE
        self.query_head_tile_size = query_head_tile_size
        self.subblock_query_head_count = query_head_tile_size // _VECTOR_SUBBLOCKS
        self.lower_head_count = self.subblock_query_head_count
        self.upper_head_count = query_head_tile_size - self.lower_head_count
        self.aligned_head_count = (
            (query_head_tile_size + _NZ_ROW - 1) // _NZ_ROW * _NZ_ROW
        )
        self.dtype = dtype
        for name, (element_count, field_dtype) in build_ub_buffer_plan().items():
            if element_count and name not in (
                "attention_acc_ub",
                "bmm2_res_ub",
                "kv_in_ub_bufs",
                "kv_out_ub_bufs",
                "sparse_indices_ub_bufs",
            ):
                setattr(
                    self,
                    name,
                    allocate_buffer(
                        MemLoc.UB,
                        element_count,
                        field_dtype,
                        (_BASE_TILE_SIZE, _QUERY_HEAD_TILE_SIZE // _VECTOR_SUBBLOCKS)
                        if name == "bmm1_res_ub_ring"
                        else None,
                        cross=name == "bmm1_res_ub_ring",
                    ),
                )
        # Each 256-column result half owns an independent,
        # row-contiguous protocol slot.  The first/second row groups are the
        # accumulator/partial result for the same D half.
        self.bmm2_res_ub_rings = [
            RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _PV_SLOT_ELEMS)),
                depth=1,
                data_format="nd",
            )
            for _ in range(2)
        ]
        self.kv_in_ub_bufs = [
            allocate_buffer(MemLoc.UB, _GATHER_ELEMS, dtypes.uint8)
            for _ in range(2 * _GATHER_CHUNKS)
        ]
        self.kv_out_ub_bufs = [
            allocate_buffer(MemLoc.UB, _NZ_FRAGMENT_ELEMS, dtypes.uint8)
            for _ in range(_GATHER_CHUNKS)
        ]
        self.sparse_indices_ub_ring = RingBuffer(
            MemLoc.UB,
            dtypes.int32,
            make_layout((_KV_ROWS_PER_VECTOR,)),
            depth=2,
            data_format="nd",
        )
        # One full-width Q row per slot, double-buffered across queries.
        self.query_l1_ring = RingBuffer(
            MemLoc.L1,
            dtype,
            make_layout((_QUERY_HEAD_TILE_SIZE, _HEAD_DIM)),
            data_format="nz",
            depth=2,
        )
        self.kv_l1_rings = [
            RingBuffer(
                MemLoc.L1,
                dtypes.uint8,
                make_layout((_KV_SLOT_ELEMS,)),
                depth=_KV_RING_DEPTH,
                data_format="nd",
            )
        ]
        # Keep the QSMLA padding on both sides of the HiFloat8 P ring.
        p_padding_bytes = (
            _QUERY_HEAD_TILE_SIZE - self.aligned_head_count
        ) * _BASE_TILE_SIZE
        if p_padding_bytes:
            self.p_l1_padding_before = Buffer(
                MemLoc.L1,
                dtypes.uint8,
                make_layout((p_padding_bytes,)),
                data_format="nd",
            )
        self.bmm2_a_l1_ring = RingBuffer(
            MemLoc.L1,
            dtypes.uint8,
            make_layout((self.aligned_head_count * _BASE_TILE_SIZE,)),
            depth=2,
            data_format="nd",
        )
        if p_padding_bytes:
            self.p_l1_padding_after = Buffer(
                MemLoc.L1,
                dtypes.uint8,
                make_layout((p_padding_bytes,)),
                data_format="nd",
            )
        self.kv_l1_rings.append(
            RingBuffer(
                MemLoc.L1,
                dtypes.uint8,
                make_layout((_KV_SLOT_ELEMS,)),
                depth=_KV_RING_DEPTH,
                data_format="nd",
            )
        )
        self.l0a_ring = RingBuffer(
            MemLoc.L0A,
            dtype,
            make_layout((_BASE_TILE_SIZE, _QK_D_TILE)),
            depth=_L0A_RING_DEPTH,
            physical_layout=make_layout(
                (_QK_D_TILE // _NZ_COL, _BASE_TILE_SIZE // _NZ_ROW, _NZ_ROW, _NZ_COL),
                stride=(_BASE_TILE_SIZE * _NZ_COL, _NZ_FACE, _NZ_COL, 1),
            ),
            data_format="nz",
        )
        self.l0b_ring = [
            Buffer(
                MemLoc.L0B,
                self.dtype,
                make_layout((_QUERY_HEAD_TILE_SIZE, _QK_D_TILE)),
                physical_layout=make_layout(
                    (
                        _QK_D_TILE // _NZ_COL,
                        _QUERY_HEAD_TILE_SIZE // _NZ_ROW,
                        _NZ_ROW,
                        _NZ_COL,
                    ),
                    stride=(_QUERY_HEAD_TILE_SIZE * _NZ_COL, _NZ_FACE, _NZ_COL, 1),
                ),
                data_format="nz",
            )
            for _ in range(_Q_L0B_SLOTS + _PV_L0B_SLOTS)
        ]
        self.bmm2_res_l0c_ring = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.query_head_tile_size, _FP32_VECTOR_LENGTH)),
            depth=_D_F32_TILES,
            data_format="nz",
        )
        self.bmm1_res_l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.query_head_tile_size, _BASE_TILE_SIZE)),
            data_format="nz",
            depth=2,
        )
        self.cross_core_rings = {
            name: getattr(self, name) for name in ("bmm1_res_ub_ring", "bmm2_a_l1_ring")
        }

    def get_next_bmm1_res_ub(self, is_write):
        channel = self.cross_core_rings["bmm1_res_ub_ring"]
        return channel.next_write() if is_write else channel.next_read()

    def get_next_kv_l1_buffers(self, is_write):
        if is_write:
            return (self.kv_l1_rings[0].next_write(), self.kv_l1_rings[1].next_write())
        return (self.kv_l1_rings[0].next_read(), self.kv_l1_rings[1].next_read())

    def get_next_bmm2_res_ub_buffers(self, is_write):
        lower_d_buffer = (
            self.bmm2_res_ub_rings[0].next_write()
            if is_write
            else self.bmm2_res_ub_rings[0].next_read()
        )
        upper_d_buffer = (
            self.bmm2_res_ub_rings[1].next_write()
            if is_write
            else self.bmm2_res_ub_rings[1].next_read()
        )
        shape = (self.subblock_query_head_count, _RESULT_HALF_COLS)
        acc = make_layout(shape)
        partial = make_layout(shape, stride=(_PV_STRIDE, 1))
        return (
            from_tensor(lower_d_buffer, layout=acc),
            from_tensor(lower_d_buffer, layout=partial, offset=_PV_OFFSET_BYTES),
            from_tensor(upper_d_buffer, layout=acc),
            from_tensor(upper_d_buffer, layout=partial, offset=_PV_OFFSET_BYTES),
        )


class HighPerfQsmlaVec0Indices:
    def __init__(self, buffer_storage, batch_mode):
        self.buffer_storage = buffer_storage
        self.batch_mode = batch_mode

    @jit
    def init_vec0_buffers(self):
        for slot in range_constexpr(4):
            # VF gather initialization: zero each local 8-bit gather slot.
            with vf(mode="simd"):
                mask = rr.full_mask(elem_bits=_BITS_PER_BYTE)
                zero_reg = rr.vdups(0, dtypes.uint8, mask=mask)
                for i in range(_GATHER_ELEMS // _B8_VECTOR_LENGTH):
                    rr.vstore(
                        self.buffer_storage.kv_in_ub_bufs[slot],
                        i * _B8_VECTOR_LENGTH,
                        zero_reg,
                        mask,
                    )

    @jit
    def copy_in_sparse_indices(
        self,
        indices,
        query_row_idx,
        kv_tile_idx,
        valid_kv_length,
        sparse_index_stride,
        prior_query_tile_count,
        global_tile,
        target,
    ):
        kv_index_start = (
            kv_tile_idx * _BASE_TILE_SIZE + get_subblock_id() * _KV_ROWS_PER_VECTOR
        )
        remaining_kv_indices = valid_kv_length - kv_index_start
        valid_index_count = scalar_select(
            remaining_kv_indices > 0,
            scalar_select(
                remaining_kv_indices < _KV_ROWS_PER_VECTOR,
                remaining_kv_indices,
                _KV_ROWS_PER_VECTOR,
            ),
            0,
        )
        if valid_index_count > 0:
            index_row = indices[query_row_idx * sparse_index_stride:,].view(
                sparse_index_stride
            )  # fmt: skip
            mem_copy(
                target[0:valid_index_count,],
                index_row[kv_index_start: kv_index_start + valid_index_count,],
            )  # fmt: skip

    @jit
    def copy_in_sparse_kv(
        self,
        kv_gm,
        kv_base_row,
        global_tile,
        kv_half_idx,
        kv_len,
        chunk,
        valid_kv_length,
        stream_kv_tile_idx,
        kv_indices,
    ):
        valid_segment_kv_rows = scalar_select(
            valid_kv_length < kv_len, valid_kv_length, kv_len
        )
        remaining_kv_indices = (
            valid_segment_kv_rows
            - stream_kv_tile_idx * _BASE_TILE_SIZE
            - get_subblock_id() * _KV_ROWS_PER_VECTOR
        )
        valid_subblock_kv_rows = scalar_select(
            remaining_kv_indices > 0,
            scalar_select(
                remaining_kv_indices < _KV_ROWS_PER_VECTOR,
                remaining_kv_indices,
                _KV_ROWS_PER_VECTOR,
            ),
            0,
        )
        kv_row_start = (
            kv_half_idx * (_KV_ROWS_PER_VECTOR // 2) + chunk * _GATHER_TILE_ROWS
        )
        if valid_subblock_kv_rows >= kv_row_start + _GATHER_TILE_ROWS:
            self.copy_in_kv_rows(
                kv_gm,
                kv_base_row,
                kv_indices,
                kv_half_idx * _GATHER_CHUNKS + chunk,
                kv_row_start,
                valid_subblock_kv_rows,
                True,
            )
        else:
            self.copy_in_kv_rows(
                kv_gm,
                kv_base_row,
                kv_indices,
                kv_half_idx * _GATHER_CHUNKS + chunk,
                kv_row_start,
                valid_subblock_kv_rows,
                False,
            )

    @jit
    def issue_pair_dma(self, kv_bytes, dst, base, stride, pair):
        row_bytes = _HEAD_DIM * _INPUT_BYTES
        src = from_tensor(
            kv_bytes,
            offset=base,
            layout=make_layout((2, row_bytes), stride=(stride, 1)),
        )
        mem_copy(
            tile_slice(dst, (2, row_bytes), (pair, 0)),
            src,
            options=copy_options(l2_cache_ctl=1),
        )

    @jit
    def linear_pair(self, indices, pair, kv_base_row):
        first = dtypes.int64(dtypes.uint32(indices[pair * 2]))
        second = dtypes.int64(dtypes.uint32(indices[pair * 2 + 1]))
        if const_expr(self.batch_mode == _BATCH_MODE_SINGLE):
            return min(first, second) * _HEAD_DIM, (
                max(first, second) - min(first, second)
            ) * _HEAD_DIM
        lower = min(first, second)
        return (kv_base_row + lower) * _HEAD_DIM, (
            max(first, second) - lower
        ) * _HEAD_DIM

    @jit
    def copy_in_kv_rows(
        self,
        kv_gm,
        kv_base_row,
        kv_indices,
        kv_buffer_idx,
        kv_row_start,
        valid_subblock_kv_rows,
        is_full_gather_chunk,
    ):
        if const_expr(is_full_gather_chunk):
            # Read the eight pairs before issuing any dependent MTE2 copy.
            first_pair = kv_row_start // 2
            dst = self.buffer_storage.kv_in_ub_bufs[kv_buffer_idx].view(
                _GATHER_TILE_ROWS, _HEAD_DIM
            )
            kv_bytes = kv_gm.view(dtypes.uint8).view(kv_gm.shape[0] * _INPUT_BYTES)
            indices = kv_indices
            base0, step0 = self.linear_pair(indices, first_pair + 0, kv_base_row)
            base1, step1 = self.linear_pair(indices, first_pair + 1, kv_base_row)
            base2, step2 = self.linear_pair(indices, first_pair + 2, kv_base_row)
            base3, step3 = self.linear_pair(indices, first_pair + 3, kv_base_row)
            base4, step4 = self.linear_pair(indices, first_pair + 4, kv_base_row)
            base5, step5 = self.linear_pair(indices, first_pair + 5, kv_base_row)
            base6, step6 = self.linear_pair(indices, first_pair + 6, kv_base_row)
            base7, step7 = self.linear_pair(indices, first_pair + 7, kv_base_row)
            self.issue_pair_dma(kv_bytes, dst, base0, step0, 0)
            self.issue_pair_dma(kv_bytes, dst, base1, step1, 1)
            self.issue_pair_dma(kv_bytes, dst, base2, step2, 2)
            self.issue_pair_dma(kv_bytes, dst, base3, step3, 3)
            self.issue_pair_dma(kv_bytes, dst, base4, step4, 4)
            self.issue_pair_dma(kv_bytes, dst, base5, step5, 5)
            self.issue_pair_dma(kv_bytes, dst, base6, step6, 6)
            self.issue_pair_dma(kv_bytes, dst, base7, step7, 7)
        else:
            for i in range(_GATHER_PAIRS):
                kv_row = kv_row_start + i * 2
                first_kv_index = dtypes.int32(-1)
                second_kv_index = dtypes.int32(-1)
                if kv_row < valid_subblock_kv_rows:
                    first_kv_index = kv_indices[kv_row]
                if kv_row + 1 < valid_subblock_kv_rows:
                    second_kv_index = kv_indices[kv_row + 1]
                if first_kv_index >= 0 and second_kv_index >= 0:
                    first_index = dtypes.int64(dtypes.uint32(first_kv_index))
                    second_index = dtypes.int64(dtypes.uint32(second_kv_index))
                    if const_expr(self.batch_mode == _BATCH_MODE_SINGLE):
                        first_kv_row = first_index
                        second_kv_row = second_index
                    else:
                        first_kv_row = kv_base_row + first_index
                        second_kv_row = kv_base_row + second_index
                    lower_kv_row = scalar_select(
                        first_kv_row < second_kv_row, first_kv_row, second_kv_row
                    )
                    higher_kv_row = scalar_select(
                        first_kv_row < second_kv_row, second_kv_row, first_kv_row
                    )
                    src = kv_gm.view(
                        dtypes.uint64(math.prod(kv_gm.shape)) // _HEAD_DIM, _HEAD_DIM
                    )
                    dst = self.buffer_storage.kv_in_ub_bufs[kv_buffer_idx].view(
                        _GATHER_TILE_ROWS, _HEAD_DIM
                    )
                    mem_copy(
                        tile_slice(dst, (2, _HEAD_DIM), (i, 0)),
                        (
                            tile_slice(src, (1, _HEAD_DIM), (lower_kv_row, 0)).view(
                                1, _HEAD_DIM
                            ),
                            tile_slice(src, (1, _HEAD_DIM), (higher_kv_row, 0)).view(
                                1, _HEAD_DIM
                            ),
                        ),
                        options=copy_options(l2_cache_ctl=1),
                    )
                elif first_kv_index >= 0 or second_kv_index >= 0:
                    valid_kv_index = scalar_select(
                        first_kv_index >= 0, first_kv_index, second_kv_index
                    )
                    if not const_expr(self.batch_mode == _BATCH_MODE_SINGLE):
                        valid_kv_index = kv_base_row + valid_kv_index
                    mem_copy(
                        tile_slice(
                            self.buffer_storage.kv_in_ub_bufs[kv_buffer_idx].view(
                                _GATHER_TILE_ROWS, _HEAD_DIM
                            ),
                            (1, _HEAD_DIM),
                            (2 * i, 0),
                        ),
                        tile_slice(
                            kv_gm.view(
                                dtypes.uint64(math.prod(kv_gm.shape)) // _HEAD_DIM,
                                _HEAD_DIM,
                            ),
                            (1, _HEAD_DIM),
                            (valid_kv_index, 0),
                        ),
                        options=copy_options(l2_cache_ctl=1),
                    )

    @jit
    def pa_scalar_element_offset(
        self,
        logical_row,
        block_table,
        batch_idx,
        page_size,
        block_table_width,
        page_stride_elements: cannbotdsl.Constexpr[int],
    ):
        logical_row = scalar_select(logical_row > 0, logical_row, dtypes.int64(0))
        physical_page = dtypes.int64(
            block_table[batch_idx * block_table_width + logical_row // page_size]
        )
        return (
            physical_page * dtypes.int64(page_stride_elements)
            + (logical_row % page_size) * _HEAD_DIM
        )

    @jit
    def copy_in_pa_scalar_sparse_kv(
        self,
        kv_gm,
        sparse_indices_gm,
        block_table_gm,
        query_row_idx,
        batch_idx,
        kv_half_idx,
        chunk,
        valid_kv_length,
        stream_kv_tile_idx,
        sparse_index_stride,
        page_size,
        page_stride_elements: cannbotdsl.Constexpr[int],
        block_table_width,
    ):
        fragment_start = (
            stream_kv_tile_idx * _BASE_TILE_SIZE
            + get_subblock_id() * _KV_ROWS_PER_VECTOR
            + kv_half_idx * (_KV_ROWS_PER_VECTOR // 2)
            + chunk * _GATHER_TILE_ROWS
        )
        dst = self.buffer_storage.kv_in_ub_bufs[chunk].view(
            _GATHER_TILE_ROWS, _HEAD_DIM
        )
        for pair in range(_GATHER_PAIRS):
            first = dtypes.int64(-1)
            second = dtypes.int64(-1)
            index = fragment_start + pair * 2
            if index < valid_kv_length:
                logical = dtypes.int64(
                    sparse_indices_gm[query_row_idx * sparse_index_stride + index]
                )
                first = self.pa_scalar_element_offset(
                    logical,
                    block_table_gm,
                    batch_idx,
                    page_size,
                    block_table_width,
                    page_stride_elements,
                )
            if index + 1 < valid_kv_length:
                logical = dtypes.int64(
                    sparse_indices_gm[query_row_idx * sparse_index_stride + index + 1]
                )
                second = self.pa_scalar_element_offset(
                    logical,
                    block_table_gm,
                    batch_idx,
                    page_size,
                    block_table_width,
                    page_stride_elements,
                )
            if first >= 0 and second >= 0:
                # Preserve the vector path's pair ordering. Individual DMAs
                # also cover duplicate rows and strides beyond a DMA stride field.
                lower = scalar_select(first < second, first, second)
                higher = scalar_select(first < second, second, first)
                mem_copy(
                    tile_slice(dst, (1, _HEAD_DIM), (pair * 2, 0)),
                    kv_gm[lower : lower + _HEAD_DIM,].view(1, _HEAD_DIM),
                    options=copy_options(l2_cache_ctl=1),
                )
                mem_copy(
                    tile_slice(dst, (1, _HEAD_DIM), (pair * 2 + 1, 0)),
                    kv_gm[higher : higher + _HEAD_DIM,].view(1, _HEAD_DIM),
                    options=copy_options(l2_cache_ctl=1),
                )
            elif first >= 0 or second >= 0:
                offset = scalar_select(first >= 0, first, second)
                mem_copy(
                    tile_slice(dst, (1, _HEAD_DIM), (pair * 2, 0)),
                    kv_gm[offset : offset + _HEAD_DIM,].view(1, _HEAD_DIM),
                    options=copy_options(l2_cache_ctl=1),
                )

    @jit
    def copy_in_pa_scalar_dense_kv(
        self,
        kv_gm,
        block_table_gm,
        batch_idx,
        kv_half_idx,
        chunk,
        valid_kv_length,
        stream_kv_tile_idx,
        ori_kv_start_row,
        page_size,
        page_stride_elements: cannbotdsl.Constexpr[int],
        block_table_width,
    ):
        fragment_start = (
            stream_kv_tile_idx * _BASE_TILE_SIZE
            + get_subblock_id() * _KV_ROWS_PER_VECTOR
            + kv_half_idx * (_KV_ROWS_PER_VECTOR // 2)
            + chunk * _GATHER_TILE_ROWS
        )
        remaining = valid_kv_length - fragment_start
        valid_rows = scalar_select(
            remaining > 0,
            scalar_select(remaining < _GATHER_TILE_ROWS, remaining, _GATHER_TILE_ROWS),
            0,
        )
        copied = dtypes.int64(0)
        dst = self.buffer_storage.kv_in_ub_bufs[
            kv_half_idx * _GATHER_CHUNKS + chunk
        ].view(_GATHER_TILE_ROWS, _HEAD_DIM)
        while copied < valid_rows:
            logical = ori_kv_start_row + fragment_start + copied
            offset = self.pa_scalar_element_offset(
                logical,
                block_table_gm,
                batch_idx,
                page_size,
                block_table_width,
                page_stride_elements,
            )
            page_rows = page_size - logical % page_size
            copy_rows = scalar_select(
                page_rows < valid_rows - copied, page_rows, valid_rows - copied
            )
            mem_copy(
                dst[copied : copied + copy_rows, None],
                kv_gm[offset : offset + copy_rows * _HEAD_DIM,].view(
                    copy_rows, _HEAD_DIM
                ),
                options=copy_options(l2_cache_ctl=1),
            )
            copied = copied + copy_rows

    @jit
    def copy_in_dense_kv(
        self,
        kv_gm,
        kv_base_row,
        kv_half_idx,
        kv_len,
        chunk,
        valid_kv_length,
        stream_kv_tile_idx,
        ori_kv_start_row,
    ):
        valid_segment_rows = scalar_select(
            valid_kv_length < kv_len, valid_kv_length, kv_len
        )
        subblock_start = (
            stream_kv_tile_idx * _BASE_TILE_SIZE
            + get_subblock_id() * _KV_ROWS_PER_VECTOR
            + kv_half_idx * (_KV_ROWS_PER_VECTOR // 2)
            + chunk * _GATHER_TILE_ROWS
        )
        remaining = valid_segment_rows - subblock_start
        valid_rows = scalar_select(
            remaining > 0,
            scalar_select(
                remaining < _GATHER_TILE_ROWS,
                remaining,
                _GATHER_TILE_ROWS,
            ),
            0,
        )
        if valid_rows > 0:
            source_start = kv_base_row + ori_kv_start_row + subblock_start
            source = kv_gm.view(dtypes.uint64(math.prod(kv_gm.shape)) // _HEAD_DIM, _HEAD_DIM)[
                source_start: source_start + valid_rows,
                0:_HEAD_DIM,
            ]  # fmt: skip
            mem_copy(
                self.buffer_storage.kv_in_ub_bufs[
                    kv_half_idx * _GATHER_CHUNKS + chunk
                ].view(_GATHER_TILE_ROWS, _HEAD_DIM)[
                    0:valid_rows,
                    0:_HEAD_DIM,
                ],
                source,
                options=copy_options(l2_cache_ctl=1),
            )

    @jit
    def convert_kv_nd_to_nz_full(self, chunk, src_slot):
        source = self.buffer_storage.kv_in_ub_bufs[src_slot]
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=_BITS_PER_BYTE)
            for kv_row in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(_GATHER_TILE_ROWS),
                dtypes.int32(1),
                unroll=1,
            ):
                for d_vector in range_constexpr(_HEAD_DIM // _B8_VECTOR_LENGTH):
                    value = rr.vload(
                        source, kv_row * _HEAD_DIM + d_vector * _B8_VECTOR_LENGTH
                    )
                    rr.vstore_strided(
                        self.buffer_storage.kv_out_ub_bufs[chunk],
                        d_vector * _NZ_VECTOR_STRIDE + kv_row * _NZ_COL,
                        value,
                        mask,
                        block_stride=_NZ_PADDED_ROWS,
                        repeat_stride=0,
                    )

    @jit
    def convert_kv_nd_to_nz_tail(self, chunk, valid_rows, src_slot):
        source = self.buffer_storage.kv_in_ub_bufs[src_slot]
        padded_rows = _GATHER_TILE_ROWS
        # VF layout conversion: restage gathered KV rows into the padded NZ fragment.
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=_BITS_PER_BYTE)
            for kv_row in cannbotdsl.range(
                dtypes.int32(0), dtypes.int32(valid_rows), dtypes.int32(1), unroll=1
            ):
                for d_vector in range_constexpr(_HEAD_DIM // _B8_VECTOR_LENGTH):
                    value = rr.vload(
                        source, kv_row * _HEAD_DIM + d_vector * _B8_VECTOR_LENGTH
                    )
                    rr.vstore_strided(
                        self.buffer_storage.kv_out_ub_bufs[chunk],
                        d_vector * _NZ_VECTOR_STRIDE + kv_row * _NZ_COL,
                        value,
                        mask,
                        block_stride=_NZ_PADDED_ROWS,
                        repeat_stride=0,
                    )
            zero = rr.vdups(0, dtypes.uint8, mask=mask)
            for kv_row in cannbotdsl.range(
                dtypes.int32(valid_rows),
                dtypes.int32(padded_rows),
                dtypes.int32(1),
                unroll=1,
            ):
                for d_vector in range_constexpr(_HEAD_DIM // _B8_VECTOR_LENGTH):
                    rr.vstore_strided(
                        self.buffer_storage.kv_out_ub_bufs[chunk],
                        d_vector * _NZ_VECTOR_STRIDE + kv_row * _NZ_COL,
                        zero,
                        mask,
                        block_stride=_NZ_PADDED_ROWS,
                        repeat_stride=0,
                    )

    @jit
    def clear_kv_fragment_padding(self, chunk, valid_rows):
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=_BITS_PER_BYTE)
            zero = rr.vdups(0, dtypes.uint8, mask=mask)
            for row in range(valid_rows, _GATHER_TILE_ROWS):
                for d_vector in range_constexpr(_HEAD_DIM // _B8_VECTOR_LENGTH):
                    rr.vstore(
                        self.buffer_storage.kv_in_ub_bufs[chunk],
                        row * _HEAD_DIM + d_vector * _B8_VECTOR_LENGTH,
                        zero,
                        mask,
                    )


class HighPerfQsmlaVector:
    def __init__(self, buffer_storage):
        self.buffer_storage = buffer_storage
        self.subblock_query_head_count = buffer_storage.subblock_query_head_count

    @jit
    def init_softmax_from_sinks(self, active_query_idx, continuation):
        # Only the first FD split includes the sink.
        with vf(mode="simd"):
            mask, _ = rr.update_mask(
                self.subblock_query_head_count, elem_bits=_F32_BITS
            )
            offset = active_query_idx % 2 * _FP32_VECTOR_LENGTH
            continued = rr.vges(
                rr.vdups(dtypes.int32(continuation), dtypes.int32), 1, mask=mask
            )
            maximum = rr.vselect(
                rr.vdups(_F32_MIN, dtypes.float32),
                rr.vload(self.buffer_storage.sinks_ub),
                cond_mask=continued,
            )
            total = rr.vselect(
                rr.vdups(0.0, dtypes.float32),
                rr.vdups(1.0, dtypes.float32),
                cond_mask=continued,
            )
            rr.vstore(self.buffer_storage.softmax_max_ub, offset, maximum, mask)
            rr.vstore(self.buffer_storage.softmax_sum_ub, offset, total, mask)

    @jit
    def init_empty_output_buffers(self, return_softmax_lse):
        active_heads = self.subblock_query_head_count
        if const_expr(
            self.buffer_storage.lower_head_count != self.buffer_storage.upper_head_count
        ):
            active_heads = scalar_select(
                get_subblock_id() == 0,
                self.buffer_storage.lower_head_count,
                self.buffer_storage.upper_head_count,
            )
        with vf(mode="simd"):
            mask_fp16 = rr.full_mask(elem_bits=_F16_BITS)
            zero_reg = rr.vdups(0.0, dtypes.bfloat16, mask=mask_fp16)
            for i in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(_ZERO_TILE_HEADS * (_HEAD_DIM // _FP16_VECTOR_LENGTH)),
                dtypes.int32(1),
                unroll=1,
            ):
                rr.vstore(
                    self.buffer_storage.zero_attention_out_ub,
                    i * _FP16_VECTOR_LENGTH,
                    zero_reg,
                    mask_fp16,
                )
            if return_softmax_lse:
                lse_mask, _ = rr.update_mask(active_heads, elem_bits=_F32_BITS)
                empty_lse = rr.vdups(0.0, dtypes.float32, mask=lse_mask)
                rr.vstore(
                    self.buffer_storage.zero_softmax_lse_ub, 0, empty_lse, lse_mask
                )
        # These ordinary UB buffers are tracked by automatic buffer synchronization.

    @jit
    def copy_out_empty_query(
        self,
        attention_out_gm,
        softmax_lse_gm,
        const_info,
        query_row_idx,
        head_start,
        valid_head_count,
    ):
        if valid_head_count > 0:
            # Reuse a 16-head zero tile for two consecutive output slices.
            for head in range_constexpr(
                _QUERY_HEAD_TILE_SIZE // _VECTOR_SUBBLOCKS // _ZERO_TILE_HEADS
            ):
                if valid_head_count > head * _ZERO_TILE_HEADS:
                    n = min(
                        valid_head_count - head * _ZERO_TILE_HEADS, _ZERO_TILE_HEADS
                    )
                    pos = (
                        dtypes.int64(query_row_idx) * const_info.num_heads_q
                        + dtypes.int64(head_start)
                        + head * _ZERO_TILE_HEADS
                    ) * _HEAD_DIM
                    mem_copy(
                        attention_out_gm[pos : pos + n * _HEAD_DIM,],
                        self.buffer_storage.zero_attention_out_ub[0 : n * _HEAD_DIM,],
                        options=copy_options(l2_cache_ctl=_KV_COPY_L2_CACHE_CONTROL),
                    )
            if const_info.return_softmax_lse:
                lse_start = dtypes.int64(
                    query_row_idx
                ) * const_info.num_heads_q + dtypes.int64(head_start)
                lse_stop = lse_start + dtypes.int64(valid_head_count)
                mem_copy(
                    softmax_lse_gm[lse_start:lse_stop,],
                    self.buffer_storage.zero_softmax_lse_ub[0:valid_head_count,],
                )

    @jit
    def dn_load2(
        self,
        scores,
        column,
        scale,
        mask,
        rows,
        lane_col,
        tail: cannbotdsl.Constexpr[bool],
    ):
        # One contiguous FP32 register holds two KV positions across all 32 heads.
        value = rr.vload(scores, column * self.subblock_query_head_count)
        value = rr.vmuls(value, scale, mask=mask)
        if const_expr(tail):
            left = rr.vdups(dtypes.int32(rows - column), dtypes.int32)
            valid = rr.vgt(left, lane_col, mask=mask)
            value = rr.vselect(
                value, rr.vdups(_F32_MIN, dtypes.float32), cond_mask=valid
            )
        return value

    @jit
    def dn_exp8(
        self,
        scores,
        column,
        scale,
        anchor,
        mask,
        prob,
        rows,
        lane_col,
        tail: cannbotdsl.Constexpr[bool],
    ):
        # Interleave two groups of four to reuse the exact P packing and reduction.
        a = self.dn_load2(scores, column, scale, mask, rows, lane_col, tail)
        b = self.dn_load2(scores, column + 2, scale, mask, rows, lane_col, tail)
        c = self.dn_load2(scores, column + 4, scale, mask, rows, lane_col, tail)
        d = self.dn_load2(scores, column + 6, scale, mask, rows, lane_col, tail)
        # DN probabilities, two tokens x 32 heads per packed store.
        e0 = rr.vexp_sub(a, anchor, mask=mask)
        p0 = rr.vcast(
            rr.vmuls(e0, _PROBABILITY_SCALE, mask=mask),
            dtypes.hifloat8,
            mask=mask,
            rounding=rr.RoundingMode.RNA,
            reg_layout=rr.RegLayout.ZERO,
        )
        rr.vstore_pack(
            prob,
            (column + 0) * 32,
            rr.vreinterpret_lanes(p0, dtypes.uint32),
            mask,
            pack_mode="b32_to_b8",
        )
        e1 = rr.vexp_sub(b, anchor, mask=mask)
        p1 = rr.vcast(
            rr.vmuls(e1, _PROBABILITY_SCALE, mask=mask),
            dtypes.hifloat8,
            mask=mask,
            rounding=rr.RoundingMode.RNA,
            reg_layout=rr.RegLayout.ZERO,
        )
        rr.vstore_pack(
            prob,
            (column + 2) * 32,
            rr.vreinterpret_lanes(p1, dtypes.uint32),
            mask,
            pack_mode="b32_to_b8",
        )
        e2 = rr.vexp_sub(c, anchor, mask=mask)
        p2 = rr.vcast(
            rr.vmuls(e2, _PROBABILITY_SCALE, mask=mask),
            dtypes.hifloat8,
            mask=mask,
            rounding=rr.RoundingMode.RNA,
            reg_layout=rr.RegLayout.ZERO,
        )
        rr.vstore_pack(
            prob,
            (column + 4) * 32,
            rr.vreinterpret_lanes(p2, dtypes.uint32),
            mask,
            pack_mode="b32_to_b8",
        )
        e3 = rr.vexp_sub(d, anchor, mask=mask)
        p3 = rr.vcast(
            rr.vmuls(e3, _PROBABILITY_SCALE, mask=mask),
            dtypes.hifloat8,
            mask=mask,
            rounding=rr.RoundingMode.RNA,
            reg_layout=rr.RegLayout.ZERO,
        )
        rr.vstore_pack(
            prob,
            (column + 6) * 32,
            rr.vreinterpret_lanes(p3, dtypes.uint32),
            mask,
            pack_mode="b32_to_b8",
        )
        x0, x1 = rr.vinterleave(e0, e2)
        x2, x3 = rr.vinterleave(e1, e3)
        partial = rr.vadd(
            rr.vadd(x0, x1, mask=mask), rr.vadd(x2, x3, mask=mask), mask=mask
        )
        left, right = rr.vdeinterleave(partial, partial)
        return rr.vadd(left, right, mask=mask)

    @jit
    def compute_vec1_softmax(
        self,
        active_query_idx,
        kv_tile_idx,
        scale,
        update: cannbotdsl.Constexpr[bool],
        is_full_kv_tile: cannbotdsl.Constexpr[bool],
        bmm1_res_ub,
        vec1_res_ub,
        valid_tile_kv_rows,
        short_tile: cannbotdsl.Constexpr[bool],
    ):
        # FIXP writes DN [128, 32]. Traverse N first with all 32 heads in SIMD lanes.
        state = active_query_idx % 2 * _FP32_VECTOR_LENGTH
        max_ub = self.buffer_storage.softmax_max_ub
        sum_ub = self.buffer_storage.softmax_sum_ub
        prob = vec1_res_ub
        rows = valid_tile_kv_rows
        tail = not is_full_kv_tile
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            heads, _ = rr.update_mask(self.subblock_query_head_count, elem_bits=32)
            lane = rr.varange(0, dtypes.uint32)
            lane_col = rr.vreinterpret(rr.vshr(lane, 5, mask=mask), dtypes.int32)
            a = rr.vdups(_F32_MIN, dtypes.float32)
            b = rr.vdups(_F32_MIN, dtypes.float32)
            c0 = rr.vdups(_F32_MIN, dtypes.float32)
            c1 = rr.vdups(_F32_MIN, dtypes.float32)
            for i in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(8 if const_expr(short_tile) else 16),
                dtypes.int32(1),
                unroll=1,
            ):
                x0 = self.dn_load2(
                    bmm1_res_ub, i * 4 + 0, scale, mask, rows, lane_col, tail
                )
                a = rr.vmax(a, x0, mask=mask)
                x1 = self.dn_load2(
                    bmm1_res_ub, i * 4 + 2, scale, mask, rows, lane_col, tail
                )
                b = rr.vmax(b, x1, mask=mask)
                x2 = self.dn_load2(
                    bmm1_res_ub,
                    i * 4 + 0 + (32 if const_expr(short_tile) else 64),
                    scale,
                    mask,
                    rows,
                    lane_col,
                    tail,
                )
                c0 = rr.vmax(c0, x2, mask=mask)
                x3 = self.dn_load2(
                    bmm1_res_ub,
                    i * 4 + 2 + (32 if const_expr(short_tile) else 64),
                    scale,
                    mask,
                    rows,
                    lane_col,
                    tail,
                )
                c1 = rr.vmax(c1, x3, mask=mask)
            both = rr.vmax(
                rr.vmax(a, b, mask=mask), rr.vmax(c0, c1, mask=mask), mask=mask
            )
            swapped = rr.vgather_reg(
                both, rr.vbitwise_xor(lane, rr.vdups(32, dtypes.uint32), mask=mask)
            )
            updated = rr.vmax(both, swapped, mask=mask)
            if const_expr(update):
                old_max = rr.vload(max_ub, state)
                old_sum = rr.vload(sum_ub, state)
                updated = rr.vmax(updated, old_max, mask=mask)
                rr.vmem_bar("vld_vst")
            rr.vstore(max_ub, state, updated, heads)
            repeat = rr.vbitwise_and(lane, rr.vdups(31, dtypes.uint32), mask=mask)
            anchor = rr.vgather_reg(updated, repeat)
            part0 = rr.vdups(0.0, dtypes.float32)
            part1 = rr.vdups(0.0, dtypes.float32)
            part2 = rr.vdups(0.0, dtypes.float32)
            part3 = rr.vdups(0.0, dtypes.float32)
            for j in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(2 if const_expr(short_tile) else 4),
                dtypes.int32(1),
                unroll=4,
            ):
                c = j * 32
                s0 = self.dn_exp8(
                    bmm1_res_ub, c + 0, scale, anchor, mask, prob, rows, lane_col, tail
                )
                s1 = self.dn_exp8(
                    bmm1_res_ub, c + 8, scale, anchor, mask, prob, rows, lane_col, tail
                )
                s2 = self.dn_exp8(
                    bmm1_res_ub, c + 16, scale, anchor, mask, prob, rows, lane_col, tail
                )
                s3 = self.dn_exp8(
                    bmm1_res_ub, c + 24, scale, anchor, mask, prob, rows, lane_col, tail
                )
                part3 = part2
                part2 = part1
                part1 = part0
                part0 = rr.vadd(
                    rr.vadd(s0, s1, mask=mask), rr.vadd(s2, s3, mask=mask), mask=mask
                )
            total = rr.vadd(part1, part0, mask=mask)
            if const_expr(not short_tile):
                total = rr.vadd(rr.vadd(part3, part2, mask=mask), total, mask=mask)
            if const_expr(update):
                alpha = rr.vexp_sub(old_max, updated, mask=mask)
                rr.vstore(
                    self.buffer_storage.softmax_rescale_ub,
                    active_query_idx % 2 * _BASE_TILE_SIZE
                    + kv_tile_idx % 2 * _FP32_VECTOR_LENGTH,
                    alpha,
                    heads,
                )
                total = rr.vadd(rr.vmul(alpha, old_sum, mask=mask), total, mask=mask)
            rr.vstore(sum_ub, state, total, heads)

    @jit
    def finalize_vec1_softmax_state(self, active_query_idx):
        # ComputeLseVF leaves the original FP32 sum for FlashUpdateLastNew.
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=_F32_BITS)
            softmax_state_offset = active_query_idx % 2 * _FP32_VECTOR_LENGTH
            softmax_max_reg = rr.vload(
                self.buffer_storage.softmax_max_ub, softmax_state_offset
            )
            softmax_sum_reg = rr.vload(
                self.buffer_storage.softmax_sum_ub, softmax_state_offset
            )
            softmax_lse_reg = rr.vadd(
                rr.vlog(softmax_sum_reg, mask=mask), softmax_max_reg, mask=mask
            )
            rr.vstore(
                self.buffer_storage.softmax_max_ub,
                softmax_state_offset,
                softmax_lse_reg,
                mask,
            )

    @jit
    def compute_vec2_attention_out(
        self,
        active_query_idx,
        kv_tile_idx,
        is_first_tile,
        is_last_tile,
        attention_acc_ub,
        bmm2_res_ub,
        attention_out_ub,
        v_scale,
        prev_scale,
        first_merge: cannbotdsl.Constexpr[bool],
        partial: cannbotdsl.Constexpr[bool] = False,
    ):
        # VF output update: accumulate PV tiles, then normalize and pack the final result.
        active_heads = self.subblock_query_head_count
        if const_expr(
            self.buffer_storage.lower_head_count != self.buffer_storage.upper_head_count
        ):
            active_heads = scalar_select(
                get_subblock_id() == 0,
                self.buffer_storage.lower_head_count,
                self.buffer_storage.upper_head_count,
            )
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=_F32_BITS)
            for query_head_row in cannbotdsl.range(
                dtypes.int32(0), dtypes.int32(active_heads), dtypes.int32(1), unroll=1
            ):
                rescale_factor_reg = rr.vdups(1.0, dtypes.float32)
                softmax_sum_reg = rr.vdups(1.0, dtypes.float32)
                if const_expr(not is_first_tile):
                    rescale_factor_reg = rr.vload_broadcast(
                        self.buffer_storage.softmax_rescale_ub,
                        active_query_idx % 2 * _BASE_TILE_SIZE
                        + kv_tile_idx % 2 * _FP32_VECTOR_LENGTH
                        + query_head_row,
                    )
                if const_expr(is_last_tile):
                    softmax_sum_reg = rr.vload_broadcast(
                        self.buffer_storage.softmax_sum_ub,
                        active_query_idx % 2 * _FP32_VECTOR_LENGTH + query_head_row,
                    )
                for d_vector_tile in range_constexpr(
                    _RESULT_HALF_COLS // _FP32_VECTOR_LENGTH
                ):
                    output_element_offset = (
                        query_head_row * _RESULT_HALF_COLS
                        + d_vector_tile * _FP32_VECTOR_LENGTH
                    )
                    if const_expr(is_first_tile):
                        output_reg = rr.vload(attention_acc_ub, output_element_offset)
                        output_reg = rr.vmuls(output_reg, v_scale, mask=mask)
                    else:
                        # FlashUpdateNew: apply alpha before the first historical descale.
                        previous = rr.vload(attention_acc_ub, output_element_offset)
                        previous = rr.vmul(rescale_factor_reg, previous, mask=mask)
                        output_reg = rr.vload(
                            bmm2_res_ub,
                            query_head_row * _PV_STRIDE
                            + d_vector_tile * _FP32_VECTOR_LENGTH,
                        )
                        output_reg = rr.vmuls(output_reg, v_scale, mask=mask)
                        if const_expr(first_merge):
                            previous = rr.vmuls(previous, prev_scale, mask=mask)
                        output_reg = rr.vadd(previous, output_reg, mask=mask)
                    if const_expr(is_last_tile):
                        output_reg = rr.vdiv(output_reg, softmax_sum_reg, mask=mask)
                        if const_expr(partial):
                            rr.vstore(
                                attention_acc_ub,
                                output_element_offset,
                                output_reg,
                                mask,
                            )
                        else:
                            output_reg = rr.vmuls(
                                output_reg, _INVERSE_PROBABILITY_SCALE, mask=mask
                            )
                            packed_output_reg = rr.vcast(
                                output_reg,
                                dtypes.bfloat16,
                                mask=mask,
                                rounding=rr.RoundingMode.RNA,
                            )
                            rr.vstore_pack(
                                attention_out_ub,
                                query_head_row * _RESULT_HALF_COLS
                                + d_vector_tile * _FP32_VECTOR_LENGTH,
                                packed_output_reg,
                                mask,
                                pack_mode="b32_to_b16",
                            )
                    else:
                        rr.vstore(
                            attention_acc_ub,
                            output_element_offset,
                            output_reg,
                            mask,
                        )

    @jit
    def stage_partial_ms(
        self,
        fd_slot,
        active_query_idx,
        h0,
        valid_head_count,
        workspace,
        num_heads_q,
        cube_core_count,
    ):
        if valid_head_count > 0:
            stats_base = 2 * cube_core_count * num_heads_q * _HEAD_DIM + fd_slot * 128
            state_base = active_query_idx % 2 * _FP32_VECTOR_LENGTH
            mem_copy(
                workspace[stats_base + h0 : stats_base + h0 + valid_head_count,],
                self.buffer_storage.softmax_max_ub[
                    state_base : state_base + valid_head_count,
                ],
            )
            mem_copy(
                workspace[
                    stats_base + 64 + h0 : stats_base + 64 + h0 + valid_head_count,
                ],
                self.buffer_storage.softmax_sum_ub[
                    state_base : state_base + valid_head_count,
                ],
            )

    @jit
    def stage_partial_o(
        self,
        fd_slot,
        h0,
        valid_head_count,
        d_half_idx,
        attention_acc_ub,
        workspace,
        num_heads_q,
    ):
        if valid_head_count > 0:
            base = (fd_slot * num_heads_q + h0) * _HEAD_DIM
            mem_copy(
                workspace[base : base + valid_head_count * _HEAD_DIM,].view(
                    valid_head_count, _HEAD_DIM
                )[0:valid_head_count, d_half_idx * 256 : (d_half_idx + 1) * 256],
                attention_acc_ub[0:valid_head_count, 0:256],
            )

    def setup_fd_reduce_buffers(self):
        # FD merge storage is allocated only after the global publication
        # barrier and UB rewind, matching the former reducer's lifetime.
        self.stats = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((72, 128)), depth=1
        )
        self.landing = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((16, _HEAD_DIM)), depth=2
        )
        self.acc = Buffer(MemLoc.UB, dtypes.float32, make_layout((16, _HEAD_DIM)))
        self.out = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((16, _HEAD_DIM)))
        self.maximum = Buffer(MemLoc.UB, dtypes.float32, make_layout((64,)))
        self.total = Buffer(MemLoc.UB, dtypes.float32, make_layout((64,)))
        self.weights = Buffer(MemLoc.UB, dtypes.float32, make_layout((72, 64)))
        self.lse = Buffer(MemLoc.UB, dtypes.float32, make_layout((64,)))

    @jit
    def _fd_init_acc(self, heads):
        with vf(mode="simd"):
            mask, _ = rr.update_mask(heads, elem_bits=32)
            rr.vstore(self.maximum, 0, rr.vdups(_F32_MIN, dtypes.float32), mask)
            rr.vstore(self.total, 0, rr.vdups(0.0, dtypes.float32), mask)

    @jit
    def _fd_acc_max_save(self, stats, part, heads):
        with vf(mode="simd"):
            mask, _ = rr.update_mask(heads, elem_bits=32)
            value = rr.vload(stats, part * 128)
            rr.vstore(
                self.maximum,
                0,
                rr.vmax(rr.vload(self.maximum), value, mask=mask),
                mask,
            )
            rr.vstore(self.weights, part * 64, value, mask)

    @jit
    def _fd_acc_sum(self, stats, part, heads):
        with vf(mode="simd"):
            mask, _ = rr.update_mask(heads, elem_bits=32)
            maximum = rr.vload(self.weights, part * 64)
            delta = rr.vsub(maximum, rr.vload(self.maximum), mask=mask)
            weight = rr.vmul(
                rr.vload(stats, part * 128 + 64), rr.vexp(delta, mask=mask), mask=mask
            )
            rr.vstore(
                self.total,
                0,
                rr.vadd(rr.vload(self.total), weight, mask=mask),
                mask,
            )
            rr.vstore(self.weights, part * 64, weight, mask)

    @jit
    def _fd_acc_full(self, landing, part, heads, first: cannbotdsl.Constexpr[bool]):
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            for row in range(heads):
                denominator = rr.vload_broadcast(self.total, row)
                weight = rr.vdiv(
                    rr.vload_broadcast(self.weights, part * 64 + row),
                    denominator,
                    mask=mask,
                )
                for col in range_constexpr(8):
                    offset = row * _HEAD_DIM + col * 64
                    value = rr.vmul(weight, rr.vload(landing, offset), mask=mask)
                    if const_expr(not first):
                        value = rr.vadd(rr.vload(self.acc, offset), value, mask=mask)
                    rr.vstore(self.acc, offset, value, mask)

    @jit
    def _fd_finalize_output(self, heads, return_softmax_lse):
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            for row in range(heads):
                for col in range_constexpr(8):
                    offset = row * _HEAD_DIM + col * 64
                    packed = rr.vcast(
                        rr.vmuls(
                            rr.vload(self.acc, offset),
                            _INVERSE_PROBABILITY_SCALE,
                            mask=mask,
                        ),
                        dtypes.bfloat16,
                        mask=mask,
                        rounding=rr.RoundingMode.RNA,
                    )
                    rr.vstore_pack(
                        self.out, offset, packed, mask, pack_mode="b32_to_b16"
                    )
            if return_softmax_lse:
                rows, _ = rr.update_mask(heads, elem_bits=32)
                value = rr.vadd(
                    rr.vlog(rr.vload(self.total), mask=rows),
                    rr.vload(self.maximum),
                    mask=rows,
                )
                empty = rr.veqs(rr.vload(self.maximum), _F32_MIN, mask=rows)
                inf = rr.vreinterpret(
                    rr.vdups(_F32_POS_INF_BITS, dtypes.uint32), dtypes.float32
                )
                rr.vstore(
                    self.lse,
                    0,
                    rr.vselect(inf, value, cond_mask=empty),
                    rows,
                )

    @jit
    def fd_reduce(
        self, workspace, output, lse, info, query, slot0, parts, head0, head_count
    ):
        stats_base = (
            2 * info.cube_core_count * info.num_heads_q * _HEAD_DIM + slot0 * 128
        )
        # Arbitrary metadata head starts land at UB offset zero, preserving DMA alignment.
        for offset in range(0, head_count, 16):
            heads = min(dtypes.int64(16), head_count - offset)
            h0 = head0 + offset
            target = self.stats.next_write()
            source = workspace[stats_base : stats_base + parts * 128,].view(parts, 128)
            mem_copy(target[0:parts, 0:heads], source[0:parts, h0 : h0 + heads])
            mem_copy(
                target[0:parts, 64 : 64 + heads],
                source[0:parts, 64 + h0 : 64 + h0 + heads],
            )
            stats = self.stats.next_read()
            self._fd_init_acc(heads)
            for part in range(parts):
                self._fd_acc_max_save(stats, part, heads)
            for part in range(parts):
                self._fd_acc_sum(stats, part, heads)
            base = (slot0 * info.num_heads_q + h0) * _HEAD_DIM
            landing = self.landing.next_write()
            mem_copy(
                landing[0:heads, 0:_HEAD_DIM],
                workspace[base : base + heads * _HEAD_DIM,].view(heads, _HEAD_DIM),
            )
            self._fd_acc_full(self.landing.next_read(), dtypes.int64(0), heads, True)
            for part in range(1, parts):
                base = ((slot0 + part) * info.num_heads_q + h0) * _HEAD_DIM
                landing = self.landing.next_write()
                mem_copy(
                    landing[0:heads, 0:_HEAD_DIM],
                    workspace[base : base + heads * _HEAD_DIM,].view(heads, _HEAD_DIM),
                )
                self._fd_acc_full(self.landing.next_read(), part, heads, False)
            self._fd_finalize_output(heads, info.return_softmax_lse)
            base = (query * info.num_heads_q + h0) * _HEAD_DIM
            mem_copy(
                output[base : base + heads * _HEAD_DIM,].view(heads, _HEAD_DIM),
                self.out[0:heads, 0:_HEAD_DIM],
            )
            if info.return_softmax_lse:
                base = query * info.num_heads_q + h0
                mem_copy(lse[base : base + heads,], self.lse[0:heads,])


class HighPerfQsmlaMatmul:
    def __init__(self, buffer_storage):
        (
            self.buffer_storage,
            self.query_head_tile_size,
            self.subblock_query_head_count,
        ) = (
            buffer_storage,
            buffer_storage.query_head_tile_size,
            buffer_storage.subblock_query_head_count,
        )

    @jit
    def copy_q_gm_to_l1(self, q, query_row_idx, num_heads_q):
        query_heads = q[query_row_idx * num_heads_q * _HEAD_DIM:,].view(
            num_heads_q, _HEAD_DIM
        )  # fmt: skip
        front = self.buffer_storage.query_l1_ring.next_write()
        mem_copy(
            front[0:num_heads_q, 0:_HEAD_DIM],
            query_heads[0:num_heads_q, 0:_HEAD_DIM],
            options=copy_options(l2_cache_ctl=_KV_COPY_L2_CACHE_CONTROL),
        )
        return front

    @jit
    def iterate_bmm2(
        self,
        kv_tile_idx,
        aligned_rows,
        kv_lower_rows_l1,
        kv_upper_rows_l1,
        bmm2_a_l1,
        attention_acc_lower_d_ub,
        bmm2_res_lower_d_ub,
        attention_acc_upper_d_ub,
        bmm2_res_upper_d_ub,
    ):
        set_mmad_direction("n")
        lower = scalar_select(aligned_rows < 64, aligned_rows, 64)
        upper = scalar_select(aligned_rows > 64, aligned_rows - 64, 0)
        l0_a = self.buffer_storage.l0a_ring.next_write()
        for d_tile in range_constexpr(_D_F32_TILES):
            l0_b = self.buffer_storage.l0b_ring[_Q_L0B_SLOTS + d_tile % _PV_L0B_SLOTS]
            mem_copy(
                view_nz(l0_b, 64, lower),
                get_nz_column_tile(kv_lower_rows_l1, 64, d_tile)[0:lower, 0:64].permute(
                    1, 0
                ),
            )
            # Preserve one upper-ring transaction; a dummy K group is never
            # consumed by MMAD when aligned_rows <= 64.
            upper_copy_rows = scalar_select(upper > 0, upper, 32)
            mem_copy(
                from_tensor(
                    l0_b,
                    layout=make_layout((64, upper_copy_rows)),
                    offset=64 * 64 * _INPUT_BYTES,
                    data_format="nz",
                ),
                get_nz_column_tile(kv_upper_rows_l1, 64, d_tile)[
                    0:upper_copy_rows, 0:64
                ].permute(1, 0),
            )
            if const_expr(d_tile == 0):
                mem_copy(
                    view_nz(l0_a, self.query_head_tile_size, aligned_rows),
                    view_nz(bmm2_a_l1, _BASE_TILE_SIZE, self.query_head_tile_size)[
                        0:aligned_rows, 0:64
                    ].permute(1, 0),
                )
            pv_partial_l0c = self.buffer_storage.bmm2_res_l0c_ring.next_write()
            pv_partial_l0c = matmul(
                pv_partial_l0c,
                view_nz(l0_a, self.query_head_tile_size, aligned_rows),
                view_nz(l0_b, 64, aligned_rows),
                init=True,
                unit_flag=_MMAD_FINAL_UNIT_FLAG,
            )
            if const_expr(d_tile >= _D_F32_TILES // 2):
                acc_target, pv_target = (
                    attention_acc_upper_d_ub,
                    bmm2_res_upper_d_ub,
                )
            else:
                acc_target, pv_target = (attention_acc_lower_d_ub, bmm2_res_lower_d_ub)
            if kv_tile_idx == 0:
                target = tile_slice(
                    acc_target,
                    (self.subblock_query_head_count, _FP32_VECTOR_LENGTH),
                    (0, d_tile % _PV_TILES_PER_HALF),
                )
                mem_copy(
                    target,
                    pv_partial_l0c.partition(dim=0),
                    options=copy_options(unit_flag=_MMAD_FINAL_UNIT_FLAG),
                )
            else:
                target = tile_slice(
                    pv_target,
                    (self.subblock_query_head_count, _FP32_VECTOR_LENGTH),
                    (0, d_tile % _PV_TILES_PER_HALF),
                )
                mem_copy(
                    target,
                    pv_partial_l0c.partition(dim=0),
                    options=copy_options(unit_flag=_MMAD_FINAL_UNIT_FLAG),
                )

    @jit
    def iterate_bmm1(
        self,
        kv_lower_rows_l1,
        kv_upper_rows_l1,
        query_l1,
        aligned_rows,
        valid_rows,
        load_q: cannbotdsl.Constexpr[bool],
    ):
        set_mmad_direction("n")
        lower = scalar_select(aligned_rows < 64, aligned_rows, 64)
        upper = scalar_select(aligned_rows > 64, aligned_rows - 64, 0)
        # Accumulate K @ Q.T in [KV, head] order, then publish the same slot to FIXP.
        score_l0c = self.buffer_storage.bmm1_res_l0c.next_write()
        score = view_nz(score_l0c, valid_rows, self.query_head_tile_size)
        for d_tile in range_constexpr(_Q_L0B_SLOTS):
            l0_b = self.buffer_storage.l0b_ring[d_tile]
            if const_expr(load_q):
                mem_copy(
                    get_bmm1_tail_operand(
                        l0_b, self.query_head_tile_size, self.query_head_tile_size, 0
                    ),
                    tile_slice(
                        view_nz(query_l1, _QUERY_HEAD_TILE_SIZE, _HEAD_DIM),
                        (_QUERY_HEAD_TILE_SIZE, _QK_D_TILE),
                        (0, d_tile),
                    )[0 : self.query_head_tile_size, 0:_QK_D_TILE],
                )
            l0_a = self.buffer_storage.l0a_ring.next_write()
            mem_copy(
                get_bmm1_tail_operand(l0_a, lower, aligned_rows, 0),
                tile_slice(
                    view_nz(kv_lower_rows_l1, 64, _HEAD_DIM),
                    (64, _QK_D_TILE),
                    (0, d_tile),
                )[0:lower, 0:_QK_D_TILE],
            )
            # Both AIV producers publish every tile. Consume the upper ring even
            # when R <= 64; its 16-row dummy load lands beyond the live L0A extent.
            upper_copy_rows = scalar_select(upper > 0, upper, 16)
            upper_row_start = scalar_select(upper > 0, 64, aligned_rows * 4)
            mem_copy(
                get_bmm1_tail_operand(
                    l0_a, upper_copy_rows, aligned_rows, upper_row_start
                ),
                tile_slice(
                    view_nz(kv_upper_rows_l1, 64, _HEAD_DIM),
                    (64, _QK_D_TILE),
                    (0, d_tile),
                )[0:upper_copy_rows, 0:_QK_D_TILE],
            )
            score = matmul(
                score,
                view_nz(l0_a, valid_rows, _QK_D_TILE),
                view_nz(l0_b, self.query_head_tile_size, _QK_D_TILE),
                init=d_tile == 0,
                unit_flag=_MMAD_FINAL_UNIT_FLAG if d_tile == _Q_L0B_SLOTS - 1 else 2,
            )

        return score


@datastruct
class HighPerfQsmlaConstInfo:
    # Runtime scalar parameters passed to the kernel.
    query_row_count: dtypes.int32
    ori_kv_capacity: dtypes.int32
    cmp_kv_capacity: dtypes.int32
    cmp_sparse_index_width: dtypes.int32
    has_cmp_topk_length: dtypes.int32
    num_heads_q: dtypes.int32
    has_sink: dtypes.int32
    return_softmax_lse: dtypes.int32
    ori_sparse_index_width: dtypes.int32
    ori_win_left: dtypes.int32
    ori_win_right: dtypes.int32
    has_ori_topk_length: dtypes.int32
    has_seqused_ori_kv: dtypes.int32
    has_seqused_cmp_kv: dtypes.int32
    has_cmp: dtypes.int32
    batch_mode: dtypes.int32
    batch_count: dtypes.int32
    query_rows_per_batch: dtypes.int32
    cube_core_count: dtypes.int32
    has_seqused_q: dtypes.int32
    ori_mask_mode: dtypes.int32
    cmp_mask_mode: dtypes.int32
    cmp_ratio: dtypes.int32
    is_ori_dense: dtypes.int32
    kv_mode: dtypes.int32
    ori_page_size: dtypes.int32
    cmp_page_size: dtypes.int32
    ori_page_stride_rows: dtypes.int32
    cmp_page_stride_rows: dtypes.int32
    ori_page_stride_elems: dtypes.int64
    cmp_page_stride_elems: dtypes.int64
    ori_page_stride_byte_low: dtypes.uint32
    ori_page_stride_byte_high: dtypes.uint32
    cmp_page_stride_byte_low: dtypes.uint32
    cmp_page_stride_byte_high: dtypes.uint32
    ori_block_table_width: dtypes.int32
    cmp_block_table_width: dtypes.int32
    pa_group_rows: dtypes.int32
    pa_ori_window: dtypes.int32
    pa_cmp_window: dtypes.int32
    ori_page_size_reciprocal: dtypes.uint32
    cmp_page_size_reciprocal: dtypes.uint32
    ori_page_size_log2: dtypes.int32
    cmp_page_size_log2: dtypes.int32
    ori_page_size_is_power_of_two: dtypes.int32
    cmp_page_size_is_power_of_two: dtypes.int32
    softmax_scale: dtypes.float32


@jit
def get_metadata_task_count(
    metadata_gm, seqused_q_gm, cu_seqlens_q, const_info, fd_end=0
):
    base = get_block_idx() * _METADATA_STRIDE
    count = dtypes.int64(0)
    if dtypes.int32(metadata_gm[base]) != 0:
        first_batch = dtypes.int64(metadata_gm[base + 1])
        first_query = dtypes.int64(metadata_gm[base + 2])
        last_batch = dtypes.int64(metadata_gm[base + _METADATA_LAST_BATCH])
        last_query = dtypes.int64(metadata_gm[base + _METADATA_LAST_QUERY])
        last_query = last_query + scalar_select(fd_end > 0, 1, 0)
        # The exclusive end can be the (B, 0) sentinel.
        batch_stop = scalar_select(
            last_batch < const_info.batch_count, last_batch + 1, const_info.batch_count
        )
        for batch_idx in range(first_batch, batch_stop):
            q_length = dtypes.int64(const_info.query_rows_per_batch)
            if const_info.batch_mode == _BATCH_MODE_TND:
                q_length = dtypes.int64(
                    cu_seqlens_q[batch_idx + 1] - cu_seqlens_q[batch_idx]
                )
            begin = scalar_select(batch_idx == first_batch, first_query, 0)
            end = scalar_select(batch_idx == last_batch, last_query, q_length)
            count = count + scalar_select(end > begin, end - begin, 0)
    return count


@jit
def get_metadata_task_context(
    metadata_gm,
    seqused_q_gm,
    cu_seqlens_q,
    const_info,
    metadata_task_idx,
    fd_end=0,
):
    """Resolve one metadata task without rescanning its entire batch range.

    Uniform packed Q normally hits the checked arithmetic estimate. Ragged Q,
    including repeated prefixes for empty batches, falls back to binary search.
    The estimate is never accepted without checking its actual prefix interval.
    """
    base = get_block_idx() * _METADATA_STRIDE
    query_row_idx = dtypes.int64(0)
    batch_result = dtypes.int64(0)
    query_pos_result = dtypes.int64(0)
    valid_q_result = dtypes.int64(0)
    found = dtypes.int64(0)
    if dtypes.int32(metadata_gm[base]) != 0:
        first_batch = dtypes.int64(metadata_gm[base + 1])
        first_query = dtypes.int64(metadata_gm[base + 2])
        last_batch = dtypes.int64(metadata_gm[base + _METADATA_LAST_BATCH])
        last_query = dtypes.int64(metadata_gm[base + _METADATA_LAST_QUERY])
        last_query = last_query + scalar_select(fd_end > 0, 1, 0)
        if const_info.batch_mode == _BATCH_MODE_TND:
            range_start = dtypes.int64(cu_seqlens_q[first_batch]) + first_query
            range_end = dtypes.int64(cu_seqlens_q[const_info.batch_count])
            if last_batch < const_info.batch_count:
                last_base = dtypes.int64(cu_seqlens_q[last_batch])
                last_length = dtypes.int64(cu_seqlens_q[last_batch + 1]) - last_base
                range_end = last_base + scalar_select(
                    last_query < last_length, last_query, last_length
                )
            candidate_row = range_start + metadata_task_idx
            if metadata_task_idx >= 0:
                if candidate_row < range_end:
                    final_batch = scalar_select(
                        last_batch < const_info.batch_count,
                        last_batch,
                        dtypes.int64(const_info.batch_count) - 1,
                    )
                    selected_batch = first_batch
                    selected_base = dtypes.int64(cu_seqlens_q[first_batch])
                    selected_end = dtypes.int64(cu_seqlens_q[first_batch + 1])
                    if first_batch < final_batch:
                        prefix_start = dtypes.int64(cu_seqlens_q[0])
                        prefix_end = dtypes.int64(cu_seqlens_q[const_info.batch_count])
                        average_span = (
                            prefix_end - prefix_start
                        ) // const_info.batch_count
                        average_span = scalar_select(average_span > 0, average_span, 1)
                        guess = (candidate_row - prefix_start) // average_span
                        guess = scalar_select(guess < first_batch, first_batch, guess)
                        guess = scalar_select(guess > final_batch, final_batch, guess)
                        selected_batch = guess
                        selected_base = dtypes.int64(cu_seqlens_q[guess])
                        selected_end = dtypes.int64(cu_seqlens_q[guess + 1])
                        if (
                            candidate_row < selected_base
                            or candidate_row >= selected_end
                        ):
                            low = first_batch
                            high = final_batch
                            while low < high:
                                middle = (low + high) // 2
                                middle_end = dtypes.int64(cu_seqlens_q[middle + 1])
                                if middle_end <= candidate_row:
                                    low = middle + 1
                                else:
                                    high = middle
                            selected_batch = low
                            selected_base = dtypes.int64(cu_seqlens_q[low])
                            selected_end = dtypes.int64(cu_seqlens_q[low + 1])
                    query_row_idx = candidate_row
                    batch_result = selected_batch
                    query_pos_result = candidate_row - selected_base
                    valid_q_result = selected_end - selected_base
                    if const_info.has_seqused_q != 0:
                        valid_q_result = dtypes.int64(seqused_q_gm[selected_batch])
                    found = dtypes.int64(1)
        else:
            rows_per_batch = dtypes.int64(const_info.query_rows_per_batch)
            range_start = first_batch * rows_per_batch + first_query
            range_end = last_batch * rows_per_batch + scalar_select(
                last_query < rows_per_batch, last_query, rows_per_batch
            )
            candidate_row = range_start + metadata_task_idx
            if metadata_task_idx >= 0:
                if candidate_row < range_end:
                    selected_batch = candidate_row // rows_per_batch
                    query_row_idx = candidate_row
                    batch_result = selected_batch
                    query_pos_result = candidate_row - selected_batch * rows_per_batch
                    valid_q_result = rows_per_batch
                    if const_info.has_seqused_q != 0:
                        valid_q_result = dtypes.int64(seqused_q_gm[selected_batch])
                    found = dtypes.int64(1)
    return query_row_idx, batch_result, query_pos_result, valid_q_result, found


@jit
def get_batch_kv_context(cu_seqlens_ori_kv, cu_seqlens_cmp_kv, const_info, batch_idx):
    ori_kv_base_row = batch_idx * const_info.ori_kv_capacity
    cmp_kv_base_row = batch_idx * const_info.cmp_kv_capacity
    ori_kv_length = dtypes.int64(const_info.ori_kv_capacity)
    cmp_kv_length = dtypes.int64(const_info.cmp_kv_capacity)
    if const_info.kv_mode == _KV_MODE_PA:
        # PA batches share physical storage.  The page-table row selects the
        # logical batch, so no linear KV prefix is applied.
        ori_kv_base_row = dtypes.int64(0)
        cmp_kv_base_row = dtypes.int64(0)
    elif const_info.batch_mode == _BATCH_MODE_TND:
        ori_kv_base_row = dtypes.int64(cu_seqlens_ori_kv[batch_idx])
        ori_kv_length = dtypes.int64(cu_seqlens_ori_kv[batch_idx + 1]) - ori_kv_base_row
        if const_info.has_cmp != 0:
            cmp_kv_base_row = dtypes.int64(cu_seqlens_cmp_kv[batch_idx])
            cmp_kv_length = (
                dtypes.int64(cu_seqlens_cmp_kv[batch_idx + 1]) - cmp_kv_base_row
            )
    if const_info.has_cmp == 0:
        cmp_kv_base_row = dtypes.int64(0)
        cmp_kv_length = dtypes.int64(0)
    return ori_kv_base_row, cmp_kv_base_row, ori_kv_length, cmp_kv_length


@jit
def clamp_kv_length(requested, capacity):
    return scalar_select(
        requested > 0, scalar_select(requested < capacity, requested, capacity), 0
    )


@jit
def effective_kv_length(capacity, used_lengths, has_used_length, batch_idx):
    effective = capacity
    if has_used_length != 0:
        effective = clamp_kv_length(dtypes.int64(used_lengths[batch_idx]), capacity)
    return effective


@jit
def calc_sparse_query_kv_lengths(
    ori_topk_length_gm,
    cmp_topk_length_gm,
    seqused_ori_kv_gm,
    seqused_cmp_kv_gm,
    cmp_residual_kv_gm,
    cu_seqlens_ori_kv,
    cu_seqlens_cmp_kv,
    const_info,
    query_row_idx,
    batch_idx,
    query_seq_idx,
    valid_query_count,
):
    ori_kv_base_row, cmp_kv_base_row, ori_kv_length, cmp_kv_length = (
        get_batch_kv_context(
            cu_seqlens_ori_kv, cu_seqlens_cmp_kv, const_info, batch_idx
        )
    )
    ori_effective = ori_kv_length
    if const_info.has_seqused_ori_kv != 0:
        requested_ori = dtypes.int64(seqused_ori_kv_gm[batch_idx])
        ori_effective = scalar_select(
            requested_ori > 0,
            scalar_select(requested_ori < ori_kv_length, requested_ori, ori_kv_length),
            0,
        )
    cmp_effective = cmp_kv_length
    if const_info.has_cmp != 0 and const_info.has_seqused_cmp_kv != 0:
        requested_cmp_kv = dtypes.int64(seqused_cmp_kv_gm[batch_idx])
        cmp_effective = scalar_select(
            requested_cmp_kv > 0,
            scalar_select(
                requested_cmp_kv < cmp_kv_length, requested_cmp_kv, cmp_kv_length
            ),
            0,
        )

    ori_kv_start_row = dtypes.int64(0)
    ori_end = ori_effective
    if const_info.ori_mask_mode == _MASK_CAUSAL:
        ori_end = ori_effective - valid_query_count + query_seq_idx + 1
        ori_end = scalar_select(
            ori_end > 0,
            scalar_select(ori_end < ori_effective, ori_end, ori_effective),
            0,
        )
    if const_info.ori_mask_mode == _MASK_SLIDING_WINDOW:
        if const_info.ori_win_left >= 0:
            ori_kv_start_row = (
                ori_effective
                - valid_query_count
                + query_seq_idx
                - const_info.ori_win_left
            )
            ori_kv_start_row = scalar_select(
                ori_kv_start_row > 0,
                scalar_select(
                    ori_kv_start_row < ori_effective, ori_kv_start_row, ori_effective
                ),
                0,
            )
        if const_info.ori_win_right >= 0:
            ori_end = (
                ori_effective
                - valid_query_count
                + query_seq_idx
                + const_info.ori_win_right
                + 1
            )
            ori_end = scalar_select(
                ori_end > 0,
                scalar_select(ori_end < ori_effective, ori_end, ori_effective),
                0,
            )
    ori_valid_kv_length = scalar_select(
        ori_end > ori_kv_start_row, ori_end - ori_kv_start_row, 0
    )
    if const_info.is_ori_dense == 0:
        ori_valid_kv_length = scalar_select(
            ori_valid_kv_length < const_info.ori_sparse_index_width,
            ori_valid_kv_length,
            const_info.ori_sparse_index_width,
        )
        if const_info.has_ori_topk_length != 0:
            requested = dtypes.int64(ori_topk_length_gm[query_row_idx])
            ori_valid_kv_length = scalar_select(
                requested > 0,
                scalar_select(
                    ori_valid_kv_length < requested, ori_valid_kv_length, requested
                ),
                0,
            )

    cmp_valid_kv_length = dtypes.int64(0)
    if const_info.has_cmp != 0:
        cmp_limit = cmp_effective
        if const_info.cmp_mask_mode == _MASK_CAUSAL:
            restored = cmp_effective * const_info.cmp_ratio
            if const_info.cmp_ratio != 1:
                restored = restored + dtypes.int64(cmp_residual_kv_gm[batch_idx])
            cmp_limit = (
                restored - valid_query_count + query_seq_idx + 1
            ) // const_info.cmp_ratio
            cmp_limit = scalar_select(
                cmp_limit > 0,
                scalar_select(cmp_limit < cmp_effective, cmp_limit, cmp_effective),
                0,
            )
        cmp_valid_kv_length = scalar_select(
            cmp_limit < const_info.cmp_sparse_index_width,
            cmp_limit,
            const_info.cmp_sparse_index_width,
        )
        if const_info.has_cmp_topk_length != 0:
            requested_cmp = dtypes.int64(cmp_topk_length_gm[query_row_idx])
            cmp_valid_kv_length = scalar_select(
                requested_cmp > 0,
                scalar_select(
                    cmp_valid_kv_length < requested_cmp,
                    cmp_valid_kv_length,
                    requested_cmp,
                ),
                0,
            )
    ori_tiles = (ori_valid_kv_length + _BASE_TILE_SIZE - 1) // _BASE_TILE_SIZE
    return (
        ori_kv_base_row,
        cmp_kv_base_row,
        ori_kv_length,
        cmp_kv_length,
        ori_kv_start_row,
        ori_valid_kv_length,
        cmp_valid_kv_length,
        ori_tiles,
        ori_tiles + (cmp_valid_kv_length + _BASE_TILE_SIZE - 1) // _BASE_TILE_SIZE,
    )


@jit
def get_next_nonempty_metadata_task(
    ori_topk_length_gm,
    cmp_topk_length_gm,
    seqused_ori_kv_gm,
    seqused_cmp_kv_gm,
    cmp_residual_kv_gm,
    metadata_gm,
    seqused_q_gm,
    cu_seqlens_q,
    cu_seqlens_ori_kv,
    cu_seqlens_cmp_kv,
    const_info,
    metadata_task_idx,
    metadata_task_count,
    fd_start=0,
    fd_end=0,
):
    query_row_idx = dtypes.int64(0)
    batch_idx = dtypes.int64(0)
    ori_kv_base_row = dtypes.int64(0)
    cmp_kv_base_row = dtypes.int64(0)
    ori_kv_length = dtypes.int64(0)
    cmp_kv_length = dtypes.int64(0)
    ori_kv_start_row = dtypes.int64(0)
    ori_valid_kv_length = dtypes.int64(0)
    cmp_valid_kv_length = dtypes.int64(0)
    ori_tile_count = dtypes.int64(0)
    kv_tile_count = dtypes.int64(0)
    found = dtypes.int64(0)
    scan = scalar_select(metadata_task_idx < metadata_task_count, 1, 0)
    while scan != 0:
        query_row_idx, batch_idx, query_seq_idx, valid_query_count, context_found = (
            get_metadata_task_context(
                metadata_gm,
                seqused_q_gm,
                cu_seqlens_q,
                const_info,
                metadata_task_idx,
                fd_end,
            )
        )
        if context_found != 0 and query_seq_idx < valid_query_count:
            (
                ori_kv_base_row,
                cmp_kv_base_row,
                ori_kv_length,
                cmp_kv_length,
                ori_kv_start_row,
                ori_valid_kv_length,
                cmp_valid_kv_length,
                ori_tile_count,
                kv_tile_count,
            ) = calc_sparse_query_kv_lengths(
                ori_topk_length_gm,
                cmp_topk_length_gm,
                seqused_ori_kv_gm,
                seqused_cmp_kv_gm,
                cmp_residual_kv_gm,
                cu_seqlens_ori_kv,
                cu_seqlens_cmp_kv,
                const_info,
                query_row_idx,
                batch_idx,
                query_seq_idx,
                valid_query_count,
            )
        segment_begin = scalar_select(metadata_task_idx == 0, fd_start, 0)
        segment_end = kv_tile_count
        if metadata_task_idx + 1 == metadata_task_count and fd_end > 0:
            segment_end = min(segment_end, fd_end)
        kv_tile_count = max(dtypes.int64(0), segment_end - segment_begin)
        found = scalar_select(kv_tile_count > 0, 1, 0)
        if found == 0:
            metadata_task_idx = metadata_task_idx + 1
        scan = scalar_select(
            metadata_task_idx < metadata_task_count, scalar_select(found == 0, 1, 0), 0
        )
    return (
        metadata_task_idx,
        query_row_idx,
        batch_idx,
        ori_kv_base_row,
        cmp_kv_base_row,
        ori_kv_length,
        cmp_kv_length,
        ori_kv_start_row,
        ori_valid_kv_length,
        cmp_valid_kv_length,
        ori_tile_count,
        kv_tile_count,
        found,
    )


@kernel
class QuantSparseN64Kernel:
    # Coordinates Cube and Vector stages.

    def __init__(
        self,
        query_head_tile_size,
        dtype,
        batch_mode,
        kv_mode,
        is_ori_dense,
        pa_scalar=False,
        pa_offset_narrow=None,
    ):
        self.query_head_tile_size = query_head_tile_size
        self.dtype = dtype
        self.batch_mode = batch_mode
        self.segmented = kv_mode == _KV_MODE_PA_SEGMENTED
        self.kv_mode = _KV_MODE_PA if self.segmented else kv_mode
        self.is_ori_dense = is_ori_dense
        self.pa_scalar = pa_scalar
        self.pa_offset_narrow = pa_offset_narrow
        self.prefetch_offsets = (
            self.kv_mode == _KV_MODE_PA and not pa_scalar and bool(pa_offset_narrow)
        )

    def __call__(
        self,
        q: Tensor,
        ori_kv_gm: Tensor,
        cmp_kv_gm: Tensor,
        q_descale_gm: Tensor,
        ori_descale_gm: Tensor,
        cmp_descale_gm: Tensor,
        ori_sparse_indices_gm: Tensor,
        cmp_sparse_indices_gm: Tensor,
        ori_block_table_gm: Tensor,
        cmp_block_table_gm: Tensor,
        ori_kv_byte_offsets_gm: Tensor,
        cmp_kv_byte_offsets_gm: Tensor,
        ori_topk_length_gm: Tensor,
        cmp_topk_length_gm: Tensor,
        seqused_ori_kv_gm: Tensor,
        seqused_cmp_kv_gm: Tensor,
        cmp_residual_kv_gm: Tensor,
        metadata_gm: Tensor,
        seqused_q_gm: Tensor,
        cu_seqlens_q: Tensor,
        cu_seqlens_ori_kv: Tensor,
        cu_seqlens_cmp_kv: Tensor,
        sinks_gm: Tensor,
        attention_out_gm: Tensor,
        softmax_lse_gm: Tensor,
        const_info: HighPerfQsmlaConstInfo,
        fd_workspace_gm: Tensor,
    ):
        self.fd_start = dtypes.int64(0)
        self.fd_end = dtypes.int64(0)
        self.fd_first_row = dtypes.int64(-1)
        self.fd_last_row = dtypes.int64(-1)
        self.fd_first_slot = dtypes.int64(0)
        self.fd_query_rows = dtypes.int64(const_info.query_row_count)
        base = get_block_idx() * _METADATA_STRIDE
        self.fd_start = dtypes.int64(metadata_gm[base + 3])
        self.fd_end = dtypes.int64(metadata_gm[base + 6])
        self.fd_first_slot = dtypes.int64(metadata_gm[base + 7])
        first_b = dtypes.int64(metadata_gm[base + 1])
        last_b = dtypes.int64(metadata_gm[base + 4])
        self.fd_first_row = first_b * const_info.query_rows_per_batch + dtypes.int64(
            metadata_gm[base + 2]
        )
        self.fd_last_row = last_b * const_info.query_rows_per_batch + dtypes.int64(
            metadata_gm[base + 5]
        )
        if const_expr(self.batch_mode == _BATCH_MODE_TND):
            self.fd_first_row = dtypes.int64(cu_seqlens_q[first_b]) + dtypes.int64(
                metadata_gm[base + 2]
            )
            self.fd_last_row = dtypes.int64(cu_seqlens_q[last_b]) + dtypes.int64(
                metadata_gm[base + 5]
            )
        self.fd_workspace = fd_workspace_gm
        if const_expr(self.kv_mode == _KV_MODE_PA and not self.pa_scalar):
            self.init_pa_offset_buffers(const_info)
            if is_aic():
                cube_sync_intra_wait(PIPE.MTE1, _PA_SYNC_ID)
                cube_sync_intra_wait(
                    PIPE.MTE1, _PA_SYNC_ID + _PA_SECOND_VECTOR_SYNC_OFFSET
                )
                cube_sync_block_arrive(PIPE.MTE1, _PA_SYNC_ID, mode=2)
            else:
                self.calc_pa_offsets(
                    ori_sparse_indices_gm,
                    cmp_sparse_indices_gm,
                    ori_kv_byte_offsets_gm,
                    cmp_kv_byte_offsets_gm,
                    ori_block_table_gm,
                    cmp_block_table_gm,
                    ori_topk_length_gm,
                    cmp_topk_length_gm,
                    seqused_ori_kv_gm,
                    seqused_cmp_kv_gm,
                    cmp_residual_kv_gm,
                    metadata_gm,
                    seqused_q_gm,
                    cu_seqlens_q,
                    cu_seqlens_ori_kv,
                    cu_seqlens_cmp_kv,
                    const_info,
                )
            # Both AIV stores and the AIC relay are complete here. Reclaim the
            # allocator-owned PA arena before declaring main-pipeline storage.
            onchip_rewind(reset_sync_id=False)
        self.init_main_pipeline_buffers()
        if is_aic():
            self.process_cube(
                q.view(dtypes.hifloat8),
                ori_topk_length_gm,
                cmp_topk_length_gm,
                seqused_ori_kv_gm,
                seqused_cmp_kv_gm,
                cmp_residual_kv_gm,
                metadata_gm,
                seqused_q_gm,
                cu_seqlens_q,
                cu_seqlens_ori_kv,
                cu_seqlens_cmp_kv,
                const_info,
            )
        else:
            self.ori_v_scale = ori_descale_gm[0]
            self.cmp_v_scale = cmp_descale_gm[0]
            q_scale = const_info.softmax_scale * q_descale_gm[0]
            self.ori_score_scale = q_scale * self.ori_v_scale
            self.cmp_score_scale = q_scale * self.cmp_v_scale
            self.process_vector(
                ori_kv_gm,
                cmp_kv_gm,
                ori_sparse_indices_gm,
                cmp_sparse_indices_gm,
                ori_block_table_gm,
                cmp_block_table_gm,
                ori_kv_byte_offsets_gm,
                cmp_kv_byte_offsets_gm,
                ori_topk_length_gm,
                cmp_topk_length_gm,
                seqused_ori_kv_gm,
                seqused_cmp_kv_gm,
                cmp_residual_kv_gm,
                metadata_gm,
                seqused_q_gm,
                cu_seqlens_q,
                cu_seqlens_ori_kv,
                cu_seqlens_cmp_kv,
                sinks_gm,
                attention_out_gm,
                softmax_lse_gm,
                const_info,
            )
        # Every launched AIC/AIV observes the same metadata gate, including
        # disabled FA cores, before entering the global barrier.
        # AICPU packs FD records immediately after all launched FA records.
        fd_table_base = dtypes.int64(const_info.cube_core_count) * _METADATA_STRIDE
        if dtypes.int32(metadata_gm[fd_table_base]) != 0:
            global_sync_all()
            onchip_rewind(reset_sync_id=False)
            self.vector_block.setup_fd_reduce_buffers()
            if not is_aic():
                fd_base = (
                    fd_table_base
                    + (get_block_idx() * _VECTOR_SUBBLOCKS + get_subblock_id())
                    * _FD_METADATA_STRIDE
                )
                if dtypes.int32(metadata_gm[fd_base]) != 0:
                    batch = dtypes.int64(metadata_gm[fd_base + 1])
                    query = batch * const_info.query_rows_per_batch + dtypes.int64(
                        metadata_gm[fd_base + 2]
                    )
                    if const_info.batch_mode == _BATCH_MODE_TND:
                        query = dtypes.int64(cu_seqlens_q[batch]) + dtypes.int64(
                            metadata_gm[fd_base + 2]
                        )
                    self.vector_block.fd_reduce(
                        fd_workspace_gm,
                        attention_out_gm,
                        softmax_lse_gm,
                        const_info,
                        query,
                        dtypes.int64(metadata_gm[fd_base + 3]),
                        dtypes.int64(metadata_gm[fd_base + 4]),
                        dtypes.int64(metadata_gm[fd_base + 5]),
                        dtypes.int64(metadata_gm[fd_base + 6]),
                    )

    @jit
    def fd_slot_for_row(self, query_row):
        slot = dtypes.int64(-1)
        if query_row == self.fd_first_row and self.fd_start > 0:
            slot = self.fd_first_slot
        elif query_row == self.fd_last_row and self.fd_end > 0:
            slot = self.fd_first_slot + scalar_select(self.fd_start > 0, 1, 0)
        return slot

    @jit
    def fd_address_row(self, query_row):
        address_row = query_row
        slot = self.fd_slot_for_row(query_row)
        if slot >= 0:
            address_row = self.fd_query_rows + slot
        return address_row

    @jit
    def init_main_pipeline_buffers(self):
        # PA prepass UB is dead and rewound before these long-lived buffers exist.
        self.buffer_storage = HighPerfQsmlaStorage(self.dtype)
        self.cube_block = HighPerfQsmlaMatmul(self.buffer_storage)
        self.vec0_block = HighPerfQsmlaVec0Indices(self.buffer_storage, self.batch_mode)
        self.vector_block = HighPerfQsmlaVector(self.buffer_storage)
        self.run_info_delay_clock = Array(dtypes.int64, 1, init=[0])
        self.run_info_delay_active_query_idx = Array(dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_query_row_idx = Array(dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_kv_tile_idx = Array(dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_valid_kv_length = Array(dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_kv_tile_count = Array(dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_prior_query_tile_count = Array(
            dtypes.int64, _PIPELINE_SLOTS
        )
        self.run_info_delay_stream_kv_tile_idx = Array(dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_batch_idx = Array(dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_ori_kv_base_row = Array(dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_cmp_kv_base_row = Array(dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_ori_kv_length = Array(dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_cmp_kv_length = Array(dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_ori_kv_start_row = Array(dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_is_cmp = Array(dtypes.int64, _PIPELINE_SLOTS)

    @jit
    def init_pa_offset_buffers(self, const_info):
        if const_expr(self.is_ori_dense):
            self.pa_k1 = dtypes.int32(0)
            self.pa_b1 = dtypes.int32(0)
        else:
            self.pa_k1 = const_info.ori_sparse_index_width
            self.pa_b1 = const_info.ori_block_table_width
        self.pa_k2 = const_info.cmp_sparse_index_width
        self.pa_b2 = const_info.cmp_block_table_width
        self.pa_narrow, self.pa_rows = self.pa_offset_narrow, const_info.pa_group_rows
        self.pa_t1 = (self.pa_k1 + 127) // 128 * 128
        self.pa_t2 = (self.pa_k2 + 127) // 128 * 128
        self.pa_w1, self.pa_w2 = const_info.pa_ori_window, const_info.pa_cmp_window
        self.pa_bt1 = scalar_select(
            self.pa_k1 > 0, max(64, (self.pa_b1 + 7) // 8 * 8), 0
        )
        self.pa_bt2 = scalar_select(
            self.pa_k2 > 0, max(64, (self.pa_b2 + 7) // 8 * 8), 0
        )
        if const_expr(self.segmented):
            self.pa_bt1 = dtypes.int32(0)
            self.pa_bt2 = dtypes.int32(0)
            # Single-buffer the input and output in this specialization. Keep the
            # current page-table slice and translated page IDs in disjoint UB areas.
            self.page_slice = Buffer(
                MemLoc.UB, dtypes.int32, make_layout((_PA_PAGE_WINDOW,))
            )
            self.page_ids = Buffer(
                MemLoc.UB, dtypes.int32, make_layout((_PA_OUTPUT_ELEMS * 2,))
            )
        self.pa_i1 = self.pa_bt1 + self.pa_bt2
        self.pa_i2 = self.pa_i1 + (self.pa_rows * self.pa_w1 + 7) // 8 * 8
        self.pa_l1 = self.pa_i2 + (self.pa_rows * self.pa_w2 + 7) // 8 * 8
        self.pa_l2 = self.pa_l1 + 24
        self.pa_out_cols = (self.pa_w1 + 127) // 128 * 128 + (
            self.pa_w2 + 127
        ) // 128 * 128
        depth = 1 if self.segmented else _PA_DEPTH
        self.pa_input_ring = RingBuffer(
            MemLoc.UB, dtypes.int32, make_layout((1, _PA_INPUT_ELEMS)), depth=depth
        )
        self.pa_output_ring = RingBuffer(
            MemLoc.UB, dtypes.int64, make_layout((1, _PA_OUTPUT_ELEMS)), depth=depth
        )

    @jit
    def pa_group_context(self, task, end):
        qr, batch, qp, valid_q, found = get_metadata_task_context(
            self.pa_metadata,
            self.pa_seqused_q,
            self.pa_cu_q,
            self.pa_info,
            task,
            self.fd_end,
        )
        batch_end = (batch + 1) * self.pa_info.query_rows_per_batch
        if const_expr(self.batch_mode == _BATCH_MODE_TND):
            batch_end = dtypes.int64(self.pa_cu_q[batch + 1])
        nr = min(dtypes.int64(self.pa_rows), min(end - task, batch_end - qr))
        if self.fd_start > 0 or self.fd_end > 0:
            nr = dtypes.int64(1)
        return qr, batch, nr

    @jit
    def pa_load_group(self, task, end, col1=0, col2=0):
        first, batch, nr = self.pa_group_context(task, end)
        slot = self.pa_input_ring.next_write()
        if const_expr(not self.segmented):
            if self.pa_k1 != 0:
                mem_copy(
                    from_tensor(
                        _pa_input_view(slot, 0, self.pa_bt1),
                        layout=make_layout((1, self.pa_b1)),
                    ),
                    self.pa_bt_ori[batch * self.pa_b1 : (batch + 1) * self.pa_b1,].view(
                        1, self.pa_b1
                    ),
                )
            if self.pa_k2 != 0:
                mem_copy(
                    from_tensor(
                        _pa_input_view(slot, self.pa_bt1, self.pa_bt2),
                        layout=make_layout((1, self.pa_b2)),
                    ),
                    self.pa_bt_cmp[batch * self.pa_b2 : (batch + 1) * self.pa_b2,].view(
                        1, self.pa_b2
                    ),
                )
        # Copy contiguous index rows as a single GM-to-UB transfer.
        if self.pa_w1 == self.pa_k1 and self.pa_k1 != 0:
            mem_copy(
                from_tensor(
                    _pa_input_view(slot, self.pa_i1, self.pa_rows * self.pa_w1),
                    layout=make_layout((1, nr * self.pa_k1)),
                ),
                self.pa_idx_ori[first * self.pa_k1 : (first + nr) * self.pa_k1,].view(
                    1, nr * self.pa_k1
                ),
            )
        if self.pa_w2 == self.pa_k2 and self.pa_k2 != 0:
            mem_copy(
                from_tensor(
                    _pa_input_view(slot, self.pa_i2, self.pa_rows * self.pa_w2),
                    layout=make_layout((1, nr * self.pa_k2)),
                ),
                self.pa_idx_cmp[first * self.pa_k2 : (first + nr) * self.pa_k2,].view(
                    1, nr * self.pa_k2
                ),
            )
        if const_expr(self.is_ori_dense):
            self.pa_load_group_rows(slot, task, nr, col1, col2, True)
        elif self.pa_w1 == self.pa_k1 and self.pa_w2 == self.pa_k2:
            # The full-window indices were already loaded as one group.
            self.pa_load_group_rows(slot, task, nr, col1, col2, False)
        else:
            self.pa_load_group_rows(slot, task, nr, col1, col2, True)
        return nr

    @jit
    def pa_load_group_rows(
        self, slot, task, nr, col1, col2, copy_windows: cannbotdsl.Constexpr[bool]
    ):
        lens1 = _pa_input_view(slot, self.pa_l1, 24)
        lens2 = _pa_input_view(slot, self.pa_l2, 24)
        for row in cannbotdsl.range(
            dtypes.int32(0), dtypes.int32(nr), dtypes.int32(1), unroll=1
        ):
            qr, bi, qp, valid_q, found = get_metadata_task_context(
                self.pa_metadata,
                self.pa_seqused_q,
                self.pa_cu_q,
                self.pa_info,
                task + row,
                self.fd_end,
            )
            ov, cv = dtypes.int64(0), dtypes.int64(0)
            if found != 0 and qp < valid_q:
                ob, cb, ol, cl, begin, ov, cv, ot, kt = calc_sparse_query_kv_lengths(
                    self.pa_len_ori,
                    self.pa_len_cmp,
                    self.pa_used_ori,
                    self.pa_used_cmp,
                    self.pa_residual,
                    self.pa_cu_ori,
                    self.pa_cu_cmp,
                    self.pa_info,
                    qr,
                    bi,
                    qp,
                    valid_q,
                )
            n1 = max(dtypes.int64(0), min(dtypes.int64(self.pa_w1), ov - col1))
            n2 = max(dtypes.int64(0), min(dtypes.int64(self.pa_w2), cv - col2))
            # Native scalar UB stores stage effective (mask/window-clamped)
            # lengths, rather than incorrectly using raw topk_length alone.
            lens1[0, row] = dtypes.int32(n1)
            lens2[0, row] = dtypes.int32(n2)
            if const_expr(copy_windows):
                if self.pa_w1 != self.pa_k1:
                    count = min(
                        dtypes.int64(self.pa_w1), dtypes.int64(self.pa_k1) - col1
                    )
                    if n1 > 0:
                        mem_copy(
                            from_tensor(
                                _pa_input_view(
                                    slot, self.pa_i1 + row * self.pa_w1, self.pa_w1
                                ),
                                layout=make_layout((1, count)),
                            ),
                            self.pa_idx_ori[
                                qr * self.pa_k1 + col1 : qr * self.pa_k1 + col1 + count,
                            ].view(1, count),
                        )
                if self.pa_w2 != self.pa_k2:
                    count = min(
                        dtypes.int64(self.pa_w2), dtypes.int64(self.pa_k2) - col2
                    )
                    if n2 > 0:
                        mem_copy(
                            from_tensor(
                                _pa_input_view(
                                    slot, self.pa_i2 + row * self.pa_w2, self.pa_w2
                                ),
                                layout=make_layout((1, count)),
                            ),
                            self.pa_idx_cmp[
                                qr * self.pa_k2 + col2 : qr * self.pa_k2 + col2 + count,
                            ].view(1, count),
                        )

    @jit
    def pa_store_wide_pairs(self, out, offset, low, high, mask):
        # Compare the high words first. Subtract the two 64-bit addresses
        # with a borrow from the low word, then store [base64, stride64].
        even_lo, odd_lo = rr.vdeinterleave(low, low)
        even_hi, odd_hi = rr.vdeinterleave(high, high)
        base_hi = rr.vmin(even_hi, odd_hi, mask=mask)
        base_lo = rr.vmin(even_lo, odd_lo, mask=mask)
        base_lo = rr.vselect(
            even_lo, base_lo, cond_mask=rr.vgt(odd_hi, even_hi, mask=mask)
        )
        base_lo = rr.vselect(
            odd_lo, base_lo, cond_mask=rr.vgt(even_hi, odd_hi, mask=mask)
        )
        upper_lo = rr.vsub(rr.vadd(even_lo, odd_lo, mask=mask), base_lo, mask=mask)
        delta_lo = rr.vsub(upper_lo, base_lo, mask=mask)
        delta_hi = rr.vsub(rr.vmax(even_hi, odd_hi, mask=mask), base_hi, mask=mask)
        delta_hi = rr.vselect(
            rr.vsub(delta_hi, rr.vdups(1, dtypes.uint32), mask=mask),
            delta_hi,
            cond_mask=rr.vgt(base_lo, upper_lo, mask=mask),
        )
        lows, _ = rr.vinterleave(base_lo, delta_lo)
        highs, _ = rr.vinterleave(base_hi, delta_hi)
        rr.vstore_interleave(out, offset * 2, lows, highs)

    @jit
    def pa_page_and_offset(
        self,
        sp,
        lane,
        column0,
        row0,
        last,
        active,
        mask,
        page_size,
        reciprocal,
        shift_only: cannbotdsl.Constexpr[bool],
    ):
        column = rr.vmin(rr.vadds(lane, column0, mask=mask), last, mask=mask)
        source = rr.vadds(column, row0, mask=mask)
        raw = rr.vgather(sp, source, mask=active)
        logical = rr.vreinterpret(rr.vmaxs(raw, 0, mask=mask), dtypes.uint32)
        page = logical
        in_page = rr.vdups(0, dtypes.uint32, mask=mask)
        if const_expr(shift_only):
            page = rr.vshr(logical, _PA_SHIFT_PAGE_BITS, mask=mask)
            in_page = rr.vbitwise_and(
                logical,
                rr.vdups(_PA_SHIFT_PAGE_ROWS - 1, dtypes.uint32),
                mask=mask,
            )
        elif page_size != 1:
            unused, page = rr.vmull(
                logical,
                rr.vdups(reciprocal, dtypes.uint32),
                dtypes.uint32,
                mask=mask,
            )
            product = rr.vmuls(page, page_size, mask=mask)
            page = rr.vselect(
                rr.vsub(page, rr.vdups(1, dtypes.uint32), mask=mask),
                page,
                cond_mask=rr.vgt(product, logical, mask=mask),
            )
            in_page = rr.vsub(logical, rr.vmuls(page, page_size, mask=mask), mask=mask)
        return page, in_page

    @jit
    def map_page_slice(
        self,
        sp,
        lens,
        nr,
        width,
        cols,
        col0,
        page_size,
        reciprocal,
        begin,
        count,
        shift_only: cannbotdsl.Constexpr[bool],
    ):
        mask = rr.full_mask(elem_bits=32)
        lane = rr.varange(0, dtypes.uint32)
        for row in cannbotdsl.range(
            dtypes.int32(0), dtypes.int32(nr), dtypes.int32(1), unroll=1
        ):
            length = rr.vload_broadcast(lens, row)
            active = rr.vgts(length, 0, mask=mask)
            last = rr.vreinterpret(
                rr.vadds(rr.vmaxs(length, 1, mask=mask), -1, mask=mask), dtypes.uint32
            )
            for chunk in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32((width + 127) // 128),
                dtypes.int32(1),
                unroll=1,
            ):
                for part in range_constexpr(2):
                    page, in_page = self.pa_page_and_offset(
                        sp,
                        lane,
                        (chunk * 2 + part) * 64,
                        row * width,
                        last,
                        active,
                        mask,
                        page_size,
                        reciprocal,
                        shift_only,
                    )
                    local = rr.vsub(page, rr.vdups(begin, dtypes.uint32), mask=mask)
                    in_segment = rr.vgt(
                        rr.vdups(count, dtypes.uint32), local, mask=active
                    )
                    physical = rr.vgather(self.page_slice, local, mask=in_segment)
                    # Preserve pages resolved by earlier windows until both partners are ready.
                    rr.vstore(
                        self.page_ids,
                        row * cols + col0 + chunk * 128 + part * 64,
                        physical,
                        in_segment,
                    )

    @jit
    def translate_pages(
        self,
        sp,
        lens,
        nr,
        width,
        col0,
        size,
        reciprocal,
        table,
        batch,
        pages,
        used,
        has_used,
    ):
        limit = dtypes.int64(pages)
        if has_used != 0:
            limit = min(
                limit,
                (max(dtypes.int64(0), dtypes.int64(used[batch])) + size - 1) // size,
            )
        begin = dtypes.int64(0)
        while begin < limit:
            count = min(dtypes.int64(_PA_PAGE_WINDOW), limit - begin)
            first = batch * pages + begin
            mem_copy(self.page_slice[0:count,], table[first : first + count,])
            if size == _PA_SHIFT_PAGE_ROWS:
                with vf(mode="simd"):
                    self.map_page_slice(
                        sp,
                        lens,
                        nr,
                        width,
                        self.pa_out_cols,
                        col0,
                        size,
                        reciprocal,
                        begin,
                        count,
                        True,
                    )
            else:
                with vf(mode="simd"):
                    self.map_page_slice(
                        sp,
                        lens,
                        nr,
                        width,
                        self.pa_out_cols,
                        col0,
                        size,
                        reciprocal,
                        begin,
                        count,
                        False,
                    )
            begin = begin + _PA_PAGE_WINDOW

    @jit
    def translate_group(self, slot, batch, nr):
        if self.pa_k1 != 0:
            self.translate_pages(
                _pa_input_view(slot, self.pa_i1, self.pa_rows * self.pa_w1),
                _pa_input_view(slot, self.pa_l1, 24),
                nr,
                self.pa_w1,
                0,
                self.pa_info.ori_page_size,
                self.pa_info.ori_page_size_reciprocal,
                self.pa_bt_ori,
                batch,
                self.pa_b1,
                self.pa_used_ori,
                self.pa_info.has_seqused_ori_kv,
            )
        if self.pa_k2 != 0:
            self.translate_pages(
                _pa_input_view(slot, self.pa_i2, self.pa_rows * self.pa_w2),
                _pa_input_view(slot, self.pa_l2, 24),
                nr,
                self.pa_w2,
                (self.pa_w1 + 127) // 128 * 128,
                self.pa_info.cmp_page_size,
                self.pa_info.cmp_page_size_reciprocal,
                self.pa_bt_cmp,
                batch,
                self.pa_b2,
                self.pa_used_cmp,
                self.pa_info.has_seqused_cmp_kv,
            )

    @jit
    def pa_compute_side(
        self,
        sp,
        lens,
        bt,
        out,
        nr,
        width,
        cols,
        col0,
        page_size,
        reciprocal,
        page_stride_low,
        page_stride_high,
        narrow,
        shift_only: cannbotdsl.Constexpr[bool],
    ):
        mask = rr.full_mask(elem_bits=32)
        lane = rr.varange(0, dtypes.uint32)
        stride_low = rr.vdups(page_stride_low, dtypes.uint32)
        stride_high = rr.vdups(page_stride_high, dtypes.uint32)
        for row in cannbotdsl.range(
            dtypes.int32(0), dtypes.int32(nr), dtypes.int32(1), unroll=1
        ):
            length = rr.vload_broadcast(lens, row)
            active = rr.vgts(length, 0, mask=mask)
            last = rr.vreinterpret(
                rr.vadds(rr.vmaxs(length, 1, mask=mask), -1, mask=mask), dtypes.uint32
            )
            for chunk in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32((width + 127) // 128),
                dtypes.int32(1),
                unroll=1,
            ):
                front = lane
                for part in range_constexpr(2):
                    page, in_page = self.pa_page_and_offset(
                        sp,
                        lane,
                        (chunk * 2 + part) * 64,
                        row * width,
                        last,
                        active,
                        mask,
                        page_size,
                        reciprocal,
                        shift_only,
                    )
                    if const_expr(self.segmented):
                        physical = rr.vload(
                            self.page_ids, row * cols + col0 + chunk * 128 + part * 64
                        )
                    else:
                        physical = rr.vgather(bt, page, mask=active)
                    page_index = rr.vreinterpret(physical, dtypes.uint32)
                    row_offset = rr.vmuls(in_page, _HEAD_DIM * _INPUT_BYTES, mask=mask)
                    offset = row * cols + col0 + chunk * 128
                    if const_expr(narrow):
                        address = rr.vadd(
                            rr.vmul(page_index, stride_low, mask=mask),
                            row_offset,
                            mask=mask,
                        )
                        if const_expr(part == 0):
                            front = address
                        else:
                            # Pair physical addresses after translation through the page table.
                            even, odd = rr.vdeinterleave(front, address)
                            first = rr.vmin(even, odd, mask=mask)
                            stride = rr.vsub(
                                rr.vmax(even, odd, mask=mask), first, mask=mask
                            )
                            rr.vstore_interleave(out, offset, first, stride)
                    else:
                        low, high = rr.vmull(
                            page_index, stride_low, dtypes.uint32, mask=mask
                        )
                        carry, low = rr.vaddco(low, row_offset, mask=mask)
                        unused, high = rr.vaddc(
                            high,
                            rr.vmul(page_index, stride_high, mask=mask),
                            carry,
                            mask=mask,
                        )
                        self.pa_store_wide_pairs(
                            out, offset + part * 64, low, high, mask
                        )

    @jit
    def pa_compute_group(self, slot, words, nr, shift_only: cannbotdsl.Constexpr[bool]):
        ori_stride_low = self.pa_info.ori_page_stride_byte_low
        ori_stride_high = self.pa_info.ori_page_stride_byte_high
        cmp_stride_low = self.pa_info.cmp_page_stride_byte_low
        cmp_stride_high = self.pa_info.cmp_page_stride_byte_high
        ori_page = self.pa_info.ori_page_size
        cmp_page = self.pa_info.cmp_page_size
        ori_recip = self.pa_info.ori_page_size_reciprocal
        cmp_recip = self.pa_info.cmp_page_size_reciprocal
        # View construction emits make_coord. Keep it outside the VF region when
        # PA widths and input offsets are runtime values.
        ori_indices = _pa_input_view(slot, self.pa_i1, self.pa_rows * self.pa_w1)
        ori_lengths = _pa_input_view(slot, self.pa_l1, 24)
        ori_blocks = _pa_input_view(slot, 0, self.pa_bt1)
        cmp_indices = _pa_input_view(slot, self.pa_i2, self.pa_rows * self.pa_w2)
        cmp_lengths = _pa_input_view(slot, self.pa_l2, 24)
        cmp_blocks = _pa_input_view(slot, self.pa_bt1, self.pa_bt2)
        with vf(mode="simd"):
            if self.pa_k1 != 0:
                self.pa_compute_side(
                    ori_indices,
                    ori_lengths,
                    ori_blocks,
                    words,
                    nr,
                    self.pa_w1,
                    self.pa_out_cols,
                    0,
                    ori_page,
                    ori_recip,
                    ori_stride_low,
                    ori_stride_high,
                    self.pa_narrow,
                    shift_only,
                )
            if self.pa_k2 != 0:
                self.pa_compute_side(
                    cmp_indices,
                    cmp_lengths,
                    cmp_blocks,
                    words,
                    nr,
                    self.pa_w2,
                    self.pa_out_cols,
                    (self.pa_w1 + 127) // 128 * 128,
                    cmp_page,
                    cmp_recip,
                    cmp_stride_low,
                    cmp_stride_high,
                    self.pa_narrow,
                    shift_only,
                )

    @jit
    def pa_compute_store_group(self, task, end, col1=0, col2=0):
        first, batch, nr = self.pa_group_context(task, end)
        slot = self.pa_input_ring.next_read()
        if const_expr(self.segmented):
            self.translate_group(slot, batch, nr)
        out = self.pa_output_ring.next_write()
        words = from_tensor(
            out, dtype=dtypes.uint32, layout=make_layout((1, _PA_OUTPUT_ELEMS * 2))
        )
        ori_page = self.pa_info.ori_page_size
        cmp_page = self.pa_info.cmp_page_size
        # Dispatch the common page width once, outside the per-index VF loop.
        if (self.pa_k1 == 0 or ori_page == _PA_SHIFT_PAGE_ROWS) and (
            self.pa_k2 == 0 or cmp_page == _PA_SHIFT_PAGE_ROWS
        ):
            self.pa_compute_group(slot, words, nr, True)
        else:
            self.pa_compute_group(slot, words, nr, False)
        ready = self.pa_output_ring.next_read()
        dtype = dtypes.uint32 if const_expr(self.pa_narrow) else dtypes.int64
        tab = self.pa_workspace.view(dtype).view(
            self.pa_workspace.shape[0]
            // (1 if self.pa_narrow else 2)
            // (self.pa_t1 + self.pa_t2),
            self.pa_t1 + self.pa_t2,
        )
        source = from_tensor(
            ready, dtype=dtype, layout=make_layout((nr, self.pa_out_cols))
        )
        first_address = self.fd_address_row(first)
        if self.pa_w1 == self.pa_k1 and self.pa_w2 == self.pa_k2:
            mem_copy(
                tab[first_address : first_address + nr, 0 : self.pa_t1 + self.pa_t2],
                source,
            )
        else:
            if self.pa_k1 != 0:
                count = min(
                    dtypes.int64((self.pa_w1 + 127) // 128 * 128),
                    dtypes.int64(self.pa_t1) - col1,
                )
                if count > 0:
                    mem_copy(
                        tab[first_address : first_address + nr, col1 : col1 + count],
                        source[0:nr, 0:count],
                    )
            if self.pa_k2 != 0:
                start = (self.pa_w1 + 127) // 128 * 128
                count = min(
                    dtypes.int64((self.pa_w2 + 127) // 128 * 128),
                    dtypes.int64(self.pa_t2) - col2,
                )
                if count > 0:
                    mem_copy(
                        tab[
                            first_address : first_address + nr,
                            self.pa_t1 + col2 : self.pa_t1 + col2 + count,
                        ],
                        source[0:nr, start : start + count],
                    )
        return nr

    @jit
    def calc_pa_offsets(
        self,
        ori_idx,
        cmp_idx,
        ori_ws,
        cmp_ws,
        bt_ori,
        bt_cmp,
        len_ori,
        len_cmp,
        used_ori,
        used_cmp,
        residual,
        metadata,
        used_q,
        cu_q,
        cu_ori,
        cu_cmp,
        info,
    ):
        self.pa_idx_ori, self.pa_idx_cmp = ori_idx, cmp_idx
        self.pa_bt_ori, self.pa_bt_cmp = bt_ori, bt_cmp
        self.pa_len_ori, self.pa_len_cmp = len_ori, len_cmp
        self.pa_used_ori, self.pa_used_cmp = used_ori, used_cmp
        self.pa_residual, self.pa_metadata = residual, metadata
        self.pa_seqused_q, self.pa_cu_q = used_q, cu_q
        self.pa_cu_ori, self.pa_cu_cmp = cu_ori, cu_cmp
        self.pa_info, self.pa_workspace = info, ori_ws
        total = get_metadata_task_count(metadata, used_q, cu_q, info, self.fd_end)
        worker = dtypes.int64(get_subblock_id())
        per, tail = total // _VECTOR_SUBBLOCKS, total % _VECTOR_SUBBLOCKS
        start = per * worker + min(worker, tail)
        end = start + per + scalar_select(worker < tail, 1, 0)
        current = start
        # One producer/consumer sequence lets the compiler verify ring events
        # for both full rows and windowed rows with runtime window widths.
        while current < end:
            first, batch, nr = self.pa_group_context(current, end)
            col1, col2 = dtypes.int64(0), dtypes.int64(0)
            while col1 < self.pa_k1 or col2 < self.pa_k2:
                self.pa_load_group(current, current + nr, col1, col2)
                self.pa_compute_store_group(current, current + nr, col1, col2)
                col1 = col1 + self.pa_w1
                col2 = col2 + self.pa_w2
            current = current + nr
        vec_sync_intra_arrive(PIPE.MTE3, _PA_SYNC_ID)
        vec_sync_block_wait(PIPE.S, _PA_SYNC_ID, mode=2)

    @jit
    def copy_pa_pair(self, kv_bytes, dst, pairs, first_pair, pair):
        # Each 64-bit entry encodes the lower byte offset and the distance
        # between the two row starts. A zero stride repeats the same token.
        base = dtypes.int64(dtypes.uint32(pairs[(first_pair + pair) * 2]))
        stride = dtypes.int64(dtypes.uint32(pairs[(first_pair + pair) * 2 + 1]))
        self.vec0_block.issue_pair_dma(kv_bytes, dst, base, stride, pair)

    @jit
    def copy_in_pa_offsets(
        self,
        kv,
        workspace,
        indices_read,
        query,
        half: cannbotdsl.Constexpr[int],
        chunk,
        valid_length,
        tile,
        is_cmp: cannbotdsl.Constexpr[bool],
    ):
        cols = self.pa_t1 + self.pa_t2
        col_base = self.pa_t1 if const_expr(is_cmp) else 0
        row_bytes = _HEAD_DIM * _INPUT_BYTES
        kv_bytes = kv.view(dtypes.uint8).view(kv.shape[0] * _INPUT_BYTES)
        dst = (
            self.buffer_storage.kv_in_ub_bufs[half * _GATHER_CHUNKS + chunk]
            .view(dtypes.uint8)
            .view(_GATHER_TILE_ROWS, row_bytes)
        )
        first = (
            tile * _BASE_TILE_SIZE
            + get_subblock_id() * _KV_ROWS_PER_VECTOR
            + half * 32
            + chunk * 16
        )
        if const_expr(self.pa_narrow):
            pairs = indices_read
            first_pair = (half * 32 + chunk * 16) // 2
            if first + _GATHER_TILE_ROWS <= valid_length:
                begin = 0
                base0 = dtypes.int64(dtypes.uint32(pairs[(first_pair + begin + 0) * 2]))
                step0 = dtypes.int64(
                    dtypes.uint32(pairs[(first_pair + begin + 0) * 2 + 1])
                )
                base1 = dtypes.int64(dtypes.uint32(pairs[(first_pair + begin + 1) * 2]))
                step1 = dtypes.int64(
                    dtypes.uint32(pairs[(first_pair + begin + 1) * 2 + 1])
                )
                base2 = dtypes.int64(dtypes.uint32(pairs[(first_pair + begin + 2) * 2]))
                step2 = dtypes.int64(
                    dtypes.uint32(pairs[(first_pair + begin + 2) * 2 + 1])
                )
                base3 = dtypes.int64(dtypes.uint32(pairs[(first_pair + begin + 3) * 2]))
                step3 = dtypes.int64(
                    dtypes.uint32(pairs[(first_pair + begin + 3) * 2 + 1])
                )
                base4 = dtypes.int64(dtypes.uint32(pairs[(first_pair + begin + 4) * 2]))
                step4 = dtypes.int64(
                    dtypes.uint32(pairs[(first_pair + begin + 4) * 2 + 1])
                )
                base5 = dtypes.int64(dtypes.uint32(pairs[(first_pair + begin + 5) * 2]))
                step5 = dtypes.int64(
                    dtypes.uint32(pairs[(first_pair + begin + 5) * 2 + 1])
                )
                base6 = dtypes.int64(dtypes.uint32(pairs[(first_pair + begin + 6) * 2]))
                step6 = dtypes.int64(
                    dtypes.uint32(pairs[(first_pair + begin + 6) * 2 + 1])
                )
                base7 = dtypes.int64(dtypes.uint32(pairs[(first_pair + begin + 7) * 2]))
                step7 = dtypes.int64(
                    dtypes.uint32(pairs[(first_pair + begin + 7) * 2 + 1])
                )
                self.vec0_block.issue_pair_dma(kv_bytes, dst, base0, step0, begin + 0)
                self.vec0_block.issue_pair_dma(kv_bytes, dst, base1, step1, begin + 1)
                self.vec0_block.issue_pair_dma(kv_bytes, dst, base2, step2, begin + 2)
                self.vec0_block.issue_pair_dma(kv_bytes, dst, base3, step3, begin + 3)
                self.vec0_block.issue_pair_dma(kv_bytes, dst, base4, step4, begin + 4)
                self.vec0_block.issue_pair_dma(kv_bytes, dst, base5, step5, begin + 5)
                self.vec0_block.issue_pair_dma(kv_bytes, dst, base6, step6, begin + 6)
                self.vec0_block.issue_pair_dma(kv_bytes, dst, base7, step7, begin + 7)
            else:
                # The prepass clamps an unmatched final column to its valid partner.
                for pair in cannbotdsl.range(
                    dtypes.int32(0),
                    dtypes.int32(_GATHER_PAIRS),
                    dtypes.int32(1),
                    unroll=1,
                ):
                    column = first + pair * 2
                    if column < valid_length:
                        self.copy_pa_pair(kv_bytes, dst, pairs, first_pair, pair)
        else:
            address_row = self.fd_address_row(query)
            pairs = workspace.view(dtypes.int64).view(
                workspace.shape[0] // 2 // cols, cols
            )
            for pair in cannbotdsl.range(
                dtypes.int32(0), dtypes.int32(_GATHER_PAIRS), dtypes.int32(1), unroll=1
            ):
                column = first + pair * 2
                if column < valid_length:
                    base = pairs[address_row, col_base + column]
                    stride = pairs[address_row, col_base + column + 1]
                    if stride <= _PA_DMA_STRIDE_MAX:
                        src = from_tensor(
                            kv_bytes,
                            offset=base,
                            layout=make_layout((2, row_bytes), stride=(stride, 1)),
                        )
                        mem_copy(
                            tile_slice(dst, (2, row_bytes), (pair, 0)),
                            src,
                            options=copy_options(l2_cache_ctl=1),
                        )
                    else:
                        second = base + stride
                        mem_copy(
                            tile_slice(dst, (1, row_bytes), (pair * 2, 0)),
                            kv_bytes[base : base + row_bytes,].view(1, row_bytes),
                            options=copy_options(l2_cache_ctl=1),
                        )
                        mem_copy(
                            tile_slice(dst, (1, row_bytes), (pair * 2 + 1, 0)),
                            kv_bytes[second : second + row_bytes,].view(1, row_bytes),
                            options=copy_options(l2_cache_ctl=1),
                        )

    @jit
    def lo_load_pair(self, workspace, row, column, cols, narrow):
        a0, a1 = dtypes.int64(0), dtypes.int64(0)
        if const_expr(narrow):
            tab = workspace.view(dtypes.uint32).view(workspace.shape[0] // cols, cols)
            pairs = tab.view(dtypes.uint64).view(tab.shape[0], cols // 2)
            packed = pairs[row, column // 2]
            a0 = dtypes.int64(dtypes.uint32(packed))
            a1 = dtypes.int64(packed // dtypes.uint64(4294967296))
        else:
            tab = workspace.view(dtypes.int64).view(
                workspace.shape[0] // 2 // cols, cols
            )
            a0, a1 = tab[row, column], tab[row, column + 1]
        return a0, a1

    @jit
    def compute_vec1_tile(
        self,
        active_query_idx,
        kv_tile_idx,
        scale,
        update: cannbotdsl.Constexpr[bool],
        bmm1_res_ub,
        vec1_res_ub,
        rows,
    ):
        if rows == _BASE_TILE_SIZE:
            self.vector_block.compute_vec1_softmax(
                active_query_idx,
                kv_tile_idx,
                scale,
                update,
                True,
                bmm1_res_ub,
                vec1_res_ub,
                rows,
                False,
            )
        elif rows <= _FP32_VECTOR_LENGTH:
            self.vector_block.compute_vec1_softmax(
                active_query_idx,
                kv_tile_idx,
                scale,
                update,
                False,
                bmm1_res_ub,
                vec1_res_ub,
                rows,
                True,
            )
        else:
            self.vector_block.compute_vec1_softmax(
                active_query_idx,
                kv_tile_idx,
                scale,
                update,
                False,
                bmm1_res_ub,
                vec1_res_ub,
                rows,
                False,
            )

    @jit
    def process_vec1(
        self,
        softmax_lse_gm,
        const_info,
        active_query_idx,
        query_row_idx,
        kv_tile_idx,
        stream_kv_tile_idx,
        kv_len,
        kv_tile_count,
        valid_head_count,
        bmm1_res_ub,
        vec1_res_ub,
        bmm2_a_l1,
        valid_kv_length,
        score_scale,
    ):
        fd_slot = self.fd_slot_for_row(query_row_idx)
        continuation = scalar_select(
            query_row_idx == self.fd_first_row and self.fd_start > 0, 1, 0
        )
        valid_segment_kv_rows = scalar_select(
            valid_kv_length < kv_len, valid_kv_length, kv_len
        )
        remaining_kv_rows = valid_segment_kv_rows - stream_kv_tile_idx * _BASE_TILE_SIZE
        valid_tile_kv_rows = scalar_select(
            remaining_kv_rows > 0,
            scalar_select(
                remaining_kv_rows < _BASE_TILE_SIZE, remaining_kv_rows, _BASE_TILE_SIZE
            ),
            0,
        )
        # ASC selects the no-update VF only for a first block without sinks.
        if kv_tile_idx == 0 and const_info.has_sink != 0:
            self.vector_block.init_softmax_from_sinks(active_query_idx, continuation)
        if kv_tile_idx == 0 and const_info.has_sink == 0:
            self.compute_vec1_tile(
                active_query_idx,
                kv_tile_idx,
                score_scale,
                False,
                bmm1_res_ub,
                vec1_res_ub,
                valid_tile_kv_rows,
            )
        else:
            self.compute_vec1_tile(
                active_query_idx,
                kv_tile_idx,
                score_scale,
                True,
                bmm1_res_ub,
                vec1_res_ub,
                valid_tile_kv_rows,
            )
        aligned_rows = (valid_tile_kv_rows + 31) // 32 * 32
        # P^T [tokens, heads]. Each AIV fills one full 32-head NZ plane.
        p = bmm2_a_l1.view(2, _BASE_TILE_SIZE * 32)
        if get_subblock_id() == 0:
            mem_copy(
                p[0:1, 0 : aligned_rows * 32],
                vec1_res_ub.view(1, _PROBABILITY_UB_ELEMS)[0:1, 0 : aligned_rows * 32],
            )
        else:
            mem_copy(
                p[1:2, 0 : aligned_rows * 32],
                vec1_res_ub.view(1, _PROBABILITY_UB_ELEMS)[0:1, 0 : aligned_rows * 32],
            )
        if kv_tile_idx + 1 == kv_tile_count:
            if fd_slot >= 0:
                h0 = get_subblock_id() * self.buffer_storage.subblock_query_head_count
                self.vector_block.stage_partial_ms(
                    fd_slot,
                    active_query_idx,
                    h0,
                    valid_head_count,
                    self.fd_workspace,
                    const_info.num_heads_q,
                    const_info.cube_core_count,
                )
            elif const_info.return_softmax_lse:
                self.vector_block.finalize_vec1_softmax_state(active_query_idx)
                mem_copy(
                    softmax_lse_gm[
                        query_row_idx * const_info.num_heads_q
                        + get_subblock_id()
                        * self.buffer_storage.subblock_query_head_count: (
                            query_row_idx * const_info.num_heads_q
                            + get_subblock_id()
                            * self.buffer_storage.subblock_query_head_count
                        )
                        + valid_head_count,
                    ],
                    self.buffer_storage.softmax_max_ub[
                        active_query_idx % 2 * _FP32_VECTOR_LENGTH: (
                            active_query_idx % 2 * _FP32_VECTOR_LENGTH
                        )
                        + valid_head_count,
                    ],
                )  # fmt: skip

    @jit
    def compute_vec2_output(
        self,
        active_query_idx,
        kv_tile_idx,
        first,
        last,
        acc,
        pv,
        out,
        fd_slot,
        v_scale,
        prev_scale,
        first_merge: cannbotdsl.Constexpr[bool] = False,
    ):
        if fd_slot >= 0:
            self.vector_block.compute_vec2_attention_out(
                active_query_idx,
                kv_tile_idx,
                first,
                last,
                acc,
                pv,
                out,
                v_scale,
                prev_scale,
                first_merge,
                True,
            )
        else:
            self.vector_block.compute_vec2_attention_out(
                active_query_idx,
                kv_tile_idx,
                first,
                last,
                acc,
                pv,
                out,
                v_scale,
                prev_scale,
                first_merge,
                False,
            )

    @jit
    def process_vec2(
        self,
        attention_out_gm,
        const_info,
        active_query_idx,
        query_row_idx,
        kv_tile_idx,
        d_half_idx,
        kv_tile_count,
        valid_head_count,
        attention_acc_ub,
        bmm2_res_ub,
        attention_out_ub,
        v_scale,
        prev_scale,
    ):
        fd_slot = self.fd_slot_for_row(query_row_idx)
        is_last_tile = kv_tile_idx + 1 == kv_tile_count
        if kv_tile_idx == 0:
            # VF first-tile store: read and write the first FP32 lane of the PV accumulator.
            with vf(mode="simd"):
                first_element, _ = rr.update_mask(1, elem_bits=_F32_BITS)
                value = rr.vload(attention_acc_ub, 0)
                rr.vstore(attention_acc_ub, 0, value, first_element)
        if kv_tile_idx == 0:
            if is_last_tile:
                self.compute_vec2_output(
                    active_query_idx,
                    kv_tile_idx,
                    True,
                    True,
                    attention_acc_ub,
                    bmm2_res_ub,
                    attention_out_ub,
                    fd_slot,
                    v_scale,
                    prev_scale,
                )
        elif kv_tile_idx == 1:
            # The first merge consumes an unscaled PV. Specialize outside the VF
            # so all four D vectors share a branch-free head loop.
            if is_last_tile:
                self.compute_vec2_output(
                    active_query_idx,
                    kv_tile_idx,
                    False,
                    True,
                    attention_acc_ub,
                    bmm2_res_ub,
                    attention_out_ub,
                    fd_slot,
                    v_scale,
                    prev_scale,
                    True,
                )
            else:
                self.compute_vec2_output(
                    active_query_idx,
                    kv_tile_idx,
                    False,
                    False,
                    attention_acc_ub,
                    bmm2_res_ub,
                    attention_out_ub,
                    fd_slot,
                    v_scale,
                    prev_scale,
                    True,
                )
        elif is_last_tile:
            self.compute_vec2_output(
                active_query_idx,
                kv_tile_idx,
                False,
                True,
                attention_acc_ub,
                bmm2_res_ub,
                attention_out_ub,
                fd_slot,
                v_scale,
                prev_scale,
            )
        else:
            self.compute_vec2_output(
                active_query_idx,
                kv_tile_idx,
                False,
                False,
                attention_acc_ub,
                bmm2_res_ub,
                attention_out_ub,
                fd_slot,
                v_scale,
                prev_scale,
            )
        if is_last_tile and fd_slot >= 0:
            h0 = get_subblock_id() * self.buffer_storage.subblock_query_head_count
            self.vector_block.stage_partial_o(
                fd_slot,
                h0,
                valid_head_count,
                d_half_idx,
                attention_acc_ub,
                self.fd_workspace,
                const_info.num_heads_q,
            )
        if fd_slot < 0:
            if is_last_tile:
                if valid_head_count > 0:
                    mem_copy(
                        attention_out_gm[
                            dtypes.int64(query_row_idx)
                            * const_info.num_heads_q
                            * _HEAD_DIM:,
                        ].view(const_info.num_heads_q, _HEAD_DIM)[
                            get_subblock_id()
                            * self.buffer_storage.subblock_query_head_count: get_subblock_id()
                            * self.buffer_storage.subblock_query_head_count
                            + valid_head_count,
                            d_half_idx * _RESULT_HALF_COLS: (d_half_idx + 1)
                            * _RESULT_HALF_COLS,
                        ],
                        attention_out_ub[0:valid_head_count, 0:_RESULT_HALF_COLS],
                        options=copy_options(l2_cache_ctl=_KV_COPY_L2_CACHE_CONTROL),
                    )  # fmt: skip

    @jit
    def publish_vector_tick(
        self,
        active_query_idx,
        query_row_idx,
        kv_tile_idx,
        valid_len,
        kv_tile_count,
        prior_query_tile_count,
        stream_kv_tile_idx,
        batch_idx,
        ori_kv_base_row,
        cmp_kv_base_row,
        ori_kv_length,
        cmp_kv_length,
        ori_kv_start_row,
        is_cmp,
    ):
        run_info_delay_slot = (
            dtypes.uint64(self.run_info_delay_clock[0]) % _PIPELINE_SLOTS
        )
        self.run_info_delay_active_query_idx[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(active_query_idx)
        )
        self.run_info_delay_query_row_idx[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(query_row_idx)
        )
        self.run_info_delay_kv_tile_idx[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(kv_tile_idx)
        )
        self.run_info_delay_valid_kv_length[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(valid_len)
        )
        self.run_info_delay_kv_tile_count[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(kv_tile_count)
        )
        self.run_info_delay_prior_query_tile_count[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(prior_query_tile_count)
        )
        self.run_info_delay_stream_kv_tile_idx[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(stream_kv_tile_idx)
        )
        self.run_info_delay_batch_idx[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(batch_idx)
        )
        self.run_info_delay_ori_kv_base_row[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(ori_kv_base_row)
        )
        self.run_info_delay_cmp_kv_base_row[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(cmp_kv_base_row)
        )
        self.run_info_delay_ori_kv_length[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(ori_kv_length)
        )
        self.run_info_delay_cmp_kv_length[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(cmp_kv_length)
        )
        self.run_info_delay_ori_kv_start_row[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(ori_kv_start_row)
        )
        self.run_info_delay_is_cmp[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(is_cmp)
        )

    @jit
    def prefetch_vector_indices(
        self,
        kv_tile_idx,
        query_row_idx,
        stream_kv_tile_idx,
        valid_len,
        is_cmp,
        prior_query_tile_count,
        const_info,
        ori_sparse_indices_gm,
        cmp_sparse_indices_gm,
        ori_kv_byte_offsets_gm,
    ):
        if kv_tile_idx >= 0:
            if const_expr(self.kv_mode == _KV_MODE_LINEAR):
                indices_write = self.buffer_storage.sparse_indices_ub_ring.next_write()
                if is_cmp:
                    self.vec0_block.copy_in_sparse_indices(
                        cmp_sparse_indices_gm,
                        query_row_idx,
                        stream_kv_tile_idx,
                        valid_len,
                        const_info.cmp_sparse_index_width,
                        prior_query_tile_count,
                        kv_tile_idx,
                        indices_write,
                    )
                elif const_expr(not self.is_ori_dense):
                    self.vec0_block.copy_in_sparse_indices(
                        ori_sparse_indices_gm,
                        query_row_idx,
                        stream_kv_tile_idx,
                        valid_len,
                        const_info.ori_sparse_index_width,
                        prior_query_tile_count,
                        kv_tile_idx,
                        indices_write,
                    )
            elif const_expr(self.prefetch_offsets):
                indices_write = self.buffer_storage.sparse_indices_ub_ring.next_write()
                # ORI and CMP share one workspace with each side padded to 128.
                address_row = self.fd_address_row(query_row_idx)
                start = (
                    address_row * (self.pa_t1 + self.pa_t2)
                    + scalar_select(is_cmp, self.pa_t1, 0)
                    + stream_kv_tile_idx * _BASE_TILE_SIZE
                    + get_subblock_id() * _KV_ROWS_PER_VECTOR
                )
                if const_expr(self.is_ori_dense):
                    if is_cmp:
                        mem_copy(
                            indices_write,
                            ori_kv_byte_offsets_gm[
                                start : start + _KV_ROWS_PER_VECTOR,
                            ],
                        )
                else:
                    mem_copy(
                        indices_write,
                        ori_kv_byte_offsets_gm[start : start + _KV_ROWS_PER_VECTOR,],
                    )

    @jit
    def delayed_vector_slot(self, delay: cannbotdsl.Constexpr[int]):
        return (
            dtypes.uint64(self.run_info_delay_clock[0] + _PIPELINE_SLOTS - delay)
            % _PIPELINE_SLOTS
        )

    @jit
    def load_delayed_gather_task(self):
        vec0_run_info_slot = self.delayed_vector_slot(_VEC0_PIPELINE_DELAY)
        vec0_run_info_query_row_idx = self.run_info_delay_query_row_idx[
            vec0_run_info_slot
        ]
        vec0_run_info_kv_tile_idx = self.run_info_delay_kv_tile_idx[vec0_run_info_slot]
        vec0_run_info_valid_kv_length = self.run_info_delay_valid_kv_length[
            vec0_run_info_slot
        ]
        vec0_run_info_prior_query_tile_count = (
            self.run_info_delay_prior_query_tile_count[vec0_run_info_slot]
        )
        vec0_run_info_stream_kv_tile_idx = self.run_info_delay_stream_kv_tile_idx[
            vec0_run_info_slot
        ]
        vec0_run_info_batch_idx = self.run_info_delay_batch_idx[vec0_run_info_slot]
        vec0_run_info_ori_kv_base_row = self.run_info_delay_ori_kv_base_row[
            vec0_run_info_slot
        ]
        vec0_run_info_cmp_kv_base_row = self.run_info_delay_cmp_kv_base_row[
            vec0_run_info_slot
        ]
        vec0_run_info_ori_kv_length = self.run_info_delay_ori_kv_length[
            vec0_run_info_slot
        ]
        vec0_run_info_cmp_kv_length = self.run_info_delay_cmp_kv_length[
            vec0_run_info_slot
        ]
        vec0_run_info_ori_kv_start_row = self.run_info_delay_ori_kv_start_row[
            vec0_run_info_slot
        ]
        vec0_run_info_is_cmp = self.run_info_delay_is_cmp[vec0_run_info_slot]
        return (
            vec0_run_info_query_row_idx,
            vec0_run_info_kv_tile_idx,
            vec0_run_info_valid_kv_length,
            vec0_run_info_prior_query_tile_count,
            vec0_run_info_stream_kv_tile_idx,
            vec0_run_info_batch_idx,
            vec0_run_info_ori_kv_base_row,
            vec0_run_info_cmp_kv_base_row,
            vec0_run_info_ori_kv_length,
            vec0_run_info_cmp_kv_length,
            vec0_run_info_ori_kv_start_row,
            vec0_run_info_is_cmp,
        )

    @jit
    def load_delayed_softmax_task(self):
        vec1_run_info_slot = self.delayed_vector_slot(_VEC1_PIPELINE_DELAY)
        vec1_run_info_active_query_idx = self.run_info_delay_active_query_idx[
            vec1_run_info_slot
        ]
        vec1_run_info_query_row_idx = self.run_info_delay_query_row_idx[
            vec1_run_info_slot
        ]
        vec1_run_info_kv_tile_idx = self.run_info_delay_kv_tile_idx[vec1_run_info_slot]
        vec1_run_info_valid_kv_length = self.run_info_delay_valid_kv_length[
            vec1_run_info_slot
        ]
        vec1_run_info_kv_tile_count = self.run_info_delay_kv_tile_count[
            vec1_run_info_slot
        ]
        vec1_run_info_stream_kv_tile_idx = self.run_info_delay_stream_kv_tile_idx[
            vec1_run_info_slot
        ]
        vec1_run_info_ori_kv_length = self.run_info_delay_ori_kv_length[
            vec1_run_info_slot
        ]
        vec1_run_info_cmp_kv_length = self.run_info_delay_cmp_kv_length[
            vec1_run_info_slot
        ]
        vec1_run_info_is_cmp = self.run_info_delay_is_cmp[vec1_run_info_slot]
        return (
            vec1_run_info_active_query_idx,
            vec1_run_info_query_row_idx,
            vec1_run_info_kv_tile_idx,
            vec1_run_info_valid_kv_length,
            vec1_run_info_kv_tile_count,
            vec1_run_info_stream_kv_tile_idx,
            vec1_run_info_ori_kv_length,
            vec1_run_info_cmp_kv_length,
            vec1_run_info_is_cmp,
        )

    @jit
    def load_delayed_update_task(self):
        vec2_run_info_slot = self.delayed_vector_slot(_VEC2_PIPELINE_DELAY)
        vec2_run_info_active_query_idx = self.run_info_delay_active_query_idx[
            vec2_run_info_slot
        ]
        vec2_run_info_query_row_idx = self.run_info_delay_query_row_idx[
            vec2_run_info_slot
        ]
        vec2_run_info_kv_tile_idx = self.run_info_delay_kv_tile_idx[vec2_run_info_slot]
        vec2_run_info_kv_tile_count = self.run_info_delay_kv_tile_count[
            vec2_run_info_slot
        ]
        vec2_stream_tile = self.run_info_delay_stream_kv_tile_idx[vec2_run_info_slot]
        vec2_is_cmp = self.run_info_delay_is_cmp[vec2_run_info_slot]
        return (
            vec2_run_info_active_query_idx,
            vec2_run_info_query_row_idx,
            vec2_run_info_kv_tile_idx,
            vec2_run_info_kv_tile_count,
            vec2_stream_tile,
            vec2_is_cmp,
        )

    @jit
    def process_vector_step(
        self,
        ori_kv_gm,
        cmp_kv_gm,
        ori_sparse_indices_gm,
        cmp_sparse_indices_gm,
        ori_block_table_gm,
        cmp_block_table_gm,
        ori_kv_byte_offsets_gm,
        cmp_kv_byte_offsets_gm,
        attention_out_gm,
        softmax_lse_gm,
        const_info,
        pipeline_tick,
        active_query_idx,
        query_row_idx,
        kv_tile_idx,
        ori_valid_kv_length,
        cmp_valid_kv_length,
        ori_tile_count,
        kv_tile_count,
        prior_query_tile_count,
        batch_idx,
        ori_kv_base_row,
        cmp_kv_base_row,
        ori_kv_length,
        cmp_kv_length,
        ori_kv_start_row,
        valid_head_count,
        kv_lower_rows_l1_write,
        kv_upper_rows_l1_write,
        indices_read,
    ):
        logical_tile_idx = kv_tile_idx + scalar_select(
            query_row_idx == self.fd_first_row, self.fd_start, 0
        )
        is_cmp = logical_tile_idx >= ori_tile_count
        stream_kv_tile_idx = scalar_select(
            is_cmp, logical_tile_idx - ori_tile_count, logical_tile_idx
        )
        valid_len = scalar_select(is_cmp, cmp_valid_kv_length, ori_valid_kv_length)
        self.publish_vector_tick(
            active_query_idx,
            query_row_idx,
            kv_tile_idx,
            valid_len,
            kv_tile_count,
            prior_query_tile_count,
            stream_kv_tile_idx,
            batch_idx,
            ori_kv_base_row,
            cmp_kv_base_row,
            ori_kv_length,
            cmp_kv_length,
            ori_kv_start_row,
            is_cmp,
        )
        (
            attention_acc_lower_d_ub,
            bmm2_res_lower_d_ub,
            attention_acc_upper_d_ub,
            bmm2_res_upper_d_ub,
        ) = self.buffer_storage.get_next_bmm2_res_ub_buffers(
            False,
        )
        attention_out_lower_d_ub = self.buffer_storage.out_lo.view(
            self.buffer_storage.subblock_query_head_count, _RESULT_HALF_COLS
        )
        attention_out_upper_d_ub = self.buffer_storage.out_hi.view(
            self.buffer_storage.subblock_query_head_count, _RESULT_HALF_COLS
        )
        self.prefetch_vector_indices(
            kv_tile_idx,
            query_row_idx,
            stream_kv_tile_idx,
            valid_len,
            is_cmp,
            prior_query_tile_count,
            const_info,
            ori_sparse_indices_gm,
            cmp_sparse_indices_gm,
            ori_kv_byte_offsets_gm,
        )
        (
            vec0_run_info_query_row_idx,
            vec0_run_info_kv_tile_idx,
            vec0_run_info_valid_kv_length,
            vec0_run_info_prior_query_tile_count,
            vec0_run_info_stream_kv_tile_idx,
            vec0_run_info_batch_idx,
            vec0_run_info_ori_kv_base_row,
            vec0_run_info_cmp_kv_base_row,
            vec0_run_info_ori_kv_length,
            vec0_run_info_cmp_kv_length,
            vec0_run_info_ori_kv_start_row,
            vec0_run_info_is_cmp,
        ) = self.load_delayed_gather_task()
        (
            vec1_run_info_active_query_idx,
            vec1_run_info_query_row_idx,
            vec1_run_info_kv_tile_idx,
            vec1_run_info_valid_kv_length,
            vec1_run_info_kv_tile_count,
            vec1_run_info_stream_kv_tile_idx,
            vec1_run_info_ori_kv_length,
            vec1_run_info_cmp_kv_length,
            vec1_run_info_is_cmp,
        ) = self.load_delayed_softmax_task()
        (
            vec2_run_info_active_query_idx,
            vec2_run_info_query_row_idx,
            vec2_run_info_kv_tile_idx,
            vec2_run_info_kv_tile_count,
            vec2_stream_tile,
            vec2_is_cmp,
        ) = self.load_delayed_update_task()
        softmax_kv_len = scalar_select(
            vec1_run_info_is_cmp,
            vec1_run_info_cmp_kv_length,
            vec1_run_info_ori_kv_length,
        )
        if pipeline_tick >= _VEC2_PIPELINE_DELAY and vec2_run_info_kv_tile_idx >= 0:
            v_scale = self.ori_v_scale
            prev_scale = self.ori_v_scale
            if vec2_is_cmp:
                v_scale = self.cmp_v_scale
                if vec2_stream_tile > 0:
                    prev_scale = self.cmp_v_scale
            self.process_vec2(
                attention_out_gm,
                const_info,
                vec2_run_info_active_query_idx,
                vec2_run_info_query_row_idx,
                vec2_run_info_kv_tile_idx,
                0,
                vec2_run_info_kv_tile_count,
                valid_head_count,
                attention_acc_lower_d_ub,
                bmm2_res_lower_d_ub,
                attention_out_lower_d_ub,
                v_scale,
                prev_scale,
            )
        if pipeline_tick >= _VEC0_PIPELINE_DELAY and vec0_run_info_kv_tile_idx >= 0:
            if vec0_run_info_is_cmp:
                self.process_vec0(
                    cmp_kv_gm,
                    cmp_sparse_indices_gm,
                    cmp_block_table_gm,
                    cmp_kv_byte_offsets_gm,
                    vec0_run_info_query_row_idx,
                    vec0_run_info_batch_idx,
                    vec0_run_info_cmp_kv_base_row,
                    vec0_run_info_prior_query_tile_count + vec0_run_info_kv_tile_idx,
                    0,
                    vec0_run_info_cmp_kv_length,
                    vec0_run_info_valid_kv_length,
                    vec0_run_info_stream_kv_tile_idx,
                    kv_lower_rows_l1_write,
                    kv_upper_rows_l1_write,
                    dtypes.int64(0),
                    dtypes.int64(0),
                    const_info.cmp_sparse_index_width,
                    const_info.cmp_page_size,
                    const_info.cmp_page_stride_rows,
                    const_info.cmp_block_table_width,
                    indices_read,
                    page_stride_elements=const_info.cmp_page_stride_elems,
                    pa_is_cmp=True,
                )
            else:
                self.process_vec0(
                    ori_kv_gm,
                    ori_sparse_indices_gm,
                    ori_block_table_gm,
                    ori_kv_byte_offsets_gm,
                    vec0_run_info_query_row_idx,
                    vec0_run_info_batch_idx,
                    vec0_run_info_ori_kv_base_row,
                    vec0_run_info_prior_query_tile_count + vec0_run_info_kv_tile_idx,
                    0,
                    vec0_run_info_ori_kv_length,
                    vec0_run_info_valid_kv_length,
                    vec0_run_info_stream_kv_tile_idx,
                    kv_lower_rows_l1_write,
                    kv_upper_rows_l1_write,
                    vec0_run_info_ori_kv_start_row,
                    const_info.is_ori_dense,
                    const_info.ori_sparse_index_width,
                    const_info.ori_page_size,
                    const_info.ori_page_stride_rows,
                    const_info.ori_block_table_width,
                    indices_read,
                    page_stride_elements=const_info.ori_page_stride_elems,
                )
        if pipeline_tick >= _VEC2_PIPELINE_DELAY and vec2_run_info_kv_tile_idx >= 0:
            v_scale = self.ori_v_scale
            prev_scale = self.ori_v_scale
            if vec2_is_cmp:
                v_scale = self.cmp_v_scale
                if vec2_stream_tile > 0:
                    prev_scale = self.cmp_v_scale
            self.process_vec2(
                attention_out_gm,
                const_info,
                vec2_run_info_active_query_idx,
                vec2_run_info_query_row_idx,
                vec2_run_info_kv_tile_idx,
                1,
                vec2_run_info_kv_tile_count,
                valid_head_count,
                attention_acc_upper_d_ub,
                bmm2_res_upper_d_ub,
                attention_out_upper_d_ub,
                v_scale,
                prev_scale,
            )
        if pipeline_tick >= _VEC1_PIPELINE_DELAY and vec1_run_info_kv_tile_idx >= 0:
            bmm1_res_ub_read = self.buffer_storage.get_next_bmm1_res_ub(False)
            vec1_res_ub = self.buffer_storage.vec1_res_ub
            bmm2_a_l1_write = self.buffer_storage.cross_core_rings[
                "bmm2_a_l1_ring"
            ].next_write()
            score_scale = self.ori_score_scale
            if vec1_run_info_is_cmp:
                score_scale = self.cmp_score_scale
            self.process_vec1(
                softmax_lse_gm,
                const_info,
                vec1_run_info_active_query_idx,
                vec1_run_info_query_row_idx,
                vec1_run_info_kv_tile_idx,
                vec1_run_info_stream_kv_tile_idx,
                softmax_kv_len,
                vec1_run_info_kv_tile_count,
                valid_head_count,
                bmm1_res_ub_read,
                vec1_res_ub,
                bmm2_a_l1_write,
                vec1_run_info_valid_kv_length,
                score_scale,
            )
        if pipeline_tick >= _VEC0_PIPELINE_DELAY and vec0_run_info_kv_tile_idx >= 0:
            if vec0_run_info_is_cmp:
                self.process_vec0(
                    cmp_kv_gm,
                    cmp_sparse_indices_gm,
                    cmp_block_table_gm,
                    cmp_kv_byte_offsets_gm,
                    vec0_run_info_query_row_idx,
                    vec0_run_info_batch_idx,
                    vec0_run_info_cmp_kv_base_row,
                    vec0_run_info_prior_query_tile_count + vec0_run_info_kv_tile_idx,
                    1,
                    vec0_run_info_cmp_kv_length,
                    vec0_run_info_valid_kv_length,
                    vec0_run_info_stream_kv_tile_idx,
                    kv_lower_rows_l1_write,
                    kv_upper_rows_l1_write,
                    dtypes.int64(0),
                    dtypes.int64(0),
                    const_info.cmp_sparse_index_width,
                    const_info.cmp_page_size,
                    const_info.cmp_page_stride_rows,
                    const_info.cmp_block_table_width,
                    indices_read,
                    page_stride_elements=const_info.cmp_page_stride_elems,
                    pa_is_cmp=True,
                )
            else:
                self.process_vec0(
                    ori_kv_gm,
                    ori_sparse_indices_gm,
                    ori_block_table_gm,
                    ori_kv_byte_offsets_gm,
                    vec0_run_info_query_row_idx,
                    vec0_run_info_batch_idx,
                    vec0_run_info_ori_kv_base_row,
                    vec0_run_info_prior_query_tile_count + vec0_run_info_kv_tile_idx,
                    1,
                    vec0_run_info_ori_kv_length,
                    vec0_run_info_valid_kv_length,
                    vec0_run_info_stream_kv_tile_idx,
                    kv_lower_rows_l1_write,
                    kv_upper_rows_l1_write,
                    vec0_run_info_ori_kv_start_row,
                    const_info.is_ori_dense,
                    const_info.ori_sparse_index_width,
                    const_info.ori_page_size,
                    const_info.ori_page_stride_rows,
                    const_info.ori_block_table_width,
                    indices_read,
                    page_stride_elements=const_info.ori_page_stride_elems,
                )
        if pipeline_tick >= _VEC0_PIPELINE_DELAY and vec0_run_info_kv_tile_idx >= 0:
            kv_lower_rows_l1_write = self.buffer_storage.kv_l1_rings[0].next_write()
            kv_upper_rows_l1_write = self.buffer_storage.kv_l1_rings[1].next_write()
            if const_expr(self.kv_mode == _KV_MODE_LINEAR or self.prefetch_offsets):
                indices_read = self.buffer_storage.sparse_indices_ub_ring.next_read()
        self.run_info_delay_clock[0] = self.run_info_delay_clock[0] + 1
        return (kv_lower_rows_l1_write, kv_upper_rows_l1_write, indices_read)

    @jit
    def process_vec0(
        self,
        kv_gm,
        sparse_indices_gm,
        block_table_gm,
        kv_byte_offsets_gm,
        query_row_idx,
        batch_idx,
        kv_base_row,
        global_tile,
        kv_half_idx: cannbotdsl.Constexpr[int],
        kv_len,
        valid_kv_length,
        stream_kv_tile_idx,
        kv_lower_rows_l1_write,
        kv_upper_rows_l1_write,
        ori_kv_start_row,
        is_dense,
        sparse_index_stride,
        page_size,
        page_stride_rows,
        block_table_width,
        indices_read,
        page_stride_elements: cannbotdsl.Constexpr[int] = 0,
        pa_is_cmp: cannbotdsl.Constexpr[bool] = False,
    ):
        # Issue all four independent transfers on the first V0 half. Convert
        # two fragments now and leave the other two resident until after V1.
        slot_base = kv_half_idx * _GATHER_CHUNKS
        if const_expr(self.pa_scalar and not (self.is_ori_dense and not pa_is_cmp)):
            # Preserve the two-slot fallback for scalar sparse PA only.
            slot_base = 0
            for chunk in range_constexpr(_GATHER_CHUNKS):
                self.vec0_block.copy_in_pa_scalar_sparse_kv(
                    kv_gm,
                    sparse_indices_gm,
                    block_table_gm,
                    query_row_idx,
                    batch_idx,
                    kv_half_idx,
                    chunk,
                    valid_kv_length,
                    stream_kv_tile_idx,
                    sparse_index_stride,
                    page_size,
                    page_stride_elements,
                    block_table_width,
                )
        elif const_expr(kv_half_idx == 0):
            for part in range_constexpr(2):
                for chunk in range_constexpr(_GATHER_CHUNKS):
                    if const_expr(
                        self.kv_mode == _KV_MODE_PA
                        and self.is_ori_dense
                        and not pa_is_cmp
                    ):
                        self.vec0_block.copy_in_pa_scalar_dense_kv(
                            kv_gm,
                            block_table_gm,
                            batch_idx,
                            part,
                            chunk,
                            valid_kv_length,
                            stream_kv_tile_idx,
                            ori_kv_start_row,
                            page_size,
                            page_stride_elements,
                            block_table_width,
                        )
                    elif const_expr(self.is_ori_dense and not pa_is_cmp):
                        self.vec0_block.copy_in_dense_kv(
                            kv_gm,
                            kv_base_row,
                            part,
                            kv_len,
                            chunk,
                            valid_kv_length,
                            stream_kv_tile_idx,
                            ori_kv_start_row,
                        )
                    elif const_expr(self.kv_mode == _KV_MODE_LINEAR):
                        self.vec0_block.copy_in_sparse_kv(
                            kv_gm,
                            kv_base_row,
                            global_tile,
                            part,
                            kv_len,
                            chunk,
                            valid_kv_length,
                            stream_kv_tile_idx,
                            indices_read,
                        )
                    else:
                        self.copy_in_pa_offsets(
                            kv_gm,
                            kv_byte_offsets_gm,
                            indices_read,
                            query_row_idx,
                            part,
                            chunk,
                            valid_kv_length,
                            stream_kv_tile_idx,
                            pa_is_cmp,
                        )
        is_full_vec0_tile = (
            valid_kv_length - stream_kv_tile_idx * _BASE_TILE_SIZE >= _BASE_TILE_SIZE
        )
        for chunk in range_constexpr(_GATHER_CHUNKS):
            if is_full_vec0_tile:
                self.vec0_block.convert_kv_nd_to_nz_full(chunk, slot_base + chunk)
            else:
                fragment_rows = (
                    valid_kv_length
                    - stream_kv_tile_idx * 128
                    - get_subblock_id() * 64
                    - kv_half_idx * 32
                    - chunk * 16
                )
                fragment_rows = scalar_select(
                    fragment_rows > 0,
                    scalar_select(fragment_rows < 16, fragment_rows, 16),
                    0,
                )
                self.vec0_block.convert_kv_nd_to_nz_tail(
                    chunk, fragment_rows, slot_base + chunk
                )
            source = view_padded_nz_columns(
                self.buffer_storage.kv_out_ub_bufs[chunk],
                _HEAD_DIM,
                16,
                _NZ_PADDED_ROWS,
            )
            row_tile = kv_half_idx * _GATHER_CHUNKS + chunk
            if get_subblock_id() == 0:
                target = tile_slice(
                    kv_lower_rows_l1_write.view(16, 2048), (16, 512), (0, row_tile)
                )
                mem_copy(target, source)
            else:
                target = tile_slice(
                    kv_upper_rows_l1_write.view(16, 2048), (16, 512), (0, row_tile)
                )
                mem_copy(target, source)

    @jit
    def process_vector(
        self,
        ori_kv_gm,
        cmp_kv_gm,
        ori_sparse_indices_gm,
        cmp_sparse_indices_gm,
        ori_block_table_gm,
        cmp_block_table_gm,
        ori_kv_byte_offsets_gm,
        cmp_kv_byte_offsets_gm,
        ori_topk_length_gm,
        cmp_topk_length_gm,
        seqused_ori_kv_gm,
        seqused_cmp_kv_gm,
        cmp_residual_kv_gm,
        metadata_gm,
        seqused_q_gm,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        sinks_gm,
        attention_out_gm,
        softmax_lse_gm,
        const_info,
    ):
        head_start = get_subblock_id() * self.buffer_storage.subblock_query_head_count
        valid_head_count = scalar_select(
            const_info.num_heads_q > head_start,
            scalar_select(
                const_info.num_heads_q - head_start
                < self.buffer_storage.subblock_query_head_count,
                const_info.num_heads_q - head_start,
                self.buffer_storage.subblock_query_head_count,
            ),
            0,
        )
        if const_info.has_sink:
            if valid_head_count > 0:
                mem_copy(
                    self.buffer_storage.sinks_ub[0:valid_head_count,],
                    sinks_gm[head_start: head_start + valid_head_count,],
                )  # fmt: skip
        self.vector_block.init_empty_output_buffers(const_info.return_softmax_lse)
        # Zero only the per-subblock gather storage; no full-core barrier is needed.
        self.vec0_block.init_vec0_buffers()
        # Preserve the original zero-filled history without changing any stage.
        # A full turn leaves the write slot unchanged and avoids negative taps.
        for _ in range_constexpr(_PIPELINE_SLOTS):
            run_info_delay_slot = (
                dtypes.uint64(self.run_info_delay_clock[0]) % _PIPELINE_SLOTS
            )
            self.run_info_delay_active_query_idx[run_info_delay_slot] = dtypes.int64(
                dtypes.int64(0)
            )
            self.run_info_delay_query_row_idx[run_info_delay_slot] = dtypes.int64(
                dtypes.int64(0)
            )
            self.run_info_delay_kv_tile_idx[run_info_delay_slot] = dtypes.int64(
                dtypes.int64(0)
            )
            self.run_info_delay_valid_kv_length[run_info_delay_slot] = dtypes.int64(
                dtypes.int64(0)
            )
            self.run_info_delay_kv_tile_count[run_info_delay_slot] = dtypes.int64(
                dtypes.int64(0)
            )
            self.run_info_delay_prior_query_tile_count[run_info_delay_slot] = (
                dtypes.int64(dtypes.int64(0))
            )
            self.run_info_delay_stream_kv_tile_idx[run_info_delay_slot] = dtypes.int64(
                dtypes.int64(0)
            )
            self.run_info_delay_batch_idx[run_info_delay_slot] = dtypes.int64(
                dtypes.int64(0)
            )
            self.run_info_delay_ori_kv_base_row[run_info_delay_slot] = dtypes.int64(
                dtypes.int64(0)
            )
            self.run_info_delay_cmp_kv_base_row[run_info_delay_slot] = dtypes.int64(
                dtypes.int64(0)
            )
            self.run_info_delay_ori_kv_length[run_info_delay_slot] = dtypes.int64(
                dtypes.int64(0)
            )
            self.run_info_delay_cmp_kv_length[run_info_delay_slot] = dtypes.int64(
                dtypes.int64(0)
            )
            self.run_info_delay_ori_kv_start_row[run_info_delay_slot] = dtypes.int64(
                dtypes.int64(0)
            )
            self.run_info_delay_is_cmp[run_info_delay_slot] = dtypes.int64(
                dtypes.int64(0)
            )
            self.run_info_delay_clock[0] = self.run_info_delay_clock[0] + 1
        active_query_idx = dtypes.int64(0)
        metadata_task_count = get_metadata_task_count(
            metadata_gm, seqused_q_gm, cu_seqlens_q, const_info, self.fd_end
        )
        metadata_task_idx = dtypes.int64(0)
        query_row_idx = dtypes.int64(0)
        prior_query_tile_count = dtypes.int64(0)
        pipeline_tick = dtypes.int64(0)
        indices_read = self.buffer_storage.sparse_indices_ub_ring.next_read()
        kv_lower_rows_l1_write = self.buffer_storage.kv_l1_rings[0].next_write()
        kv_upper_rows_l1_write = self.buffer_storage.kv_l1_rings[1].next_write()
        cached_batch = dtypes.int64(0)
        cached_count = dtypes.int64(0)
        cached_end = dtypes.int64(0)
        # One final iteration drains pending Vector stages after this metadata range.
        for _ in range(metadata_task_count + 1):
            is_draining = metadata_task_idx >= metadata_task_count
            ori_valid_kv_length = dtypes.int64(0)
            cmp_valid_kv_length = dtypes.int64(0)
            ori_tile_count = dtypes.int64(0)
            kv_tile_count = dtypes.int64(0)
            batch_idx = dtypes.int64(0)
            ori_kv_base_row = dtypes.int64(0)
            cmp_kv_base_row = dtypes.int64(0)
            ori_kv_length = dtypes.int64(0)
            cmp_kv_length = dtypes.int64(0)
            ori_kv_start_row = dtypes.int64(0)
            # The last live tile reaches V2 after exactly its pipeline delay.
            steps = scalar_select(
                pipeline_tick > 0, dtypes.int64(_VEC2_PIPELINE_DELAY), dtypes.int64(0)
            )
            is_empty_query = dtypes.int64(0)
            if not is_draining:
                valid_query_count, query_seq_idx = dtypes.int64(0), dtypes.int64(0)
                _context_found = dtypes.int64(0)
                if metadata_task_idx < cached_end:
                    batch_idx = cached_batch
                    valid_query_count = cached_count
                    query_row_idx = query_row_idx + 1
                    query_seq_idx = metadata_task_idx + cached_count - cached_end
                    _context_found = dtypes.int64(1)
                else:
                    (
                        query_row_idx,
                        batch_idx,
                        query_seq_idx,
                        valid_query_count,
                        _context_found,
                    ) = get_metadata_task_context(
                        metadata_gm,
                        seqused_q_gm,
                        cu_seqlens_q,
                        const_info,
                        metadata_task_idx,
                        self.fd_end,
                    )
                    # Packed Q has a prefix search at each batch boundary. Cache
                    # only live rows; padding and the next batch use metadata.
                    if const_expr(self.batch_mode == _BATCH_MODE_TND):
                        cached_batch = batch_idx
                        cached_count = valid_query_count
                        cached_end = (
                            metadata_task_idx + valid_query_count - query_seq_idx
                        )
                if _context_found != 0 and query_seq_idx < valid_query_count:
                    (
                        ori_kv_base_row,
                        cmp_kv_base_row,
                        ori_kv_length,
                        cmp_kv_length,
                        ori_kv_start_row,
                        ori_valid_kv_length,
                        cmp_valid_kv_length,
                        ori_tile_count,
                        kv_tile_count,
                    ) = calc_sparse_query_kv_lengths(
                        ori_topk_length_gm,
                        cmp_topk_length_gm,
                        seqused_ori_kv_gm,
                        seqused_cmp_kv_gm,
                        cmp_residual_kv_gm,
                        cu_seqlens_ori_kv,
                        cu_seqlens_cmp_kv,
                        const_info,
                        query_row_idx,
                        batch_idx,
                        query_seq_idx,
                        valid_query_count,
                    )
                is_empty_query = scalar_select(
                    ori_valid_kv_length == 0,
                    scalar_select(
                        cmp_valid_kv_length == 0, dtypes.int64(1), dtypes.int64(0)
                    ),
                    dtypes.int64(0),
                )
                if ori_valid_kv_length == 0 and cmp_valid_kv_length == 0:
                    self.vector_block.copy_out_empty_query(
                        attention_out_gm,
                        softmax_lse_gm,
                        const_info,
                        query_row_idx,
                        head_start,
                        valid_head_count,
                    )
                segment_begin = scalar_select(metadata_task_idx == 0, self.fd_start, 0)
                segment_end = kv_tile_count
                if metadata_task_idx + 1 == metadata_task_count and self.fd_end > 0:
                    segment_end = min(segment_end, self.fd_end)
                kv_tile_count = max(dtypes.int64(0), segment_end - segment_begin)
                steps = kv_tile_count
            for step in range(steps):
                kv_tile_idx = scalar_select(is_draining, -1, step)
                kv_lower_rows_l1_write, kv_upper_rows_l1_write, indices_read = (
                    self.process_vector_step(
                        ori_kv_gm,
                        cmp_kv_gm,
                        ori_sparse_indices_gm,
                        cmp_sparse_indices_gm,
                        ori_block_table_gm,
                        cmp_block_table_gm,
                        ori_kv_byte_offsets_gm,
                        cmp_kv_byte_offsets_gm,
                        attention_out_gm,
                        softmax_lse_gm,
                        const_info,
                        pipeline_tick,
                        active_query_idx,
                        query_row_idx,
                        kv_tile_idx,
                        ori_valid_kv_length,
                        cmp_valid_kv_length,
                        ori_tile_count,
                        kv_tile_count,
                        prior_query_tile_count,
                        batch_idx,
                        ori_kv_base_row,
                        cmp_kv_base_row,
                        ori_kv_length,
                        cmp_kv_length,
                        ori_kv_start_row,
                        valid_head_count,
                        kv_lower_rows_l1_write,
                        kv_upper_rows_l1_write,
                        indices_read,
                    )
                )
                pipeline_tick = pipeline_tick + 1
            if not is_draining:
                prior_query_tile_count = prior_query_tile_count + kv_tile_count
                active_query_increment = scalar_select(
                    is_empty_query == 0, dtypes.int64(1), dtypes.int64(0)
                )
                active_query_idx = active_query_idx + active_query_increment
            metadata_task_idx = metadata_task_idx + 1

        # An empty single-batch ASC metadata range has no regular task to
        # publish zero output and LSE. Handle it once, independent of KV layout.
        if const_expr(self.batch_mode == _BATCH_MODE_SINGLE):
            if metadata_task_count == 0 and get_block_idx() == 0:
                if (
                    metadata_gm[0] != 0
                    and self.fd_first_row == 0
                    and self.fd_last_row == 0
                    and self.fd_end == 0
                ):
                    for empty_row in range(dtypes.int64(const_info.query_row_count)):
                        self.vector_block.copy_out_empty_query(
                            attention_out_gm,
                            softmax_lse_gm,
                            const_info,
                            empty_row,
                            head_start,
                            valid_head_count,
                        )

    @jit
    def process_bmm1(
        self,
        kv_lower_rows_l1,
        kv_upper_rows_l1,
        query_l1,
        rows,
        load_q: cannbotdsl.Constexpr[bool],
    ):
        # KV is the M dimension of K @ Q.T. FIXP splits the 64 Q heads across AIVs.
        aligned_rows = (rows + 15) // 16 * 16
        score = self.cube_block.iterate_bmm1(
            from_tensor(
                kv_lower_rows_l1,
                dtype=dtypes.hifloat8,
                layout=make_layout(kv_lower_rows_l1.shape),
            ),
            from_tensor(
                kv_upper_rows_l1,
                dtype=dtypes.hifloat8,
                layout=make_layout(kv_upper_rows_l1.shape),
            ),
            query_l1,
            aligned_rows,
            rows,
            load_q,
        )
        target = self.buffer_storage.get_next_bmm1_res_ub(True)
        mem_copy(
            target[0:rows, 0 : self.buffer_storage.subblock_query_head_count],
            score.partition(dim=1),
            options=copy_options(unit_flag=3),
        )

    @jit
    def process_bmm2(self, kv_tile_idx, kv_lower_rows_l1, kv_upper_rows_l1, rows):
        bmm2_a_l1 = self.buffer_storage.cross_core_rings["bmm2_a_l1_ring"].next_read()
        (
            attention_acc_lower_d_ub,
            bmm2_res_lower_d_ub,
            attention_acc_upper_d_ub,
            bmm2_res_upper_d_ub,
        ) = self.buffer_storage.get_next_bmm2_res_ub_buffers(True)
        self.cube_block.iterate_bmm2(
            kv_tile_idx,
            (rows + 31) // 32 * 32,
            from_tensor(
                kv_lower_rows_l1,
                dtype=dtypes.hifloat8,
                layout=make_layout(kv_lower_rows_l1.shape),
            ),
            from_tensor(
                kv_upper_rows_l1,
                dtype=dtypes.hifloat8,
                layout=make_layout(kv_upper_rows_l1.shape),
            ),
            from_tensor(
                bmm2_a_l1, dtype=dtypes.hifloat8, layout=make_layout(bmm2_a_l1.shape)
            ),
            attention_acc_lower_d_ub,
            bmm2_res_lower_d_ub,
            attention_acc_upper_d_ub,
            bmm2_res_upper_d_ub,
        )

    @jit
    def process_cube(
        self,
        q,
        ori_topk_length_gm,
        cmp_topk_length_gm,
        seqused_ori_kv_gm,
        seqused_cmp_kv_gm,
        cmp_residual_kv_gm,
        metadata_gm,
        seqused_q_gm,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        const_info,
    ):
        metadata_task_count = get_metadata_task_count(
            metadata_gm, seqused_q_gm, cu_seqlens_q, const_info, self.fd_end
        )
        metadata_task_idx = dtypes.int64(0)
        active_query_idx = dtypes.int64(0)
        (
            metadata_task_idx,
            query_row_idx,
            _batch,
            _ori_base,
            _cmp_base,
            _ori_kv_len,
            _cmp_kv_len,
            _ori_begin,
            ori_valid_kv_length,
            cmp_valid_kv_length,
            ori_tile_count,
            kv_tile_count,
            found,
        ) = get_next_nonempty_metadata_task(
            ori_topk_length_gm,
            cmp_topk_length_gm,
            seqused_ori_kv_gm,
            seqused_cmp_kv_gm,
            cmp_residual_kv_gm,
            metadata_gm,
            seqused_q_gm,
            cu_seqlens_q,
            cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv,
            const_info,
            metadata_task_idx,
            metadata_task_count,
            self.fd_start,
            self.fd_end,
        )
        if found != 0:
            # Keep the split tail on the metadata path.
            batch_end, ori_cap, cmp_cap, restored, fast_stop = self.batch_bounds(
                _batch,
                metadata_task_idx,
                metadata_task_count,
                query_row_idx,
                _ori_kv_len,
                _cmp_kv_len,
                cu_seqlens_q,
                seqused_q_gm,
                seqused_ori_kv_gm,
                seqused_cmp_kv_gm,
                cmp_residual_kv_gm,
                const_info,
            )
            queued_ori, queued_cmp = dtypes.int64(0), dtypes.int64(0)
            if metadata_task_idx + 1 < fast_stop:
                queued_ori, queued_cmp = self.next_lengths(
                    query_row_idx + 1,
                    batch_end,
                    ori_cap,
                    cmp_cap,
                    restored,
                    ori_topk_length_gm,
                    cmp_topk_length_gm,
                    const_info,
                )
            current_q = self.cube_block.copy_q_gm_to_l1(
                q, query_row_idx, const_info.num_heads_q
            )
            # The two L1 buffers hold the lower and upper KV-row halves of this tile.
            kv_lower_rows_l1, kv_upper_rows_l1 = (
                self.buffer_storage.get_next_kv_l1_buffers(False)
            )
            self.process_bmm1(
                kv_lower_rows_l1,
                kv_upper_rows_l1,
                current_q,
                self.tile_kv_rows(
                    query_row_idx,
                    0,
                    ori_valid_kv_length,
                    cmp_valid_kv_length,
                    ori_tile_count,
                ),
                True,
            )
            has_current_query = dtypes.int64(1)
            while has_current_query != 0:
                next_q = current_q
                next_task_idx = metadata_task_idx + 1
                next_kv_tile_count = dtypes.int64(0)
                next_query_row_idx = dtypes.int64(0)
                _next_ori_length = dtypes.int64(0)
                _next_cmp_length = dtypes.int64(0)
                _next_ori_tile_count = dtypes.int64(0)
                next_found = dtypes.int64(0)
                if queued_ori > 0 or queued_cmp > 0:
                    next_query_row_idx = query_row_idx + 1
                    _next_ori_length, _next_cmp_length = queued_ori, queued_cmp
                    _next_ori_tile_count = (
                        queued_ori + _BASE_TILE_SIZE - 1
                    ) // _BASE_TILE_SIZE
                    next_kv_tile_count = (
                        _next_ori_tile_count
                        + (queued_cmp + _BASE_TILE_SIZE - 1) // _BASE_TILE_SIZE
                    )
                    next_found = dtypes.int64(1)
                else:
                    (
                        next_task_idx,
                        next_query_row_idx,
                        _next_batch,
                        _next_ori_base,
                        _next_cmp_base,
                        _next_ori_kv_len,
                        _next_cmp_kv_len,
                        _next_ori_begin,
                        _next_ori_length,
                        _next_cmp_length,
                        _next_ori_tile_count,
                        next_kv_tile_count,
                        next_found,
                    ) = get_next_nonempty_metadata_task(
                        ori_topk_length_gm,
                        cmp_topk_length_gm,
                        seqused_ori_kv_gm,
                        seqused_cmp_kv_gm,
                        cmp_residual_kv_gm,
                        metadata_gm,
                        seqused_q_gm,
                        cu_seqlens_q,
                        cu_seqlens_ori_kv,
                        cu_seqlens_cmp_kv,
                        const_info,
                        next_task_idx,
                        metadata_task_count,
                        self.fd_start,
                        self.fd_end,
                    )
                    if const_expr(self.batch_mode != _BATCH_MODE_SINGLE):
                        # The scanner may have skipped empty batches. Rebase using its actual task.
                        if next_found != 0 and next_task_idx >= fast_stop:
                            batch_end, ori_cap, cmp_cap, restored, fast_stop = (
                                self.batch_bounds(
                                    _next_batch,
                                    next_task_idx,
                                    metadata_task_count,
                                    next_query_row_idx,
                                    _next_ori_kv_len,
                                    _next_cmp_kv_len,
                                    cu_seqlens_q,
                                    seqused_q_gm,
                                    seqused_ori_kv_gm,
                                    seqused_cmp_kv_gm,
                                    cmp_residual_kv_gm,
                                    const_info,
                                )
                            )
                if next_found != 0:
                    # Prefetch all 512 columns of the next Q into the other L1 slot.
                    next_q = self.cube_block.copy_q_gm_to_l1(
                        q,
                        next_query_row_idx,
                        const_info.num_heads_q,
                    )
                queued_ori, queued_cmp = dtypes.int64(0), dtypes.int64(0)
                if next_task_idx + 1 < fast_stop:
                    queued_ori, queued_cmp = self.next_lengths(
                        next_query_row_idx + 1,
                        batch_end,
                        ori_cap,
                        cmp_cap,
                        restored,
                        ori_topk_length_gm,
                        cmp_topk_length_gm,
                        const_info,
                    )
                for kv_tile_idx in range(kv_tile_count - 1):
                    previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                    )
                    kv_lower_rows_l1, kv_upper_rows_l1 = (
                        self.buffer_storage.get_next_kv_l1_buffers(False)
                    )
                    self.process_bmm1(
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                        current_q,
                        self.tile_kv_rows(
                            query_row_idx,
                            kv_tile_idx + 1,
                            ori_valid_kv_length,
                            cmp_valid_kv_length,
                            ori_tile_count,
                        ),
                        False,
                    )
                    self.process_bmm2(
                        kv_tile_idx,
                        previous_kv_lower_rows_l1,
                        previous_kv_upper_rows_l1,
                        self.tile_kv_rows(
                            query_row_idx,
                            kv_tile_idx,
                            ori_valid_kv_length,
                            cmp_valid_kv_length,
                            ori_tile_count,
                        ),
                    )
                previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                    kv_lower_rows_l1,
                    kv_upper_rows_l1,
                )
                if next_found != 0:
                    kv_lower_rows_l1, kv_upper_rows_l1 = (
                        self.buffer_storage.get_next_kv_l1_buffers(False)
                    )
                    self.process_bmm1(
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                        next_q,
                        self.tile_kv_rows(
                            next_query_row_idx,
                            0,
                            _next_ori_length,
                            _next_cmp_length,
                            _next_ori_tile_count,
                        ),
                        True,
                    )
                self.process_bmm2(
                    kv_tile_count - 1,
                    previous_kv_lower_rows_l1,
                    previous_kv_upper_rows_l1,
                    self.tile_kv_rows(
                        query_row_idx,
                        kv_tile_count - 1,
                        ori_valid_kv_length,
                        cmp_valid_kv_length,
                        ori_tile_count,
                    ),
                )
                ori_valid_kv_length = _next_ori_length
                cmp_valid_kv_length = _next_cmp_length
                ori_tile_count = _next_ori_tile_count
                kv_tile_count = next_kv_tile_count
                query_row_idx = next_query_row_idx
                metadata_task_idx = next_task_idx
                current_q = next_q
                active_query_idx = active_query_idx + 1
                has_current_query = next_found

    @jit
    def batch_bounds(
        self,
        batch,
        metadata_task_idx,
        metadata_task_count,
        query_row_idx,
        ori_rows,
        cmp_rows,
        cu_seqlens_q,
        seqused_q_gm,
        seqused_ori_kv_gm,
        seqused_cmp_kv_gm,
        cmp_residual_kv_gm,
        const_info,
    ):
        # Reconstruct causal CMP length before applying the sparse width limit.
        batch_start = batch * const_info.query_rows_per_batch
        batch_end = batch_start + const_info.query_rows_per_batch
        if const_expr(self.batch_mode == _BATCH_MODE_TND):
            batch_start = dtypes.int64(cu_seqlens_q[batch])
            batch_end = dtypes.int64(cu_seqlens_q[batch + 1])
        if const_info.has_seqused_q != 0:
            batch_end = min(batch_end, batch_start + dtypes.int64(seqused_q_gm[batch]))
        ori_cap = effective_kv_length(
            ori_rows, seqused_ori_kv_gm, const_info.has_seqused_ori_kv, batch
        )
        cmp_cap = effective_kv_length(
            cmp_rows, seqused_cmp_kv_gm, const_info.has_seqused_cmp_kv, batch
        )
        restored = cmp_cap * const_info.cmp_ratio
        if const_info.cmp_mask_mode == _MASK_CAUSAL and const_info.cmp_ratio != 1:
            restored = restored + dtypes.int64(cmp_residual_kv_gm[batch])
        cmp_cap = min(cmp_cap, dtypes.int64(const_info.cmp_sparse_index_width))
        fast_stop = min(
            metadata_task_count - scalar_select(self.fd_end > 0, 1, 0),
            metadata_task_idx + batch_end - query_row_idx,
        )
        return batch_end, ori_cap, cmp_cap, restored, fast_stop

    @jit
    def next_lengths(
        self, row, batch_end, ori_cap, cmp_cap, restored, ori_length, cmp_length, info
    ):
        begin, end = dtypes.int64(0), ori_cap
        position = ori_cap - batch_end + row
        if info.ori_mask_mode == _MASK_CAUSAL:
            end = min(ori_cap, position + 1)
        if info.ori_mask_mode == _MASK_SLIDING_WINDOW:
            if info.ori_win_left >= 0:
                begin = max(dtypes.int64(0), position - info.ori_win_left)
            if info.ori_win_right >= 0:
                end = min(ori_cap, position + info.ori_win_right + 1)
        ori = end - begin
        if const_expr(not self.is_ori_dense):
            ori = min(ori, dtypes.int64(info.ori_sparse_index_width))
            if info.has_ori_topk_length != 0:
                ori = min(ori, dtypes.int64(ori_length[row]))
        cmp = cmp_cap
        if info.cmp_mask_mode == _MASK_CAUSAL:
            cmp = min(
                cmp,
                max(dtypes.int64(0), restored - batch_end + row + 1) // info.cmp_ratio,
            )
        if info.has_cmp_topk_length != 0:
            cmp = min(cmp, dtypes.int64(cmp_length[row]))
        return max(ori, dtypes.int64(0)), max(cmp, dtypes.int64(0))

    @jit
    def tile_kv_rows(self, row, tile, ori_length, cmp_length, ori_tiles):
        logical_tile = tile + scalar_select(row == self.fd_first_row, self.fd_start, 0)
        cmp = logical_tile >= ori_tiles
        stream_tile = scalar_select(cmp, logical_tile - ori_tiles, logical_tile)
        remaining = scalar_select(cmp, cmp_length, ori_length) - stream_tile * 128
        return scalar_select(remaining < 128, remaining, 128)


class HighPerfQuantSparseFlashMlaV2Launcher:
    def __init__(self, dtype):
        self.dtype = dtype

    @host
    def run(
        self,
        q: Tensor,
        ori_kv_gm: Tensor,
        cmp_kv_gm: Tensor,
        q_descale_gm: Tensor,
        ori_descale_gm: Tensor,
        cmp_descale_gm: Tensor,
        ori_sparse_indices_gm: Tensor,
        cmp_sparse_indices_gm: Tensor,
        ori_block_table_gm: Tensor,
        cmp_block_table_gm: Tensor,
        ori_kv_byte_offsets_gm: Tensor,
        cmp_kv_byte_offsets_gm: Tensor,
        ori_topk_length_gm: Tensor,
        cmp_topk_length_gm: Tensor,
        seqused_ori_kv_gm: Tensor,
        seqused_cmp_kv_gm: Tensor,
        cmp_residual_kv_gm: Tensor,
        metadata_gm: Tensor,
        seqused_q_gm: Tensor,
        cu_seqlens_q: Tensor,
        cu_seqlens_ori_kv: Tensor,
        cu_seqlens_cmp_kv: Tensor,
        sinks_gm: Tensor,
        attention_out_gm: Tensor,
        softmax_lse_gm: Tensor,
        const_info: HighPerfQsmlaConstInfo,
        blocks: dtypes.int32,
        fd_workspace_gm: Tensor,
        batch_mode: cannbotdsl.Constexpr[int],
        kv_mode: cannbotdsl.Constexpr[int],
        is_ori_dense: cannbotdsl.Constexpr[bool],
        pa_scalar: cannbotdsl.Constexpr[bool],
        pa_offset_narrow: cannbotdsl.Constexpr[bool | None],
    ):
        # Explicit compile-time arguments distinguish AOT symbols for identical tensor ABIs.
        QuantSparseN64Kernel(
            _QUERY_HEAD_TILE_SIZE,
            self.dtype,
            batch_mode,
            kv_mode,
            is_ori_dense,
            pa_scalar,
            pa_offset_narrow,
        )[blocks](
            q,
            ori_kv_gm,
            cmp_kv_gm,
            q_descale_gm,
            ori_descale_gm,
            cmp_descale_gm,
            ori_sparse_indices_gm,
            cmp_sparse_indices_gm,
            ori_block_table_gm,
            cmp_block_table_gm,
            ori_kv_byte_offsets_gm,
            cmp_kv_byte_offsets_gm,
            ori_topk_length_gm,
            cmp_topk_length_gm,
            seqused_ori_kv_gm,
            seqused_cmp_kv_gm,
            cmp_residual_kv_gm,
            metadata_gm,
            seqused_q_gm,
            cu_seqlens_q,
            cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv,
            sinks_gm,
            attention_out_gm,
            softmax_lse_gm,
            const_info,
            fd_workspace_gm,
        )


def _quant_sparse_n64_tensor_specs(storage_dtype):
    tensor_types = (
        ("q_numel", dtypes.uint8),
        ("ori_kv_numel", dtypes.uint8),
        ("cmp_numel", dtypes.uint8),
        ("q_descale_numel", dtypes.float32),
        ("ori_descale_numel", dtypes.float32),
        ("cmp_descale_numel", dtypes.float32),
        ("ori_index_numel", dtypes.int32),
        ("cmp_index_numel", dtypes.int32),
        ("ori_block_table_numel", dtypes.int32),
        ("cmp_block_table_numel", dtypes.int32),
        ("ori_physical_numel", dtypes.int32),
        ("cmp_physical_numel", dtypes.int32),
        ("ori_length_numel", dtypes.int32),
        ("cmp_length_numel", dtypes.int32),
        ("ori_seqused_numel", dtypes.int32),
        ("cmp_seqused_numel", dtypes.int32),
        ("residual_numel", dtypes.int32),
        ("metadata_numel", dtypes.int32),
        ("q_length_numel", dtypes.int32),
        ("cu_q_numel", dtypes.int32),
        ("cu_ori_kv_numel", dtypes.int32),
        ("cu_cmp_kv_numel", dtypes.int32),
        ("sink_numel", dtypes.float32),
        ("out_numel", dtypes.bfloat16),
        ("lse_numel", dtypes.float32),
        ("fd_workspace_numel", dtypes.float32),
    )
    specs = [
        TensorSpec((Dim(name, min=0 if name == "lse_numel" else 1),), dtype)
        for name, dtype in tensor_types
    ]
    return specs


def _compile_quant_sparse_n64_variant(
    storage_dtype,
    batch_mode,
    kv_mode,
    is_ori_dense,
    pa_scalar=False,
    pa_offset_narrow=None,
):
    specs = _quant_sparse_n64_tensor_specs(storage_dtype)
    return cannbotdsl.compile(
        HighPerfQuantSparseFlashMlaV2Launcher(storage_dtype).run,
        *specs[:-1],
        HighPerfQsmlaConstInfo,
        dtypes.int32,
        specs[-1],
        batch_mode,
        kv_mode,
        is_ori_dense,
        pa_scalar,
        pa_offset_narrow,
    )


@aot.compile_cache
def _compile_quant_sparse_n64(dtype, batch_mode, kv_mode, is_ori_dense, pa_narrow):
    storage_dtype = _DSL_DTYPE_BY_LABEL[dtype]
    batch_mode_value = _BATCH_MODE_BY_LABEL[batch_mode]
    pa_scalar = kv_mode == "pa_scalar"
    kv_mode_value = _KV_MODE_BY_LABEL["pa" if pa_scalar else kv_mode]
    with _compilation_environment():
        return _compile_quant_sparse_n64_variant(
            storage_dtype,
            batch_mode_value,
            kv_mode_value,
            is_ori_dense,
            pa_scalar=pa_scalar,
            pa_offset_narrow=pa_narrow if kv_mode in ("pa", "pa_segmented") else None,
        )


def _get_compiled_quant_sparse_n64(dtype, batch_mode, kv_mode, is_ori_dense, pa_narrow):
    vector_pa = kv_mode in ("pa", "pa_segmented")
    if vector_pa and not isinstance(pa_narrow, bool):
        raise ValueError("Vector address route requires byte-offset configuration")
    return _compile_quant_sparse_n64(
        dtype,
        batch_mode,
        kv_mode,
        is_ori_dense,
        pa_narrow if vector_pa else False,
    )


@dataclass(frozen=True)
class PaConfiguration:
    ori_columns: int
    cmp_columns: int
    narrow: bool
    rows: int
    ori_window: int
    cmp_window: int
    segmented: bool


def _pa_aligned_columns(columns):
    return (columns + _BASE_TILE_SIZE - 1) // _BASE_TILE_SIZE * _BASE_TILE_SIZE


def _pa_packed_table_elements(ori_width, cmp_width):
    # Page table reads cover at least one FP32 vector and align to 32 bytes.
    return sum(
        max(_FP32_VECTOR_LENGTH, (width + 7) // 8 * 8)
        for width in (ori_width, cmp_width)
        if width
    )


def _pa_uses_narrow_offsets(call):
    if os.environ.get("QSMLA_PA_OFFSET_WIDTH", "auto") == "64":
        return False
    return all(
        ((kv.shape[0] - 1) * kv.stride(0) + kv.shape[1] * _HEAD_DIM) * kv.element_size()
        <= 1 << 32
        for kv in (call.ori_kv, call.cmp_kv)
        if kv is not None
    )


def _pa_window_configuration(ori_k, cmp_k, table_elements, narrow):
    # Reserve 64 elements for the two 24-word length views and alignment.
    sides = bool(ori_k) + bool(cmp_k)
    segmented = table_elements + 64 + _BASE_TILE_SIZE * sides > _PA_INPUT_ELEMS
    if segmented:
        table_elements = 0
    input_capacity = _PA_INPUT_ELEMS - table_elements - 64
    output_capacity = _PA_OUTPUT_ELEMS * (2 if narrow else 1)
    ori_columns, cmp_columns = _pa_aligned_columns(ori_k), _pa_aligned_columns(cmp_k)
    rows = min(
        _PA_ROWS_NARROW if narrow else _PA_ROWS_WIDE,
        input_capacity // (ori_k + cmp_k),
        output_capacity // (ori_columns + cmp_columns),
    )
    ori_window, cmp_window = ori_k, cmp_k
    if rows < 1:
        rows = 1
        width = (
            min(input_capacity, output_capacity)
            // sides
            // _BASE_TILE_SIZE
            * _BASE_TILE_SIZE
        )
        if width == 0:
            return None
        ori_window, cmp_window = min(ori_k, width), min(cmp_k, width)
    packed = (
        table_elements
        + sum((rows * w + 7) // 8 * 8 for w in (ori_window, cmp_window))
        + 48
    )
    output = rows * (_pa_aligned_columns(ori_window) + _pa_aligned_columns(cmp_window))
    if packed > _PA_INPUT_ELEMS or output > output_capacity:
        return None
    return PaConfiguration(
        ori_columns, cmp_columns, narrow, rows, ori_window, cmp_window, segmented
    )


def _pa_configuration(call, storage, prepared):
    ori_k = 0 if call.is_ori_dense else prepared.ori_indices.shape[-1]
    cmp_k = prepared.cmp_indices.shape[-1] if call.has_cmp else 0
    table_elements = _pa_packed_table_elements(
        storage.ori.table_width if ori_k else 0,
        storage.cmp.table_width if cmp_k else 0,
    )
    return _pa_window_configuration(
        ori_k, cmp_k, table_elements, _pa_uses_narrow_offsets(call)
    )


def _prepare_pa_workspace(prepared, config):
    # One ORI+CMP address table. The two ABI arguments alias the same allocation.
    words = (
        (prepared.query.shape[0] + _VECTOR_SUBBLOCKS * prepared.cube_core_count)
        * (config.ori_columns + config.cmp_columns)
        * (1 if config.narrow else 2)
    )
    return torch.empty(words, dtype=torch.int32, device=prepared.query.device)


def _pa_division_params(page_size):
    if page_size <= 0:
        return 0, 0, 0
    is_power_of_two = page_size & (page_size - 1) == 0
    return (
        0 if page_size == 1 else ((1 << 32) + page_size - 1) // page_size,
        page_size.bit_length() - 1 if is_power_of_two else 0,
        int(is_power_of_two),
    )


@dataclass(frozen=True)
class QuantSparseN64Cache:
    tensor: object
    rows: int
    page_size: int = 0
    stride_rows: int = 0
    table_width: int = 0
    stride_elems: int = 0


@dataclass(frozen=True)
class QuantSparseN64Storage:
    ori: QuantSparseN64Cache
    cmp: QuantSparseN64Cache


@dataclass(frozen=True)
class QuantSparseN64Prepared:
    query: torch.Tensor
    ori_indices: torch.Tensor
    cmp_indices: object
    ori_topk_length: object
    cmp_topk_length: object
    lse_shape: tuple
    cube_core_count: int


@dataclass(frozen=True)
class QuantSparseN64Lengths:
    ori_topk_length_gm: torch.Tensor
    cmp_topk_length_gm: torch.Tensor
    seqused_ori_kv_gm: torch.Tensor
    seqused_cmp_kv_gm: torch.Tensor


@dataclass(frozen=True)
class QuantSparseN64Scratch:
    ori_table: torch.Tensor
    cmp_table: torch.Tensor
    ori_kv_byte_offsets_gm: torch.Tensor
    cmp_kv_byte_offsets_gm: torch.Tensor
    cmp_residual_kv_gm: torch.Tensor
    metadata_tensor: torch.Tensor
    seqused_q_gm: torch.Tensor
    cu_q: torch.Tensor
    cu_ori_kv: torch.Tensor
    cu_cmp_kv: torch.Tensor
    sinks_gm: torch.Tensor
    fd_workspace_gm: torch.Tensor


def _prepare_n64_pa_cache(kv, table):
    page_size = kv.shape[1]
    stride_elems = kv.stride(0)
    storage_elements = (kv.shape[0] - 1) * stride_elems + page_size * _HEAD_DIM
    return QuantSparseN64Cache(
        tensor=kv.as_strided((storage_elements,), (1,)),
        rows=page_size * table.shape[1],
        page_size=page_size,
        table_width=table.shape[1],
        stride_elems=stride_elems,
    )


def _prepare_n64_linear_cache(kv):
    rows = kv.shape[1] if kv.ndim == _BSND_RANK else kv.shape[0]
    return QuantSparseN64Cache(kv.view(-1, 1, _HEAD_DIM), rows)


def _prepare_n64_storage(call):
    if call.pa_mode:
        ori = _prepare_n64_pa_cache(call.ori_kv, call.ori_block_table)
        cmp = (
            _prepare_n64_pa_cache(call.cmp_kv, call.cmp_block_table)
            if call.has_cmp
            else QuantSparseN64Cache(None, 0)
        )
    else:
        ori = _prepare_n64_linear_cache(call.ori_kv)
        cmp = (
            _prepare_n64_linear_cache(call.cmp_kv)
            if call.has_cmp
            else QuantSparseN64Cache(None, 0)
        )
    return QuantSparseN64Storage(ori, cmp)


def _reshape_optional_length(tensor):
    return None if tensor is None else tensor.reshape(-1)


def _prepare_n64_call_descriptors(call, layout, cube_core_count):
    query_row_count = call.q.numel() // (call.q.shape[-2] * _HEAD_DIM)
    ori_k = 1 if call.is_ori_dense else call.ori_sparse_indices.shape[-1]
    ori_sparse_indices_gm = (
        torch.empty((query_row_count, 1, 1), dtype=torch.int32, device=call.q.device)
        if call.is_ori_dense
        else call.ori_sparse_indices.reshape(query_row_count, 1, ori_k)
    )
    cmp_sparse_indices_gm = (
        None
        if call.cmp_sparse_indices is None
        else call.cmp_sparse_indices.reshape(
            query_row_count, 1, call.cmp_sparse_indices.shape[-1]
        )
    )
    lse_shape = (
        (1, query_row_count, call.q.shape[-2])
        if call.layout_q == "TND"
        else (
            layout.batch_count,
            1,
            layout.query_rows_per_batch,
            call.q.shape[-2],
        )
    )
    return QuantSparseN64Prepared(
        query=call.q.reshape(query_row_count, call.q.shape[-2], _HEAD_DIM),
        ori_indices=ori_sparse_indices_gm,
        cmp_indices=cmp_sparse_indices_gm,
        ori_topk_length=_reshape_optional_length(call.ori_topk_length),
        cmp_topk_length=_reshape_optional_length(call.cmp_topk_length),
        lse_shape=lse_shape if call.return_softmax_lse else (0,),
        cube_core_count=cube_core_count,
    )


def _prepare_n64_length_descriptors(call, prepared):
    ori_topk_length_gm = (
        prepared.ori_topk_length
        if prepared.ori_topk_length is not None
        else torch.empty(1, dtype=torch.int32, device=prepared.query.device)
    )
    cmp_topk_length_gm = (
        prepared.cmp_topk_length
        if prepared.cmp_topk_length is not None
        else torch.empty(1, dtype=torch.int32, device=prepared.query.device)
    )
    seqused_ori_kv_gm = (
        call.seqused_ori_kv
        if call.seqused_ori_kv is not None
        else torch.empty(1, dtype=torch.int32, device=prepared.query.device)
    )
    seqused_cmp_kv_gm = (
        call.seqused_cmp_kv
        if call.seqused_cmp_kv is not None
        else torch.empty(1, dtype=torch.int32, device=prepared.query.device)
    )
    return QuantSparseN64Lengths(
        ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm
    )


def _prepare_n64_scratch(call, prepared, pa_config):
    empty_int32 = torch.empty(1, dtype=torch.int32, device=prepared.query.device)
    ori_table = (
        call.ori_block_table if call.ori_block_table is not None else empty_int32
    )
    cmp_table = call.cmp_block_table if call.cmp_block_table is not None else ori_table
    offsets = _prepare_pa_workspace(prepared, pa_config) if pa_config else empty_int32
    cmp_residual_kv_gm = (
        call.cmp_residual_kv if call.cmp_residual_kv is not None else empty_int32
    )
    seqused_q_gm = call.seqused_q if call.seqused_q is not None else empty_int32
    cu_q = call.cu_seqlens_q if call.cu_seqlens_q is not None else empty_int32
    cu_ori_kv = (
        call.cu_seqlens_ori_kv if call.cu_seqlens_ori_kv is not None else empty_int32
    )
    cu_cmp_kv = (
        call.cu_seqlens_cmp_kv if call.cu_seqlens_cmp_kv is not None else empty_int32
    )
    sinks_gm = (
        call.sinks
        if call.sinks is not None
        else torch.empty(1, dtype=torch.float32, device=prepared.query.device)
    )
    return QuantSparseN64Scratch(
        ori_table=ori_table,
        cmp_table=cmp_table,
        ori_kv_byte_offsets_gm=offsets,
        cmp_kv_byte_offsets_gm=offsets,
        cmp_residual_kv_gm=cmp_residual_kv_gm,
        metadata_tensor=call.metadata,
        seqused_q_gm=seqused_q_gm,
        cu_q=cu_q,
        cu_ori_kv=cu_ori_kv,
        cu_cmp_kv=cu_cmp_kv,
        sinks_gm=sinks_gm,
        fd_workspace_gm=torch.empty(
            2 * prepared.cube_core_count * (prepared.query.shape[1] * _HEAD_DIM + 128),
            dtype=torch.float32,
            device=prepared.query.device,
        ),
    )


def _build_n64_runtime_constants(call, layout, storage, prepared, pa_config):
    ori_reciprocal, ori_shift, ori_pow2 = _pa_division_params(storage.ori.page_size)
    cmp_reciprocal, cmp_shift, cmp_pow2 = _pa_division_params(storage.cmp.page_size)
    const_info = HighPerfQsmlaConstInfo(
        query_row_count=prepared.query.shape[0],
        ori_kv_capacity=storage.ori.rows,
        cmp_kv_capacity=storage.cmp.rows if call.has_cmp else 0,
        cmp_sparse_index_width=prepared.cmp_indices.shape[2] if call.has_cmp else 0,
        has_cmp_topk_length=int(prepared.cmp_topk_length is not None),
        num_heads_q=prepared.query.shape[1],
        has_sink=int(call.sinks is not None),
        return_softmax_lse=int(call.return_softmax_lse),
        ori_sparse_index_width=prepared.ori_indices.shape[2],
        ori_win_left=call.ori_win_left,
        ori_win_right=call.ori_win_right,
        has_ori_topk_length=int(prepared.ori_topk_length is not None),
        has_seqused_ori_kv=int(call.seqused_ori_kv is not None),
        has_seqused_cmp_kv=int(call.seqused_cmp_kv is not None),
        has_cmp=int(call.has_cmp),
        batch_mode=_BATCH_MODE_BY_LABEL[layout.batch_mode],
        batch_count=layout.batch_count,
        query_rows_per_batch=(
            prepared.query.shape[0]
            if layout.batch_count == 1
            else layout.query_rows_per_batch
        ),
        cube_core_count=prepared.cube_core_count,
        has_seqused_q=int(call.seqused_q is not None),
        ori_mask_mode=call.ori_mask_mode,
        cmp_mask_mode=call.cmp_mask_mode,
        cmp_ratio=call.cmp_ratio,
        is_ori_dense=int(call.is_ori_dense),
        kv_mode=_KV_MODE_BY_LABEL[("pa" if call.pa_mode else "linear")],
        ori_page_size=storage.ori.page_size,
        cmp_page_size=storage.cmp.page_size if call.has_cmp else 0,
        ori_page_stride_rows=storage.ori.stride_rows,
        cmp_page_stride_rows=storage.cmp.stride_rows if call.has_cmp else 0,
        ori_page_stride_elems=storage.ori.stride_elems,
        cmp_page_stride_elems=storage.cmp.stride_elems if call.has_cmp else 0,
        ori_page_stride_byte_low=(storage.ori.stride_elems * _INPUT_BYTES) & 0xFFFFFFFF,
        ori_page_stride_byte_high=(storage.ori.stride_elems * _INPUT_BYTES) >> 32,
        cmp_page_stride_byte_low=(
            (storage.cmp.stride_elems * _INPUT_BYTES) & 0xFFFFFFFF
        )
        if call.has_cmp
        else 0,
        cmp_page_stride_byte_high=((storage.cmp.stride_elems * _INPUT_BYTES) >> 32)
        if call.has_cmp
        else 0,
        ori_block_table_width=storage.ori.table_width,
        cmp_block_table_width=storage.cmp.table_width if call.has_cmp else 0,
        pa_group_rows=pa_config.rows if pa_config else 0,
        pa_ori_window=pa_config.ori_window if pa_config else 0,
        pa_cmp_window=pa_config.cmp_window if pa_config else 0,
        ori_page_size_reciprocal=ori_reciprocal,
        cmp_page_size_reciprocal=cmp_reciprocal if call.has_cmp else 0,
        ori_page_size_log2=ori_shift,
        cmp_page_size_log2=cmp_shift if call.has_cmp else 0,
        ori_page_size_is_power_of_two=ori_pow2,
        cmp_page_size_is_power_of_two=cmp_pow2 if call.has_cmp else 0,
        softmax_scale=call.softmax_scale,
    )
    return const_info


def _pack_n64_kernel_arguments(
    call, prepared, storage, lengths, scratch, outputs, const_info
):
    cmp_kv_gm = storage.cmp.tensor if call.has_cmp else storage.ori.tensor
    cmp_sparse_indices_gm = (
        prepared.cmp_indices if call.has_cmp else prepared.ori_indices
    )
    arguments = (
        prepared.query.view(-1),
        storage.ori.tensor.reshape(-1),
        cmp_kv_gm.reshape(-1),
        call.q_descale,
        call.ori_kv_descale,
        call.cmp_kv_descale if call.has_cmp else call.ori_kv_descale,
        prepared.ori_indices.view(-1),
        cmp_sparse_indices_gm.view(-1),
        scratch.ori_table.view(-1),
        scratch.cmp_table.view(-1),
        scratch.ori_kv_byte_offsets_gm,
        scratch.cmp_kv_byte_offsets_gm,
        lengths.ori_topk_length_gm,
        lengths.cmp_topk_length_gm,
        lengths.seqused_ori_kv_gm,
        lengths.seqused_cmp_kv_gm,
        scratch.cmp_residual_kv_gm,
        scratch.metadata_tensor,
        scratch.seqused_q_gm,
        scratch.cu_q.reshape(-1),
        scratch.cu_ori_kv.reshape(-1),
        scratch.cu_cmp_kv.reshape(-1),
        scratch.sinks_gm,
        *(tensor.reshape(-1) for tensor in outputs),
        const_info,
        prepared.cube_core_count,
        scratch.fd_workspace_gm,
    )
    return arguments


def _prepare_kernel_arguments(call, layout, storage, prepared):
    """Pack validated host descriptors without changing the device argument ABI."""
    pa_config = _pa_configuration(call, storage, prepared) if call.pa_mode else None
    if pa_config:
        kv_mode = "pa_segmented" if pa_config.segmented else "pa"
    else:
        kv_mode = "pa_scalar" if call.pa_mode else "linear"
    dtype_label = _storage_dtype_label(prepared.query.dtype)
    outputs = (
        torch.empty_like(
            prepared.query, dtype=torch.bfloat16, memory_format=torch.contiguous_format
        ),
        torch.empty(
            prepared.lse_shape, dtype=torch.float32, device=prepared.query.device
        ),
    )
    if prepared.query.shape[0] == 0:
        return (), outputs, None
    lengths = _prepare_n64_length_descriptors(call, prepared)
    scratch = _prepare_n64_scratch(call, prepared, pa_config)
    const_info = _build_n64_runtime_constants(
        call, layout, storage, prepared, pa_config
    )
    arguments = _pack_n64_kernel_arguments(
        call, prepared, storage, lengths, scratch, outputs, const_info
    )
    specialization = (
        dtype_label,
        layout.batch_mode,
        kv_mode,
        bool(call.is_ori_dense),
        pa_config.narrow if pa_config else False,
    )
    return arguments, outputs, specialization


def quant_sparse_flash_mla_v2(
    q,
    quant_mode,
    *,
    ori_kv=None,
    cmp_kv=None,
    q_descale=None,
    ori_kv_descale=None,
    cmp_kv_descale=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    softmax_scale=None,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="BSND",
    layout_kv="BSND",
    topk_value_mode=1,
    return_softmax_lse=False,
):
    """Metadata-scheduled N1<=64 sparse QSMLA, including PA KV."""
    from ..quant_sparse_flash_mla_v2 import (
        _get_available_core_counts,
        _get_qsmla_metadata_size,
    )

    _require(quant_mode == 1, "quant_mode must be 1")
    _require(
        torch.npu._get_deterministic_level() != _BATCH_CONSISTENCY_LEVEL,
        "Batch consistency mode is not supported by quant_sparse_flash_mla_v2",
    )
    call = QuantSparseN64RawInputs(
        q=q,
        ori_kv=ori_kv,
        cmp_kv=cmp_kv,
        q_descale=q_descale,
        ori_kv_descale=ori_kv_descale,
        cmp_kv_descale=cmp_kv_descale,
        ori_sparse_indices=ori_sparse_indices,
        cmp_sparse_indices=cmp_sparse_indices,
        ori_block_table=ori_block_table,
        cmp_block_table=cmp_block_table,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_ori_kv=cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
        seqused_q=seqused_q,
        seqused_ori_kv=seqused_ori_kv,
        seqused_cmp_kv=seqused_cmp_kv,
        cmp_residual_kv=cmp_residual_kv,
        ori_topk_length=ori_topk_length,
        cmp_topk_length=cmp_topk_length,
        sinks=sinks,
        metadata=metadata,
        softmax_scale=softmax_scale,
        cmp_ratio=cmp_ratio,
        ori_mask_mode=ori_mask_mode,
        cmp_mask_mode=cmp_mask_mode,
        ori_win_left=ori_win_left,
        ori_win_right=ori_win_right,
        layout_q=layout_q,
        layout_kv=layout_kv,
        topk_value_mode=topk_value_mode,
        return_softmax_lse=return_softmax_lse,
    )
    cubes, vectors = _get_available_core_counts(q.device)
    layout = quant_sparse_n64_checker.process(
        call, _get_qsmla_metadata_size(cubes, vectors)
    )
    storage = _prepare_n64_storage(call)
    # Each launched MIX block needs one AIC and two AIV lanes.
    cube_core_count = min(cubes, vectors // 2)
    _require(cube_core_count > 0, "At least one complete MIX block is required")
    prepared = _prepare_n64_call_descriptors(call, layout, cube_core_count)
    arguments, outputs, specialization = _prepare_kernel_arguments(
        call, layout, storage, prepared
    )
    if specialization is not None:
        _get_compiled_quant_sparse_n64(*specialization)(*arguments)
    attention_out_gm, softmax_lse_gm = outputs
    return attention_out_gm.view(q.shape), softmax_lse_gm


def _qsmla_n64_precompile_variants():
    """Yield finite compile keys; runtime LSE/sinks/page size/stride are absent."""
    for batch_mode, dense in product(("single", "bsnd", "tnd"), (False, True)):
        yield "hif8", batch_mode, "linear", dense, False
        yield "hif8", batch_mode, "pa_scalar", dense, False
    for dtype, batch_mode, dense, narrow in product(
        ("hif8",),
        ("single", "bsnd", "tnd"),
        (False, True),
        (True, False),
    ):
        yield dtype, batch_mode, "pa", dense, narrow
        yield dtype, batch_mode, "pa_segmented", dense, narrow


@export("quant_sparse_flash_mla_v2_n64_sparse")
def export_qsmla_n64():
    """Export all supported N64 compile configurations."""
    for specialization in _qsmla_n64_precompile_variants():
        _compile_quant_sparse_n64(*specialization)
