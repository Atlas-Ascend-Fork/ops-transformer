# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Metadata-scheduled sparse flash MLA kernels for N1 <= 64."""

from .sparse_flash_mla_checks import (
    SparseN64RawInputs,
    _BASE_TILE_SIZE,
    _BSND_RANK,
    _TND_RANK,
    _HEAD_DIM,
    _MASK_CAUSAL,
    _MASK_SLIDING_WINDOW,
    _QUERY_HEAD_TILE_SIZE,
    _require,
    sparse_n64_checker,
)
from .sparse_flash_mla_compile_env import _compilation_environment
from itertools import product
from collections import namedtuple
import math
import os
from dataclasses import dataclass, replace as dataclass_replace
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


_BITS_PER_BYTE = 8
_F32_BITS = 32
_F16_BITS = 16
_I32_BITS = 32
_VECTOR_REGISTER_BITS = 2048
_F16_BYTES = _F16_BITS // _BITS_PER_BYTE
_F32_BYTES = _F32_BITS // _BITS_PER_BYTE
_I32_BYTES = _I32_BITS // _BITS_PER_BYTE
_FD_METADATA_STRIDE = 8
_GATHER_TILE_ROWS = 16
# A 2048-bit vector holds 64 float32 values.
_FP32_VECTOR_LENGTH = _VECTOR_REGISTER_BITS // _F32_BITS
# Fixed 16-bit specialization and Cube/NZ tile dimensions.
_SMALL_QUERY_HEAD_TILE_SIZE = _QUERY_HEAD_TILE_SIZE // 2
_VECTOR_SUBBLOCKS = 2
_NZ_ROW = 16
_NZ_FACE = _NZ_ROW * _NZ_ROW
_NZ_PADDED_ROWS = _GATHER_TILE_ROWS + 1
_NZ_FRAGMENT_ELEMS = _NZ_PADDED_ROWS * _HEAD_DIM
_NZ_FRAGMENT_BYTES = _NZ_FRAGMENT_ELEMS * _F16_BYTES
_NZ_QUARTER_STRIDE = _NZ_PADDED_ROWS * _BASE_TILE_SIZE
# One 32 KiB zero tile covers all heads owned by one Vector subblock.
_ZERO_ATTENTION_HEADS = 32
_UB_VIEW_ALIGNMENT_BYTES = 32
# A DAV-3510 vector register is 2048 bits wide.
_FP16_VECTOR_LENGTH = _VECTOR_REGISTER_BITS // _F16_BITS
_KV_ROWS_PER_VECTOR = _BASE_TILE_SIZE // _VECTOR_SUBBLOCKS
_GATHER_CHUNKS = 2
_GATHER_PAIRS = _GATHER_TILE_ROWS // 2
_GATHER_ELEMS = _GATHER_TILE_ROWS * _HEAD_DIM
_GATHER_BYTES = _GATHER_ELEMS * _F16_BYTES
_RESULT_HALF_COLS = _HEAD_DIM // 2
# UB output reuses FP32 partial-output storage as 16-bit data, preserving row pitch.
_OUT_UB_ROW_ELEMS = _HEAD_DIM * _F32_BYTES // _F16_BYTES
_Q_WIDE_COLS = 3 * _BASE_TILE_SIZE
_Q_SLOT_WIDTHS = (_Q_WIDE_COLS, _Q_WIDE_COLS, _BASE_TILE_SIZE)
_Q_L1_RESERVED_BYTES = 56 * 1024
_P_L1_RESERVED_BYTES = 8 * 1024
_KV_SLOT_ELEMS = _KV_ROWS_PER_VECTOR * _HEAD_DIM
_KV_RING_DEPTH = 3
_L0A_RING_DEPTH = 4
_L0B_SLOTS = 4
_D_F32_TILES = _HEAD_DIM // _FP32_VECTOR_LENGTH
_WIDE_F32_TILES = _Q_WIDE_COLS // _FP32_VECTOR_LENGTH
_F32_NZ_TILES = _FP32_VECTOR_LENGTH // _NZ_ROW
_TILE_NZ_TILES = _BASE_TILE_SIZE // _NZ_ROW
# Physical memory arenas for this kernel; their used ranges are checked below.
_UB_ARENA_BYTES = 256 * 1024
_L0C_ARENA_BYTES = 256 * 1024
# Index load at tick 0; gather at 1; softmax at 3; output update at 4.
# Five delay-line slots retain all in-flight tiles, including the drain tick.
_VEC0_PIPELINE_DELAY = 1
_VEC1_PIPELINE_DELAY = 3
_VEC2_PIPELINE_DELAY = 4
_PIPELINE_SLOTS = _VEC2_PIPELINE_DELAY + 1
# Each slot stores pipeline metadata in the order declared by the delay-line fields.
_PIPELINE_FIELDS_PER_SLOT = 14
_PIPELINE_METADATA_SIZE = _PIPELINE_SLOTS * _PIPELINE_FIELDS_PER_SLOT
_F32_NEG_INF_BITS = 0xFF800000
_F32_POS_INF_BITS = 0x7F800000
_F32_MIN = -3.4028234663852886e38
# Host tensor ranks and public mask-mode codes.
_BATCH_MODE_SINGLE = 0
_BATCH_MODE_BSND = 1
_BATCH_MODE_TND = 2
_KV_MODE_LINEAR = 0
_KV_MODE_PA = 1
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


_STORAGE_DTYPE_LABELS = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
}
_DSL_DTYPE_BY_LABEL = {
    "bf16": dtypes.bfloat16,
    "fp16": dtypes.float16,
}
_BATCH_MODE_BY_LABEL = {
    "single": _BATCH_MODE_SINGLE,
    "bsnd": _BATCH_MODE_BSND,
    "tnd": _BATCH_MODE_TND,
}
_KV_MODE_BY_LABEL = {
    "linear": _KV_MODE_LINEAR,
    "pa": _KV_MODE_PA,
}


def _storage_dtype_label(dtype):
    try:
        return _STORAGE_DTYPE_LABELS[dtype]
    except KeyError as error:
        raise ValueError("FP16/BF16 query and KV dtypes are required") from error


@jit
def scalar_select(condition, yes, no):
    return dtypes.int64(yes) if condition else dtypes.int64(no)


def view_nz(tensor, rows, cols):
    return from_tensor(tensor, layout=make_layout((rows, cols)), data_format="nz")


def get_nz_column_tile(tensor, rows, column_tile):
    matrix = view_nz(tensor, rows, math.prod(tensor.shape) // rows)
    return tile_slice(matrix, (rows, _FP32_VECTOR_LENGTH), (0, column_tile))


def get_bmm1_operand_half(tensor, rows, row_group_idx):
    # QK joins two NZ row groups in one operand buffer.
    return from_tensor(
        tensor,
        layout=make_layout((rows, _FP32_VECTOR_LENGTH)),
        offset=row_group_idx * rows * _NZ_ROW * _F16_BYTES,
        physical_layout=make_layout(
            (
                _FP32_VECTOR_LENGTH // _NZ_ROW,
                (rows + _NZ_ROW - 1) // _NZ_ROW,
                _NZ_ROW,
                _NZ_ROW,
            ),
            stride=tensor.physical_layout.stride,
        ),
    )


def get_q_l0a_rows(tensor, rows, row_start):
    # Every D16 plane retains the pitch of the complete aligned-M L0A.
    # In particular, the back group begins at head 32, never ceil(M / 2).
    return from_tensor(
        tensor,
        layout=make_layout((rows, _FP32_VECTOR_LENGTH)),
        offset=row_start * _NZ_ROW * _F16_BYTES,
        physical_layout=make_layout(
            (_F32_NZ_TILES, (rows + _NZ_ROW - 1) // _NZ_ROW, _NZ_ROW, _NZ_ROW),
            stride=tensor.physical_layout.stride,
        ),
    )


def get_bmm1_tail_operand(tensor, rows, aligned_rows, row_start):
    # The load, rather than reinterpret alone, packs each NZ column at tail pitch.
    return from_tensor(
        tensor,
        layout=make_layout((rows, _FP32_VECTOR_LENGTH)),
        offset=row_start * _NZ_ROW * _F16_BYTES,
        physical_layout=make_layout(
            (4, (rows + 15) // 16, 16, 16),
            stride=(aligned_rows * 16, 256, 16, 1),
        ),
    )


def get_bmm2_operand_half(tensor, kv_row_group_idx):
    return from_tensor(
        tensor,
        layout=make_layout((_FP32_VECTOR_LENGTH, _KV_ROWS_PER_VECTOR)),
        offset=kv_row_group_idx
        * _FP32_VECTOR_LENGTH
        * _KV_ROWS_PER_VECTOR
        * _F16_BYTES,
        data_format="nz",
    )


def view_padded_nz_columns(tensor, columns, rows, row_capacity):
    return tensor.view(columns // _NZ_ROW, row_capacity * _NZ_ROW)[
        None, 0: rows * _NZ_ROW
    ]  # fmt: skip


def allocate_buffer(
    spaces, loc, element_count, dtype, address, shape=None, cross=False
):
    del spaces, address
    tensor_shape = shape or (element_count,)
    if cross:
        return RingBuffer(
            loc, dtype, make_layout(tensor_shape), depth=1, data_format="nd"
        )
    return Buffer(loc, dtype, make_layout(tensor_shape), data_format="nd")


def build_ub_buffer_plan(dtype):
    # Reserve UB for the fixed M tile; actual N1 only controls active views.
    subblock_query_head_count = _QUERY_HEAD_TILE_SIZE // _VECTOR_SUBBLOCKS
    fields = [
        ("kv_in_ub_bufs", _GATHER_CHUNKS * _GATHER_ELEMS, dtype),
        ("kv_out_ub_bufs", _GATHER_CHUNKS * _NZ_FRAGMENT_ELEMS, dtype),
        ("attention_acc_ub", subblock_query_head_count * _HEAD_DIM, dtypes.float32),
        ("bmm2_res_ub", subblock_query_head_count * _HEAD_DIM, dtypes.float32),
        (
            "bmm1_res_ub_ring",
            subblock_query_head_count * _BASE_TILE_SIZE,
            dtypes.float32,
        ),
        ("vec1_res_ub", (subblock_query_head_count + 1) * _BASE_TILE_SIZE, dtype),
        ("sinks_ub", subblock_query_head_count, dtypes.float32),
        ("softmax_max_ub", 2 * _FP32_VECTOR_LENGTH, dtypes.float32),
        ("softmax_sum_ub", 2 * _FP32_VECTOR_LENGTH, dtypes.float32),
        ("softmax_rescale_ub", 2 * 2 * _FP32_VECTOR_LENGTH, dtypes.float32),
        ("sparse_indices_ub_bufs", _BASE_TILE_SIZE, dtypes.int32),
        ("zero_attention_out_ub", subblock_query_head_count * _HEAD_DIM, dtype),
        # LSE writes at most one FP32 value for each head owned by this subblock.
        ("zero_softmax_lse_ub", subblock_query_head_count, dtypes.float32),
    ]
    offset = 0
    plan = {}
    for name, element_count, dtype in fields:
        if name in ("zero_attention_out_ub", "zero_softmax_lse_ub"):
            continue
        # Align each field to its element size for typed UB views.
        alignment = dtype.width // _BITS_PER_BYTE
        offset = (offset + alignment - 1) // alignment * alignment
        plan[name] = (offset, element_count, dtype)
        offset += element_count * alignment
    # The MTE3 source views below are copied as whole 32-byte blocks.
    for name in ("zero_attention_out_ub", "zero_softmax_lse_ub"):
        offset = (
            (offset + _UB_VIEW_ALIGNMENT_BYTES - 1)
            // _UB_VIEW_ALIGNMENT_BYTES
            * _UB_VIEW_ALIGNMENT_BYTES
        )
        address, element_count, field_dtype = next(
            field for field in fields if field[0] == name
        )
        plan[name] = (offset, element_count, field_dtype)
        offset += element_count * (field_dtype.width // _BITS_PER_BYTE)
    # The arena capacity check rounds total UB usage up to an 8-byte boundary.
    if (
        offset + (_UB_CAPACITY_ALIGNMENT_BYTES - 1)
    ) // _UB_CAPACITY_ALIGNMENT_BYTES * _UB_CAPACITY_ALIGNMENT_BYTES > _UB_ARENA_BYTES:
        raise ValueError("UB plan exceeds the reserved arena")
    return plan


@dataclass(frozen=True)
class VectorStepInputs:
    ori_kv_gm: object
    cmp_kv_gm: object
    ori_sparse_indices_gm: object
    cmp_sparse_indices_gm: object
    ori_block_table_gm: object
    cmp_block_table_gm: object
    ori_kv_byte_offsets_gm: object
    cmp_kv_byte_offsets_gm: object
    attention_out_gm: object
    softmax_lse_gm: object
    const_info: object
    pipeline_tick: object
    active_query_idx: object
    query_row_idx: object
    kv_tile_idx: object
    ori_valid_kv_length: object
    cmp_valid_kv_length: object
    ori_tile_count: object
    kv_tile_count: object
    prior_query_tile_count: object
    batch_idx: object
    ori_kv_base_row: object
    cmp_kv_base_row: object
    ori_kv_length: object
    cmp_kv_length: object
    ori_kv_start_row: object
    valid_head_count: object
    kv_lower_rows_l1_write: object
    kv_upper_rows_l1_write: object
    indices_read: object


@dataclass(frozen=True)
class VectorPipelineInputs:
    ori_kv_gm: object
    cmp_kv_gm: object
    ori_sparse_indices_gm: object
    cmp_sparse_indices_gm: object
    ori_block_table_gm: object
    cmp_block_table_gm: object
    ori_kv_byte_offsets_gm: object
    cmp_kv_byte_offsets_gm: object
    ori_topk_length_gm: object
    cmp_topk_length_gm: object
    seqused_ori_kv_gm: object
    seqused_cmp_kv_gm: object
    cmp_residual_kv_gm: object
    metadata_gm: object
    seqused_q_gm: object
    cu_seqlens_q: object
    cu_seqlens_ori_kv: object
    cu_seqlens_cmp_kv: object
    sinks_gm: object
    attention_out_gm: object
    softmax_lse_gm: object
    const_info: object


@dataclass(frozen=True)
class CubePipelineInputs:
    q: object
    ori_topk_length_gm: object
    cmp_topk_length_gm: object
    seqused_ori_kv_gm: object
    seqused_cmp_kv_gm: object
    cmp_residual_kv_gm: object
    metadata_gm: object
    seqused_q_gm: object
    cu_seqlens_q: object
    cu_seqlens_ori_kv: object
    cu_seqlens_cmp_kv: object
    const_info: object


@dataclass(frozen=True)
class Vec1StageInputs:
    softmax_lse_gm: object
    const_info: object
    active_query_idx: object
    query_row_idx: object
    kv_tile_idx: object
    stream_kv_tile_idx: object
    kv_len: object
    kv_tile_count: object
    valid_head_count: object
    bmm1_res_ub: object
    vec1_res_ub: object
    bmm2_a_l1: object
    valid_kv_length: object


@dataclass(frozen=True)
class Vec2StageInputs:
    attention_out_gm: object
    const_info: object
    active_query_idx: object
    query_row_idx: object
    kv_tile_idx: object
    d_half_idx: object
    kv_tile_count: object
    valid_head_count: object
    attention_acc_ub: object
    bmm2_res_ub: object
    attention_out_ub: object


@dataclass(frozen=True)
class Vec0StageInputs:
    kv_gm: object
    sparse_indices_gm: object
    block_table_gm: object
    kv_byte_offsets_gm: object
    query_row_idx: object
    batch_idx: object
    kv_base_row: object
    global_tile: object
    kv_half_idx: object
    kv_len: object
    valid_kv_length: object
    stream_kv_tile_idx: object
    kv_lower_rows_l1_write: object
    kv_upper_rows_l1_write: object
    ori_kv_start_row: object
    is_dense: object
    sparse_index_stride: object
    page_size: object
    page_stride_rows: object
    block_table_width: object
    indices_read: object
    page_stride_elements: object = 0
    pa_is_cmp: object = False


@dataclass(frozen=True)
class PaOffsetSideInputs:
    sparse_indices: object
    valid_lengths: object
    block_table: object
    byte_offsets: object
    row_count: object
    index_row_width: object
    output_row_stride: object
    first_output_column: object
    page_size: object
    reciprocal: object
    page_stride_low: object
    page_stride_high: object
    narrow: object


@dataclass(frozen=True)
class PaOffsetPrepassInputs:
    ori_idx: object
    cmp_idx: object
    ori_ws: object
    cmp_ws: object
    bt_ori: object
    bt_cmp: object
    len_ori: object
    len_cmp: object
    used_ori: object
    used_cmp: object
    residual: object
    metadata: object
    used_q: object
    cu_q: object
    cu_ori: object
    cu_cmp: object
    info: object


@dataclass(frozen=True)
class SoftmaxTileInputs:
    active_query_idx: object
    kv_tile_idx: object
    scale: object
    is_first_tile: object
    is_full_kv_tile: object
    bmm1_res_ub: object
    vec1_res_ub: object
    valid_tile_kv_rows: object
    continuation: object = 0


@dataclass(frozen=True)
class AttentionTileInputs:
    active_query_idx: object
    kv_tile_idx: object
    is_first_tile: object
    is_last_tile: object
    attention_acc_ub: object
    bmm2_res_ub: object
    attention_out_ub: object
    partial: object = False


@dataclass(frozen=True)
class PaScalarSparseInputs:
    kv_gm: object
    sparse_indices_gm: object
    block_table_gm: object
    query_row_idx: object
    batch_idx: object
    kv_half_idx: object
    chunk: object
    valid_kv_length: object
    stream_kv_tile_idx: object
    sparse_index_stride: object
    page_size: object
    page_stride_elements: object
    block_table_width: object


@dataclass(frozen=True)
class PaScalarDenseInputs:
    kv_gm: object
    block_table_gm: object
    batch_idx: object
    kv_half_idx: object
    chunk: object
    valid_kv_length: object
    stream_kv_tile_idx: object
    ori_kv_start_row: object
    page_size: object
    page_stride_elements: object
    block_table_width: object


class HighPerfSmlaStorage:
    # Shared physical buffer layout.

    def __init__(self, dtype):
        spaces = {}
        self.init_dimensions(dtype)
        self.init_ub_views(spaces)
        self.init_bmm2_ub_rings()
        self.init_kv_input_buffers(spaces, dtype)
        self.init_kv_output_buffers(spaces, dtype)
        self.init_front_query_buffers(dtype)
        self.init_probability_buffers(dtype)
        self.init_back_query_buffers(dtype)
        self.init_l0_buffers(dtype)

    def init_dimensions(self, dtype):
        query_head_tile_size = _QUERY_HEAD_TILE_SIZE
        self.query_head_tile_size = query_head_tile_size
        self.subblock_query_head_count = query_head_tile_size // _VECTOR_SUBBLOCKS
        self.lower_head_count = self.subblock_query_head_count
        self.upper_head_count = query_head_tile_size - self.lower_head_count
        self.aligned_head_count = (
            (query_head_tile_size + _NZ_ROW - 1) // _NZ_ROW * _NZ_ROW
        )
        self.dtype = dtype
        self.ub_buffer_plan = build_ub_buffer_plan(dtype)

    def init_ub_views(self, spaces):
        for name, (address, element_count, field_dtype) in self.ub_buffer_plan.items():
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
                        spaces,
                        MemLoc.UB,
                        element_count,
                        field_dtype,
                        address,
                        (_QUERY_HEAD_TILE_SIZE // _VECTOR_SUBBLOCKS, _BASE_TILE_SIZE)
                        if name == "bmm1_res_ub_ring"
                        else None,
                        cross=name == "bmm1_res_ub_ring",
                    ),
                )

    def init_bmm2_ub_rings(self):
        self.bmm2_res_ub_rings = [
            RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((_QUERY_HEAD_TILE_SIZE, _RESULT_HALF_COLS)),
                depth=1,
                data_format="nd",
            )
            for _ in range(2)
        ]

    def init_kv_input_buffers(self, spaces, dtype):
        self.kv_in_ub_bufs = [
            allocate_buffer(
                spaces, MemLoc.UB, _GATHER_ELEMS, dtype, half * _GATHER_BYTES
            )
            for half in range(2)
        ]

    def init_kv_output_buffers(self, spaces, dtype):
        self.kv_out_ub_bufs = [
            allocate_buffer(
                spaces,
                MemLoc.UB,
                _NZ_FRAGMENT_ELEMS,
                dtype,
                self.ub_buffer_plan["kv_out_ub_bufs"][0]
                + fragment * _NZ_FRAGMENT_BYTES,
            )
            for fragment in range(2)
        ]
        self.ub_buffer_plan["sparse_indices_ub_bufs"][0]
        self.sparse_indices_ub_ring = RingBuffer(
            MemLoc.UB,
            dtypes.int32,
            make_layout((_KV_ROWS_PER_VECTOR,)),
            depth=2,
            data_format="nd",
        )

    def init_front_query_buffers(self, dtype):
        self.q_front_heads = min(self.query_head_tile_size, _SMALL_QUERY_HEAD_TILE_SIZE)
        self.q_back_heads = max(
            self.query_head_tile_size - _SMALL_QUERY_HEAD_TILE_SIZE, 0
        )
        self.query_front_l1_ring = RingBuffer(
            MemLoc.L1,
            dtype,
            make_layout((_SMALL_QUERY_HEAD_TILE_SIZE, _Q_WIDE_COLS)),
            data_format="nz",
            depth=2,
        )
        self.query_front_l1_tail = Buffer(
            MemLoc.L1,
            dtype,
            make_layout((_SMALL_QUERY_HEAD_TILE_SIZE, _BASE_TILE_SIZE)),
            data_format="nz",
        )
        self.kv_l1_rings = [
            RingBuffer(
                MemLoc.L1,
                dtype,
                make_layout((_KV_SLOT_ELEMS,)),
                depth=_KV_RING_DEPTH,
                data_format="nd",
            )
        ]

    def init_probability_buffers(self, dtype):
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
            dtype,
            make_layout((self.aligned_head_count * _BASE_TILE_SIZE,)),
            depth=1,
            data_format="nd",
        )
        if p_padding_bytes:
            self.p_l1_padding_after = Buffer(
                MemLoc.L1,
                dtypes.uint8,
                make_layout((p_padding_bytes,)),
                data_format="nd",
            )

    def init_back_query_buffers(self, dtype):
        self.kv_l1_rings.append(
            RingBuffer(
                MemLoc.L1,
                dtype,
                make_layout((_KV_SLOT_ELEMS,)),
                depth=_KV_RING_DEPTH,
                data_format="nd",
            )
        )
        self.query_back_l1_ring = RingBuffer(
            MemLoc.L1,
            dtype,
            make_layout((_SMALL_QUERY_HEAD_TILE_SIZE, _Q_WIDE_COLS)),
            data_format="nz",
            depth=2,
        )
        self.query_back_l1_tail = Buffer(
            MemLoc.L1,
            dtype,
            make_layout((_SMALL_QUERY_HEAD_TILE_SIZE, _BASE_TILE_SIZE)),
            data_format="nz",
        )

    def init_l0_buffers(self, dtype):
        self.l0a_ring = RingBuffer(
            MemLoc.L0A,
            dtype,
            make_layout((self.query_head_tile_size, _BASE_TILE_SIZE)),
            depth=_L0A_RING_DEPTH,
            physical_layout=make_layout(
                (_TILE_NZ_TILES, self.aligned_head_count // _NZ_ROW, _NZ_ROW, _NZ_ROW),
                stride=(self.aligned_head_count * _NZ_ROW, _NZ_FACE, _NZ_ROW, 1),
            ),
            data_format="nz",
        )
        self.l0b_ring = RingBuffer(
            MemLoc.L0B,
            self.dtype,
            make_layout((_BASE_TILE_SIZE, _FP32_VECTOR_LENGTH)),
            depth=_L0B_SLOTS,
            physical_layout=make_layout(
                (_F32_NZ_TILES, _TILE_NZ_TILES, _NZ_ROW, _NZ_ROW),
                stride=(_BASE_TILE_SIZE * _NZ_ROW, _NZ_FACE, _NZ_ROW, 1),
            ),
            data_format="nz",
        )
        self.bmm2_res_l0c_ring = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.query_head_tile_size, _FP32_VECTOR_LENGTH)),
            depth=_D_F32_TILES,
            data_format="nz",
        )
        self.bmm1_res_l0c = Buffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.query_head_tile_size, _BASE_TILE_SIZE)),
            data_format="nz",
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
        is_first_tile = (
            self.bmm2_res_ub_rings[0].next_write()
            if is_write
            else self.bmm2_res_ub_rings[0].next_read()
        )
        second = (
            self.bmm2_res_ub_rings[1].next_write()
            if is_write
            else self.bmm2_res_ub_rings[1].next_read()
        )
        return (
            tile_slice(
                is_first_tile,
                (self.subblock_query_head_count, _RESULT_HALF_COLS),
                (0, 0),
            ),
            tile_slice(
                is_first_tile,
                (self.subblock_query_head_count, _RESULT_HALF_COLS),
                (1, 0),
            ),
            tile_slice(
                second, (self.subblock_query_head_count, _RESULT_HALF_COLS), (0, 0)
            ),
            tile_slice(
                second, (self.subblock_query_head_count, _RESULT_HALF_COLS), (1, 0)
            ),
        )


class HighPerfSmlaVec0Indices:
    def __init__(self, buffer_storage, batch_mode):
        self.buffer_storage = buffer_storage
        self.batch_mode = batch_mode

    @jit
    def init_vec0_buffers(self):
        for slot in range_constexpr(2):
            # VF gather initialization: zero each local 16-bit gather slot.
            with vf(mode="simd"):
                mask = rr.full_mask(elem_bits=_F16_BITS)
                zero_reg = rr.vdups(0.0, self.buffer_storage.dtype, mask=mask)
                for i in range(_GATHER_ELEMS // _FP16_VECTOR_LENGTH):
                    rr.vstore(
                        self.buffer_storage.kv_in_ub_bufs[slot],
                        i * _FP16_VECTOR_LENGTH,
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
                chunk,
                kv_row_start,
                valid_subblock_kv_rows,
                True,
            )
        else:
            self.copy_in_kv_rows(
                kv_gm,
                kv_base_row,
                kv_indices,
                chunk,
                kv_row_start,
                valid_subblock_kv_rows,
                False,
            )

    @jit
    def copy_kv_row_pair(
        self, kv_gm, kv_base_row, kv_buffer_idx, first_index, second_index, i
    ):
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
        src = kv_gm.view(dtypes.uint64(math.prod(kv_gm.shape)) // _HEAD_DIM, _HEAD_DIM)
        dst = self.buffer_storage.kv_in_ub_bufs[kv_buffer_idx].view(
            _GATHER_TILE_ROWS, _HEAD_DIM
        )
        mem_copy(
            tile_slice(dst, (2, _HEAD_DIM), (i, 0)),
            (
                tile_slice(src, (1, _HEAD_DIM), (lower_kv_row, 0)).view(1, _HEAD_DIM),
                tile_slice(src, (1, _HEAD_DIM), (higher_kv_row, 0)).view(1, _HEAD_DIM),
            ),
            options=copy_options(l2_cache_ctl=1),
        )

    @jit
    def copy_partial_kv_pair(
        self,
        kv_gm,
        kv_base_row,
        kv_indices,
        kv_buffer_idx,
        kv_row,
        valid_subblock_kv_rows,
        i,
    ):
        first_kv_index = dtypes.int32(-1)
        second_kv_index = dtypes.int32(-1)
        if kv_row < valid_subblock_kv_rows:
            first_kv_index = kv_indices[kv_row]
        if kv_row + 1 < valid_subblock_kv_rows:
            second_kv_index = kv_indices[kv_row + 1]
        if first_kv_index >= 0 and second_kv_index >= 0:
            first_index = dtypes.int64(dtypes.uint32(first_kv_index))
            second_index = dtypes.int64(dtypes.uint32(second_kv_index))
            self.copy_kv_row_pair(
                kv_gm, kv_base_row, kv_buffer_idx, first_index, second_index, i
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
        # Keep gather scalar code compact; retain pair order and DMA synchronization.
        for i in range(_GATHER_PAIRS):
            # Each gather pair copies two adjacent destination KV rows.
            kv_row = kv_row_start + i * 2
            if const_expr(is_full_gather_chunk):
                first_index = dtypes.int64(dtypes.uint32(kv_indices[kv_row]))
                second_index = dtypes.int64(dtypes.uint32(kv_indices[kv_row + 1]))
                self.copy_kv_row_pair(
                    kv_gm, kv_base_row, kv_buffer_idx, first_index, second_index, i
                )
            else:
                self.copy_partial_kv_pair(
                    kv_gm,
                    kv_base_row,
                    kv_indices,
                    kv_buffer_idx,
                    kv_row,
                    valid_subblock_kv_rows,
                    i,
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
    def pa_sparse_pair_offsets(self, inputs, fragment_start, pair):
        first = dtypes.int64(-1)
        second = dtypes.int64(-1)
        index = fragment_start + pair * 2
        if index < inputs.valid_kv_length:
            logical = dtypes.int64(
                inputs.sparse_indices_gm[
                    inputs.query_row_idx * inputs.sparse_index_stride + index
                ]
            )
            first = self.pa_scalar_element_offset(
                logical,
                inputs.block_table_gm,
                inputs.batch_idx,
                inputs.page_size,
                inputs.block_table_width,
                inputs.page_stride_elements,
            )
        if index + 1 < inputs.valid_kv_length:
            logical = dtypes.int64(
                inputs.sparse_indices_gm[
                    inputs.query_row_idx * inputs.sparse_index_stride + index + 1
                ]
            )
            second = self.pa_scalar_element_offset(
                logical,
                inputs.block_table_gm,
                inputs.batch_idx,
                inputs.page_size,
                inputs.block_table_width,
                inputs.page_stride_elements,
            )
        return first, second

    @jit
    def copy_pa_scalar_pair(self, kv_gm, dst, pair, first, second):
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
    def copy_in_pa_scalar_sparse_kv(self, inputs):
        fragment_start = (
            inputs.stream_kv_tile_idx * _BASE_TILE_SIZE
            + get_subblock_id() * _KV_ROWS_PER_VECTOR
            + inputs.kv_half_idx * (_KV_ROWS_PER_VECTOR // 2)
            + inputs.chunk * _GATHER_TILE_ROWS
        )
        dst = self.buffer_storage.kv_in_ub_bufs[inputs.chunk].view(
            _GATHER_TILE_ROWS, _HEAD_DIM
        )
        for pair in range(_GATHER_PAIRS):
            first, second = self.pa_sparse_pair_offsets(inputs, fragment_start, pair)
            self.copy_pa_scalar_pair(inputs.kv_gm, dst, pair, first, second)

    @jit
    def copy_in_pa_scalar_dense_kv(self, inputs):
        fragment_start = (
            inputs.stream_kv_tile_idx * _BASE_TILE_SIZE
            + get_subblock_id() * _KV_ROWS_PER_VECTOR
            + inputs.kv_half_idx * (_KV_ROWS_PER_VECTOR // 2)
            + inputs.chunk * _GATHER_TILE_ROWS
        )
        remaining = inputs.valid_kv_length - fragment_start
        valid_rows = scalar_select(
            remaining > 0,
            scalar_select(remaining < _GATHER_TILE_ROWS, remaining, _GATHER_TILE_ROWS),
            0,
        )
        copied = dtypes.int64(0)
        dst = self.buffer_storage.kv_in_ub_bufs[inputs.chunk].view(
            _GATHER_TILE_ROWS, _HEAD_DIM
        )
        while copied < valid_rows:
            logical = inputs.ori_kv_start_row + fragment_start + copied
            offset = self.pa_scalar_element_offset(
                logical,
                inputs.block_table_gm,
                inputs.batch_idx,
                inputs.page_size,
                inputs.block_table_width,
                inputs.page_stride_elements,
            )
            page_rows = inputs.page_size - logical % inputs.page_size
            copy_rows = scalar_select(
                page_rows < valid_rows - copied, page_rows, valid_rows - copied
            )
            mem_copy(
                dst[copied : copied + copy_rows, None],
                inputs.kv_gm[offset : offset + copy_rows * _HEAD_DIM,].view(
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
                self.buffer_storage.kv_in_ub_bufs[chunk].view(
                    _GATHER_TILE_ROWS, _HEAD_DIM
                )[
                    0:valid_rows,
                    0:_HEAD_DIM,
                ],
                source,
                options=copy_options(l2_cache_ctl=1),
            )

    @jit
    def convert_kv_nd_to_nz(self, chunk, valid_rows):
        if valid_rows == _GATHER_TILE_ROWS:
            self.convert_kv_nd_to_nz_full(chunk)
        else:
            self.convert_kv_nd_to_nz_tail(chunk, valid_rows)

    @jit
    def convert_kv_nd_to_nz_full(self, chunk):
        source = self.buffer_storage.kv_in_ub_bufs[chunk]
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=_F16_BITS)
            for kv_row in range(_GATHER_TILE_ROWS):
                for quarter in range_constexpr(_HEAD_DIM // _FP16_VECTOR_LENGTH):
                    value = rr.vload(
                        source, kv_row * _HEAD_DIM + quarter * _FP16_VECTOR_LENGTH
                    )
                    rr.vstore_strided(
                        self.buffer_storage.kv_out_ub_bufs[chunk],
                        quarter * _NZ_QUARTER_STRIDE + kv_row * _NZ_ROW,
                        value,
                        mask,
                        block_stride=_NZ_PADDED_ROWS,
                        repeat_stride=0,
                    )

    @jit
    def convert_kv_nd_to_nz_tail(self, chunk, valid_rows):
        source = self.buffer_storage.kv_in_ub_bufs[chunk]
        padded_rows = scalar_select(valid_rows > 0, _GATHER_TILE_ROWS, 0)
        # VF layout conversion: restage gathered KV rows into the padded NZ fragment.
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=_F16_BITS)
            for kv_row in cannbotdsl.range(
                dtypes.int32(0), dtypes.int32(valid_rows), dtypes.int32(1), unroll=1
            ):
                for quarter in range_constexpr(_HEAD_DIM // _FP16_VECTOR_LENGTH):
                    value = rr.vload(
                        source, kv_row * _HEAD_DIM + quarter * _FP16_VECTOR_LENGTH
                    )
                    rr.vstore_strided(
                        self.buffer_storage.kv_out_ub_bufs[chunk],
                        quarter * _NZ_QUARTER_STRIDE + kv_row * _NZ_ROW,
                        value,
                        mask,
                        block_stride=_NZ_PADDED_ROWS,
                        repeat_stride=0,
                    )
            zero = rr.vdups(0.0, self.buffer_storage.dtype, mask=mask)
            for kv_row in cannbotdsl.range(
                dtypes.int32(valid_rows),
                dtypes.int32(padded_rows),
                dtypes.int32(1),
                unroll=1,
            ):
                for quarter in range_constexpr(_HEAD_DIM // _FP16_VECTOR_LENGTH):
                    rr.vstore_strided(
                        self.buffer_storage.kv_out_ub_bufs[chunk],
                        quarter * _NZ_QUARTER_STRIDE + kv_row * _NZ_ROW,
                        zero,
                        mask,
                        block_stride=_NZ_PADDED_ROWS,
                        repeat_stride=0,
                    )

    @jit
    def clear_kv_fragment_padding(self, chunk, valid_rows):
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=_F16_BITS)
            zero = rr.vdups(0.0, self.buffer_storage.dtype, mask=mask)
            for row in range(valid_rows, _GATHER_TILE_ROWS):
                for quarter in range_constexpr(4):
                    rr.vstore(
                        self.buffer_storage.kv_in_ub_bufs[chunk],
                        row * _HEAD_DIM + quarter * _FP16_VECTOR_LENGTH,
                        zero,
                        mask,
                    )


@dataclass(frozen=True)
class SoftmaxRegisters:
    tile: object
    active_heads: object
    mask: object
    mask_fp16: object
    two_lanes: object
    softmax_state_offset: object
    neg_inf_reg: object = None
    invalid_even: object = None
    invalid_odd: object = None
    p_store_mask: object = None


class HighPerfSmlaVector:
    def __init__(self, buffer_storage):
        self.buffer_storage = buffer_storage
        self.subblock_query_head_count = buffer_storage.subblock_query_head_count

    @jit
    def init_no_sink_buffer(self):
        # No sink GM access: initialize every logical head, including padding,
        # in the AIV-owned UB buffer before the common softmax path consumes it.
        with vf(mode="simd"):
            mask, _ = rr.update_mask(
                self.subblock_query_head_count, elem_bits=_F32_BITS
            )
            negative_inf = rr.vreinterpret(
                rr.vdups(_F32_NEG_INF_BITS, dtypes.uint32, mask=mask),
                dtypes.float32,
            )
            rr.vstore(self.buffer_storage.sinks_ub, 0, negative_inf, mask)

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
            zero_reg = rr.vdups(0.0, self.buffer_storage.dtype, mask=mask_fp16)
            for i in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(active_heads * (_HEAD_DIM // _FP16_VECTOR_LENGTH)),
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
            # The zero buffer covers ceil(N1/2) heads, including each valid prefix.
            # Copy the valid prefix directly, avoiding a redundant clamp/guard.
            output_start = (
                dtypes.int64(query_row_idx) * const_info.num_heads_q
                + dtypes.int64(head_start)
            ) * _HEAD_DIM
            output_stop = output_start + valid_head_count * _HEAD_DIM
            mem_copy(
                attention_out_gm[output_start:output_stop,],
                self.buffer_storage.zero_attention_out_ub[
                    0: valid_head_count * _HEAD_DIM,
                ],
                options=copy_options(l2_cache_ctl=_KV_COPY_L2_CACHE_CONTROL),
            )  # fmt: skip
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
    def make_softmax_registers(self, inputs, active_heads):
        mask = rr.full_mask(elem_bits=_F32_BITS)
        mask_fp16 = rr.full_mask(elem_bits=_F16_BITS)
        two_lanes, _ = rr.update_mask(2, elem_bits=_F32_BITS)
        softmax_state_offset = inputs.active_query_idx % 2 * _FP32_VECTOR_LENGTH
        return SoftmaxRegisters(
            tile=inputs,
            active_heads=active_heads,
            mask=mask,
            mask_fp16=mask_fp16,
            two_lanes=two_lanes,
            softmax_state_offset=softmax_state_offset,
        )

    @jit
    def initialize_softmax_state(self, state):
        sink_reg = rr.vload(self.buffer_storage.sinks_ub)
        no_sink = rr.vreinterpret(
            rr.vdups(_F32_NEG_INF_BITS, dtypes.uint32), dtypes.float32
        )
        continued = rr.vges(
            rr.vdups(dtypes.int32(state.tile.continuation), dtypes.int32),
            1,
            mask=state.mask,
        )
        sink_reg = rr.vselect(no_sink, sink_reg, cond_mask=continued)
        neg_inf = rr.veqs(
            rr.vreinterpret(sink_reg, dtypes.uint32), _F32_NEG_INF_BITS, mask=state.mask
        )
        scaled_sink_reg = rr.vdups(
            _F32_MIN, dtypes.float32, mask=neg_inf, mode="merging", merge=sink_reg
        )
        replicated, unused = rr.vinterleave(scaled_sink_reg, scaled_sink_reg)
        rr.vstore(
            self.buffer_storage.softmax_max_ub,
            state.softmax_state_offset,
            replicated,
            state.mask,
        )
        initial_sum = rr.vdups(1.0, dtypes.float32)
        initial_sum = rr.vdups(
            0.0, dtypes.float32, mask=neg_inf, mode="merging", merge=initial_sum
        )
        replicated, unused = rr.vinterleave(initial_sum, initial_sum)
        rr.vstore(
            self.buffer_storage.softmax_sum_ub,
            state.softmax_state_offset,
            replicated,
            state.mask,
        )
        rr.vmem_bar("vst_vld")

    @jit
    def complete_softmax_masks(self, state):
        invalid_even = None
        invalid_odd = None
        neg_inf_reg = rr.vreinterpret(
            rr.vdups(_F32_NEG_INF_BITS, dtypes.uint32), dtypes.float32
        )
        if const_expr(not state.tile.is_full_kv_tile):
            even_index_reg = rr.vmuls(rr.varange(0, dtypes.int32), 2, mask=state.mask)
            odd_index_reg = rr.vadds(even_index_reg, 1, mask=state.mask)
            invalid_even = rr.vges(
                even_index_reg,
                dtypes.int32(state.tile.valid_tile_kv_rows),
                mask=state.mask,
            )
            invalid_odd = rr.vges(
                odd_index_reg,
                dtypes.int32(state.tile.valid_tile_kv_rows),
                mask=state.mask,
            )
        p_store_mask = state.mask_fp16
        if const_expr(not state.tile.is_full_kv_tile):
            p_store_mask, _ = rr.update_mask(
                (state.tile.valid_tile_kv_rows + 15) // 16 * 16, elem_bits=16
            )
        return dataclass_replace(
            state,
            neg_inf_reg=neg_inf_reg,
            invalid_even=invalid_even,
            invalid_odd=invalid_odd,
            p_store_mask=p_store_mask,
        )

    @jit
    def load_softmax_scores(self, state, query_head_row):
        score_even_reg, score_odd_reg = rr.vload_deinterleave(
            state.tile.bmm1_res_ub, query_head_row * _BASE_TILE_SIZE
        )
        score_even_reg = rr.vmuls(score_even_reg, state.tile.scale, mask=state.mask)
        score_odd_reg = rr.vmuls(score_odd_reg, state.tile.scale, mask=state.mask)
        if const_expr(not state.tile.is_full_kv_tile):
            score_even_reg = rr.vselect(
                state.neg_inf_reg, score_even_reg, cond_mask=state.invalid_even
            )
            score_odd_reg = rr.vselect(
                state.neg_inf_reg, score_odd_reg, cond_mask=state.invalid_odd
            )
        return score_even_reg, score_odd_reg

    @jit
    def pack_softmax_probabilities(
        self, state, query_head_row, exp_even_reg, exp_odd_reg
    ):
        p_even_reg = rr.vcast(
            exp_even_reg,
            self.buffer_storage.dtype,
            mask=state.mask,
            rounding="rn",
            reg_layout=rr.RegLayout.ZERO,
        )
        p_odd_reg = rr.vcast(
            exp_odd_reg,
            self.buffer_storage.dtype,
            mask=state.mask,
            rounding="rn",
            reg_layout=rr.RegLayout.ONE,
        )
        packed_p_reg = rr.vadd(p_even_reg, p_odd_reg, mask=state.mask_fp16)
        rr.vstore_strided(
            state.tile.vec1_res_ub,
            query_head_row * _NZ_ROW,
            packed_p_reg,
            state.p_store_mask,
            block_stride=self.subblock_query_head_count + 1,
            repeat_stride=0,
        )

    @jit
    def reduce_softmax_max(self, state):
        max_cursor = rr.vsqueeze_and_storeunalign_init(
            self.buffer_storage.softmax_max_ub
        )
        for query_head_row in cannbotdsl.range(
            dtypes.int32(0), dtypes.int32(state.active_heads), dtypes.int32(1), unroll=1
        ):
            score_even_reg, score_odd_reg = self.load_softmax_scores(
                state, query_head_row
            )
            row_max_reg = rr.vmax(
                rr.vreduce_max(score_even_reg, mask=state.mask),
                rr.vreduce_max(score_odd_reg, mask=state.mask),
                mask=state.mask,
            )
            row_max_reg = rr.vdup(row_max_reg, mask=state.mask)
            prior_max_reg = rr.vload_broadcast(
                self.buffer_storage.softmax_max_ub,
                state.softmax_state_offset + 2 * query_head_row,
            )
            row_max_reg = rr.vmax(row_max_reg, prior_max_reg, mask=state.mask)
            rr.vsqueeze_and_storeunalign(
                self.buffer_storage.softmax_max_ub,
                state.softmax_state_offset,
                row_max_reg,
                max_cursor,
                mask=state.two_lanes,
            )
        rr.vsqueeze_and_storeunalign_finalize(
            self.buffer_storage.softmax_max_ub, state.softmax_state_offset, max_cursor
        )
        rr.vmem_bar("vst_vld")

    @jit
    def reduce_softmax_sum(self, state):
        sum_cursor = rr.vsqueeze_and_storeunalign_init(
            self.buffer_storage.softmax_sum_ub
        )
        for query_head_row in cannbotdsl.range(
            dtypes.int32(0), dtypes.int32(state.active_heads), dtypes.int32(1), unroll=1
        ):
            score_even_reg, score_odd_reg = self.load_softmax_scores(
                state, query_head_row
            )
            row_max_reg = rr.vload_broadcast(
                self.buffer_storage.softmax_max_ub,
                state.softmax_state_offset + 2 * query_head_row,
            )
            exp_even_reg = rr.vexp_sub(score_even_reg, row_max_reg, mask=state.mask)
            exp_odd_reg = rr.vexp_sub(score_odd_reg, row_max_reg, mask=state.mask)
            if const_expr(not state.tile.is_full_kv_tile):
                zero = rr.vdups(0.0, dtypes.float32)
                exp_even_reg = rr.vselect(
                    zero, exp_even_reg, cond_mask=state.invalid_even
                )
                exp_odd_reg = rr.vselect(zero, exp_odd_reg, cond_mask=state.invalid_odd)
            row_sum_reg = rr.vadd(
                rr.vreduce_sum(exp_even_reg, mask=state.mask),
                rr.vreduce_sum(exp_odd_reg, mask=state.mask),
                mask=state.mask,
            )
            row_sum_reg = rr.vdup(row_sum_reg, mask=state.mask)
            rr.vsqueeze_and_storeunalign(
                self.buffer_storage.softmax_sum_ub,
                state.softmax_state_offset,
                row_sum_reg,
                sum_cursor,
                mask=state.two_lanes,
            )
            self.pack_softmax_probabilities(
                state, query_head_row, exp_even_reg, exp_odd_reg
            )
        rr.vsqueeze_and_storeunalign_finalize(
            self.buffer_storage.softmax_sum_ub, state.softmax_state_offset, sum_cursor
        )
        rr.vmem_bar("vst_vld")

    @jit
    def rescale_softmax_state(self, state, old_max, old_sum):
        row_max_reg = rr.vload(
            self.buffer_storage.softmax_max_ub, state.softmax_state_offset
        )
        rescale_factor_reg = rr.vexp_sub(old_max, row_max_reg, mask=state.mask)
        rr.vstore(
            self.buffer_storage.softmax_rescale_ub,
            state.tile.active_query_idx % 2 * _BASE_TILE_SIZE
            + state.tile.kv_tile_idx % 2 * _FP32_VECTOR_LENGTH,
            rescale_factor_reg,
            state.mask,
        )
        row_sum_reg = rr.vmadd(
            old_sum,
            rescale_factor_reg,
            rr.vload(self.buffer_storage.softmax_sum_ub, state.softmax_state_offset),
            mask=state.mask,
        )
        rr.vstore(
            self.buffer_storage.softmax_sum_ub,
            state.softmax_state_offset,
            row_sum_reg,
            state.mask,
        )

    @jit
    def compute_vec1_softmax(self, inputs):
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
            state = self.make_softmax_registers(inputs, active_heads)
            if const_expr(inputs.is_first_tile):
                self.initialize_softmax_state(state)
            old_max = rr.vload(
                self.buffer_storage.softmax_max_ub, state.softmax_state_offset
            )
            rr.vmem_bar("vld_vst")
            old_sum = rr.vload(
                self.buffer_storage.softmax_sum_ub, state.softmax_state_offset
            )
            state = self.complete_softmax_masks(state)
            self.reduce_softmax_max(state)
            self.reduce_softmax_sum(state)
            self.rescale_softmax_state(state, old_max, old_sum)

    @jit
    def finalize_vec1_softmax_state(
        self,
        active_query_idx,
        scale,
        return_softmax_lse,
        partial: cannbotdsl.Constexpr[bool] = False,
    ):
        # VF softmax finalization: compact per-head state and optionally produce LSE.
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=_F32_BITS)
            softmax_state_offset = active_query_idx % 2 * _FP32_VECTOR_LENGTH
            softmax_max_reg, unused = rr.vdeinterleave(
                rr.vload(self.buffer_storage.softmax_max_ub, softmax_state_offset),
                rr.vload(self.buffer_storage.softmax_max_ub, softmax_state_offset),
            )
            softmax_sum_reg, unused = rr.vdeinterleave(
                rr.vload(self.buffer_storage.softmax_sum_ub, softmax_state_offset),
                rr.vload(self.buffer_storage.softmax_sum_ub, softmax_state_offset),
            )
            empty_row_mask = rr.veqs(softmax_max_reg, _F32_MIN, mask=mask)
            pos_inf_reg = rr.vreinterpret(
                rr.vdups(_F32_POS_INF_BITS, dtypes.uint32), dtypes.float32
            )
            if const_expr(partial):
                rr.vstore(
                    self.buffer_storage.softmax_max_ub,
                    softmax_state_offset,
                    softmax_max_reg,
                    mask,
                )
            if return_softmax_lse and not partial:
                softmax_lse_reg = rr.vadd(
                    rr.vlog(softmax_sum_reg, mask=mask), softmax_max_reg, mask=mask
                )
                softmax_lse_reg = rr.vselect(
                    pos_inf_reg, softmax_lse_reg, cond_mask=empty_row_mask
                )
                # Preserve the online result, including NaN for a +inf sink.
                # Empty-KV queries use the separate zero-output fast path.

                rr.vstore(
                    self.buffer_storage.softmax_max_ub,
                    softmax_state_offset,
                    softmax_lse_reg,
                    mask,
                )
            softmax_sum_reg = rr.vselect(
                pos_inf_reg, softmax_sum_reg, cond_mask=empty_row_mask
            )
            rr.vstore(
                self.buffer_storage.softmax_sum_ub,
                softmax_state_offset,
                softmax_sum_reg,
                mask,
            )

    @jit
    def store_attention_vector(
        self,
        inputs,
        query_head_row,
        d_vector_tile,
        rescale_factor_reg,
        inv_softmax_sum_reg,
        mask,
    ):
        output_element_offset = (
            query_head_row * _RESULT_HALF_COLS + d_vector_tile * _FP32_VECTOR_LENGTH
        )
        if const_expr(inputs.is_first_tile):
            output_reg = rr.vload(inputs.attention_acc_ub, output_element_offset)
        else:
            output_reg = rr.vload(inputs.bmm2_res_ub, output_element_offset)
            rescaled_previous_output_reg = rr.vmul(
                rr.vload(inputs.attention_acc_ub, output_element_offset),
                rescale_factor_reg,
                mask=mask,
            )
            output_reg = rr.vadd(rescaled_previous_output_reg, output_reg, mask=mask)
        if const_expr(inputs.is_last_tile):
            output_reg = rr.vmul(output_reg, inv_softmax_sum_reg, mask=mask)
            if const_expr(inputs.partial):
                rr.vstore(
                    inputs.attention_acc_ub, output_element_offset, output_reg, mask
                )
            else:
                packed_output_reg = rr.vcast(
                    output_reg, self.buffer_storage.dtype, mask=mask, rounding="rn"
                )
                rr.vstore_pack(
                    inputs.attention_out_ub,
                    query_head_row * (_RESULT_HALF_COLS * _F32_BYTES // _F16_BYTES)
                    + d_vector_tile * _FP32_VECTOR_LENGTH,
                    packed_output_reg,
                    mask,
                    pack_mode="b32_to_b16",
                )
        else:
            rr.vstore(inputs.attention_acc_ub, output_element_offset, output_reg, mask)

    @jit
    def compute_vec2_attention_out(self, inputs):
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
                inv_softmax_sum_reg = rr.vdups(1.0, dtypes.float32)
                if const_expr(not inputs.is_first_tile):
                    rescale_factor_reg = rr.vload_broadcast(
                        self.buffer_storage.softmax_rescale_ub,
                        inputs.active_query_idx % 2 * _BASE_TILE_SIZE
                        + inputs.kv_tile_idx % 2 * _FP32_VECTOR_LENGTH
                        + query_head_row * 2,
                    )
                if const_expr(inputs.is_last_tile):
                    inv_softmax_sum_reg = rr.vdiv(
                        rr.vdups(1.0, dtypes.float32),
                        rr.vload_broadcast(
                            self.buffer_storage.softmax_sum_ub,
                            inputs.active_query_idx % 2 * _FP32_VECTOR_LENGTH
                            + query_head_row,
                        ),
                        mask=mask,
                    )
                for d_vector_tile in range_constexpr(
                    _RESULT_HALF_COLS // _FP32_VECTOR_LENGTH
                ):
                    self.store_attention_vector(
                        inputs,
                        query_head_row,
                        d_vector_tile,
                        rescale_factor_reg,
                        inv_softmax_sum_reg,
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
            MemLoc.UB, dtypes.float32, make_layout((16, 512)), depth=2
        )
        self.acc = Buffer(MemLoc.UB, dtypes.float32, make_layout((16, 512)))
        self.out = Buffer(MemLoc.UB, self.buffer_storage.dtype, make_layout((16, 512)))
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
            empty = rr.veqs(maximum, _F32_MIN, mask=mask)
            weight = rr.vmul(
                rr.vexp_sub(maximum, rr.vload(self.maximum), mask=mask),
                rr.vload(stats, part * 128 + 64),
                mask=mask,
            )
            weight = rr.vselect(rr.vdups(0.0, dtypes.float32), weight, cond_mask=empty)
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
                empty = rr.veqs(denominator, 0.0, mask=mask)
                denominator = rr.vselect(
                    rr.vdups(1.0, dtypes.float32), denominator, cond_mask=empty
                )
                weight = rr.vdiv(
                    rr.vload_broadcast(self.weights, part * 64 + row),
                    denominator,
                    mask=mask,
                )
                for col in range_constexpr(8):
                    offset = row * 512 + col * 64
                    value = rr.vmul(rr.vload(landing, offset), weight, mask=mask)
                    if const_expr(not first):
                        value = rr.vadd(rr.vload(self.acc, offset), value, mask=mask)
                    rr.vstore(self.acc, offset, value, mask)

    @jit
    def _fd_finalize_output(self, heads, return_softmax_lse):
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            for row in range(heads):
                for col in range_constexpr(8):
                    offset = row * 512 + col * 64
                    packed = rr.vcast(
                        rr.vload(self.acc, offset),
                        self.buffer_storage.dtype,
                        mask=mask,
                        rounding="rn",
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
                empty = rr.veqs(rr.vload(self.total), 0.0, mask=rows)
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
        stats_base = 2 * info.cube_core_count * info.num_heads_q * 512 + slot0 * 128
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
            base = (slot0 * info.num_heads_q + h0) * 512
            landing = self.landing.next_write()
            mem_copy(
                landing[0:heads, 0:512],
                workspace[base : base + heads * 512,].view(heads, 512),
            )
            self._fd_acc_full(self.landing.next_read(), dtypes.int64(0), heads, True)
            for part in range(1, parts):
                base = ((slot0 + part) * info.num_heads_q + h0) * 512
                landing = self.landing.next_write()
                mem_copy(
                    landing[0:heads, 0:512],
                    workspace[base : base + heads * 512,].view(heads, 512),
                )
                self._fd_acc_full(self.landing.next_read(), part, heads, False)
            self._fd_finalize_output(heads, info.return_softmax_lse)
            base = (query * info.num_heads_q + h0) * 512
            mem_copy(
                output[base : base + heads * 512,].view(heads, 512),
                self.out[0:heads, 0:512],
            )
            if info.return_softmax_lse:
                base = query * info.num_heads_q + h0
                mem_copy(lse[base : base + heads,], self.lse[0:heads,])


@dataclass(frozen=True)
class Bmm2OutputBuffers:
    acc_lower: object
    pv_lower: object
    acc_upper: object
    pv_upper: object


class HighPerfSmlaMatmul:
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
    def copy_q_gm_to_l1(
        self, q, query_row_idx, active_query_idx, num_heads_q, load_d_tail
    ):
        query_heads = q[query_row_idx * num_heads_q * _HEAD_DIM:,].view(
            num_heads_q, _HEAD_DIM
        )  # fmt: skip
        d_column_start = 0
        d_column_count = _Q_WIDE_COLS
        if const_expr(load_d_tail):
            front = self.buffer_storage.query_front_l1_tail
            back = self.buffer_storage.query_back_l1_tail
            d_column_start = _Q_WIDE_COLS
            d_column_count = _BASE_TILE_SIZE
        else:
            # Advance both groups once per query; return the bound pair so that
            # next-query prefetch cannot change the current query's slot.
            front = self.buffer_storage.query_front_l1_ring.next_write()
            back = self.buffer_storage.query_back_l1_ring.next_write()
        front_heads = scalar_select(num_heads_q < 32, num_heads_q, 32)
        back_heads = scalar_select(num_heads_q > 32, num_heads_q - 32, 0)
        mem_copy(
            front[0:front_heads, 0:d_column_count],
            query_heads[
                0:front_heads, d_column_start : d_column_start + d_column_count
            ],
            options=copy_options(l2_cache_ctl=_KV_COPY_L2_CACHE_CONTROL),
        )
        if back_heads > 0:
            mem_copy(
                back[0:back_heads, 0:d_column_count],
                query_heads[
                    32 : 32 + back_heads,
                    d_column_start : d_column_start + d_column_count,
                ],
                options=copy_options(l2_cache_ctl=_KV_COPY_L2_CACHE_CONTROL),
            )
        return front, back

    @jit
    def iterate_bmm1(
        self, active_query_idx, kv_lower_rows_l1, kv_upper_rows_l1, query_heads_l1_wide
    ):
        set_mmad_direction("m")
        # Eight D-axis slices are accumulated into one QK score tile.
        for d_tile in range_constexpr(_D_F32_TILES):
            l0_a = self.buffer_storage.l0a_ring.next_write()
            if const_expr(d_tile < _WIDE_F32_TILES):
                front, back = query_heads_l1_wide
                q_column_tile = d_tile
            else:
                front = self.buffer_storage.query_front_l1_tail
                back = self.buffer_storage.query_back_l1_tail
                q_column_tile = d_tile - _WIDE_F32_TILES
            front_heads = self.buffer_storage.q_front_heads
            back_heads = self.buffer_storage.q_back_heads
            mem_copy(
                get_q_l0a_rows(l0_a, front_heads, 0),
                get_nz_column_tile(front, 32, q_column_tile)[0:front_heads, 0:64],
            )
            if const_expr(back_heads > 0):
                mem_copy(
                    get_q_l0a_rows(l0_a, back_heads, 32),
                    get_nz_column_tile(back, 32, q_column_tile)[0:back_heads, 0:64],
                )
            l0_b = self.buffer_storage.l0b_ring.next_write()
            mem_copy(
                get_bmm1_operand_half(l0_b, _KV_ROWS_PER_VECTOR, 0),
                get_nz_column_tile(kv_lower_rows_l1, _KV_ROWS_PER_VECTOR, d_tile),
            )
            mem_copy(
                get_bmm1_operand_half(l0_b, _KV_ROWS_PER_VECTOR, 1),
                get_nz_column_tile(kv_upper_rows_l1, _KV_ROWS_PER_VECTOR, d_tile),
            )
            matmul(
                self.buffer_storage.bmm1_res_l0c,
                view_nz(l0_a, self.query_head_tile_size, _FP32_VECTOR_LENGTH),
                view_nz(l0_b, _BASE_TILE_SIZE, _FP32_VECTOR_LENGTH),
                init=d_tile == 0,
                unit_flag=_MMAD_FINAL_UNIT_FLAG if d_tile == _D_F32_TILES - 1 else 2,
            )

    @jit
    def copy_bmm1_res_l0c_to_ub(self, bmm1_res_ub):
        bmm1_res_l0c_view = self.buffer_storage.bmm1_res_l0c
        mem_copy(
            bmm1_res_ub,
            bmm1_res_l0c_view.partition(dim=0),
            options=copy_options(unit_flag=_MMAD_FINAL_UNIT_FLAG),
        )

    @jit
    def store_bmm2_result(self, d_tile, kv_tile_idx, pv_partial_l0c, outputs):
        if const_expr(d_tile >= _D_F32_TILES // 2):
            acc_target, pv_target = (
                outputs.acc_upper,
                outputs.pv_upper,
            )
        else:
            acc_target, pv_target = (outputs.acc_lower, outputs.pv_lower)
        if kv_tile_idx == 0:
            target = tile_slice(
                acc_target,
                (self.subblock_query_head_count, _FP32_VECTOR_LENGTH),
                (0, d_tile % _L0B_SLOTS),
            )
            mem_copy(
                target,
                pv_partial_l0c.partition(dim=0),
                options=copy_options(unit_flag=3),
            )
        else:
            target = tile_slice(
                pv_target,
                (self.subblock_query_head_count, _FP32_VECTOR_LENGTH),
                (0, d_tile % _L0B_SLOTS),
            )
            mem_copy(
                target,
                pv_partial_l0c.partition(dim=0),
                options=copy_options(unit_flag=3),
            )

    @jit
    def iterate_bmm2(
        self,
        kv_tile_idx,
        kv_lower_rows_l1,
        kv_upper_rows_l1,
        bmm2_a_l1,
        attention_acc_lower_d_ub,
        bmm2_res_lower_d_ub,
        attention_acc_upper_d_ub,
        bmm2_res_upper_d_ub,
    ):
        outputs = Bmm2OutputBuffers(
            acc_lower=attention_acc_lower_d_ub,
            pv_lower=bmm2_res_lower_d_ub,
            acc_upper=attention_acc_upper_d_ub,
            pv_upper=bmm2_res_upper_d_ub,
        )
        set_mmad_direction("n")
        l0_a = self.buffer_storage.l0a_ring.next_write()
        for d_tile in range_constexpr(_D_F32_TILES):
            l0_b = self.buffer_storage.l0b_ring.next_write()
            mem_copy(
                get_bmm2_operand_half(l0_b, 0),
                get_nz_column_tile(
                    kv_lower_rows_l1, _KV_ROWS_PER_VECTOR, d_tile
                ).permute(1, 0),
            )
            mem_copy(
                get_bmm2_operand_half(l0_b, 1),
                get_nz_column_tile(
                    kv_upper_rows_l1, _KV_ROWS_PER_VECTOR, d_tile
                ).permute(1, 0),
            )
            if const_expr(d_tile == 0):
                mem_copy(
                    view_nz(l0_a, self.query_head_tile_size, _BASE_TILE_SIZE),
                    view_nz(bmm2_a_l1, self.query_head_tile_size, _BASE_TILE_SIZE),
                )
            pv_partial_l0c = self.buffer_storage.bmm2_res_l0c_ring.next_write()
            matmul(
                pv_partial_l0c,
                view_nz(l0_a, self.query_head_tile_size, _BASE_TILE_SIZE),
                view_nz(l0_b, _FP32_VECTOR_LENGTH, _BASE_TILE_SIZE),
                init=True,
                unit_flag=3,
            )
            self.store_bmm2_result(d_tile, kv_tile_idx, pv_partial_l0c, outputs)

    @jit
    def iterate_bmm2_tail(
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
        outputs = Bmm2OutputBuffers(
            acc_lower=attention_acc_lower_d_ub,
            pv_lower=bmm2_res_lower_d_ub,
            acc_upper=attention_acc_upper_d_ub,
            pv_upper=bmm2_res_upper_d_ub,
        )
        set_mmad_direction("n")
        lower = scalar_select(aligned_rows < 64, aligned_rows, 64)
        upper = scalar_select(aligned_rows > 64, aligned_rows - 64, 0)
        l0_a = self.buffer_storage.l0a_ring.next_write()
        for d_tile in range_constexpr(_D_F32_TILES):
            l0_b = self.buffer_storage.l0b_ring.next_write()
            mem_copy(
                view_nz(l0_b, 64, lower),
                get_nz_column_tile(kv_lower_rows_l1, 64, d_tile)[0:lower, 0:64].permute(
                    1, 0
                ),
            )
            # Preserve one upper-ring transaction; a dummy K group is never
            # consumed by MMAD when aligned_rows <= 64.
            upper_copy_rows = scalar_select(upper > 0, upper, 16)
            mem_copy(
                from_tensor(
                    l0_b,
                    layout=make_layout((64, upper_copy_rows)),
                    offset=64 * 64 * 2,
                    data_format="nz",
                ),
                get_nz_column_tile(kv_upper_rows_l1, 64, d_tile)[
                    0:upper_copy_rows, 0:64
                ].permute(1, 0),
            )
            if const_expr(d_tile == 0):
                mem_copy(
                    view_nz(l0_a, self.query_head_tile_size, aligned_rows),
                    view_nz(bmm2_a_l1, self.query_head_tile_size, aligned_rows),
                )
            pv_partial_l0c = self.buffer_storage.bmm2_res_l0c_ring.next_write()
            pv_partial_l0c = matmul(
                pv_partial_l0c,
                view_nz(l0_a, self.query_head_tile_size, aligned_rows),
                view_nz(l0_b, 64, aligned_rows),
                init=True,
                unit_flag=3,
            )
            self.store_bmm2_result(d_tile, kv_tile_idx, pv_partial_l0c, outputs)

    @jit
    def iterate_bmm1_tail(
        self,
        active_query_idx,
        kv_lower_rows_l1,
        kv_upper_rows_l1,
        query_heads_l1_wide,
        aligned_rows,
        valid_rows,
    ):
        set_mmad_direction("m")
        lower = scalar_select(aligned_rows < 64, aligned_rows, 64)
        upper = scalar_select(aligned_rows > 64, aligned_rows - 64, 0)
        score = view_nz(
            self.buffer_storage.bmm1_res_l0c, self.query_head_tile_size, valid_rows
        )
        # Eight D-axis slices are accumulated into one QK score tile.
        for d_tile in range_constexpr(_D_F32_TILES):
            l0_a = self.buffer_storage.l0a_ring.next_write()
            if const_expr(d_tile < _WIDE_F32_TILES):
                front, back = query_heads_l1_wide
                q_column_tile = d_tile
            else:
                front = self.buffer_storage.query_front_l1_tail
                back = self.buffer_storage.query_back_l1_tail
                q_column_tile = d_tile - _WIDE_F32_TILES
            front_heads = self.buffer_storage.q_front_heads
            back_heads = self.buffer_storage.q_back_heads
            mem_copy(
                get_q_l0a_rows(l0_a, front_heads, 0),
                get_nz_column_tile(front, 32, q_column_tile)[0:front_heads, 0:64],
            )
            if const_expr(back_heads > 0):
                mem_copy(
                    get_q_l0a_rows(l0_a, back_heads, 32),
                    get_nz_column_tile(back, 32, q_column_tile)[0:back_heads, 0:64],
                )
            l0_b = self.buffer_storage.l0b_ring.next_write()
            mem_copy(
                get_bmm1_tail_operand(l0_b, lower, aligned_rows, 0),
                get_nz_column_tile(kv_lower_rows_l1, 64, d_tile)[0:lower, 0:64],
            )
            # Both AIV producers publish every tile. Consume the upper ring even
            # when R <= 64; its 16-row dummy load lands beyond the live L0B extent.
            upper_copy_rows = scalar_select(upper > 0, upper, 16)
            upper_row_start = scalar_select(upper > 0, 64, aligned_rows * 4)
            mem_copy(
                get_bmm1_tail_operand(
                    l0_b, upper_copy_rows, aligned_rows, upper_row_start
                ),
                get_nz_column_tile(kv_upper_rows_l1, 64, d_tile)[
                    0:upper_copy_rows, 0:64
                ],
            )
            score = matmul(
                score,
                view_nz(l0_a, self.query_head_tile_size, _FP32_VECTOR_LENGTH),
                view_nz(l0_b, valid_rows, 64),
                init=d_tile == 0,
                unit_flag=_MMAD_FINAL_UNIT_FLAG if d_tile == _D_F32_TILES - 1 else 2,
            )

        return score


@datastruct
class HighPerfSmlaConstInfo:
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
def calc_ori_sparse_capacity(const_info):
    ori_capacity = dtypes.int64(const_info.ori_sparse_index_width)
    if const_info.ori_win_left >= 0:
        ori_window_length = const_info.ori_win_left + 1 + const_info.ori_win_right
        ori_capacity = scalar_select(
            ori_capacity < ori_window_length, ori_capacity, ori_window_length
        )
    return ori_capacity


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
def find_tnd_metadata_batch(
    cu_seqlens_q, const_info, first_batch, final_batch, candidate_row
):
    selected_batch = first_batch
    selected_base = dtypes.int64(cu_seqlens_q[first_batch])
    selected_end = dtypes.int64(cu_seqlens_q[first_batch + 1])
    if first_batch < final_batch:
        prefix_start = dtypes.int64(cu_seqlens_q[0])
        prefix_end = dtypes.int64(cu_seqlens_q[const_info.batch_count])
        average_span = (prefix_end - prefix_start) // const_info.batch_count
        average_span = scalar_select(average_span > 0, average_span, 1)
        guess = (candidate_row - prefix_start) // average_span
        guess = scalar_select(guess < first_batch, first_batch, guess)
        guess = scalar_select(guess > final_batch, final_batch, guess)
        selected_batch = guess
        selected_base = dtypes.int64(cu_seqlens_q[guess])
        selected_end = dtypes.int64(cu_seqlens_q[guess + 1])
        if candidate_row < selected_base or candidate_row >= selected_end:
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
    return selected_batch, selected_base, selected_end


@jit
def tnd_metadata_task_context(
    seqused_q_gm,
    cu_seqlens_q,
    const_info,
    metadata_task_idx,
    first_batch,
    first_query,
    last_batch,
    last_query,
):
    query_row_idx = dtypes.int64(0)
    batch_result = dtypes.int64(0)
    query_pos_result = dtypes.int64(0)
    valid_q_result = dtypes.int64(0)
    found = dtypes.int64(0)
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
            selected_batch, selected_base, selected_end = find_tnd_metadata_batch(
                cu_seqlens_q, const_info, first_batch, final_batch, candidate_row
            )
            query_row_idx = candidate_row
            batch_result = selected_batch
            query_pos_result = candidate_row - selected_base
            valid_q_result = selected_end - selected_base
            if const_info.has_seqused_q != 0:
                valid_q_result = dtypes.int64(seqused_q_gm[selected_batch])
            found = dtypes.int64(1)
    return query_row_idx, batch_result, query_pos_result, valid_q_result, found


@jit
def bsnd_metadata_task_context(
    seqused_q_gm,
    const_info,
    metadata_task_idx,
    first_batch,
    first_query,
    last_batch,
    last_query,
):
    query_row_idx = dtypes.int64(0)
    batch_result = dtypes.int64(0)
    query_pos_result = dtypes.int64(0)
    valid_q_result = dtypes.int64(0)
    found = dtypes.int64(0)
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
def get_metadata_task_context(
    metadata_gm, seqused_q_gm, cu_seqlens_q, const_info, metadata_task_idx, fd_end=0
):
    base = get_block_idx() * _METADATA_STRIDE
    context = (dtypes.int64(0),) * 5
    if dtypes.int32(metadata_gm[base]) != 0:
        first_batch = dtypes.int64(metadata_gm[base + 1])
        first_query = dtypes.int64(metadata_gm[base + 2])
        last_batch = dtypes.int64(metadata_gm[base + _METADATA_LAST_BATCH])
        last_query = dtypes.int64(metadata_gm[base + _METADATA_LAST_QUERY])
        last_query = last_query + scalar_select(fd_end > 0, 1, 0)
        if const_info.batch_mode == _BATCH_MODE_TND:
            context = tnd_metadata_task_context(
                seqused_q_gm,
                cu_seqlens_q,
                const_info,
                metadata_task_idx,
                first_batch,
                first_query,
                last_batch,
                last_query,
            )
        else:
            context = bsnd_metadata_task_context(
                seqused_q_gm,
                const_info,
                metadata_task_idx,
                first_batch,
                first_query,
                last_batch,
                last_query,
            )
    return context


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


@dataclass(frozen=True)
class SparseSequenceInputs:
    ori_topk_length_gm: object = None
    cmp_topk_length_gm: object = None
    seqused_ori_kv_gm: object = None
    seqused_cmp_kv_gm: object = None
    cmp_residual_kv_gm: object = None
    metadata_gm: object = None
    seqused_q_gm: object = None
    cu_seqlens_q: object = None
    cu_seqlens_ori_kv: object = None
    cu_seqlens_cmp_kv: object = None
    const_info: object = None


@datastruct
class SparseKvLengths:
    ori_kv_base_row: dtypes.int64
    cmp_kv_base_row: dtypes.int64
    ori_kv_length: dtypes.int64
    cmp_kv_length: dtypes.int64
    ori_kv_start_row: dtypes.int64
    ori_valid_kv_length: dtypes.int64
    cmp_valid_kv_length: dtypes.int64
    ori_tiles: dtypes.int64
    kv_tile_count: dtypes.int64


@datastruct
class SparseMetadataTask:
    metadata_task_idx: dtypes.int64
    query_row_idx: dtypes.int64
    batch_idx: dtypes.int64
    ori_kv_base_row: dtypes.int64
    cmp_kv_base_row: dtypes.int64
    ori_kv_length: dtypes.int64
    cmp_kv_length: dtypes.int64
    ori_kv_start_row: dtypes.int64
    ori_valid_kv_length: dtypes.int64
    cmp_valid_kv_length: dtypes.int64
    ori_tile_count: dtypes.int64
    kv_tile_count: dtypes.int64
    found: dtypes.int64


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
def limit_sparse_length(length, width, topk_lengths, row, has_topk_length):
    length = scalar_select(length < width, length, width)
    if has_topk_length != 0:
        length = clamp_kv_length(dtypes.int64(topk_lengths[row]), length)
    return length


@jit
def ori_query_kv_span(inputs, effective, query_row, query_pos, valid_queries):
    info = inputs.const_info
    begin = dtypes.int64(0)
    end = effective
    if info.ori_mask_mode == _MASK_CAUSAL:
        end = clamp_kv_length(effective - valid_queries + query_pos + 1, effective)
    if info.ori_mask_mode == _MASK_SLIDING_WINDOW:
        if info.ori_win_left >= 0:
            begin = clamp_kv_length(
                effective - valid_queries + query_pos - info.ori_win_left, effective
            )
        if info.ori_win_right >= 0:
            end = clamp_kv_length(
                effective - valid_queries + query_pos + info.ori_win_right + 1,
                effective,
            )
    length = scalar_select(end > begin, end - begin, 0)
    if info.is_ori_dense == 0:
        length = limit_sparse_length(
            length,
            info.ori_sparse_index_width,
            inputs.ori_topk_length_gm,
            query_row,
            info.has_ori_topk_length,
        )
    return begin, length


@jit
def cmp_query_kv_length(
    inputs, effective, query_row, batch_idx, query_pos, valid_queries
):
    info = inputs.const_info
    length = dtypes.int64(0)
    if info.has_cmp != 0:
        limit = effective
        if info.cmp_mask_mode == _MASK_CAUSAL:
            restored = effective * info.cmp_ratio
            if info.cmp_ratio != 1:
                restored = restored + dtypes.int64(inputs.cmp_residual_kv_gm[batch_idx])
            limit = clamp_kv_length(
                (restored - valid_queries + query_pos + 1) // info.cmp_ratio, effective
            )
        length = limit_sparse_length(
            limit,
            info.cmp_sparse_index_width,
            inputs.cmp_topk_length_gm,
            query_row,
            info.has_cmp_topk_length,
        )
    return length


@jit
def calc_sparse_query_kv_lengths(
    inputs, query_row_idx, batch_idx, query_seq_idx, valid_query_count
):
    info = inputs.const_info
    ori_base, cmp_base, ori_capacity, cmp_capacity = get_batch_kv_context(
        inputs.cu_seqlens_ori_kv, inputs.cu_seqlens_cmp_kv, info, batch_idx
    )
    ori_effective = effective_kv_length(
        ori_capacity, inputs.seqused_ori_kv_gm, info.has_seqused_ori_kv, batch_idx
    )
    cmp_effective = cmp_capacity
    if info.has_cmp != 0 and info.has_seqused_cmp_kv != 0:
        cmp_effective = effective_kv_length(
            cmp_capacity, inputs.seqused_cmp_kv_gm, info.has_seqused_cmp_kv, batch_idx
        )
    begin, ori_length = ori_query_kv_span(
        inputs, ori_effective, query_row_idx, query_seq_idx, valid_query_count
    )
    cmp_length = cmp_query_kv_length(
        inputs,
        cmp_effective,
        query_row_idx,
        batch_idx,
        query_seq_idx,
        valid_query_count,
    )
    ori_tiles = (ori_length + _BASE_TILE_SIZE - 1) // _BASE_TILE_SIZE
    return SparseKvLengths(
        ori_kv_base_row=ori_base,
        cmp_kv_base_row=cmp_base,
        ori_kv_length=ori_capacity,
        cmp_kv_length=cmp_capacity,
        ori_kv_start_row=begin,
        ori_valid_kv_length=ori_length,
        cmp_valid_kv_length=cmp_length,
        ori_tiles=ori_tiles,
        kv_tile_count=ori_tiles + (cmp_length + _BASE_TILE_SIZE - 1) // _BASE_TILE_SIZE,
    )


@jit
def set_metadata_task_lengths(task, lengths):
    task.ori_kv_base_row = lengths.ori_kv_base_row
    task.cmp_kv_base_row = lengths.cmp_kv_base_row
    task.ori_kv_length = lengths.ori_kv_length
    task.cmp_kv_length = lengths.cmp_kv_length
    task.ori_kv_start_row = lengths.ori_kv_start_row
    task.ori_valid_kv_length = lengths.ori_valid_kv_length
    task.cmp_valid_kv_length = lengths.cmp_valid_kv_length
    task.ori_tile_count = lengths.ori_tiles
    task.kv_tile_count = lengths.kv_tile_count


@jit
def get_next_nonempty_metadata_task(
    inputs, metadata_task_idx, metadata_task_count, fd_start=0, fd_end=0
):
    task = SparseMetadataTask(
        metadata_task_idx=dtypes.int64(metadata_task_idx),
        query_row_idx=0,
        batch_idx=0,
        ori_kv_base_row=0,
        cmp_kv_base_row=0,
        ori_kv_length=0,
        cmp_kv_length=0,
        ori_kv_start_row=0,
        ori_valid_kv_length=0,
        cmp_valid_kv_length=0,
        ori_tile_count=0,
        kv_tile_count=0,
        found=0,
    )
    scan = scalar_select(metadata_task_idx < metadata_task_count, 1, 0)
    while scan != 0:
        row, batch, position, valid_queries, context_found = get_metadata_task_context(
            inputs.metadata_gm,
            inputs.seqused_q_gm,
            inputs.cu_seqlens_q,
            inputs.const_info,
            task.metadata_task_idx,
            fd_end,
        )
        task.query_row_idx = row
        task.batch_idx = batch
        if context_found != 0 and position < valid_queries:
            lengths = calc_sparse_query_kv_lengths(
                inputs, row, batch, position, valid_queries
            )
            set_metadata_task_lengths(task, lengths)
        segment_begin = scalar_select(task.metadata_task_idx == 0, fd_start, 0)
        segment_end = task.kv_tile_count
        if task.metadata_task_idx + 1 == metadata_task_count and fd_end > 0:
            segment_end = min(segment_end, fd_end)
        task.kv_tile_count = max(dtypes.int64(0), segment_end - segment_begin)
        task.found = scalar_select(task.kv_tile_count > 0, 1, 0)
        if task.found == 0:
            task.metadata_task_idx = task.metadata_task_idx + 1
        scan = scalar_select(
            task.metadata_task_idx < metadata_task_count,
            scalar_select(task.found == 0, 1, 0),
            0,
        )
    return task


@dataclass(frozen=True)
class PaOffsetRegisters:
    mask: object
    lane: object
    stride_low: object
    stride_high: object
    use_page_shift: object
    active: object
    last: object


@dataclass(frozen=True)
class PaOffsetCopyViews:
    cols: object
    col_base: object
    row_bytes: object
    kv_bytes: object
    dst: object
    first: object
    address_row: object
    workspace: object
    valid_length: object


@dataclass(frozen=True)
class VectorStepBuffers:
    bmm1_res_ub_read: object
    vec1_res_ub: object
    bmm2_a_l1_write: object
    attention_acc_lower_d_ub: object
    bmm2_res_lower_d_ub: object
    attention_acc_upper_d_ub: object
    bmm2_res_upper_d_ub: object
    attention_out_lower_d_ub: object
    attention_out_upper_d_ub: object


@dataclass(frozen=True)
class DelayedGatherTask:
    query_row_idx: object
    kv_tile_idx: object
    valid_kv_length: object
    prior_query_tile_count: object
    stream_kv_tile_idx: object
    batch_idx: object
    ori_kv_base_row: object
    cmp_kv_base_row: object
    ori_kv_length: object
    cmp_kv_length: object
    ori_kv_start_row: object
    is_cmp: object


@dataclass(frozen=True)
class DelayedSoftmaxTask:
    active_query_idx: object
    query_row_idx: object
    kv_tile_idx: object
    valid_kv_length: object
    kv_tile_count: object
    stream_kv_tile_idx: object
    ori_kv_length: object
    cmp_kv_length: object
    is_cmp: object


@dataclass(frozen=True)
class DelayedUpdateTask:
    active_query_idx: object
    query_row_idx: object
    kv_tile_idx: object
    kv_tile_count: object


@datastruct
class VectorLoopState:
    active_query_idx: dtypes.int64
    metadata_task_idx: dtypes.int64
    query_row_idx: dtypes.int64
    prior_query_tile_count: dtypes.int64
    pipeline_tick: dtypes.int64
    active_query_count: dtypes.int64


@datastruct
class VectorQueryState:
    ori_valid_kv_length: dtypes.int64
    cmp_valid_kv_length: dtypes.int64
    ori_tile_count: dtypes.int64
    kv_tile_count: dtypes.int64
    batch_idx: dtypes.int64
    ori_kv_base_row: dtypes.int64
    cmp_kv_base_row: dtypes.int64
    ori_kv_length: dtypes.int64
    cmp_kv_length: dtypes.int64
    ori_kv_start_row: dtypes.int64
    steps: dtypes.int64
    is_empty_query: dtypes.int64
    is_draining: dtypes.int64


@datastruct
class CubeLoopState:
    active_query_idx: dtypes.int64


@jit
def _linearize_tensor(tensor):
    return tensor.view(math.prod(tensor.shape))


@jit
def _linearize_pa_storage(cache, page_stride_elements):
    # Cover the physical span, including gaps between consecutive pages.
    pages, page_size, _, head_dim = cache.shape
    span = (pages - 1) * page_stride_elements + page_size * head_dim
    span = scalar_select(pages > 0, span, 0)
    return from_tensor(cache, layout=make_layout((span,)))


@kernel(
    profile=cannbotdsl.ProfileSpec(
        name="SparseN64Kernel",
        op_type="SparseFlashMla",
        inputs=(
            "q",
            "ori_kv_gm",
            "cmp_kv_gm",
            "ori_sparse_indices_gm",
            "cmp_sparse_indices_gm",
            "ori_block_table_gm",
            "cmp_block_table_gm",
            "cu_seqlens_q",
            "cu_seqlens_ori_kv",
            "cu_seqlens_cmp_kv",
            "seqused_q_gm",
            "seqused_ori_kv_gm",
            "seqused_cmp_kv_gm",
            "cmp_residual_kv_gm",
            "ori_topk_length_gm",
            "cmp_topk_length_gm",
            "sinks_gm",
            "metadata_gm",
        ),
        outputs=("attention_out_gm", "softmax_lse_gm"),
    )
)
class SparseN64Kernel:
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
        self.kv_mode = kv_mode
        self.is_ori_dense = is_ori_dense
        self.pa_scalar = pa_scalar
        self.pa_offset_narrow = pa_offset_narrow

    def __call__(
        self,
        q: Tensor,
        ori_kv_gm: Tensor,
        cmp_kv_gm: Tensor,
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
        const_info: HighPerfSmlaConstInfo,
        fd_workspace_gm: Tensor,
    ):
        q = _linearize_tensor(q)
        if const_expr(self.kv_mode == _KV_MODE_PA):
            ori_kv_gm = _linearize_pa_storage(
                ori_kv_gm, const_info.ori_page_stride_elems
            )
            cmp_kv_gm = _linearize_pa_storage(
                cmp_kv_gm, const_info.cmp_page_stride_elems
            )
        else:
            ori_kv_gm = _linearize_tensor(ori_kv_gm)
            cmp_kv_gm = _linearize_tensor(cmp_kv_gm)
        ori_sparse_indices_gm = _linearize_tensor(ori_sparse_indices_gm)
        cmp_sparse_indices_gm = _linearize_tensor(cmp_sparse_indices_gm)
        ori_block_table_gm = _linearize_tensor(ori_block_table_gm)
        cmp_block_table_gm = _linearize_tensor(cmp_block_table_gm)
        ori_topk_length_gm = _linearize_tensor(ori_topk_length_gm)
        cmp_topk_length_gm = _linearize_tensor(cmp_topk_length_gm)
        attention_out_gm = _linearize_tensor(attention_out_gm)
        softmax_lse_gm = _linearize_tensor(softmax_lse_gm)
        self._initialize_fd_metadata(
            metadata_gm, cu_seqlens_q, const_info, fd_workspace_gm
        )
        vector_inputs = VectorPipelineInputs(
            ori_kv_gm=ori_kv_gm,
            cmp_kv_gm=cmp_kv_gm,
            ori_sparse_indices_gm=ori_sparse_indices_gm,
            cmp_sparse_indices_gm=cmp_sparse_indices_gm,
            ori_block_table_gm=ori_block_table_gm,
            cmp_block_table_gm=cmp_block_table_gm,
            ori_kv_byte_offsets_gm=ori_kv_byte_offsets_gm,
            cmp_kv_byte_offsets_gm=cmp_kv_byte_offsets_gm,
            ori_topk_length_gm=ori_topk_length_gm,
            cmp_topk_length_gm=cmp_topk_length_gm,
            seqused_ori_kv_gm=seqused_ori_kv_gm,
            seqused_cmp_kv_gm=seqused_cmp_kv_gm,
            cmp_residual_kv_gm=cmp_residual_kv_gm,
            metadata_gm=metadata_gm,
            seqused_q_gm=seqused_q_gm,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_ori_kv=cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
            sinks_gm=sinks_gm,
            attention_out_gm=attention_out_gm,
            softmax_lse_gm=softmax_lse_gm,
            const_info=const_info,
        )
        if const_expr(self.kv_mode == _KV_MODE_PA and not self.pa_scalar):
            self.init_pa_offset_buffers(const_info)
            if is_aic():
                cube_sync_intra_wait(PIPE.MTE1, _PA_SYNC_ID)
                cube_sync_intra_wait(
                    PIPE.MTE1, _PA_SYNC_ID + _PA_SECOND_VECTOR_SYNC_OFFSET
                )
                cube_sync_block_arrive(PIPE.MTE1, _PA_SYNC_ID, mode=2)
            else:
                self._run_pa_offset_prepass(vector_inputs)
            # Both AIV stores and the AIC relay are complete here. Reclaim the
            # allocator-owned PA arena before declaring main-pipeline storage.
            onchip_rewind(reset_sync_id=False)
        self.init_main_pipeline_buffers()
        if is_aic():
            self._run_cube_pipeline(q, vector_inputs)
        else:
            self.process_vector(vector_inputs)
        # Every launched AIC/AIV observes the same metadata gate, including
        # disabled FA cores, before entering the global barrier.
        # AICPU packs FD records immediately after all launched FA records.
        fd_table_base = dtypes.int64(const_info.cube_core_count) * _METADATA_STRIDE
        if dtypes.int32(metadata_gm[fd_table_base]) != 0:
            global_sync_all()
            onchip_rewind(reset_sync_id=False)
            self.vector_block.setup_fd_reduce_buffers()
            if not is_aic():
                self._run_fd_reduce(vector_inputs, fd_workspace_gm, fd_table_base)

    @jit
    def _initialize_fd_metadata(
        self, metadata_gm, cu_seqlens_q, const_info, fd_workspace_gm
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

    @jit
    def _run_pa_offset_prepass(self, inputs):
        self.calc_pa_offsets(
            PaOffsetPrepassInputs(
                ori_idx=inputs.ori_sparse_indices_gm,
                cmp_idx=inputs.cmp_sparse_indices_gm,
                ori_ws=inputs.ori_kv_byte_offsets_gm,
                cmp_ws=inputs.cmp_kv_byte_offsets_gm,
                bt_ori=inputs.ori_block_table_gm,
                bt_cmp=inputs.cmp_block_table_gm,
                len_ori=inputs.ori_topk_length_gm,
                len_cmp=inputs.cmp_topk_length_gm,
                used_ori=inputs.seqused_ori_kv_gm,
                used_cmp=inputs.seqused_cmp_kv_gm,
                residual=inputs.cmp_residual_kv_gm,
                metadata=inputs.metadata_gm,
                used_q=inputs.seqused_q_gm,
                cu_q=inputs.cu_seqlens_q,
                cu_ori=inputs.cu_seqlens_ori_kv,
                cu_cmp=inputs.cu_seqlens_cmp_kv,
                info=inputs.const_info,
            )
        )

    @jit
    def _run_cube_pipeline(self, q, inputs):
        self.process_cube(
            CubePipelineInputs(
                q=q,
                ori_topk_length_gm=inputs.ori_topk_length_gm,
                cmp_topk_length_gm=inputs.cmp_topk_length_gm,
                seqused_ori_kv_gm=inputs.seqused_ori_kv_gm,
                seqused_cmp_kv_gm=inputs.seqused_cmp_kv_gm,
                cmp_residual_kv_gm=inputs.cmp_residual_kv_gm,
                metadata_gm=inputs.metadata_gm,
                seqused_q_gm=inputs.seqused_q_gm,
                cu_seqlens_q=inputs.cu_seqlens_q,
                cu_seqlens_ori_kv=inputs.cu_seqlens_ori_kv,
                cu_seqlens_cmp_kv=inputs.cu_seqlens_cmp_kv,
                const_info=inputs.const_info,
            )
        )

    @jit
    def _run_fd_reduce(self, inputs, fd_workspace_gm, fd_table_base):
        const_info = inputs.const_info
        fd_base = (
            fd_table_base
            + (get_block_idx() * 2 + get_subblock_id()) * _FD_METADATA_STRIDE
        )
        if dtypes.int32(inputs.metadata_gm[fd_base]) != 0:
            batch = dtypes.int64(inputs.metadata_gm[fd_base + 1])
            query = batch * const_info.query_rows_per_batch + dtypes.int64(
                inputs.metadata_gm[fd_base + 2]
            )
            if const_info.batch_mode == _BATCH_MODE_TND:
                query = dtypes.int64(inputs.cu_seqlens_q[batch]) + dtypes.int64(
                    inputs.metadata_gm[fd_base + 2]
                )
            self.vector_block.fd_reduce(
                fd_workspace_gm,
                inputs.attention_out_gm,
                inputs.softmax_lse_gm,
                inputs.const_info,
                query,
                dtypes.int64(inputs.metadata_gm[fd_base + 3]),
                dtypes.int64(inputs.metadata_gm[fd_base + 4]),
                dtypes.int64(inputs.metadata_gm[fd_base + 5]),
                dtypes.int64(inputs.metadata_gm[fd_base + 6]),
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
        self.buffer_storage = HighPerfSmlaStorage(self.dtype)
        self.cube_block = HighPerfSmlaMatmul(self.buffer_storage)
        self.vec0_block = HighPerfSmlaVec0Indices(self.buffer_storage, self.batch_mode)
        self.vector_block = HighPerfSmlaVector(self.buffer_storage)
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
            self.pa_ori_index_width = dtypes.int32(0)
            self.pa_ori_table_width = dtypes.int32(0)
        else:
            self.pa_ori_index_width = const_info.ori_sparse_index_width
            self.pa_ori_table_width = const_info.ori_block_table_width
        self.pa_cmp_index_width = const_info.cmp_sparse_index_width
        self.pa_cmp_table_width = const_info.cmp_block_table_width
        self.pa_narrow, self.pa_rows = self.pa_offset_narrow, const_info.pa_group_rows
        self.pa_ori_aligned_width = (self.pa_ori_index_width + 127) // 128 * 128
        self.pa_cmp_aligned_width = (self.pa_cmp_index_width + 127) // 128 * 128
        self.pa_ori_window, self.pa_cmp_window = (
            const_info.pa_ori_window,
            const_info.pa_cmp_window,
        )
        self.pa_ori_table_elements = scalar_select(
            self.pa_ori_index_width > 0,
            max(64, (self.pa_ori_table_width + 7) // 8 * 8),
            0,
        )
        self.pa_cmp_table_elements = scalar_select(
            self.pa_cmp_index_width > 0,
            max(64, (self.pa_cmp_table_width + 7) // 8 * 8),
            0,
        )
        self.pa_ori_index_offset = (
            self.pa_ori_table_elements + self.pa_cmp_table_elements
        )
        self.pa_cmp_index_offset = (
            self.pa_ori_index_offset + (self.pa_rows * self.pa_ori_window + 7) // 8 * 8
        )
        self.pa_ori_length_offset = (
            self.pa_cmp_index_offset + (self.pa_rows * self.pa_cmp_window + 7) // 8 * 8
        )
        self.pa_cmp_length_offset = self.pa_ori_length_offset + 24
        self.pa_out_cols = (self.pa_ori_window + 127) // 128 * 128 + (
            self.pa_cmp_window + 127
        ) // 128 * 128
        self.pa_input_ring = RingBuffer(
            MemLoc.UB, dtypes.int32, make_layout((1, _PA_INPUT_ELEMS)), depth=_PA_DEPTH
        )
        self.pa_output_ring = RingBuffer(
            MemLoc.UB, dtypes.int64, make_layout((1, _PA_OUTPUT_ELEMS)), depth=_PA_DEPTH
        )

    @jit
    def pa_group_context(self, task, end):
        query_row, batch, query_position, valid_query_length, found = (
            get_metadata_task_context(
                self.pa_metadata,
                self.pa_seqused_q,
                self.pa_cu_q,
                self.pa_info,
                task,
                self.fd_end,
            )
        )
        batch_end = (batch + 1) * self.pa_info.query_rows_per_batch
        if const_expr(self.batch_mode == _BATCH_MODE_TND):
            batch_end = dtypes.int64(self.pa_cu_q[batch + 1])
        row_count = min(
            dtypes.int64(self.pa_rows), min(end - task, batch_end - query_row)
        )
        if self.fd_start > 0 or self.fd_end > 0:
            row_count = dtypes.int64(1)
        return query_row, batch, row_count

    @jit
    def pa_load_group(self, task, end, ori_column=0, cmp_column=0):
        first, batch, row_count = self.pa_group_context(task, end)
        slot = self.pa_input_ring.next_write()
        self._load_pa_group_block_tables(slot, batch)
        self._load_pa_group_full_indices(slot, first, row_count)
        if const_expr(self.is_ori_dense):
            self.pa_load_group_rows(slot, task, row_count, ori_column, cmp_column, True)
        elif (
            self.pa_ori_window == self.pa_ori_index_width
            and self.pa_cmp_window == self.pa_cmp_index_width
        ):
            # The full-window indices were already loaded as one group.
            self.pa_load_group_rows(
                slot, task, row_count, ori_column, cmp_column, False
            )
        else:
            self.pa_load_group_rows(slot, task, row_count, ori_column, cmp_column, True)
        return row_count

    @jit
    def _load_pa_group_block_tables(self, slot, batch):
        if self.pa_ori_index_width != 0:
            mem_copy(
                from_tensor(
                    _pa_input_view(slot, 0, self.pa_ori_table_elements),
                    layout=make_layout((1, self.pa_ori_table_width)),
                ),
                self.pa_bt_ori[
                    batch * self.pa_ori_table_width : (batch + 1)
                    * self.pa_ori_table_width,
                ].view(1, self.pa_ori_table_width),
            )
        if self.pa_cmp_index_width != 0:
            mem_copy(
                from_tensor(
                    _pa_input_view(
                        slot, self.pa_ori_table_elements, self.pa_cmp_table_elements
                    ),
                    layout=make_layout((1, self.pa_cmp_table_width)),
                ),
                self.pa_bt_cmp[
                    batch * self.pa_cmp_table_width : (batch + 1)
                    * self.pa_cmp_table_width,
                ].view(1, self.pa_cmp_table_width),
            )

    @jit
    def _load_pa_group_full_indices(self, slot, first, row_count):
        # Restore the E38 full-window bulk GM-to-UB transfer.
        if (
            self.pa_ori_window == self.pa_ori_index_width
            and self.pa_ori_index_width != 0
        ):
            mem_copy(
                from_tensor(
                    _pa_input_view(
                        slot,
                        self.pa_ori_index_offset,
                        self.pa_rows * self.pa_ori_window,
                    ),
                    layout=make_layout((1, row_count * self.pa_ori_index_width)),
                ),
                self.pa_idx_ori[
                    first * self.pa_ori_index_width : (first + row_count)
                    * self.pa_ori_index_width,
                ].view(1, row_count * self.pa_ori_index_width),
            )
        if (
            self.pa_cmp_window == self.pa_cmp_index_width
            and self.pa_cmp_index_width != 0
        ):
            mem_copy(
                from_tensor(
                    _pa_input_view(
                        slot,
                        self.pa_cmp_index_offset,
                        self.pa_rows * self.pa_cmp_window,
                    ),
                    layout=make_layout((1, row_count * self.pa_cmp_index_width)),
                ),
                self.pa_idx_cmp[
                    first * self.pa_cmp_index_width : (first + row_count)
                    * self.pa_cmp_index_width,
                ].view(1, row_count * self.pa_cmp_index_width),
            )

    @jit
    def pa_load_group_rows(
        self,
        slot,
        task,
        row_count,
        ori_column,
        cmp_column,
        copy_windows: cannbotdsl.Constexpr[bool],
    ):
        ori_lengths = _pa_input_view(slot, self.pa_ori_length_offset, 24)
        cmp_lengths = _pa_input_view(slot, self.pa_cmp_length_offset, 24)
        for row in cannbotdsl.range(
            dtypes.int32(0), dtypes.int32(row_count), dtypes.int32(1), unroll=1
        ):
            query_row, ori_valid_kv_length, cmp_valid_kv_length = (
                self._pa_row_context_and_kv_lengths(task + row)
            )
            ori_window_length = max(
                dtypes.int64(0),
                min(dtypes.int64(self.pa_ori_window), ori_valid_kv_length - ori_column),
            )
            cmp_window_length = max(
                dtypes.int64(0),
                min(dtypes.int64(self.pa_cmp_window), cmp_valid_kv_length - cmp_column),
            )
            ori_lengths[0, row] = dtypes.int32(ori_window_length)
            cmp_lengths[0, row] = dtypes.int32(cmp_window_length)
            if const_expr(copy_windows):
                self.pa_copy_group_windows(
                    slot,
                    query_row,
                    row,
                    ori_window_length,
                    cmp_window_length,
                    ori_column,
                    cmp_column,
                )

    @jit
    def _pa_row_context_and_kv_lengths(self, task_index):
        query_row, batch_index, query_position, valid_query_length, found = (
            get_metadata_task_context(
                self.pa_metadata,
                self.pa_seqused_q,
                self.pa_cu_q,
                self.pa_info,
                task_index,
                self.fd_end,
            )
        )
        ori_valid_kv_length, cmp_valid_kv_length = (
            dtypes.int64(0),
            dtypes.int64(0),
        )
        if found != 0 and query_position < valid_query_length:
            kv_lengths = calc_sparse_query_kv_lengths(
                SparseSequenceInputs(
                    ori_topk_length_gm=self.pa_len_ori,
                    cmp_topk_length_gm=self.pa_len_cmp,
                    seqused_ori_kv_gm=self.pa_used_ori,
                    seqused_cmp_kv_gm=self.pa_used_cmp,
                    cmp_residual_kv_gm=self.pa_residual,
                    cu_seqlens_ori_kv=self.pa_cu_ori,
                    cu_seqlens_cmp_kv=self.pa_cu_cmp,
                    const_info=self.pa_info,
                ),
                query_row,
                batch_index,
                query_position,
                valid_query_length,
            )
            ori_valid_kv_length = kv_lengths.ori_valid_kv_length
            cmp_valid_kv_length = kv_lengths.cmp_valid_kv_length
        return query_row, ori_valid_kv_length, cmp_valid_kv_length

    @jit
    def pa_copy_group_windows(
        self,
        slot,
        query_row,
        row,
        ori_window_length,
        cmp_window_length,
        ori_column,
        cmp_column,
    ):
        if self.pa_ori_window != self.pa_ori_index_width:
            count = min(
                dtypes.int64(self.pa_ori_window),
                dtypes.int64(self.pa_ori_index_width) - ori_column,
            )
            if ori_window_length > 0:
                mem_copy(
                    from_tensor(
                        _pa_input_view(
                            slot,
                            self.pa_ori_index_offset + row * self.pa_ori_window,
                            self.pa_ori_window,
                        ),
                        layout=make_layout((1, count)),
                    ),
                    self.pa_idx_ori[
                        query_row * self.pa_ori_index_width + ori_column : query_row
                        * self.pa_ori_index_width
                        + ori_column
                        + count,
                    ].view(1, count),
                )
        if self.pa_cmp_window != self.pa_cmp_index_width:
            count = min(
                dtypes.int64(self.pa_cmp_window),
                dtypes.int64(self.pa_cmp_index_width) - cmp_column,
            )
            if cmp_window_length > 0:
                mem_copy(
                    from_tensor(
                        _pa_input_view(
                            slot,
                            self.pa_cmp_index_offset + row * self.pa_cmp_window,
                            self.pa_cmp_window,
                        ),
                        layout=make_layout((1, count)),
                    ),
                    self.pa_idx_cmp[
                        query_row * self.pa_cmp_index_width + cmp_column : query_row
                        * self.pa_cmp_index_width
                        + cmp_column
                        + count,
                    ].view(1, count),
                )

    @jit
    def pa_store_byte_offsets(
        self, out, offset, page, in_page, stride_low, stride_high, mask, narrow
    ):
        page = rr.vreinterpret(page, dtypes.uint32)
        row_offset = rr.vmuls(in_page, _HEAD_DIM * _F16_BYTES, mask=mask)
        if const_expr(narrow):
            low = rr.vadd(rr.vmul(page, stride_low, mask=mask), row_offset, mask=mask)
            rr.vstore(out, offset, low, mask)
        else:
            low, high = rr.vmull(page, stride_low, dtypes.uint32, mask=mask)
            carry, low = rr.vaddco(low, row_offset, mask=mask)
            unused, high = rr.vaddc(
                high, rr.vmul(page, stride_high, mask=mask), carry, mask=mask
            )
            rr.vstore_interleave(out, offset * 2, low, high)

    @jit
    def store_pa_kv_byte_offsets_for_side(self, inputs):
        mask = rr.full_mask(elem_bits=32)
        lane = rr.varange(0, dtypes.uint32)
        stride_low = rr.vdups(inputs.page_stride_low, dtypes.uint32)
        stride_high = rr.vdups(inputs.page_stride_high, dtypes.uint32)
        use_page_shift = False
        if const_expr(not self.is_ori_dense):
            use_page_shift = inputs.page_size == _PA_SHIFT_PAGE_ROWS
        for row in cannbotdsl.range(
            dtypes.int32(0), dtypes.int32(inputs.row_count), dtypes.int32(1), unroll=1
        ):
            length = rr.vload_broadcast(inputs.valid_lengths, row)
            active = rr.vgts(length, 0, mask=mask)
            last = rr.vreinterpret(
                rr.vadds(rr.vmaxs(length, 1, mask=mask), -1, mask=mask), dtypes.uint32
            )
            registers = PaOffsetRegisters(
                mask=mask,
                lane=lane,
                stride_low=stride_low,
                stride_high=stride_high,
                use_page_shift=use_page_shift,
                active=active,
                last=last,
            )
            for chunk in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32((inputs.index_row_width + 127) // 128 * 2),
                dtypes.int32(1),
                unroll=1,
            ):
                self.pa_compute_chunk(inputs, registers, row, chunk)

    @jit
    def pa_compute_chunk(self, inputs, registers, row, chunk):
        column = rr.vmin(
            rr.vadds(registers.lane, chunk * 64, mask=registers.mask),
            registers.last,
            mask=registers.mask,
        )
        source = rr.vadds(column, row * inputs.index_row_width, mask=registers.mask)
        raw = rr.vgather(inputs.sparse_indices, source, mask=registers.active)
        logical = rr.vreinterpret(rr.vmaxs(raw, 0, mask=registers.mask), dtypes.uint32)
        page = logical
        in_page = rr.vdups(0, dtypes.uint32, mask=registers.mask)
        if registers.use_page_shift:
            page = rr.vshr(logical, _PA_SHIFT_PAGE_BITS, mask=registers.mask)
            in_page = rr.vbitwise_and(
                logical,
                rr.vdups(_PA_SHIFT_PAGE_ROWS - 1, dtypes.uint32),
                mask=registers.mask,
            )
        elif inputs.page_size != 1:
            unused, page = rr.vmull(
                logical,
                rr.vdups(inputs.reciprocal, dtypes.uint32),
                dtypes.uint32,
                mask=registers.mask,
            )
            candidate_page_start_row = rr.vmuls(
                page, inputs.page_size, mask=registers.mask
            )
            page = rr.vselect(
                rr.vsub(page, rr.vdups(1, dtypes.uint32), mask=registers.mask),
                page,
                cond_mask=rr.vgt(
                    candidate_page_start_row, logical, mask=registers.mask
                ),
            )
            in_page = rr.vsub(
                logical,
                rr.vmuls(page, inputs.page_size, mask=registers.mask),
                mask=registers.mask,
            )
        physical = rr.vgather(inputs.block_table, page, mask=registers.active)
        self.pa_store_byte_offsets(
            inputs.byte_offsets,
            row * inputs.output_row_stride + inputs.first_output_column + chunk * 64,
            physical,
            in_page,
            registers.stride_low,
            registers.stride_high,
            registers.mask,
            inputs.narrow,
        )

    @jit
    def pa_compute_store_group(self, task, end, ori_column=0, cmp_column=0):
        first, batch, row_count = self.pa_group_context(task, end)
        slot = self.pa_input_ring.next_read()
        out = self.pa_output_ring.next_write()
        words = from_tensor(
            out, dtype=dtypes.uint32, layout=make_layout((1, _PA_OUTPUT_ELEMS * 2))
        )
        ori_inputs = self.make_pa_ori_operands(slot, words, row_count)
        cmp_inputs = self.make_pa_cmp_operands(slot, words, row_count)
        with vf(mode="simd"):
            if self.pa_ori_index_width != 0:
                self.store_pa_kv_byte_offsets_for_side(ori_inputs)
            if self.pa_cmp_index_width != 0:
                self.store_pa_kv_byte_offsets_for_side(cmp_inputs)
        ready = self.pa_output_ring.next_read()
        self.store_pa_group(ready, first, row_count, ori_column, cmp_column)
        return row_count

    @jit
    def make_pa_ori_operands(self, slot, words, row_count):
        ori_stride_low = self.pa_info.ori_page_stride_byte_low
        ori_stride_high = self.pa_info.ori_page_stride_byte_high
        ori_page = self.pa_info.ori_page_size
        ori_recip = self.pa_info.ori_page_size_reciprocal
        ori_indices = _pa_input_view(
            slot, self.pa_ori_index_offset, self.pa_rows * self.pa_ori_window
        )
        ori_lengths = _pa_input_view(slot, self.pa_ori_length_offset, 24)
        ori_blocks = _pa_input_view(slot, 0, self.pa_ori_table_elements)
        return PaOffsetSideInputs(
            sparse_indices=ori_indices,
            valid_lengths=ori_lengths,
            block_table=ori_blocks,
            byte_offsets=words,
            row_count=row_count,
            index_row_width=self.pa_ori_window,
            output_row_stride=self.pa_out_cols,
            first_output_column=0,
            page_size=ori_page,
            reciprocal=ori_recip,
            page_stride_low=ori_stride_low,
            page_stride_high=ori_stride_high,
            narrow=self.pa_narrow,
        )

    @jit
    def make_pa_cmp_operands(self, slot, words, row_count):
        cmp_stride_low = self.pa_info.cmp_page_stride_byte_low
        cmp_stride_high = self.pa_info.cmp_page_stride_byte_high
        cmp_page = self.pa_info.cmp_page_size
        cmp_recip = self.pa_info.cmp_page_size_reciprocal
        cmp_indices = _pa_input_view(
            slot, self.pa_cmp_index_offset, self.pa_rows * self.pa_cmp_window
        )
        cmp_lengths = _pa_input_view(slot, self.pa_cmp_length_offset, 24)
        cmp_blocks = _pa_input_view(
            slot, self.pa_ori_table_elements, self.pa_cmp_table_elements
        )
        return PaOffsetSideInputs(
            sparse_indices=cmp_indices,
            valid_lengths=cmp_lengths,
            block_table=cmp_blocks,
            byte_offsets=words,
            row_count=row_count,
            index_row_width=self.pa_cmp_window,
            output_row_stride=self.pa_out_cols,
            first_output_column=(self.pa_ori_window + 127) // 128 * 128,
            page_size=cmp_page,
            reciprocal=cmp_recip,
            page_stride_low=cmp_stride_low,
            page_stride_high=cmp_stride_high,
            narrow=self.pa_narrow,
        )

    @jit
    def store_pa_group(self, ready, first, row_count, ori_column, cmp_column):
        dtype = dtypes.uint32 if const_expr(self.pa_narrow) else dtypes.int64
        tab = self.pa_workspace.view(dtype).view(
            self.pa_workspace.shape[0]
            // (1 if self.pa_narrow else 2)
            // (self.pa_ori_aligned_width + self.pa_cmp_aligned_width),
            self.pa_ori_aligned_width + self.pa_cmp_aligned_width,
        )
        source = from_tensor(
            ready, dtype=dtype, layout=make_layout((row_count, self.pa_out_cols))
        )
        first_address = self.fd_address_row(first)
        if (
            self.pa_ori_window == self.pa_ori_index_width
            and self.pa_cmp_window == self.pa_cmp_index_width
        ):
            mem_copy(
                tab[
                    first_address : first_address + row_count,
                    0 : self.pa_ori_aligned_width + self.pa_cmp_aligned_width,
                ],
                source,
            )
        else:
            self._store_pa_group_windows(
                tab, source, first_address, row_count, ori_column, cmp_column
            )

    @jit
    def _store_pa_group_windows(
        self, tab, source, first_address, row_count, ori_column, cmp_column
    ):
        if self.pa_ori_index_width != 0:
            count = min(
                dtypes.int64((self.pa_ori_window + 127) // 128 * 128),
                dtypes.int64(self.pa_ori_aligned_width) - ori_column,
            )
            if count > 0:
                mem_copy(
                    tab[
                        first_address : first_address + row_count,
                        ori_column : ori_column + count,
                    ],
                    source[0:row_count, 0:count],
                )
        if self.pa_cmp_index_width != 0:
            start = (self.pa_ori_window + 127) // 128 * 128
            count = min(
                dtypes.int64((self.pa_cmp_window + 127) // 128 * 128),
                dtypes.int64(self.pa_cmp_aligned_width) - cmp_column,
            )
            if count > 0:
                mem_copy(
                    tab[
                        first_address : first_address + row_count,
                        self.pa_ori_aligned_width
                        + cmp_column : self.pa_ori_aligned_width + cmp_column + count,
                    ],
                    source[0:row_count, start : start + count],
                )

    @jit
    def calc_pa_offsets(self, inputs):
        self.pa_idx_ori, self.pa_idx_cmp = inputs.ori_idx, inputs.cmp_idx
        self.pa_bt_ori, self.pa_bt_cmp = inputs.bt_ori, inputs.bt_cmp
        self.pa_len_ori, self.pa_len_cmp = inputs.len_ori, inputs.len_cmp
        self.pa_used_ori, self.pa_used_cmp = inputs.used_ori, inputs.used_cmp
        self.pa_residual, self.pa_metadata = inputs.residual, inputs.metadata
        self.pa_seqused_q, self.pa_cu_q = inputs.used_q, inputs.cu_q
        self.pa_cu_ori, self.pa_cu_cmp = inputs.cu_ori, inputs.cu_cmp
        self.pa_info, self.pa_workspace = inputs.info, inputs.ori_ws
        total = get_metadata_task_count(
            inputs.metadata, inputs.used_q, inputs.cu_q, inputs.info, self.fd_end
        )
        worker = dtypes.int64(get_subblock_id())
        per, tail = total // 2, total % 2
        start = per * worker + min(worker, tail)
        end = start + per + scalar_select(worker < tail, 1, 0)
        current = start
        # One producer/consumer sequence lets the compiler verify ring events
        # for both full rows and windowed rows with runtime window widths.
        while current < end:
            first, batch, row_count = self.pa_group_context(current, end)
            ori_column, cmp_column = dtypes.int64(0), dtypes.int64(0)
            while (
                ori_column < self.pa_ori_index_width
                or cmp_column < self.pa_cmp_index_width
            ):
                self.pa_load_group(current, current + row_count, ori_column, cmp_column)
                self.pa_compute_store_group(
                    current, current + row_count, ori_column, cmp_column
                )
                ori_column = ori_column + self.pa_ori_window
                cmp_column = cmp_column + self.pa_cmp_window
            current = current + row_count
        vec_sync_intra_arrive(PIPE.MTE3, _PA_SYNC_ID)
        vec_sync_block_wait(PIPE.S, _PA_SYNC_ID, mode=2)

    @jit
    def pa_load_pair(self, workspace, address_row, column, narrow):
        cols = self.pa_ori_aligned_width + self.pa_cmp_aligned_width
        first_offset, second_offset = dtypes.int64(0), dtypes.int64(0)
        if const_expr(narrow):
            tab = workspace.view(dtypes.uint32).view(workspace.shape[0] // cols, cols)
            pairs = tab.view(dtypes.uint64).view(tab.shape[0], cols // 2)
            # Tail clamping is done by the caller. It can make the first column
            # odd, so use the packed load only for aligned consecutive pairs.
            packed = pairs[address_row, column // 2]
            first_offset = dtypes.int64(dtypes.uint32(packed))
            second_offset = dtypes.int64(packed // dtypes.uint64(4294967296))
        else:
            tab = workspace.view(dtypes.int64).view(
                workspace.shape[0] // 2 // cols, cols
            )
            first_offset, second_offset = (
                tab[address_row, column],
                tab[address_row, column + 1],
            )
        return first_offset, second_offset

    @jit
    def copy_in_pa_offsets(
        self,
        kv,
        workspace,
        query,
        half,
        chunk,
        valid_length,
        tile,
        is_cmp: cannbotdsl.Constexpr[bool],
    ):
        views = self.make_pa_copy_views(
            kv, workspace, query, half, chunk, valid_length, tile, is_cmp
        )
        if const_expr(not self.is_ori_dense):
            if views.first + _GATHER_TILE_ROWS <= valid_length:
                self.copy_pa_full_chunk(views)
            else:
                self.copy_pa_partial_chunk(views)
        else:
            self.copy_pa_partial_chunk(views)

    @jit
    def make_pa_copy_views(
        self,
        kv,
        workspace,
        query,
        half,
        chunk,
        valid_length,
        tile,
        is_cmp: cannbotdsl.Constexpr[bool],
    ):
        cols = self.pa_ori_aligned_width + self.pa_cmp_aligned_width
        col_base = self.pa_ori_aligned_width if const_expr(is_cmp) else 0
        row_bytes = _HEAD_DIM * _F16_BYTES
        kv_bytes = kv.view(dtypes.uint8).view(kv.shape[0] * _F16_BYTES)
        dst = (
            self.buffer_storage.kv_in_ub_bufs[chunk]
            .view(dtypes.uint8)
            .view(_GATHER_TILE_ROWS, row_bytes)
        )
        first = (
            tile * _BASE_TILE_SIZE
            + get_subblock_id() * _KV_ROWS_PER_VECTOR
            + half * 32
            + chunk * 16
        )
        address_row = self.fd_address_row(query)
        return PaOffsetCopyViews(
            cols=cols,
            col_base=col_base,
            row_bytes=row_bytes,
            kv_bytes=kv_bytes,
            dst=dst,
            first=first,
            address_row=address_row,
            workspace=workspace,
            valid_length=valid_length,
        )

    @jit
    def load_pa_partial_pair(self, views, column):
        a0, a1 = (dtypes.int64(0), dtypes.int64(0))
        if column + 1 < views.valid_length:
            a0, a1 = self.pa_load_pair(
                views.workspace,
                views.address_row,
                views.col_base + column,
                self.pa_narrow,
            )
        else:
            dtype = dtypes.uint32 if const_expr(self.pa_narrow) else dtypes.int64
            tab = views.workspace.view(dtype).view(
                views.workspace.shape[0] // (1 if self.pa_narrow else 2) // views.cols,
                views.cols,
            )
            a0 = dtypes.int64(tab[views.address_row, views.col_base + column])
            a1 = a0
        return a0, a1

    @jit
    def copy_pa_dma_pair(self, views, pair, a0, a1, has_second):
        lower, higher = (min(a0, a1), max(a0, a1))
        gap = dtypes.uint64(higher - lower - views.row_bytes)
        if gap <= _PA_DMA_STRIDE_MAX and has_second:
            mem_copy(
                tile_slice(views.dst, (2, views.row_bytes), (pair, 0)),
                (
                    views.kv_bytes[lower : lower + views.row_bytes,].view(
                        1, views.row_bytes
                    ),
                    views.kv_bytes[higher : higher + views.row_bytes,].view(
                        1, views.row_bytes
                    ),
                ),
                options=copy_options(l2_cache_ctl=1),
            )
        else:
            mem_copy(
                tile_slice(views.dst, (1, views.row_bytes), (pair * 2, 0)),
                views.kv_bytes[a0 : a0 + views.row_bytes,].view(1, views.row_bytes),
                options=copy_options(l2_cache_ctl=1),
            )
            mem_copy(
                tile_slice(views.dst, (1, views.row_bytes), (pair * 2 + 1, 0)),
                views.kv_bytes[a1 : a1 + views.row_bytes,].view(1, views.row_bytes),
                options=copy_options(l2_cache_ctl=1),
            )

    @jit
    def copy_pa_full_chunk(self, views):
        for group in cannbotdsl.range(
            dtypes.int32(0), dtypes.int32(4), dtypes.int32(1), unroll=1
        ):
            for lane in range_constexpr(2):
                pair = group * 2 + lane
                column = views.first + pair * 2
                a0, a1 = self.pa_load_pair(
                    views.workspace,
                    views.address_row,
                    views.col_base + column,
                    self.pa_narrow,
                )
                self.copy_pa_dma_pair(views, pair, a0, a1, True)

    @jit
    def copy_pa_partial_chunk(self, views):
        for group in cannbotdsl.range(
            dtypes.int32(0), dtypes.int32(4), dtypes.int32(1), unroll=1
        ):
            for lane in range_constexpr(2):
                pair = group * 2 + lane
                column = views.first + pair * 2
                if column < views.valid_length:
                    a0, a1 = self.load_pa_partial_pair(views, column)
                    self.copy_pa_dma_pair(
                        views, pair, a0, a1, column + 1 < views.valid_length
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
    def process_vec1(self, inputs):
        fd_slot = self.fd_slot_for_row(inputs.query_row_idx)
        continuation = scalar_select(
            inputs.query_row_idx == self.fd_first_row and self.fd_start > 0, 1, 0
        )
        valid_segment_kv_rows = scalar_select(
            inputs.valid_kv_length < inputs.kv_len,
            inputs.valid_kv_length,
            inputs.kv_len,
        )
        remaining_kv_rows = (
            valid_segment_kv_rows - inputs.stream_kv_tile_idx * _BASE_TILE_SIZE
        )
        valid_tile_kv_rows = scalar_select(
            remaining_kv_rows > 0,
            scalar_select(
                remaining_kv_rows < _BASE_TILE_SIZE, remaining_kv_rows, _BASE_TILE_SIZE
            ),
            0,
        )
        if valid_tile_kv_rows == _BASE_TILE_SIZE:
            if inputs.kv_tile_idx == 0:
                self.run_softmax_tile(
                    inputs, valid_tile_kv_rows, continuation, True, True
                )
            else:
                self.run_softmax_tile(
                    inputs, valid_tile_kv_rows, continuation, False, True
                )
        elif inputs.kv_tile_idx == 0:
            self.run_softmax_tile(inputs, valid_tile_kv_rows, continuation, True, False)
        else:
            self.run_softmax_tile(
                inputs, valid_tile_kv_rows, continuation, False, False
            )
        self.store_softmax_probabilities(inputs, valid_tile_kv_rows)
        if inputs.kv_tile_idx + 1 == inputs.kv_tile_count:
            self.finish_softmax_query(inputs, fd_slot)

    @jit
    def run_softmax_tile(
        self,
        inputs,
        valid_tile_kv_rows,
        continuation,
        is_first_tile: cannbotdsl.Constexpr[bool],
        is_full_kv_tile: cannbotdsl.Constexpr[bool],
    ):
        self.vector_block.compute_vec1_softmax(
            SoftmaxTileInputs(
                active_query_idx=inputs.active_query_idx,
                kv_tile_idx=inputs.kv_tile_idx,
                scale=inputs.const_info.softmax_scale,
                is_first_tile=is_first_tile,
                is_full_kv_tile=is_full_kv_tile,
                bmm1_res_ub=inputs.bmm1_res_ub,
                vec1_res_ub=inputs.vec1_res_ub,
                valid_tile_kv_rows=valid_tile_kv_rows,
                continuation=continuation,
            )
        )

    @jit
    def store_softmax_probabilities(self, inputs, valid_tile_kv_rows):
        aligned_rows = (valid_tile_kv_rows + 15) // 16 * 16
        if get_subblock_id() == 0:
            source = view_padded_nz_columns(
                inputs.vec1_res_ub,
                aligned_rows,
                self.buffer_storage.lower_head_count,
                self.buffer_storage.subblock_query_head_count + 1,
            )
            target = inputs.bmm2_a_l1.view(
                _TILE_NZ_TILES, self.buffer_storage.aligned_head_count * _NZ_ROW
            )[
                0 : aligned_rows // 16,
                0 : self.buffer_storage.lower_head_count * _NZ_ROW,
            ]
            mem_copy(target, source)
        elif const_expr(self.buffer_storage.upper_head_count > 0):
            source = view_padded_nz_columns(
                inputs.vec1_res_ub,
                aligned_rows,
                self.buffer_storage.upper_head_count,
                self.buffer_storage.subblock_query_head_count + 1,
            )
            target = inputs.bmm2_a_l1.view(
                _TILE_NZ_TILES, self.buffer_storage.aligned_head_count * _NZ_ROW
            )[
                0 : aligned_rows // 16,
                self.buffer_storage.lower_head_count
                * _NZ_ROW : self.buffer_storage.query_head_tile_size * _NZ_ROW,
            ]
            mem_copy(target, source)

    @jit
    def finish_softmax_query(self, inputs, fd_slot):
        if fd_slot >= 0:
            self.vector_block.finalize_vec1_softmax_state(
                inputs.active_query_idx,
                inputs.const_info.softmax_scale,
                inputs.const_info.return_softmax_lse,
                True,
            )
            h0 = get_subblock_id() * self.buffer_storage.subblock_query_head_count
            self.vector_block.stage_partial_ms(
                fd_slot,
                inputs.active_query_idx,
                h0,
                inputs.valid_head_count,
                self.fd_workspace,
                inputs.const_info.num_heads_q,
                inputs.const_info.cube_core_count,
            )
        else:
            self.vector_block.finalize_vec1_softmax_state(
                inputs.active_query_idx,
                inputs.const_info.softmax_scale,
                inputs.const_info.return_softmax_lse,
                False,
            )
        if fd_slot < 0:
            if inputs.const_info.return_softmax_lse:
                mem_copy(
                    inputs.softmax_lse_gm[
                        inputs.query_row_idx * inputs.const_info.num_heads_q
                        + get_subblock_id()
                        * self.buffer_storage.subblock_query_head_count : inputs.query_row_idx
                        * inputs.const_info.num_heads_q
                        + get_subblock_id()
                        * self.buffer_storage.subblock_query_head_count
                        + inputs.valid_head_count,
                    ],
                    self.buffer_storage.softmax_max_ub[
                        inputs.active_query_idx
                        % 2
                        * _FP32_VECTOR_LENGTH : inputs.active_query_idx
                        % 2
                        * _FP32_VECTOR_LENGTH
                        + inputs.valid_head_count,
                    ],
                )

    @jit
    def compute_vec2_output(
        self, active_query_idx, kv_tile_idx, first, last, acc, pv, out, fd_slot
    ):
        if fd_slot >= 0:
            self.vector_block.compute_vec2_attention_out(
                AttentionTileInputs(
                    active_query_idx=active_query_idx,
                    kv_tile_idx=kv_tile_idx,
                    is_first_tile=first,
                    is_last_tile=last,
                    attention_acc_ub=acc,
                    bmm2_res_ub=pv,
                    attention_out_ub=out,
                    partial=True,
                )
            )
        else:
            self.vector_block.compute_vec2_attention_out(
                AttentionTileInputs(
                    active_query_idx=active_query_idx,
                    kv_tile_idx=kv_tile_idx,
                    is_first_tile=first,
                    is_last_tile=last,
                    attention_acc_ub=acc,
                    bmm2_res_ub=pv,
                    attention_out_ub=out,
                    partial=False,
                )
            )

    @jit
    def process_vec2(self, inputs):
        fd_slot = self.fd_slot_for_row(inputs.query_row_idx)
        is_last_tile = inputs.kv_tile_idx + 1 == inputs.kv_tile_count
        self.update_attention_tile(inputs, fd_slot, is_last_tile)
        self.store_attention_tile(inputs, fd_slot, is_last_tile)

    @jit
    def update_attention_tile(self, inputs, fd_slot, is_last_tile):
        if inputs.kv_tile_idx == 0:
            with vf(mode="simd"):
                first_element, _ = rr.update_mask(1, elem_bits=_F32_BITS)
                value = rr.vload(inputs.attention_acc_ub, 0)
                rr.vstore(inputs.attention_acc_ub, 0, value, first_element)
        if inputs.kv_tile_idx == 0:
            if is_last_tile:
                self.compute_vec2_output(
                    inputs.active_query_idx,
                    inputs.kv_tile_idx,
                    True,
                    True,
                    inputs.attention_acc_ub,
                    inputs.bmm2_res_ub,
                    inputs.attention_out_ub,
                    fd_slot,
                )
        elif is_last_tile:
            self.compute_vec2_output(
                inputs.active_query_idx,
                inputs.kv_tile_idx,
                False,
                True,
                inputs.attention_acc_ub,
                inputs.bmm2_res_ub,
                inputs.attention_out_ub,
                fd_slot,
            )
        else:
            self.compute_vec2_output(
                inputs.active_query_idx,
                inputs.kv_tile_idx,
                False,
                False,
                inputs.attention_acc_ub,
                inputs.bmm2_res_ub,
                inputs.attention_out_ub,
                fd_slot,
            )

    @jit
    def store_attention_tile(self, inputs, fd_slot, is_last_tile):
        if is_last_tile and fd_slot >= 0:
            h0 = get_subblock_id() * self.buffer_storage.subblock_query_head_count
            self.vector_block.stage_partial_o(
                fd_slot,
                h0,
                inputs.valid_head_count,
                inputs.d_half_idx,
                inputs.attention_acc_ub,
                self.fd_workspace,
                inputs.const_info.num_heads_q,
            )
        if fd_slot < 0:
            if is_last_tile:
                if inputs.valid_head_count > 0:
                    mem_copy(
                        inputs.attention_out_gm[
                            dtypes.int64(inputs.query_row_idx)
                            * inputs.const_info.num_heads_q
                            * _HEAD_DIM :,
                        ].view(inputs.const_info.num_heads_q, _HEAD_DIM)[
                            get_subblock_id()
                            * self.buffer_storage.subblock_query_head_count : get_subblock_id()
                            * self.buffer_storage.subblock_query_head_count
                            + inputs.valid_head_count,
                            inputs.d_half_idx * _RESULT_HALF_COLS : (
                                inputs.d_half_idx + 1
                            )
                            * _RESULT_HALF_COLS,
                        ],
                        inputs.attention_out_ub[
                            0 : inputs.valid_head_count, 0:_RESULT_HALF_COLS
                        ],
                        options=copy_options(l2_cache_ctl=_KV_COPY_L2_CACHE_CONTROL),
                    )

    @jit
    def process_vector_step(self, inputs):
        is_cmp, stream_kv_tile_idx, valid_len = self.publish_vector_tick(inputs)
        buffers = self.acquire_vector_step_buffers()
        self.prefetch_vector_indices(inputs, is_cmp, stream_kv_tile_idx, valid_len)
        vec0 = self.load_delayed_gather_task()
        vec1 = self.load_delayed_softmax_task()
        vec2 = self.load_delayed_update_task()
        self.run_delayed_gather(inputs, vec0, 0)
        self.run_delayed_softmax(inputs, buffers, vec1)
        self.run_delayed_gather(inputs, vec0, 1)
        self.run_delayed_update(inputs, buffers, vec2)
        return self.advance_vector_tick(inputs, vec0)

    @jit
    def store_vector_coordinates(
        self, inputs, run_info_delay_slot, valid_len, stream_kv_tile_idx
    ):
        self.run_info_delay_active_query_idx[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(inputs.active_query_idx)
        )
        self.run_info_delay_query_row_idx[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(inputs.query_row_idx)
        )
        self.run_info_delay_kv_tile_idx[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(inputs.kv_tile_idx)
        )
        self.run_info_delay_valid_kv_length[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(valid_len)
        )
        self.run_info_delay_kv_tile_count[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(inputs.kv_tile_count)
        )
        self.run_info_delay_prior_query_tile_count[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(inputs.prior_query_tile_count)
        )
        self.run_info_delay_stream_kv_tile_idx[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(stream_kv_tile_idx)
        )

    @jit
    def store_vector_addresses(self, inputs, run_info_delay_slot, is_cmp):
        self.run_info_delay_batch_idx[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(inputs.batch_idx)
        )
        self.run_info_delay_ori_kv_base_row[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(inputs.ori_kv_base_row)
        )
        self.run_info_delay_cmp_kv_base_row[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(inputs.cmp_kv_base_row)
        )
        self.run_info_delay_ori_kv_length[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(inputs.ori_kv_length)
        )
        self.run_info_delay_cmp_kv_length[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(inputs.cmp_kv_length)
        )
        self.run_info_delay_ori_kv_start_row[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(inputs.ori_kv_start_row)
        )
        self.run_info_delay_is_cmp[run_info_delay_slot] = dtypes.int64(
            dtypes.int64(is_cmp)
        )

    @jit
    def publish_vector_tick(self, inputs):
        logical_tile_idx = inputs.kv_tile_idx + scalar_select(
            inputs.query_row_idx == self.fd_first_row, self.fd_start, 0
        )
        is_cmp = logical_tile_idx >= inputs.ori_tile_count
        stream_kv_tile_idx = scalar_select(
            is_cmp, logical_tile_idx - inputs.ori_tile_count, logical_tile_idx
        )
        valid_len = scalar_select(
            is_cmp, inputs.cmp_valid_kv_length, inputs.ori_valid_kv_length
        )
        run_info_delay_slot = (
            dtypes.uint64(self.run_info_delay_clock[0]) % _PIPELINE_SLOTS
        )
        self.store_vector_coordinates(
            inputs, run_info_delay_slot, valid_len, stream_kv_tile_idx
        )
        self.store_vector_addresses(inputs, run_info_delay_slot, is_cmp)
        return is_cmp, stream_kv_tile_idx, valid_len

    @jit
    def acquire_vector_step_buffers(self):
        bmm1_res_ub_read = self.buffer_storage.get_next_bmm1_res_ub(False)
        vec1_res_ub = self.buffer_storage.vec1_res_ub
        bmm2_a_l1_write = self.buffer_storage.cross_core_rings[
            "bmm2_a_l1_ring"
        ].next_write()
        (
            attention_acc_lower_d_ub,
            bmm2_res_lower_d_ub,
            attention_acc_upper_d_ub,
            bmm2_res_upper_d_ub,
        ) = self.buffer_storage.get_next_bmm2_res_ub_buffers(False)
        attention_out_lower_d_ub = from_tensor(
            bmm2_res_lower_d_ub,
            dtype=self.buffer_storage.dtype,
            layout=make_layout(
                (self.buffer_storage.subblock_query_head_count, _RESULT_HALF_COLS),
                stride=(_RESULT_HALF_COLS * _F32_BYTES // _F16_BYTES, 1),
            ),
        )
        attention_out_upper_d_ub = from_tensor(
            bmm2_res_upper_d_ub,
            dtype=self.buffer_storage.dtype,
            layout=make_layout(
                (self.buffer_storage.subblock_query_head_count, _RESULT_HALF_COLS),
                stride=(_RESULT_HALF_COLS * _F32_BYTES // _F16_BYTES, 1),
            ),
        )
        return VectorStepBuffers(
            bmm1_res_ub_read=bmm1_res_ub_read,
            vec1_res_ub=vec1_res_ub,
            bmm2_a_l1_write=bmm2_a_l1_write,
            attention_acc_lower_d_ub=attention_acc_lower_d_ub,
            bmm2_res_lower_d_ub=bmm2_res_lower_d_ub,
            attention_acc_upper_d_ub=attention_acc_upper_d_ub,
            bmm2_res_upper_d_ub=bmm2_res_upper_d_ub,
            attention_out_lower_d_ub=attention_out_lower_d_ub,
            attention_out_upper_d_ub=attention_out_upper_d_ub,
        )

    @jit
    def prefetch_vector_indices(self, inputs, is_cmp, stream_kv_tile_idx, valid_len):
        if inputs.kv_tile_idx >= 0:
            if const_expr(self.kv_mode == _KV_MODE_LINEAR):
                indices_write = self.buffer_storage.sparse_indices_ub_ring.next_write()
                if is_cmp:
                    self.vec0_block.copy_in_sparse_indices(
                        inputs.cmp_sparse_indices_gm,
                        inputs.query_row_idx,
                        stream_kv_tile_idx,
                        valid_len,
                        inputs.const_info.cmp_sparse_index_width,
                        inputs.prior_query_tile_count,
                        inputs.kv_tile_idx,
                        indices_write,
                    )
                elif const_expr(not self.is_ori_dense):
                    self.vec0_block.copy_in_sparse_indices(
                        inputs.ori_sparse_indices_gm,
                        inputs.query_row_idx,
                        stream_kv_tile_idx,
                        valid_len,
                        inputs.const_info.ori_sparse_index_width,
                        inputs.prior_query_tile_count,
                        inputs.kv_tile_idx,
                        indices_write,
                    )

    @jit
    def delayed_vector_slot(self, delay: cannbotdsl.Constexpr[int]):
        return (
            dtypes.uint64(self.run_info_delay_clock[0] + _PIPELINE_SLOTS - delay)
            % _PIPELINE_SLOTS
        )

    @jit
    def load_delayed_gather_task(self):
        slot = self.delayed_vector_slot(_VEC0_PIPELINE_DELAY)
        return DelayedGatherTask(
            query_row_idx=self.run_info_delay_query_row_idx[slot],
            kv_tile_idx=self.run_info_delay_kv_tile_idx[slot],
            valid_kv_length=self.run_info_delay_valid_kv_length[slot],
            prior_query_tile_count=self.run_info_delay_prior_query_tile_count[slot],
            stream_kv_tile_idx=self.run_info_delay_stream_kv_tile_idx[slot],
            batch_idx=self.run_info_delay_batch_idx[slot],
            ori_kv_base_row=self.run_info_delay_ori_kv_base_row[slot],
            cmp_kv_base_row=self.run_info_delay_cmp_kv_base_row[slot],
            ori_kv_length=self.run_info_delay_ori_kv_length[slot],
            cmp_kv_length=self.run_info_delay_cmp_kv_length[slot],
            ori_kv_start_row=self.run_info_delay_ori_kv_start_row[slot],
            is_cmp=self.run_info_delay_is_cmp[slot],
        )

    @jit
    def load_delayed_softmax_task(self):
        slot = self.delayed_vector_slot(_VEC1_PIPELINE_DELAY)
        return DelayedSoftmaxTask(
            active_query_idx=self.run_info_delay_active_query_idx[slot],
            query_row_idx=self.run_info_delay_query_row_idx[slot],
            kv_tile_idx=self.run_info_delay_kv_tile_idx[slot],
            valid_kv_length=self.run_info_delay_valid_kv_length[slot],
            kv_tile_count=self.run_info_delay_kv_tile_count[slot],
            stream_kv_tile_idx=self.run_info_delay_stream_kv_tile_idx[slot],
            ori_kv_length=self.run_info_delay_ori_kv_length[slot],
            cmp_kv_length=self.run_info_delay_cmp_kv_length[slot],
            is_cmp=self.run_info_delay_is_cmp[slot],
        )

    @jit
    def load_delayed_update_task(self):
        slot = self.delayed_vector_slot(_VEC2_PIPELINE_DELAY)
        return DelayedUpdateTask(
            active_query_idx=self.run_info_delay_active_query_idx[slot],
            query_row_idx=self.run_info_delay_query_row_idx[slot],
            kv_tile_idx=self.run_info_delay_kv_tile_idx[slot],
            kv_tile_count=self.run_info_delay_kv_tile_count[slot],
        )

    @jit
    def make_cmp_gather_stage(self, inputs, task, half: cannbotdsl.Constexpr[int]):
        return Vec0StageInputs(
            kv_gm=inputs.cmp_kv_gm,
            sparse_indices_gm=inputs.cmp_sparse_indices_gm,
            block_table_gm=inputs.cmp_block_table_gm,
            kv_byte_offsets_gm=inputs.cmp_kv_byte_offsets_gm,
            query_row_idx=task.query_row_idx,
            batch_idx=task.batch_idx,
            kv_base_row=task.cmp_kv_base_row,
            global_tile=task.prior_query_tile_count + task.kv_tile_idx,
            kv_half_idx=half,
            kv_len=task.cmp_kv_length,
            valid_kv_length=task.valid_kv_length,
            stream_kv_tile_idx=task.stream_kv_tile_idx,
            kv_lower_rows_l1_write=inputs.kv_lower_rows_l1_write,
            kv_upper_rows_l1_write=inputs.kv_upper_rows_l1_write,
            ori_kv_start_row=dtypes.int64(0),
            is_dense=dtypes.int64(0),
            sparse_index_stride=inputs.const_info.cmp_sparse_index_width,
            page_size=inputs.const_info.cmp_page_size,
            page_stride_rows=inputs.const_info.cmp_page_stride_rows,
            block_table_width=inputs.const_info.cmp_block_table_width,
            indices_read=inputs.indices_read,
            page_stride_elements=inputs.const_info.cmp_page_stride_elems,
            pa_is_cmp=True,
        )

    @jit
    def make_ori_gather_stage(self, inputs, task, half: cannbotdsl.Constexpr[int]):
        return Vec0StageInputs(
            kv_gm=inputs.ori_kv_gm,
            sparse_indices_gm=inputs.ori_sparse_indices_gm,
            block_table_gm=inputs.ori_block_table_gm,
            kv_byte_offsets_gm=inputs.ori_kv_byte_offsets_gm,
            query_row_idx=task.query_row_idx,
            batch_idx=task.batch_idx,
            kv_base_row=task.ori_kv_base_row,
            global_tile=task.prior_query_tile_count + task.kv_tile_idx,
            kv_half_idx=half,
            kv_len=task.ori_kv_length,
            valid_kv_length=task.valid_kv_length,
            stream_kv_tile_idx=task.stream_kv_tile_idx,
            kv_lower_rows_l1_write=inputs.kv_lower_rows_l1_write,
            kv_upper_rows_l1_write=inputs.kv_upper_rows_l1_write,
            ori_kv_start_row=task.ori_kv_start_row,
            is_dense=inputs.const_info.is_ori_dense,
            sparse_index_stride=inputs.const_info.ori_sparse_index_width,
            page_size=inputs.const_info.ori_page_size,
            page_stride_rows=inputs.const_info.ori_page_stride_rows,
            block_table_width=inputs.const_info.ori_block_table_width,
            indices_read=inputs.indices_read,
            page_stride_elements=inputs.const_info.ori_page_stride_elems,
        )

    @jit
    def run_delayed_gather(self, inputs, task, half: cannbotdsl.Constexpr[int]):
        if inputs.pipeline_tick >= _VEC0_PIPELINE_DELAY and task.kv_tile_idx >= 0:
            if task.is_cmp:
                self.process_vec0(self.make_cmp_gather_stage(inputs, task, half))
            else:
                self.process_vec0(self.make_ori_gather_stage(inputs, task, half))

    @jit
    def run_delayed_softmax(self, inputs, buffers, task):
        softmax_kv_len = scalar_select(
            task.is_cmp, task.cmp_kv_length, task.ori_kv_length
        )
        if inputs.pipeline_tick >= _VEC1_PIPELINE_DELAY and task.kv_tile_idx >= 0:
            self.process_vec1(
                Vec1StageInputs(
                    softmax_lse_gm=inputs.softmax_lse_gm,
                    const_info=inputs.const_info,
                    active_query_idx=task.active_query_idx,
                    query_row_idx=task.query_row_idx,
                    kv_tile_idx=task.kv_tile_idx,
                    stream_kv_tile_idx=task.stream_kv_tile_idx,
                    kv_len=softmax_kv_len,
                    kv_tile_count=task.kv_tile_count,
                    valid_head_count=inputs.valid_head_count,
                    bmm1_res_ub=buffers.bmm1_res_ub_read,
                    vec1_res_ub=buffers.vec1_res_ub,
                    bmm2_a_l1=buffers.bmm2_a_l1_write,
                    valid_kv_length=task.valid_kv_length,
                )
            )

    @jit
    def run_delayed_update(self, inputs, buffers, task):
        if inputs.pipeline_tick >= _VEC2_PIPELINE_DELAY and task.kv_tile_idx >= 0:
            self.process_vec2(
                Vec2StageInputs(
                    attention_out_gm=inputs.attention_out_gm,
                    const_info=inputs.const_info,
                    active_query_idx=task.active_query_idx,
                    query_row_idx=task.query_row_idx,
                    kv_tile_idx=task.kv_tile_idx,
                    d_half_idx=0,
                    kv_tile_count=task.kv_tile_count,
                    valid_head_count=inputs.valid_head_count,
                    attention_acc_ub=buffers.attention_acc_lower_d_ub,
                    bmm2_res_ub=buffers.bmm2_res_lower_d_ub,
                    attention_out_ub=buffers.attention_out_lower_d_ub,
                )
            )
            self.process_vec2(
                Vec2StageInputs(
                    attention_out_gm=inputs.attention_out_gm,
                    const_info=inputs.const_info,
                    active_query_idx=task.active_query_idx,
                    query_row_idx=task.query_row_idx,
                    kv_tile_idx=task.kv_tile_idx,
                    d_half_idx=1,
                    kv_tile_count=task.kv_tile_count,
                    valid_head_count=inputs.valid_head_count,
                    attention_acc_ub=buffers.attention_acc_upper_d_ub,
                    bmm2_res_ub=buffers.bmm2_res_upper_d_ub,
                    attention_out_ub=buffers.attention_out_upper_d_ub,
                )
            )

    @jit
    def advance_vector_tick(self, inputs, task):
        kv_lower_rows_l1_write = inputs.kv_lower_rows_l1_write
        kv_upper_rows_l1_write = inputs.kv_upper_rows_l1_write
        indices_read = inputs.indices_read
        if inputs.pipeline_tick >= _VEC0_PIPELINE_DELAY and task.kv_tile_idx >= 0:
            kv_lower_rows_l1_write = self.buffer_storage.kv_l1_rings[0].next_write()
            kv_upper_rows_l1_write = self.buffer_storage.kv_l1_rings[1].next_write()
            if const_expr(self.kv_mode == _KV_MODE_LINEAR):
                indices_read = self.buffer_storage.sparse_indices_ub_ring.next_read()
        self.run_info_delay_clock[0] = self.run_info_delay_clock[0] + 1
        return (kv_lower_rows_l1_write, kv_upper_rows_l1_write, indices_read)

    @jit
    def process_vec0(self, inputs):
        for chunk in range_constexpr(_GATHER_CHUNKS):
            if const_expr(self.kv_mode == _KV_MODE_PA and (not self.pa_scalar)):
                self.gather_pa_vector_chunk(inputs, chunk)
            elif const_expr(self.kv_mode == _KV_MODE_PA and self.pa_scalar):
                self.gather_pa_scalar_chunk(inputs, chunk)
            else:
                self.gather_linear_chunk(inputs, chunk)
        self.convert_and_store_gather_tile(inputs)

    @jit
    def gather_pa_dense_chunk(self, inputs, chunk):
        self.vec0_block.copy_in_pa_scalar_dense_kv(
            PaScalarDenseInputs(
                kv_gm=inputs.kv_gm,
                block_table_gm=inputs.block_table_gm,
                batch_idx=inputs.batch_idx,
                kv_half_idx=inputs.kv_half_idx,
                chunk=chunk,
                valid_kv_length=inputs.valid_kv_length,
                stream_kv_tile_idx=inputs.stream_kv_tile_idx,
                ori_kv_start_row=inputs.ori_kv_start_row,
                page_size=inputs.page_size,
                page_stride_elements=inputs.page_stride_elements,
                block_table_width=inputs.block_table_width,
            )
        )

    @jit
    def gather_pa_sparse_chunk(self, inputs, chunk):
        self.vec0_block.copy_in_pa_scalar_sparse_kv(
            PaScalarSparseInputs(
                kv_gm=inputs.kv_gm,
                sparse_indices_gm=inputs.sparse_indices_gm,
                block_table_gm=inputs.block_table_gm,
                query_row_idx=inputs.query_row_idx,
                batch_idx=inputs.batch_idx,
                kv_half_idx=inputs.kv_half_idx,
                chunk=chunk,
                valid_kv_length=inputs.valid_kv_length,
                stream_kv_tile_idx=inputs.stream_kv_tile_idx,
                sparse_index_stride=inputs.sparse_index_stride,
                page_size=inputs.page_size,
                page_stride_elements=inputs.page_stride_elements,
                block_table_width=inputs.block_table_width,
            )
        )

    @jit
    def gather_linear_sparse_chunk(self, inputs, chunk):
        self.vec0_block.copy_in_sparse_kv(
            inputs.kv_gm,
            inputs.kv_base_row,
            inputs.global_tile,
            inputs.kv_half_idx,
            inputs.kv_len,
            chunk,
            inputs.valid_kv_length,
            inputs.stream_kv_tile_idx,
            inputs.indices_read,
        )

    @jit
    def gather_pa_vector_chunk(self, inputs, chunk):
        if const_expr(self.is_ori_dense and (not inputs.pa_is_cmp)):
            self.gather_pa_dense_chunk(inputs, chunk)
        else:
            self.copy_in_pa_offsets(
                inputs.kv_gm,
                inputs.kv_byte_offsets_gm,
                inputs.query_row_idx,
                inputs.kv_half_idx,
                chunk,
                inputs.valid_kv_length,
                inputs.stream_kv_tile_idx,
                inputs.pa_is_cmp,
            )

    @jit
    def gather_pa_scalar_chunk(self, inputs, chunk):
        if const_expr(self.is_ori_dense):
            if inputs.is_dense != 0:
                self.gather_pa_dense_chunk(inputs, chunk)
            else:
                self.gather_pa_sparse_chunk(inputs, chunk)
        else:
            self.gather_pa_sparse_chunk(inputs, chunk)

    @jit
    def gather_linear_chunk(self, inputs, chunk):
        if const_expr(self.is_ori_dense):
            if inputs.is_dense != 0:
                self.vec0_block.copy_in_dense_kv(
                    inputs.kv_gm,
                    inputs.kv_base_row,
                    inputs.kv_half_idx,
                    inputs.kv_len,
                    chunk,
                    inputs.valid_kv_length,
                    inputs.stream_kv_tile_idx,
                    inputs.ori_kv_start_row,
                )
            else:
                self.gather_linear_sparse_chunk(inputs, chunk)
        else:
            self.gather_linear_sparse_chunk(inputs, chunk)

    @jit
    def convert_and_store_gather_tile(self, inputs):
        is_full_vec0_tile = (
            inputs.valid_kv_length - inputs.stream_kv_tile_idx * _BASE_TILE_SIZE
            >= _BASE_TILE_SIZE
        )
        for chunk in range_constexpr(_GATHER_CHUNKS):
            if is_full_vec0_tile:
                self.vec0_block.convert_kv_nd_to_nz_full(chunk)
            else:
                fragment_rows = (
                    inputs.valid_kv_length
                    - inputs.stream_kv_tile_idx * 128
                    - get_subblock_id() * 64
                    - inputs.kv_half_idx * 32
                    - chunk * 16
                )
                fragment_rows = scalar_select(
                    fragment_rows > 0,
                    scalar_select(fragment_rows < 16, fragment_rows, 16),
                    0,
                )
                self.vec0_block.convert_kv_nd_to_nz_tail(chunk, fragment_rows)
            source = view_padded_nz_columns(
                self.buffer_storage.kv_out_ub_bufs[chunk],
                _HEAD_DIM,
                16,
                _NZ_PADDED_ROWS,
            )
            row_tile = inputs.kv_half_idx * _GATHER_CHUNKS + chunk
            if get_subblock_id() == 0:
                target = tile_slice(
                    inputs.kv_lower_rows_l1_write.view(32, 1024),
                    (32, 256),
                    (0, row_tile),
                )
                mem_copy(target, source)
            else:
                target = tile_slice(
                    inputs.kv_upper_rows_l1_write.view(32, 1024),
                    (32, 256),
                    (0, row_tile),
                )
                mem_copy(target, source)

    @jit
    def make_vector_loop_state(self):
        return VectorLoopState(
            active_query_idx=dtypes.int64(0),
            metadata_task_idx=dtypes.int64(0),
            query_row_idx=dtypes.int64(0),
            prior_query_tile_count=dtypes.int64(0),
            pipeline_tick=dtypes.int64(0),
            active_query_count=dtypes.int64(0),
        )

    @jit
    def process_vector(self, inputs):
        head_start, valid_head_count = self.initialize_vector_inputs(inputs)
        self.initialize_vector_history()
        state = self.make_vector_loop_state()
        metadata_task_count = get_metadata_task_count(
            inputs.metadata_gm,
            inputs.seqused_q_gm,
            inputs.cu_seqlens_q,
            inputs.const_info,
            self.fd_end,
        )
        indices_read = self.buffer_storage.sparse_indices_ub_ring.next_read()
        kv_lower_rows_l1_write = self.buffer_storage.kv_l1_rings[0].next_write()
        kv_upper_rows_l1_write = self.buffer_storage.kv_l1_rings[1].next_write()
        for _ in range(metadata_task_count + 1):
            query = self.make_vector_query_state()
            query.is_draining = dtypes.int64(
                state.metadata_task_idx >= metadata_task_count
            )
            query.steps = scalar_select(
                state.active_query_count > 0,
                dtypes.int64(_PIPELINE_SLOTS),
                dtypes.int64(0),
            )
            if not query.is_draining:
                self.load_vector_query(inputs, state, query)
                self.prepare_vector_segment(
                    inputs,
                    state,
                    query,
                    head_start,
                    valid_head_count,
                    metadata_task_count,
                )
            kv_lower_rows_l1_write, kv_upper_rows_l1_write, indices_read = (
                self.run_vector_query_tiles(
                    inputs,
                    state,
                    query,
                    valid_head_count,
                    kv_lower_rows_l1_write,
                    kv_upper_rows_l1_write,
                    indices_read,
                )
            )
            self.advance_vector_query(state, query)

    @jit
    def initialize_vector_history(self):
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

    @jit
    def initialize_vector_inputs(self, inputs):
        calc_ori_sparse_capacity(inputs.const_info)
        head_start = get_subblock_id() * self.buffer_storage.subblock_query_head_count
        valid_head_count = scalar_select(
            inputs.const_info.num_heads_q > head_start,
            scalar_select(
                inputs.const_info.num_heads_q - head_start
                < self.buffer_storage.subblock_query_head_count,
                inputs.const_info.num_heads_q - head_start,
                self.buffer_storage.subblock_query_head_count,
            ),
            0,
        )
        if inputs.const_info.has_sink:
            if valid_head_count > 0:
                mem_copy(
                    self.buffer_storage.sinks_ub[0:valid_head_count,],
                    inputs.sinks_gm[head_start : head_start + valid_head_count,],
                )
        else:
            self.vector_block.init_no_sink_buffer()
        self.vector_block.init_empty_output_buffers(
            inputs.const_info.return_softmax_lse
        )
        self.vec0_block.init_vec0_buffers()
        return head_start, valid_head_count

    @jit
    def vector_sequence_inputs(self, inputs):
        return SparseSequenceInputs(
            ori_topk_length_gm=inputs.ori_topk_length_gm,
            cmp_topk_length_gm=inputs.cmp_topk_length_gm,
            seqused_ori_kv_gm=inputs.seqused_ori_kv_gm,
            seqused_cmp_kv_gm=inputs.seqused_cmp_kv_gm,
            cmp_residual_kv_gm=inputs.cmp_residual_kv_gm,
            cu_seqlens_ori_kv=inputs.cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv=inputs.cu_seqlens_cmp_kv,
            const_info=inputs.const_info,
        )

    @jit
    def load_vector_query(self, inputs, state, query):
        (
            state.query_row_idx,
            query.batch_idx,
            query_seq_idx,
            valid_query_count,
            _context_found,
        ) = get_metadata_task_context(
            inputs.metadata_gm,
            inputs.seqused_q_gm,
            inputs.cu_seqlens_q,
            inputs.const_info,
            state.metadata_task_idx,
            self.fd_end,
        )
        if _context_found != 0 and query_seq_idx < valid_query_count:
            _kv_lengths_result = calc_sparse_query_kv_lengths(
                self.vector_sequence_inputs(inputs),
                state.query_row_idx,
                query.batch_idx,
                query_seq_idx,
                valid_query_count,
            )
            query.ori_kv_base_row = _kv_lengths_result.ori_kv_base_row
            query.cmp_kv_base_row = _kv_lengths_result.cmp_kv_base_row
            query.ori_kv_length = _kv_lengths_result.ori_kv_length
            query.cmp_kv_length = _kv_lengths_result.cmp_kv_length
            query.ori_kv_start_row = _kv_lengths_result.ori_kv_start_row
            query.ori_valid_kv_length = _kv_lengths_result.ori_valid_kv_length
            query.cmp_valid_kv_length = _kv_lengths_result.cmp_valid_kv_length
            query.ori_tile_count = _kv_lengths_result.ori_tiles
            query.kv_tile_count = _kv_lengths_result.kv_tile_count

    @jit
    def prepare_vector_segment(
        self, inputs, state, query, head_start, valid_head_count, metadata_task_count
    ):
        query.is_empty_query = scalar_select(
            query.ori_valid_kv_length == 0,
            scalar_select(
                query.cmp_valid_kv_length == 0, dtypes.int64(1), dtypes.int64(0)
            ),
            dtypes.int64(0),
        )
        if query.ori_valid_kv_length == 0 and query.cmp_valid_kv_length == 0:
            self.vector_block.copy_out_empty_query(
                inputs.attention_out_gm,
                inputs.softmax_lse_gm,
                inputs.const_info,
                state.query_row_idx,
                head_start,
                valid_head_count,
            )
        segment_begin = scalar_select(state.metadata_task_idx == 0, self.fd_start, 0)
        segment_end = query.kv_tile_count
        if state.metadata_task_idx + 1 == metadata_task_count and self.fd_end > 0:
            segment_end = min(segment_end, self.fd_end)
        query.kv_tile_count = max(dtypes.int64(0), segment_end - segment_begin)
        query.steps = query.kv_tile_count

    @jit
    def make_vector_tick_inputs(
        self,
        inputs,
        state,
        query,
        kv_tile_idx,
        valid_head_count,
        kv_lower_rows_l1_write,
        kv_upper_rows_l1_write,
        indices_read,
    ):
        return VectorStepInputs(
            ori_kv_gm=inputs.ori_kv_gm,
            cmp_kv_gm=inputs.cmp_kv_gm,
            ori_sparse_indices_gm=inputs.ori_sparse_indices_gm,
            cmp_sparse_indices_gm=inputs.cmp_sparse_indices_gm,
            ori_block_table_gm=inputs.ori_block_table_gm,
            cmp_block_table_gm=inputs.cmp_block_table_gm,
            ori_kv_byte_offsets_gm=inputs.ori_kv_byte_offsets_gm,
            cmp_kv_byte_offsets_gm=inputs.cmp_kv_byte_offsets_gm,
            attention_out_gm=inputs.attention_out_gm,
            softmax_lse_gm=inputs.softmax_lse_gm,
            const_info=inputs.const_info,
            pipeline_tick=state.pipeline_tick,
            active_query_idx=state.active_query_idx,
            query_row_idx=state.query_row_idx,
            kv_tile_idx=kv_tile_idx,
            ori_valid_kv_length=query.ori_valid_kv_length,
            cmp_valid_kv_length=query.cmp_valid_kv_length,
            ori_tile_count=query.ori_tile_count,
            kv_tile_count=query.kv_tile_count,
            prior_query_tile_count=state.prior_query_tile_count,
            batch_idx=query.batch_idx,
            ori_kv_base_row=query.ori_kv_base_row,
            cmp_kv_base_row=query.cmp_kv_base_row,
            ori_kv_length=query.ori_kv_length,
            cmp_kv_length=query.cmp_kv_length,
            ori_kv_start_row=query.ori_kv_start_row,
            valid_head_count=valid_head_count,
            kv_lower_rows_l1_write=kv_lower_rows_l1_write,
            kv_upper_rows_l1_write=kv_upper_rows_l1_write,
            indices_read=indices_read,
        )

    @jit
    def run_vector_query_tiles(
        self,
        inputs,
        state,
        query,
        valid_head_count,
        kv_lower_rows_l1_write,
        kv_upper_rows_l1_write,
        indices_read,
    ):
        for step in range(query.steps):
            kv_tile_idx = scalar_select(query.is_draining, -1, step)
            kv_lower_rows_l1_write, kv_upper_rows_l1_write, indices_read = (
                self.process_vector_step(
                    self.make_vector_tick_inputs(
                        inputs,
                        state,
                        query,
                        kv_tile_idx,
                        valid_head_count,
                        kv_lower_rows_l1_write,
                        kv_upper_rows_l1_write,
                        indices_read,
                    )
                )
            )
            state.pipeline_tick = state.pipeline_tick + 1
        return kv_lower_rows_l1_write, kv_upper_rows_l1_write, indices_read

    @jit
    def advance_vector_query(self, state, query):
        if not query.is_draining:
            state.prior_query_tile_count = (
                state.prior_query_tile_count + query.kv_tile_count
            )
            active_query_id = scalar_select(
                query.is_empty_query == 0, dtypes.int64(1), dtypes.int64(0)
            )
            state.active_query_idx = state.active_query_idx + active_query_id
            state.active_query_count = state.active_query_count + active_query_id
        state.metadata_task_idx = state.metadata_task_idx + 1

    @jit
    def make_vector_query_state(self):
        query = VectorQueryState(
            ori_valid_kv_length=dtypes.int64(0),
            cmp_valid_kv_length=dtypes.int64(0),
            ori_tile_count=dtypes.int64(0),
            kv_tile_count=dtypes.int64(0),
            batch_idx=dtypes.int64(0),
            ori_kv_base_row=dtypes.int64(0),
            cmp_kv_base_row=dtypes.int64(0),
            ori_kv_length=dtypes.int64(0),
            cmp_kv_length=dtypes.int64(0),
            ori_kv_start_row=dtypes.int64(0),
            steps=dtypes.int64(0),
            is_empty_query=dtypes.int64(0),
            is_draining=dtypes.int64(0),
        )
        return query

    @jit
    def process_bmm1(
        self,
        active_query_idx,
        kv_lower_rows_l1,
        kv_upper_rows_l1,
        query_heads_l1_wide,
        rows,
    ):
        aligned_rows = (rows + 15) // 16 * 16
        score = self.cube_block.iterate_bmm1_tail(
            active_query_idx,
            kv_lower_rows_l1,
            kv_upper_rows_l1,
            query_heads_l1_wide,
            aligned_rows,
            rows,
        )
        target = self.buffer_storage.get_next_bmm1_res_ub(True)
        mem_copy(
            target[0 : self.buffer_storage.subblock_query_head_count, 0:rows],
            score.partition(dim=0),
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
        self.cube_block.iterate_bmm2_tail(
            kv_tile_idx,
            (rows + 15) // 16 * 16,
            kv_lower_rows_l1,
            kv_upper_rows_l1,
            bmm2_a_l1,
            attention_acc_lower_d_ub,
            bmm2_res_lower_d_ub,
            attention_acc_upper_d_ub,
            bmm2_res_upper_d_ub,
        )

    @jit
    def process_cube(self, inputs):
        metadata_task_count = get_metadata_task_count(
            inputs.metadata_gm,
            inputs.seqused_q_gm,
            inputs.cu_seqlens_q,
            inputs.const_info,
            self.fd_end,
        )
        metadata_task_idx = dtypes.int64(0)
        state = CubeLoopState(active_query_idx=dtypes.int64(0))
        task = get_next_nonempty_metadata_task(
            self.cube_sequence_inputs(inputs),
            metadata_task_idx,
            metadata_task_count,
            self.fd_start,
            self.fd_end,
        )
        if task.found != 0:
            current_q, kv_lower_rows_l1, kv_upper_rows_l1 = self.start_cube_query(
                inputs, state, task
            )
            has_current_query = dtypes.int64(1)
            while has_current_query != 0:
                next_task = get_next_nonempty_metadata_task(
                    self.cube_sequence_inputs(inputs),
                    task.metadata_task_idx + 1,
                    metadata_task_count,
                    self.fd_start,
                    self.fd_end,
                )
                next_q = self.prefetch_cube_query(inputs, state, next_task, current_q)
                kv_lower_rows_l1, kv_upper_rows_l1 = self.run_cube_tiles(
                    inputs, state, task, current_q, kv_lower_rows_l1, kv_upper_rows_l1
                )
                kv_lower_rows_l1, kv_upper_rows_l1 = self.finish_cube_query(
                    inputs,
                    state,
                    task,
                    next_task,
                    next_q,
                    kv_lower_rows_l1,
                    kv_upper_rows_l1,
                )
                self.advance_cube_metadata(task, next_task)
                current_q = next_q
                state.active_query_idx = state.active_query_idx + 1
                has_current_query = next_task.found

    @jit
    def cube_sequence_inputs(self, inputs):
        return SparseSequenceInputs(
            ori_topk_length_gm=inputs.ori_topk_length_gm,
            cmp_topk_length_gm=inputs.cmp_topk_length_gm,
            seqused_ori_kv_gm=inputs.seqused_ori_kv_gm,
            seqused_cmp_kv_gm=inputs.seqused_cmp_kv_gm,
            cmp_residual_kv_gm=inputs.cmp_residual_kv_gm,
            metadata_gm=inputs.metadata_gm,
            seqused_q_gm=inputs.seqused_q_gm,
            cu_seqlens_q=inputs.cu_seqlens_q,
            cu_seqlens_ori_kv=inputs.cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv=inputs.cu_seqlens_cmp_kv,
            const_info=inputs.const_info,
        )

    @jit
    def start_cube_query(self, inputs, state, task):
        current_q = self.cube_block.copy_q_gm_to_l1(
            inputs.q,
            task.query_row_idx,
            state.active_query_idx,
            inputs.const_info.num_heads_q,
            False,
        )
        self.cube_block.copy_q_gm_to_l1(
            inputs.q,
            task.query_row_idx,
            state.active_query_idx,
            inputs.const_info.num_heads_q,
            True,
        )
        kv_lower_rows_l1, kv_upper_rows_l1 = self.buffer_storage.get_next_kv_l1_buffers(
            False
        )
        self.process_bmm1(
            state.active_query_idx,
            kv_lower_rows_l1,
            kv_upper_rows_l1,
            current_q,
            self.tile_kv_rows(
                task.query_row_idx,
                0,
                task.ori_valid_kv_length,
                task.cmp_valid_kv_length,
                task.ori_tile_count,
            ),
        )
        return current_q, kv_lower_rows_l1, kv_upper_rows_l1

    @jit
    def prefetch_cube_query(self, inputs, state, next_task, current_q):
        next_q = current_q
        if next_task.found != 0:
            next_q = self.cube_block.copy_q_gm_to_l1(
                inputs.q,
                next_task.query_row_idx,
                state.active_query_idx + 1,
                inputs.const_info.num_heads_q,
                False,
            )
        return next_q

    @jit
    def run_cube_tiles(
        self, inputs, state, task, current_q, kv_lower_rows_l1, kv_upper_rows_l1
    ):
        for kv_tile_idx in range(task.kv_tile_count - 1):
            previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                kv_lower_rows_l1,
                kv_upper_rows_l1,
            )
            kv_lower_rows_l1, kv_upper_rows_l1 = (
                self.buffer_storage.get_next_kv_l1_buffers(False)
            )
            self.process_bmm1(
                state.active_query_idx,
                kv_lower_rows_l1,
                kv_upper_rows_l1,
                current_q,
                self.tile_kv_rows(
                    task.query_row_idx,
                    kv_tile_idx + 1,
                    task.ori_valid_kv_length,
                    task.cmp_valid_kv_length,
                    task.ori_tile_count,
                ),
            )
            self.process_bmm2(
                kv_tile_idx,
                previous_kv_lower_rows_l1,
                previous_kv_upper_rows_l1,
                self.tile_kv_rows(
                    task.query_row_idx,
                    kv_tile_idx,
                    task.ori_valid_kv_length,
                    task.cmp_valid_kv_length,
                    task.ori_tile_count,
                ),
            )
        return kv_lower_rows_l1, kv_upper_rows_l1

    @jit
    def finish_cube_query(
        self, inputs, state, task, next_task, next_q, kv_lower_rows_l1, kv_upper_rows_l1
    ):
        previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
            kv_lower_rows_l1,
            kv_upper_rows_l1,
        )
        if next_task.found != 0:
            self.cube_block.copy_q_gm_to_l1(
                inputs.q,
                next_task.query_row_idx,
                state.active_query_idx + 1,
                inputs.const_info.num_heads_q,
                True,
            )
            kv_lower_rows_l1, kv_upper_rows_l1 = (
                self.buffer_storage.get_next_kv_l1_buffers(False)
            )
            self.process_bmm1(
                state.active_query_idx + 1,
                kv_lower_rows_l1,
                kv_upper_rows_l1,
                next_q,
                self.tile_kv_rows(
                    next_task.query_row_idx,
                    0,
                    next_task.ori_valid_kv_length,
                    next_task.cmp_valid_kv_length,
                    next_task.ori_tile_count,
                ),
            )
        self.process_bmm2(
            task.kv_tile_count - 1,
            previous_kv_lower_rows_l1,
            previous_kv_upper_rows_l1,
            self.tile_kv_rows(
                task.query_row_idx,
                task.kv_tile_count - 1,
                task.ori_valid_kv_length,
                task.cmp_valid_kv_length,
                task.ori_tile_count,
            ),
        )
        return kv_lower_rows_l1, kv_upper_rows_l1

    @jit
    def advance_cube_metadata(self, task, next_task):
        task.metadata_task_idx = next_task.metadata_task_idx
        task.query_row_idx = next_task.query_row_idx
        task.ori_valid_kv_length = next_task.ori_valid_kv_length
        task.cmp_valid_kv_length = next_task.cmp_valid_kv_length
        task.ori_tile_count = next_task.ori_tile_count
        task.kv_tile_count = next_task.kv_tile_count

    @jit
    def tile_kv_rows(self, row, tile, ori_length, cmp_length, ori_tiles):
        logical_tile = tile + scalar_select(row == self.fd_first_row, self.fd_start, 0)
        cmp = logical_tile >= ori_tiles
        stream_tile = scalar_select(cmp, logical_tile - ori_tiles, logical_tile)
        remaining = scalar_select(cmp, cmp_length, ori_length) - stream_tile * 128
        return scalar_select(remaining < 128, remaining, 128)


class HighPerfSparseFlashMlaLauncher:
    def __init__(self, dtype):
        self.dtype = dtype

    @host
    def run(
        self,
        q: Tensor,
        ori_kv_gm: Tensor,
        cmp_kv_gm: Tensor,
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
        const_info: HighPerfSmlaConstInfo,
        blocks: dtypes.int32,
        fd_workspace_gm: Tensor,
        batch_mode: cannbotdsl.Constexpr[int],
        kv_mode: cannbotdsl.Constexpr[int],
        is_ori_dense: cannbotdsl.Constexpr[bool],
        pa_scalar: cannbotdsl.Constexpr[bool],
        pa_offset_narrow: cannbotdsl.Constexpr[bool | None],
    ):
        # Explicit compile-time arguments distinguish AOT symbols for identical tensor ABIs.
        SparseN64Kernel(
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


def _sparse_n64_tensor_specs(storage_dtype, query_ndim, paged):
    kv_ndim = _BSND_RANK if paged else query_ndim
    tensor_types = (
        ("q", storage_dtype, query_ndim),
        ("ori_kv", storage_dtype, kv_ndim),
        ("cmp_kv", storage_dtype, kv_ndim),
        ("ori_indices", dtypes.int32, query_ndim),
        ("cmp_indices", dtypes.int32, query_ndim),
        ("ori_block_table", dtypes.int32, 2),
        ("cmp_block_table", dtypes.int32, 2),
        ("ori_physical", dtypes.int32, 1),
        ("cmp_physical", dtypes.int32, 1),
        ("ori_topk_length", dtypes.int32, query_ndim - 1),
        ("cmp_topk_length", dtypes.int32, query_ndim - 1),
        ("ori_seqused", dtypes.int32, 1),
        ("cmp_seqused", dtypes.int32, 1),
        ("residual", dtypes.int32, 1),
        ("metadata", dtypes.int32, 1),
        ("q_length", dtypes.int32, 1),
        ("cu_q", dtypes.int32, 1),
        ("cu_ori_kv", dtypes.int32, 1),
        ("cu_cmp_kv", dtypes.int32, 1),
        ("sinks", dtypes.float32, 1),
        ("attention_out", storage_dtype, query_ndim),
        ("softmax_lse", dtypes.float32, query_ndim),
        ("fd_workspace", dtypes.float32, 1),
    )
    specs = []
    for name, dtype, ndim in tensor_types:
        shape = tuple(
            Dim(f"{name}_axis_{axis}", min=0 if axis == 0 else 1)
            for axis in range(ndim)
        )
        stride = None
        if paged and name in ("ori_kv", "cmp_kv"):
            stride = (
                Dim(f"{name}_page_stride", min=1),
                shape[2] * shape[3],
                shape[3],
                1,
            )
        specs.append(TensorSpec(shape, dtype, stride=stride))
    return specs


def _compile_sparse_n64_variant(
    storage_dtype,
    batch_mode,
    kv_mode,
    is_ori_dense,
    query_ndim,
    pa_scalar=False,
    pa_offset_narrow=None,
):
    specs = _sparse_n64_tensor_specs(storage_dtype, query_ndim, kv_mode == _KV_MODE_PA)
    return cannbotdsl.compile(
        HighPerfSparseFlashMlaLauncher(storage_dtype).run,
        *specs[:-1],
        HighPerfSmlaConstInfo,
        dtypes.int32,
        specs[-1],
        batch_mode,
        kv_mode,
        is_ori_dense,
        pa_scalar,
        pa_offset_narrow,
    )


@aot.compile_cache
def _compile_sparse_n64(dtype, batch_mode, kv_mode, is_ori_dense, pa_narrow):
    storage_dtype = _DSL_DTYPE_BY_LABEL[dtype]
    query_ndim = _BSND_RANK if batch_mode == "bsnd" else _TND_RANK
    batch_mode_value = _BATCH_MODE_BY_LABEL[batch_mode]
    pa_scalar = kv_mode == "pa_scalar"
    kv_mode_value = _KV_MODE_BY_LABEL["pa" if pa_scalar else kv_mode]
    with _compilation_environment():
        return _compile_sparse_n64_variant(
            storage_dtype,
            batch_mode_value,
            kv_mode_value,
            is_ori_dense,
            query_ndim,
            pa_scalar=pa_scalar,
            pa_offset_narrow=pa_narrow if kv_mode == "pa" else None,
        )


def _get_compiled_sparse_n64(dtype, batch_mode, kv_mode, is_ori_dense, pa_narrow):
    if kv_mode == "pa" and not isinstance(pa_narrow, bool):
        raise ValueError("PA vector route requires byte-offset configuration")
    return _compile_sparse_n64(
        dtype,
        batch_mode,
        kv_mode,
        is_ori_dense,
        pa_narrow if kv_mode == "pa" else False,
    )


def _pa_packed_table_elements(ori_topk, cmp_topk, ori_table_width, cmp_table_width):
    return (max(64, (ori_table_width + 7) // 8 * 8) if ori_topk else 0) + (
        max(64, (cmp_table_width + 7) // 8 * 8) if cmp_topk else 0
    )


def _pa_window_configuration(
    ori_topk, cmp_topk, table_elements, output_elements, narrow
):
    aligned_ori_width = (ori_topk + 127) // 128 * 128
    aligned_cmp_width = (cmp_topk + 127) // 128 * 128
    rows = min(
        _PA_ROWS_NARROW if narrow else _PA_ROWS_WIDE,
        (_PA_INPUT_ELEMS - table_elements - 64) // (ori_topk + cmp_topk),
        output_elements // (aligned_ori_width + aligned_cmp_width),
    )
    ori_window, cmp_window = ori_topk, cmp_topk
    if rows < 1:
        rows = 1
        sides = bool(ori_topk) + bool(cmp_topk)
        width = (
            min(
                (_PA_INPUT_ELEMS - table_elements - 64) // sides,
                output_elements // sides,
            )
            // 128
            * 128
        )
        ori_window, cmp_window = min(ori_topk, width), min(cmp_topk, width)
    return rows, ori_window, cmp_window


def _pa_sparse_widths(call, storage, prepared):
    ori_topk = 0 if call.is_ori_dense else call.ori_sparse_indices.shape[-1]
    cmp_topk = call.cmp_sparse_indices.shape[-1] if call.has_cmp else 0
    ori_table_width = storage.ori.table_width if ori_topk else 0
    cmp_table_width = storage.cmp.table_width if cmp_topk else 0
    return ori_topk, cmp_topk, ori_table_width, cmp_table_width


def _pa_uses_narrow_offsets(call):
    sizes = [
        ((kv.shape[0] - 1) * kv.stride(0) + kv.shape[1] * _HEAD_DIM) * kv.element_size()
        for kv in (call.ori_kv, call.cmp_kv)
        if kv is not None
    ]
    narrow = max(sizes) <= 1 << 32
    # Diagnostic widening uses the same u64 production implementation, never a
    # separate arithmetic substitute. Auto remains the public experiment default.
    if os.environ.get("SMLA_PA_OFFSET_WIDTH", "auto") == "64":
        narrow = False
    return narrow


def _pa_configuration(call, storage, prepared):
    ori_topk, cmp_topk, ori_table_width, cmp_table_width = _pa_sparse_widths(
        call, storage, prepared
    )
    table_elements = _pa_packed_table_elements(
        ori_topk, cmp_topk, ori_table_width, cmp_table_width
    )
    if (
        table_elements + 64 + 128 * bool(ori_topk) + 128 * bool(cmp_topk)
        > _PA_INPUT_ELEMS
    ):
        return (), "packed_page_tables_exceed_fixed_PA_slot"
    narrow = _pa_uses_narrow_offsets(call)
    output_elements = _PA_OUTPUT_ELEMS * (2 if narrow else 1)
    rows, ori_window, cmp_window = _pa_window_configuration(
        ori_topk, cmp_topk, table_elements, output_elements, narrow
    )
    if any(w <= 0 for k, w in ((ori_topk, ori_window), (cmp_topk, cmp_window)) if k):
        return (), "no_positive_index_window"
    packed = (
        table_elements
        + ((rows * ori_window + 7) // 8 * 8)
        + ((rows * cmp_window + 7) // 8 * 8)
        + 48
    )
    output = rows * (
        ((ori_window + 127) // 128 * 128) + ((cmp_window + 127) // 128 * 128)
    )
    if packed > _PA_INPUT_ELEMS or output > output_elements:
        return (), "byte_offset_slot_capacity"
    return (
        ori_topk,
        cmp_topk,
        ori_table_width,
        cmp_table_width,
        narrow,
        rows,
        ori_window,
        cmp_window,
    ), None


def _prepare_pa_arguments(call, layout, storage, prepared, params):
    outputs = (
        torch.empty(
            prepared.query.shape,
            dtype=prepared.query.dtype,
            device=prepared.query.device,
        ),
        torch.empty(
            prepared.lse_shape, dtype=torch.float32, device=prepared.query.device
        ),
    )
    if prepared.query.shape[0] == 0:
        return (), outputs, None
    scratch = _prepare_n64_scratch(prepared, True)
    # Both arguments alias one combined MQ table. Wide uses two i32 words per
    # element; typed device views preserve the existing launcher argument ABI.
    words = (
        (prepared.query.shape[0] + 2 * prepared.cube_core_count)
        * (((params[0] + 127) // 128 * 128) + ((params[1] + 127) // 128 * 128))
        * (1 if params[4] else 2)
    )
    workspace = torch.empty(words, dtype=torch.int32, device=prepared.query.device)
    scratch = dataclass_replace(
        scratch, ori_kv_byte_offsets_gm=workspace, cmp_kv_byte_offsets_gm=workspace
    )
    info = _build_n64_runtime_constants(call, layout, storage, prepared, params)
    arguments = _pack_n64_kernel_arguments(
        call, scratch, outputs, info, prepared.cube_core_count
    )
    specialization = (
        _storage_dtype_label(prepared.query.dtype),
        layout.batch_mode,
        "pa",
        bool(call.is_ori_dense),
        bool(params[4]),
    )
    return arguments, outputs, specialization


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
class SparseN64Cache:
    tensor: object
    rows: int
    page_size: int = 0
    stride_rows: int = 0
    table_width: int = 0
    stride_elems: int = 0
    vectorizable: bool = True


@dataclass(frozen=True)
class SparseN64Storage:
    ori: SparseN64Cache
    cmp: SparseN64Cache
    pa_scalar: bool = False


@dataclass(frozen=True)
class SparseN64Prepared:
    query: torch.Tensor
    lse_shape: tuple
    cube_core_count: int


@dataclass(frozen=True)
class SparseN64Scratch:
    ori_kv_byte_offsets_gm: torch.Tensor
    cmp_kv_byte_offsets_gm: torch.Tensor
    fd_workspace_gm: torch.Tensor


def _prepare_n64_pa_cache(kv, block_table):
    page_size = kv.shape[1]
    page_stride = kv.stride(0)
    table_width = block_table.shape[1]
    return SparseN64Cache(
        None,
        page_size * table_width,
        page_size,
        0,
        table_width,
        page_stride,
        True,
    )


def _prepare_n64_linear_cache(kv):
    rows = kv.shape[1] if kv.ndim == _BSND_RANK else kv.shape[0]
    return SparseN64Cache(None, rows)


def _prepare_n64_storage(call):
    if call.pa_mode:
        ori = _prepare_n64_pa_cache(call.ori_kv, call.ori_block_table)
        cmp = (
            _prepare_n64_pa_cache(call.cmp_kv, call.cmp_block_table)
            if call.has_cmp
            else SparseN64Cache(None, 0)
        )
    else:
        ori = _prepare_n64_linear_cache(call.ori_kv)
        cmp = (
            _prepare_n64_linear_cache(call.cmp_kv)
            if call.has_cmp
            else SparseN64Cache(None, 0)
        )
    return SparseN64Storage(ori, cmp, False)


def _prepare_n64_call_descriptors(call, layout, cube_core_count):
    query_row_count = call.q.numel() // (call.q.shape[-2] * _HEAD_DIM)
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
    return SparseN64Prepared(
        query=call.q.reshape(query_row_count, call.q.shape[-2], _HEAD_DIM),
        lse_shape=lse_shape if call.return_softmax_lse else (0,),
        cube_core_count=cube_core_count,
    )


def _prepare_n64_scratch(prepared, pa_scalar=False):
    empty_int32 = torch.empty(1, dtype=torch.int32, device=prepared.query.device)
    return SparseN64Scratch(
        ori_kv_byte_offsets_gm=empty_int32,
        cmp_kv_byte_offsets_gm=empty_int32,
        fd_workspace_gm=torch.empty(
            2 * prepared.cube_core_count * (prepared.query.shape[1] * _HEAD_DIM + 128),
            dtype=torch.float32,
            device=prepared.query.device,
        ),
    )


def _n64_runtime_shape(call, layout, storage, prepared):
    return dict(
        query_row_count=prepared.query.shape[0],
        ori_kv_capacity=storage.ori.rows,
        cmp_kv_capacity=storage.cmp.rows if call.has_cmp else 0,
        cmp_sparse_index_width=call.cmp_sparse_indices.shape[-1] if call.has_cmp else 0,
        num_heads_q=prepared.query.shape[1],
        ori_sparse_index_width=1
        if call.is_ori_dense
        else call.ori_sparse_indices.shape[-1],
        batch_mode=_BATCH_MODE_BY_LABEL[layout.batch_mode],
        batch_count=layout.batch_count,
        query_rows_per_batch=prepared.query.shape[0]
        if layout.batch_count == 1
        else layout.query_rows_per_batch,
        cube_core_count=prepared.cube_core_count,
    )


def _n64_runtime_features(call):
    return dict(
        has_cmp_topk_length=int(call.cmp_topk_length is not None),
        has_sink=int(call.sinks is not None),
        return_softmax_lse=int(call.return_softmax_lse),
        ori_win_left=call.ori_win_left,
        ori_win_right=call.ori_win_right,
        has_ori_topk_length=int(call.ori_topk_length is not None),
        has_seqused_ori_kv=int(call.seqused_ori_kv is not None),
        has_seqused_cmp_kv=int(call.seqused_cmp_kv is not None),
        has_cmp=int(call.has_cmp),
        has_seqused_q=int(call.seqused_q is not None),
        ori_mask_mode=call.ori_mask_mode,
        cmp_mask_mode=call.cmp_mask_mode,
        cmp_ratio=call.cmp_ratio,
        is_ori_dense=int(call.is_ori_dense),
        kv_mode=_KV_MODE_BY_LABEL["pa" if call.pa_mode else "linear"],
        softmax_scale=call.softmax_scale,
    )


def _n64_runtime_ori_pages(storage):
    ori_reciprocal, ori_shift, ori_pow2 = _pa_division_params(storage.ori.page_size)
    return dict(
        ori_page_size=storage.ori.page_size,
        ori_page_stride_rows=storage.ori.stride_rows,
        ori_page_stride_elems=storage.ori.stride_elems,
        ori_page_stride_byte_low=storage.ori.stride_elems * 2 & 4294967295,
        ori_page_stride_byte_high=storage.ori.stride_elems * 2 >> 32,
        ori_block_table_width=storage.ori.table_width,
        ori_page_size_reciprocal=ori_reciprocal,
        ori_page_size_log2=ori_shift,
        ori_page_size_is_power_of_two=ori_pow2,
    )


def _n64_runtime_cmp_pages(call, storage):
    cmp_reciprocal, cmp_shift, cmp_pow2 = _pa_division_params(storage.cmp.page_size)
    if not call.has_cmp:
        return dict(
            cmp_page_size=0,
            cmp_page_stride_rows=0,
            cmp_page_stride_elems=0,
            cmp_page_stride_byte_low=0,
            cmp_page_stride_byte_high=0,
            cmp_block_table_width=0,
            cmp_page_size_reciprocal=0,
            cmp_page_size_log2=0,
            cmp_page_size_is_power_of_two=0,
        )
    return dict(
        cmp_page_size=storage.cmp.page_size,
        cmp_page_stride_rows=storage.cmp.stride_rows,
        cmp_page_stride_elems=storage.cmp.stride_elems,
        cmp_page_stride_byte_low=storage.cmp.stride_elems * 2 & 4294967295,
        cmp_page_stride_byte_high=storage.cmp.stride_elems * 2 >> 32,
        cmp_block_table_width=storage.cmp.table_width,
        cmp_page_size_reciprocal=cmp_reciprocal,
        cmp_page_size_log2=cmp_shift,
        cmp_page_size_is_power_of_two=cmp_pow2,
    )


def _n64_runtime_pa(pa_params):
    return dict(
        pa_group_rows=pa_params[5] if pa_params else 0,
        pa_ori_window=pa_params[6] if pa_params else 0,
        pa_cmp_window=pa_params[7] if pa_params else 0,
    )


def _build_n64_runtime_constants(call, layout, storage, prepared, pa_params=()):
    return HighPerfSmlaConstInfo(
        **_n64_runtime_shape(call, layout, storage, prepared),
        **_n64_runtime_features(call),
        **_n64_runtime_ori_pages(storage),
        **_n64_runtime_cmp_pages(call, storage),
        **_n64_runtime_pa(pa_params),
    )


def _optional_profile_tensor(tensor, empty, ndim=1, squeeze_batch=False):
    if tensor is None:
        return empty.view((0,) + (1,) * (ndim - 1))
    return tensor.squeeze(0) if squeeze_batch else tensor


_N64KernelArguments = namedtuple(
    "_N64KernelArguments",
    "query ori_kv cmp_kv ori_indices cmp_indices ori_table cmp_table ori_offsets cmp_offsets ori_topk "
    "cmp_topk used_ori used_cmp cmp_residual metadata used_q cu_q cu_ori cu_cmp sinks attention_out lse "
    "const_info cube_core_count fd_workspace",
)


def _pack_n64_kernel_arguments(call, scratch, outputs, const_info, cube_core_count):
    # The existing single-batch specialization uses the TND rank for both
    # query layouts. PA always retains its four-dimensional strided view.
    single_bsnd = call.layout_q == "BSND" and call.q.shape[0] == 1
    query_ndim = call.q.ndim - int(single_bsnd)
    single_linear_bsnd = single_bsnd and not call.pa_mode
    kv_ndim = call.ori_kv.ndim - int(single_linear_bsnd)
    int_empty = torch.empty(0, dtype=torch.int32, device=call.q.device)
    kv_empty = torch.empty(0, dtype=call.q.dtype, device=call.q.device)
    float_empty = outputs[1].view(-1)[:0]
    return _N64KernelArguments(
        _optional_profile_tensor(call.q, kv_empty, query_ndim, single_bsnd),
        _optional_profile_tensor(call.ori_kv, kv_empty, kv_ndim, single_linear_bsnd),
        _optional_profile_tensor(call.cmp_kv, kv_empty, kv_ndim, single_linear_bsnd),
        _optional_profile_tensor(
            call.ori_sparse_indices, int_empty, query_ndim, single_bsnd
        ),
        _optional_profile_tensor(
            call.cmp_sparse_indices, int_empty, query_ndim, single_bsnd
        ),
        _optional_profile_tensor(call.ori_block_table, int_empty, 2),
        _optional_profile_tensor(call.cmp_block_table, int_empty, 2),
        scratch.ori_kv_byte_offsets_gm,
        scratch.cmp_kv_byte_offsets_gm,
        _optional_profile_tensor(
            call.ori_topk_length, int_empty, query_ndim - 1, single_bsnd
        ),
        _optional_profile_tensor(
            call.cmp_topk_length, int_empty, query_ndim - 1, single_bsnd
        ),
        _optional_profile_tensor(call.seqused_ori_kv, int_empty),
        _optional_profile_tensor(call.seqused_cmp_kv, int_empty),
        _optional_profile_tensor(call.cmp_residual_kv, int_empty),
        call.metadata,
        _optional_profile_tensor(call.seqused_q, int_empty),
        _optional_profile_tensor(call.cu_seqlens_q, int_empty),
        _optional_profile_tensor(call.cu_seqlens_ori_kv, int_empty),
        _optional_profile_tensor(call.cu_seqlens_cmp_kv, int_empty),
        _optional_profile_tensor(call.sinks, float_empty),
        outputs[0].view(call.q.shape[1:] if single_bsnd else call.q.shape),
        _optional_profile_tensor(
            outputs[1] if call.return_softmax_lse else None,
            float_empty,
            query_ndim,
            single_bsnd,
        ),
        const_info,
        cube_core_count,
        scratch.fd_workspace_gm,
    )


def _prepare_kernel_arguments(call, layout, storage, prepared):
    """Pack validated host descriptors without changing the device argument ABI."""
    if call.pa_mode:
        params, reason = _pa_configuration(call, storage, prepared)
        if params:
            return _prepare_pa_arguments(call, layout, storage, prepared, params)
        storage = dataclass_replace(storage, pa_scalar=True)
    dtype_label = _storage_dtype_label(prepared.query.dtype)
    outputs = (
        torch.empty(
            prepared.query.shape,
            dtype=prepared.query.dtype,
            device=prepared.query.device,
        ),
        torch.empty(
            prepared.lse_shape, dtype=torch.float32, device=prepared.query.device
        ),
    )
    if prepared.query.shape[0] == 0:
        return (), outputs, None
    scratch = _prepare_n64_scratch(prepared, storage.pa_scalar)
    const_info = _build_n64_runtime_constants(call, layout, storage, prepared)
    arguments = _pack_n64_kernel_arguments(
        call, scratch, outputs, const_info, prepared.cube_core_count
    )
    specialization = (
        dtype_label,
        layout.batch_mode,
        "pa_scalar" if storage.pa_scalar else "linear",
        bool(call.is_ori_dense),
        False,
    )
    return arguments, outputs, specialization


def _prepare_contiguous_inputs(raw_inputs):
    auto_contiguous_names = (
        "q",
        "ori_sparse_indices",
        "cmp_sparse_indices",
        "ori_block_table",
        "cmp_block_table",
        "cu_seqlens_q",
        "cu_seqlens_ori_kv",
        "cu_seqlens_cmp_kv",
        "seqused_q",
        "seqused_ori_kv",
        "seqused_cmp_kv",
        "cmp_residual_kv",
        "ori_topk_length",
        "cmp_topk_length",
        "sinks",
        "metadata",
    )
    replacements = {}
    for name in auto_contiguous_names:
        tensor = getattr(raw_inputs, name)
        if tensor is not None and not tensor.is_contiguous():
            replacements[name] = tensor.contiguous()
    return dataclass_replace(raw_inputs, **replacements) if replacements else raw_inputs


def sparse_flash_mla(
    q,
    *,
    ori_kv=None,
    cmp_kv=None,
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
    softmax_scale=1.0,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="BSND",
    layout_kv="BSND",
    topk_value_mode=1,
    return_softmax_lse=False,
    _core_counts=None,
):
    """Metadata-scheduled N1<=64 sparse SMLA, including PA KV."""
    from ...sparse_flash_mla import _get_available_core_counts, _get_smla_metadata_size

    raw_inputs = SparseN64RawInputs(
        q=q,
        ori_kv=ori_kv,
        cmp_kv=cmp_kv,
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
    cubes, vectors = (
        _get_available_core_counts(q.device) if _core_counts is None else _core_counts
    )
    layout = sparse_n64_checker.process(
        raw_inputs, _get_smla_metadata_size(cubes, vectors)
    )
    call = _prepare_contiguous_inputs(raw_inputs)
    storage = _prepare_n64_storage(call)
    # Each launched MIX block needs one AIC and two AIV lanes.
    cube_core_count = min(cubes, vectors // 2)
    _require(cube_core_count > 0, "At least one complete MIX block is required")
    prepared = _prepare_n64_call_descriptors(call, layout, cube_core_count)
    arguments, outputs, specialization = _prepare_kernel_arguments(
        call, layout, storage, prepared
    )
    if specialization is not None:
        _get_compiled_sparse_n64(*specialization)(*arguments)
    attention_out_gm, softmax_lse_gm = outputs
    return attention_out_gm.view(q.shape), softmax_lse_gm


def _smla_n64_precompile_variants():
    """Yield the existing N64 compile configurations."""
    for dtype, batch_mode, dense, kv_mode in product(
        ("bf16", "fp16"),
        ("single", "bsnd", "tnd"),
        (False, True),
        ("linear", "pa_scalar"),
    ):
        yield dtype, batch_mode, kv_mode, dense, False
    for dtype, batch_mode, dense, narrow in product(
        ("bf16", "fp16"),
        ("single", "bsnd", "tnd"),
        (False, True),
        (True, False),
    ):
        yield dtype, batch_mode, "pa", dense, narrow


@export("sparse_flash_mla_n64_sparse")
def export_smla_n64():
    """Export all supported N64 compile configurations."""
    for specialization in _smla_n64_precompile_variants():
        _compile_sparse_n64(*specialization)
