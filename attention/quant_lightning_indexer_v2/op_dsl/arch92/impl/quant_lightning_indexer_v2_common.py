# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off
"""Shared QLIV2 layouts, scalar configuration and workspace offsets."""

from __future__ import annotations

from typing import NamedTuple

import cannbotdsl as cbd
from cannbotdsl.core.toolchain.ascendc import npu_arch_ub_bytes

from .quant_lightning_indexer_v2_metadata_common import METADATA_ELEMENTS, METADATA_FIELDS


# One L1 load feeds three M64 products. At 32 heads each product consumes two query rows.
# Short spans use the same specialization and guard each pair at runtime.
QUERY_TILE_ROWS = 6
TILE_N = 256
LOGICAL_D = 128
PACKED_D = LOGICAL_D // 2
N1 = 32
N2 = 1
CANDIDATE_BLOCK_SIZE = 8
METADATA_ROWS = METADATA_ELEMENTS // METADATA_FIELDS
# Metadata and LD workspace can pack eight rows, even though each Q load covers six.
OWNER_PACK_ROWS = 8
OWNER_KEY_L1_DEPTH = 4
OWNER_SCORE_COLUMNS = 512
OWNER_PAIR_ROWS = 2 * N1
OWNER_PAIR_COUNT = QUERY_TILE_ROWS // 2
# Each pair hands one BF16 score matrix to Vector through a dedicated UB slot.
OWNER_SLOT_BYTES = OWNER_PAIR_ROWS * OWNER_SCORE_COLUMNS * 2
OWNER_SLOTS_END = OWNER_PAIR_COUNT * OWNER_SLOT_BYTES


# Token-only TopK at this capacity uses the pipelined selector.
CACHED_TOPK_COUNT = 512
BF16_SIGN_BIT = 0x8000
UINT16_ALL_BITS = 0xFFFF
STREAM_TOPK_TRUNK_LEN = 16384
MAX_MERGE_PARTS = 8
MAX_PA_BLOCK_SIZE = 1024
PA_BLOCK_ALIGNMENT = 16
QK_ROW_BYTES = TILE_N * 2


# Fixed byte offsets used by the Owner TopK workspace.
PIPELINED_HISTOGRAM_UB_OFFSET = 246 * 1024
KEY_STORAGE_ROW_ELEMENTS = N2 * PACKED_D
KEY_SCALE_STORAGE_ROW_ELEMENTS = N2 * 2 * 2
UB_CAPACITY_BYTES = 256 * 1024
UB_ALIGNMENT_BYTES = 32


# Six histogram rows precede the TopK selection scratch.
TOPK_HISTOGRAM_UB_OFFSET = PIPELINED_HISTOGRAM_UB_OFFSET + QUERY_TILE_ROWS * QK_ROW_BYTES
DMA_TOPK_SELECT_TOPK = 512
DMA_TOPK_SELECT_PAGE_SIZE = 4096
DMA_TOPK_SELECT_PAGE_BITS = DMA_TOPK_SELECT_PAGE_SIZE.bit_length() - 1


assert DMA_TOPK_SELECT_PAGE_SIZE == 1 << DMA_TOPK_SELECT_PAGE_BITS


@cbd.jit
def _encode_bf16_sort_key(value, mask):
    bits = cbd.reg.vreinterpret(value, cbd.dtypes.uint16)
    # Negative BF16 values reverse their bit order. Positive values flip the sign bit.
    flip = cbd.reg.vselect(cbd.reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=mask),
                           cbd.reg.vdups(BF16_SIGN_BIT, cbd.dtypes.uint16, mask=mask),
                           cond_mask=cbd.reg.vges(bits, BF16_SIGN_BIT, mask=mask))
    return cbd.reg.vbitwise_xor(bits, flip, mask=mask)


@cbd.jit
def _decode_bf16_sort_key(keys, mask):
    flip = cbd.reg.vselect(cbd.reg.vdups(BF16_SIGN_BIT, cbd.dtypes.uint16, mask=mask),
                           cbd.reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=mask),
                           cond_mask=cbd.reg.vges(keys, BF16_SIGN_BIT, mask=mask))
    return cbd.reg.vbitwise_xor(keys, flip, mask=mask)


class _UbPool:
    """编译期 UB 区间规划：保留显式别名，为其余暂存分配空闲区间。"""

    def __init__(self, start=0, capacity=UB_CAPACITY_BYTES):
        self.start = start
        self.capacity = capacity
        self.regions = []

    def slots(self, shape, dtype, depth=1, stride=None, addr=None):
        if stride is None:
            strides = []
            element_stride = 1
            for axis_size in reversed(shape):
                strides.insert(0, element_stride)
                element_stride *= axis_size
            stride = tuple(strides)
        span_bytes = (
            (sum((size - 1) * step for size, step in zip(shape, stride)) + 1)
            * dtype.bits
            // 8
        )
        alignment_mask = UB_ALIGNMENT_BYTES - 1
        slot_pitch = (
            (span_bytes + alignment_mask) // UB_ALIGNMENT_BYTES * UB_ALIGNMENT_BYTES
        )
        start = (
            (self.start + alignment_mask) // UB_ALIGNMENT_BYTES * UB_ALIGNMENT_BYTES
            if addr is None
            else addr
        )
        if addr is None:
            for ub_begin, ub_end in sorted(self.regions):
                if start + slot_pitch * depth <= ub_begin:
                    break
                start = max(start, ub_end)
        self.regions.append((start, start + slot_pitch * depth))
        if start < 0 or start + span_bytes + (depth - 1) * slot_pitch > self.capacity:
            raise ValueError("QLI UB allocation exceeds the device capacity")
        # The pool can reserve a smaller region, but UB.view requires the full chip capacity.
        ub_root = cbd.UB.view(npu_arch_ub_bytes())
        return [
            cbd.from_tensor(ub_root, dtype=dtype, offset=start + slot * slot_pitch,
                            layout=cbd.make_layout(shape, stride=stride))
            for slot in range(depth)
        ]


def _ub_buffer(pool, shape, dtype, *, addr=None, stride=None):
    return cbd.make_buffer(pool.slots(shape, dtype, stride=stride, addr=addr)[0])


def _ub_ring_buffer(pool, shape, dtype, *, depth=1, addr=None, stride=None):
    slots = pool.slots(shape, dtype, depth=depth, stride=stride, addr=addr)
    return cbd.make_ring_buffer(slots)


def ceil_div(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


@cbd.jit
def _packed_query_rows(length, cap):
    groups = max(1, (length + cap - 1) // cap)
    return 2 * max(1, (length + 2 * groups - 1) // (2 * groups))


class _QliInputs(NamedTuple):
    query: object
    key: object
    weights: object
    query_scale: object
    key_scale: object
    key_stride0: object
    key_dequant_scale_stride0: object
    block_table: object


class _TaskOutputs(NamedTuple):
    key_out: object
    candidate_key_out: object
    sparse_indices: object
    sparse_value_bits: object
    candidate_indices: object
    candidate_value_bits: object
    candidate_length: object


class _TaskSchedule(NamedTuple):
    batch_idx: object
    public_row_base: object
    query_offset: object
    task_span_count: object
    task_active_count: object
    used_q: object
    actual_s2: object
    cmp_residual: object
    workspace_task_idx: object
    tokens: object
    tile_begin: object
    tile_end: object
    row_ld: object


class _FinalOutputs(NamedTuple):
    final_indices: object
    final_bits: object
    final_candidates: object
    final_candidate_bits: object


class _MergeBuffers(NamedTuple):
    partial_indices: object
    partial_bits: object
    indices: object
    bits: object
    metadata: object


class _MergeRows(NamedTuple):
    rows: object
    fixed_q: object
    cu_seqlens_q: object
    workspace_stride: object
    has_cu: object
    fd_row: object


class _MergeOptions(NamedTuple):
    output_offset_address: object
    need_values: object


class _EmptyGroupSchedule(NamedTuple):
    total_q: object
    batch_count: object
    tokens: object


class _QliSequences(NamedTuple):
    cu_seqlens_q: object
    seqused_q: object
    seqused_k: object
    cmp_residual_k: object


class _KernelSchedule(NamedTuple):
    total_q: object
    batch_count: object
    tokens: object
    metadata: object


class _KernelMergeOutputs(NamedTuple):
    final_indices: object
    final_bits: object
    final_candidates: object
    final_candidate_bits: object


class _RunnerConfig(NamedTuple):
    topk: object
    candidate_enabled: object
    candidate_topk: object
    key_copy_rows: object
    split_count: object
    n1: object
    query_tile_rows: object
    tnd_layout: object


class _WorkspaceOffsets(NamedTuple):
    candidate_key: object
    candidate_bits: object
    partial_indices: object
    partial_values: object
    partial_candidates: object
    partial_candidate_bits: object
    candidate_output: object
    disabled_length: object


# Token-only final selection can use the UB space normally reserved for LD indices.
WHOLE_TOKEN_TRUNK = 2 * STREAM_TOPK_TRUNK_LEN


# Candidate scores use one entry per eight K tokens.
WHOLE_CANDIDATE_TRUNK = 32768


# 临时缓冲区保持独立的 512 字节对齐起点；仅合并分配，不改变 Kernel 布局。
_WORKSPACE_ALIGNMENT = 512
_TOPK_CAPACITIES = (512, 2048, 8192)


def _topk_capacity(topk):
    return next(capacity for capacity in _TOPK_CAPACITIES if topk <= capacity)


def _merge_part_capacity(topk):
    return max(1, min(MAX_MERGE_PARTS, STREAM_TOPK_TRUNK_LEN // int(topk)))


def _key_copy_rows(page_size, tnd_layout):
    # Keep the existing wide DMA for common page sizes. Every other legal page
    # is aligned to at least 16 rows, so the same 16-row copy never crosses it.
    if tnd_layout:
        return TILE_N
    if page_size % 128 == 0:
        return 128
    if page_size % 64 == 0:
        return 64
    return PA_BLOCK_ALIGNMENT


def _workspace_aligned(size):
    return (
        (size + _WORKSPACE_ALIGNMENT - 1) // _WORKSPACE_ALIGNMENT * _WORKSPACE_ALIGNMENT
    )


def _workspace_offsets(rows, tokens, candidate_columns, total_q, candidates, topk, candidate_length_elements=None):
    """共享工作区字节布局。指定候选长度元素数时直接返回分配大小。"""
    candidate_key = _workspace_aligned(rows * tokens * 2)
    candidate_bits = candidate_key + _workspace_aligned(rows * candidate_columns * 2)
    partial_indices = candidate_bits + _workspace_aligned(total_q * candidates * 2)
    partial_values = partial_indices + _workspace_aligned(rows * 2 * topk * 4)
    partial_candidates = partial_values + _workspace_aligned(rows * 2 * topk * 2)
    partial_candidate_bits = partial_candidates + _workspace_aligned(rows * 2 * candidates * 4)
    candidate_output = partial_candidate_bits + _workspace_aligned(rows * 2 * candidates * 2)
    if candidate_length_elements == 0:
        return candidate_output
    disabled_length = candidate_output + _workspace_aligned(total_q * 4)
    if candidate_length_elements is not None:
        return disabled_length + _workspace_aligned(candidate_length_elements * 4)
    return _WorkspaceOffsets(candidate_key=candidate_key, candidate_bits=candidate_bits,
                             partial_indices=partial_indices, partial_values=partial_values,
                             partial_candidates=partial_candidates, partial_candidate_bits=partial_candidate_bits,
                             candidate_output=candidate_output, disabled_length=disabled_length)
