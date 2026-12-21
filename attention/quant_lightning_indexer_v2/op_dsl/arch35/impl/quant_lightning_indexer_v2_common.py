# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""QLIv2 跨阶段共享的缓冲布局、参数和公共函数。"""

from __future__ import annotations

from typing import NamedTuple

import cannbotdsl as cbd
import cannbotdsl.reg as reg


# 旧 metadata 的默认 Q 分组是 6 行，S2 边界单位是 256 个 token。
QUERY_TILE_ROWS = 6
TILE_N = 256
LOGICAL_D = 128
PACKED_D = LOGICAL_D // 2
N2 = 1
CANDIDATE_BLOCK_SIZE = 8
NATIVE_CANDIDATE_TOPK = 2048
MAX_QUERY_HEADS = 32
WHOLE_SCORE_MAX_TOPK = 2048
CAUSAL_MASK = 3
MAX_CUBE_WORKERS = 36


# Metadata 的 LI 区占 36 行，LD/FD 归并记录从固定第 36 行开始。
LD_RECORD_START = 36
METADATA_ELEMENTS = 1024
METADATA_FIELDS = 8
METADATA_ROWS = METADATA_ELEMENTS // METADATA_FIELDS
MAX_QUERY_ROWS_PER_TASK = 8
# metadata 最后一行的三个保留字段，和 AICPU 写入的布局一致。
QUERY_WIDTH_FIELD = METADATA_FIELDS - 1
SKIP_EMPTY_GROUPS_FIELD = METADATA_FIELDS - 2
PAIRED_ENDS_FIELD = METADATA_FIELDS - 3


BF16_SIGN_BIT = 0x8000
UINT16_ALL_BITS = 0xFFFF
SCORE_TILE_COLUMNS = 512
KEY_L1_DEPTH = 4
RADIX_TRUNK_LEN = 16384
MAX_PA_BLOCK_SIZE = 1024
PA_BLOCK_ALIGNMENT = 16
KEY_STORAGE_ROW_ELEMENTS = N2 * PACKED_D
KEY_SCALE_STORAGE_ROW_ELEMENTS = N2 * 2 * 2


# 平台已扣除预留区，当前每个 AIV 可用 248 KiB。
UB_CAPACITY_BYTES = cbd.get_mem_size("ub")
UB_ALIGNMENT_BYTES = 32


TOPK_SELECT_K = 512
TOPK_SELECT_LARGE_K = 2048
TOPK_SELECT_MIN_S2 = 32768
TOPK_SELECT_LARGE_MIN_S2 = 40960
TOPK_SELECT_CANDIDATE_MIN_S2 = 65536


@cbd.jit
def wait_vector_read():
    """上一阶段 V 读完复用区后，MTE2 才能搬入下一批。"""
    cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.MTE2, event_id=0)
    cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.MTE2, event_id=0)


@cbd.jit
def wait_output_read():
    """索引直写可跳过 MTE2，V 覆盖旧输出前需等待本核搬出。"""
    cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.V, event_id=0)
    cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.V, event_id=0)


@cbd.jit
def causal_tokens(actual_s2, remaining_rows, cmp_ratio, residual):
    # 从 K 末尾扣除当前行之后不可见的压缩块，避免 S2 * cmp_ratio 溢出。
    distance = cbd.dtypes.uint32(remaining_rows) + cbd.dtypes.uint32(cmp_ratio - 1 - residual)
    hidden = cbd.dtypes.int32(distance // cbd.dtypes.uint32(cmp_ratio))
    return max(cbd.dtypes.int32(0), actual_s2 - hidden)


@cbd.jit
def visible_tokens(schedule, row, mask_mode, cmp_ratio):
    """同一行的打分、Token 选位与候选块输出使用相同的可见范围。"""
    visible = schedule.actual_s2
    if mask_mode == CAUSAL_MASK:
        remaining_rows = schedule.used_q - schedule.query_offset - row - 1
        visible = causal_tokens(schedule.actual_s2, remaining_rows, cmp_ratio, schedule.cmp_residual)
    if row >= schedule.task_active_count:
        visible = cbd.dtypes.int32(0)
    return visible


@cbd.jit
def encode_bf16_sort_key(value, mask):
    bits = reg.vreinterpret(value, cbd.dtypes.uint16)
    # Negative BF16 values reverse their bit order. Positive values flip the sign bit.
    flip = reg.vselect(reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=mask),
                       reg.vdups(BF16_SIGN_BIT, cbd.dtypes.uint16, mask=mask),
                       cond_mask=reg.vges(bits, BF16_SIGN_BIT, mask=mask))
    return reg.vbitwise_xor(bits, flip, mask=mask)


class UbWorkspace:
    """同一物理 UB 的阶段内视图。各分配段的起点在编译期按 32 B 对齐。"""

    def __init__(self):
        self.storage = cbd.UB.view(256 * 1024)
        self.end = 0

    def _view(self, shape, dtype):
        size = dtype.bits // 8
        for dim in shape:
            size *= int(dim)
        start = self.end
        self.end = start + ceil_div(size, UB_ALIGNMENT_BYTES) * UB_ALIGNMENT_BYTES
        if self.end > UB_CAPACITY_BYTES:
            raise ValueError("UB workspace exceeds available memory")
        return cbd.from_tensor(self.storage, dtype, cbd.make_layout(shape), offset=start)

    def buffer(self, shape, dtype):
        return cbd.make_buffer(self._view(shape, dtype))

    def ring(self, shape, dtype, *, depth=1):
        return cbd.make_ring_buffer(tuple(self._view(shape, dtype) for _ in range(depth)))


def ceil_div(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


class MergeBuffers(NamedTuple):
    partial_indices: object
    partial_bits: object
    indices: object
    bits: object
    metadata: object


class MergeRows(NamedTuple):
    rows: object
    fixed_q: object
    cu_seqlens_q: object
    workspace_stride: object
    has_cu: object


class MergeOptions(NamedTuple):
    output_offset_address: object
    need_values: object


class QliSequences(NamedTuple):
    cu_seqlens_q: object
    seqused_q: object
    seqused_k: object
    cmp_residual_k: object


class RunnerConfig(NamedTuple):
    """仅包含决定设备代码和缓冲区布局的编译参数。

    mask_mode、cmp_ratio 和可选张量长度由每次调用传入，同一份 AOT 产物可处理不同掩码和序列。
    """

    topk: object
    candidate_enabled: object
    candidate_topk: object
    key_copy_rows: object
    split_count: object
    n1: object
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


# Split workers write disjoint K intervals of the same row into the existing score arena.
LD_FROM_WHOLE_ROW = 2
LD_FROM_BLOCK_SCORES = 3


# Token-only final selection can use the UB space normally reserved for LD indices.
WHOLE_TOKEN_TRUNK = 2 * RADIX_TRUNK_LEN


# 临时缓冲区保持独立的 512 字节对齐起点；仅合并分配，不改变 Kernel 布局。
_WORKSPACE_ALIGNMENT = 512


def _workspace_aligned(size):
    return (
        (size + _WORKSPACE_ALIGNMENT - 1) // _WORKSPACE_ALIGNMENT * _WORKSPACE_ALIGNMENT)


def _workspace_layout(rows, tokens, candidate_columns, total_q, candidates, topk):
    """Workspace byte offsets shared by Python allocation and the staged host launch."""
    candidate_key = _workspace_aligned(rows * tokens * 2)
    candidate_bits = candidate_key + _workspace_aligned(rows * candidate_columns * 2)
    partial_indices = candidate_bits + _workspace_aligned(total_q * candidates * 2)
    # 每个工作行预留两行 LD 分片，索引为 int32，分数键为 uint16。
    partial_rows = rows * 2
    partial_values = partial_indices + _workspace_aligned(partial_rows * topk * 4)
    partial_candidates = partial_values + _workspace_aligned(partial_rows * topk * 2)
    partial_candidate_bits = partial_candidates + _workspace_aligned(partial_rows * candidates * 4)
    candidate_output = partial_candidate_bits + _workspace_aligned(partial_rows * candidates * 2)
    disabled_length = candidate_output + _workspace_aligned(total_q * 4)
    return _WorkspaceOffsets(candidate_key=candidate_key, candidate_bits=candidate_bits,
                             partial_indices=partial_indices, partial_values=partial_values,
                             partial_candidates=partial_candidates, partial_candidate_bits=partial_candidate_bits,
                             candidate_output=candidate_output, disabled_length=disabled_length)


# The Python allocation path and the staged host launch share the same layout.
workspace_offsets_jit = cbd.jit(_workspace_layout)


def workspace_size(rows, tokens, candidate_columns, total_q, candidates, topk, candidate_length_elements):
    """返回 Python 侧需分配的工作区字节数。"""
    offsets = _workspace_layout(rows, tokens, candidate_columns, total_q, candidates, topk)
    if candidate_length_elements == 0:
        return offsets.candidate_output
    return offsets.disabled_length + _workspace_aligned(candidate_length_elements * 4)
