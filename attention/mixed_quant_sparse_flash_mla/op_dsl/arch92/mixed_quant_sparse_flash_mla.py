# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Ascend960DT MQSMLA for grouped FP8 (modes 1 and 2) and packed FP8/FP4 (mode 4).

The Cube tile retains 64 query heads and 128 KV tokens. One AIV computes online
softmax and updates the output for all valid head rows of the tile. The Vector cores
precompute PA byte offsets before gathering and dequantizing KV into two 32x512
UB output slots, then stage its two 256-feature panels in L1. QK and
PV each hand off one FP32 UB slot, while BF16 probabilities return in L1.
The sole V2 FP32 accumulation buffer stays live until row normalization;
the BF16 output aliases the consumed PV slot. FlashDecode reuses UB after
the global barrier.
"""

import re
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from threading import Lock
from inspect import Signature, signature
from itertools import chain, product
from types import SimpleNamespace
from typing import NamedTuple, Optional
import cannbotdsl
import torch
from cannbotdsl import aot

from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.ops.arch92 import gather_gm2ub
from cannbotdsl import dtypes
from cannbotdsl import Constexpr, Dim, ProfileSpec, TensorSpec, host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.cube import set_mmad_direction
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl import (
    MemLoc,
    Tensor,
    is_aic,
    CArray,
    datastruct,
    from_tensor,
    make_layout)
from cannbotdsl.tensor import tile_slice
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.scalar import data_barrier, load_bypass, vec_store_bypass
from cannbotdsl.ops.sync import (
    PIPE,
    cube_sync_block_wait,
    cube_sync_intra_arrive,
    cube_sync_intra_wait,
    global_sync_all,
    onchip_rewind,
    vec_sync_all,
    vec_sync_intra_arrive,
    vec_sync_intra_wait)
from cannbotdsl.ops import reg as rr

if "mask" in signature(rr.vsqueeze_and_storeunalign).parameters:
    _squeeze_begin = rr.vsqueeze_and_storeunalign_init
    _squeeze_store = rr.vsqueeze_and_storeunalign
else:
    _squeeze_begin = rr.vstore_unalign_begin

    def _squeeze_store(dst, offset, value, cursor, *, mask):
        selected = rr.vsqueeze_and_storeunalign_init(value, mask=mask)
        rr.vsqueeze_and_storeunalign(dst, offset, selected, cursor)


# Consume the existing library metadata layout (smla_metadata_common.h).
AIC_CORE_MAX_NUM = 64
FA_METADATA_SIZE = 9
FD_METADATA_SIZE = 8

FA_BN2_START_INDEX = 1
FA_M_START_INDEX = 2
FA_S2_START_INDEX = 3
FA_BN2_END_INDEX = 4
FA_M_END_INDEX = 5
FA_S2_END_INDEX = 6
FA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX = 7
FA_MAX_S2_TILES_INDEX = 8

FD_CORE_ENABLE_INDEX = 0
FD_BN2_IDX_INDEX = 1
FD_M_IDX_INDEX = 2
FD_WORKSPACE_IDX_INDEX = 3
FD_WORKSPACE_NUM_INDEX = 4
FD_M_START_INDEX = 5
FD_M_NUM_INDEX = 6

# Compile-time shape contract.
D = 512  # Logical head dimension: nope[448] followed by rope[64].
N1 = 64  # Heads per Cube tile and FD workspace slot.
MAX_Q_HEADS = 2 * N1
_SERIAL_HEAD_BUCKET = 0  # Two sequential tiles on a single MIX block.
_HEAD_BUCKETS = (N1, MAX_Q_HEADS, _SERIAL_HEAD_BUCKET)
N2 = 1  # KV heads shared by the query heads.
TILE_N = 128  # KV tokens per S2 task.

# Per-token physical layout: nope[448], rope[64], then inline BF16 scales.
# FP8 E4M3 uses one scale per 32 values: 512 data bytes + 32 scale bytes.
# FP4 E2M1 uses one scale per 16 values: 256 packed bytes + 64 scale bytes.
# The even FP4 value occupies the low nibble; inputs use uint8 byte views.
KV_ROW_BYTES_ORI = 544
KV_ROW_BYTES_CMP = 320
GROUP_QUANT_MODE_1 = 1
GROUP_QUANT_MODE_2 = 2
MIXED_QUANT_MODE = 4
GROUP_SIZE = 64
ROPE_BYTES = 2 * GROUP_SIZE
NOPE_WIDTH = D - GROUP_SIZE
GROUP_PAYLOAD_BYTES = NOPE_WIDTH + ROPE_BYTES
GROUP_ROW_BYTES = 608
PAGE_SCALE_BYTES = 8
PAGE_QUANT_ROW_BYTES = GROUP_PAYLOAD_BYTES + PAGE_SCALE_BYTES
ROW_BF16_ORI = KV_ROW_BYTES_ORI // 2  # ORI row width in BF16 elements.
SCALE_BF16_OFF_ORI = 256  # ORI scale offset in BF16 elements.
SCALE_BF16_OFF_CMP = 128  # CMP scale offset in BF16 elements.

# FD workspace: normalized O slots followed by per-slot max/sum.
# Each core stages at most two partial rows: a leading continuation and a trailing split.
_DEFER_LAST_FD_TILE = 3
_CONSISTENCY_TARGET_PARTS = 32
FD_SLOTS_PER_CORE = 2
FD_O_ELEMS = N1 * D  # FP32 output elements per slot.
FD_MS_ELEMS = 2 * N1  # FP32 max[64] and sum[64] per slot.
FD_SLOT_ELEMS = FD_O_ELEMS + FD_MS_ELEMS  # 32896 fp32 = 131584 B
FD_BYTES_PER_CORE = FD_SLOTS_PER_CORE * FD_SLOT_ELEMS * 4  # 263168
# Each outgoing scalar synchronization slot is followed by 64 FP32 maxima.
_HANDOFF_WORDS = 32 + N1
WS_BYTES_PER_CORE = FD_BYTES_PER_CORE
GROUPED_WS_BYTES_PER_CORE = FD_BYTES_PER_CORE + 4 * _HANDOFF_WORDS
_PAIR_KV_SLOTS = 3
_HSCB_KV_FAST_FLAG = 8
_HSCB_KV_READY_FLAG = 9
_HSCB_KV_RELEASE_FLAG = 10
_HSCB_COMPILATION = ContextVar("mqsmla_hscb_compilation", default=False)
_HSCB_COMPILER_LOCK = Lock()
_SHARED_V0_CREDIT_EVENT = 12
_SHARED_V0_CREDITS = 2
_KV_UNCHANGED = -2
_PAIR_KV_BYTES = _PAIR_KV_SLOTS * TILE_N * D * 2
_SHARED_KV_BYTES_PER_CORE = _PAIR_KV_BYTES // 2
_PRO_GROUPED_WS_BYTES_PER_CORE = GROUPED_WS_BYTES_PER_CORE + _SHARED_KV_BYTES_PER_CORE
# The ordinary mode-1 relay reuses one FD region per physical MIX block.
# Cache-line-isolated stats and output ready flags precede m, l and raw O.
_ONLINE_HEADER_WORDS = 32
_ONLINE_STATS = 2 * _ONLINE_HEADER_WORDS
_ONLINE_OUTPUT = _ONLINE_STATS + 2 * N1
_ONLINE_WORDS = _ONLINE_OUTPUT + FD_O_ELEMS

# FD is selected solely by runtime metadata. Partial O is written directly
# from res_o; reduction storage reuses UB after the global barrier.
_FD_NEG_INF = -1.0e38
_FD_MP_SLOTS = AIC_CORE_MAX_NUM  # One row may span every launched Cube core.

# Dequantized KV is written directly from UB to the shared L1 ring.

# Default ORI offsets; _vec0_body selects the offsets for each pool.
_ROW_BF16 = ROW_BF16_ORI  # Both input pools use the ORI 544-byte UB row stride.
_SCALE_BF16_OFF = SCALE_BF16_OFF_ORI  # ORI scale offset in the shared input layout.

_VL = 128  # BF16 vector width for dequantization.
_TILE_ROWS = TILE_N // 2  # Publish a token half for each 256-column KV landing.
_GROUP_V0_ROWS = _TILE_ROWS // 2
_V0_INPUT_DEPTH = 2  # Refill each half after V0 consumes the previous tile.
_KV_L2_PREFILL_MIN_QUERIES = 128
_GATHER_ALIGNMENT = 32
_ADDR_LANES = 64
_ADDR_ROW_CAPACITY = 512
_FILTER_CHUNK = 2048
_ADDR_PAGE_ENTRIES = 8192
_INLINE_ADDR_PAGE_ENTRIES = 128
_GROUP_INLINE_ADDR_PAGE_ENTRIES = 4096
_SHORT_PA_PAGE_TOKENS = 128
_SHORT_PA_PAGE_BITS = _SHORT_PA_PAGE_TOKENS.bit_length() - 1
_DENSE_SMALL_PAGE_TOKENS = 2
_DENSE_PREFILL_ORI_PAGE_BITS = 8
_DENSE_DECODE_PAGE_BITS = 4
_INLINE_ADDR_COLUMNS = 4 * TILE_N
# A row of candidates and its compacted byte offsets stay in UB until gather.
_INLINE_CMP_CAPACITY = 2 * _INLINE_ADDR_COLUMNS
_SHARED_CMP_CAPACITY = _INLINE_CMP_CAPACITY + TILE_N
_WHOLE_ROW_GRID = 2
_WHOLE_ROW_BATCHES_PER_CORE = 4
_WHOLE_ROW_QUERIES_PER_CORE = 8
_BYTE_OFFSET_LOW_MASK = (1 << 32) - 1
_INLINE_OFFSET_SPAN = 1 << 31
_NZ_ROW = 16
_NZ_PAD_ROWS = _TILE_ROWS + 1
_NZ_CHUNK = _NZ_PAD_ROWS * _NZ_ROW
TILE = 128
D_TILES = D // TILE  # Four 128-column chunks: QK reduction / PV output.
_KV_FEATURES = D // 2

# L1 per AIC: KV 384 KiB + Q 112 KiB + P 16 KiB = 512 KiB.
# KV slots remain live through QK and PV; Q slots remain live for a query.
_KV_RING = 3  # KV slots shared by QK and PV.

_KV_NUM_PER_LOOP = 128
_TILE_SIZE = 64
_COMBINE_DIM = _ROW_BF16 * 2

# Rank contracts and hardware limits (not tensor data values).
_MAX_PA_BLOCK_SIZE = 1024
# OpKit discovers exports with a symbolic torch module.
_FLOAT32_MAX = float.fromhex("0x1.fffffep+127")


def _i64(gm, *idx):
    raw = gm[idx] if len(idx) > 1 else gm[idx[0]]
    # Extend int32 GM indices to int64 before physical-address multiplication.
    return dtypes.int64(raw)


@jit
def _copy_kv_address_input(dst, src, first, width):
    flat = src.view(src.shape[0] * src.shape[1])
    mem_copy(from_tensor(dst, layout=make_layout((1, width))), flat[first : first + width,].view(1, width))


@jit
def _query_batch(cu_q, row, seq):
    if const_expr(cu_q is None):
        return row // seq
    # Grouped BSND binds only the prefix shape. Never load its placeholder.
    batch = dtypes.int64(0)
    if seq > 0:
        batch = row // seq
    else:
        lo, hi = 0, cu_q.shape[-1] - 1
        while lo < hi:
            mid = (lo + hi) // 2
            take = _query_start(cu_q, 0, mid + 1) <= row
            lo = mid + 1 if take else lo
            hi = hi if take else mid
        batch = lo
    return batch


def _pa_page_lanes(indices, columns, reciprocal, page_size, mask, first_column):
    lanes = rr.varange(first_column, dtypes.int32)
    lanes = rr.vmins(lanes, dtypes.int32(columns - 1), mask=mask)
    index = rr.vgather(indices, rr.vreinterpret(lanes, dtypes.uint32), mask=mask)
    return index, _pa_page(index, reciprocal, page_size, mask)


def _pa_page(index, reciprocal, page_size, mask):
    # With floor((2**32 - 1) / page_size), mulhi gives the quotient or one less.
    _, estimate = rr.vmull(
        rr.vreinterpret(index, dtypes.uint32),
        rr.vdups(reciprocal, dtypes.uint32),
        dtypes.uint32,
        mask=mask)
    page = rr.vreinterpret(estimate, dtypes.int32)
    remainder = rr.vsub(index, rr.vmuls(page, page_size, mask=mask), mask=mask)
    page = rr.vselect(rr.vadds(page, 1, mask=mask), page, cond_mask=rr.vges(remainder, page_size, mask=mask))
    return page


def _pa_stride_words(page_stride, wide):
    low = rr.vdups(dtypes.uint32(page_stride & _BYTE_OFFSET_LOW_MASK), dtypes.uint32)
    high = None
    if const_expr(wide):
        high = rr.vdups(dtypes.uint32(page_stride >> 32), dtypes.uint32)
    return low, high


def _emit_pa_offset_chunk(
    pages, indices, offsets, columns, reciprocal, layout, mask, col, stride_words=None):
    page_size, row_bytes, page_stride, wide = layout
    index, page = _pa_page_lanes(indices, columns, reciprocal, page_size, mask, col)
    resolved = rr.vgather(pages, rr.vreinterpret(page, dtypes.uint32), mask=mask)
    if const_expr(stride_words is None):
        stride_words = _pa_stride_words(page_stride, wide)
    lower, upper = _pa_offset_words(index, page, resolved, page_size, row_bytes, mask, stride_words)
    rr.vstore(offsets, 2 * col, lower, mask)
    rr.vstore(offsets, 2 * col + _ADDR_LANES, upper, mask)


def _pa_offset_words(index, page, resolved, page_size, row_bytes, mask, stride_words):
    physical_page = rr.vreinterpret(resolved, dtypes.uint32)
    slot = rr.vsub(index, rr.vmuls(page, page_size, mask=mask), mask=mask)
    slot_bytes = rr.vreinterpret(rr.vmuls(slot, row_bytes, mask=mask), dtypes.uint32)
    stride_low, stride_high = stride_words
    if const_expr(stride_high is None):
        low = rr.vadd(rr.vmul(physical_page, stride_low, mask=mask), slot_bytes, mask=mask)
        high = rr.vdups(0, dtypes.uint32)
    else:
        low, high = rr.vmull(physical_page, stride_low, dtypes.uint32, mask=mask)
        carry, low = rr.vaddco(low, slot_bytes, mask=mask)
        _, high = rr.vaddc(high, rr.vmul(physical_page, stride_high, mask=mask), carry, mask=mask)
    return rr.vinterleave(low, high)


@jit
def _emit_pa_offsets(
    pages, indices, offsets, columns, reciprocal, page_size, page_stride,
    row_bytes, wide, padded=None):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        layout = (page_size, row_bytes, page_stride, wide)
        if const_expr(padded is None):
            _emit_pa_offset_chunk(pages, indices, offsets, columns, reciprocal, layout, mask, 0)
        else:
            stride_words = _pa_stride_words(page_stride, wide)
            for col in cannbotdsl.range(dtypes.int32(0), dtypes.int32(padded), dtypes.int32(_ADDR_LANES), unroll=1):
                _emit_pa_offset_chunk(
                    pages, indices, offsets, columns, reciprocal, layout, mask, col, stride_words)


@jit
def _compute_pa_offsets(
    pages,
    indices,
    offsets,
    columns,
    reciprocal,
    page_size,
    page_stride,
    row_bytes,
    wide):
    if wide:
        _emit_pa_offsets(
            pages,
            indices,
            offsets,
            columns,
            reciprocal,
            page_size,
            page_stride,
            row_bytes,
            True)
    else:
        _emit_pa_offsets(
            pages,
            indices,
            offsets,
            columns,
            reciprocal,
            page_size,
            page_stride,
            row_bytes,
            False)


def _short_pa_bytes(pages, sparse, page_stride, row_bytes, mask, page_bits=_SHORT_PA_PAGE_BITS):
    index = rr.vreinterpret(sparse, dtypes.uint32)
    page = rr.vshr(index, page_bits, mask=mask)
    physical = rr.vreinterpret(rr.vgather(pages, page, mask=mask), dtypes.uint32)
    slot = rr.vbitwise_and(index, rr.vdups((1 << page_bits) - 1, dtypes.uint32), mask=mask)
    return rr.vadd(
        rr.vmuls(physical, dtypes.uint32(page_stride), mask=mask),
        rr.vmuls(slot, dtypes.uint32(row_bytes), mask=mask),
        mask=mask)


@jit
def _emit_short_pa_row(
    pages,
    indices,
    offsets,
    length,
    padded,
    page_stride,
    row_bytes,
    wide=True,
    page_bits=_SHORT_PA_PAGE_BITS):
    full_cols = dtypes.int32(length // _ADDR_LANES * _ADDR_LANES)
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        lanes = rr.varange(0, dtypes.uint32)
        if const_expr(wide):
            for col in cannbotdsl.range(dtypes.int32(0), dtypes.int32(padded), dtypes.int32(_ADDR_LANES), unroll=1):
                src = rr.vmins(rr.vadds(lanes, col, mask=mask), dtypes.uint32(length - 1), mask=mask)
                sparse = rr.vgather(indices, src, mask=mask)
                byte = _short_pa_bytes(
                    pages, sparse, page_stride, row_bytes, mask, page_bits)
                lower, upper = rr.vinterleave(byte, rr.vdups(0, dtypes.uint32))
                rr.vstore(offsets, 2 * col, lower, mask)
                rr.vstore(offsets, 2 * col + _ADDR_LANES, upper, mask)
        else:
            for col in cannbotdsl.range(dtypes.int32(0), full_cols, dtypes.int32(_ADDR_LANES), unroll=1):
                byte = _short_pa_bytes(
                    pages,
                    rr.vload(indices, col),
                    page_stride,
                    row_bytes,
                    mask,
                    page_bits)
                rr.vstore(offsets, col, byte, mask)
            for col in cannbotdsl.range(full_cols, dtypes.int32(padded), dtypes.int32(_ADDR_LANES), unroll=1):
                src = rr.vmins(rr.vadds(lanes, col, mask=mask), dtypes.uint32(length - 1), mask=mask)
                sparse = rr.vgather(indices, src, mask=mask)
                byte = _short_pa_bytes(
                    pages, sparse, page_stride, row_bytes, mask, page_bits)
                rr.vstore(offsets, col, byte, mask)


@jit
def _try_full_cmp64(pages, indices, offsets, stats, limit, stop, last_page, row_bytes):
    # Use a bounded lookup even for negative and out-of-range candidates.
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        zero = rr.vdups(0, dtypes.int32)
        one = rr.vdups(1, dtypes.int32)
        counts = rr.vdups(0, dtypes.int32)
        for col in cannbotdsl.range(dtypes.int32(0), limit, dtypes.int32(_ADDR_LANES), unroll=4):
            index = rr.vreinterpret(rr.vload(indices, col), dtypes.uint32)
            page = rr.vshr(index, 6, mask=mask)
            safe = rr.vmins(page, last_page, mask=mask)
            physical = rr.vgather(pages, safe, mask=mask)
            valid = rr.mask_and(rr.vlts(index, stop, mask=mask), rr.vges(physical, 0, mask=mask), exec_mask=mask)
            counts = rr.vadd(counts, rr.vselect(one, zero, cond_mask=valid), mask=mask)
            slot = rr.vbitwise_and(index, rr.vdups(63, dtypes.uint32), mask=mask)
            token = rr.vadd(rr.vshl(rr.vreinterpret(physical, dtypes.uint32), 6, mask=mask), slot, mask=mask)
            lo, hi = rr.vmull(token, rr.vdups(row_bytes, dtypes.uint32), dtypes.uint32, mask=mask)
            lower, upper = rr.vinterleave(lo, hi)
            rr.vstore(offsets, 2 * col, lower, mask)
            rr.vstore(offsets, 2 * col + _ADDR_LANES, upper, mask)
        rr.vstore_first(stats, 0, rr.vreduce_sum(counts, mask=mask))


@jit
def _filter_cmp_chunk(
    pages, candidates, selected, stats, length, stop, reciprocal, page_size, page_count,
    pool=None):
    page_stride = dtypes.int64(pool.stride[0]) if const_expr(pool is not None) else None
    row_bytes = pool.shape[3] if const_expr(pool is not None) else None
    # Carry the first terminator across VF iterations. Positive causal holes
    # and absent pages remove only their own lanes, preserving top-k order.
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        zero = rr.vdups(0, dtypes.int32)
        one = rr.vdups(1, dtypes.int32)
        end = rr.vdups(length, dtypes.int32)
        counts = rr.vdups(0, dtypes.int32)
        cursor = _squeeze_begin(selected)
        stride_words = None
        if const_expr(pool is not None):
            stride_words = _pa_stride_words(page_stride, True)
        for col in cannbotdsl.range(dtypes.int32(0), length, dtypes.int32(_ADDR_LANES), unroll=1):
            token = rr.vload(candidates, col)
            pos = rr.varange(col, dtypes.int32)
            neg = rr.vselect(pos, end, cond_mask=rr.vlts(token, 0, mask=mask))
            end = rr.vmin(end, rr.vdup(rr.vreduce_min(neg, mask=mask), mask=mask), mask=mask)
            valid = rr.mask_and(rr.vlt(pos, end, mask=mask), rr.vlts(token, stop, mask=mask), exec_mask=mask)
            keep = valid
            if const_expr(pages is not None):
                # A sentinel or future token must never become a page-table index.
                page = _pa_page(rr.vselect(token, zero, cond_mask=valid), reciprocal, page_size, mask)
                valid = rr.mask_and(valid, rr.vlts(page, page_count, mask=mask), exec_mask=mask)
                safe = rr.vselect(page, zero, cond_mask=valid)
                physical = rr.vgather(pages, rr.vreinterpret(safe, dtypes.uint32), mask=mask)
                keep = rr.mask_and(valid, rr.vges(physical, 0, mask=mask), exec_mask=mask)
                if const_expr(pool is None):
                    _squeeze_store(selected, 0, token, cursor, mask=keep)
                else:
                    # Duplicate each predicate so the low and high words of a
                    # byte offset are always retained or discarded together.
                    lower, upper = _pa_offset_words(token, page, physical, page_size, row_bytes, mask, stride_words)
                    _squeeze_store(selected, 0, lower, cursor, mask=rr.vmask_interleave_v2(keep, keep, part="low"))
                    _squeeze_store(selected, 0, upper, cursor, mask=rr.vmask_interleave_v2(keep, keep, part="high"))
            else:
                _squeeze_store(selected, 0, token, cursor, mask=keep)
            counts = rr.vadd(counts, rr.vselect(one, zero, cond_mask=keep), mask=mask)
        rr.vsqueeze_and_storeunalign_finalize(selected, 0, cursor)
        rr.vstore_first(stats, 0, rr.vreduce_sum(counts, mask=mask))
        if const_expr(pool is None):
            rr.vstore_first(stats, 1, end)


@jit
def _tnd_cmp_offsets(selected, offsets, kept, padded, base, row_bytes):
    # The TND prefix and logical token fit in int32, but byte offsets may
    # exceed 4 GiB. Keep both product words and repeat the last valid lane.
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        lanes = rr.varange(0, dtypes.uint32)
        stride = rr.vdups(dtypes.uint32(row_bytes), dtypes.uint32)
        for col in cannbotdsl.range(dtypes.int32(0), padded, dtypes.int32(_ADDR_LANES), unroll=1):
            src = rr.vmins(rr.vadds(lanes, col, mask=mask), kept - dtypes.uint32(1), mask=mask)
            token = rr.vreinterpret(rr.vgather(selected, src, mask=mask), dtypes.uint32)
            absolute = rr.vadds(token, base, mask=mask)
            low, high = rr.vmull(absolute, stride, dtypes.uint32, mask=mask)
            lower, upper = rr.vinterleave(low, high)
            rr.vstore(offsets, 2 * col, lower, mask)
            rr.vstore(offsets, 2 * col + _ADDR_LANES, upper, mask)


def _filtered_indices(offsets):
    # Reuse the offset workspace ABI. The final int64 is the row count.
    return from_tensor(offsets, dtype=dtypes.int32, layout=make_layout((offsets.shape[0], 2 * offsets.shape[1])))


@jit
def _valid_sparse_prefix(indices, row, width):
    # A negative index terminates the row even if later columns are nonnegative.
    col = dtypes.int64(0)
    while col < width:
        if _i64(indices, row, col) < 0:
            width = col
        else:
            col = col + 1
    return width


@jit
def _precompute_pa_pool(pool, table, indices, lengths, out, query, scratch, rows, used, has_used):
    cu_q, seq = query.cu_q, query.seq
    seqused_q, has_seqused_q = query.used, query.has_used
    pages, index_ub, offset_ub = scratch.pages, scratch.indices, scratch.offsets
    start, end, first_row = rows.start, rows.end, rows.first
    table_width = table.shape[1]
    page_stride = dtypes.int64(pool.stride[0])
    row_bytes = pool.shape[3]
    page_size = dtypes.int32(pool.shape[1])
    reciprocal = dtypes.uint32(dtypes.int64(_BYTE_OFFSET_LOW_MASK) // pool.shape[1])
    span = (dtypes.int64(pool.shape[0]) - 1) * page_stride + pool.shape[1] * row_bytes
    offset_words = from_tensor(offset_ub, layout=make_layout((2 * _ADDR_ROW_CAPACITY,)), dtype=dtypes.uint32)
    if start < end:
        batch = _query_batch(cu_q, start, seq)
        while start < end:
            batch_end = _query_start(cu_q, seq, batch + 1)
            active_end = min(end, batch_end)
            if has_seqused_q != 0:
                active_end = min(active_end, _query_start(cu_q, seq, batch) + _i64(seqused_q, batch))
            if start < active_end:
                # Empty sparse batches have no consumer for the page-table DMA.
                pages_loaded = dtypes.int32(0)
                for row in range(start, active_end):
                    length = min(indices.shape[1], _i64(lengths, row))
                    if const_expr(used is not None):
                        if has_used != 0:
                            length = min(length, _i64(used, batch))
                    length = _valid_sparse_prefix(indices, row, length)
                    if length > 0:
                        if pages_loaded == 0:
                            _copy_kv_address_input(pages, table, batch * table_width, table_width)
                            pages_loaded = dtypes.int32(1)
                        output_row = row - first_row
                        padded = (length + TILE_N - 1) // TILE_N * TILE_N
                        if (
                            page_size == _SHORT_PA_PAGE_TOKENS
                            and span <= (1 << 32)
                            and padded <= _ADDR_ROW_CAPACITY):
                            # One index DMA, VF and offset write per short sparse row.
                            _copy_kv_address_input(index_ub, indices, row * indices.shape[1], length)
                            _emit_short_pa_row(
                                pages,
                                index_ub,
                                offset_words,
                                length,
                                padded,
                                page_stride,
                                row_bytes)
                            mem_copy(
                                out[output_row : output_row + 1, 0:padded],
                                offset_ub.view(1, _ADDR_ROW_CAPACITY)[None, 0:padded])
                        else:
                            for col in range(0, padded, _ADDR_LANES):
                                # A padded half repeats the last valid sparse index.
                                first = min(col, length - 1)
                                columns = min(_ADDR_LANES, length - first)
                                _copy_kv_address_input(index_ub, indices, row * indices.shape[1] + first, columns)
                                _compute_pa_offsets(
                                    pages,
                                    index_ub,
                                    offset_words,
                                    columns,
                                    reciprocal,
                                    page_size,
                                    page_stride,
                                    row_bytes,
                                    span > 1 << 32)
                                mem_copy(
                                    out[
                                        output_row : output_row + 1,
                                        col : col + _ADDR_LANES],
                                    offset_ub.view(1, _ADDR_ROW_CAPACITY)[
                                        None, 0:_ADDR_LANES])
            start = batch_end
            batch = batch + 1


class Matmul:
    """Load Q/KV into L1, compute QK and PV, and send results through FIXPIPE.

    Q uses two 64×384 slots and a shared 64×128 feature tail.
    Each KV feature half has three [128,256] slots, live through QK and PV.
    C1/C2 share four L0A and two L0B slots. QK has one [64,128]
    accumulator; PV has four independent [64,128] accumulators.
    """

    def __init__(
        self,
        tile_cube_m,
        tile_n,
        full_heads=True,
        kv_slots=_KV_RING,
        cached_fd=False,
        defer_last_tile=False,
        shared_v0=False):
        self.full_heads = full_heads
        self.tile_cube_m = tile_cube_m
        self.tile_n = tile_n
        self.tile_d = D

        self.q_l1 = [
            Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((tile_cube_m, width)), data_format="nz")
            for width in (384, 384, 128)]
        if const_expr(cached_fd):
            if const_expr(shared_v0):
                self.shared_cached_kv = [
                    Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((tile_n, _KV_FEATURES)), data_format="nz")
                    for _ in range(2)]
            else:
                self.cached_kv = [
                    [
                        RingBuffer(
                            MemLoc.L1,
                            dtypes.bfloat16,
                            make_layout((tile_n, _KV_FEATURES)),
                            data_format="nz",
                            depth=1)
                        for _ in range(2)]
                    for _ in range(2 if defer_last_tile else 1)]
        else:
            self.kv_l1 = [
                RingBuffer(
                    MemLoc.L1,
                    dtypes.bfloat16,
                    make_layout((tile_n, _KV_FEATURES)),
                    data_format="nz",
                    depth=kv_slots)
                for _ in range(2)]
        self.p_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((tile_n, tile_cube_m)), depth=1)
        a_layout = make_layout((tile_cube_m, TILE))
        a_physical = make_layout((TILE // 16, tile_cube_m // 16, 16, 16), stride=(tile_cube_m * 16, 256, 16, 1))
        k_layout = make_layout((tile_n, TILE))
        k_physical = make_layout((TILE // 16, tile_n // 16, 16, 16), stride=(tile_n * 16, 256, 16, 1))
        self.l0a_k = [
            Buffer(
                MemLoc.L0A,
                dtypes.bfloat16,
                k_layout,
                data_format="nz",
                physical_layout=k_physical)
            for _ in range(2)]
        # PV reuses the first K input bank after both QK panels have retired.
        self.l0a_pv = from_tensor(self.l0a_k[0], layout=a_layout, physical_layout=a_physical, data_format="nz")
        self.l0b = [
            Buffer(MemLoc.L0B, dtypes.bfloat16, make_layout((tile_n, TILE)), data_format="nz")
            for _ in range(2)]
        q_layout = make_layout((tile_cube_m, TILE))
        self.l0b_q = [
            from_tensor(bank, layout=q_layout, data_format="nz")
            for bank in self.l0b]
        self.l0c_pv = [
            Buffer(MemLoc.L0C, dtypes.float32, make_layout((tile_cube_m, 128)))
            for _ in range(4)]
        score_shape = (tile_n, tile_cube_m)
        self.l0c_qk = Buffer(MemLoc.L0C, dtypes.float32, make_layout(score_shape))

    @jit
    def load_q_wide(self, q_tile_gm, job, load_d_tail):
        q = q_tile_gm.view(q_tile_gm.shape[1], self.tile_d)
        q_l1 = self.q_l1[0]
        start, width = 0, 384
        if const_expr(load_d_tail):
            q_l1 = self.q_l1[2]
            start, width = 384, 128
        elif job % 2 != 0:
            q_l1 = self.q_l1[1]
        if const_expr(self.full_heads):
            mem_copy(q_l1, q[None, start : start + width], copy_options(l2_cache_ctl=4))
        else:
            rows = q.shape[0]
            mem_copy(q_l1[0:rows, None], q[0:rows, start : start + width], copy_options(l2_cache_ctl=4))

    @jit
    def bmm1_fanout_q(self, job, kv_l1, tokens=None):
        set_mmad_direction("n")
        rows = self.tile_cube_m
        q_l1 = self.q_l1[0]
        if job % 2 != 0:
            q_l1 = self.q_l1[1]
        score = self.l0c_qk
        if const_expr(tokens is not None):
            score = from_tensor(score, layout=make_layout((tokens, rows)))
        for col in range_constexpr(D_TILES):
            q_tile = (
                self.q_l1[2]
                if const_expr(col == 3)
                else tile_slice(q_l1, (rows, TILE), (0, col)))
            k_tile = tile_slice(kv_l1[col // 2], (self.tile_n, TILE), (0, col % 2))
            a_slot, b_slot = self.l0a_k[col % 2], self.l0b_q[col % 2]
            if const_expr(tokens is not None):
                a_slot = from_tensor(a_slot, layout=make_layout((tokens, TILE)), data_format="nz")
                k_tile = k_tile[0:tokens, None]
            mem_copy(b_slot, q_tile)
            mem_copy(a_slot, k_tile)
            matmul(
                score,
                a_slot,
                b_slot,
                init=(col == 0),
                unit_flag=3 if col == 3 else 2)

    def store_s(self, buf_score, tokens=None):
        score = self.l0c_qk
        if const_expr(tokens is not None):
            layout = make_layout((tokens, self.tile_cube_m))
            score = from_tensor(score, layout=layout)
            buf_score = from_tensor(buf_score, layout=layout, data_format="nd")
        mem_copy(buf_score, score, options=copy_options(unit_flag=3))

    @jit
    def compute_pv_fanout(self, p_l1, result_channel, kv_l1, first, tokens=None):
        set_mmad_direction("n")
        a_slot = self.l0a_pv
        dynamic_tokens = tokens is not None
        if const_expr(dynamic_tokens):
            shape = (tokens, self.tile_cube_m)
            p_l1 = from_tensor(p_l1, layout=make_layout(shape))
            a_slot = a_slot[None, 0:tokens]
        else:
            tokens = self.tile_n
        mem_copy(a_slot, p_l1.permute(1, 0))
        for col in range_constexpr(D_TILES):
            b_slot = from_tensor(self.l0b[col % 2], layout=make_layout((TILE, tokens)), data_format="nz")
            part = tile_slice(kv_l1[col // 2], (self.tile_n, TILE), (0, col % 2))
            if const_expr(dynamic_tokens):
                part = part[0:tokens, None]
            mem_copy(b_slot, part.permute(1, 0))
            matmul(self.l0c_pv[col], a_slot, b_slot, init=True, unit_flag=0)

        for half in range_constexpr(2):
            slot = result_channel.next_write()
            result_rows = half if first == 1 else 2
            result = tile_slice(slot, (self.tile_cube_m, 256), (result_rows, 0))
            for lane in range_constexpr(D_TILES // 2):
                col = half * (D_TILES // 2) + lane
                mem_copy(
                    tile_slice(result, (self.tile_cube_m, TILE), (0, lane)),
                    self.l0c_pv[col],
                    options=copy_options(unit_flag=0))


class Vector:
    """Compute online softmax and output accumulation for one query tile of up to 64 heads.

    For old state (m,l,o) and scaled scores s:
      m_new = max(m, max(s)); alpha = exp(m-m_new); p = exp(s-m_new).
      l_new = alpha*l + sum(p); o_new = alpha*o + BF16(p) @ KV.
    Only valid columns contribute to max, exponent/P and denominator.
    Sinks seed (m=sink,l=1,o=0) without a value contribution. Final output is
    BF16(o/l), with LSE=log(l)+m. A zero sink still contributes exp(0)=1.
    Double-buffer max/sum by nonempty query and alpha by tick.
    Both 256-column output halves use the same per-head state.
    """

    def __init__(
        self,
        tile_vec_m,
        tile_n,
        full_heads=True,
        num_heads=64,
        has_sinks=True,
        quant_mode=MIXED_QUANT_MODE,
        paired_p=False,
        short_tiles=False,
        p_storage=None):
        self.has_sinks = has_sinks
        self.full_heads = full_heads
        self.num_heads = num_heads
        self.paired_p = paired_p
        self.grouped_inline = quant_mode == GROUP_QUANT_MODE_1
        # Mode 4 keeps sink-only LSE for empty rows. TND padding is zeroed separately.
        self.zero_empty_lse = quant_mode != MIXED_QUANT_MODE
        self.short_tiles = short_tiles
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n
        self.tile_d = D

        # Double-buffer max/sum by query and exp by task tick.
        self.sm_max_tb = [
            Buffer(MemLoc.UB, dtypes.float32, make_layout((tile_vec_m, 1)))
            for _ in range(2)]
        self.sm_sum_tb = [
            Buffer(MemLoc.UB, dtypes.float32, make_layout((tile_vec_m, 1)))
            for _ in range(2)]
        self.sm_exp_tb = [
            Buffer(MemLoc.UB, dtypes.float32, make_layout((tile_vec_m, 1)))
            for _ in range(2)]
        p_elems = (tile_n + 1) * tile_vec_m
        if const_expr(self.paired_p):
            p_elems = (tile_n + 2) * tile_vec_m
        if const_expr(p_storage is None):
            self.p_out = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((p_elems,)))
        else:
            self.p_out = from_tensor(p_storage, layout=make_layout((p_elems,)), data_format="nd")
        # Partial weights are needed only after the main-loop rewind.
        self.fd_mp_tb = []

        self.lse_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((tile_vec_m, 1)))
        self.output_reciprocal = Buffer(MemLoc.UB, dtypes.float32, make_layout((tile_vec_m, 1)))
        # Main-loop output views are bound independently for each 256-column half.

        self.sinks_ub = (
            Buffer(MemLoc.UB, dtypes.float32, make_layout((1, tile_vec_m)))
            if has_sinks
            else None)

    def bind_result(self, accumulator, partial):
        self.accumulator = accumulator
        self.partial = partial
        self.packed_output = from_tensor(
            partial,
            layout=make_layout((self.tile_vec_m, 256), stride=(512, 1)),
            dtype=dtypes.bfloat16)

    @jit
    def softmax_rest_full(
        self,
        job,
        tile,
        scale,
        first,
        all_valid,
        buf_score,
        valid_tile_kv_rows,
        has_sink):
        if const_expr(all_valid and self.paired_p):
            self._softmax_dn(
                job,
                tile,
                scale,
                first,
                buf_score,
                self.tile_n,
                has_sink,
                None,
                True)
        else:
            self._softmax_dn(
                job,
                tile,
                scale,
                first,
                buf_score,
                valid_tile_kv_rows,
                has_sink)

    @jit
    def prefix_peak_dn(self, tile, scores, scaled, scale, valid):
        state = self.sm_max_tb[0]
        tile_peak = self.sm_exp_tb[tile]
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            if const_expr(tile == 0):
                peak = rr.vdups(-_FLOAT32_MAX, dtypes.float32)
                if const_expr(self.has_sinks):
                    peak, _ = self._initial_sink_peak(mask)
            else:
                peak = rr.vload(state, 0)
            even_end = dtypes.int32(valid) // 2 * 2
            even, odd = peak, peak
            for token in cannbotdsl.range(dtypes.int32(0), even_end, dtypes.int32(2), unroll=1):
                left = rr.vmuls(rr.vload(scores, token * self.tile_vec_m), scale, mask=mask)
                right = rr.vmuls(rr.vload(scores, (token + 1) * self.tile_vec_m), scale, mask=mask)
                rr.vstore(scaled, token * self.tile_vec_m, left, mask)
                rr.vstore(scaled, (token + 1) * self.tile_vec_m, right, mask)
                even = rr.vmax(even, left, mask=mask)
                odd = rr.vmax(odd, right, mask=mask)
            peak = rr.vmax(even, odd, mask=mask)
            if even_end < dtypes.int32(valid):
                last = rr.vmuls(rr.vload(scores, even_end * self.tile_vec_m), scale, mask=mask)
                rr.vstore(scaled, even_end * self.tile_vec_m, last, mask)
                peak = rr.vmax(peak, last, mask=mask)
            rr.vmem_bar("vld_vst")
            rr.vstore(state, 0, peak, mask)
            rr.vstore(tile_peak, 0, peak, mask)

    @jit
    def seed_cached_prefix(self, peaks, first, count):
        # P is produced only after the preceding shard maxima have been read.
        history = from_tensor(self.p_out, layout=make_layout((_FD_MP_SLOTS, N1)), dtype=dtypes.float32)
        mem_copy(history[0:count, None], peaks[first : first + count, None])
        target = self.sm_max_tb[0]
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            peak = rr.vload(history, 0)
            for part in cannbotdsl.range(dtypes.int32(1), dtypes.int32(count), dtypes.int32(1), unroll=1):
                peak = rr.vmax(peak, rr.vload(history, part * N1), mask=mask)
            rr.vstore(target, 0, peak, mask)
        self.reset_partial_sum(0)

    @jit
    def _softmax_dn(
        self,
        job,
        tile,
        scale,
        first,
        scores,
        valid,
        has_sink,
        cached_peak=None,
        paired=False):
        buf_p = self.p_out
        sm_max = self.sm_max_tb[job % 2]
        sm_sum = self.sm_sum_tb[job % 2]
        sm_exp = self.sm_exp_tb[tile % 2]
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            half_mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=16)
            neg_inf = rr.vreinterpret(rr.vdups(0xFF800000, dtypes.uint32), dtypes.float32)
            zero = rr.vdups(0.0, dtypes.float32)
            if const_expr(first and has_sink):
                old_max, neg = self._initial_sink_peak(mask)
                old_sum = rr.vdups(1.0, dtypes.float32)
                old_sum = rr.vdups(
                    0.0, dtypes.float32, mask=neg, mode="merging", merge=old_sum)
            elif const_expr(first):
                old_max = (
                    rr.vdups(-_FLOAT32_MAX, dtypes.float32)
                    if const_expr(self.has_sinks)
                    else neg_inf)
                old_sum = zero
            else:
                old_max = rr.vload(sm_max, 0)
                old_sum = rr.vload(sm_sum, 0)

            if const_expr(first and self.grouped_inline and not paired):
                # An entirely filtered row with no ORI has zero O and LSE.
                # A neutral denominator also avoids exp(-inf - -inf).
                if valid == 0:
                    old_max = zero
                    old_sum = rr.vdups(1.0, dtypes.float32)
            even_end = dtypes.int32(valid) // 2 * 2
            if const_expr(cached_peak is not None):
                peak = rr.vmax(old_max, rr.vload(cached_peak, 0), mask=mask)
            else:
                if const_expr(self.paired_p):
                    peak = old_max
                    if 0.0 < scale <= _FLOAT32_MAX:
                        tile_peak = self._dn_tile_peak(scores, valid, even_end, scale, neg_inf, mask, True)
                        peak = rr.vmax(old_max, tile_peak, mask=mask)
                    else:
                        peak = self._dn_tile_peak(scores, valid, even_end, scale, old_max, mask, False)
                else:
                    peak = self._dn_tile_peak(scores, valid, even_end, scale, old_max, mask, False)

            even_sum, odd_sum = zero, zero
            if const_expr(paired):
                both_heads = rr.full_mask(elem_bits=16)
                half = self.tile_n // 2
                for token in cannbotdsl.range(dtypes.int32(0), dtypes.int32(half), dtypes.int32(1), unroll=1):
                    left = rr.vmuls(rr.vload(scores, token * self.tile_vec_m), scale, mask=mask)
                    right = rr.vmuls(rr.vload(scores, (token + half) * self.tile_vec_m), scale, mask=mask)
                    p0 = rr.vexp_sub(left, peak, mask=mask)
                    p1 = rr.vexp_sub(right, peak, mask=mask)
                    even_sum = rr.vadd(even_sum, p0, mask=mask)
                    odd_sum = rr.vadd(odd_sum, p1, mask=mask)
                    a = rr.vcast(
                        p0,
                        dtypes.bfloat16,
                        mask=mask,
                        rounding="rn",
                        reg_layout=rr.RegLayout.ZERO)
                    b = rr.vcast(
                        p1,
                        dtypes.bfloat16,
                        mask=mask,
                        rounding="rn",
                        reg_layout=rr.RegLayout.ZERO)
                    both, _ = rr.vdeinterleave(a, b)
                    rr.vstore_strided(
                        buf_p,
                        token * _NZ_ROW,
                        both,
                        both_heads,
                        block_stride=half + 1,
                        repeat_stride=0)
            else:
                for token in cannbotdsl.range(dtypes.int32(0), even_end, dtypes.int32(2), unroll=1):
                    left = rr.vload(scores, token * self.tile_vec_m)
                    right = rr.vload(scores, (token + 1) * self.tile_vec_m)
                    if const_expr(cached_peak is None):
                        left = rr.vmuls(left, scale, mask=mask)
                        right = rr.vmuls(right, scale, mask=mask)
                    even = rr.vexp_sub(left, peak, mask=mask)
                    odd = rr.vexp_sub(right, peak, mask=mask)
                    even_sum = rr.vadd(even_sum, even, mask=mask)
                    odd_sum = rr.vadd(odd_sum, odd, mask=mask)
                    self._store_dn_probability(buf_p, token, even, mask, half_mask)
                    self._store_dn_probability(buf_p, token + 1, odd, mask, half_mask)
            if dtypes.int32(valid) != even_end:
                left = rr.vload(scores, even_end * self.tile_vec_m)
                if const_expr(cached_peak is None):
                    left = rr.vmuls(left, scale, mask=mask)
                probability = rr.vexp_sub(left, peak, mask=mask)
                even_sum = rr.vadd(even_sum, probability, mask=mask)
                self._store_dn_probability(
                    buf_p, even_end, probability, mask, half_mask)
            tile_sum = rr.vadd(even_sum, odd_sum, mask=mask)
            zero_bf16 = rr.vdups(0.0, dtypes.bfloat16)
            padded = dtypes.int32(self.tile_n)
            if const_expr(self.short_tiles):
                if dtypes.int32(valid) <= _TILE_ROWS:
                    padded = dtypes.int32(_TILE_ROWS)
            for token in cannbotdsl.range(dtypes.int32(valid), padded, dtypes.int32(1), unroll=1):
                rr.vstore_strided(
                    buf_p,
                    token * _NZ_ROW,
                    zero_bf16,
                    half_mask,
                    block_stride=self.tile_n + 1,
                    repeat_stride=0)
            if const_expr(not first or has_sink or not self.has_sinks):
                alpha = rr.vexp_sub(old_max, peak, mask=mask)
                rr.vstore(sm_exp, 0, alpha, mask)
                tile_sum = rr.vmadd(old_sum, alpha, tile_sum, mask=mask)
            rr.vmem_bar("vld_vst")
            rr.vstore(sm_max, 0, peak, mask)
            rr.vstore(sm_sum, 0, tile_sum, mask)

    def _initial_sink_peak(self, mask):
        sink = rr.vload(self.sinks_ub)
        neg = rr.veqs(rr.vreinterpret(sink, dtypes.uint32), 0xFF800000, mask=mask)
        pos = rr.veqs(rr.vreinterpret(sink, dtypes.uint32), 0x7F800000, mask=mask)
        peak = rr.vdups(
            -_FLOAT32_MAX, dtypes.float32, mask=neg, mode="merging", merge=sink)
        peak = rr.vdups(
            _FLOAT32_MAX, dtypes.float32, mask=pos, mode="merging", merge=peak)
        return peak, neg

    @jit
    def _dn_tile_peak(self, scores, valid, even_end, scale, start, mask, scale_after):
        even_max, odd_max = start, start
        for token in cannbotdsl.range(dtypes.int32(0), even_end, dtypes.int32(2), unroll=1):
            left = rr.vload(scores, token * self.tile_vec_m)
            right = rr.vload(scores, (token + 1) * self.tile_vec_m)
            if const_expr(not scale_after):
                left = rr.vmuls(left, scale, mask=mask)
                right = rr.vmuls(right, scale, mask=mask)
            even_max = rr.vmax(even_max, left, mask=mask)
            odd_max = rr.vmax(odd_max, right, mask=mask)
        peak = rr.vmax(even_max, odd_max, mask=mask)
        if dtypes.int32(valid) != even_end:
            left = rr.vload(scores, even_end * self.tile_vec_m)
            if const_expr(not scale_after):
                left = rr.vmuls(left, scale, mask=mask)
            peak = rr.vmax(peak, left, mask=mask)
        if const_expr(scale_after):
            # Positive scaling preserves the ordering of this tile's scores.
            # Running maxima and the sink are still in scaled units.
            peak = rr.vmuls(peak, scale, mask=mask)
        return peak

    def _store_dn_probability(self, dest, token, probability, mask, half_mask):
        wide = rr.vcast(
            probability,
            dtypes.bfloat16,
            mask=mask,
            rounding="rn",
            reg_layout=rr.RegLayout.ZERO)
        packed, _ = rr.vdeinterleave(wide, wide)
        rr.vstore_strided(
            dest,
            token * _NZ_ROW,
            packed,
            half_mask,
            block_stride=self.tile_n + 1,
            repeat_stride=0)

    @jit
    def copy_maximum(self, slot: int, scratch, save):
        # The other softmax slot may still feed the preceding query's V2/LSE.
        # Carry the scaled maximum through dedicated local-path scratch until
        # the following tile, by which time that slot has retired.
        src = self.sm_max_tb[slot] if const_expr(save) else scratch
        dst = scratch if const_expr(save) else self.sm_max_tb[slot]
        with vf(mode="simd"):
            mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            rr.vstore(dst, 0, rr.vload(src, 0), mask)

    @jit
    def reset_partial_sum(self, job):
        # Prefix replay contributes only the running maximum. The assigned
        # FD part must not count any earlier keys or the earlier sink again.
        sm_sum = self.sm_sum_tb[job % 2]
        with vf(mode="simd"):
            mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            rr.vstore(sm_sum, 0, rr.vdups(0.0, dtypes.float32), mask)
            rr.vmem_bar("vst_vld")

    @jit
    def update_o(
        self,
        first,
        last,
        exp_idx: int,
        sum_idx: int,
        pack_output=False,
        refresh_recip=True):
        sm_exp = self.sm_exp_tb[exp_idx]
        sm_sum = self.sm_sum_tb[sum_idx]
        accumulator = self.accumulator
        partial = self.partial
        out = self.packed_output
        head_rows = self.tile_vec_m
        if const_expr(not self.full_heads):
            head_rows = self.num_heads
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            if const_expr(last and refresh_recip):
                valid_heads, _ = rr.update_mask(head_rows, elem_bits=32)
                one = rr.vdups(1.0, dtypes.float32)
                numerator = one
                denominator = rr.vload(sm_sum, 0)
                if const_expr(not pack_output):
                    # Zero-mass FD shards must contribute zero, even before the merge applies their weight.
                    empty = rr.veqs(rr.vreinterpret(denominator, dtypes.uint32), 0, mask=valid_heads)
                    numerator = rr.vselect(rr.vdups(0.0, dtypes.float32), one, cond_mask=empty)
                    denominator = rr.vselect(one, denominator, cond_mask=empty)
                reciprocal = rr.vdiv(numerator, denominator, mask=valid_heads)
                rr.vstore(self.output_reciprocal, 0, reciprocal, valid_heads)
                rr.vmem_bar("vst_vld")
            for row in range(head_rows):
                alpha = rr.vdups(1.0, dtypes.float32)
                denorm = rr.vdups(1.0, dtypes.float32)
                if const_expr(not first):
                    alpha = rr.vload_broadcast(sm_exp, row)
                if const_expr(last):
                    denorm = rr.vload_broadcast(self.output_reciprocal, row)
                for col in range_constexpr(4):
                    offset = row * 256 + col * 64
                    if const_expr(first):
                        value = rr.vload(accumulator, offset)
                    else:
                        value = rr.vload(partial, offset)
                        previous = rr.vload(accumulator, offset)
                        if const_expr(self.grouped_inline):
                            value = rr.vmadd(previous, alpha, value, mask=mask)
                        else:
                            value = rr.vadd(rr.vmul(previous, alpha, mask=mask), value, mask=mask)
                    if const_expr(last):
                        value = rr.vmul(value, denorm, mask=mask)
                    if const_expr(pack_output):
                        packed = rr.vcast(value, dtypes.bfloat16, mask=mask, rounding="rn")
                        rr.vstore_pack(
                            out,
                            row * 512 + col * 64,
                            packed,
                            mask,
                            pack_mode=rr.PackMode.B32_TO_B16)
                    else:
                        rr.vstore(accumulator, offset, value, mask)

    def finalize_o(self, o_tile_gm, half, sum_idx: int, lse_gm=None, lse_base=None):
        # Copy each completed half immediately. The output RingBuffer owns the
        # V-to-MTE3 dependency and protects this alias from the next PV write.
        if const_expr(half == 0 and lse_gm is not None):
            self._finalize_lse_vf(lse_gm, lse_base, sum_idx)
        if const_expr(self.full_heads):
            mem_copy(
                tile_slice(o_tile_gm, (self.tile_vec_m, 256), (0, half)),
                self.packed_output,
                options=copy_options(l2_cache_ctl=4))
        else:
            mem_copy(
                o_tile_gm[0 : self.num_heads, half * 256 : (half + 1) * 256],
                self.packed_output[0 : self.num_heads, 0:256],
                options=copy_options(l2_cache_ctl=4))

    @jit
    def load_sinks(self, sinks_gm):
        if const_expr(self.full_heads):
            mem_copy(self.sinks_ub, sinks_gm)
        else:
            mem_copy(self.sinks_ub[0:1, 0 : self.num_heads], sinks_gm)

    @jit
    def _store_lse(self, lse_gm, lse_base, source):
        count = self.tile_vec_m if const_expr(self.full_heads) else self.num_heads
        mem_copy(
            lse_gm[lse_base : lse_base + count,],
            from_tensor(source, layout=make_layout((self.tile_vec_m,)))[0:count,])

    @jit
    def finalize_empty(
        self, o_tile_gm, sinks_gm, lse_gm=None, lse_base=None, zero_lse=False):
        count = self.tile_vec_m if const_expr(self.full_heads) else self.num_heads
        # V1 has drained; reuse its BF16 P staging for a zero output row.
        empty_out = from_tensor(self.p_out, layout=make_layout((1, self.tile_d)))
        with vf(mode="simd"):
            full, _ = rr.update_mask(128, elem_bits=16)
            zero = rr.vdups(0.0, dtypes.bfloat16, mask=full)
            for col in range(0, self.tile_d, 128):
                rr.vstore(empty_out, col, zero, full)
        for row in range(count):
            mem_copy(tile_slice(o_tile_gm, (1, self.tile_d), (row, 0)), empty_out)
        if const_expr(lse_gm is not None):
            # Keep lse_ub's producer on V, as in _finalize_lse_vf; using
            # MTE2 here would change the shared buffer's event protocol.
            # Grouped FP8 initializes LSE to zero when both KV pools are empty.
            if const_expr(zero_lse or self.zero_empty_lse):
                with vf(mode="simd"):
                    mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
                    rr.vstore(self.lse_ub, 0, rr.vdups(0.0, dtypes.float32), mask)
            elif const_expr(self.has_sinks):
                self.load_sinks(sinks_gm)
                with vf(mode="simd"):
                    mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
                    rr.vstore(self.lse_ub, 0, rr.vload(self.sinks_ub, 0), mask)
            else:
                with vf(mode="simd"):
                    mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
                    empty_lse = rr.vreinterpret(rr.vdups(0xFF800000, dtypes.uint32), dtypes.float32)
                    rr.vstore(self.lse_ub, 0, empty_lse, mask)
            self._store_lse(lse_gm, lse_base, self.lse_ub)

    # Keep each FD VF in a separate JIT method: register/mask locals must not
    # become loop-carried scalar values in a surrounding runtime loop.

    @jit
    def stage_partial_stats(self, fd_ms, slot, sum_idx: int):
        for which in range_constexpr(2):
            self._fd_ms_to_ub(which, sum_idx)
            mem_copy(
                tile_slice(fd_ms, (self.tile_vec_m,), (slot * 2 + which,)),
                from_tensor(self.lse_ub, layout=make_layout((self.tile_vec_m,))))

    @jit
    def fd_reduce(
        self,
        workspace,
        out_gm,
        lse_gm,
        output_start,
        slot0,
        k,
        h0,
        count,
        prefer_pair=False):
        use_bulk = k == 2 if const_expr(prefer_pair) else False
        if use_bulk:
            self.bulk_fd_reduce(
                workspace,
                out_gm,
                lse_gm,
                output_start,
                slot0,
                k,
                h0,
                count,
                True)
        else:
            self._serial_fd_reduce(
                workspace, out_gm, lse_gm, output_start, slot0, k, h0, count)

    @jit
    def _serial_fd_reduce(
        self, workspace, out_gm, lse_gm, output_start, slot0, k, h0, count):
        fd_o, fd_ms = workspace
        # Reduce the staged head rows and copy only the library-assigned head range.
        # M = max(m_p); t_p = exp(m_p-M)*s_p; G = sum(t_p).
        # O = sum((t_p/G)*O_p); LSE = M + log(G).
        # Accumulate in metadata slot order for deterministic reassociation.
        # After the barrier, reuse main-loop UB for max/sum and the output accumulator.
        # weights remain in registers; res_o accumulates, fd_ub receives O parts.
        self._fd_init_acc()
        ms_buf = self._load_fd_stats(fd_ms, slot0, k)
        for p in range(k):
            self._fd_acc_max_save(p, ms_buf)
        for p in range(k):
            self._fd_acc_sum(p, ms_buf)
        self._store_fd_lse(lse_gm, output_start, h0, count)
        # Each reducer loads only its own contiguous head rows from each partial.
        start = slot0 * N1 + h0
        mem_copy(self.fd_ub.next_write()[0:count, None], fd_o[start : start + count, None])
        self._fd_acc_heads(self.fd_ub.next_read(), 0, h0, count, True)
        for p in range(1, k):
            start = (slot0 + p) * N1 + h0
            mem_copy(self.fd_ub.next_write()[0:count, None], fd_o[start : start + count, None])
            self._fd_acc_heads(self.fd_ub.next_read(), p, h0, count, False)
        self._cast_output(count)
        mem_copy(out_gm[output_start : output_start + count, 0 : self.tile_d], self.out_view[0:count, 0 : self.tile_d])

    @jit
    def bulk_fd_reduce(
        self,
        workspace,
        out_gm,
        lse_gm,
        output_start,
        slot0,
        k,
        h0,
        count,
        normalized=False):
        fd_o, fd_ms = workspace
        # Cached mode-1 slots contain raw numerators. Regular mode-4 FD
        # slots contain O_p / s_p and require the additional local sum.
        self._bulk_fd_weights(self._load_fd_stats(fd_ms, slot0, k), k, normalized)
        self._store_fd_lse(lse_gm, output_start, h0, count)
        # One 2D GM copy gathers all FD parts for a subset of this core's heads.
        capacity = max(dtypes.int64(1), self.tile_vec_m // k)
        for head in range(0, count, capacity):
            take = min(capacity, count - head)
            width = take * self.tile_d
            first = slot0 * N1 + h0 + head
            span = (k - 1) * N1 + take
            parts = from_tensor(
                fd_o[first : first + span, None],
                layout=make_layout((k, width), stride=(N1 * self.tile_d, 1)))
            landing = from_tensor(self.fd_ub.next_write(), layout=make_layout((k, width)))
            mem_copy(landing, parts)
            self._bulk_fd_join(self.fd_ub.next_read(), k, h0 + head, take)
            mem_copy(
                out_gm[output_start + head : output_start + head + take, None],
                self.out_view[0:take, None],
                options=copy_options(l2_cache_ctl=4))

    def _load_fd_stats(self, fd_ms, slot, count):
        start = slot * FD_MS_ELEMS
        source = fd_ms[start : start + count * FD_MS_ELEMS,].view(count, FD_MS_ELEMS)
        mem_copy(self.fd_ms_ub.next_write(), tile_slice(source, (_FD_MP_SLOTS, FD_MS_ELEMS), (0, 0)))
        return self.fd_ms_ub.next_read()

    def _store_fd_lse(self, lse_gm, output_start, h0, count):
        if const_expr(lse_gm is not None):
            self._fd_lse_to_ub(self.lse_ub.next_write(), h0, count)
            mem_copy(
                lse_gm[output_start : output_start + count,],
                from_tensor(self.lse_ub.next_read(), layout=make_layout((self.tile_vec_m,)))[0:count,])

    @jit
    def _bulk_fd_weights(self, ms, k, normalized):
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            maximum = rr.vreinterpret(rr.vdups(0xFF800000, dtypes.uint32), dtypes.float32)
            if const_expr(self.has_sinks):
                maximum = rr.vdups(_FD_NEG_INF, dtypes.float32, mask=mask)
            for part in cannbotdsl.range(dtypes.int32(0), dtypes.int32(k), dtypes.int32(1), unroll=1):
                maximum = rr.vmax(maximum, rr.vload(ms, part * FD_MS_ELEMS), mask=mask)
            total = rr.vdups(0.0, dtypes.float32, mask=mask)
            for part in cannbotdsl.range(dtypes.int32(0), dtypes.int32(k), dtypes.int32(1), unroll=1):
                factor = rr.vexp_sub(rr.vload(ms, part * FD_MS_ELEMS), maximum, mask=mask)
                term = rr.vmul(rr.vload(ms, part * FD_MS_ELEMS + N1), factor, mask=mask)
                if const_expr(normalized):
                    rr.vstore(self.fd_mp_tb, part * N1, term, mask)
                else:
                    rr.vstore(self.fd_mp_tb, part * N1, factor, mask)
                total = rr.vadd(total, term, mask=mask)
            rr.vstore(self.sm_max_tb[0], 0, maximum, mask)
            rr.vstore(self.sm_sum_tb[0], 0, total, mask)
            rr.vmem_bar("vst_vld")
            for part in cannbotdsl.range(dtypes.int32(0), dtypes.int32(k), dtypes.int32(1), unroll=1):
                term = rr.vload(self.fd_mp_tb, part * N1)
                rr.vstore(self.fd_mp_tb, part * N1, rr.vdiv(term, total, mask=mask), mask)
            rr.vmem_bar("vst_vld")

    @jit
    def _bulk_fd_join(self, parts, k, h0, count):
        with vf(mode="simd"):
            mask = rr.full_mask()
            for head in cannbotdsl.range(dtypes.int32(0), dtypes.int32(count), dtypes.int32(1), unroll=1):
                lane = dtypes.int32(h0) + head
                first_weight = rr.vload_broadcast(self.fd_mp_tb, lane)
                for col in range(0, D, 256):
                    offset = head * D + col
                    panel0 = rr.vmul(rr.vload(parts, offset + 0), first_weight, mask=mask)
                    panel1 = rr.vmul(rr.vload(parts, offset + 64), first_weight, mask=mask)
                    panel2 = rr.vmul(rr.vload(parts, offset + 128), first_weight, mask=mask)
                    panel3 = rr.vmul(rr.vload(parts, offset + 192), first_weight, mask=mask)
                    for part in cannbotdsl.range(dtypes.int32(1), dtypes.int32(k), dtypes.int32(1), unroll=1):
                        base = part * dtypes.int32(count) * D + offset
                        weight = rr.vload_broadcast(self.fd_mp_tb, part * N1 + lane)
                        panel0 = rr.vmadd(rr.vload(parts, base + 0), weight, panel0, mask=mask)
                        panel1 = rr.vmadd(rr.vload(parts, base + 64), weight, panel1, mask=mask)
                        panel2 = rr.vmadd(rr.vload(parts, base + 128), weight, panel2, mask=mask)
                        panel3 = rr.vmadd(rr.vload(parts, base + 192), weight, panel3, mask=mask)
                    bf0 = rr.vcast(panel0, dtypes.bfloat16, mask=mask)
                    rr.vstore_pack(
                        self.out_view,
                        offset + 0,
                        bf0,
                        mask,
                        pack_mode=rr.PackMode.B32_TO_B16)
                    bf1 = rr.vcast(panel1, dtypes.bfloat16, mask=mask)
                    rr.vstore_pack(
                        self.out_view,
                        offset + 64,
                        bf1,
                        mask,
                        pack_mode=rr.PackMode.B32_TO_B16)
                    bf2 = rr.vcast(panel2, dtypes.bfloat16, mask=mask)
                    rr.vstore_pack(
                        self.out_view,
                        offset + 128,
                        bf2,
                        mask,
                        pack_mode=rr.PackMode.B32_TO_B16)
                    bf3 = rr.vcast(panel3, dtypes.bfloat16, mask=mask)
                    rr.vstore_pack(
                        self.out_view,
                        offset + 192,
                        bf3,
                        mask,
                        pack_mode=rr.PackMode.B32_TO_B16)

    @jit
    def fd_left_fold(self, fd_o, fd_ms, out, lse, output_start, slot, count):
        # Seed with the first normalized O. Each merge carries (LSE, 1, O)
        # forward in FP32, including when all parts were produced on one core.
        ms = self.fd_ms_ub.next_write()
        mem_copy(ms[0:count, None], fd_ms[slot * FD_MS_ELEMS : (slot + count) * FD_MS_ELEMS,].view(count, FD_MS_ELEMS))
        ms = self.fd_ms_ub.next_read()
        shape = (self.tile_vec_m, self.tile_d)
        mem_copy(self.res_o, tile_slice(fd_o, shape, (slot, 0)))
        for part in range(1, count):
            mem_copy(self.fd_ub.next_write(), tile_slice(fd_o, shape, (slot + part, 0)))
            partial = self.fd_ub.next_read()
            if part == 1:
                self._merge_pair(ms, part, partial, True)
            else:
                self._merge_pair(ms, part, partial, False)
        if const_expr(lse is not None):
            landing = self.lse_ub.next_write()
            with vf(mode="simd"):
                mask, _ = rr.update_mask(self.num_heads, elem_bits=32)
                if count == 1:
                    value = rr.vadd(rr.vload(ms, 0), rr.vlog(rr.vload(ms, N1), mask=mask), mask=mask)
                    rr.vstore(landing, 0, value, mask)
                else:
                    rr.vstore(landing, 0, rr.vload(self.tmp_new_max, 0), mask)
            mem_copy(
                lse[output_start : output_start + self.num_heads,],
                self.lse_ub.next_read().view(self.tile_vec_m)[0 : self.num_heads,])
        self._cast_output(self.tile_vec_m)
        mem_copy(out[output_start : output_start + self.num_heads, 0:D], self.out_view[0 : self.num_heads, 0:D])

    @jit
    def _merge_pair(self, ms, part, partial, first):
        weights = self.fd_mp_tb
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            if const_expr(first):
                left_max = rr.vload(ms, 0)
                left_sum = rr.vload(ms, N1)
            else:
                left_max = rr.vload(self.tmp_new_max, 0)
                left_sum = rr.vdups(1.0, dtypes.float32)
            right_max = rr.vload(ms, part * FD_MS_ELEMS)
            right_sum = rr.vload(ms, part * FD_MS_ELEMS + N1)
            maximum = rr.vmax(left_max, right_max, mask=mask)
            left = rr.vmul(left_sum, rr.vexp_sub(left_max, maximum, mask=mask), mask=mask)
            right = rr.vmul(right_sum, rr.vexp_sub(right_max, maximum, mask=mask), mask=mask)
            total = rr.vadd(left, right, mask=mask)
            rr.vstore(self.tmp_new_max, 0, rr.vadd(maximum, rr.vlog(total, mask=mask), mask=mask), mask)
            rr.vstore(weights, 0, rr.vdiv(left, total, mask=mask), mask)
            rr.vstore(weights, N1, rr.vdiv(right, total, mask=mask), mask)
            rr.vmem_bar("vst_vld")
            for head in range(self.num_heads):
                w0 = rr.vload_broadcast(weights, head)
                w1 = rr.vload_broadcast(weights, N1 + head)
                for col in range(0, D, 64):
                    offset = head * D + col
                    prior = rr.vmul(rr.vload(self.res_o, offset), w0, mask=mask)
                    rr.vstore(self.res_o, offset, rr.vmadd(rr.vload(partial, offset), w1, prior, mask=mask), mask)
            rr.vmem_bar("vst_vld")

    @jit
    def _finalize_lse_vf(self, lse_gm, lse_base, sum_idx: int):
        # LSE = log(sum) + max; the framework tracks Buffer V-to-MTE3 accesses.
        sm_max_buf = self.sm_max_tb[sum_idx]
        sm_sum_buf = self.sm_sum_tb[sum_idx]
        with vf(mode="simd"):
            mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            total = rr.vload(sm_sum_buf, 0)
            maximum = rr.vload(sm_max_buf, 0)
            rr.vstore(self.lse_ub, 0, rr.vadd(rr.vlog(total, mask=mask), maximum, mask=mask), mask)
        self._store_lse(lse_gm, lse_base, self.lse_ub)

    @jit
    def _cast_output(self, head_count):
        # Cast FP32 res_o in place to the BF16 output view.
        # Each 64-element read precedes its packed write; that write ends before
        # the next unread FP32 chunk, preserving forward traversal safety.
        with vf(mode="simd"):
            full = rr.full_mask()
            for offset in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(head_count * self.tile_d),
                dtypes.int32(64),
                unroll=1):
                value = rr.vload(self.res_o, offset)
                result = rr.vcast(value, dtypes.bfloat16, mask=full)
                rr.vstore_pack(
                    self.out_view,
                    offset,
                    result,
                    full,
                    pack_mode=rr.PackMode.B32_TO_B16)

    @jit
    def _fd_ms_to_ub(self, which: int, sum_idx: int):
        # Copy max (which=0) or sum (which=1) to the LSE staging buffer.
        if const_expr(which == 0):
            buf = self.sm_max_tb[sum_idx]
        else:
            buf = self.sm_sum_tb[sum_idx]
        with vf(mode="simd"):
            rowmask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            rr.vstore(self.lse_ub, 0, rr.vload(buf, 0), rowmask)

    @jit
    def _fd_init_acc(self):
        with vf(mode="simd"):
            rowmask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            if const_expr(self.has_sinks):
                rr.vstore(self.sm_max_tb[0], 0, rr.vdups(_FD_NEG_INF, dtypes.float32, mask=rowmask), rowmask)
            else:
                initial_max = rr.vreinterpret(rr.vdups(0xFF800000, dtypes.uint32), dtypes.float32)
                rr.vstore(self.sm_max_tb[0], 0, initial_max, rowmask)
            rr.vstore(self.sm_sum_tb[0], 0, rr.vdups(0.0, dtypes.float32, mask=rowmask), rowmask)
            rr.vmem_bar("vst_vld")

    @jit
    def _fd_acc_max_save(self, p: int, lse_buf):
        # Cache m_p and accumulate the global maximum; the next pass reuses
        # the same weight slot for t_p = s_p * exp(m_p - M).
        mp_buf = tile_slice(self.fd_mp_tb, (self.tile_vec_m, 1), (p, 0))
        with vf(mode="simd"):
            rowmask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            mp = rr.vload(lse_buf, p * FD_MS_ELEMS)
            nm = rr.vmax(rr.vload(self.sm_max_tb[0], 0), mp, mask=rowmask)
            rr.vstore(self.sm_max_tb[0], 0, nm, rowmask)
            rr.vstore(mp_buf, 0, mp, rowmask)
            rr.vmem_bar("vst_vld")

    @jit
    def _fd_acc_sum(self, p: int, lse_buf):
        # Bulk max/sum landing: t_p = s_p·exp(m_p−M); G += t_p. Cache t_p.
        # Reuse cached m_p for t_p, then form t_p/G during output accumulation.
        mp_buf = tile_slice(self.fd_mp_tb, (self.tile_vec_m, 1), (p, 0))
        with vf(mode="simd"):
            rowmask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            e = rr.vexp_sub(rr.vload(mp_buf, 0), rr.vload(self.sm_max_tb[0], 0), mask=rowmask)
            t = rr.vmul(rr.vload(lse_buf, p * FD_MS_ELEMS + N1), e, mask=rowmask)
            acc = rr.vadd(rr.vload(self.sm_sum_tb[0], 0), t, mask=rowmask)
            rr.vstore(self.sm_sum_tb[0], 0, acc, rowmask)
            rr.vstore(mp_buf, 0, t, rowmask)
            rr.vmem_bar("vst_vld")

    @jit
    def _fd_lse_to_ub(self, lse_buf, local_start, count):
        # lse_ub ← M + log(G)
        with vf(mode="simd"):
            rowmask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            lse = rr.vadd(
                rr.vlog(rr.vload(self.sm_sum_tb[0], 0), mask=rowmask),
                rr.vload(self.sm_max_tb[0], 0),
                mask=rowmask)
            # MTE3 requires an aligned UB source, even when the library
            # assigns a single unaligned head. Gather to the buffer origin.
            selected = rr.vgather_reg(lse, rr.varange(local_start, dtypes.uint32))
            output_mask, _ = rr.update_mask(count, elem_bits=32)
            rr.vstore(lse_buf, 0, selected, output_mask)

    @jit
    def _fd_acc_heads(
        self, fd_ub, p: int, h0, count, first: cannbotdsl.Constexpr[bool]):
        # Compute each head weight in registers while consuming partial O.
        # Part zero initializes the accumulator; later parts retain slot order.
        mp_buf = tile_slice(self.fd_mp_tb, (self.tile_vec_m, 1), (p, 0))
        with vf(mode="simd"):
            full = rr.full_mask()
            for r in cannbotdsl.range(dtypes.int32(0), dtypes.int32(count), dtypes.int32(1), unroll=1):
                head = dtypes.int32(h0) + r
                wb = rr.vdiv(rr.vload_broadcast(mp_buf, head), rr.vload_broadcast(self.sm_sum_tb[0], head), mask=full)
                for col in range(0, self.tile_d, 2048 // 32):
                    off = r * self.tile_d + col
                    cur = rr.vload(fd_ub, off)
                    if const_expr(first):
                        value = rr.vmul(cur, wb, mask=full)
                    else:
                        pre = rr.vload(self.res_o, off)
                        value = rr.vmadd(cur, wb, pre, mask=full)
                    rr.vstore(self.res_o, off, value, full)
            rr.vmem_bar("vst_vld")

    def _setup_fd_reduce_buffers(self):
        # After the global barrier, reuse main-loop UB for one full partial O,
        # an FP32 accumulator, all max/sum rows and up to 64 partial weights.
        # Main-loop allocations and reduction allocations are not simultaneous.
        self.fd_ub = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.tile_vec_m, self.tile_d)), depth=1)
        self.fd_ms_ub = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((_FD_MP_SLOTS, FD_MS_ELEMS)), depth=1)
        self.res_o = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.tile_vec_m, self.tile_d)))
        self.out_view = from_tensor(
            self.res_o,
            layout=make_layout((self.tile_vec_m, self.tile_d)),
            dtype=dtypes.bfloat16)
        self.lse_ub = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.tile_vec_m, 1)), depth=1)
        self.sm_max_tb[0] = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.tile_vec_m, 1)))
        self.sm_sum_tb[0] = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.tile_vec_m, 1)))
        self.tmp_new_max = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.tile_vec_m, 1)))
        self.fd_mp_tb = Buffer(MemLoc.UB, dtypes.float32, make_layout((_FD_MP_SLOTS * self.tile_vec_m, 1)))


@datastruct
class SharedKvClock:
    clock: CArray[dtypes.int64, 1]


@datastruct
class PipelineRingState:
    clock: CArray[dtypes.int64, 1]
    metadata: CArray[dtypes.int64, 64]


@datastruct
class DenseKvSlots:
    batch: CArray[dtypes.int64, 2]
    token_bound: CArray[dtypes.int64, 2]
    oldest_row: CArray[dtypes.int64, 2]
    gathered_row: CArray[dtypes.int64, 1]


class SlotMajorDelayLineGroup:
    def __init__(self, cache_window=False):
        self.state = PipelineRingState(clock=[0], metadata=[0] * 64)
        if cache_window:
            self.window = DenseKvSlots(batch=[-1, -1], token_bound=[0, 0], oldest_row=[0, 0], gathered_row=[-1])
        self.fields = ("m", "n", "t", "last", "first", "sum_slot", "valid", "ori_tiles")

    def push(self, **kwargs):
        metadata_slot_offset = self.state.clock[0] % 8 * 8
        for i, field in enumerate(self.fields):
            self.state.metadata[metadata_slot_offset + i] = dtypes.int64(kwargs[field])

    def tap(self, lag):
        metadata_slot_offset = (self.state.clock[0] + 8 - lag) % 8 * 8
        return SimpleNamespace(
            **{
                field: self.state.metadata[metadata_slot_offset + i]
                for i, field in enumerate(self.fields)})

    def advance(self):
        self.state.clock[0] = (self.state.clock[0] + 1) % 8


@cannbotdsl.datastruct
class QuantParams:
    cmp_ratio: dtypes.int64
    ori_mask: dtypes.int32
    cmp_mask: dtypes.int32
    topk_value_mode: dtypes.int32
    bsnd_seq: dtypes.int32


class _FaRows(NamedTuple):
    m_start: int
    s2_start: int
    first_fd: int
    row_count: int


class _KvWindow(NamedTuple):
    batch: int
    batch_end: int
    ori_first: int
    ori_width: int
    cmp_width: int


class _KernelSchedule(NamedTuple):
    dense_ori_page_bits: int = 0
    cached_fd_tiles: int = 0
    whole_decode: bool = False
    swa_window: bool = False
    check_swa_prefix: bool = False
    direct_swa: bool = False
    hca_prefetch: bool = False


@jit
def _profile_tensors(*tensors):
    # ProfileSpec requires Tensor arguments. Omit absent slots before lowering.
    return tuple(tensor for tensor in tensors if tensor is not None)


@kernel(
    profile=ProfileSpec(
        name="mixed_quant_sparse_flash_mla_ascend960",
        op_type="MixedQuantSparseFlashMla",
        inputs=("profile_inputs",),
        outputs=("profile_outputs",),
    )
)
class MqsmlaKernel:
    """Shared attention pipeline for grouped FP8 and packed FP8/FP4 KV."""

    def __init__(
        self, has_cmp, has_ori, layout_kv, consistent, inline_pa, schedule,
        quant_mode=MIXED_QUANT_MODE, head_bucket=N1):
        split_heads = head_bucket > N1
        self.packed = quant_mode == MIXED_QUANT_MODE
        self.check_swa_prefix = schedule.check_swa_prefix
        self.direct_swa = schedule.direct_swa
        self.hca_prefetch = schedule.hca_prefetch
        self.whole_decode = schedule.whole_decode
        self.defer_last_tile = schedule.cached_fd_tiles == _DEFER_LAST_FD_TILE
        self.cached_fd = schedule.cached_fd_tiles == 1 or self.defer_last_tile
        self.inline_pa = inline_pa
        self._local_cmp = False
        self._can_filter_inline = (
            inline_pa and quant_mode == GROUP_QUANT_MODE_1 and has_ori
            and not consistent and not self.cached_fd)
        self.quant_mode = quant_mode
        self.dense_ori_page_bits = schedule.dense_ori_page_bits
        self.swa_window = schedule.swa_window
        self._cache_dense_window = schedule.swa_window or schedule.dense_ori_page_bits != 0
        self.raw_row_bytes = (
            _COMBINE_DIM if self.packed else GROUP_ROW_BYTES)
        self.layout_kv = layout_kv
        self._mode1_pa = quant_mode == GROUP_QUANT_MODE_1 and layout_kv == "PA_BBND"
        self.consistent = consistent
        self.full_heads = False
        self.split_heads = split_heads
        self.serial_heads = head_bucket == _SERIAL_HEAD_BUCKET
        self._has_fp8_magnitude_table = (
            split_heads
            and quant_mode == GROUP_QUANT_MODE_1
            and (schedule.dense_ori_page_bits == 0 or not has_cmp))
        self.tile_cube_m = N1
        self.tile_n = TILE_N
        self.tile_d = D
        self.has_cmp = has_cmp
        self.has_ori = has_ori
        # Cross-core chains: QK (AIC to AIV, depth 1), P (AIV to AIC, depth 1),
        # and PV (AIC to AIV, depth 1). All three carry contiguous head rows.

        self.block_idx = get_block_idx()

    # DSL lowering needs flat, individually typed arguments at the kernel boundary.
    def __call__(
        self,
        profile_inputs,
        profile_outputs,
        out_gm: Tensor,
        q_gm: Tensor,
        sinks_gm: Tensor,
        *,
        pa_phys_gm: Tensor = None,
        ori_offsets_gm: Tensor = None,
        ws_gm: Tensor = None,
        pa_phys_cmp_gm: Tensor = None,
        cmp_offsets_gm: Tensor = None,
        cmp_idx_gm: Tensor = None,
        ori_idx_gm: Tensor = None,
        cu_seqlens_q: Tensor = None,
        softmax_lse: Tensor = None,
        ori_topk_length: Tensor = None,
        cmp_topk_length: Tensor = None,
        metadata_gm: Tensor = None,
        softmax_scale: dtypes.float32 = 1.0,
        seqused_q: Tensor = None,
        has_seqused_q: dtypes.int32 = 0,
        ori_bt: Tensor = None,
        cmp_bt: Tensor = None,
        ori_gather_aligned: dtypes.int32 = 0,
        cmp_gather_aligned: dtypes.int32 = 0,
        wave_start: dtypes.int64 = 0,
        query_rows: dtypes.int64 = 0,
        ori_used: Tensor = None,
        cmp_used: Tensor = None,
        cmp_residual: Tensor = None,
        win_left: dtypes.int64 = -1,
        win_right: dtypes.int64 = -1,
        cmp_ratio=1,
        has_ori_used: dtypes.int32 = 0,
        has_cmp_used: dtypes.int32 = 0,
        seq: dtypes.int64 = 0,
        head_start: dtypes.int64 = 0):
        # Workspace capacity determines the launch grid and FD slot count.
        self._scale = softmax_scale
        self._ws = ws_gm
        self._q = q_gm
        self._sinks = sinks_gm
        if const_expr(sinks_gm is None):
            # The no-sink entry retains Q's head axis through the launch.
            # Shape information no longer depends on a placeholder tensor.
            self._num_heads = q_gm.shape[1]
            self._q = q_gm.view(q_gm.shape[0] * self._num_heads, D)
        if const_expr(self.serial_heads):
            self._total_heads = sinks_gm.shape[1]
            self._head_start = head_start
            self._group_heads = min(N1, self._total_heads - head_start)
            self._sinks = sinks_gm[None, head_start : head_start + self._group_heads]
        elif const_expr(self.split_heads):
            self._total_heads = (
                sinks_gm.shape[1] if sinks_gm is not None else self._num_heads)
            self._head_group = dtypes.int64(self.block_idx % 2)
            self._first_group_heads = (self._total_heads + 1) // 2
            self._head_start = self._head_group * self._first_group_heads
            self._group_heads = min(self._first_group_heads, self._total_heads - self._head_start)
            if const_expr(sinks_gm is not None):
                if const_expr(self.full_heads):
                    self._sinks = sinks_gm.view(2, N1)[
                        self._head_group : self._head_group + 1, None]
                else:
                    self._sinks = sinks_gm[
                        None, self._head_start : self._head_start + self._group_heads]
        self._out = out_gm
        self._lse = softmax_lse
        if const_expr(not self.has_ori and not self.has_cmp):
            if not is_aic():
                heads = self.num_heads()
                vector = Vector(N1, TILE_N, full_heads=False, has_sinks=False)
                for row in range(self.block_idx, query_rows, get_block_num()):
                    for head in range(0, heads, N1):
                        base = row * heads + head
                        vector.num_heads = min(N1, heads - head)
                        vector.finalize_empty(
                            out_gm[base : base + vector.num_heads, None], sinks_gm, softmax_lse, base, True)
            return
        self._ori_topk_length = ori_topk_length
        self._cmp_topk_length = cmp_topk_length

        self._seqused_q = seqused_q
        self._has_seqused_q = has_seqused_q
        self._cu_q = cu_seqlens_q
        self._seq = seq
        self._pa_phys, self._ori_offsets = pa_phys_gm, ori_offsets_gm
        self._ori_idx = ori_idx_gm
        self._pa_phys_cmp, self._cmp_offsets = pa_phys_cmp_gm, cmp_offsets_gm
        self._cmp_idx = cmp_idx_gm
        self._ori_gather_aligned = ori_gather_aligned
        self._cmp_gather_aligned = cmp_gather_aligned
        self._ori_bt = ori_bt
        self._cmp_bt = cmp_bt
        if const_expr(self.packed):
            self._run_packed(metadata_gm)
            return
        self._seq = dtypes.int64(cmp_ratio.bsnd_seq)
        self._ori_used = ori_used
        self._cmp_used = cmp_used
        self._cmp_residual = cmp_residual
        self._win_left = win_left
        self._win_right = win_right
        self._cmp_ratio = cmp_ratio.cmp_ratio
        self._ori_mask = cmp_ratio.ori_mask
        self._cmp_mask = cmp_ratio.cmp_mask
        self._page_topk_mode = cmp_ratio.topk_value_mode
        self._has_ori_used = has_ori_used
        self._has_cmp_used = has_cmp_used

        self._dense_ori = self.has_ori and ori_idx_gm is None
        self._dense_cmp = self.has_cmp and cmp_idx_gm is None
        self._short_tiles = self.quant_mode == GROUP_QUANT_MODE_1 and self._dense_cmp
        self._split_csa = (
            self.split_heads
            and self.quant_mode == GROUP_QUANT_MODE_1
            and self._dense_ori
            and self.has_cmp
            and self._cmp_idx is not None
            and not self.consistent)
        self._local_mode1 = self.quant_mode == GROUP_QUANT_MODE_1 and not self.split_heads
        self._shared_v0 = self.split_heads
        if const_expr(self._shared_v0 and self.cached_fd):
            self._cache_dense_window = False
        self._grouped_schedule = self._short_tiles or self._split_csa
        self._pair_capable = (
            not self._shared_v0
            and not self.whole_decode
            and not self.cached_fd
            and not self.consistent
            and self.quant_mode == GROUP_QUANT_MODE_1
            and self._dense_ori
            and self.has_cmp
            and self.layout_kv == "PA_BBND")
        self._pair_handoff = False
        self._swap_pair_rows = False
        self._fa_span = dtypes.int64(0)
        # The split-head dense HCA decoder uses a signed 128-entry LUT.
        self._xor_fp8_sign = (
            self.split_heads
            and not self.consistent
            and self.dense_ori_page_bits == 0
            and self._short_tiles
            and self.layout_kv == "PA_BBND"
            and not self._split_csa
            and self._dense_ori) or (self._split_csa and not self.cached_fd)
        # Cached FD retains its L1 row update path.
        self._refresh_kv_rows = self.cached_fd and self._xor_fp8_sign
        self._short_tiles = self._short_tiles and not (
            self.split_heads
            and not self.consistent
            and self.dense_ori_page_bits == 0
            and not self.whole_decode)
        self._short_shared_kv = (
            self._shared_v0 and self.quant_mode == GROUP_QUANT_MODE_1
            and self._dense_cmp and not self.consistent and not self.cached_fd
            and not self.whole_decode and not self._cache_dense_window)
        self._short_tiles = self._short_tiles or self._short_shared_kv
        if const_expr(self.cached_fd):
            self._short_tiles = self._dense_cmp
        self._query_rows = query_rows
        if const_expr(self._shared_v0):
            self._shared_kv_clock = SharedKvClock(clock=[0])
        if const_expr(self.has_cmp):
            self._cmp_cacheable = self._query_rows >= (
                (cu_seqlens_q.shape[1] - 1) * _KV_L2_PREFILL_MIN_QUERIES)
        self._wave_start = wave_start
        self._has_compact_rows = self._compact_side(False) or self._compact_side(True)
        # The short CSA grid owns entire rows and filters directly in UB.
        if const_expr(self.whole_decode and self._split_csa and self._can_filter_inline):
            self._local_cmp = True
        else:
            if const_expr(self._can_filter_inline):
                self._local_cmp = self._cmp_mask == 3 and self._cmp_offsets.shape[1] == 1
            self._prepare_pa_offsets(wave_start, ori_used, cmp_used, has_ori_used, has_cmp_used)
        if const_expr(self.cached_fd):
            self._run_cached_fd()
            return
        if const_expr(self.consistent):
            self._run_consistent(metadata_gm, wave_start)
            return
        if const_expr(self.split_heads and self.whole_decode and self._uses_row_grid()):
            self._run_row_grid(metadata_gm)
            return
        self._run_fa_schedule(metadata_gm)

    @jit
    def _uses_row_grid(self):
        return self._split_csa or self.swa_window or self.dense_ori_page_bits == _DENSE_DECODE_PAGE_BITS

    @jit
    def _run_row_grid(self, metadata_gm):
        blocks = dtypes.int64(get_block_num())
        owners = blocks // 2
        owner = self.block_idx // 2
        if const_expr(self._split_csa or self.swa_window):
            start = self._query_rows * owner // owners
            end = self._query_rows * (owner + 1) // owners
        else:
            # Keep adjacent HCA queries together for rolling ORI/CMP reuse.
            span = (self._query_rows + owners - 1) // owners
            start = min(self._query_rows, owner * span)
            end = min(self._query_rows, start + span)
        self._m_start = start
        # Use the uniform batch estimate only after checking both boundaries.
        batches = self._cu_q.shape[1] - 1
        batch = min(batches - 1, start * batches // max(self._query_rows, dtypes.int64(1)))
        if start < self._batch_query_start(batch) or start >= self._batch_query_start(batch + 1):
            batch = self._row_batch(start)
        self._fa_batch_start = batch
        self._s2_start = dtypes.int64(0)
        self._first_fd = dtypes.int64(0)
        self._joint_cut = dtypes.int64(-1)
        self._joint_slot = dtypes.int64(-1)
        self._first_split_row = dtypes.int64(-1)
        self._last_split_row = dtypes.int64(-1)
        self._fa_span = end - start
        self._reuse_dense_kv = True
        self._run_fa(end - start, dtypes.int64(0), owner, owners, blocks, True, metadata_gm)

    @jit
    def _run_fa_schedule(self, metadata_gm):
        fa, bn2_start, m_end, s2_end, rows = self._fa_bounds(metadata_gm)
        fa_m_start, fa_s2_start, fa_first_fd, row_count = rows
        # Adjacent FA partitions often cut the last query in two. When both
        # pieces can run consecutively, retain its running maximum on-chip.
        # Emit the original two normalized partials into their metadata slots.
        fa_joint_cut = dtypes.int64(-1)
        fa_joint_slot = dtypes.int64(-1)
        blocks = dtypes.int64(get_block_num())
        row_blocks = blocks // 2 if const_expr(self.split_heads) else blocks
        row_block = (
            self.block_idx // 2 if const_expr(self.split_heads) else self.block_idx)
        whole_rows = True
        if const_expr(not self.whole_decode):
            whole_rows = self._use_whole_row_schedule(row_blocks)
        self._reuse_dense_kv = whole_rows or self.swa_window
        pair_handoff = dtypes.int64(0)
        if const_expr(self._pair_capable):
            pair_handoff = dtypes.int64(
                self._ori_mask == 4
                and self._cmp_mask == 3
                and not whole_rows and not self._has_compact_rows
                and self._query_rows >= row_blocks
                and _i64(metadata_gm, blocks * FA_METADATA_SIZE + FD_CORE_ENABLE_INDEX)
                != 0)
        self._pair_handoff = pair_handoff != 0
        if const_expr(self.quant_mode == GROUP_QUANT_MODE_1 and not self.whole_decode):
            if const_expr(self._shared_v0 and self._split_csa):
                whole_rows = (
                    self._ori_mask != 4 or self._cmp_mask != 3
                    or self._query_rows < row_blocks)
            elif const_expr(self._shared_v0 and self._dense_ori and self._dense_cmp):
                whole_rows = self._query_rows < row_blocks
            else:
                whole_rows = pair_handoff == 0
        boundary_tile_bound = dtypes.int64(0)
        round_csa_boundaries = self._split_csa and self.layout_kv == "PA_BBND" and not self.whole_decode
        if const_expr(round_csa_boundaries):
            causal_csa = self._ori_mask == 4 and self._cmp_mask == 3
            bounded_window = self._win_left >= 0 and self._win_right >= 0
            balanced_rows = (
                row_blocks <= self._query_rows
                and self._query_rows <= row_blocks * _WHOLE_ROW_QUERIES_PER_CORE)
            round_rows = causal_csa and bounded_window and balanced_rows
            if round_rows and _i64(metadata_gm, blocks * FA_METADATA_SIZE + FD_CORE_ENABLE_INDEX) != 0:
                ori_width = self._win_left + self._win_right + 1
                cmp_width = self._cmp_idx.shape[1]
                boundary_tile_bound = (ori_width + self.tile_n - 1) // self.tile_n + (
                    cmp_width + self.tile_n - 1) // self.tile_n
                whole_rows = True
        # Metadata only knows candidate counts. Filtering can remove entire
        # tiles, so keep each row on one owner and skip stale FD records.
        if self._has_compact_rows:
            whole_rows = True
        if whole_rows:
            skip_start = fa_s2_start > 0
            if const_expr(round_csa_boundaries):
                if boundary_tile_bound > 0:
                    if fa_s2_start > 0:
                        # The prefix owns an exact midpoint tie.
                        skip_start = 2 * fa_s2_start >= self._n_end_rt(fa_m_start)
                    if s2_end > 0 and 2 * s2_end < self._n_end_rt(m_end):
                        row_count = row_count - 1
            if skip_start:
                fa_m_start = fa_m_start + 1
                row_count = row_count - 1
            if const_expr(round_csa_boundaries):
                if boundary_tile_bound > 0:
                    row_count = max(row_count, dtypes.int64(0))
            fa_s2_start = dtypes.int64(0)
            s2_end = dtypes.int64(0)
        elif (
            not self.split_heads
            and self.quant_mode != GROUP_QUANT_MODE_1
            and self._query_rows >= blocks * 8):
            (fa_m_start, fa_s2_start, fa_first_fd, row_count), fa_joint_cut, fa_joint_slot = (
                self._coalesce_fa_boundary(metadata_gm, fa, m_end, s2_end, rows, blocks))
        self._m_start = fa_m_start
        self._fa_batch_start = bn2_start
        self._s2_start = fa_s2_start
        self._first_fd = fa_first_fd
        self._joint_cut = fa_joint_cut
        self._joint_slot = fa_joint_slot
        first_split_row = dtypes.int64(0) if self._s2_start > 0 else dtypes.int64(-1)
        last_split_row = row_count - 1 if s2_end > 0 else dtypes.int64(-1)
        if self._joint_cut > 0:
            s2_end = dtypes.int64(0)
        self._fa_span = row_count
        swap = dtypes.int64(0)
        if const_expr(self._pair_capable):
            swap = dtypes.int64(pair_handoff != 0 and row_count > 1 and (fa_s2_start > 0 or s2_end > 0))
            if not self._grouped_schedule and swap != 0:
                first_split_row = row_count - 1 if fa_s2_start > 0 else dtypes.int64(-1)
                last_split_row = dtypes.int64(0) if s2_end > 0 else dtypes.int64(-1)
        self._swap_pair_rows = swap != 0
        self._first_split_row = first_split_row
        self._last_split_row = last_split_row
        if const_expr(self.check_swa_prefix):
            if self._use_ordinary_swa(row_blocks):
                self._run_ordinary_swa(row_count, s2_end)
            else:
                # Reuse on-chip storage but keep the pipelines' sync IDs distinct.
                onchip_rewind(reset_sync_id=False)
                self._run_fa(
                    row_count, s2_end, row_block, row_blocks, blocks, whole_rows, metadata_gm)
        else:
            self._run_fa(
                row_count, s2_end, row_block, row_blocks, blocks, whole_rows, metadata_gm)

    @jit
    def _fa_bounds(self, metadata_gm):
        # FA metadata follows the AscendC field layout.
        # A core owns rows [m_start,m_end], excluding m_end when s2_end is zero.
        # Boundary rows use the recorded S2 tile limits; zero denotes a full boundary.
        # Consecutive cores partition one contiguous (row,tile) interval.
        # Disabled cores have zero rows and only participate in required barriers.
        fa = self.block_idx * FA_METADATA_SIZE
        bn2_start = _i64(metadata_gm, fa + FA_BN2_START_INDEX)
        m_start_g = _i64(metadata_gm, fa + FA_M_START_INDEX)
        bn2_end = _i64(metadata_gm, fa + FA_BN2_END_INDEX)
        m_end_g = _i64(metadata_gm, fa + FA_M_END_INDEX)
        fa_m_start = self._batch_query_start(bn2_start) + m_start_g
        fa_s2_start = _i64(metadata_gm, fa + FA_S2_START_INDEX)
        m_end = self._batch_query_start(bn2_end) + m_end_g
        s2_end = _i64(metadata_gm, fa + FA_S2_END_INDEX)
        fa_first_fd = dtypes.int64(0)
        if const_expr(not self.whole_decode):
            fa_first_fd = _i64(metadata_gm, fa + FA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX)
        row_count = m_end - fa_m_start + (1 if s2_end > 0 else 0)
        rows = _FaRows(fa_m_start, fa_s2_start, fa_first_fd, row_count)
        return fa, bn2_start, m_end, s2_end, rows

    @jit
    def _row_batch(self, row):
        return _query_batch(self._cu_q, row, self._seq)

    @jit
    def _batch_query_start(self, batch):
        return _query_start(self._cu_q, self._seq, batch)

    @jit
    def _run_packed(self, metadata_gm):
        self._query_rows = (
            self._ori_idx.shape[0] if const_expr(self.has_ori) else self._cmp_idx.shape[0])
        if const_expr(self._cu_q is None):
            self._batch = self._query_rows // self._seq
        else:
            self._batch = self._cu_q.shape[0] - 1
        if const_expr(self.has_cmp):
            self._cmp_cacheable = (
                self._query_rows >= self._batch * _KV_L2_PREFILL_MIN_QUERIES)
        self._dense_ori = self._dense_cmp = False
        self._local_mode1 = False
        self._short_tiles = self._split_csa = self._shared_v0 = False
        self._grouped_schedule = self._pair_capable = False
        self._xor_fp8_sign = self._refresh_kv_rows = False
        if const_expr(self.consistent):
            blocks = dtypes.int64(get_block_num())
            for wave_start in range(0, self._query_rows, blocks):
                self._prepare_pa_offsets(wave_start)
                self._run_consistent(metadata_gm, wave_start)
                # All FD readers must finish before the next wave reuses the slots.
                if wave_start + blocks < self._query_rows:
                    global_sync_all()
            return
        self._prepare_pa_offsets(dtypes.int64(0))
        fa, _, m_end, s2_end, rows = self._fa_bounds(metadata_gm)
        fa_m_start, fa_s2_start, fa_first_fd, row_count = rows
        # Adjacent FA partitions often cut the last query in two. When both
        # pieces can run consecutively, retain its running maximum on-chip.
        # Emit the original two normalized partials into their metadata slots.
        fa_joint_cut = dtypes.int64(-1)
        fa_joint_slot = dtypes.int64(-1)
        blocks = dtypes.int64(get_block_num())
        if self._query_rows >= blocks * 8:
            (fa_m_start, fa_s2_start, fa_first_fd, row_count), fa_joint_cut, fa_joint_slot = (
                self._coalesce_fa_boundary(metadata_gm, fa, m_end, s2_end, rows, blocks))
        self._m_start = fa_m_start
        self._s2_start = fa_s2_start
        self._first_fd = fa_first_fd
        self._joint_cut = fa_joint_cut
        self._joint_slot = fa_joint_slot
        self._first_split_row = (
            dtypes.int64(0) if self._s2_start > 0 else dtypes.int64(-1))
        self._last_split_row = row_count - 1 if s2_end > 0 else dtypes.int64(-1)
        if self._joint_cut > 0:
            s2_end = dtypes.int64(0)
        self._run_fa(
            row_count, s2_end, self.block_idx, blocks, blocks, False, metadata_gm)

    @jit
    def _coalesce_fa_boundary(self, metadata_gm, fa, m_end, s2_end, rows, blocks):
        fa_m_start, fa_s2_start, fa_first_fd, row_count = rows
        fa_joint_cut = dtypes.int64(-1)
        fa_joint_slot = dtypes.int64(-1)
        has_next_split = s2_end > 0 and self.block_idx + 1 < blocks
        if has_next_split and (fa_s2_start == 0 or fa_m_start != m_end):
            adjacent = fa + FA_METADATA_SIZE
            if (
                _i64(metadata_gm, adjacent) != 0
                and _i64(metadata_gm, adjacent + FA_S2_START_INDEX) == s2_end):
                neighbor_batch = _i64(metadata_gm, adjacent + FA_BN2_END_INDEX)
                neighbor_end = self._batch_query_start(neighbor_batch) + _i64(metadata_gm, adjacent + FA_M_END_INDEX)
                if neighbor_end > m_end:
                    fa_joint_cut = s2_end
                    fa_joint_slot = _i64(metadata_gm, adjacent + FA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX)
        if fa_s2_start > 0 and m_end > fa_m_start and self.block_idx > 0:
            previous = fa - FA_METADATA_SIZE
            previous_batch = _i64(metadata_gm, previous + FA_BN2_START_INDEX)
            previous_start = self._batch_query_start(previous_batch) + _i64(metadata_gm, previous + FA_M_START_INDEX)
            joins_previous = (
                _i64(metadata_gm, previous) != 0
                and _i64(metadata_gm, previous + FA_S2_END_INDEX) == fa_s2_start)
            if joins_previous and (
                _i64(metadata_gm, previous + FA_S2_START_INDEX) == 0 or previous_start != fa_m_start):
                fa_m_start = fa_m_start + 1
                fa_s2_start = dtypes.int64(0)
                row_count = row_count - 1
                fa_first_fd = fa_first_fd + 1
        return _FaRows(fa_m_start, fa_s2_start, fa_first_fd, row_count), fa_joint_cut, fa_joint_slot

    @jit
    def _consistent_geometry(self, row):
        ori = self._kv_valid_width(row)
        cmp = dtypes.int64(0)
        if const_expr(self.has_cmp):
            cmp = self._kv_valid_width(row, True)
        # AscendC aligns ceil(total / 32) to a whole number of base tiles.
        unit = _CONSISTENCY_TARGET_PARTS * self.tile_n
        span = max(dtypes.int64(1), (ori + cmp + unit - 1) // unit)
        ori_tiles = (ori + self.tile_n - 1) // self.tile_n
        cmp_tiles = (cmp + self.tile_n - 1) // self.tile_n
        ori_parts = (ori_tiles + span - 1) // span
        parts = ori_parts + (cmp_tiles + span - 1) // span
        return span, ori_tiles, ori_parts, ori_tiles + cmp_tiles, parts

    @jit
    def _cmp_tiles_rt(self, m_idx: int):
        w = self._csa_valid_w(m_idx)
        return (w + self.tile_n - 1) // self.tile_n

    @jit
    def _ori_tiles_rt(self, m_idx: int):
        w = self._kv_valid_width(m_idx)
        return (w + self.tile_n - 1) // self.tile_n

    @jit
    def _n_end_rt(self, m_idx: int):
        # Runtime query tile count: ORI tiles plus CMP tiles.
        tiles = self._ori_tiles_rt(m_idx)
        if const_expr(self.has_cmp):
            tiles = tiles + self._cmp_tiles_rt(m_idx)
        if self._has_seqused_q != 0:
            tiles = tiles if self._query_valid(m_idx) else dtypes.int64(0)
        return tiles

    @jit
    def _csa_valid_w(self, m_idx: int):
        return self._kv_valid_width(m_idx, True)

    @staticmethod
    def _fp8_e4m3_to_bf16(encoded, mask):
        # The 9201 compiler package does not define the E4M3-to-FP32 v3
        # intrinsic. Widen the E4M3 bit fields directly to exact BF16 values.
        sign = rr.vshl(rr.vbitwise_and(encoded, rr.vdups(0x80, dtypes.uint16), mask=mask), 8, mask=mask)
        absolute = rr.vbitwise_and(encoded, rr.vdups(0x7F, dtypes.uint16), mask=mask)
        normal = rr.vadds(rr.vshl(absolute, 4, mask=mask), 120 << 7, mask=mask)
        # Subnormal E4M3 values are multiples of 2**-9. The leading bit
        # selects one of three exact BF16 exponents.
        subnormal = rr.vselect(
            rr.vdups(118 << 7, dtypes.uint16),
            rr.vdups(0, dtypes.uint16),
            cond_mask=rr.veqs(absolute, 1, mask=mask))
        subnormal = rr.vselect(
            rr.vadds(rr.vshl(absolute, 6, mask=mask), (119 << 7) - 128, mask=mask),
            subnormal,
            cond_mask=rr.vges(absolute, 2, mask=mask))
        subnormal = rr.vselect(
            rr.vadds(rr.vshl(absolute, 5, mask=mask), (120 << 7) - 128, mask=mask),
            subnormal,
            cond_mask=rr.vges(absolute, 4, mask=mask))
        value = rr.vselect(subnormal, normal, cond_mask=rr.vlts(absolute, 8, mask=mask))
        value = rr.vselect(rr.vdups(0x7FC0, dtypes.uint16), value, cond_mask=rr.veqs(absolute, 0x7F, mask=mask))
        return rr.vreinterpret_lanes(rr.vbitwise_or(value, sign, mask=mask), dtypes.bfloat16)

    @jit
    def next_query(self, m_seq, row_count, s2_end):
        stop = row_count
        while m_seq < stop:
            begin, end = self.query_tile_range(m_seq, row_count, s2_end)
            stop = m_seq if end > begin else stop
            m_seq = m_seq if end > begin else m_seq + 1
        return m_seq

    @jit
    def _run_fa(
        self, row_count, s2_end, row_block, row_blocks, blocks, whole_rows, metadata_gm):
        self._init_pipeline()
        if const_expr(self._pair_capable):
            if self._pair_handoff:
                self._init_pair_handoff()
        if is_aic():
            if const_expr(self._shared_v0):
                self._prime_shared_kv_cube()
            self.pipeline_cube(row_count, s2_end)
        else:
            self.pipeline_vector(row_count, s2_end)

        # Library metadata schedules useful work only. In particular, an
        # all-padding/all-empty batch can have no enabled FA cores at all.
        # Partition empty physical rows independently of FA/FD ownership so
        # every O/LSE row is initialized, including unscheduled padding tails.
        # Drain the pipeline first: finalize_empty reuses its output buffers.
        empty_begin = self._query_rows * row_block // row_blocks
        empty_end = self._query_rows * (row_block + 1) // row_blocks
        if const_expr(self.whole_decode and self._dense_cmp):
            if not is_aic():
                self._finish_dense_decode_empty(empty_begin, min(empty_end, self._query_rows))
            return
        if const_expr(self.split_heads):
            empty_end = min(self._query_rows, empty_end)
            if const_expr(self.quant_mode == GROUP_QUANT_MODE_1 and self._dense_ori):
                if self._ori_mask == 4 and self._has_seqused_q == 0 and self._win_left >= 0:
                    empty_begin = self._first_possible_empty_sliding_row(empty_begin, empty_end)
        for m_idx in range(empty_begin, empty_end):
            if self._n_end_rt(m_idx) == 0:
                o_tile = self.output_view(m_idx)
                lse_base = self.lse_base(m_idx)
                vector = self.vector
                if const_expr(self.packed and self._cu_q is None):
                    vector.finalize_empty(o_tile, self._sinks, self._lse, lse_base)
                elif self._has_seqused_q != 0:
                    if self._query_valid(m_idx):
                        vector.finalize_empty(o_tile, self._sinks, self._lse, lse_base)
                    else:
                        vector.finalize_empty(
                            o_tile, self._sinks, self._lse, lse_base, True)
                else:
                    vector.finalize_empty(o_tile, self._sinks, self._lse, lse_base)

        if const_expr(self.whole_decode):
            return

        # The FD records follow one FA record per launched MIX block.
        # The first FD enable bit is a uniform gate for the barrier.
        fd_base = blocks * FA_METADATA_SIZE
        fd_any = _i64(metadata_gm, fd_base + FD_CORE_ENABLE_INDEX)
        needs_fd = self.packed or (not whole_rows and not self._pair_handoff)
        if needs_fd and fd_any != 0:
            global_sync_all()
            # After the barrier, reclaim main-loop UB for the full (64,512) FP32 reduction landing.
            onchip_rewind(reset_sync_id=False)
            vector = self.vector
            vector._setup_fd_reduce_buffers()
            fd_metadata_base = fd_base + self.block_idx * FD_METADATA_SIZE
            fd_enable = _i64(metadata_gm, fd_metadata_base + FD_CORE_ENABLE_INDEX)
            if fd_enable != 0:
                fd_bn2 = _i64(metadata_gm, fd_metadata_base + FD_BN2_IDX_INDEX)
                fd_m = _i64(metadata_gm, fd_metadata_base + FD_M_IDX_INDEX)
                fd_row = self._batch_query_start(fd_bn2) + fd_m
                fd_ws = _i64(metadata_gm, fd_metadata_base + FD_WORKSPACE_IDX_INDEX)
                fd_k = _i64(metadata_gm, fd_metadata_base + FD_WORKSPACE_NUM_INDEX)
                fd_h0 = _i64(metadata_gm, fd_metadata_base + FD_M_START_INDEX)
                fd_workspace = self._fd_workspace_views()
                fd_heads = _i64(metadata_gm, fd_metadata_base + FD_M_NUM_INDEX)
                if const_expr(self.split_heads):
                    for group in range(2):
                        group_start = group * self._first_group_heads
                        group_end = min(group_start + self._first_group_heads, self._total_heads)
                        begin = max(fd_h0, group_start)
                        end = min(fd_h0 + fd_heads, group_end)
                        if begin < end:
                            vector.fd_reduce(
                                fd_workspace,
                                self._out,
                                self._lse,
                                fd_row * self._total_heads + begin,
                                fd_ws + group * row_blocks * FD_SLOTS_PER_CORE,
                                fd_k,
                                begin - group_start,
                                end - begin,
                                prefer_pair=self._shared_v0 and self.quant_mode == GROUP_QUANT_MODE_1)
                else:
                    vector.fd_reduce(
                        fd_workspace,
                        self._out,
                        self._lse,
                        self.output_head_base(fd_row) + fd_h0,
                        fd_ws,
                        fd_k,
                        fd_h0,
                        fd_heads)

    @jit
    def _finish_dense_decode_empty(self, row, end):
        # Only causal CMP restricts visibility to a suffix of the active queries.
        if row < end:
            batch = self._row_batch(row)
            while row < end:
                batch_end = self._batch_query_start(batch + 1)
                stop = min(end, batch_end)
                if row < stop:
                    query_end = batch_end
                    if self._has_seqused_q != 0:
                        query_end = self._batch_query_start(batch) + _i64(self._seqused_q, batch)
                    active_end = min(query_end, stop)
                    ori = self._pool_length(batch, False)
                    first_live = (
                        query_end - ori - self._win_right if ori > 0 else active_end)
                    if row < min(active_end, first_live):
                        cmp = self._pool_length(batch, True)
                        if cmp > 0 and self._cmp_mask == 3:
                            residual = dtypes.int64(0)
                            if self._cmp_ratio != 1:
                                residual = _i64(self._cmp_residual, batch)
                            first_cmp = (
                                query_end
                                - cmp * self._cmp_ratio
                                - residual
                                + self._cmp_ratio
                                - 1)
                            first_live = min(first_live, first_cmp)
                        elif cmp > 0:
                            first_live = row
                        for empty in range(row, min(active_end, first_live)):
                            self.vector.finalize_empty(
                                self.output_view(empty),
                                self._sinks,
                                self._lse,
                                self.lse_base(empty))
                    for padding in range(max(row, active_end), stop):
                        self.vector.finalize_empty(
                            self.output_view(padding),
                            self._sinks,
                            self._lse,
                            self.lse_base(padding),
                            True)
                    row = stop
                batch = batch + 1

    @jit
    def _first_possible_empty_sliding_row(self, row, end):
        if row < end:
            if const_expr(self.whole_decode and (self._split_csa or self.swa_window)):
                batch = self._fa_batch_start
            else:
                batch = self._row_batch(row)
            stop = end
            while row < stop:
                batch_end = self._batch_query_start(batch + 1)
                if batch_end > row:
                    length = self._pool_length(batch, False)
                    # Once the right edge reaches zero, subsequent windows
                    # in this unpadded batch also contain at least one token.
                    live = length > 0 and (
                        self._win_right < 0
                        or row - batch_end + length + self._win_right >= 0)
                    stop = stop if live else row
                    row = min(batch_end, end) if live else row
                batch = batch + 1
        return row

    @jit
    def _pair_link(self, owner):
        start = owner * _ONLINE_WORDS
        return self._ws.view(dtypes.float32)[start : start + _ONLINE_WORDS,]

    @jit
    def _init_pair_handoff(self):
        if not is_aic():
            link = self._pair_link(dtypes.int64(self.block_idx))
            with vf(mode="simd"):
                mask = rr.full_mask(elem_bits=32)
                rr.vstore(self._split_max, 0, rr.vdups(0.0, dtypes.float32), mask)
            mem_copy(link[0:_ONLINE_STATS,], self._split_max[0:_ONLINE_STATS,])
        global_sync_all()

    @jit
    def _send_stats(self, link, sum_slot):
        mem_copy(link[_ONLINE_STATS : _ONLINE_STATS + N1,], self.vector.sm_max_tb[sum_slot].view(N1))
        mem_copy(link[_ONLINE_STATS + N1 : _ONLINE_OUTPUT,], self.vector.sm_sum_tb[sum_slot].view(N1))
        vec_sync_all()
        data_barrier(scope="gm")
        vec_store_bypass(link.view(dtypes.int32).ptr(0), dtypes.int32(1))

    @jit
    def _accept_stats(self, link, sum_slot):
        flag = link.view(dtypes.int32).ptr(0)
        while load_bypass(flag) != 1:
            data_barrier(scope="gm")
        data_barrier(scope="gm")
        mem_copy(self.vector.sm_max_tb[sum_slot].view(N1), link[_ONLINE_STATS : _ONLINE_STATS + N1,])
        mem_copy(self.vector.sm_sum_tb[sum_slot].view(N1), link[_ONLINE_STATS + N1 : _ONLINE_OUTPUT,])
        vec_sync_all()

    @jit
    def _send_online_output(self, link, slot):
        # Half 1 has retired. Both raw FP32 panels now belong to this row.
        target = link[_ONLINE_OUTPUT:_ONLINE_WORDS,].view(2 * N1, 256)
        mem_copy(target, slot[0 : 2 * N1, None])
        vec_sync_all()
        data_barrier(scope="gm")
        vec_store_bypass(link.view(dtypes.int32).ptr(_ONLINE_HEADER_WORDS), dtypes.int32(1))

    @jit
    def _accept_online_output(self, link, slot):
        # The first suffix PV lands in the third panel. Its two running
        # accumulator panels are free until the current V2 updates them.
        flag = link.view(dtypes.int32).ptr(_ONLINE_HEADER_WORDS)
        while load_bypass(flag) != 1:
            data_barrier(scope="gm")
        data_barrier(scope="gm")
        source = link[_ONLINE_OUTPUT:_ONLINE_WORDS,].view(2 * N1, 256)
        mem_copy(slot[0 : 2 * N1, None], source)
        vec_sync_all()

    @jit
    def _use_whole_row_schedule(self, blocks):
        sparse_ori_only = self.has_ori and not self.has_cmp and self._ori_idx is not None
        if const_expr(self.quant_mode == GROUP_QUANT_MODE_2 and self._shared_v0 and sparse_ori_only):
            # Keep short sparse rows together to preserve online BF16 probability rounding.
            return self._query_rows >= blocks and self._ori_idx.shape[1] <= 4 * self.tile_n
        if const_expr(self.quant_mode == GROUP_QUANT_MODE_2 and self.has_ori and self.has_cmp):
            # A split across the ORI/CMP boundary rounds BF16 probabilities at
            # two independent maxima. Keep short rows on their first owner when
            # there are enough query rows to occupy the row blocks.
            return (
                self._query_rows >= blocks
                and self._ori_bt.shape[1] * self._pa_phys.shape[1] <= self.tile_n
                and self._cmp_bt.shape[1] * self._pa_phys_cmp.shape[1] <= self.tile_n)
        if const_expr(self._mode1_pa and self._dense_ori and self._dense_cmp):
            batches = self._cu_q.shape[1] - 1
            queries_per_core = _WHOLE_ROW_QUERIES_PER_CORE
            if const_expr(self.split_heads and self.dense_ori_page_bits == _DENSE_PREFILL_ORI_PAGE_BITS):
                queries_per_core = _WHOLE_ROW_BATCHES_PER_CORE
            return (
                self._cmp_bt.shape[1] * self._pa_phys_cmp.shape[1] <= _TILE_ROWS
                and (
                    self.dense_ori_page_bits == _DENSE_PREFILL_ORI_PAGE_BITS
                    or batches >= blocks * _WHOLE_ROW_BATCHES_PER_CORE)
                and self._query_rows >= blocks * queries_per_core
                and self._win_left >= 0
                and self._win_right >= 0
                and self._win_left + self._win_right + 1 <= self.tile_n)
        return False

    @jit
    def _use_ordinary_swa(self, row_blocks):
        ordinary = False
        if self._cu_q.shape[1] == 2 and self._win_right == 0:
            active_rows = self._batch_query_start(1)
            if self._has_seqused_q != 0:
                active_rows = _i64(self._seqused_q, 0)
            history = self._pool_length(0, False) - active_rows
            # The first FA owner handles the growing prefix. Compare that
            # prefix with half a core's average query span.
            short_rows = min(self._query_rows, self._win_left - history)
            ordinary = (
                active_rows == self._query_rows
                and history >= 0
                and 2 * short_rows * row_blocks >= self._query_rows)
        return ordinary

    @jit
    def _run_ordinary_swa(self, row_count, s2_end):
        # All query rows are valid in this branch and each owns one KV tile.
        self.swa_window = False
        self._cache_dense_window = False
        self._init_pipeline()
        if is_aic():
            if const_expr(self._shared_v0):
                self._prime_shared_kv_cube()
            self.pipeline_cube(row_count, s2_end)
        else:
            self.pipeline_vector(row_count, s2_end)
        self.swa_window = True
        self._cache_dense_window = True

    @jit
    def _init_pipeline(self):
        self.matmul = Matmul(
            self.tile_cube_m,
            self.tile_n,
            full_heads=self.full_heads,
            kv_slots=2 if self._cache_dense_window else _KV_RING,
            cached_fd=self.cached_fd,
            defer_last_tile=self.defer_last_tile,
            shared_v0=self._shared_v0)
        self.p_l1 = self.matmul.p_l1
        self._setup_main_ub()

    @jit
    def _cached_width_and_last(self, n, ori_tiles, ori, cmp, end):
        valid = min(self.tile_n, ori - n * self.tile_n)
        if n >= ori_tiles:
            valid = min(self.tile_n, cmp - (n - ori_tiles) * self.tile_n)
        last = dtypes.int64(1) if n + 1 == end else dtypes.int64(0)
        return valid, last

    @jit
    def _cached_task(self, begin, end, i, ori, cmp):
        n = begin + i
        ori_tiles = (ori + self.tile_n - 1) // self.tile_n
        valid, last = self._cached_width_and_last(n, ori_tiles, ori, cmp, end)
        return SimpleNamespace(
            m=dtypes.int64(0),
            n=n,
            t=dtypes.int64(i),
            first=dtypes.int64(1 if i == 0 else 0),
            last=last,
            sum_slot=0,
            valid=valid,
            ori_tiles=ori_tiles)

    @jit
    def _prepare_cached_tile(self, task, geometry, score_cache):
        if const_expr(self._shared_v0):
            if is_aic():
                self._load_shared_kv()
            else:
                self._produce_shared_kv(task, task.t, geometry)
        elif not is_aic():
            left = self.matmul.cached_kv[0][0].next_write()
            right = self.matmul.cached_kv[0][1].next_write()
            for half in range_constexpr(2):
                self.gather_quantized(task, half, geometry)
                raw = self.raw_kv.next_read()
                self._dequant_local_half(task, raw, (left, right), half, -1, save_first=True)
        if is_aic():
            self.matmul_qk(0, self._cached_tile_kv(), task.valid <= _TILE_ROWS)
        if not is_aic():
            if const_expr(self._shared_v0):
                handed_off = score_cache
            else:
                handed_off = self.qk_ub.next_read()
            self.vector.prefix_peak_dn(0, handed_off, score_cache, self._scale, task.valid)

    @jit
    def _cached_tile_kv(self):
        if const_expr(self._shared_v0):
            return self.matmul.shared_cached_kv[0], self.matmul.shared_cached_kv[1]
        left, right = self.matmul.cached_kv[0]
        return left.next_read(), right.next_read()

    @jit
    def _consume_cached_tile(self, task, score_cache, final_task=None, geometry=None):
        if not is_aic():
            if const_expr(not self._shared_v0):
                for feature in range_constexpr(2):
                    target = from_tensor(
                        self.matmul.cached_kv[0][feature].next_write(),
                        layout=make_layout((self.tile_n * _KV_FEATURES,)),
                        data_format="nd")
                    mem_copy(target[0:_NZ_ROW,], self.kv_first_block[feature].view(_NZ_ROW))
            vector = self.vector
            score = score_cache
            if task.n == 0:
                vector._softmax_dn(
                    0,
                    0,
                    self._scale,
                    True,
                    score,
                    task.valid,
                    self._sinks is not None,
                    vector.sm_exp_tb[0])
            else:
                vector._softmax_dn(
                    0,
                    0,
                    self._scale,
                    False,
                    score,
                    task.valid,
                    self._sinks is not None,
                    vector.sm_exp_tb[0])
            p = self.p_l1.next_write()
            if self._short_tiles and task.valid <= _TILE_ROWS:
                self._publish_probabilities(p, vector.p_out, _TILE_ROWS)
            else:
                self._publish_probabilities(p, vector.p_out, self.tile_n)
            if const_expr(final_task is not None):
                if task.last == 0:
                    # The preceding P is in L1. Its cached score may now be
                    # overwritten by the raw input for the final KV tile.
                    left = self.matmul.cached_kv[1][0].next_write()
                    right = self.matmul.cached_kv[1][1].next_write()
                    for half in range_constexpr(2):
                        self.gather_quantized(final_task, half, geometry)
                        raw = self.raw_kv.next_read()
                        self._dequant_local_half(final_task, raw, (left, right), half, -1)
        if is_aic():
            kv = self._cached_tile_kv()
            self.cube_pv(kv, 0, task.n, task.first, task.valid <= _TILE_ROWS)
            if const_expr(final_task is not None):
                if task.last == 0:
                    final_kv = (
                        self.matmul.cached_kv[1][0].next_read(),
                        self.matmul.cached_kv[1][1].next_read())
                    self.matmul_qk(0, final_kv, final_task.valid <= _TILE_ROWS)
                    self.cube_pv(
                        final_kv, 0, final_task.n, 0, final_task.valid <= _TILE_ROWS)
        if not is_aic():
            self.consume_pv_half(task, 0)
            self.consume_pv_half(task, 1)
            if const_expr(final_task is not None):
                if task.last == 0:
                    self.stage_softmax(final_task, self.qk_ub.next_read(), self.p_l1.next_write())
                    self.consume_pv_half(final_task, 0)
                    self.consume_pv_half(final_task, 1)

    @jit
    def _run_cached_fd(self):
        # Retain a single shard's QK and KV across the grid-wide peak exchange.
        blocks = dtypes.int64(get_block_num())
        row_blocks = blocks // 2 if const_expr(self.split_heads) else blocks
        row_block = (
            self.block_idx // 2 if const_expr(self.split_heads) else self.block_idx)
        owners = row_blocks // self._query_rows
        row = min(row_block // owners, self._query_rows - 1)
        part = row_block - row * owners
        batch = self._row_batch(row)
        window, tiles, _ = self._query_kv_geometry(row, batch, dtypes.int64(-1), dtypes.int64(0))
        batch, _, first, ori, cmp = window
        count = min(tiles, owners)
        divisor = max(dtypes.int64(1), count)
        quotient, extra = tiles // divisor, tiles % divisor
        if const_expr(self.defer_last_tile):
            # Symmetric launch, host bound: tiles <= owners + 1. At most
            # the last active owner has a second tile.
            begin = part
            end = tiles if part + 1 == count else part + 1
        else:
            begin = part * quotient + min(part, extra)
            end = begin + quotient + (1 if part < extra else 0)
        active = part < count
        row_slot = row * owners
        self._m_start = row
        self._s2_start = begin
        self._first_fd = row_slot + part
        self._first_split_row = dtypes.int64(0)
        self._last_split_row = dtypes.int64(-1)
        self._joint_cut = dtypes.int64(-1)
        self._joint_slot = dtypes.int64(-1)
        self._reuse_dense_kv = False
        self._init_pipeline()
        if const_expr(self._shared_v0):
            # This variant issues one QK per owner. Retain and scale that
            # landing in place until V1 has published its probabilities.
            score_cache = self.qk_ub.next_read()
        else:
            score_cache = self.local_score
        _, fd_ms = self._fd_workspace_views()
        peaks = fd_ms.view(blocks * FD_SLOTS_PER_CORE * 2, N1)
        # Within each head group's contiguous slot range, each FA owner uses one slot.
        # The spare half of that range fits its compact per-shard maxima.
        first_peak = self._fd_slot(row_blocks) * 2 + row_slot
        if active:
            if is_aic():
                self.matmul.load_q_wide(self.query_view(0), 0, False)
                self.matmul.load_q_wide(self.query_view(0), 0, True)
        if const_expr(self._shared_v0):
            if is_aic():
                self._prime_shared_kv_cube()
        if active and begin < end:
            task = self._cached_task(begin, end, 0, ori, cmp)
            self._prepare_cached_tile(task, (batch, first, ori, cmp), score_cache)
        if const_expr(self._shared_v0):
            if not is_aic():
                self._wait_shared_v0_credits()
        if active:
            if (not self.defer_last_tile or part + 1 < count) and not is_aic():
                mem_copy(peaks[first_peak + part : first_peak + part + 1, None], self.vector.sm_max_tb[0].view(1, N1))
        global_sync_all()
        if active:
            if part > 0 and not is_aic():
                self.vector.seed_cached_prefix(peaks, first_peak, part)
            if begin < end:
                task = self._cached_task(begin, end, 0, ori, cmp)
                if const_expr(self.defer_last_tile):
                    final_task = self._cached_task(begin, end, 1, ori, cmp)
                    self._consume_cached_tile(task, score_cache, final_task, (batch, first, ori, cmp))
                else:
                    self._consume_cached_tile(task, score_cache)
        elif tiles == 0 and part == 0:
            if self._has_seqused_q != 0 and not self._query_valid(row):
                self.vector.finalize_empty(
                    self.output_view(row),
                    self._sinks,
                    self._lse,
                    self.lse_base(row),
                    True)
            else:
                self.vector.finalize_empty(self.output_view(row), self._sinks, self._lse, self.lse_base(row))
        global_sync_all()
        onchip_rewind(reset_sync_id=False)
        self.vector._setup_fd_reduce_buffers()
        if tiles > 0 and part < owners:
            heads = self.num_heads()
            h0 = part * heads // owners
            h1 = (part + 1) * heads // owners
            if h0 < h1:
                fd_workspace = self._fd_workspace_views()
                self.vector.bulk_fd_reduce(
                    fd_workspace,
                    self._out,
                    self._lse,
                    self.output_head_base(row) + h0,
                    self._fd_slot(row_slot),
                    count,
                    h0,
                    h1 - h0)

    @jit
    def _consistent_fa_interval(self, metadata, owner, lower, upper):
        fa = owner * FA_METADATA_SIZE
        start = dtypes.int64(0)
        stop = dtypes.int64(0)
        if _i64(metadata, fa) != 0:
            b0 = _i64(metadata, fa + FA_BN2_START_INDEX)
            b1 = _i64(metadata, fa + FA_BN2_END_INDEX)
            r0 = self._batch_query_start(b0) + _i64(metadata, fa + FA_M_START_INDEX)
            r1 = self._batch_query_start(b1) + _i64(metadata, fa + FA_M_END_INDEX)
            start = max(lower, r0 * self._parts + min(self._parts, _i64(metadata, fa + FA_S2_START_INDEX)))
            stop = min(upper, r1 * self._parts + min(self._parts, _i64(metadata, fa + FA_S2_END_INDEX)))
        return start, stop

    @jit
    def _run_consistent(self, metadata, wave_start):
        # Each logical job is one fixed reduction block in one query. Metadata
        # assigns contiguous job intervals to FA cores. FA ownership can change
        # with the batch, while slot order and all arithmetic stay row-local.
        blocks = self._ws.shape[0]
        row_blocks = blocks // 2 if const_expr(self.split_heads) else blocks
        row_block = (
            self.block_idx // 2 if const_expr(self.split_heads) else self.block_idx)
        self._wave_start = wave_start
        fd_bytes = self._ws.shape[1]
        if const_expr(self._shared_v0):
            fd_bytes -= _SHARED_KV_BYTES_PER_CORE
        self._parts = fd_bytes // (FD_SLOT_ELEMS * 4)
        wave_end = min(wave_start + row_blocks, self._query_rows)
        lower, upper = wave_start * self._parts, wave_end * self._parts
        start, stop = self._consistent_fa_interval(metadata, self.block_idx, lower, upper)
        self._m_start = start
        self._s2_start = dtypes.int64(0)
        self._first_split_row = dtypes.int64(-1)
        self._last_split_row = dtypes.int64(-1)
        self._joint_cut = dtypes.int64(-1)
        self._init_pipeline()
        jobs = max(dtypes.int64(0), stop - start)
        if is_aic():
            if const_expr(self._shared_v0):
                self._prime_shared_kv_cube()
            self.pipeline_cube(jobs, dtypes.int64(0))
        else:
            self.pipeline_vector(jobs, dtypes.int64(0))
        row = wave_start + row_block
        if row < wave_end:
            if self._n_end_rt(row) == 0:
                if const_expr(self.packed and self._cu_q is None):
                    self.vector.finalize_empty(self.output_view(row), self._sinks, self._lse, self.lse_base(row))
                elif self._has_seqused_q != 0 and not self._query_valid(row):
                    self.vector.finalize_empty(
                        self.output_view(row),
                        self._sinks,
                        self._lse,
                        self.lse_base(row),
                        True)
                else:
                    self.vector.finalize_empty(self.output_view(row), self._sinks, self._lse, self.lse_base(row))
        global_sync_all()
        onchip_rewind(reset_sync_id=False)
        self.vector._setup_fd_reduce_buffers()
        if row < wave_end:
            if self._n_end_rt(row) > 0:
                span, ori_tiles, ori_parts, tiles, parts = self._consistent_geometry(row)
                fd_o, fd_ms = self._fd_workspace_views()
                self.vector.fd_left_fold(
                    fd_o,
                    fd_ms,
                    self._out,
                    self._lse,
                    self.output_head_base(row),
                    self._fd_slot(row_block * self._parts),
                    parts)

    @jit
    def _setup_main_ub(self):
        tile_n = self.tile_n
        # Both feature halves retain their FP32 accumulator across tiles. A
        # single 256-column landing is released after each half's V2/writeback.
        self.result_channel = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((3 * self.tile_cube_m, 256)),
            depth=1,
            data_format="nd")
        score_shape = (tile_n, self.tile_cube_m)
        self.qk_ub = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout(score_shape),
            depth=1,
            data_format="nd")
        if const_expr(self._local_mode1):
            # V1 publishes P before V0 reuses slot 1. A full tile writes 0,1,0,1.
            self._local_nz = [
                Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((D // _NZ_ROW, _GROUP_V0_ROWS + 1, _NZ_ROW)))
                for _ in range(2)]
        self.vector = Vector(
            self.tile_cube_m,
            tile_n,
            full_heads=self.full_heads,
            num_heads=self.num_heads(),
            has_sinks=(self._sinks is not None),
            quant_mode=self.quant_mode,
            short_tiles=self._short_tiles,
            p_storage=self._local_nz[1] if const_expr(self._local_mode1) else None,
            paired_p=(self._split_csa and not self.cached_fd))
        if const_expr(self._sinks is not None):
            self.vector.load_sinks(self._sinks)
        packed_ori = self.packed and self.has_ori
        if const_expr(self.quant_mode == GROUP_QUANT_MODE_2 or self._has_fp8_magnitude_table or packed_ori):
            self.fp8_lut = Buffer(MemLoc.UB, dtypes.uint16, make_layout((256,)))
            self._init_fp8_lut()
        raw_layout = make_layout((tile_n // 2, self.raw_row_bytes))
        if const_expr(self.quant_mode != MIXED_QUANT_MODE):
            # Reserve space for the full-width VF load of the final RoPE half.
            raw_rows = _GROUP_V0_ROWS if const_expr(self._shared_v0) else tile_n // 2
            raw_layout = make_layout((raw_rows * self.raw_row_bytes + ROPE_BYTES,))
        self.raw_kv = RingBuffer(
            MemLoc.UB,
            dtypes.uint8,
            raw_layout,
            depth=1 if self.cached_fd and not self._shared_v0 else _V0_INPUT_DEPTH)
        if const_expr(self.cached_fd and not self._shared_v0):
            # Local V0's raw slot can retain the score after the gather has drained.
            self.local_score = from_tensor(
                self.raw_kv.next_read(),
                dtype=dtypes.float32,
                layout=make_layout(score_shape),
                data_format="nd")
            self.kv_first_block = [
                Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, _NZ_ROW)))
                for _ in range(2)]
        if const_expr(self.inline_pa):
            page_entries = (
                _GROUP_INLINE_ADDR_PAGE_ENTRIES
                if const_expr(self.quant_mode == GROUP_QUANT_MODE_1)
                else _INLINE_ADDR_PAGE_ENTRIES)
            if const_expr(self._local_mode1):
                # Page table and indices are transient. The int64 offsets stay live.
                scratch = from_tensor(
                    self._local_nz[0], dtype=dtypes.int32,
                    layout=make_layout((page_entries + _INLINE_CMP_CAPACITY,)), data_format="nd")
                self._inline_pages = scratch[0:page_entries,]
            else:
                self._inline_pages = Buffer(MemLoc.UB, dtypes.int32, make_layout((page_entries,)))
            capacity = _INLINE_ADDR_COLUMNS
            if const_expr(self._can_filter_inline):
                capacity = _SHARED_CMP_CAPACITY if const_expr(self._shared_v0) else _INLINE_CMP_CAPACITY
                self._inline_stats = Buffer(MemLoc.UB, dtypes.int32, make_layout((8,)))
            if const_expr(self._local_mode1):
                self._inline_indices = scratch[page_entries:page_entries + capacity,]
            else:
                self._inline_indices = Buffer(MemLoc.UB, dtypes.int32, make_layout((capacity,)))
            offset_dtype = (
                dtypes.int64
                if const_expr(self.quant_mode == GROUP_QUANT_MODE_1)
                else dtypes.int32)
            self._inline_offsets = Buffer(MemLoc.UB, offset_dtype, make_layout((1, capacity)))
        if const_expr(not self.inline_pa or self.quant_mode == GROUP_QUANT_MODE_1):
            self.kv_offsets = Buffer(MemLoc.UB, dtypes.int64, make_layout((tile_n // 2,)))
        if const_expr(self._mode1_pa and (self._dense_ori or self._dense_cmp)):
            self._dense_pages = Buffer(MemLoc.UB, dtypes.int32, make_layout((_TILE_ROWS,)))
        # A saved FD maximum can span several gathers on the shared offset buffer.
        if const_expr(not self.whole_decode):
            self._split_max = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.tile_cube_m,)))
        v0_rows = (
            _GROUP_V0_ROWS
            if const_expr(self.quant_mode == GROUP_QUANT_MODE_1 or self._shared_v0)
            else _TILE_ROWS)
        if const_expr(not self._local_mode1):
            self._v0_out = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout(((D if self._shared_v0 else _KV_FEATURES) // 16, v0_rows + 1, 16)),
                depth=1 if const_expr(self.quant_mode == GROUP_QUANT_MODE_2 and not self._shared_v0) else 2)

    @jit
    def _ordered_local_row(self, ordinal):
        physical = ordinal
        if const_expr(self._pair_capable):
            if self._swap_pair_rows and (ordinal == 0 or ordinal == self._fa_span - 1):
                physical = self._fa_span - 1 - ordinal
        return physical

    @jit
    def _m_idx(self, m_seq: int):
        if const_expr(self.consistent):
            return (self._m_start + m_seq) // self._parts
        if const_expr(self._pair_capable and not self._grouped_schedule):
            return self._m_start + self._ordered_local_row(m_seq)
        return self._m_start + m_seq

    @jit
    def _query_valid(self, m_idx: int):
        batch = self._row_batch(m_idx)
        return m_idx - self._batch_query_start(batch) < _i64(self._seqused_q, batch)

    @jit
    def _right_aligned_query(self, row, batch, kv_length):
        first = self._batch_query_start(batch)
        q_length = self._batch_query_start(batch + 1) - first
        if self._has_seqused_q != 0:
            q_length = _i64(self._seqused_q, batch)
        return row - first + kv_length - q_length

    @jit
    def _pool_length(self, batch, is_cmp):
        if const_expr(is_cmp):
            used, has_used = self._cmp_used, self._has_cmp_used
            pool, prefix = self._pa_phys_cmp, self._cmp_bt
        else:
            used, has_used = self._ori_used, self._has_ori_used
            pool, prefix = self._pa_phys, self._ori_bt
        # Dense and masked PA inputs always carry seqused_kv.
        if const_expr(self.layout_kv == "PA_BBND" and self.quant_mode == GROUP_QUANT_MODE_1):
            return _i64(used, batch)
        length = dtypes.int64(0)
        if has_used != 0:
            length = _i64(used, batch)
        else:
            if const_expr(self.layout_kv == "TND"):
                length = _i64(prefix, batch + 1) - _i64(prefix, batch)
            elif const_expr(self.layout_kv == "BSND"):
                length = dtypes.int64(pool.shape[1])
            else:
                length = dtypes.int64(prefix.shape[1]) * pool.shape[1]
        return length

    @jit
    def _ori_range(self, row, batch, offset=None, length=None):
        if const_expr(length is None):
            length = self._pool_length(batch, False)
        if const_expr(offset is None):
            center = self._right_aligned_query(row, batch, length)
        else:
            center = length + offset
        first = dtypes.int64(0)
        stop = length
        if self._ori_mask == 3:
            stop = min(length, center + 1)
        elif self._ori_mask == 4:
            if self._win_left >= 0:
                first = max(first, center - self._win_left)
            stop = length
            if self._win_right >= 0:
                stop = min(length, center + self._win_right + 1)
        return first, max(dtypes.int64(0), stop - first)

    @jit
    def _cmp_causal_length(self, row, batch, offset=None, length=None):
        if const_expr(length is None):
            length = self._pool_length(batch, True)
        width = length
        if self._cmp_mask == 3:
            residual = dtypes.int64(0)
            if self._cmp_ratio != 1:
                residual = _i64(self._cmp_residual, batch)
            expanded_length = length * self._cmp_ratio + residual
            if const_expr(offset is None):
                center = self._right_aligned_query(row, batch, expanded_length)
            else:
                center = expanded_length + offset
            width = max(dtypes.int64(0), min(length, (center + 1) // self._cmp_ratio))
        return width

    @jit
    def _sparse_width_with_kv_bounds(self, row, length, used, has_used, pool, prefix):
        if has_used != 0:
            length = min(length, _i64(used, self._row_batch(row)))
        elif const_expr(self.layout_kv == "BSND"):
            length = min(length, pool.shape[1])
        elif const_expr(self.layout_kv == "TND"):
            batch = self._row_batch(row)
            length = min(length, _i64(prefix, batch + 1) - _i64(prefix, batch))
        return length

    @jit
    def _compact_side(self, is_cmp):
        if const_expr(self.packed):
            return False
        indices = self._cmp_idx if const_expr(is_cmp) else self._ori_idx
        if const_expr(indices is None):
            return False
        if const_expr(self.quant_mode == GROUP_QUANT_MODE_2):
            # A -1 terminates the candidate prefix even without a causal mask.
            return True
        return self._cmp_mask == 3 if const_expr(is_cmp) else self._ori_mask != 0

    @jit
    def _logical_range(self, row, batch, is_cmp):
        length = self._pool_length(batch, is_cmp)
        if const_expr(is_cmp):
            return dtypes.int64(0), self._cmp_causal_length(row, batch, length=length)
        return self._ori_range(row, batch, length=length)

    @jit
    def _filtered_width(self, row, is_cmp):
        offsets = self._cmp_offsets if const_expr(is_cmp) else self._ori_offsets
        return load_bypass(offsets.ptr((row - self._wave_start, offsets.shape[1] - 1)))

    @jit
    def _page_quant_range(self, row, batch, is_cmp):
        indices = self._cmp_idx if const_expr(is_cmp) else self._ori_idx
        if const_expr(indices is None):
            return self._logical_range(row, batch, is_cmp)
        return dtypes.int64(0), self._filtered_width(row, is_cmp)

    @jit
    def _inline_schedule_width(self, row, width, batch):
        # Both pipes schedule the same upper bound. The row's AIV supplies
        # the exact valid width to gather and softmax.
        if self._local_cmp:
            owner = self._row_batch(row) if const_expr(batch is None) else batch
            width = min(width, self._cmp_causal_length(row, owner))
        else:
            width = self._filtered_width(row, True)
        return width

    @jit
    def _kv_valid_width(self, row, is_cmp=False, batch=None):
        if const_expr(not is_cmp and not self.has_ori):
            return dtypes.int64(0)
        if const_expr(self.quant_mode == GROUP_QUANT_MODE_2):
            _, width = self._page_quant_range(row, self._row_batch(row), is_cmp)
            return width
        if const_expr(is_cmp):
            if const_expr(self._dense_cmp):
                return self._cmp_causal_length(row, self._row_batch(row))
            indices, lengths = self._cmp_idx, self._cmp_topk_length
        else:
            if const_expr(self._dense_ori):
                _, width = self._ori_range(row, self._row_batch(row))
                return width
            indices, lengths = self._ori_idx, self._ori_topk_length
        width = dtypes.int64(indices.shape[1])
        if const_expr(self.quant_mode == GROUP_QUANT_MODE_1):
            if self._compact_side(is_cmp):
                if const_expr(is_cmp and self._can_filter_inline):
                    width = self._inline_schedule_width(row, width, batch)
                else:
                    width = self._filtered_width(row, is_cmp)
            else:
                width = min(width, _i64(lengths, row))
                if const_expr(is_cmp):
                    used, has_used, pool, prefix = (
                        self._cmp_used, self._has_cmp_used, self._pa_phys_cmp, self._cmp_bt)
                else:
                    used, has_used, pool, prefix = (
                        self._ori_used, self._has_ori_used, self._pa_phys, self._ori_bt)
                width = self._sparse_width_with_kv_bounds(
                    row, width, used, has_used, pool, prefix)
                width = _valid_sparse_prefix(indices, row, width)
        elif const_expr(self.packed):
            if const_expr(lengths is not None):
                width = min(width, _i64(lengths, row))
            # Mode 4 may supply a full top-k length for a row padded entirely with -1.
            width = _valid_sparse_prefix(indices, row, width)
        return width

    @jit
    def _init_fp8_lut(self):
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=16)
            starts = (0,) if const_expr(self._xor_fp8_sign) else (0, 128)
            for start in starts:
                encoded = rr.varange(start, dtypes.uint16)
                values = self._fp8_e4m3_to_bf16(encoded, mask)
                bits = rr.vreinterpret_lanes(values, dtypes.uint16)
                if const_expr(self._xor_fp8_sign):
                    # x=m or m+128. The two BF16 encodings differ by exactly
                    # 0x8000, as do the 16-bit values x<<8 for this pair.
                    bits = rr.vbitwise_xor(bits, rr.vshl(encoded, 8, mask=mask), mask=mask)
                rr.vstore(self.fp8_lut, start, bits, mask)

    @jit
    def _antiquant_inline_scale_fp8(self, raw, out, row_start, valid_rows, output_rows):
        pairs = D // (2 * GROUP_SIZE)
        raw_rows = _GROUP_V0_ROWS if const_expr(self._shared_v0) else _TILE_ROWS
        bf16 = from_tensor(
            raw,
            layout=make_layout((raw_rows, GROUP_ROW_BYTES // 2)),
            dtype=dtypes.bfloat16,
            data_format="nd")
        with vf(mode="simd"):
            half_mask, _ = rr.update_mask(GROUP_SIZE, elem_bits=16)
            full_mask = rr.full_mask(elem_bits=16)
            if not self._cache_dense_window or valid_rows > 0:
                sign_mask = rr.vdups(0x80, dtypes.uint16)
                if const_expr(self._has_fp8_magnitude_table):
                    magnitude_lut = rr.vload(self.fp8_lut, 0)
                else:
                    magnitude_lut = rr.vreinterpret_lanes(
                        self._fp8_e4m3_to_bf16(rr.varange(0, dtypes.uint16), full_mask),
                        dtypes.uint16)
                for row in cannbotdsl.range(dtypes.int32(0), dtypes.int32(valid_rows), dtypes.int32(1), unroll=1):
                    byte_base = (row_start + row) * GROUP_ROW_BYTES
                    scale_index = (byte_base + GROUP_PAYLOAD_BYTES) // 2
                    scales16 = rr.vload_broadcast(bf16, scale_index, mode="elem2datablock")
                    lower, upper = rr.vinterleave(scales16, scales16)
                    scales0, scales1 = rr.vinterleave(lower, lower)
                    scales2, scales3 = rr.vinterleave(upper, upper)
                    scales = (scales0, scales1, scales2, scales3)
                    for pair in range_constexpr(pairs):
                        col = pair * (2 * GROUP_SIZE)
                        tail = col + GROUP_SIZE == NOPE_WIDTH
                        mask = half_mask if const_expr(tail) else full_mask
                        encoded = rr.vreinterpret_lanes(
                            rr.vload_unpack(raw, byte_base + ROPE_BYTES + col, unpack_mode="b8_to_b16"),
                            dtypes.uint16)
                        # A 16-bit register gather wraps indices modulo its 128 lanes.
                        magnitude = rr.vgather_reg(magnitude_lut, encoded)
                        if const_expr(self._xor_fp8_sign):
                            bits = rr.vbitwise_xor(magnitude, rr.vshl(encoded, 8, mask=mask), mask=mask)
                        else:
                            sign = rr.vshl(rr.vbitwise_and(encoded, sign_mask, mask=mask), 8, mask=mask)
                            bits = rr.vbitwise_or(magnitude, sign, mask=mask)
                        values = rr.vreinterpret_lanes(bits, dtypes.bfloat16)
                        scale = rr.vreinterpret_lanes(scales[pair], dtypes.bfloat16)
                        values = rr.vmul(values, scale, mask=mask)
                        self._v0_store(out, row, col, values, mask, _GROUP_V0_ROWS)
                        if const_expr(tail):
                            rope = rr.vload(bf16, byte_base // 2)
                            self._v0_store(
                                out,
                                row,
                                col + GROUP_SIZE,
                                rope,
                                half_mask,
                                _GROUP_V0_ROWS)
            zero = rr.vdups(0.0, dtypes.bfloat16)
            for row in cannbotdsl.range(dtypes.int32(valid_rows), dtypes.int32(output_rows), dtypes.int32(1), unroll=1):
                for pair in range_constexpr(pairs):
                    self._v0_store(
                        out, row, pair * (2 * GROUP_SIZE), zero, full_mask, _GROUP_V0_ROWS)
            if const_expr(self.cached_fd):
                # Cached FD also reads the first NZ blocks on the vector pipe.
                rr.vmem_bar("vst_vld")

    @jit
    def _antiquant_page_scale_fp8(self, raw, out, feature_half, valid_rows=None):
        rows = _GROUP_V0_ROWS if const_expr(feature_half is None) else _TILE_ROWS
        features = D if const_expr(feature_half is None) else _KV_FEATURES
        start_group = 0 if const_expr(feature_half is None) else feature_half * (_KV_FEATURES // GROUP_SIZE)
        valid = rows if const_expr(valid_rows is None) else valid_rows
        raw_words = from_tensor(
            raw,
            layout=make_layout((rows, GROUP_ROW_BYTES // 2)),
            dtype=dtypes.uint16,
            data_format="nd")
        rope = from_tensor(raw_words, dtype=dtypes.bfloat16)
        with vf(mode="simd"):
            mask, _ = rr.update_mask(GROUP_SIZE, elem_bits=16)
            for row in range(valid):
                byte_base = row * GROUP_ROW_BYTES
                scale_base = (byte_base + GROUP_PAYLOAD_BYTES) // 2
                for local_group in range_constexpr(features // GROUP_SIZE):
                    group = start_group + local_group
                    col = local_group * GROUP_SIZE
                    if const_expr(group * GROUP_SIZE == NOPE_WIDTH):
                        values = rr.vload(rope, (byte_base + NOPE_WIDTH) // 2)
                    else:
                        encoded = rr.vreinterpret_lanes(
                            rr.vload_unpack(raw, byte_base + group * GROUP_SIZE, unpack_mode="b8_to_b16"),
                            dtypes.uint16)
                        indices = rr.vbitwise_and(encoded, rr.vdups(255, dtypes.uint16), mask=mask)
                        values = rr.vreinterpret_lanes(rr.vgather(self.fp8_lut, indices, mask=mask), dtypes.bfloat16)
                        pair = rr.vload_broadcast(raw_words, scale_base + group // 2)
                        exponent = rr.vbitwise_and(
                            rr.vshr(pair, 8 * (group % 2), mask=mask),
                            rr.vdups(255, dtypes.uint16),
                            mask=mask)
                        scale_bits = rr.vselect(
                            rr.vdups(0x0040, dtypes.uint16),
                            rr.vshl(exponent, 7, mask=mask),
                            cond_mask=rr.veqs(exponent, 0, mask=mask))
                        scale_bits = rr.vselect(
                            rr.vdups(0x7FC0, dtypes.uint16),
                            scale_bits,
                            cond_mask=rr.veqs(exponent, 255, mask=mask))
                        scale = rr.vreinterpret_lanes(scale_bits, dtypes.bfloat16)
                        values = rr.vmul(values, scale, mask=mask)
                    self._v0_store(out, row, col, values, mask, rows)
            if const_expr(valid_rows is not None):
                zero = rr.vdups(0.0, dtypes.bfloat16)
                for row in range(valid, rows):
                    for group in range_constexpr(features // GROUP_SIZE):
                        self._v0_store(out, row, group * GROUP_SIZE, zero, mask, rows)

    @jit
    def _v0_store(self, out, i, col, val, mask, rows=_TILE_ROWS):
        panel_stride = rows + 1
        rr.vstore_strided(
            out,
            (col // _NZ_ROW) * panel_stride * _NZ_ROW + i * _NZ_ROW,
            val,
            mask,
            block_stride=panel_stride,
            repeat_stride=0)

    @jit
    def _gather_side(
        self,
        row,
        start,
        raw_half,
        is_cmp,
        first_half,
        first_tile,
        geometry=None,
        replacement_row=-1,
        token_count=None):
        pool = self._pa_phys_cmp if const_expr(is_cmp) else self._pa_phys
        address_table = self._cmp_offsets if const_expr(is_cmp) else self._ori_offsets
        row_bytes = pool.shape[3]
        page_stride = dtypes.int64(pool.stride[0])
        storage_bytes = (dtypes.int64(pool.shape[0]) - 1) * page_stride + pool.shape[1] * row_bytes
        storage = from_tensor(pool, layout=make_layout((storage_bytes,)))
        half_tokens = self.tile_n // 2 if const_expr(token_count is None) else token_count
        if const_expr(self.quant_mode == GROUP_QUANT_MODE_2):
            self._gather_page_quantized(pool, storage, raw_half, row, start, is_cmp, half_tokens)
            return
        dense_side = self._dense_cmp if const_expr(is_cmp) else self._dense_ori
        if const_expr(self.quant_mode == GROUP_QUANT_MODE_1 and dense_side):
            table = self._cmp_bt if const_expr(is_cmp) else self._ori_bt
            if const_expr(geometry is None):
                batch = self._row_batch(row)
                if const_expr(is_cmp):
                    first, length = dtypes.int64(0), self._cmp_causal_length(row, batch)
                else:
                    first, length = self._ori_range(row, batch)
            else:
                batch, ori_first, ori_width, cmp_width = geometry
                first, length = (
                    (dtypes.int64(0), cmp_width)
                    if const_expr(is_cmp)
                    else (ori_first, ori_width))
            if const_expr(self.layout_kv != "PA_BBND"):
                base = batch * page_stride
                if const_expr(self.layout_kv == "TND"):
                    base = _i64(table, batch) * row_bytes
                if const_expr(self.layout_kv == "TND" and (self.swa_window or self._dense_cmp)):
                    if replacement_row >= 0:
                        address = base + (first + length - 2) * row_bytes
                        mem_copy(raw_half[0:2, None], storage[address : address + 2 * row_bytes].view(2, row_bytes))
                    elif start + half_tokens <= length:
                        address = base + (first + start) * row_bytes
                        mem_copy(
                            raw_half,
                            storage[address : address + half_tokens * row_bytes].view(half_tokens, row_bytes))
                    elif start < length:
                        # TND rows are contiguous. Copy only the valid prefix and let V0 pad NZ.
                        rows = length - start
                        address = base + (first + start) * row_bytes
                        mem_copy(
                            raw_half[0:rows, None],
                            storage[address : address + rows * row_bytes].view(rows, row_bytes))
                else:
                    self._gather_dense_rows(
                        raw_half, storage, base, first, start, length, row_bytes, is_cmp, half_tokens)
                return
            if const_expr(self.swa_window):
                if replacement_row >= 0:
                    self._gather_contiguous_pa(
                        pool,
                        storage,
                        raw_half,
                        table,
                        batch,
                        first + length - 2,
                        2)
                elif start + half_tokens <= length:
                    self._gather_contiguous_pa(
                        pool, storage, raw_half, table, batch, first + start, half_tokens)
                else:
                    self._gather_pa_offsets(
                        pool,
                        table,
                        None,
                        row,
                        start,
                        row_bytes,
                        False,
                        (batch, first, length))
                    self._gather_raw(
                        raw_half,
                        storage,
                        self.kv_offsets,
                        half_tokens,
                        row_bytes,
                        False)
                return
            if const_expr(self._refresh_kv_rows and is_cmp):
                if replacement_row >= 0:
                    # Only the cached tile's initial row needs a new publish.
                    length = start + 1
            if const_expr(self.dense_ori_page_bits != 0):
                if const_expr(is_cmp or self.dense_ori_page_bits != _DENSE_PREFILL_ORI_PAGE_BITS):
                    # Only the large ORI pages need per-token offsets.
                    token = first + start
                    rows = min(half_tokens, length - start)
                    if replacement_row >= 0:
                        token = first + length - 1
                        rows = dtypes.int64(1)
                    self._gather_contiguous_pa(pool, storage, raw_half, table, batch, token, rows)
                    return
                first_token = first + min(start, length - 1)
                last_token = first + min(start + half_tokens - 1, length - 1)
                rows = dtypes.int64(half_tokens)
                if replacement_row >= 0:
                    first_token = first + length - 1
                    last_token = first_token
                    rows = dtypes.int64(1)
                page_bits = 1 if const_expr(is_cmp) else self.dense_ori_page_bits
                offsets = self._dense_page_offsets(
                    table, batch, first_token, last_token, page_stride, page_bits)
                gather_gm2ub(
                    raw_half,
                    storage,
                    offsets,
                    offset_num=rows,
                    burst_len=row_bytes,
                    dst_stride=row_bytes)
                return
            aligned = (
                self._cmp_gather_aligned
                if const_expr(is_cmp)
                else self._ori_gather_aligned)
            # Full chunks take the contiguous path below. Only a nonempty ORI
            # remainder shorter than this producer's gather width needs the tail VF.
            aligned_ori = not is_cmp and aligned != 0
            power_of_two_page = pool.shape[1] >= 2 and (pool.shape[1] & (pool.shape[1] - 1)) == 0
            # The local 64-row path can batch two-token pages into a single Gather.
            # Keep page copies for shared V0 and the existing special schedules.
            local_gather = self._local_mode1 and not self.serial_heads and not self.consistent and not self.cached_fd
            copy_pages = self._dense_ori and self._dense_cmp and not local_gather
            if copy_pages and pool.shape[1] == _DENSE_SMALL_PAGE_TOKENS:
                # Only valid rows are decoded. Split the copy at each physical page boundary.
                self._gather_contiguous_pa(
                    pool, storage, raw_half, table, batch, first + start, min(half_tokens, length - start))
            elif (
                pool.shape[1] == _DENSE_SMALL_PAGE_TOKENS
                and storage_bytes <= _INLINE_OFFSET_SPAN
                and aligned != 0):
                first_token = first + min(start, length - 1)
                last_token = first + min(start + half_tokens - 1, length - 1)
                offsets = self._dense_page_offsets(
                    table, batch, first_token, last_token, page_stride)
                self._gather_raw(
                    raw_half, storage, offsets, half_tokens, row_bytes, is_cmp)
            elif start + half_tokens <= length:
                self._gather_contiguous_pa(
                    pool, storage, raw_half, table, batch, first + start, half_tokens)
            elif aligned_ori and start < length and power_of_two_page:
                first_token = first + min(start, length - 1)
                offsets = self._dense_page_offsets(
                    table, batch, first_token, first + length - 1, page_stride, tail_page_size=pool.shape[1])
                self._gather_raw(
                    raw_half, storage, offsets, half_tokens, row_bytes, is_cmp)
            else:
                self._gather_pa_offsets(
                    pool,
                    table,
                    None,
                    row,
                    start,
                    row_bytes,
                    is_cmp,
                    (batch, first, length))
                self._gather_raw(
                    raw_half, storage, self.kv_offsets, half_tokens, row_bytes, is_cmp)
            return
        if const_expr(self.inline_pa and is_cmp and self.quant_mode == GROUP_QUANT_MODE_1):
            self._gather_sparse(
                storage, row, start, raw_half, is_cmp,
                first_half, first_tile, geometry, half_tokens)
        elif self._compact_side(is_cmp):
            self._load_filtered_offsets(address_table, row, start, half_tokens)
            self._gather_raw(raw_half, storage, self.kv_offsets, half_tokens, row_bytes, is_cmp)
        else:
            self._gather_sparse(
                storage, row, start, raw_half, is_cmp,
                first_half, first_tile, geometry, half_tokens)

    @jit
    def _gather_sparse(
        self, storage, row, start, raw_half, is_cmp,
        first_half, first_tile, geometry, half_tokens):
        pool = self._pa_phys_cmp if const_expr(is_cmp) else self._pa_phys
        address_table = self._cmp_offsets if const_expr(is_cmp) else self._ori_offsets
        page_stride = dtypes.int64(pool.stride[0])
        row_bytes = pool.shape[3]
        if const_expr(is_cmp):
            indices, table = self._cmp_idx, self._cmp_bt
        else:
            indices, table = self._ori_idx, self._ori_bt
        if const_expr(self.layout_kv != "PA_BBND"):
            batch, length = self._sparse_gather_bounds(row, is_cmp)
            if const_expr(self.layout_kv == "TND"):
                base = _i64(table, batch) * row_bytes
            else:
                base = batch * page_stride
            for lane in range(half_tokens):
                token = _i64(indices, row, min(start + lane, length - 1))
                self.kv_offsets[lane] = base + token * row_bytes
        elif const_expr(self.inline_pa and (self.packed or is_cmp)):
            starts_group = start % _INLINE_ADDR_COLUMNS == 0
            if const_expr(self._shared_v0):
                starts_group = start % _INLINE_ADDR_COLUMNS < _TILE_ROWS * 2
            if const_expr(not self.packed):
                starts_group = starts_group or first_tile
            if first_half and starts_group and not self._local_cmp:
                if const_expr(geometry is None):
                    batch, length = self._sparse_gather_bounds(row, is_cmp)
                else:
                    batch, length = geometry[0], geometry[3]
                width = table.shape[1]
                begin = start // _INLINE_ADDR_COLUMNS * _INLINE_ADDR_COLUMNS
                columns = min(_INLINE_ADDR_COLUMNS, length - begin)
                padded = (columns + TILE_N - 1) // TILE_N * TILE_N
                _copy_kv_address_input(self._inline_pages, table, batch * width, width)
                if self._compact_side(is_cmp):
                    filtered = _filtered_indices(address_table)
                    base = (row - self._wave_start) * filtered.shape[1]
                    _copy_kv_address_input(self._inline_indices, filtered, base + begin, columns)
                else:
                    _copy_kv_address_input(self._inline_indices, indices, row * indices.shape[1] + begin, columns)
                words = _INLINE_ADDR_COLUMNS if const_expr(self.packed) else 2 * _INLINE_ADDR_COLUMNS
                offset_words = from_tensor(
                    self._inline_offsets,
                    layout=make_layout((words,)),
                    dtype=dtypes.uint32,
                    data_format="nd")
                if const_expr(self.packed):
                    _emit_short_pa_row(
                        self._inline_pages, self._inline_indices, offset_words,
                        columns, padded, page_stride, row_bytes, False)
                else:
                    page_size = dtypes.int32(pool.shape[1])
                    reciprocal = dtypes.uint32(dtypes.int64(_BYTE_OFFSET_LOW_MASK) // page_size)
                    _emit_pa_offsets(
                        self._inline_pages, self._inline_indices, offset_words,
                        columns, reciprocal, page_size, page_stride, row_bytes, True, padded)
            offset_tile = (start % _INLINE_ADDR_COLUMNS) // half_tokens
            count = half_tokens
            if const_expr(self._can_filter_inline):
                if self._local_cmp:
                    # Squeezed offsets have no tail padding. V0 zero-fills
                    # the remaining lanes without fetching a stale address.
                    offset_tile = start // half_tokens
                    count = min(half_tokens, geometry[3] - start)
            offsets = tile_slice(self._inline_offsets, (1, half_tokens), (0, offset_tile))
            self._gather_raw(
                raw_half, storage, offsets.view(half_tokens), count, row_bytes, is_cmp)
            return
        elif const_expr(address_table is None):
            self._gather_pa_offsets(pool, table, indices, row, start, row_bytes, is_cmp)
        elif address_table.shape[1] > 1:
            offset_row = row - self._wave_start if const_expr(self.consistent) else row
            mem_copy(
                self.kv_offsets.view(1, half_tokens),
                address_table[offset_row : offset_row + 1, start : start + half_tokens])
        else:
            self._gather_pa_offsets(pool, table, indices, row, start, row_bytes, is_cmp)

        self._gather_raw(
            raw_half, storage, self.kv_offsets, half_tokens, row_bytes, is_cmp)

    @jit
    def _sparse_gather_bounds(self, row, is_cmp):
        batch = self._row_batch(row)
        length = self._kv_valid_width(row, is_cmp)
        return batch, length

    @jit
    def _dense_page_offsets(
        self, table, batch, first_token, last_token, page_stride, page_bits=1, tail_page_size=None):
        wide = tail_page_size is not None
        page_tokens = tail_page_size if const_expr(wide) else 1 << page_bits
        first_page = first_token // page_tokens
        last_page = last_token // page_tokens
        count = last_page - first_page + 1
        _copy_kv_address_input(self._dense_pages, table, batch * table.shape[1] + first_page, count)
        words = 2 * _TILE_ROWS if const_expr(wide) else _TILE_ROWS
        offsets = from_tensor(self.kv_offsets, layout=make_layout((words,)), dtype=dtypes.uint32, data_format="nd")
        token_base = first_page * page_tokens
        if const_expr(wide):
            scale = dtypes.uint32(dtypes.int64(1 << 32) // page_tokens)
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            tokens = rr.vmins(
                rr.vadds(rr.varange(0, dtypes.uint32), dtypes.uint32(first_token - token_base), mask=mask),
                dtypes.uint32(last_token - token_base),
                mask=mask)
            if const_expr(wide):
                # For power-of-two pages >= 2, mulhi gives the exact page index.
                # Only token IDs are relative. Physical byte offsets can exceed 4 GiB.
                _, page = rr.vmull(tokens, rr.vdups(scale, dtypes.uint32), dtypes.uint32, mask=mask)
                physical = rr.vgather(self._dense_pages, page, mask=mask)
                low, high = _pa_offset_words(
                    rr.vreinterpret(tokens, dtypes.int32), rr.vreinterpret(page, dtypes.int32),
                    physical, dtypes.int32(page_tokens), GROUP_ROW_BYTES, mask, _pa_stride_words(page_stride, True))
                rr.vstore(offsets, 0, low, mask)
                rr.vstore(offsets, _ADDR_LANES, high, mask)
            else:
                offset = _short_pa_bytes(
                    self._dense_pages, tokens, page_stride, GROUP_ROW_BYTES, mask, page_bits)
                rr.vstore(offsets, 0, offset, mask)
        return self.kv_offsets if const_expr(wide) else from_tensor(offsets, dtype=dtypes.int32)

    @jit
    def _gather_dense_rows(
        self, raw_half, storage, base, first, start, length, row_bytes, is_cmp, half_tokens):
        for lane in range(half_tokens):
            token = first + min(start + lane, length - 1)
            self.kv_offsets[lane] = base + token * row_bytes
        self._gather_raw(raw_half, storage, self.kv_offsets, half_tokens, row_bytes, is_cmp)

    @jit
    def _gather_contiguous_pa(
        self, pool, storage, raw_half, table, batch, token, rows=_TILE_ROWS):
        page_size = dtypes.int64(pool.shape[1])
        page_stride = dtypes.int64(pool.stride[0])
        written = dtypes.int64(0)
        while written < rows:
            page = token // page_size
            slot = token - page * page_size
            count = min(dtypes.int64(rows) - written, page_size - slot)
            address = _i64(table, batch, page) * page_stride + slot * GROUP_ROW_BYTES
            mem_copy(
                raw_half[written : written + count, None],
                storage[address : address + count * GROUP_ROW_BYTES].view(count, GROUP_ROW_BYTES))
            token = token + count
            written = written + count

    @jit
    def _gather_pa_offsets(
        self, pool, table, indices, row, start, row_bytes, is_cmp, bounds=None):
        if const_expr(bounds is not None):
            batch, first, length = bounds
        else:
            batch = self._row_batch(row)
            first = dtypes.int64(0)
            if const_expr(not is_cmp and self._dense_ori):
                first, length = self._ori_range(row, batch)
            elif const_expr(is_cmp):
                length = self._kv_valid_width(row, True)
            else:
                length = self._kv_valid_width(row)
        page_size = dtypes.int64(pool.shape[1])
        page_stride = dtypes.int64(pool.stride[0])
        for lane in range(_TILE_ROWS):
            col = min(start + lane, length - 1)
            token = first + col
            if const_expr(indices is not None):
                token = _i64(indices, row, col)
            page = token // page_size
            if const_expr(indices is not None and self.quant_mode == GROUP_QUANT_MODE_1):
                physical = page
                if self._page_topk_mode == 1:
                    physical = _i64(table, batch, page)
            else:
                physical = _i64(table, batch, page)
            self.kv_offsets[lane] = physical * page_stride + (token - page * page_size) * row_bytes

    @jit
    def _gather_page_quantized(self, pool, storage, raw_half, row, start, is_cmp, rows):
        table = self._cmp_bt if const_expr(is_cmp) else self._ori_bt
        indices = self._cmp_idx if const_expr(is_cmp) else self._ori_idx
        batch = self._row_batch(row)
        page_size = dtypes.int64(pool.shape[1])
        page_stride = dtypes.int64(pool.stride[0])
        all_valid = dtypes.int32(1)
        if const_expr(indices is not None):
            offsets = self._cmp_offsets if const_expr(is_cmp) else self._ori_offsets
            self._load_filtered_offsets(offsets, row, start, rows)
        else:
            first, width = self._page_quant_range(row, batch, is_cmp)
            for lane in range(rows):
                token = first + min(start + lane, width - 1)
                page = token // page_size
                slot = token - page * page_size
                physical = _i64(table, batch, page)
                address = dtypes.int64(-1)
                if physical >= 0:
                    address = physical * page_stride + slot * GROUP_PAYLOAD_BYTES
                else:
                    all_valid = dtypes.int32(0)
                self.kv_offsets[lane] = address
        if all_valid != 0:
            self._gather_raw(
                raw_half,
                storage,
                self.kv_offsets,
                rows,
                GROUP_PAYLOAD_BYTES,
                is_cmp)
        for lane in range(rows):
            address = _i64(self.kv_offsets, lane)
            if address >= 0:
                if all_valid == 0:
                    mem_copy(
                        raw_half[lane : lane + 1, 0:GROUP_PAYLOAD_BYTES],
                        storage[address : address + GROUP_PAYLOAD_BYTES].view(1, GROUP_PAYLOAD_BYTES))
                page_base = address // page_stride * page_stride
                slot = (address - page_base) // GROUP_PAYLOAD_BYTES
                scale = (
                    page_base
                    + page_size * GROUP_PAYLOAD_BYTES
                    + slot * PAGE_SCALE_BYTES)
                mem_copy(
                    raw_half[lane : lane + 1, GROUP_PAYLOAD_BYTES:PAGE_QUANT_ROW_BYTES],
                    storage[scale : scale + PAGE_SCALE_BYTES].view(1, PAGE_SCALE_BYTES))
            else:
                # Only a missing dense page reaches this fallback. Sparse padding has no softmax lane.
                words = from_tensor(
                    raw_half[lane : lane + 1, None],
                    dtype=dtypes.uint16,
                    layout=make_layout((GROUP_ROW_BYTES // 2,)))
                with vf(mode="simd"):
                    zero = rr.vdups(0, dtypes.uint16)
                    full, _ = rr.update_mask(_VL, elem_bits=16)
                    tail, _ = rr.update_mask(GROUP_ROW_BYTES // 2 - 2 * _VL, elem_bits=16)
                    rr.vstore(words, 0, zero, full)
                    rr.vstore(words, _VL, zero, full)
                    rr.vstore(words, 2 * _VL, zero, tail)

    @jit
    def _gather_raw(self, raw_half, storage, offsets, half_tokens, row_bytes, is_cmp):
        aligned = (
            self._cmp_gather_aligned if const_expr(is_cmp) else self._ori_gather_aligned)
        inline_split_cmp = is_cmp and self._split_csa and self._can_filter_inline
        if aligned == 0:
            for token in range(half_tokens):
                address = dtypes.int64(offsets[token])
                mem_copy(
                    raw_half[token : token + 1, 0:row_bytes],
                    storage[address : address + row_bytes,].view(1, row_bytes))
        # Sparse CMP reads in split CSA decode have little cross-query reuse.
        # Use the existing decode cache policy and keep prefill cacheable.
        elif const_expr(self.quant_mode == GROUP_QUANT_MODE_1 and not inline_split_cmp):
            gather_gm2ub(
                raw_half,
                storage,
                offsets,
                offset_num=half_tokens,
                burst_len=row_bytes,
                dst_stride=self.raw_row_bytes)
        else:
            if const_expr(is_cmp):
                cacheable = self._cmp_cacheable
            else:
                batches = self._batch if const_expr(self.packed) else self._cu_q.shape[1] - 1
                cacheable = self._query_rows >= batches * _KV_L2_PREFILL_MIN_QUERIES
            if not cacheable:
                gather_gm2ub(
                    raw_half,
                    storage,
                    offsets,
                    offset_num=half_tokens,
                    burst_len=row_bytes,
                    dst_stride=self.raw_row_bytes,
                    l2_cache_ctl=4)
            else:
                gather_gm2ub(
                    raw_half, storage, offsets, offset_num=half_tokens,
                    burst_len=row_bytes, dst_stride=self.raw_row_bytes)

    @jit
    def _dequant_half(self, raw, destination, token_half, feature_half, fp4=False):
        l1_rows = from_tensor(destination, layout=make_layout((_KV_FEATURES // 16, self.tile_n * 16)), data_format="nd")
        nz = self._v0_out.next_write()
        if const_expr(not self.packed):
            self._antiquant_page_scale_fp8(raw, nz, feature_half)
        elif const_expr(fp4):
            self._antiquant_vf_fp4_g16(raw, nz, feature_half)
        else:
            self._antiquant_vf_fp8_g32(raw, nz, feature_half)
        shape = (_KV_FEATURES // 16, _TILE_ROWS * 16)
        source = from_tensor(nz, layout=make_layout(shape, stride=(_NZ_CHUNK, 1)))
        mem_copy(tile_slice(l1_rows, shape, (0, token_half)), source)

    @jit
    def stage_antiquant(self, task, raw, destination, token_half, feature_half):
        if const_expr(self.packed):
            if const_expr(not self.has_ori):
                self._dequant_half(raw, destination, token_half, feature_half, fp4=True)
            elif const_expr(not self.has_cmp):
                self._dequant_half(raw, destination, token_half, feature_half)
            elif task.n >= task.ori_tiles:
                self._dequant_half(raw, destination, token_half, feature_half, fp4=True)
            else:
                self._dequant_half(raw, destination, token_half, feature_half)
        else:
            self._dequant_half(raw, destination, token_half, feature_half)

    @jit
    def gather_quantized(
        self, task, half, geometry=None, replacement_row=-1, gather_tile=None):
        raw_half = self.raw_kv.next_write()
        if const_expr(not self.packed):
            raw_half = from_tensor(raw_half, layout=make_layout((_TILE_ROWS, GROUP_ROW_BYTES)))
        gather_first = half == 0 and (not self._can_filter_inline or task.valid > 0)
        gather_tail = task.valid > _TILE_ROWS and replacement_row < 0
        if self.quant_mode != GROUP_QUANT_MODE_1 or gather_first or gather_tail:
            self._gather_quantized_side(
                task, raw_half, half * _TILE_ROWS, half == 0, _TILE_ROWS, geometry, replacement_row, gather_tile)

    @jit
    def _gather_quantized_side(
        self, task, raw, offset, first_half, rows, geometry, replacement_row=-1, gather_tile=None):
        row = self._m_idx(task.m)
        tile = task.n if const_expr(gather_tile is None) else gather_tile
        start = tile * self.tile_n + offset
        if const_expr(not self.has_ori):
            self._gather_side(row, start, raw, True, first_half, task.first != 0, geometry, token_count=rows)
        elif const_expr(not self.has_cmp):
            self._gather_side(row, start, raw, False, first_half, task.first != 0, geometry, replacement_row, rows)
        elif task.n >= task.ori_tiles:
            start = start - task.ori_tiles * self.tile_n
            self._gather_side(row, start, raw, True, first_half, task.first != 0, geometry, replacement_row, rows)
        else:
            self._gather_side(row, start, raw, False, first_half, task.first != 0, geometry, replacement_row, rows)

    @jit
    def lse_base(self, row):
        if const_expr(self._lse is None):
            return None
        return self.output_head_base(row)

    @jit
    def output_head_base(self, row):
        if const_expr(self.split_heads or self.serial_heads):
            return row * self._total_heads + self._head_start
        return row * self.num_heads()

    @jit
    def stage_softmax(self, task, score, p_l1_write):
        vector = self.vector
        if const_expr(self._pair_capable):
            if (
                self._pair_handoff
                and task.first != 0
                and task.m == self._first_split_row):
                step = 2 if const_expr(self.split_heads) else 1
                self._accept_stats(self._pair_link(dtypes.int64(self.block_idx) - step), task.sum_slot)
        if const_expr(self.quant_mode != GROUP_QUANT_MODE_1):
            starts_split = task.m == 0 and self._s2_start > 0 and task.n == self._s2_start
            starts_joint = task.m == self._last_split_row and task.n == self._joint_cut
            if starts_split or starts_joint:
                if starts_joint:
                    vector.copy_maximum(task.sum_slot, self._split_max, False)
                vector.reset_partial_sum(task.sum_slot)
        has_sink = self._sinks is not None
        # An independent FD shard starts from its own scores. Only the
        # shard containing tile zero includes the attention sink.
        independent_shard = (
            self.consistent
            or self.quant_mode == GROUP_QUANT_MODE_2
            or (self._shared_v0 and not self.cached_fd))
        if independent_shard and task.first != 0 and task.n != 0:
            if task.valid == self.tile_n:
                vector.softmax_rest_full(
                    task.sum_slot,
                    task.t,
                    self._scale,
                    True,
                    True,
                    score,
                    task.valid,
                    False)
            else:
                vector.softmax_rest_full(
                    task.sum_slot,
                    task.t,
                    self._scale,
                    True,
                    False,
                    score,
                    task.valid,
                    False)
        elif task.valid == self.tile_n:
            if task.n == 0:
                vector.softmax_rest_full(
                    task.sum_slot,
                    task.t,
                    self._scale,
                    True,
                    True,
                    score,
                    task.valid,
                    has_sink)
            else:
                vector.softmax_rest_full(
                    task.sum_slot,
                    task.t,
                    self._scale,
                    False,
                    True,
                    score,
                    task.valid,
                    has_sink)
        elif task.n == 0:
            vector.softmax_rest_full(
                task.sum_slot,
                task.t,
                self._scale,
                True,
                False,
                score,
                task.valid,
                has_sink)
        else:
            vector.softmax_rest_full(
                task.sum_slot,
                task.t,
                self._scale,
                False,
                False,
                score,
                task.valid,
                has_sink)
        if const_expr(vector.paired_p):
            if task.valid == self.tile_n:
                self._publish_paired_p(p_l1_write)
            else:
                self._publish_probabilities(p_l1_write, vector.p_out, self.tile_n)
        elif self._short_tiles and task.valid <= _TILE_ROWS:
            self._publish_probabilities(p_l1_write, vector.p_out, _TILE_ROWS)
        else:
            self._publish_probabilities(p_l1_write, vector.p_out, self.tile_n)
        if const_expr(not self.whole_decode):
            if task.m == self._last_split_row and task.n + 1 == self._joint_cut:
                vector.copy_maximum(task.sum_slot, self._split_max, True)
        if const_expr(self._pair_capable):
            if self._pair_handoff and task.last != 0 and task.m == self._last_split_row:
                self._send_stats(self._pair_link(dtypes.int64(self.block_idx)), task.sum_slot)

    @jit
    def _publish_paired_p(self, p_l1):
        panels, half = self.tile_cube_m // _NZ_ROW, self.tile_n // 2
        columns = half * _NZ_ROW
        ub = self.vector.p_out.view(2 * panels, (half + 1) * _NZ_ROW)
        l1 = from_tensor(p_l1, layout=make_layout((panels, 2 * columns)), data_format="nd")
        for side in range_constexpr(2):
            source = ub[side * panels : (side + 1) * panels, 0:columns]
            mem_copy(l1[None, side * columns : (side + 1) * columns], source)

    @jit
    def _publish_probabilities(self, p_l1, p_ub, tokens):
        panels = self.tile_cube_m // _NZ_ROW
        if const_expr(self.vector.paired_p):
            p_ub = p_ub[0 : panels * (self.tile_n + 1) * _NZ_ROW,]
        source = p_ub.view(panels, (self.tile_n + 1) * _NZ_ROW)[
            None, 0 : tokens * _NZ_ROW]
        target = from_tensor(p_l1, layout=make_layout((panels, tokens * _NZ_ROW)), data_format="nd")
        mem_copy(target, source)

    @jit
    def _shared_kv_panel(self, tick, feature):
        if const_expr(self.consistent):
            blocks = self._ws.shape[0]
            words = from_tensor(
                self._ws,
                layout=make_layout((blocks * self._ws.shape[1] // 2,)),
                dtype=dtypes.bfloat16,
                data_format="nd")
            start = blocks * self._parts * (FD_SLOT_ELEMS * 2)
        else:
            blocks = self._ws.shape[0] // _PRO_GROUPED_WS_BYTES_PER_CORE
            words = self._ws.view(dtypes.bfloat16)
            start = blocks * (GROUPED_WS_BYTES_PER_CORE // 2)
        panel = self.tile_n * _KV_FEATURES
        slots = 2 if const_expr(self._cache_dense_window) else _PAIR_KV_SLOTS
        start += (self.block_idx // 2 * _PAIR_KV_SLOTS + tick % slots) * (2 * panel)
        if const_expr(feature is None):
            return words[start : start + 2 * panel]
        start += feature * panel
        return words[start : start + panel]

    @jit
    def _prefetch_shared_kv_chunk(self, task, half, chunk, geometry):
        raw = self.raw_kv.next_write()
        raw = from_tensor(raw, layout=make_layout((_GROUP_V0_ROWS, GROUP_ROW_BYTES)))
        offset = half * _TILE_ROWS + chunk * _GROUP_V0_ROWS
        if task.valid > offset:
            self._gather_quantized_side(task, raw, offset, chunk == 0, _GROUP_V0_ROWS, geometry)

    @jit
    def _refresh_shared_kv(self, task, tick, geometry, replacement_row):
        if self._head_group == 0:
            raw = self.raw_kv.next_write()
            raw = from_tensor(raw, layout=make_layout((_GROUP_V0_ROWS, GROUP_ROW_BYTES)))
            row = self._m_idx(task.m)
            count = 1 if const_expr(self.has_cmp) else 2
            if const_expr(self.has_cmp):
                if task.n >= task.ori_tiles:
                    self._gather_side(
                        row, task.valid - 1, raw,
                        True, False, False, geometry, token_count=count)
                else:
                    self._gather_side(
                        row, task.n * self.tile_n + task.valid - 1, raw,
                        False, False, task.first != 0, geometry, token_count=count)
            else:
                self._gather_side(
                    row, 0, raw, False, False, False,
                    geometry, replacement_row, token_count=count)
            raw = self.raw_kv.next_read()
            nz = self._v0_out.next_write()
            self._antiquant_inline_scale_fp8(raw, nz, 0, count, count)
            shape = (D // _NZ_ROW, count * _NZ_ROW)
            stride = ((_GROUP_V0_ROWS + 1) * _NZ_ROW, 1)
            source = from_tensor(nz, layout=make_layout(shape, stride=stride))
            panel = self._shared_kv_panel(tick, None).view(D // _NZ_ROW, self.tile_n * _NZ_ROW)
            begin = replacement_row * _NZ_ROW
            mem_copy(panel[None, begin : begin + count * _NZ_ROW], source)

    @jit
    def _produce_shared_kv(self, task, tick, geometry, replacement_row=-1, prefetched=False):
        credit = tick % _SHARED_V0_CREDITS
        if const_expr(self._cache_dense_window):
            self._wait_shared_v0_credit(credit)
            if replacement_row >= 0:
                self._refresh_shared_kv(task, tick, geometry, replacement_row)
            elif const_expr(self.whole_decode and self.has_cmp):
                # An unchanged prefix needs no refresh. Both producers still
                # return their credits, even on a skipped or half-sized load.
                if replacement_row != _KV_UNCHANGED and (task.valid > _TILE_ROWS or self._head_group == 0):
                    self._write_shared_kv_tile(task, tick, geometry, credit, True)
            else:
                self._write_shared_kv_tile(task, tick, geometry, credit, True)
        elif const_expr(self._short_shared_kv):
            if task.valid > _TILE_ROWS or self._head_group == 0:
                self._write_shared_kv_tile(task, tick, geometry, credit, prefetched=prefetched)
            else:
                self._wait_shared_v0_credit(credit)
        else:
            self._write_shared_kv_tile(task, tick, geometry, credit, prefetched=prefetched)
        for slot in range_constexpr(_SHARED_V0_CREDITS):
            if credit == slot:
                vec_sync_intra_arrive(PIPE.MTE3, _SHARED_V0_CREDIT_EVENT + slot)

    @jit
    def _wait_shared_v0_credit(self, credit):
        for slot in range_constexpr(_SHARED_V0_CREDITS):
            if credit == slot:
                vec_sync_intra_wait(PIPE.MTE3, _SHARED_V0_CREDIT_EVENT + slot)

    @jit
    def _write_shared_kv_tile(self, task, tick, geometry, credit, acquired=False, prefetched=False):
        half = self._head_group
        chunks = _TILE_ROWS // _GROUP_V0_ROWS
        if const_expr(not prefetched):
            self._prefetch_shared_kv_chunk(task, half, 0, geometry)
        # Two in-flight credits protect three GM slots. The ready
        # rendezvous at t - 2 follows both reads of t - 3.
        if const_expr(not acquired):
            self._wait_shared_v0_credit(credit)
        rows = self._shared_kv_panel(tick, None).view(D // _NZ_ROW, self.tile_n * _NZ_ROW)
        shape = (D // _NZ_ROW, _GROUP_V0_ROWS * _NZ_ROW)
        stride = ((_GROUP_V0_ROWS + 1) * _NZ_ROW, 1)
        for chunk in range_constexpr(chunks):
            if const_expr(chunk + 1 < chunks and not (prefetched and self._split_csa)):
                self._prefetch_shared_kv_chunk(task, half, chunk + 1, geometry)
            raw = self.raw_kv.next_read()
            offset = half * _TILE_ROWS + chunk * _GROUP_V0_ROWS
            count = min(_GROUP_V0_ROWS, max(0, task.valid - offset))
            nz = self._v0_out.next_write()
            if const_expr(self.quant_mode == GROUP_QUANT_MODE_2):
                self._antiquant_page_scale_fp8(raw, nz, None, count)
            else:
                self._antiquant_inline_scale_fp8(raw, nz, 0, count, _GROUP_V0_ROWS)
            source = from_tensor(nz, layout=make_layout(shape, stride=stride))
            mem_copy(tile_slice(rows, shape, (0, half * chunks + chunk)), source)

    @jit
    def _shared_v0_cube_barrier(self, retired=False):
        if const_expr(retired):
            flag = _HSCB_KV_RELEASE_FLAG
        elif const_expr((self._split_csa or self._short_shared_kv) and not self.cached_fd):
            # Preserve the original rendezvous for the non-window fast paths.
            flag = _HSCB_KV_FAST_FLAG
        else:
            flag = _HSCB_KV_READY_FLAG
        cube_sync_block_wait(PIPE.MTE2, flag, mode=0)

    @jit
    def _use_swa_geometry(self):
        dense_swa = self.quant_mode == GROUP_QUANT_MODE_1 and self._dense_ori and not self.has_cmp
        return dense_swa and (self.swa_window or self.split_heads or self.direct_swa)

    @jit
    def _rolling_l1(self):
        return self._shared_v0 and self._cache_dense_window and (self.swa_window or self.whole_decode)

    @jit
    def _load_shared_kv(self, short_tile=False, replacement=-1):
        tick = self._shared_kv_clock.clock[0]
        credit = tick % _SHARED_V0_CREDITS
        for event_slot in range_constexpr(_SHARED_V0_CREDITS):
            if credit == event_slot:
                sync = _SHARED_V0_CREDIT_EVENT + event_slot
                cube_sync_intra_wait(PIPE.MTE2, sync)
                self._shared_v0_cube_barrier()
                for feature in range_constexpr(2):
                    if const_expr(self.cached_fd):
                        slot = self.matmul.shared_cached_kv[feature]
                    else:
                        slot = self.matmul.kv_l1[feature].next_write()
                    flat = from_tensor(slot, layout=make_layout((self.tile_n * _KV_FEATURES,)), data_format="nd")
                    source = self._shared_kv_panel(tick, feature)
                    if const_expr(self._short_shared_kv or self._rolling_l1()):
                        shape = (_KV_FEATURES // _NZ_ROW, self.tile_n * _NZ_ROW)
                        if replacement >= 0:
                            count = 1 if const_expr(self.has_cmp) else 2
                            start = replacement * _NZ_ROW
                            mem_copy(
                                flat.view(*shape)[None, start:start + count * _NZ_ROW],
                                source.view(*shape)[None, start:start + count * _NZ_ROW],
                                copy_options(l2_cache_ctl=2))
                        elif short_tile:
                            if replacement != _KV_UNCHANGED:
                                cols = _TILE_ROWS * _NZ_ROW
                                mem_copy(
                                    flat.view(*shape)[None, 0:cols],
                                    source.view(*shape)[None, 0:cols],
                                    copy_options(l2_cache_ctl=2))
                        else:
                            mem_copy(flat, source, copy_options(l2_cache_ctl=2))
                    else:
                        mem_copy(flat, source, copy_options(l2_cache_ctl=2))
                if const_expr(self._cache_dense_window):
                    # Both Cubes must finish reading before either AIV can
                    # replace rows in this rolling two-slot window.
                    self._shared_v0_cube_barrier(True)
                cube_sync_intra_arrive(PIPE.MTE2, sync)
        self._shared_kv_clock.clock[0] = tick + 1

    @jit
    def _prime_shared_kv_cube(self):
        for slot in range_constexpr(_SHARED_V0_CREDITS):
            cube_sync_intra_arrive(PIPE.MTE2, _SHARED_V0_CREDIT_EVENT + slot)

    @jit
    def _wait_shared_v0_credits(self):
        for slot in range_constexpr(_SHARED_V0_CREDITS):
            vec_sync_intra_wait(PIPE.MTE3, _SHARED_V0_CREDIT_EVENT + slot)

    @jit
    def next_kv(self, write, short_tile=False, replacement=-1):
        if const_expr(self._shared_v0):
            if const_expr(write):
                return self._ws, self._ws
            self._load_shared_kv(short_tile, replacement)
        elif const_expr(write):
            return self.matmul.kv_l1[0].next_write(), self.matmul.kv_l1[1].next_write()
        return self.matmul.kv_l1[0].next_read(), self.matmul.kv_l1[1].next_read()

    @jit
    def matmul_qk(self, job, kv_l1, short_tile=False):
        score = self.qk_ub.next_write()
        if const_expr(self._short_tiles):
            tokens = _TILE_ROWS if short_tile else self.tile_n
            self.matmul.bmm1_fanout_q(job, kv_l1, tokens)
            self.matmul.store_s(score, tokens)
        else:
            self.matmul.bmm1_fanout_q(job, kv_l1)
            self.matmul.store_s(score)

    @jit
    def cube_pv(self, kv_l1, m_seq, n, first, short_tile=False):
        if const_expr(self.quant_mode != GROUP_QUANT_MODE_1):
            starts_split = m_seq == self._first_split_row and self._s2_start > 0 and n == self._s2_start
            if starts_split or (m_seq == self._last_split_row and n == self._joint_cut):
                first = 1
        if const_expr(self._pair_capable):
            if m_seq == self._first_split_row and n == self._s2_start:
                # Preserve both accumulator panels for the predecessor DMA.
                first = 0
        probabilities = self.p_l1.next_read()
        if const_expr(self._short_tiles):
            tokens = _TILE_ROWS if short_tile else self.tile_n
            self.matmul.compute_pv_fanout(
                probabilities, self.result_channel, kv_l1, first, tokens)
        else:
            self.matmul.compute_pv_fanout(probabilities, self.result_channel, kv_l1, first)

    @jit
    def _short_kv_tile(self, n, ori_width, cmp_width):
        ori_tiles = (ori_width + self.tile_n - 1) // self.tile_n
        remaining = (
            ori_width - n * self.tile_n
            if n < ori_tiles
            else cmp_width - (n - ori_tiles) * self.tile_n)
        return remaining <= _TILE_ROWS

    @jit
    def query_tile_range(self, m_seq, row_count, s2_end, tiles=None):
        if const_expr(self.consistent):
            row = self._m_idx(m_seq)
            part = (self._m_start + m_seq) % self._parts
            span, ori_tiles, ori_parts, tiles, parts = self._consistent_geometry(row)
            begin = (
                part * span
                if part < ori_parts
                else ori_tiles + (part - ori_parts) * span)
            end = min(begin + span, ori_tiles if part < ori_parts else tiles)
            if self._has_seqused_q != 0:
                invalid_end = begin if const_expr(self.packed) else dtypes.int64(0)
                end = end if self._query_valid(row) else invalid_end
            return begin, end
        if const_expr(tiles is None):
            tiles = self._n_end_rt(self._m_idx(m_seq))
        if const_expr(self.whole_decode):
            return dtypes.int64(0), tiles
        begin = dtypes.int64(0)
        if const_expr(self.quant_mode == GROUP_QUANT_MODE_1):
            # FlashDecode combines the local maxima of independent mode 1 shards.
            begin = (
                self._s2_start if m_seq == self._first_split_row else dtypes.int64(0))
        end = s2_end if s2_end > 0 and m_seq == self._last_split_row else tiles
        return begin, end

    @jit
    def _query_kv_geometry(self, row, batch, batch_end, ordinal, with_stop=False):
        if const_expr(self.consistent):
            batch = self._row_batch(row)
            batch_end = self._batch_query_start(batch + 1)
        else:
            # FA visits query rows in ascending order. Use its batch boundary
            # to advance the cursor, including through empty batches.
            if const_expr(self._pair_capable):
                if self._swap_pair_rows and (
                    ordinal == 1 or ordinal == self._fa_span - 1):
                    batch = self._fa_batch_start
                    batch_end = dtypes.int64(-1)
            if batch_end < 0:
                batch_end = self._batch_query_start(batch + 1)
            while row >= batch_end:
                batch = batch + 1
                batch_end = self._batch_query_start(batch + 1)
        query_end = batch_end
        if self._has_seqused_q != 0:
            query_end = self._batch_query_start(batch) + _i64(self._seqused_q, batch)
        offset = row - query_end
        if const_expr(self._dense_ori):
            ori_first, ori_width = self._ori_range(row, batch, offset)
        else:
            ori_first, ori_width = dtypes.int64(0), self._kv_valid_width(row)
        cmp_width = dtypes.int64(0)
        stop = dtypes.int64(0)
        if const_expr(self.has_cmp):
            if const_expr(self._dense_cmp):
                cmp_width = self._cmp_causal_length(row, batch, offset)
            elif const_expr(with_stop and self._can_filter_inline):
                if self._local_cmp:
                    stop = self._cmp_causal_length(row, batch, offset)
                    cmp_width = min(dtypes.int64(self._cmp_idx.shape[1]), stop)
                else:
                    cmp_width = self._kv_valid_width(row, True, batch)
            else:
                cmp_width = self._kv_valid_width(row, True, batch)
        ori_tiles = (ori_width + self.tile_n - 1) // self.tile_n
        tiles = ori_tiles + (cmp_width + self.tile_n - 1) // self.tile_n
        if self._has_seqused_q != 0:
            tiles = tiles if row < query_end else dtypes.int64(0)
        return _KvWindow(batch, batch_end, ori_first, ori_width, cmp_width), tiles, stop

    @jit
    def _first_batch(self):
        if const_expr(self.packed or self.consistent):
            return dtypes.int64(0)
        return self._fa_batch_start

    @jit
    def next_query_range(self, m_seq, row_count, s2_end, batch, batch_end):
        stop = row_count
        begin = dtypes.int64(0)
        end = dtypes.int64(0)
        ori_width = dtypes.int64(0)
        cmp_width = dtypes.int64(0)
        physical = dtypes.int64(0)
        first = dtypes.int64(0)
        while m_seq < stop:
            physical = self._ordered_local_row(m_seq)
            window, tiles, _ = self._query_kv_geometry(self._m_idx(physical), batch, batch_end, m_seq)
            batch, batch_end, first, ori_width, cmp_width = window
            begin, end = self.query_tile_range(physical, row_count, s2_end, tiles)
            stop = m_seq if end > begin else stop
            m_seq = m_seq if end > begin else m_seq + 1
        return m_seq, physical, begin, end, _KvWindow(batch, batch_end, first, ori_width, cmp_width)

    @jit
    def _cube_window_row(self, window, n, batch, first, ori_width, cmp_width):
        if const_expr(window is None):
            return -1
        # Mirror the producer on the same two rotating slots. A batch change
        # or non-consecutive window falls back to a complete tile load.
        ori_tiles = (ori_width + self.tile_n - 1) // self.tile_n
        valid = ori_width if n < ori_tiles else cmp_width
        task = SimpleNamespace(n=n, t=self._shared_kv_clock.clock[0], valid=valid, ori_tiles=ori_tiles)
        return self._dense_kv_replacement(window, task, (batch, first, ori_width, cmp_width))

    @jit
    def _read_cube_kv(self, window, n, batch, first, ori_width, cmp_width):
        short = self._short_kv_tile(n, ori_width, cmp_width) if const_expr(self._grouped_schedule) else False
        replacement = self._cube_window_row(window, n, batch, first, ori_width, cmp_width)
        return self.next_kv(False, short, replacement), short

    @jit
    def num_heads(self):
        # Preserve the established shape-read sites for sink specializations.
        if const_expr(self.split_heads or self.serial_heads):
            return N1 if const_expr(self.full_heads) else self._group_heads
        return self._sinks.shape[1] if self._sinks is not None else self._num_heads

    @jit
    def query_view(self, m_seq):
        if const_expr(self.split_heads or self.serial_heads):
            row = self._m_idx(m_seq)
            if const_expr(self.full_heads):
                return self._q.view(self._query_rows * 2, N1, D)[
                    row * 2 + self._head_group, None, None]
            begin = self.output_head_base(row)
            return self._q[begin : begin + self._group_heads, None].view(1, self._group_heads, D)
        if const_expr(self.full_heads):
            return self._q.view(
                self._q.shape[0] // self.tile_cube_m, self.tile_cube_m, self.tile_d)[self._m_idx(m_seq), None, None]
        return self._q.view(self._query_rows, self.num_heads(), self.tile_d)[
            self._m_idx(m_seq), None, None]

    @jit
    def output_view(self, m_idx):
        if const_expr(self.split_heads or self.serial_heads):
            if const_expr(self.full_heads):
                return tile_slice(self._out, (N1, D), (m_idx * 2 + self._head_group, 0))
            begin = self.output_head_base(m_idx)
            return self._out[begin : begin + self._group_heads, None]
        if const_expr(self.full_heads):
            return tile_slice(self._out, (self.tile_cube_m, self.tile_d), (m_idx, 0))
        return self._out.view(self._query_rows, self.num_heads(), self.tile_d)[
            m_idx, None, None].view(self.num_heads(), self.tile_d)

    @jit
    def pipeline_cube(self, row_count, s2_end):
        window = None
        if const_expr(self._rolling_l1()):
            window = DenseKvSlots(batch=[-1, -1], token_bound=[0, 0], oldest_row=[0, 0], gathered_row=[-1])
        grouped = self._grouped_schedule or window is not None
        fast_swa = False
        if const_expr(not grouped and self._use_swa_geometry()):
            full_rows = row_count > 0 and self._s2_start == 0 and s2_end == 0
            unpadded_swa = self._ori_mask == 4 and self._has_seqused_q == 0
            single_tile_window = (
                self._win_left >= 0 and self._win_right >= 0
                and self._win_left + self._win_right + 1 <= self.tile_n)
            if unpadded_swa and full_rows and single_tile_window:
                row_end = self._m_start + row_count
                fast_swa = (
                    self._first_possible_empty_sliding_row(self._m_start, row_end)
                    == row_end)
        m_seq = dtypes.int64(0)
        begin, end = dtypes.int64(0), dtypes.int64(1)
        ori_width, cmp_width = dtypes.int64(0), dtypes.int64(0)
        batch, batch_end = dtypes.int64(0), dtypes.int64(-1)
        first = dtypes.int64(0)
        if const_expr(grouped):
            m_seq, physical, begin, end, kv = self.next_query_range(
                m_seq, row_count, s2_end, self._first_batch(), batch_end)
            batch, batch_end, first, ori_width, cmp_width = kv
        else:
            if not fast_swa:
                m_seq = self.next_query(m_seq, row_count, s2_end)
            physical = m_seq
        job = dtypes.int64(0)
        if m_seq < row_count:
            if const_expr(not grouped):
                if not fast_swa:
                    begin, end = self.query_tile_range(m_seq, row_count, s2_end)
            query = self.query_view(physical)
            self.matmul.load_q_wide(query, job, False)
            self.matmul.load_q_wide(query, job, True)
            kv_l1, short = self._read_cube_kv(window, begin, batch, first, ori_width, cmp_width)
            self.matmul_qk(job, kv_l1, short)

            # The cursor skips empty query ranges, so the loop can terminate
            # directly at row_count without counting the active rows first.
            while m_seq < row_count:
                next_batch, next_batch_end, next_first = batch, batch_end, first
                next_begin, next_end = begin, end
                next_ori, next_cmp = ori_width, cmp_width
                if const_expr(grouped):
                    next_m, next_physical, next_begin, next_end, next_kv = self.next_query_range(
                        m_seq + 1, row_count, s2_end, batch, batch_end)
                    next_batch, next_batch_end, next_first, next_ori, next_cmp = next_kv
                else:
                    next_m = m_seq + 1
                    if not fast_swa:
                        next_m = self.next_query(next_m, row_count, s2_end)
                    next_physical = next_m
                if next_m < row_count:
                    self.matmul.load_q_wide(self.query_view(next_physical), job + 1, False)
                for n in range(begin, end - 1):
                    previous_kv_l1 = kv_l1
                    previous_short = short
                    kv_l1, short = self._read_cube_kv(window, n + 1, batch, first, ori_width, cmp_width)
                    self.matmul_qk(job, kv_l1, short)
                    self.cube_pv(
                        previous_kv_l1, physical, n, 1 if n == begin else 0, previous_short)

                previous_kv_l1 = kv_l1
                previous_short = short
                if next_m < row_count:
                    self.matmul.load_q_wide(self.query_view(next_physical), job + 1, True)
                    kv_l1, short = self._read_cube_kv(
                        window, next_begin, next_batch, next_first, next_ori, next_cmp)
                    self.matmul_qk(job + 1, kv_l1, short)
                self.cube_pv(
                    previous_kv_l1, physical, end - 1,
                    1 if end - begin == 1 else 0, previous_short)
                m_seq, physical = next_m, next_physical
                job = job + 1
                if const_expr(not grouped):
                    if m_seq < row_count and not fast_swa:
                        next_begin, next_end = self.query_tile_range(m_seq, row_count, s2_end)
                begin, end = next_begin, next_end
                ori_width, cmp_width = next_ori, next_cmp
                batch, batch_end, first = next_batch, next_batch_end, next_first

    @jit
    def consume_pv_half(self, task, half):
        slot = self.result_channel.next_read()
        shape = (self.tile_cube_m, 256)
        self.vector.bind_result(tile_slice(slot, shape, (half, 0)), tile_slice(slot, shape, (2, 0)))
        if const_expr(self._pair_capable and half == 0):
            if task.first != 0 and task.m == self._first_split_row:
                step = 2 if const_expr(self.split_heads) else 1
                self._accept_online_output(self._pair_link(dtypes.int64(self.block_idx) - step), slot)
        self.stage_update(task, self.vector, half)
        if const_expr(self._pair_capable and half == 1):
            if task.last != 0 and task.m == self._last_split_row:
                self._send_online_output(self._pair_link(dtypes.int64(self.block_idx)), slot)

    @jit
    def _dense_kv_replacement(self, window, task, geometry):
        slot = task.t % 2
        replacement_row = dtypes.int64(-1)
        if self._reuse_dense_kv:
            batch, first, _, _ = geometry
            same_batch = window.batch[slot] == batch
            bound = window.token_bound[slot]
            first_cmp = self.has_cmp and task.n == task.ori_tiles
            if task.n == 0 and task.ori_tiles == 1 and task.valid == self.tile_n:
                # SWA visits only one tile per query, so each of its two L1
                # slots advances by two query rows on reuse.
                advance = 1 if const_expr(self.has_cmp) else 2
                oldest = window.oldest_row[slot]
                consecutive_window = same_batch and bound >= 0 and bound + advance == first
                if consecutive_window and oldest + advance <= self.tile_n:
                    replacement_row = window.oldest_row[slot]
                window.token_bound[slot] = first
                window.oldest_row[slot] = (
                    (replacement_row + advance) % self.tile_n
                    if replacement_row >= 0
                    else 0)
                window.batch[slot] = batch
            elif first_cmp and 0 < task.valid and task.valid <= _TILE_ROWS:
                # A negative bound denotes the number of tokens in a causal
                # compressed prefix. Shared whole-row decode keeps both GM
                # and L1 slots live when the prefix did not grow.
                previous_width = -bound
                growth = task.valid - previous_width
                reuse_prefix = same_batch and previous_width > 0
                if reuse_prefix and growth >= 0 and growth <= 1:
                    replacement_row = task.valid - 1
                    if const_expr(self._shared_v0 and self.whole_decode):
                        if growth == 0:
                            replacement_row = dtypes.int64(_KV_UNCHANGED)
                window.token_bound[slot] = -task.valid
                window.batch[slot] = batch
            else:
                window.batch[slot] = dtypes.int64(-1)
        else:
            window.batch[slot] = dtypes.int64(-1)
        return replacement_row

    @jit
    def _dequant_local_half(self, kv, raw, kv_l1, half, row, save_first=False):
        # Dequantize an entire feature row, then publish to the two existing L1 panels.
        panel = _KV_FEATURES // _NZ_ROW
        shape = (panel, _GROUP_V0_ROWS * _NZ_ROW)
        stride = ((_GROUP_V0_ROWS + 1) * _NZ_ROW, 1)
        chunks = _TILE_ROWS // _GROUP_V0_ROWS
        for chunk in range_constexpr(chunks):
            start = chunk * _GROUP_V0_ROWS
            target = half * _TILE_ROWS + start
            count = min(_GROUP_V0_ROWS, max(0, kv.valid - target))
            width = _GROUP_V0_ROWS
            if const_expr(self._cache_dense_window):
                width = dtypes.int64(width)
                target = dtypes.int64(target)
                if row >= 0:
                    width = dtypes.int64(1 if const_expr(self.has_cmp) else 2)
                    count = width
                    target = row
            first_chunk = half == 0 and chunk == 0
            if not self._cache_dense_window or first_chunk or row < 0:
                nz = self._local_nz[chunk]
                self._antiquant_inline_scale_fp8(raw, nz, start, count, width)
                source = from_tensor(nz, layout=make_layout((2 * panel, shape[1]), stride=stride))
                for feature in range_constexpr(2):
                    dest = from_tensor(
                        kv_l1[feature], layout=make_layout((panel, self.tile_n * _NZ_ROW)), data_format="nd")
                    part = tile_slice(source, shape, (feature, 0))
                    if const_expr(save_first and first_chunk):
                        # Cached FD restores the first NZ block of each L1 panel before PV.
                        mem_copy(self.kv_first_block[feature], part[0:1, 0:_NZ_ROW])
                    if const_expr(self._cache_dense_window):
                        columns = width * _NZ_ROW
                        begin = target * _NZ_ROW
                        mem_copy(dest[None, begin : begin + columns], part[None, 0:columns])
                    else:
                        mem_copy(tile_slice(dest, shape, (0, half * chunks + chunk)), part)

    @jit
    def run_vector_pipeline_step(
        self, delay, tick, draining, kv_l1, geometry=None, gather_tile=None, page_owner=None):
        gather = delay.tap(0)
        hca_prefetch = self.hca_prefetch
        prefetch = (self._split_csa or hca_prefetch) and not self._cache_dense_window and not self.cached_fd
        if const_expr(prefetch):
            if not draining:
                if const_expr(hca_prefetch):
                    if gather.valid > _TILE_ROWS or self._head_group == 0:
                        self._prefetch_shared_kv_chunk(gather, self._head_group, 0, geometry)
                else:
                    self._prefetch_shared_kv_chunk(gather, self._head_group, 0, geometry)
                    self._prefetch_shared_kv_chunk(gather, self._head_group, 1, geometry)
                    if const_expr(self._can_filter_inline and page_owner is not None):
                        first_ori = gather.first != 0 and gather.n < gather.ori_tiles
                        if self._local_cmp and first_ori and geometry[3] > 0:
                            self._start_inline_row(self._m_idx(gather.m), geometry[0], geometry[3], page_owner)
        score = self.qk_ub.next_read()
        p_l1_write = self.p_l1.next_write()
        kv = delay.tap(1)
        softmax = delay.tap(3)
        update = delay.tap(4)
        replacement_row = dtypes.int64(-1)
        gather_row = dtypes.int64(-1)
        if const_expr(self._cache_dense_window):
            replacement_row = delay.window.gathered_row[0]
            if const_expr(geometry is not None):
                gather_row = self._dense_kv_replacement(delay.window, gather, geometry)
            delay.window.gathered_row[0] = gather_row
        # Retire the preceding PV while the next probability tile becomes ready.
        if tick >= 4 and update.n >= 0:
            self.consume_pv_half(update, 0)
        if tick >= 3 and softmax.n >= 0:
            self.stage_softmax(softmax, score, p_l1_write)
        if tick >= 4 and update.n >= 0:
            self.consume_pv_half(update, 1)
        if const_expr(self._shared_v0):
            if not draining:
                self._produce_shared_kv(gather, tick, geometry, gather_row, prefetch)
            delay.advance()
            return kv_l1
        if tick >= 1 and kv.n >= 0:
            raw0 = self.raw_kv.next_read()
            raw1 = self.raw_kv.next_read()
            if const_expr(self._local_mode1):
                self._dequant_local_half(kv, raw0, kv_l1, 0, replacement_row)
                if not draining:
                    self.gather_quantized(gather, 0, geometry, gather_row, gather_tile)
                self._dequant_local_half(kv, raw1, kv_l1, 1, replacement_row)
            else:
                self.stage_antiquant(kv, raw0, kv_l1[0], 0, 0)
                self.stage_antiquant(kv, raw1, kv_l1[0], 1, 0)
                self.stage_antiquant(kv, raw0, kv_l1[1], 0, 1)
                if not draining:
                    self.gather_quantized(gather, 0, geometry)
                self.stage_antiquant(kv, raw1, kv_l1[1], 1, 1)
            kv_l1 = self.next_kv(True)
        elif not draining:
            self.gather_quantized(gather, 0, geometry, gather_row, gather_tile)
        if not draining:
            self.gather_quantized(gather, 1, geometry, gather_row, gather_tile)
        delay.advance()
        return kv_l1

    @jit
    def _start_inline_row(self, row, batch, limit, cached_batch):
        # Local Mode 1 overwrites the table after producing offsets. Its
        # caller keeps cached_batch invalid so each row reloads the table.
        table, indices = self._cmp_bt, self._cmp_idx
        width = table.shape[1]
        if cached_batch != batch:
            _copy_kv_address_input(self._inline_pages, table, batch * width, width)
        _copy_kv_address_input(self._inline_indices, indices, row * indices.shape[1], limit)

    @jit
    def _finish_inline_row(self, limit, stop):
        width = self._cmp_bt.shape[1]
        pool = self._pa_phys_cmp
        words = from_tensor(
            self._inline_offsets, dtype=dtypes.uint32, layout=make_layout((2 * self._inline_offsets.shape[1],)))
        full = dtypes.int64(0)
        contiguous_pages = pool.shape[1] == 64 and pool.stride[0] == 64 * pool.shape[3]
        offset_fits = pool.shape[0] <= (1 << 26) and width > 0
        if contiguous_pages and offset_fits and limit % _ADDR_LANES == 0:
            _try_full_cmp64(
                self._inline_pages, self._inline_indices, words, self._inline_stats,
                dtypes.int32(limit), dtypes.uint32(min(stop, width * 64)), dtypes.uint32(width - 1),
                dtypes.uint32(pool.shape[3]))
            full = dtypes.int64(self._inline_stats[0])
        if full != limit:
            _filter_cmp_chunk(
                self._inline_pages, self._inline_indices, words, self._inline_stats,
                dtypes.int32(limit), dtypes.int32(stop),
                dtypes.uint32(dtypes.int64(_BYTE_OFFSET_LOW_MASK) // pool.shape[1]),
                dtypes.int32(pool.shape[1]), dtypes.int32(width), pool)
            full = dtypes.int64(self._inline_stats[0])
        return full

    @jit
    def pipeline_vector(self, row_count, s2_end):
        delay = SlotMajorDelayLineGroup(cache_window=self._cache_dense_window)
        tick = dtypes.int64(0)
        job = dtypes.int64(0)
        cached_batch = dtypes.int64(-1)
        kv_l1 = self.next_kv(True)
        batch, batch_end = self._first_batch(), dtypes.int64(-1)
        for ordinal in range(row_count):
            m_seq = (
                self._ordered_local_row(ordinal)
                if const_expr(self._grouped_schedule)
                else ordinal)
            m_idx = self._m_idx(m_seq)
            ori_first = dtypes.int64(0)
            stop = dtypes.int64(0)
            next_batch, next_batch_end = batch, batch_end
            use_geometry = self._grouped_schedule or self._can_filter_inline or self._use_swa_geometry()
            if const_expr(use_geometry):
                kv, tiles, stop = self._query_kv_geometry(m_idx, batch, batch_end, ordinal, True)
                next_batch, next_batch_end, ori_first, ori_length, cmp_length = kv
                begin, end = self.query_tile_range(m_seq, row_count, s2_end, tiles)
            else:
                begin, end = self.query_tile_range(m_seq, row_count, s2_end)
                ori_length = self._kv_valid_width(m_idx)
                cmp_length = dtypes.int64(0)
                if const_expr(self.has_cmp):
                    cmp_length = self._kv_valid_width(m_idx, True)
            batch, batch_end = next_batch, next_batch_end
            # A loop-carried value must have a fixed type, even on paths without geometry.
            geometry = (next_batch, ori_first, ori_length, cmp_length)
            ori_tiles = (ori_length + self.tile_n - 1) // self.tile_n
            for n in range(begin, end):
                if const_expr(self._can_filter_inline):
                    if self._local_cmp and cmp_length > 0 and n == max(begin, ori_tiles):
                        if const_expr(self._split_csa and not self._cache_dense_window and not self.hca_prefetch):
                            if begin >= ori_tiles:
                                self._start_inline_row(m_idx, next_batch, cmp_length, cached_batch)
                        else:
                            self._start_inline_row(m_idx, next_batch, cmp_length, cached_batch)
                        cmp_length = self._finish_inline_row(cmp_length, stop)
                        if const_expr(not self._local_mode1):
                            cached_batch = next_batch
                        geometry = (next_batch, ori_first, ori_length, cmp_length)
                physical_tile = n
                valid = min(self.tile_n, ori_length - n * self.tile_n)
                if const_expr(self.has_cmp):
                    if n >= ori_tiles:
                        valid = min(self.tile_n, cmp_length - (physical_tile - ori_tiles) * self.tile_n)
                        if const_expr(self._can_filter_inline):
                            valid = max(dtypes.int64(0), valid)
                if const_expr(self.quant_mode == GROUP_QUANT_MODE_1):
                    delay.push(
                        m=m_seq,
                        n=n,
                        t=tick,
                        first=n == begin,
                        last=n == end - 1,
                        sum_slot=job % 2,
                        valid=valid,
                        ori_tiles=ori_tiles)
                else:
                    starts_split = m_seq == self._first_split_row and n == self._s2_start
                    starts_joint = m_seq == self._last_split_row and n == self._joint_cut
                    delay.push(
                        m=m_seq,
                        n=n,
                        t=tick,
                        last=1
                        if n == end - 1
                        or (m_seq == self._last_split_row and n + 1 == self._joint_cut)
                        else 0,
                        first=1 if n == begin or starts_split or starts_joint else 0,
                        sum_slot=(job + 1) % 2
                        if m_seq == self._last_split_row
                        and self._joint_cut > 0
                        and n >= self._joint_cut
                        else job % 2,
                        valid=valid,
                        ori_tiles=ori_tiles)
                gather_tile = (
                    physical_tile if const_expr(self._refresh_kv_rows) else None)
                kv_l1 = self.run_vector_pipeline_step(
                    delay, tick, False, kv_l1, geometry if const_expr(use_geometry) else None, gather_tile, cached_batch)
                tick = tick + 1
            job = job + (1 if end > begin else 0)
        for _ in range(4):
            delay.push(
                m=0, n=-1, t=tick, last=0, first=0, sum_slot=0, valid=0, ori_tiles=0)
            kv_l1 = self.run_vector_pipeline_step(delay, tick, True, kv_l1)
            tick = tick + 1
        if const_expr(self._shared_v0):
            self._wait_shared_v0_credits()

    @jit
    def _update_online_output(self, task, vector, half):
        exp_idx, sum_idx = task.t % 2, task.sum_slot
        refresh_recip = half == 0 or self.quant_mode == GROUP_QUANT_MODE_2
        if task.last != 0 and (self.whole_decode or task.m != self._last_split_row):
            if task.n == 0:
                vector.update_o(True, True, exp_idx, sum_idx, True, refresh_recip)
            else:
                vector.update_o(False, True, exp_idx, sum_idx, True, refresh_recip)
            row = self._m_idx(task.m)
            vector.finalize_o(
                self.output_view(row), half, sum_idx, self._lse, self.lse_base(row))
        elif task.n != 0:
            vector.update_o(False, False, exp_idx, sum_idx, False)
        else:
            # The first absolute tile was written straight into the accumulator.
            # Acknowledge FIXPIPE before the result channel advances.
            with vf(mode="simd"):
                mask, _ = rr.update_mask(1, elem_bits=32)
                value = rr.vload(vector.accumulator, 0)
                rr.vstore(vector.accumulator, 0, value, mask)

    @jit
    def stage_update(self, task, vector, half):
        if const_expr(self.whole_decode or self._pair_capable):
            self._update_online_output(task, vector, half)
            return
        exp_idx, sum_idx = task.t % 2, task.sum_slot
        refresh_recip = self.packed or half == 0 or self.quant_mode == GROUP_QUANT_MODE_2
        row = self._m_idx(task.m)
        if task.last == 1:
            if const_expr(self.consistent):
                split = True
            else:
                split = (
                    task.m == self._first_split_row or task.m == self._last_split_row)
            if split:
                if const_expr(self.cached_fd):
                    # A first PV is already in the accumulator. Keep each
                    # cached shard's unnormalized numerator for bulk_fd_reduce.
                    if task.first == 0:
                        vector.update_o(False, False, exp_idx, sum_idx, False)
                elif task.first == 1:
                    vector.update_o(True, True, exp_idx, sum_idx, False, refresh_recip)
                else:
                    vector.update_o(False, True, exp_idx, sum_idx, False, refresh_recip)
                if const_expr(self.consistent):
                    slot = self._m_start + task.m - self._wave_start * self._parts
                else:
                    part = (
                        1
                        if task.m != self._first_split_row and self._s2_start > 0
                        else 0)
                    slot = self._first_fd + part
                    if (
                        task.m == self._last_split_row
                        and self._joint_cut > 0
                        and task.n >= self._joint_cut):
                        slot = self._joint_slot
                slot = self._fd_slot(slot)
                fd_o, fd_ms = self._fd_workspace_views()
                mem_copy(tile_slice(fd_o, (self.tile_cube_m, 256), (slot, half)), vector.accumulator)
                if const_expr(half == 1):
                    vector.stage_partial_stats(fd_ms, slot, sum_idx)
            else:
                if task.first == 1:
                    vector.update_o(True, True, exp_idx, sum_idx, True, refresh_recip)
                else:
                    vector.update_o(False, True, exp_idx, sum_idx, True, refresh_recip)
                vector.finalize_o(
                    self.output_view(row),
                    half,
                    sum_idx,
                    lse_gm=self._lse,
                    lse_base=self.lse_base(row))
        elif task.first == 1:
            # A first non-final PV already occupies the accumulator. Touch one
            # lane to acknowledge the FIXPIPE handoff before its owner is reused.
            with vf(mode="simd"):
                mask, _ = rr.update_mask(1, elem_bits=32)
                value = rr.vload(vector.accumulator, 0)
                rr.vstore(vector.accumulator, 0, value, mask)
        else:
            vector.update_o(False, False, exp_idx, sum_idx, False)

    @jit
    def _fd_slot(self, slot):
        if const_expr(self.split_heads):
            if const_expr(self.consistent):
                slots = self._ws.shape[0] // 2 * self._parts
            else:
                slots = (
                    (self._ws.shape[0] // _PRO_GROUPED_WS_BYTES_PER_CORE) // 2 * FD_SLOTS_PER_CORE)
            return slot + self._head_group * slots
        return slot

    @jit
    def _fd_workspace_views(self):
        # FD views are needed only by split-row staging and final reduction.
        if const_expr(self.consistent):
            slots = self._ws.shape[0] * self._parts
        else:
            bytes_per_core = (
                WS_BYTES_PER_CORE if const_expr(self.packed)
                else _grouped_workspace_bytes_per_core(self.split_heads))
            blocks = self._ws.shape[0] // bytes_per_core
            slots = blocks * FD_SLOTS_PER_CORE
        fd_o0 = dtypes.int64(0)
        ws_f32 = self._ws.view(dtypes.float32)
        if const_expr(self.consistent):
            if const_expr(self._shared_v0):
                ws_f32 = from_tensor(
                    self._ws,
                    layout=make_layout((slots * FD_SLOT_ELEMS,)),
                    dtype=dtypes.float32,
                    data_format="nd")
            else:
                ws_f32 = ws_f32.view(slots * FD_SLOT_ELEMS)
        fd_o = ws_f32[fd_o0 : fd_o0 + slots * FD_O_ELEMS,].view(slots * N1, D)
        fd_ms0 = fd_o0 + slots * FD_O_ELEMS
        fd_ms = ws_f32[fd_ms0 : fd_ms0 + slots * FD_MS_ELEMS,].view(slots * FD_MS_ELEMS)
        return fd_o, fd_ms

    @jit
    def _load_filtered_offsets(self, offsets, row, start, rows):
        local = row - self._wave_start
        mem_copy(self.kv_offsets[0:rows], offsets[local : local + 1, start : start + rows].view(rows))

    @jit
    def _masked_address(self, pool, table, batch, token, first, stop):
        stride = dtypes.int64(pool.stride[0])
        row_bytes = GROUP_PAYLOAD_BYTES if const_expr(self.quant_mode == GROUP_QUANT_MODE_2) else pool.shape[3]
        address = dtypes.int64(-1)
        if const_expr(self.layout_kv == "PA_BBND"):
            size = dtypes.int64(pool.shape[1])
            page = token // size
            slot = token - page * size
            if self._page_topk_mode == 2:
                # Physical offsets are not ordered by logical position. Only
                # pages intersecting the visible interval can contain a match.
                logical = first // size
                while logical * size < stop and address < 0:
                    pos = logical * size + slot
                    if first <= pos and pos < stop and _i64(table, batch, logical) == page:
                        address = page * stride + slot * row_bytes
                    logical = logical + 1
            elif first <= token and token < stop:
                physical = _i64(table, batch, page)
                if physical >= 0:
                    address = physical * stride + slot * row_bytes
        elif first <= token and token < stop:
            base = batch * stride
            if const_expr(self.layout_kv == "TND"):
                base = _i64(table, batch) * row_bytes
            address = base + token * row_bytes
        return address

    @jit
    def _compact_cmp_rows(self, pool, table, indices, offsets, start, end, pages):
        candidates = Buffer(MemLoc.UB, dtypes.int32, make_layout((_FILTER_CHUNK,)))
        selected = Buffer(MemLoc.UB, dtypes.int32, make_layout((_FILTER_CHUNK,)))
        stats = Buffer(MemLoc.UB, dtypes.int32, make_layout((8,)))
        if const_expr(self.layout_kv == "TND"):
            # A chunk may begin mid-tile after causal holes in the previous chunk.
            tiles = _FILTER_CHUNK + TILE_N
            addresses = Buffer(MemLoc.UB, dtypes.int64, make_layout((tiles,)))
            words = from_tensor(addresses, dtype=dtypes.uint32, layout=make_layout((2 * tiles,)))
        else:
            filtered = _filtered_indices(offsets)
            page_size = dtypes.int32(pool.shape[1])
            reciprocal = dtypes.uint32(dtypes.int64(_BYTE_OFFSET_LOW_MASK) // pool.shape[1])
        for row in range(start, end):
            batch = self._row_batch(row)
            local = row - self._wave_start
            count = dtypes.int64(0)
            if self._has_seqused_q == 0 or row - self._batch_query_start(batch) < _i64(self._seqused_q, batch):
                stop = self._cmp_causal_length(row, batch)
                limit = min(indices.shape[1], stop)
                if limit > 0:
                    base = dtypes.uint32(0)
                    if const_expr(self.layout_kv == "TND"):
                        base = dtypes.uint32(_i64(table, batch))
                    else:
                        _copy_kv_address_input(pages, table, batch * table.shape[1], table.shape[1])
                    col = dtypes.int64(0)
                    while col < limit:
                        size = min(limit - col, _FILTER_CHUNK)
                        _copy_kv_address_input(candidates, indices, row * indices.shape[1] + col, size)
                        if const_expr(self.layout_kv == "TND"):
                            _filter_cmp_chunk(
                                None, candidates, selected, stats, dtypes.int32(size), dtypes.int32(stop),
                                None, None, None)
                        else:
                            _filter_cmp_chunk(
                                pages, candidates, selected, stats, dtypes.int32(size), dtypes.int32(stop),
                                reciprocal, page_size, dtypes.int32(table.shape[1]))
                        kept = dtypes.int64(stats[0])
                        if kept > 0:
                            if const_expr(self.layout_kv == "TND"):
                                # Later chunks overwrite only the previous tail padding.
                                end_col = (count + kept + TILE_N - 1) // TILE_N * TILE_N
                                padded = end_col - count
                                _tnd_cmp_offsets(
                                    selected, words, dtypes.uint32(kept), dtypes.int32(padded), base, pool.shape[3])
                                mem_copy(offsets[local : local + 1, count:end_col],
                                         addresses.view(1, tiles)[None, 0:padded])
                            else:
                                mem_copy(filtered[local : local + 1, count : count + kept],
                                         selected.view(1, _FILTER_CHUNK)[None, 0:kept])
                            count = count + kept
                        col = limit if dtypes.int64(stats[1]) < size else col + size
            vec_store_bypass(offsets.ptr((local, offsets.shape[1] - 1)), count)

    @jit
    def _compact_sparse_rows(self, pool, table, indices, lengths, offsets, start, end, is_cmp):
        for row in range(start, end):
            batch = self._row_batch(row)
            local = row - self._wave_start
            count = dtypes.int64(0)
            if self._has_seqused_q == 0 or row - self._batch_query_start(batch) < _i64(self._seqused_q, batch):
                first, width = self._logical_range(row, batch, is_cmp)
                stop = first + width
                # Golden limits the candidate prefix by the exclusive upper
                # bound, then filters individual tokens without reordering.
                limit = min(indices.shape[1], stop)
                if const_expr(self.quant_mode == GROUP_QUANT_MODE_2):
                    mask = self._cmp_mask if const_expr(is_cmp) else self._ori_mask
                    if mask == 0:
                        limit = min(limit, _i64(lengths, row))
                col = dtypes.int64(0)
                last = dtypes.int64(0)
                while col < limit and width > 0:
                    token = _i64(indices, row, col)
                    col = col + 1
                    if token < 0:
                        col = limit
                    else:
                        address = self._masked_address(pool, table, batch, token, first, stop)
                        if address >= 0:
                            vec_store_bypass(offsets.ptr((local, count)), address)
                            last = address
                            count = count + 1
                padded = (count + TILE_N - 1) // TILE_N * TILE_N
                for lane in range(count, padded):
                    vec_store_bypass(offsets.ptr((local, lane)), last)
            vec_store_bypass(offsets.ptr((local, offsets.shape[1] - 1)), count)

    @jit
    def _prepare_sparse_side(self, is_cmp, start, end, first_row, used, has_used, pages, index_ub, offset_ub):
        if const_expr(is_cmp):
            pool, table, indices = self._pa_phys_cmp, self._cmp_bt, self._cmp_idx
            lengths, offsets = self._cmp_topk_length, self._cmp_offsets
        else:
            pool, table, indices = self._pa_phys, self._ori_bt, self._ori_idx
            lengths, offsets = self._ori_topk_length, self._ori_offsets
        if const_expr(offsets is not None):
            if self._compact_side(is_cmp):
                vector_cmp = is_cmp and self.quant_mode == GROUP_QUANT_MODE_1
                if const_expr(vector_cmp and (self.inline_pa or self.layout_kv == "TND")):
                    self._compact_cmp_rows(pool, table, indices, offsets, start, end, pages)
                else:
                    self._compact_sparse_rows(pool, table, indices, lengths, offsets, start, end, is_cmp)
            elif const_expr(self.layout_kv == "PA_BBND" and self.quant_mode != GROUP_QUANT_MODE_2):
                if offsets.shape[1] > 1:
                    query = SimpleNamespace(
                        cu_q=self._cu_q, seq=self._seq, used=self._seqused_q, has_used=self._has_seqused_q)
                    scratch = SimpleNamespace(pages=pages, indices=index_ub, offsets=offset_ub)
                    rows = SimpleNamespace(start=start, end=end, first=first_row)
                    _precompute_pa_pool(pool, table, indices, lengths, offsets, query, scratch, rows, used, has_used)

    @jit
    def _prepare_pa_offsets(
        self, wave_start, ori_used=None, cmp_used=None, has_ori_used=0, has_cmp_used=0):
        has_precomputed = False
        if const_expr(self._ori_offsets is not None):
            has_precomputed = self._ori_offsets.shape[1] > 1
        if const_expr(self._cmp_offsets is not None):
            has_precomputed = has_precomputed or self._cmp_offsets.shape[1] > 1
        if has_precomputed:
            if not is_aic():
                block, blocks = (
                    dtypes.int64(get_block_idx()),
                    dtypes.int64(get_block_num()))
                if const_expr(self.consistent):
                    # One query per producer, with a wave-local row in the GM offset table.
                    first_row = wave_start
                    start = first_row + block
                    end = min(start + 1, self._query_rows)
                    if const_expr(self.split_heads):
                        end = min(end, first_row + blocks // 2)
                else:
                    first_row = dtypes.int64(0)
                    start = self._query_rows * block // blocks
                    end = self._query_rows * (block + 1) // blocks
                pages = Buffer(MemLoc.UB, dtypes.int32, make_layout((_ADDR_PAGE_ENTRIES,)))
                indices = Buffer(MemLoc.UB, dtypes.int32, make_layout((_ADDR_ROW_CAPACITY,)))
                offsets = Buffer(MemLoc.UB, dtypes.int64, make_layout((_ADDR_ROW_CAPACITY,)))
                self._prepare_sparse_side(False, start, end, first_row, ori_used, has_ori_used, pages, indices, offsets)
                self._prepare_sparse_side(True, start, end, first_row, cmp_used, has_cmp_used, pages, indices, offsets)
                if const_expr(not self.packed):
                    data_barrier(scope="gm")
            # Address rows have a unique producer and may be read by several FA
            # cores when a query is split. Publish all writes before reclaiming UB.
            global_sync_all()
        onchip_rewind(reset_sync_id=False)

    @jit
    def _antiquant_vf_fp8_g32(self, kv_fp8, out, feature_half):
        # ORI byte order is nope[448], rope[64], then 16 BF16 scales.
        # Decode two 128-value chunks directly to BF16.
        # Each chunk uses four group-32 scales and writes matching NZ columns.
        subtile_rows = _TILE_ROWS
        scale_view = from_tensor(
            kv_fp8,
            layout=make_layout((_TILE_ROWS, _ROW_BF16)),
            dtype=dtypes.bfloat16,
            data_format="nd")
        with vf(mode="simd"):
            m16, _ = rr.update_mask(_VL, elem_bits=16)
            row_bf16, row_fp8 = _ROW_BF16, _COMBINE_DIM

            for i in range(subtile_rows):
                group_scales = rr.vreinterpret_lanes(
                    rr.vload_broadcast(
                        scale_view,
                        _SCALE_BF16_OFF + i * row_bf16 + 8 * feature_half,
                        mode="elem2datablock"),
                    dtypes.bfloat16)
                s0, s1 = rr.vinterleave(group_scales, group_scales)
                scale_vectors = (s0, s1)
                for j in range_constexpr(_KV_FEATURES // _KV_NUM_PER_LOOP):
                    src_j = feature_half * _KV_FEATURES + j * _KV_NUM_PER_LOOP
                    dst_j = j * _KV_NUM_PER_LOOP
                    s = i * row_fp8 + src_j
                    unpacked = rr.vload_unpack(kv_fp8, s, unpack_mode="b8_to_b16")
                    encoded = rr.vreinterpret_lanes(unpacked, dtypes.uint16)
                    indices = rr.vbitwise_and(encoded, rr.vdups(255, dtypes.uint16), mask=m16)
                    raw = rr.vreinterpret_lanes(rr.vgather(self.fp8_lut, indices, mask=m16), dtypes.bfloat16)
                    svec = scale_vectors[j]
                    packed = rr.vmul(raw, svec, mask=m16)
                    self._v0_store(out, i, dst_j, packed, m16)

    @jit
    def _antiquant_vf_fp4_g16(self, kv_fp8, out, feature_half):
        # CMP layout: 224 nope bytes, 32 rope bytes, and 64 scale bytes.
        # UNPACK4 + packed FP4 reinterpret + quarter-0 cast.
        # Packed FP4 consumes an 8-bit mask; each byte expands to two BF16 values.
        # Scales follow groups of 16 features, and _v0_store writes NZ65 faces.
        subtile_rows = _TILE_ROWS
        scale_view = from_tensor(
            kv_fp8,
            layout=make_layout((_TILE_ROWS, _ROW_BF16)),
            dtype=dtypes.bfloat16,
            data_format="nd")
        with vf(mode="simd"):
            m16, _ = rr.update_mask(_VL, elem_bits=16)
            row_fp8 = _COMBINE_DIM
            scale_off = SCALE_BF16_OFF_CMP

            # Gather each FP4 group scale from the byte buffer and interpret it as BF16.
            fm = rr.full_mask()
            fm.elem_bits = 8
            for i in range(subtile_rows):
                for p in range_constexpr(_KV_FEATURES // _KV_NUM_PER_LOOP):
                    src_p = feature_half * (_KV_FEATURES // 2) + p * _TILE_SIZE
                    dst_p = p * _KV_NUM_PER_LOOP
                    u = rr.vload_unpack(kv_fp8, src_p + i * row_fp8, unpack_mode=rr.UnpackMode.UNPACK4)
                    f4 = rr.vreinterpret_lanes(u, dtypes.fp4x2_e2m1)
                    vals = rr.vcast(f4, dtypes.bfloat16, mask=fm, reg_layout=rr.RegLayout.ZERO)
                    scales = rr.vreinterpret_lanes(
                        rr.vload_broadcast(
                            scale_view,
                            scale_off
                            + i * _ROW_BF16
                            + feature_half * (_KV_FEATURES // 16)
                            + 8 * p,
                            mode="elem2datablock"),
                        dtypes.bfloat16)
                    packed = rr.vmul(vals, scales, mask=m16)
                    self._v0_store(out, i, dst_p, packed, m16)



def _get_cube_core_num(device):
    """Return the available 1:1 Cube/Vector block count used by metadata."""
    from ...mixed_quant_sparse_flash_mla import _get_available_core_counts

    cubes, vectors = _get_available_core_counts(device)
    blocks = min(cubes, vectors)
    return blocks


def construct_workspace(metadata, bytes_per_core=WS_BYTES_PER_CORE, blocks=None):
    # Workspace capacity determines the same launch grid as the metadata.
    if blocks is None:
        blocks = _get_cube_core_num(metadata.device)
    ws_bytes = blocks * bytes_per_core
    return torch.empty(ws_bytes, dtype=torch.uint8, device=metadata.device)


def _grouped_workspace_bytes_per_core(split_heads):
    return _PRO_GROUPED_WS_BYTES_PER_CORE if split_heads else GROUPED_WS_BYTES_PER_CORE


@jit
def _query_kernel_views(q, out, sinks, lse, rows, heads):
    q_flat = q.view(rows, heads, D)
    if const_expr(sinks is not None):
        q_flat = q.view(rows * heads, D)
    sinks_view = None
    if const_expr(sinks is not None):
        sinks_view = sinks.view(1, heads)
    lse_flat = None
    if const_expr(lse is not None):
        lse_flat = lse.view(rows * heads)
    return q_flat, out.view(rows * heads, D), sinks_view, lse_flat


@jit
def _sparse_launch_views(idx, length, rows):
    idx_flat = length_flat = None
    if const_expr(idx is not None):
        index_rows = idx.shape[0] * idx.shape[1] if const_expr(rows is None) else rows
        idx_flat = idx.view(index_rows, idx.shape[-1])
    if const_expr(length is not None):
        length_rows = length.shape[0] * length.shape[1] if const_expr(rows is None) else rows
        length_flat = length.view(length_rows)
    return idx_flat, length_flat


@jit
def _kernel_launch_args(
    views, sparse_rows, ori, cmp, cu_q, metadata, workspace, scale, seqused_q, has_seqused_q):
    q_flat, out_flat, sinks_view, lse_flat = views
    ori_pool, ori_idx, ori_len, ori_bt, ori_offsets, ori_aligned = ori
    cmp_pool, cmp_idx, cmp_len, cmp_bt, cmp_offsets, cmp_aligned = cmp
    ori_idx, ori_len = _sparse_launch_views(ori_idx, ori_len, sparse_rows)
    cmp_idx, cmp_len = _sparse_launch_views(cmp_idx, cmp_len, sparse_rows)
    return dict(
        out_gm=out_flat, q_gm=q_flat, sinks_gm=sinks_view, softmax_lse=lse_flat,
        pa_phys_gm=ori_pool, ori_offsets_gm=ori_offsets, ori_idx_gm=ori_idx,
        ori_topk_length=ori_len, ori_bt=ori_bt, ori_gather_aligned=ori_aligned,
        pa_phys_cmp_gm=cmp_pool, cmp_offsets_gm=cmp_offsets, cmp_idx_gm=cmp_idx,
        cmp_topk_length=cmp_len, cmp_bt=cmp_bt, cmp_gather_aligned=cmp_aligned,
        cu_seqlens_q=cu_q, ws_gm=workspace, metadata_gm=metadata, softmax_scale=scale,
        seqused_q=seqused_q, has_seqused_q=has_seqused_q)


# Host Tensor and scalar slots must stay individually typed. The two entry points
# share the named binding in _attention_tensor_specs and _attention_launch_args.
@host
def _run_grouped_mqsmla(
    q_gm: Tensor,
    ori_kv_gm: Tensor,
    ori_idx_gm: Tensor,
    ori_bt_gm: Tensor,
    ori_len_gm: Tensor,
    out_gm: Tensor,
    sinks_gm: Tensor,
    cu_seqlens_q: Tensor,
    metadata_gm: Tensor,
    workspace_gm: Tensor,
    *,
    cmp_kv_gm: Tensor = None,
    cmp_idx_gm: Tensor = None,
    cmp_bt_gm: Tensor = None,
    cmp_len_gm: Tensor = None,
    lse_gm: Tensor = None,
    softmax_scale: dtypes.float32 = 1.0,
    seqused_q: Tensor = None,
    has_seqused_q: dtypes.int32 = 0,
    ori_offsets: Tensor = None,
    cmp_offsets: Tensor = None,
    ori_gather_aligned: dtypes.int32 = 0,
    cmp_gather_aligned: dtypes.int32 = 0,
    head_bucket: Constexpr[int] = 64,
    layout_kv: Constexpr[str] = "PA_BBND",
    consistent: Constexpr[bool] = False,
    wave_start: dtypes.int64 = 0,
    inline_pa: Constexpr[bool] = False,
    quant_mode: Constexpr[int] = GROUP_QUANT_MODE_1,
    ori_used: Tensor = None,
    cmp_used: Tensor = None,
    cmp_residual: Tensor = None,
    win_left: dtypes.int64 = -1,
    win_right: dtypes.int64 = -1,
    cmp_ratio=1,
    has_ori_used: dtypes.int32 = 0,
    has_cmp_used: dtypes.int32 = 0,
    cached_fd_tiles: Constexpr[int] = 0,
    whole_decode: Constexpr[bool] = False,
    dense_ori_page_bits: dtypes.int32 = 0,
    runtime_schedule: dtypes.int32 = 0):
    """Adapt dynamic tensor views and launch the device kernel from a JIT entry."""
    # Each core has two FD staging slots; workspace capacity determines the dynamic launch grid.
    if const_expr(consistent):
        blocks = workspace_gm.shape[0]
    else:
        blocks = workspace_gm.shape[0] // _grouped_workspace_bytes_per_core(head_bucket > N1)

    def kernel_for(
        swa_window=False, check_swa_prefix=False, csa_fd_tiles=0, hca_page_bits=0,
        hca_prefetch=False, direct_swa=False, row_grid=False):
        cu_q = cu_seqlens_q.view(1, cu_seqlens_q.shape[0])
        cmp_lengths = cmp_len_gm if const_expr(cmp_idx_gm is not None) else None
        views = _query_kernel_views(q_gm, out_gm, sinks_gm, lse_gm, q_gm.shape[0], q_gm.shape[1])
        args = _kernel_launch_args(
            views, None,
            (ori_kv_gm, ori_idx_gm, ori_len_gm, ori_bt_gm, ori_offsets, ori_gather_aligned),
            (cmp_kv_gm, cmp_idx_gm, cmp_lengths, cmp_bt_gm, cmp_offsets, cmp_gather_aligned),
            cu_q, metadata_gm, workspace_gm, softmax_scale, seqused_q, has_seqused_q)
        args.update(
            profile_inputs=_profile_tensors(
                q_gm, ori_kv_gm, cmp_kv_gm, ori_idx_gm, cmp_idx_gm, ori_bt_gm, cmp_bt_gm,
                cu_seqlens_q, seqused_q, ori_used, cmp_used, cmp_residual, ori_len_gm, cmp_len_gm,
                sinks_gm, metadata_gm),
            profile_outputs=_profile_tensors(out_gm, lse_gm),
            wave_start=wave_start, query_rows=q_gm.shape[0], ori_used=ori_used, cmp_used=cmp_used,
            cmp_residual=cmp_residual, win_left=win_left, win_right=win_right, cmp_ratio=cmp_ratio,
            has_ori_used=has_ori_used, has_cmp_used=has_cmp_used)

        schedule = _KernelSchedule(
            dense_ori_page_bits=hca_page_bits,
            cached_fd_tiles=cached_fd_tiles or csa_fd_tiles,
            whole_decode=whole_decode or row_grid,
            swa_window=swa_window,
            check_swa_prefix=check_swa_prefix,
            direct_swa=direct_swa,
            hca_prefetch=hca_prefetch)
        op = MqsmlaKernel(
            has_cmp=cmp_kv_gm is not None,
            has_ori=ori_kv_gm is not None,
            layout_kv=layout_kv,
            consistent=consistent,
            inline_pa=inline_pa,
            schedule=schedule,
            quant_mode=quant_mode,
            head_bucket=head_bucket)
        return op, args

    dense_ori = ori_kv_gm is not None and ori_idx_gm is None
    mode1_dense_ori = quant_mode == GROUP_QUANT_MODE_1 and not consistent and dense_ori
    paged_ori = mode1_dense_ori and layout_kv == "PA_BBND"
    if const_expr(head_bucket == _SERIAL_HEAD_BUCKET):
        op, args = kernel_for()
        op[blocks](**args, head_start=0)
        op[blocks](**args, head_start=N1)
    elif const_expr(mode1_dense_ori and layout_kv in ("PA_BBND", "TND") and cmp_kv_gm is None):
        if runtime_schedule != 0:
            if const_expr(layout_kv == "TND"):
                op, args = kernel_for(True)
                op[blocks](**args)
            else:
                # Paged KV may favor a full gather on a growing single-batch prefix.
                rows = q_gm.shape[0]
                batches = cu_seqlens_q.shape[0] - 1
                row_blocks = blocks // 2 if const_expr(head_bucket > N1) else blocks
                # Two KV slots cannot amortize a rolling update on a short local schedule.
                # Retain the SWA geometry and the ordinary vector tail without tracking a window.
                if head_bucket == N1 and rows <= 2 * row_blocks:
                    op, args = kernel_for(direct_swa=True)
                    op[blocks](**args)
                elif runtime_schedule == _WHOLE_ROW_GRID:
                    op, args = kernel_for(True, row_grid=True)
                    op[blocks](**args)
                elif batches == 1 and row_blocks < rows and rows <= 2 * (TILE_N - 1) * row_blocks:
                    op, args = kernel_for(True, check_swa_prefix=True)
                    op[blocks](**args)
                else:
                    op, args = kernel_for(True)
                    op[blocks](**args)
        else:
            op, args = kernel_for()
            op[blocks](**args)
    elif const_expr(paged_ori and cmp_idx_gm is not None):
        # The exported CSA signature also covers one cached tile per FD owner.
        if inline_pa and head_bucket > N1 and runtime_schedule == _WHOLE_ROW_GRID:
            op, args = kernel_for(row_grid=True)
            op[blocks](**args)
        elif runtime_schedule == 1:
            op, args = kernel_for(csa_fd_tiles=1)
            op[blocks](**args)
        else:
            op, args = kernel_for()
            op[blocks](**args)
    elif const_expr(paged_ori and cmp_kv_gm is not None and cmp_idx_gm is None):
        if whole_decode and head_bucket > N1 and dense_ori_page_bits == _DENSE_DECODE_PAGE_BITS:
            op, args = kernel_for(hca_page_bits=_DENSE_DECODE_PAGE_BITS)
            op[blocks](**args)
        elif dense_ori_page_bits == 1:
            op, args = kernel_for(hca_page_bits=1)
            op[blocks](**args)
        elif dense_ori_page_bits == _DENSE_PREFILL_ORI_PAGE_BITS:
            op, args = kernel_for(hca_page_bits=_DENSE_PREFILL_ORI_PAGE_BITS)
            op[blocks](**args)
        elif const_expr(head_bucket > N1 and not cached_fd_tiles and not whole_decode):
            if runtime_schedule != 0:
                op, args = kernel_for(hca_prefetch=True)
                op[blocks](**args)
            else:
                op, args = kernel_for()
                op[blocks](**args)
        else:
            op, args = kernel_for()
            op[blocks](**args)
    else:
        op, args = kernel_for()
        op[blocks](**args)


def _kv_row_bytes(quant_mode):
    if quant_mode == MIXED_QUANT_MODE:
        return KV_ROW_BYTES_ORI, KV_ROW_BYTES_CMP
    width = (
        GROUP_ROW_BYTES if quant_mode == GROUP_QUANT_MODE_1 else PAGE_QUANT_ROW_BYTES)
    return width, width


def _normalize_grouped_kv_view(kv):
    # Preserve the caller's strides, including singleton axes, for CommonChecker.
    if isinstance(kv, torch.Tensor) and kv.dtype == torch.float8_e4m3fn:
        return kv.view(torch.uint8)
    return kv


_HSCB_WAIT = re.compile(r"\basc_sync_block_wait\s*\(\s*PIPE_MTE2\s*,\s*(8|9|10)\s*\)\s*;")
_HSCB_CALL = "mqsmla_hscb_pair_{}(static_cast<uint8_t>(static_cast<uint32_t>(block_idx) >> 1));"


def _lower_hscb(source):
    """Replace paired Cube waits before either JIT compilation or OpKit publication."""

    include = '#include "c_api/asc_simd.h"'
    names = {_HSCB_KV_FAST_FLAG: "fast", _HSCB_KV_READY_FLAG: "mte2", _HSCB_KV_RELEASE_FLAG: "retired"}
    source = _HSCB_WAIT.sub(lambda match: _HSCB_CALL.format(names[int(match[1])]), source)
    # Each group range covers up to 32 Cube pairs. The rolling-window
    # ready and release rendezvous use separate group IDs and short registers.
    implementation = """
#include "basic_api/kernel_operator_group_sync_intf.h"
__aicore__ inline void mqsmla_hscb_pair_fast(uint8_t group_id)
{
    if ASC_IS_AIC {
        AscendC::GroupSync<> group(group_id, 2);
        group.Sync<PIPE_MTE2>();
    }
}
__aicore__ inline void mqsmla_hscb_pair_mte2(uint8_t group_id)
{
    if ASC_IS_AIC {
        AscendC::GroupSync<15> group(64 + group_id, 2);
        pipe_barrier(PIPE_MTE2);
        group.Sync<PIPE_MTE2>();
        pipe_barrier(PIPE_MTE2);
    }
}
__aicore__ inline void mqsmla_hscb_pair_retired(uint8_t group_id)
{
    if ASC_IS_AIC {
        AscendC::GroupSync<14> group(96 + group_id, 2);
        pipe_barrier(PIPE_MTE2);
        group.Sync<PIPE_MTE2>();
        pipe_barrier(PIPE_MTE2);
    }
}
"""
    source = source.replace(include, include + implementation, 1)
    return source


class _HscbTranslation:
    """Adapt only the two device translation entry points in the DSL builder."""

    def __init__(self, dialect):
        self.dialect = dialect

    def __getattr__(self, name):
        return getattr(self.dialect, name)

    def translate_to_ascendc(self, *args, **kwargs):
        source = self.dialect.translate_to_ascendc(*args, **kwargs)
        return _lower_hscb(source) if _HSCB_COMPILATION.get() else source

    def translate_to_source_bundle(self, *args, **kwargs):
        source, metadata = self.dialect.translate_to_source_bundle(*args, **kwargs)
        if _HSCB_COMPILATION.get() and not kwargs.get("host_only"):
            source = _lower_hscb(source)
        return source, metadata


class _HscbPublication:
    # A detached IR worker cannot see this operator's translation context.
    # Keep these variants local and validate the exact artifact passed to OpKit.
    submit_source = None

    def __init__(self, collector):
        self.collector = collector

    def __getattr__(self, name):
        return getattr(self.collector, name)

    def record(self, artifact, function):
        self.collector.record(artifact, function)


def _compile_grouped_with_hscb(specs):
    from cannbotdsl.aot import collection
    from cannbotdsl.core.compiler import builder

    collector = collection.current_collection() if builder._SOURCE_ONLY.get() else None
    with _HSCB_COMPILER_LOCK:
        dialect = builder.cannbotir
        builder.cannbotir = _HscbTranslation(dialect)
        token = _HSCB_COMPILATION.set(True)
        publication = collection.COLLECTOR.set(_HscbPublication(collector)) if collector is not None else None
        try:
            return cannbotdsl.compile(_run_grouped_mqsmla, **specs)
        finally:
            if publication is not None:
                collection.COLLECTOR.reset(publication)
            _HSCB_COMPILATION.reset(token)
            builder.cannbotir = dialect


def _kv_tensor_specs(
    side, row_bytes, query_axes, batch, boundaries, layout_kv, has_indices,
    grouped):
    paged = layout_kv == "PA_BBND"
    if not grouped and layout_kv in ("TND", "TND_FIXED"):
        pool = TensorSpec((Dim(f"{side}_TOKENS"), N2, row_bytes), dtypes.uint8)
    else:
        outer = Dim(f"{side}_PAGES", min=1) if grouped or paged else batch
        span = 1 if layout_kv == "TND" else Dim(f"{side}_BS", min=1, max=_MAX_PA_BLOCK_SIZE if paged else None)
        stride = Dim(f"{side}_STRIDE", min=1) if grouped else Dim(f"{side}_STRIDE")
        pool = TensorSpec((outer, span, N2, row_bytes), dtypes.uint8, stride=(stride, row_bytes, row_bytes, 1))
    i32 = dtypes.int32
    table = None
    if paged:
        table = TensorSpec((batch, Dim(f"{side}_BT", min=1)), i32)
    elif layout_kv == "TND":
        table = TensorSpec((boundaries,), i32)
    index = length = offsets = None
    if has_indices:
        slots = Dim("K1" if side == "ORI" else "K2", min=1)
        index = TensorSpec((*query_axes, N2, slots), i32)
        length = TensorSpec((*query_axes, N2), i32)
        if grouped or paged:
            offsets = TensorSpec((Dim(f"{side}_ADDR_ROWS", min=1), Dim(f"{side}_ADDR_K", min=1)), dtypes.int64)
    return (pool, index, table, length), offsets


class _QuerySpec(NamedTuple):
    axes: tuple
    heads: Dim
    lse_axes: Optional[tuple]
    batch: Dim
    boundaries: Dim
    seqused_size: Dim


def _attention_tensor_specs(
    query: _QuerySpec, layout_kv, consistent, bytes_per_core, ori_config, cmp_config, grouped,
    split_heads=False, has_sinks=True):
    query_axes, heads, lse_axes, batch, boundaries, seqused_size = query

    def side_specs(side, config):
        row_bytes, present, has_indices = config
        if not present:
            return (None, None, None, None), None
        return _kv_tensor_specs(
            side, row_bytes, query_axes, batch, boundaries, layout_kv,
            has_indices, grouped)

    ori, ori_offsets = side_specs("ORI", ori_config)
    cmp, cmp_offsets = side_specs("CMP", cmp_config)
    min_blocks = 2 if split_heads else 1
    if consistent:
        workspace_shape = (Dim("CORES", min=min_blocks), Dim("FD_BYTES", min=FD_SLOT_ELEMS * 4))
    else:
        workspace_shape = (
            Dim("WORKSPACE_BYTES", min=min_blocks * bytes_per_core, multiple_of=bytes_per_core),)
    i32 = dtypes.int32
    query_shape = (*query_axes, heads, D)
    return dict(
        q_gm=TensorSpec(query_shape, dtypes.bfloat16),
        ori_kv_gm=ori[0], ori_idx_gm=ori[1], ori_bt_gm=ori[2], ori_len_gm=ori[3],
        out_gm=TensorSpec(query_shape, dtypes.bfloat16),
        sinks_gm=TensorSpec((heads,), dtypes.float32) if has_sinks else None,
        cu_seqlens_q=TensorSpec((boundaries,), i32) if len(query_axes) == 1 else None,
        metadata_gm=TensorSpec((Dim("METADATA_SIZE", min=1024),), i32),
        workspace_gm=TensorSpec(workspace_shape, dtypes.uint8),
        cmp_kv_gm=cmp[0], cmp_idx_gm=cmp[1], cmp_bt_gm=cmp[2], cmp_len_gm=cmp[3],
        lse_gm=TensorSpec(lse_axes, dtypes.float32) if lse_axes is not None else None,
        softmax_scale=dtypes.float32, seqused_q=TensorSpec((seqused_size,), i32), has_seqused_q=i32,
        ori_offsets=ori_offsets, cmp_offsets=cmp_offsets, ori_gather_aligned=i32, cmp_gather_aligned=i32)


class _Variant(NamedTuple):
    quant_mode: int
    has_cmp: bool
    has_lse: bool
    layout_kv: str
    consistent: bool
    inline_pa: bool
    has_ori: bool
    layout_q: str = "TND"
    head_bucket: int = N1
    ori_sparse: bool = True
    cmp_sparse: bool = True
    cached_fd_tiles: int = 0
    whole_decode: bool = False


@cache
def _compile_grouped_variant(variant: _Variant):
    """Keep structured keys in Python and primitive fields in the AOT manifest."""
    return _compile_mqsmla_variant(**variant._asdict())


def _build_grouped_variant(variant: _Variant):
    """Build a dynamic signature for the supplied KV pools and address layout."""
    rows = Dim("T1", min=1)
    heads = Dim("N1", min=1 if variant.head_bucket == N1 else N1 + 1, max=variant.head_bucket or MAX_Q_HEADS)
    batch = Dim("B", min=1)
    ori_row_bytes, cmp_row_bytes = _kv_row_bytes(variant.quant_mode)
    # The runtime seqused slot binds B even when its public argument is absent.
    specs = _attention_tensor_specs(
        _QuerySpec((rows,), heads, (N2, rows, heads) if variant.has_lse else None, batch, batch + 1, batch),
        variant.layout_kv, variant.consistent,
        _grouped_workspace_bytes_per_core(variant.head_bucket > N1),
        (ori_row_bytes, variant.has_ori, variant.ori_sparse),
        (cmp_row_bytes, variant.has_cmp, variant.cmp_sparse),
        True, split_heads=variant.head_bucket > N1)
    i32 = dtypes.int32
    lengths = TensorSpec((batch,), i32)
    specs.update(
        head_bucket=variant.head_bucket, layout_kv=variant.layout_kv, consistent=variant.consistent,
        wave_start=dtypes.int64, inline_pa=variant.inline_pa, quant_mode=variant.quant_mode,
        ori_used=lengths if variant.has_ori else None,
        cmp_used=lengths if variant.has_cmp else None,
        cmp_residual=lengths if variant.has_cmp else None,
        win_left=dtypes.int64, win_right=dtypes.int64, cmp_ratio=QuantParams,
        has_ori_used=i32, has_cmp_used=i32, cached_fd_tiles=variant.cached_fd_tiles,
        whole_decode=variant.whole_decode, dense_ori_page_bits=i32, runtime_schedule=i32)
    if variant.head_bucket > N1:
        return _compile_grouped_with_hscb(specs)
    return cannbotdsl.compile(_run_grouped_mqsmla, **specs)


def _whole_decode_geometry(
    rows, batches, blocks, split_heads, page_bits, cmp_capacity, left, right):
    # Mirror the existing device whole-row gate using launch and shape metadata.
    row_blocks = blocks // 2 if split_heads else blocks
    large_ori_page = page_bits == _DENSE_PREFILL_ORI_PAGE_BITS
    min_rows = (
        _WHOLE_ROW_BATCHES_PER_CORE
        if split_heads and large_ori_page
        else _WHOLE_ROW_QUERIES_PER_CORE)
    return (
        row_blocks > 0
        and rows < batches * _KV_L2_PREFILL_MIN_QUERIES
        and (large_ori_page or batches >= row_blocks * _WHOLE_ROW_BATCHES_PER_CORE)
        and rows >= row_blocks * min_rows
        and cmp_capacity <= _TILE_ROWS
        and left >= 0
        and right >= 0
        and left + right + 1 <= TILE_N)


def _grouped_topk_length(indices, lengths):
    # Masked rows use K in the kernel. Bind the unused length slot with
    # a contiguous view of the index storage to keep one Provider signature.
    if indices is None or lengths is not None:
        return lengths
    return indices.view(-1)[:indices.shape[0]].view(-1, N2)


def _attention_workspace(
    metadata, blocks, bytes_per_core, consistent, ori_indices, cmp_indices,
    full_capacity=False, split_heads=False):
    if not consistent:
        return construct_workspace(metadata, bytes_per_core, blocks)
    # Two independently rounded pools need at most 33 logical blocks.
    capacity = _CONSISTENCY_TARGET_PARTS + 1
    if not full_capacity:
        capacity = min(
            capacity,
            sum((idx.shape[-1] + TILE_N - 1) // TILE_N for idx in (ori_indices, cmp_indices) if idx is not None))
    fd_bytes = capacity * FD_SLOT_ELEMS * 4
    shared_bytes = _SHARED_KV_BYTES_PER_CORE if split_heads else 0
    return torch.empty((blocks, fd_bytes + shared_bytes), dtype=torch.uint8, device=metadata.device)


@dataclass
class _AttentionInputs:
    """Private, mutable views in the argument order of the public DSL entry."""

    q: torch.Tensor
    quant_mode: int
    ori_kv: Optional[torch.Tensor] = None
    cmp_kv: Optional[torch.Tensor] = None
    ori_sparse_indices: Optional[torch.Tensor] = None
    cmp_sparse_indices: Optional[torch.Tensor] = None
    ori_block_table: Optional[torch.Tensor] = None
    cmp_block_table: Optional[torch.Tensor] = None
    cu_seqlens_q: Optional[torch.Tensor] = None
    cu_seqlens_ori_kv: Optional[torch.Tensor] = None
    cu_seqlens_cmp_kv: Optional[torch.Tensor] = None
    seqused_q: Optional[torch.Tensor] = None
    seqused_ori_kv: Optional[torch.Tensor] = None
    seqused_cmp_kv: Optional[torch.Tensor] = None
    cmp_residual_kv: Optional[torch.Tensor] = None
    ori_topk_length: Optional[torch.Tensor] = None
    cmp_topk_length: Optional[torch.Tensor] = None
    sinks: Optional[torch.Tensor] = None
    metadata: Optional[torch.Tensor] = None
    rope_head_dim: Optional[int] = None
    softmax_scale: Optional[float] = None
    cmp_ratio: int = 1
    ori_mask_mode: int = 0
    cmp_mask_mode: int = 0
    ori_win_left: int = -1
    ori_win_right: int = -1
    layout_q: str = "BSND"
    layout_kv: str = "BSND"
    topk_value_mode: int = 1
    return_softmax_lse: bool = False
    key_dtype: Optional[int] = None
    value_dtype: Optional[int] = None


def _attention_launch_args(call: _AttentionInputs, out, lse, workspace, scale, placeholder, offsets, aligned):
    # AOT omits absent Tensor slots. Name the remaining slots exactly as in @host.
    args = dict(
        q_gm=call.q, out_gm=out, sinks_gm=call.sinks, cu_seqlens_q=call.cu_seqlens_q,
        metadata_gm=call.metadata, workspace_gm=workspace,
        ori_kv_gm=call.ori_kv, ori_idx_gm=call.ori_sparse_indices,
        ori_bt_gm=call.ori_block_table, ori_len_gm=call.ori_topk_length,
        cmp_kv_gm=call.cmp_kv, cmp_idx_gm=call.cmp_sparse_indices,
        cmp_bt_gm=call.cmp_block_table, cmp_len_gm=call.cmp_topk_length,
        lse_gm=lse if call.return_softmax_lse else None, softmax_scale=scale,
        seqused_q=call.seqused_q if call.seqused_q is not None else placeholder,
        has_seqused_q=int(call.seqused_q is not None),
        ori_offsets=offsets[0], cmp_offsets=offsets[1],
        ori_gather_aligned=aligned[0], cmp_gather_aligned=aligned[1])
    return {name: value for name, value in args.items() if value is not None}


def _grouped_workspace(
    call: _AttentionInputs, blocks, split_heads, consistent, dense_ori, dense_cmp, cmp_gather_aligned):
    rows, has_ori = call.q.shape[0], call.ori_kv is not None
    mode2 = call.quant_mode == GROUP_QUANT_MODE_2
    workspace = _attention_workspace(
        call.metadata, blocks, _grouped_workspace_bytes_per_core(split_heads), consistent,
        call.ori_sparse_indices, call.cmp_sparse_indices,
        dense_ori or dense_cmp or call.cmp_mask_mode != 0, split_heads)
    inline_pa = False
    paged_ori = call.quant_mode == GROUP_QUANT_MODE_1 and call.layout_kv == "PA_BBND" and dense_ori
    if paged_ori and call.cmp_sparse_indices is not None and call.topk_value_mode == 1:
        inline_pa = (
            call.cmp_block_table.shape[1] <= _GROUP_INLINE_ADDR_PAGE_ENTRIES
            and cmp_gather_aligned != 0)
    offset_rows = min(rows, blocks) if consistent else rows

    def sparse_offsets(indices, table, mask):
        if indices is None:
            return None
        # A single owner can compact a whole candidate row before its first
        # CMP gather. Small decodes may instead take the cached FD route.
        capacity = _SHARED_CMP_CAPACITY if split_heads else _INLINE_CMP_CAPACITY
        local_cmp = (
            inline_pa and has_ori and not consistent and rows > 8
            and mask == 3 and indices.shape[-1] <= capacity)
        if mode2 or (mask != 0 and not local_cmp):
            # Reserve the final 32-byte block for the count. Keep DMA rows aligned.
            columns = (indices.shape[-1] + TILE_N - 1) // TILE_N * TILE_N
            return torch.empty((offset_rows, columns + 4), dtype=torch.int64, device=indices.device)
        scalar = call.layout_kv != "PA_BBND" or inline_pa or call.topk_value_mode == 2
        return _pa_offsets_workspace(indices, table, offset_rows, scalar, workspace)

    ori_offsets = sparse_offsets(call.ori_sparse_indices, call.ori_block_table, call.ori_mask_mode)
    cmp_offsets = sparse_offsets(call.cmp_sparse_indices, call.cmp_block_table, call.cmp_mask_mode)
    return workspace, inline_pa, ori_offsets, cmp_offsets


def _grouped_kv_views(call: _AttentionInputs, kv_batch_strides):
    has_ori, has_cmp = call.ori_kv is not None, call.cmp_kv is not None
    if call.layout_kv == "TND":
        if kv_batch_strides is None:
            # A four-axis byte view shares the gather ABI. Each pool retains
            # its own physical token prefix, including any batch padding.
            if has_ori:
                call.ori_kv = call.ori_kv.unsqueeze(1)
                call.ori_block_table = call.cu_seqlens_ori_kv
            if has_cmp:
                call.cmp_kv = call.cmp_kv.unsqueeze(1)
                call.cmp_block_table = call.cu_seqlens_cmp_kv
        else:
            batch = call.cu_seqlens_q.numel() - 1
            ori_row_bytes, cmp_row_bytes = _kv_row_bytes(call.quant_mode)
            if has_ori:
                call.ori_kv = call.ori_kv.view(batch, kv_batch_strides[0], N2, ori_row_bytes)
            if has_cmp:
                call.cmp_kv = call.cmp_kv.view(batch, kv_batch_strides[1], N2, cmp_row_bytes)
            call.layout_kv = "BSND"


def _grouped_mask_args(call: _AttentionInputs, bsnd_seq):
    placeholder = call.cu_seqlens_q[:-1]
    args = dict(
        win_left=call.ori_win_left,
        win_right=call.ori_win_right,
        cmp_ratio=QuantParams(
            cmp_ratio=call.cmp_ratio,
            ori_mask=call.ori_mask_mode,
            cmp_mask=call.cmp_mask_mode,
            topk_value_mode=call.topk_value_mode,
            bsnd_seq=bsnd_seq),
        has_ori_used=int(call.seqused_ori_kv is not None),
        has_cmp_used=int(call.seqused_cmp_kv is not None))
    if call.ori_kv is not None:
        args["ori_used"] = call.seqused_ori_kv if call.seqused_ori_kv is not None else placeholder
    if call.cmp_kv is not None:
        args["cmp_used"] = call.seqused_cmp_kv if call.seqused_cmp_kv is not None else placeholder
        args["cmp_residual"] = call.cmp_residual_kv if call.cmp_residual_kv is not None else placeholder
    return args, placeholder


def _grouped_schedule(call: _AttentionInputs, blocks, split_heads, consistent, inline_pa, aligned):
    q, ori_kv, cmp_kv = call.q, call.ori_kv, call.cmp_kv
    ori_win_left, ori_win_right = call.ori_win_left, call.ori_win_right
    layout_kv, quant_mode = call.layout_kv, call.quant_mode
    ori_gather_aligned, cmp_gather_aligned = aligned
    n1 = q.shape[-2]
    has_ori, has_cmp = ori_kv is not None, cmp_kv is not None
    dense_ori = has_ori and call.ori_sparse_indices is None
    dense_cmp = has_cmp and call.cmp_sparse_indices is None
    row_blocks = blocks // 2 if split_heads else blocks
    batches = call.cu_seqlens_q.numel() - 1
    mode1_pa = quant_mode == GROUP_QUANT_MODE_1 and layout_kv == "PA_BBND"
    paged_pair = mode1_pa and dense_ori and has_cmp
    paged_hca = paged_pair and dense_cmp and not consistent
    bounded_window = ori_win_left >= 0 and ori_win_right >= 0
    window_size = ori_win_left + ori_win_right + 1
    dense_ori_page_bits = 0
    aligned_hca = paged_hca and ori_gather_aligned != 0 and cmp_gather_aligned != 0
    small_cmp_pages = aligned_hca and cmp_kv.shape[1] == _DENSE_SMALL_PAGE_TOKENS
    if small_cmp_pages and all(
        (pool.shape[0] - 1) * pool.stride(0) + pool.shape[1] * pool.shape[3] <= _INLINE_OFFSET_SPAN
        for pool in (ori_kv, cmp_kv)
    ):
        if ori_kv.shape[1] == _DENSE_SMALL_PAGE_TOKENS:
            dense_ori_page_bits = 1
        elif ori_kv.shape[1] == 1 << _DENSE_PREFILL_ORI_PAGE_BITS:
            small_cmp = call.cmp_block_table.shape[1] * cmp_kv.shape[1] <= _TILE_ROWS
            single_tile_window = bounded_window and window_size <= TILE_N
            prefill = split_heads or q.shape[0] >= batches * _KV_L2_PREFILL_MIN_QUERIES
            if small_cmp and single_tile_window and prefill:
                dense_ori_page_bits = _DENSE_PREFILL_ORI_PAGE_BITS
    runtime_csa_fd = mode1_pa and dense_ori and call.cmp_sparse_indices is not None
    cached_fd_tiles = 0
    cache_candidate = paged_pair and not consistent and bounded_window
    if cache_candidate and 0 < q.shape[0] <= 8:
        owners = row_blocks // q.shape[0]
        ori_capacity = min(ori_kv.shape[1] * call.ori_block_table.shape[1], window_size)
        cmp_capacity = cmp_kv.shape[1] * call.cmp_block_table.shape[1]
        if call.cmp_sparse_indices is not None:
            cmp_capacity = min(cmp_capacity, call.cmp_sparse_indices.shape[-1])
        max_tiles = (ori_capacity + TILE_N - 1) // TILE_N + (cmp_capacity + TILE_N - 1) // TILE_N
        if owners >= 2:
            if 1 < max_tiles <= owners:
                cached_fd_tiles = 1
            elif not split_heads and dense_cmp and max_tiles == owners + 1:
                cached_fd_tiles = _DEFER_LAST_FD_TILE
    whole_decode = (
        paged_hca
        and not cached_fd_tiles
        and _whole_decode_geometry(
            q.shape[0],
            batches,
            blocks,
            split_heads,
            dense_ori_page_bits,
            call.cmp_block_table.shape[1] * cmp_kv.shape[1],
            ori_win_left,
            ori_win_right))
    # For short, causal decode the cost of reducing partial rows exceeds
    # the benefit of spreading a row over more than one pair of blocks.
    sliding_window = call.ori_mask_mode == 4 and bounded_window and window_size == TILE_N
    if paged_hca and split_heads and sliding_window:
        small_pages = ori_kv.shape[1] == cmp_kv.shape[1] == (1 << _DENSE_DECODE_PAGE_BITS)
        short_decode = q.shape[0] <= min(16 * batches, row_blocks * _WHOLE_ROW_QUERIES_PER_CORE)
        capacity = cmp_kv.shape[1] * call.cmp_block_table.shape[1]
        # Keep FD for very small batches when the CMP side spans many tiles.
        fits = capacity <= (_TILE_ROWS if q.shape[0] < row_blocks else 8 * TILE_N)
        if small_pages and short_decode and fits:
            cached_fd_tiles = 0
            whole_decode = True
            if q.shape[0] >= row_blocks and capacity <= _TILE_ROWS:
                dense_ori_page_bits = _DENSE_DECODE_PAGE_BITS
    if n1 > N1 and not split_heads:
        cached_fd_tiles, whole_decode = 0, False
    variant = _Variant(
        quant_mode=quant_mode,
        has_cmp=has_cmp,
        has_lse=call.return_softmax_lse,
        layout_kv=layout_kv,
        consistent=consistent,
        inline_pa=inline_pa,
        has_ori=has_ori,
        head_bucket=MAX_Q_HEADS if split_heads else (N1 if n1 <= N1 else _SERIAL_HEAD_BUCKET),
        ori_sparse=not dense_ori,
        cmp_sparse=not dense_cmp,
        cached_fd_tiles=0 if runtime_csa_fd else cached_fd_tiles,
        whole_decode=whole_decode)
    compiled = _compile_grouped_variant(variant)
    # Two alternating KV slots can first reuse a window on the third query.
    # TND pools are validated as contiguous and use physical token prefixes.
    dense_swa = quant_mode == GROUP_QUANT_MODE_1 and dense_ori and not has_cmp
    use_swa_window = (
        dense_swa and not consistent and sliding_window
        and q.shape[0] >= 3 * batches
        and (
            layout_kv == "TND"
            or (
                layout_kv == "PA_BBND"
                and ori_kv.shape[1] > 1
                and (ori_kv.shape[1] & (ori_kv.shape[1] - 1)) == 0)))
    ordinary_hca = paged_hca and split_heads and dense_ori_page_bits == 0
    use_hca_prefetch = (
        ordinary_hca and not cached_fd_tiles and not whole_decode
        and batches < q.shape[0] <= 8 * batches
        and cmp_kv.shape[1] * call.cmp_block_table.shape[1] > TILE_N)
    schedule = (
        dense_ori_page_bits,
        cached_fd_tiles if runtime_csa_fd else int(use_swa_window or use_hca_prefetch))

    # A short multi-batch window has a single ORI tile per query. Leave the
    # single-batch growing prefix and long prefill on their existing paths.
    balanced = row_blocks <= q.shape[0] <= row_blocks * _WHOLE_ROW_QUERIES_PER_CORE
    if split_heads and balanced and layout_kv == "PA_BBND":
        if use_swa_window and batches > 1:
            return compiled, (dense_ori_page_bits, _WHOLE_ROW_GRID)

    # Local causal compaction already assigns the complete row to one pair.
    # Omit FD bookkeeping while keeping the sparse empty-row checks.
    if runtime_csa_fd and split_heads and inline_pa:
        local_row = call.cmp_mask_mode == 3 and call.cmp_sparse_indices.shape[-1] <= _SHARED_CMP_CAPACITY
        eligible = call.ori_mask_mode == 4 and bounded_window and not consistent
        compact = local_row and q.shape[0] > 8
        if eligible and balanced and compact:
            schedule = (dense_ori_page_bits, _WHOLE_ROW_GRID)
    return compiled, schedule


def _grouped_attention_out(call: _AttentionInputs, out, lse, scale, kv_batch_strides):
    """Run MQSMLA with zero-copy query views and direct KV layout addressing."""
    # OpKit discovers this source outside the Torch package.
    from ..arch35.mixed_quant_sparse_flash_mla import _batch_consistency_enabled

    n1 = call.q.shape[-2]
    dense_ori = call.ori_sparse_indices is None
    dense_cmp = call.cmp_kv is not None and call.cmp_sparse_indices is None
    if call.quant_mode == GROUP_QUANT_MODE_2:
        # HCA consumes dense ORI and CMP even when an ORI index tensor is supplied.
        # Keep the caller's metadata and validate all inputs before selecting HCA.
        if dense_cmp:
            call.ori_sparse_indices = None
            dense_ori = True
        if dense_ori:
            call.ori_topk_length = None
        if dense_cmp:
            call.cmp_topk_length = None
    ori_gather_aligned = _pa_gather_aligned(call.ori_kv)
    cmp_gather_aligned = _pa_gather_aligned(call.cmp_kv)
    # BSND storage is already in flattened query order. Views do not copy Q/O,
    # indices or LSE. Mask padding on device, using the same rule as metadata.
    seq = 0
    if call.layout_q == "BSND":
        batch, seq = call.q.shape[:2]
        # Only the B+1 shape is needed for shared TND bindings. BSND batch
        # boundaries come from seq, so the kernel never reads this Q view.
        offset = call.q.storage_offset() % 2
        call.cu_seqlens_q = call.q.view(-1)[offset : offset + 2 * (batch + 1)].view(torch.int32)
        if call.ori_topk_length is not None:
            call.ori_topk_length = call.ori_topk_length.view(batch * seq, N2)
        if call.cmp_topk_length is not None:
            call.cmp_topk_length = call.cmp_topk_length.view(batch * seq, N2)
        call.q, out = call.q.view(batch * seq, n1, D), out.view(batch * seq, n1, D)
        if call.ori_sparse_indices is not None:
            call.ori_sparse_indices = call.ori_sparse_indices.view(batch * seq, N2, -1)
        if call.cmp_sparse_indices is not None:
            call.cmp_sparse_indices = call.cmp_sparse_indices.view(batch * seq, N2, -1)
        if call.return_softmax_lse:
            lse = lse.view(N2, batch * seq, n1)
    call.ori_topk_length = _grouped_topk_length(call.ori_sparse_indices, call.ori_topk_length)
    call.cmp_topk_length = _grouped_topk_length(call.cmp_sparse_indices, call.cmp_topk_length)
    consistent = _batch_consistency_enabled()
    blocks = _get_cube_core_num(call.metadata.device)
    # Match the metadata grid, including the idle last block for odd counts.
    split_heads = n1 > N1 and blocks >= 2
    row_blocks = blocks // 2 if split_heads else blocks
    workspace, inline_pa, ori_offsets, cmp_offsets = _grouped_workspace(
        call, blocks, split_heads, consistent, dense_ori, dense_cmp, cmp_gather_aligned)
    _grouped_kv_views(call, kv_batch_strides)
    aligned = ori_gather_aligned, cmp_gather_aligned
    compiled, schedule = _grouped_schedule(call, blocks, split_heads, consistent, inline_pa, aligned)
    mask_args, placeholder = _grouped_mask_args(call, seq)
    args = _attention_launch_args(
        call, out, lse, workspace, scale, placeholder, (ori_offsets, cmp_offsets), aligned)
    page_bits, runtime_schedule = schedule
    args.update(mask_args, dense_ori_page_bits=page_bits, runtime_schedule=runtime_schedule)
    for wave_start in range(0, call.q.shape[0], row_blocks if consistent else call.q.shape[0]):
        compiled(**args, wave_start=wave_start)


def _pa_gather_aligned(pool):
    return int(
        pool is not None
        and pool.data_ptr() % _GATHER_ALIGNMENT == 0
        and pool.stride(0) % _GATHER_ALIGNMENT == 0)


def _pa_offsets_workspace(indices, block_table, rows, inline_pa=False, workspace=None):
    if indices is None:
        return None
    if inline_pa or block_table.shape[1] > _ADDR_PAGE_ENTRIES:
        # A one-column descriptor selects inline/scalar address generation.
        if workspace is not None:
            return workspace.view(-1)[:8].view(torch.int64).view(1, 1)
        return torch.empty((1, 1), dtype=torch.int64, device=indices.device)
    columns = (indices.shape[-1] + TILE_N - 1) // TILE_N * TILE_N
    return torch.empty((rows, columns), dtype=torch.int64, device=indices.device)


def _grouped_variant_calls():
    # SWA, ORI_SPARSE, HCA, CSA, ORI_CMP_SPARSE, respectively.
    pools = (
        (False, False, False),
        (False, True, False),
        (True, False, False),
        (True, False, True),
        (True, True, True))
    schedules = (
        (GROUP_QUANT_MODE_1, "PA_BBND", False),
        (GROUP_QUANT_MODE_1, "BSND", False),
        (GROUP_QUANT_MODE_1, "TND", False),
        (GROUP_QUANT_MODE_1, "PA_BBND", True),
        (GROUP_QUANT_MODE_2, "PA_BBND", False))
    for (has_cmp, ori_sparse, cmp_sparse), bucket, lse, (mode, layout, inline_pa), consistent in product(
        pools, _HEAD_BUCKETS, (False, True), schedules, (False, True)):
        is_csa = has_cmp and not ori_sparse and cmp_sparse
        if inline_pa and not is_csa:
            continue
        yield (
            mode, has_cmp, lse, layout, consistent, inline_pa, True, "TND",
            bucket, ori_sparse, not has_cmp or cmp_sparse)
    # HCA specializes on FD depth and whole-row scheduling.
    fd_schedules = ((0, True), (1, False), (_DEFER_LAST_FD_TILE, False))
    for bucket, lse, (cached_tiles, whole_decode) in product((N1, MAX_Q_HEADS), (False, True), fd_schedules):
        if cached_tiles == _DEFER_LAST_FD_TILE and bucket != N1:
            continue
        yield (
            GROUP_QUANT_MODE_1, True, lse, "PA_BBND", False, False, True, "TND",
            bucket, False, False, cached_tiles, whole_decode)


@jit
def _query_start(cu_q, seq, batch):
    if const_expr(cu_q is None):
        return dtypes.int64(batch) * seq
    if const_expr(len(cu_q.shape) == 1):
        return _i64(cu_q, batch)
    start = dtypes.int64(0)
    if seq > 0:
        start = dtypes.int64(batch) * seq
    else:
        start = _i64(cu_q, 0, batch)
    return start


def _tnd_pool_view(pool, batch, layout_kv):
    if layout_kv == "TND_FIXED":
        return pool.view(batch, pool.shape[0] // batch, N2, pool.shape[2])
    return pool.view(pool.shape[0], 1, N2, pool.shape[2])


@host
def _run_mqsmla(
    q_gm: Tensor,
    ori_kv_gm: Tensor,
    ori_idx_gm: Tensor,
    ori_bt_gm: Tensor,
    ori_len_gm: Tensor,
    out_gm: Tensor,
    sinks_gm: Tensor,
    cu_seqlens_q: Tensor,
    metadata_gm: Tensor,
    workspace_gm: Tensor,
    *,
    cmp_kv_gm: Tensor = None,
    cmp_idx_gm: Tensor = None,
    cmp_bt_gm: Tensor = None,
    cmp_len_gm: Tensor = None,
    lse_gm: Tensor = None,
    softmax_scale: dtypes.float32 = 1.0,
    seqused_q: Tensor = None,
    has_seqused_q: dtypes.int32 = 0,
    ori_offsets: Tensor = None,
    cmp_offsets: Tensor = None,
    ori_gather_aligned: dtypes.int32 = 0,
    cmp_gather_aligned: dtypes.int32 = 0,
    layout_kv: Constexpr[str] = "PA_BBND",
    consistent: Constexpr[bool] = False,
    inline_pa: Constexpr[bool] = False):
    """Adapt dynamic tensor views and launch the device kernel from a JIT entry."""
    # Flatten only the DSL descriptors. BSND has a uniform physical query stride.
    heads = q_gm.shape[-2]
    seq = dtypes.int64(0)
    if const_expr(cu_seqlens_q is None):
        batch = q_gm.shape[0]
        seq = dtypes.int64(q_gm.shape[1])
        rows = batch * seq
    else:
        batch = cu_seqlens_q.shape[0] - 1
        rows = q_gm.shape[0]
    ori_pool = ori_kv_gm
    cmp_pool = cmp_kv_gm
    if const_expr(layout_kv in ("TND", "TND_FIXED")):
        if const_expr(ori_kv_gm is not None):
            ori_pool = _tnd_pool_view(ori_kv_gm, batch, layout_kv)
        if const_expr(cmp_kv_gm is not None):
            cmp_pool = _tnd_pool_view(cmp_kv_gm, batch, layout_kv)
    op = MqsmlaKernel(
        schedule=_KernelSchedule(),
        has_cmp=(cmp_kv_gm is not None),
        has_ori=(ori_kv_gm is not None),
        layout_kv=layout_kv,
        consistent=consistent,
        inline_pa=inline_pa)
    # Each core has two FD staging slots; workspace capacity determines the dynamic launch grid.
    blocks = workspace_gm.shape[0] // WS_BYTES_PER_CORE
    if const_expr(consistent or (ori_kv_gm is None and cmp_kv_gm is None)):
        blocks = workspace_gm.shape[0]
    views = _query_kernel_views(q_gm, out_gm, sinks_gm, lse_gm, rows, heads)
    args = _kernel_launch_args(
        views, rows,
        (ori_pool, ori_idx_gm, ori_len_gm, ori_bt_gm, ori_offsets, ori_gather_aligned),
        (cmp_pool, cmp_idx_gm, cmp_len_gm, cmp_bt_gm, cmp_offsets, cmp_gather_aligned),
        cu_seqlens_q, metadata_gm, workspace_gm, softmax_scale, seqused_q, has_seqused_q)
    args.update(
        profile_inputs=_profile_tensors(
            q_gm, ori_kv_gm, cmp_kv_gm, ori_idx_gm, cmp_idx_gm, ori_bt_gm, cmp_bt_gm,
            cu_seqlens_q, seqused_q, ori_len_gm, cmp_len_gm, sinks_gm, metadata_gm),
        profile_outputs=_profile_tensors(out_gm, lse_gm))
    op[blocks](**args, seq=seq, query_rows=rows)


@cache
def _compile_ascend960_variant(
    has_cmp, has_lse, layout_kv="PA_BBND", consistent=False, inline_pa=False,
    has_ori=True, layout_q="TND", has_sinks=True):
    """Reuse a compiled packed provider for each static configuration."""
    return _compile_mqsmla_variant(
        MIXED_QUANT_MODE, has_cmp, has_lse, layout_kv, consistent, inline_pa, has_ori, layout_q,
        has_sinks=has_sinks)


def _build_packed_variant(has_cmp, has_lse, layout_kv, consistent, inline_pa, has_ori, layout_q, has_sinks):
    """Build a dynamic signature for the supplied KV pools and address layout."""
    heads = Dim("N1", min=1, max=N1 if has_ori or has_cmp else 2 * N1)
    if layout_q == "BSND":
        batch, seq = Dim("B", min=1), Dim("S", min=1)
        query_axes = (batch, seq)
        lse_axes = (batch, N2, seq, heads)
        query_boundaries = batch + 1
    else:
        rows = Dim("T1", min=1)
        query_axes = (rows,)
        lse_axes = (N2, rows, heads)
        query_boundaries = Dim("Q_BOUNDARIES", min=2)
        batch = query_boundaries - 1
    specs = _attention_tensor_specs(
        _QuerySpec(
            query_axes, heads, lse_axes if has_lse else None, batch, query_boundaries, Dim("SEQUSED_SIZE", min=1)),
        layout_kv, consistent, WS_BYTES_PER_CORE,
        (KV_ROW_BYTES_ORI, has_ori, has_ori),
        (KV_ROW_BYTES_CMP, has_cmp, has_cmp),
        False, has_sinks=has_sinks)
    if not has_ori and not has_cmp:
        specs["workspace_gm"] = TensorSpec((Dim("CORES", min=1),), dtypes.uint8)
    return cannbotdsl.compile(
        _run_mqsmla, **specs, layout_kv=layout_kv, consistent=consistent, inline_pa=inline_pa)


@aot.compile_cache
def _compile_mqsmla_variant(
    quant_mode, has_cmp, has_lse, layout_kv, consistent, inline_pa, has_ori,
    layout_q, *, head_bucket=N1, ori_sparse=True, cmp_sparse=True, cached_fd_tiles=0,
    whole_decode=False, has_sinks=True):
    """Submit one Provider so AOT can batch the tiling keys across workers."""
    if quant_mode == MIXED_QUANT_MODE:
        return _build_packed_variant(
            has_cmp, has_lse, layout_kv, consistent, inline_pa, has_ori, layout_q, has_sinks)
    variant = _Variant(
        quant_mode, has_cmp, has_lse, layout_kv, consistent, inline_pa, has_ori, layout_q,
        head_bucket, ori_sparse, cmp_sparse, cached_fd_tiles, whole_decode)
    return _build_grouped_variant(variant)


def _mixed_quant_sparse_flash_mla_out(call: _AttentionInputs, out, lse, kv_batch_strides=None):
    """Run MQSMLA with zero-copy query views and direct KV layout addressing."""
    # OpKit discovers this source outside the Torch package.
    from ..arch35.mixed_quant_sparse_flash_mla import _batch_consistency_enabled

    from .mixed_quant_sparse_flash_mla_checks import (
        MixedQuantRawInputs,
        mixed_quant_sparse_flash_mla_checker)

    raw = MixedQuantRawInputs(**vars(call), attention_out=out, softmax_lse=lse, kv_batch_strides=kv_batch_strides)
    scale = mixed_quant_sparse_flash_mla_checker.process(raw)
    call.layout_q, call.layout_kv = raw.layout_q, raw.layout_kv
    if not call.q.numel():
        return
    has_ori = call.ori_kv is not None and call.ori_kv.numel() > 0
    has_cmp = call.cmp_kv is not None and call.cmp_kv.numel() > 0
    if not has_ori and call.ori_kv is not None:
        if has_cmp and call.quant_mode != 4:
            raise ValueError("CMP-only attention requires quant_mode 4")
        call.ori_kv = call.ori_sparse_indices = call.ori_topk_length = None
        call.ori_block_table = call.cu_seqlens_ori_kv = call.seqused_ori_kv = None
    if not has_cmp and call.cmp_kv is not None:
        call.cmp_kv = call.cmp_sparse_indices = call.cmp_topk_length = None
        call.cmp_block_table = call.cu_seqlens_cmp_kv = call.seqused_cmp_kv = None
        call.cmp_residual_kv = None
        call.cmp_ratio, call.cmp_mask_mode = 1, 0
    if has_ori and call.quant_mode in (GROUP_QUANT_MODE_1, GROUP_QUANT_MODE_2):
        _grouped_attention_out(call, out, lse, scale, kv_batch_strides)
        return

    call.sinks = raw.sinks
    ori_gather_aligned = _pa_gather_aligned(call.ori_kv)
    cmp_gather_aligned = _pa_gather_aligned(call.cmp_kv)
    rows = call.q.shape[0] * call.q.shape[1] if call.layout_q == "BSND" else call.q.shape[0]
    consistent = _batch_consistency_enabled()
    blocks = _get_cube_core_num(call.metadata.device)
    if has_ori or has_cmp:
        workspace = _attention_workspace(
            call.metadata, blocks, WS_BYTES_PER_CORE, consistent, call.ori_sparse_indices, call.cmp_sparse_indices)
    else:
        # Only the grid size is needed when every physical Q row is empty.
        workspace = construct_workspace(call.metadata, 1, min(blocks, rows))
    ori_offsets = cmp_offsets = None
    # The hardware gather accepts signed 32-bit offsets for the short PA path.
    inline_pa = (
        not consistent
        and call.layout_kv == "PA_BBND"
        and rows >= 256
        and all(
            pool.shape[1] == _SHORT_PA_PAGE_TOKENS
            and table.shape[1] <= _INLINE_ADDR_PAGE_ENTRIES
            and (pool.shape[0] - 1) * pool.stride(0) + pool.shape[1] * pool.shape[3]
            <= _INLINE_OFFSET_SPAN
            for pool, table in ((call.ori_kv, call.ori_block_table), (call.cmp_kv, call.cmp_block_table))
            if pool is not None))
    if call.layout_kv == "PA_BBND":
        offset_rows = min(rows, blocks) if consistent else rows
        ori_offsets = _pa_offsets_workspace(call.ori_sparse_indices, call.ori_block_table, offset_rows, inline_pa)
        cmp_offsets = _pa_offsets_workspace(call.cmp_sparse_indices, call.cmp_block_table, offset_rows, inline_pa)
    elif call.layout_kv == "TND":
        if raw.kv_batch_strides is None:
            call.ori_block_table = call.cu_seqlens_ori_kv
            call.cmp_block_table = call.cu_seqlens_cmp_kv
        else:
            call.layout_kv = "TND_FIXED"
    compiled = _compile_ascend960_variant(
        has_cmp,
        call.return_softmax_lse,
        call.layout_kv,
        consistent,
        inline_pa,
        has_ori,
        call.layout_q,
        has_sinks=call.sinks is not None)
    args = _attention_launch_args(
        call, out, lse, workspace, scale, call.metadata,
        (ori_offsets, cmp_offsets), (ori_gather_aligned, cmp_gather_aligned))
    compiled(**args)


def _packed_variant_calls():
    layouts = (
        ("BSND", "PA_BBND"),
        ("BSND", "BSND"),
        ("TND", "PA_BBND"),
        ("TND", "TND"),
        ("TND", "TND_FIXED"))
    pools = ((True, True), (True, False), (False, True), (False, False))
    schedules = ((False, False), (True, False), (False, True))
    for (layout_q, layout_kv), has_lse, (has_ori, has_cmp), (consistent, inline_pa) in product(
        layouts, (True, False), pools, schedules):
        if inline_pa and layout_kv != "PA_BBND":
            continue
        yield (
            MIXED_QUANT_MODE, has_cmp, has_lse, layout_kv, consistent, inline_pa, has_ori, layout_q)


def mixed_quant_sparse_flash_mla(q, quant_mode, *args, **kwargs):
    """Run Ascend960DT grouped FP8 or packed FP8/FP4 sparse attention."""
    from .mixed_quant_sparse_flash_mla_checks import (
        check_query_from_wrapper,
        normalize_layouts,
        softmax_lse_shape)

    call = _AttentionInputs(q, quant_mode, *args, **kwargs)
    if quant_mode in (GROUP_QUANT_MODE_1, GROUP_QUANT_MODE_2):
        call.ori_mask_mode = call.ori_mask_mode or 0
        call.cmp_mask_mode = call.cmp_mask_mode or 0
        call.ori_win_left = -1 if call.ori_win_left is None else call.ori_win_left
        call.ori_win_right = -1 if call.ori_win_right is None else call.ori_win_right
        call.ori_kv = _normalize_grouped_kv_view(call.ori_kv)
        call.cmp_kv = _normalize_grouped_kv_view(call.cmp_kv)
    call.layout_q, call.layout_kv = normalize_layouts(call.layout_q, call.layout_kv)
    check_query_from_wrapper(q, call.layout_q)
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    lse_shape = softmax_lse_shape(q, call.layout_q) if call.return_softmax_lse else (0,)
    lse = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
    _mixed_quant_sparse_flash_mla_out(call, out, lse)
    return out, lse


# Expose all public defaults to callers that discover op inputs via inspect.signature.
mixed_quant_sparse_flash_mla.__signature__ = signature(_AttentionInputs).replace(return_annotation=Signature.empty)


@aot.export("mixed_quant_sparse_flash_mla_ascend960_dsl")
def export_mqsmla():
    """Compile the supported configurations for AOT publication."""
    for args in chain(_packed_variant_calls(), _grouped_variant_calls()):
        variant = _Variant(*args)
        if variant.quant_mode == MIXED_QUANT_MODE:
            for has_sinks in (True, False):
                _compile_mqsmla_variant(**variant._asdict(), has_sinks=has_sinks)
        else:
            _compile_mqsmla_variant(**variant._asdict())
