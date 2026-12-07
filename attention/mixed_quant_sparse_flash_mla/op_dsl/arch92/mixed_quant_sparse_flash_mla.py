# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ascend960DT MQSMLA, with one AIC and one AIV per task.

The Cube tile retains 64 query heads and 128 KV tokens. One AIV computes online
softmax and updates the output for all valid head rows of the tile. The Vector cores
precompute PA byte offsets before gathering and dequantizing KV in 64-token, 256-feature
UB chunks into a three-slot L1 ring. QK and
PV each hand off one FP32 UB slot, while BF16 probabilities return in L1.
The sole V2 FP32 accumulation buffer stays live until row normalization;
the BF16 output aliases the consumed PV slot. FlashDecode reuses UB after
the global barrier.
"""

from itertools import product
from types import SimpleNamespace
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
    make_layout,
)
from cannbotdsl.tensor import tile_slice
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.sync import global_sync_all, onchip_rewind
from cannbotdsl.ops import reg as rr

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

FD_CORE_ENABLE_INDEX = 0
FD_BN2_IDX_INDEX = 1
FD_M_IDX_INDEX = 2
FD_WORKSPACE_IDX_INDEX = 3
FD_WORKSPACE_NUM_INDEX = 4
FD_M_START_INDEX = 5
FD_M_NUM_INDEX = 6

# Compile-time shape contract.
D = 512  # Logical head dimension: nope[448] followed by rope[64].
N1 = 64  # Maximum Q heads; also the fixed FD workspace slot stride.
N2 = 1  # KV heads; Q supports every head count in 1..64.
TILE_N = 128  # KV tokens per S2 task.

# Per-token physical layout: nope[448], rope[64], then inline BF16 scales.
# FP8 E4M3 uses one scale per 32 values: 512 data bytes + 32 scale bytes.
# FP4 E2M1 uses one scale per 16 values: 256 packed bytes + 64 scale bytes.
# The even FP4 value occupies the low nibble; inputs use uint8 byte views.
KV_ROW_BYTES_ORI = 544
KV_ROW_BYTES_CMP = 320
ROW_BF16_ORI = KV_ROW_BYTES_ORI // 2  # ORI row width in BF16 elements.
SCALE_BF16_OFF_ORI = 256  # ORI scale offset in BF16 elements.
SCALE_BF16_OFF_CMP = 128  # CMP scale offset in BF16 elements.

# FD workspace: normalized O slots followed by per-slot max/sum.
# Each core stages at most two partial rows: a leading continuation and a trailing split.
_CONSISTENCY_TARGET_PARTS = 32
FD_SLOTS_PER_CORE = 2
FD_O_ELEMS = N1 * D  # FP32 output elements per slot.
FD_MS_ELEMS = 2 * N1  # FP32 max[64] and sum[64] per slot.
FD_SLOT_ELEMS = FD_O_ELEMS + FD_MS_ELEMS  # 32896 fp32 = 131584 B
FD_BYTES_PER_CORE = FD_SLOTS_PER_CORE * FD_SLOT_ELEMS * 4  # 263168
WS_BYTES_PER_CORE = FD_BYTES_PER_CORE  # 263168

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
_V0_INPUT_DEPTH = 2  # Refill each half after V0 consumes the previous tile.
_KV_L2_PREFILL_MIN_QUERIES = 128
_GATHER_ALIGNMENT = 32
_ADDR_LANES = 64
_ADDR_ROW_CAPACITY = 512
_ADDR_PAGE_ENTRIES = 8192
_INLINE_ADDR_PAGE_ENTRIES = 128
_INLINE_ADDR_COLUMNS = 4 * TILE_N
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
    mem_copy(
        from_tensor(dst, layout=make_layout((1, width))),
        flat[first : first + width,].view(1, width),
    )


@jit
def _query_start(cu_q, seq, batch):
    if const_expr(cu_q is None):
        return dtypes.int64(batch) * seq
    return _i64(cu_q, batch)


@jit
def _query_batch(cu_q, seq, row):
    if const_expr(cu_q is None):
        return row // seq
    lo, hi = 0, cu_q.shape[0] - 1
    while lo < hi:
        mid = (lo + hi) // 2
        take = _i64(cu_q, mid + 1) <= row
        lo = mid + 1 if take else lo
        hi = hi if take else mid
    return lo


def _pa_page_lanes(indices, columns, reciprocal, page_size, mask):
    lanes = rr.varange(0, dtypes.int32)
    lanes = rr.vmins(lanes, dtypes.int32(columns - 1), mask=mask)
    index = rr.vgather(indices, rr.vreinterpret(lanes, dtypes.uint32), mask=mask)
    # With floor((2**32 - 1) / page_size), mulhi gives the quotient or one less.
    _, estimate = rr.vmull(
        rr.vreinterpret(index, dtypes.uint32),
        rr.vdups(reciprocal, dtypes.uint32),
        dtypes.uint32,
        mask=mask,
    )
    page = rr.vreinterpret(estimate, dtypes.int32)
    remainder = rr.vsub(index, rr.vmuls(page, page_size, mask=mask), mask=mask)
    page = rr.vselect(
        rr.vadds(page, 1, mask=mask),
        page,
        cond_mask=rr.vges(remainder, page_size, mask=mask),
    )
    return index, page


@jit
def _emit_pa_offsets(
    pages,
    indices,
    offsets,
    columns,
    reciprocal,
    page_size,
    page_stride,
    row_bytes,
    wide,
):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        index, page = _pa_page_lanes(indices, columns, reciprocal, page_size, mask)
        resolved = rr.vgather(pages, rr.vreinterpret(page, dtypes.uint32), mask=mask)
        slot = rr.vsub(index, rr.vmuls(page, page_size, mask=mask), mask=mask)
        slot_bytes = rr.vreinterpret(
            rr.vmuls(slot, row_bytes, mask=mask), dtypes.uint32
        )
        physical_page = rr.vreinterpret(resolved, dtypes.uint32)
        stride_low = rr.vdups(
            dtypes.uint32(page_stride & _BYTE_OFFSET_LOW_MASK), dtypes.uint32
        )
        if const_expr(wide):
            stride_high = rr.vdups(dtypes.uint32(page_stride >> 32), dtypes.uint32)
            low, high = rr.vmull(physical_page, stride_low, dtypes.uint32, mask=mask)
            carry, low = rr.vaddco(low, slot_bytes, mask=mask)
            _, high = rr.vaddc(
                high, rr.vmul(physical_page, stride_high, mask=mask), carry, mask=mask
            )
        else:
            low = rr.vadd(
                rr.vmul(physical_page, stride_low, mask=mask), slot_bytes, mask=mask
            )
            high = rr.vdups(0, dtypes.uint32)
        lower, upper = rr.vinterleave(low, high)
        rr.vstore(offsets, 0, lower, mask)
        rr.vstore(offsets, _ADDR_LANES, upper, mask)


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
    wide,
):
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
            True,
        )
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
            False,
        )


def _short_pa_bytes(pages, sparse, page_stride, row_bytes, mask):
    index = rr.vreinterpret(sparse, dtypes.uint32)
    page = rr.vshr(index, 7, mask=mask)
    physical = rr.vreinterpret(rr.vgather(pages, page, mask=mask), dtypes.uint32)
    slot = rr.vbitwise_and(index, rr.vdups(127, dtypes.uint32), mask=mask)
    return rr.vadd(
        rr.vmuls(physical, dtypes.uint32(page_stride), mask=mask),
        rr.vmuls(slot, dtypes.uint32(row_bytes), mask=mask),
        mask=mask,
    )


@jit
def _emit_short_pa_row(
    pages, indices, offsets, length, padded, page_stride, row_bytes, wide=True
):
    full_cols = dtypes.int32(length // _ADDR_LANES * _ADDR_LANES)
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        lanes = rr.varange(0, dtypes.uint32)
        if const_expr(wide):
            for col in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(padded),
                dtypes.int32(_ADDR_LANES),
                unroll=1,
            ):
                src = rr.vmins(
                    rr.vadds(lanes, col, mask=mask),
                    dtypes.uint32(length - 1),
                    mask=mask,
                )
                sparse = rr.vgather(indices, src, mask=mask)
                byte = _short_pa_bytes(pages, sparse, page_stride, row_bytes, mask)
                lower, upper = rr.vinterleave(byte, rr.vdups(0, dtypes.uint32))
                rr.vstore(offsets, 2 * col, lower, mask)
                rr.vstore(offsets, 2 * col + _ADDR_LANES, upper, mask)
        else:
            for col in cannbotdsl.range(
                dtypes.int32(0), full_cols, dtypes.int32(_ADDR_LANES), unroll=1
            ):
                byte = _short_pa_bytes(
                    pages, rr.vload(indices, col), page_stride, row_bytes, mask
                )
                rr.vstore(offsets, col, byte, mask)
            for col in cannbotdsl.range(
                full_cols, dtypes.int32(padded), dtypes.int32(_ADDR_LANES), unroll=1
            ):
                src = rr.vmins(
                    rr.vadds(lanes, col, mask=mask),
                    dtypes.uint32(length - 1),
                    mask=mask,
                )
                sparse = rr.vgather(indices, src, mask=mask)
                byte = _short_pa_bytes(pages, sparse, page_stride, row_bytes, mask)
                rr.vstore(offsets, col, byte, mask)


@jit
def _precompute_pa_pool(
    pool,
    table,
    indices,
    lengths,
    out,
    cu_q,
    seq,
    seqused_q,
    has_seqused_q,
    pages,
    index_ub,
    offset_ub,
    start,
    end,
    first_row,
):
    table_width = table.shape[1]
    page_stride = dtypes.int64(pool.stride[0])
    row_bytes = pool.shape[3]
    page_size = dtypes.int32(pool.shape[1])
    reciprocal = dtypes.uint32(dtypes.int64(_BYTE_OFFSET_LOW_MASK) // pool.shape[1])
    span = (dtypes.int64(pool.shape[0]) - 1) * page_stride + pool.shape[1] * row_bytes
    offset_words = from_tensor(
        offset_ub, layout=make_layout((2 * _ADDR_ROW_CAPACITY,)), dtype=dtypes.uint32
    )
    if start < end:
        batch = _query_batch(cu_q, seq, start)
        while start < end:
            batch_end = _query_start(cu_q, seq, batch + 1)
            active_end = min(end, batch_end)
            if has_seqused_q != 0:
                active_end = min(
                    active_end, _query_start(cu_q, seq, batch) + _i64(seqused_q, batch)
                )
            if start < active_end:
                _copy_kv_address_input(pages, table, batch * table_width, table_width)
                for row in range(start, active_end):
                    length = min(indices.shape[1], _i64(lengths, row))
                    if length > 0:
                        output_row = row - first_row
                        padded = (length + TILE_N - 1) // TILE_N * TILE_N
                        if (
                            page_size == 128
                            and span <= (1 << 32)
                            and padded <= _ADDR_ROW_CAPACITY
                        ):
                            # One index DMA, VF and offset write per short sparse row.
                            _copy_kv_address_input(
                                index_ub, indices, row * indices.shape[1], length
                            )
                            _emit_short_pa_row(
                                pages,
                                index_ub,
                                offset_words,
                                length,
                                padded,
                                page_stride,
                                row_bytes,
                            )
                            mem_copy(
                                out[output_row : output_row + 1, 0:padded],
                                offset_ub.view(1, _ADDR_ROW_CAPACITY)[None, 0:padded],
                            )
                        else:
                            for col in range(0, padded, _ADDR_LANES):
                                # A padded half repeats the last valid sparse index.
                                first = min(col, length - 1)
                                columns = min(_ADDR_LANES, length - first)
                                _copy_kv_address_input(
                                    index_ub,
                                    indices,
                                    row * indices.shape[1] + first,
                                    columns,
                                )
                                _compute_pa_offsets(
                                    pages,
                                    index_ub,
                                    offset_words,
                                    columns,
                                    reciprocal,
                                    page_size,
                                    page_stride,
                                    row_bytes,
                                    span > 1 << 32,
                                )
                                mem_copy(
                                    out[
                                        output_row : output_row + 1,
                                        col : col + _ADDR_LANES,
                                    ],
                                    offset_ub.view(1, _ADDR_ROW_CAPACITY)[
                                        None, 0:_ADDR_LANES
                                    ],
                                )
            start = batch_end
            batch = batch + 1


@jit
def _precompute_mqsmla_pa_offsets(
    cu_q: Tensor,
    seq: dtypes.int64,
    seqused_q: Tensor,
    has_seqused_q: dtypes.int32,
    ori_kv: Tensor,
    ori_bt: Tensor,
    ori_idx: Tensor,
    ori_len: Tensor,
    ori_out: Tensor,
    cmp_kv: Tensor,
    cmp_bt: Tensor,
    cmp_idx: Tensor,
    cmp_len: Tensor,
    cmp_out: Tensor,
    first_row: dtypes.int64,
    start: dtypes.int64,
    end: dtypes.int64,
):
    pages = Buffer(MemLoc.UB, dtypes.int32, make_layout((_ADDR_PAGE_ENTRIES,)))
    indices = Buffer(MemLoc.UB, dtypes.int32, make_layout((_ADDR_ROW_CAPACITY,)))
    offsets = Buffer(MemLoc.UB, dtypes.int64, make_layout((_ADDR_ROW_CAPACITY,)))
    if const_expr(ori_idx is not None):
        if ori_out.shape[1] > 1:
            _precompute_pa_pool(
                ori_kv,
                ori_bt,
                ori_idx,
                ori_len,
                ori_out,
                cu_q,
                seq,
                seqused_q,
                has_seqused_q,
                pages,
                indices,
                offsets,
                start,
                end,
                first_row,
            )
    if const_expr(cmp_idx is not None):
        if cmp_out.shape[1] > 1:
            _precompute_pa_pool(
                cmp_kv,
                cmp_bt,
                cmp_idx,
                cmp_len,
                cmp_out,
                cu_q,
                seq,
                seqused_q,
                has_seqused_q,
                pages,
                indices,
                offsets,
                start,
                end,
                first_row,
            )


class Matmul:
    """Load Q/KV into L1, compute QK and PV, and send results through FIXPIPE.

    Q uses two 64×384 slots and a shared 64×128 feature tail.
    Each KV feature half has three [128,256] slots, live through QK and PV.
    C1/C2 share four L0A and two L0B slots. QK has one [64,128]
    accumulator; PV has four independent [64,128] accumulators.
    """

    def __init__(self, tile_cube_m, tile_n, full_heads=True):
        self.full_heads = full_heads
        self.tile_cube_m = tile_cube_m
        self.tile_n = tile_n
        self.tile_d = D

        self.q_l1 = [
            Buffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((tile_cube_m, width)),
                data_format="nz",
            )
            for width in (384, 384, 128)
        ]
        self.kv_l1 = [
            RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((tile_n, _KV_FEATURES)),
                data_format="nz",
                depth=_KV_RING,
            )
            for _ in range(2)
        ]
        self.p_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((tile_cube_m, tile_n)), depth=1
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((tile_cube_m, 128)),
            depth=4,
            data_format="nz",
            physical_layout=make_layout(
                (8, tile_cube_m // 16, 16, 16), stride=(tile_cube_m * 16, 256, 16, 1)
            ),
        )
        self.l0b = [
            Buffer(
                MemLoc.L0B,
                dtypes.bfloat16,
                make_layout((tile_n, 128)),
                data_format="nz",
            )
            for _ in range(2)
        ]
        self.l0c_pv = [
            Buffer(MemLoc.L0C, dtypes.float32, make_layout((tile_cube_m, 128)))
            for _ in range(4)
        ]
        self.l0c_qk = Buffer(
            MemLoc.L0C, dtypes.float32, make_layout((tile_cube_m, tile_n))
        )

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
            mem_copy(
                q_l1[0:rows, None],
                q[0:rows, start : start + width],
                copy_options(l2_cache_ctl=4),
            )

    @jit
    def bmm1_fanout_q(self, job, kv_l1):
        set_mmad_direction("m")
        q_l1 = self.q_l1[0]
        if job % 2 != 0:
            q_l1 = self.q_l1[1]
        for col in range_constexpr(4):
            a_slot = self.l0a.next_write()
            if const_expr(col == 3):
                q_tile = self.q_l1[2]
            else:
                q_tile = tile_slice(q_l1, (self.tile_cube_m, 128), (0, col))
            b_slot = self.l0b[col % 2]
            mem_copy(a_slot, q_tile)
            part = kv_l1[col // 2]
            mem_copy(b_slot, tile_slice(part, (self.tile_n, 128), (0, col % 2)))
            matmul(
                self.l0c_qk,
                a_slot,
                b_slot,
                init=(col == 0),
                unit_flag=3 if col == 3 else 2,
            )

    def store_s(self, buf_score):
        mem_copy(buf_score, self.l0c_qk, options=copy_options(unit_flag=3))

    @jit
    def compute_pv_fanout(self, p_l1, result_channel, kv_l1, first):
        set_mmad_direction("n")
        a_slot = self.l0a.next_write()
        mem_copy(a_slot, p_l1)
        for col in range_constexpr(D_TILES):
            b_slot = from_tensor(
                self.l0b[col % 2],
                layout=make_layout((TILE, self.tile_n)),
                data_format="nz",
            )
            part = kv_l1[col // 2]
            mem_copy(
                b_slot,
                tile_slice(part, (self.tile_n, TILE), (0, col % 2)).permute(1, 0),
            )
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
                    options=copy_options(unit_flag=0),
                )


class Vector:
    """Compute online softmax and output accumulation for one query tile of up to 64 heads.

    For old state (m,l,o) and scaled scores s:
      m_new = max(m, max(s)); alpha = exp(m-m_new); p = exp(s-m_new).
      l_new = alpha*l + sum(p); o_new = alpha*o + BF16(p) @ KV.
    Only valid columns contribute to max, exponent/P and denominator.
    Sinks seed (m=sink,l=1,o=0) without a value contribution. Final output is
    BF16(o/l), with LSE=log(l)+m. A zero sink still contributes exp(0)=1.
    Double-buffer max/sum by nonempty query and alpha by tick. Both 256-column output halves use the same per-head state.
    """

    def __init__(
        self,
        tile_vec_m,
        tile_n,
        tile_d,
        full_heads=True,
        num_heads=64,
        has_sinks=True,
    ):
        self.has_sinks = has_sinks
        self.full_heads = full_heads
        self.num_heads = num_heads
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n
        self.tile_d = tile_d

        # Double-buffer max/sum by query and exp by task tick.
        self.sm_max_tb = [
            Buffer(MemLoc.UB, dtypes.float32, make_layout((tile_vec_m, 1)))
            for _ in range(2)
        ]
        self.sm_sum_tb = [
            Buffer(MemLoc.UB, dtypes.float32, make_layout((tile_vec_m, 1)))
            for _ in range(2)
        ]
        self.sm_exp_tb = [
            Buffer(MemLoc.UB, dtypes.float32, make_layout((tile_vec_m, 1)))
            for _ in range(2)
        ]
        self.p_out = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout(((tile_vec_m + 1) * tile_n,))
        )
        # Partial weights are needed only after the main-loop rewind.
        self.fd_mp_tb = []

        self.lse_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((tile_vec_m, 1)))
        self.output_reciprocal = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((tile_vec_m, 1))
        )
        # Main-loop output views are bound independently for each 256-column half.

        self.sinks_ub = (
            Buffer(MemLoc.UB, dtypes.float32, make_layout((1, tile_vec_m)))
            if has_sinks
            else None
        )

    def bind_result(self, accumulator, partial):
        self.accumulator = accumulator
        self.partial = partial
        self.packed_output = from_tensor(
            partial,
            layout=make_layout((self.tile_vec_m, 256), stride=(512, 1)),
            dtype=dtypes.bfloat16,
        )

    @jit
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
        sm_max = self.sm_max_tb[job % 2]
        sm_sum = self.sm_sum_tb[job % 2]
        sm_exp = self.sm_exp_tb[tile % 2]
        head_rows = self.tile_vec_m
        if const_expr(not self.full_heads):
            head_rows = self.num_heads
        # VF softmax: reduce QK scores, update online state and pack BF16 P in NZ order.
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            state_mask, _ = rr.update_mask(head_rows, elem_bits=32)
            mask16 = rr.full_mask(elem_bits=16)
            # Each reduction appends one FP32 statistic in logical head order.
            one_lane, _ = rr.update_mask(1, elem_bits=32)
            if const_expr(first and has_sink):
                sink = rr.vload(self.sinks_ub)
                neg_inf = rr.veqs(
                    rr.vreinterpret(sink, dtypes.uint32), 0xFF800000, mask=mask
                )
                pos_inf = rr.veqs(
                    rr.vreinterpret(sink, dtypes.uint32), 0x7F800000, mask=mask
                )
                sink = rr.vdups(
                    (-3.4028234663852886e38),
                    dtypes.float32,
                    mask=neg_inf,
                    mode="merging",
                    merge=sink,
                )
                sink = rr.vdups(
                    -(-3.4028234663852886e38),
                    dtypes.float32,
                    mask=pos_inf,
                    mode="merging",
                    merge=sink,
                )
                rr.vstore(sm_max, 0, sink, state_mask)
                initial_sum = rr.vdups(1.0, dtypes.float32)
                initial_sum = rr.vdups(
                    0.0, dtypes.float32, mask=neg_inf, mode="merging", merge=initial_sum
                )
                rr.vstore(sm_sum, 0, initial_sum, state_mask)
                # Order these state stores before the following state loads.
                rr.vmem_bar("vst_vld")
            if const_expr(first and not self.has_sinks):
                # No tensor or sink contribution: initialize the online state
                # directly in registers, in the scaled score domain.
                old_max = rr.vreinterpret(
                    rr.vdups(0xFF800000, dtypes.uint32), dtypes.float32
                )
                old_sum = rr.vdups(0.0, dtypes.float32)
            elif const_expr(not first or has_sink):
                old_max = rr.vload(sm_max, 0)
                rr.vmem_bar("vld_vst")
                old_sum = rr.vload(sm_sum, 0)

            neg_inf_reg = rr.vreinterpret(
                rr.vdups(0xFF800000, dtypes.uint32), dtypes.float32
            )
            if const_expr(not all_valid):
                even_index_reg = rr.vmuls(rr.varange(0, dtypes.int32), 2, mask=mask)
                odd_index_reg = rr.vadds(even_index_reg, 1, mask=mask)
                invalid_even = rr.vges(
                    even_index_reg, dtypes.int32(valid_tile_kv_rows), mask=mask
                )
                invalid_odd = rr.vges(
                    odd_index_reg, dtypes.int32(valid_tile_kv_rows), mask=mask
                )
            max_tail = rr.vsqueeze_and_storeunalign_init(sm_max)
            # Explicit int32 loop values select the VF scalar ABI.
            for query_head_row in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(head_rows),
                dtypes.int32(1),
                unroll=1,
            ):
                score_even_reg, score_odd_reg = rr.vload_deinterleave(
                    buf_score, query_head_row * TILE_N
                )
                # Preserve the -inf tail mask for every finite scale, including zero.
                score_even_reg = rr.vmuls(score_even_reg, scale, mask=mask)
                score_odd_reg = rr.vmuls(score_odd_reg, scale, mask=mask)
                if const_expr(not all_valid):
                    score_even_reg = rr.vselect(
                        neg_inf_reg, score_even_reg, cond_mask=invalid_even
                    )
                    score_odd_reg = rr.vselect(
                        neg_inf_reg, score_odd_reg, cond_mask=invalid_odd
                    )
                # Keep the rounded FP32 logits in the score landing for the exp pass.
                rr.vstore_interleave(
                    buf_score, query_head_row * TILE_N, score_even_reg, score_odd_reg
                )
                row_max_reg = rr.vreduce_max(
                    rr.vmax(score_even_reg, score_odd_reg, mask=mask),
                    mask=mask,
                )
                rr.vsqueeze_and_storeunalign(
                    sm_max, 0, row_max_reg, max_tail, mask=one_lane
                )
            rr.vsqueeze_and_storeunalign_finalize(sm_max, 0, max_tail)
            rr.vmem_bar("vst_vld")
            row_max_reg = rr.vload(sm_max, 0)
            if const_expr(first and not has_sink and self.has_sinks):
                row_max_reg = rr.vmax(
                    row_max_reg,
                    rr.vdups(-_FLOAT32_MAX, dtypes.float32),
                    mask=mask,
                )
            else:
                row_max_reg = rr.vmax(row_max_reg, old_max, mask=mask)
                rescale_factor_reg = rr.vexp_sub(old_max, row_max_reg, mask=mask)
                rr.vstore(sm_exp, 0, rescale_factor_reg, state_mask)
            # Stage the final running max for the per-head exponentiation pass.
            rr.vmem_bar("vld_vst")
            rr.vstore(sm_max, 0, row_max_reg, state_mask)
            rr.vmem_bar("vst_vld")
            sum_tail = rr.vsqueeze_and_storeunalign_init(sm_sum)
            for query_head_row in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(head_rows),
                dtypes.int32(1),
                unroll=1,
            ):
                score_even_reg, score_odd_reg = rr.vload_deinterleave(
                    buf_score, query_head_row * TILE_N
                )
                row_max_reg = rr.vload_broadcast(sm_max, query_head_row)
                exp_even_reg = rr.vexp_sub(score_even_reg, row_max_reg, mask=mask)
                exp_odd_reg = rr.vexp_sub(score_odd_reg, row_max_reg, mask=mask)
                row_sum_reg = rr.vadd(
                    rr.vreduce_sum(exp_even_reg, mask=mask),
                    rr.vreduce_sum(exp_odd_reg, mask=mask),
                    mask=mask,
                )
                rr.vsqueeze_and_storeunalign(
                    sm_sum, 0, row_sum_reg, sum_tail, mask=one_lane
                )
                p_even_reg = rr.vcast(
                    exp_even_reg,
                    dtypes.bfloat16,
                    mask=mask,
                    rounding="rn",
                    reg_layout=rr.RegLayout.ZERO,
                )
                p_odd_reg = rr.vcast(
                    exp_odd_reg,
                    dtypes.bfloat16,
                    mask=mask,
                    rounding="rn",
                    reg_layout=rr.RegLayout.ONE,
                )
                packed_p_reg = rr.vadd(p_even_reg, p_odd_reg, mask=mask16)
                rr.vstore_strided(
                    buf_p,
                    query_head_row * _NZ_ROW,
                    packed_p_reg,
                    mask16,
                    block_stride=self.tile_vec_m + 1,
                    repeat_stride=0,
                )
            rr.vsqueeze_and_storeunalign_finalize(sm_sum, 0, sum_tail)
            if const_expr(not first or has_sink or not self.has_sinks):
                rr.vmem_bar("vst_vld")
                row_sum_reg = rr.vmadd(
                    old_sum,
                    rescale_factor_reg,
                    rr.vload(sm_sum, 0),
                    mask=mask,
                )
                rr.vstore(sm_sum, 0, row_sum_reg, state_mask)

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
            rr.vstore(
                sm_sum,
                0,
                rr.vdups(0.0, dtypes.float32),
                mask,
            )
            rr.vmem_bar("vst_vld")

    @jit
    def update_o(self, first, last, exp_idx: int, sum_idx: int, pack_output=False):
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
            if const_expr(last):
                valid_heads, _ = rr.update_mask(head_rows, elem_bits=32)
                reciprocal = rr.vdiv(
                    rr.vdups(1.0, dtypes.float32),
                    rr.vload(sm_sum, 0),
                    mask=valid_heads,
                )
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
                        old = rr.vmul(rr.vload(accumulator, offset), alpha, mask=mask)
                        value = rr.vadd(old, value, mask=mask)
                    if const_expr(last):
                        value = rr.vmul(value, denorm, mask=mask)
                    if const_expr(pack_output):
                        packed = rr.vcast(
                            value, dtypes.bfloat16, mask=mask, rounding="rn"
                        )
                        rr.vstore_pack(
                            out,
                            row * 512 + col * 64,
                            packed,
                            mask,
                            pack_mode=rr.PackMode.B32_TO_B16,
                        )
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
                options=copy_options(l2_cache_ctl=4),
            )
        else:
            mem_copy(
                o_tile_gm[0 : self.num_heads, half * 256 : (half + 1) * 256],
                self.packed_output[0 : self.num_heads, 0:256],
                options=copy_options(l2_cache_ctl=4),
            )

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
            from_tensor(source, layout=make_layout((self.tile_vec_m,)))[0:count,],
        )

    @jit
    def finalize_empty(self, o_tile_gm, lse_gm=None, lse_base=None):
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
            with vf(mode="simd"):
                mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
                rr.vstore(self.lse_ub, 0, rr.vdups(0.0, dtypes.float32), mask)
            self._store_lse(lse_gm, lse_base, self.lse_ub)

    # Keep each FD VF in a separate JIT method: register/mask locals must not
    # become loop-carried scalar values in a surrounding runtime loop.

    @jit
    def stage_partial_stats(self, fd_ms, slot, sum_idx: int):
        self._fd_ms_to_ub(0, sum_idx)
        mem_copy(
            tile_slice(
                fd_ms,
                (self.tile_vec_m,),
                (slot * 2,),
            ),
            from_tensor(self.lse_ub, layout=make_layout((self.tile_vec_m,))),
        )
        self._fd_ms_to_ub(1, sum_idx)
        mem_copy(
            tile_slice(
                fd_ms,
                (self.tile_vec_m,),
                (slot * 2 + 1,),
            ),
            from_tensor(self.lse_ub, layout=make_layout((self.tile_vec_m,))),
        )

    @jit
    def fd_reduce(self, fd_o, fd_ms, fd_ub, out_gm, lse_gm, row, slot0, k, h0, count):
        # Reduce the staged head rows and copy only the library-assigned head range.
        # M = max(m_p); t_p = exp(m_p-M)*s_p; G = sum(t_p).
        # O = sum((t_p/G)*O_p); LSE = M + log(G).
        # Accumulate in metadata slot order for deterministic reassociation.
        # After the barrier, reuse main-loop UB for max/sum and the output accumulator.
        # weights remain in registers; res_o accumulates, fd_ub receives O parts.
        self._fd_init_acc()
        ms_offset = slot0 * FD_MS_ELEMS
        ms_count = k * FD_MS_ELEMS
        ms_source = fd_ms[ms_offset : ms_offset + ms_count,].view(k, FD_MS_ELEMS)
        mem_copy(
            self.fd_ms_ub.next_write(),
            tile_slice(ms_source, (_FD_MP_SLOTS, FD_MS_ELEMS), (0, 0)),
        )
        ms_buf = self.fd_ms_ub.next_read()
        for p in range(k):
            self._fd_acc_max_save(p, ms_buf)
        for p in range(k):
            self._fd_acc_sum(p, ms_buf)
        # Optionally store LSE = M + log(G).
        if const_expr(lse_gm is not None):
            self._fd_lse_to_ub(self.lse_ub.next_write(), h0, count)
            lse_base = row * self.num_heads + h0
            mem_copy(
                lse_gm[lse_base : lse_base + count,],
                from_tensor(
                    self.lse_ub.next_read(), layout=make_layout((self.tile_vec_m,))
                )[0:count,],
            )
        # Each reducer loads only its own contiguous head rows from each partial.
        start = slot0 * N1 + h0
        mem_copy(fd_ub.next_write()[0:count, None], fd_o[start : start + count, None])
        self._fd_acc_heads(fd_ub.next_read(), 0, h0, count, True)
        for p in range(1, k):
            start = (slot0 + p) * N1 + h0
            mem_copy(
                fd_ub.next_write()[0:count, None], fd_o[start : start + count, None]
            )
            self._fd_acc_heads(fd_ub.next_read(), p, h0, count, False)
        self._cast_output(count)
        output_start = row * self.num_heads + h0
        mem_copy(
            out_gm[output_start : output_start + count, 0 : self.tile_d],
            self.out_view[0:count, 0 : self.tile_d],
        )

    @jit
    def fd_left_fold(self, fd_o, fd_ms, out, lse, row, slot, count):
        # Seed with the first normalized O. Each merge carries (LSE, 1, O)
        # forward in FP32, including when all parts were produced on one core.
        ms = self.fd_ms_ub.next_write()
        mem_copy(
            ms[0:count, None],
            fd_ms[slot * FD_MS_ELEMS : (slot + count) * FD_MS_ELEMS,].view(
                count, FD_MS_ELEMS
            ),
        )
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
                    value = rr.vadd(
                        rr.vload(ms, 0), rr.vlog(rr.vload(ms, N1), mask=mask), mask=mask
                    )
                    rr.vstore(landing, 0, value, mask)
                else:
                    rr.vstore(landing, 0, rr.vload(self.tmp_new_max, 0), mask)
            mem_copy(
                lse[row * self.num_heads : (row + 1) * self.num_heads,],
                self.lse_ub.next_read().view(self.tile_vec_m)[0 : self.num_heads,],
            )
        self._cast_output(self.tile_vec_m)
        mem_copy(
            out[row * self.num_heads : (row + 1) * self.num_heads, 0:D],
            self.out_view[0 : self.num_heads, 0:D],
        )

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
            left = rr.vmul(
                left_sum, rr.vexp_sub(left_max, maximum, mask=mask), mask=mask
            )
            right = rr.vmul(
                right_sum, rr.vexp_sub(right_max, maximum, mask=mask), mask=mask
            )
            total = rr.vadd(left, right, mask=mask)
            rr.vstore(
                self.tmp_new_max,
                0,
                rr.vadd(maximum, rr.vlog(total, mask=mask), mask=mask),
                mask,
            )
            rr.vstore(weights, 0, rr.vdiv(left, total, mask=mask), mask)
            rr.vstore(weights, N1, rr.vdiv(right, total, mask=mask), mask)
            rr.vmem_bar("vst_vld")
            for head in range(self.num_heads):
                w0 = rr.vload_broadcast(weights, head)
                w1 = rr.vload_broadcast(weights, N1 + head)
                for col in range(0, D, 64):
                    offset = head * D + col
                    prior = rr.vmul(rr.vload(self.res_o, offset), w0, mask=mask)
                    rr.vstore(
                        self.res_o,
                        offset,
                        rr.vmadd(rr.vload(partial, offset), w1, prior, mask=mask),
                        mask,
                    )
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
            rr.vstore(
                self.lse_ub,
                0,
                rr.vadd(rr.vlog(total, mask=mask), maximum, mask=mask),
                mask,
            )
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
                unroll=1,
            ):
                value = rr.vload(self.res_o, offset)
                result = rr.vcast(value, dtypes.bfloat16, mask=full)
                rr.vstore_pack(
                    self.out_view,
                    offset,
                    result,
                    full,
                    pack_mode=rr.PackMode.B32_TO_B16,
                )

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
                rr.vstore(
                    self.sm_max_tb[0],
                    0,
                    rr.vdups(_FD_NEG_INF, dtypes.float32, mask=rowmask),
                    rowmask,
                )
            else:
                initial_max = rr.vreinterpret(
                    rr.vdups(0xFF800000, dtypes.uint32), dtypes.float32
                )
                rr.vstore(self.sm_max_tb[0], 0, initial_max, rowmask)
            rr.vstore(
                self.sm_sum_tb[0],
                0,
                rr.vdups(0.0, dtypes.float32, mask=rowmask),
                rowmask,
            )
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
            e = rr.vexp_sub(
                rr.vload(mp_buf, 0), rr.vload(self.sm_max_tb[0], 0), mask=rowmask
            )
            t = rr.vmul(
                rr.vload(lse_buf, p * FD_MS_ELEMS + N1),
                e,
                mask=rowmask,
            )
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
                mask=rowmask,
            )
            # MTE3 requires an aligned UB source, even when the library
            # assigns a single unaligned head. Gather to the buffer origin.
            selected = rr.vgather_reg(lse, rr.varange(local_start, dtypes.uint32))
            output_mask, _ = rr.update_mask(count, elem_bits=32)
            rr.vstore(lse_buf, 0, selected, output_mask)

    @jit
    def _fd_acc_heads(
        self, fd_ub, p: int, h0, count, first: cannbotdsl.Constexpr[bool]
    ):
        # Compute each head weight in registers while consuming partial O.
        # Part zero initializes the accumulator; later parts retain slot order.
        mp_buf = tile_slice(self.fd_mp_tb, (self.tile_vec_m, 1), (p, 0))
        with vf(mode="simd"):
            full = rr.full_mask()
            for r in cannbotdsl.range(
                dtypes.int32(0), dtypes.int32(count), dtypes.int32(1), unroll=1
            ):
                head = dtypes.int32(h0) + r
                wb = rr.vdiv(
                    rr.vload_broadcast(mp_buf, head),
                    rr.vload_broadcast(self.sm_sum_tb[0], head),
                    mask=full,
                )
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
        self.fd_ub = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.tile_vec_m, self.tile_d)),
            depth=1,
        )
        self.fd_ms_ub = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((_FD_MP_SLOTS, FD_MS_ELEMS)), depth=1
        )
        self.res_o = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((self.tile_vec_m, self.tile_d))
        )
        self.out_view = from_tensor(
            self.res_o,
            layout=make_layout((self.tile_vec_m, self.tile_d)),
            dtype=dtypes.bfloat16,
        )
        self.lse_ub = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((self.tile_vec_m, 1)), depth=1
        )
        self.sm_max_tb[0] = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((self.tile_vec_m, 1))
        )
        self.sm_sum_tb[0] = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((self.tile_vec_m, 1))
        )
        self.tmp_new_max = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((self.tile_vec_m, 1))
        )
        self.fd_mp_tb = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((_FD_MP_SLOTS * self.tile_vec_m, 1))
        )


@datastruct
class PipelineRingState:
    clock: CArray[dtypes.int64, 1]
    metadata: CArray[dtypes.int64, 64]


class SlotMajorDelayLineGroup:
    def __init__(self):
        self.state = PipelineRingState(clock=[0], metadata=[0] * 64)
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
                for i, field in enumerate(self.fields)
            }
        )

    def advance(self):
        self.state.clock[0] = (self.state.clock[0] + 1) % 8


@kernel(profile=ProfileSpec(name="mixed_quant_sparse_flash_mla_ascend960"))
class MqsmlaKernel:
    """Device attention pipeline; tensor views and launch live in _run_mqsmla."""

    def __init__(
        self,
        tile_cube_m,
        tile_n,
        has_cmp=False,
        full_heads=True,
        layout_kv="PA_BBND",
        consistent=False,
        inline_pa=False,
        has_ori=True,
    ):
        self.inline_pa = inline_pa
        self.layout_kv = layout_kv
        self.consistent = consistent
        self.full_heads = full_heads
        self.tile_cube_m = tile_cube_m
        self.tile_n = tile_n
        self.tile_d = D
        self.has_cmp = has_cmp
        self.has_ori = has_ori
        # Cross-core chains: QK (AIC to AIV, depth 1), P (AIV to AIC, depth 1),
        # and PV (AIC to AIV, depth 1). All three carry contiguous head rows.

        self.block_idx = get_block_idx()

    def __call__(
        self,
        out_gm: Tensor,
        q_gm: Tensor,
        sinks_gm: Tensor,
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
        seq: dtypes.int64 = 0,
    ):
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
        self._out = out_gm
        self._lse = softmax_lse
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
        self._query_rows = (
            ori_idx_gm.shape[0] if const_expr(self.has_ori) else cmp_idx_gm.shape[0]
        )
        if const_expr(cu_seqlens_q is None):
            self._batch = self._query_rows // seq
        else:
            self._batch = cu_seqlens_q.shape[0] - 1
        if const_expr(self.has_cmp):
            self._cmp_cacheable = (
                self._query_rows >= self._batch * _KV_L2_PREFILL_MIN_QUERIES
            )
        self._ori_gather_aligned = ori_gather_aligned
        self._cmp_gather_aligned = cmp_gather_aligned
        self._ori_bt = ori_bt
        self._cmp_bt = cmp_bt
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
        fa_m_start = _query_start(self._cu_q, self._seq, bn2_start) + m_start_g
        fa_s2_start = _i64(metadata_gm, fa + FA_S2_START_INDEX)
        m_end = _query_start(self._cu_q, self._seq, bn2_end) + m_end_g
        s2_end = _i64(metadata_gm, fa + FA_S2_END_INDEX)
        fa_first_fd = _i64(metadata_gm, fa + FA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX)
        row_count = m_end - fa_m_start + (1 if s2_end > 0 else 0)
        # Adjacent FA partitions often cut the last query in two. When both
        # pieces can run consecutively, retain its running maximum on-chip.
        # Emit the original two normalized partials into their metadata slots.
        fa_joint_cut = dtypes.int64(-1)
        fa_joint_slot = dtypes.int64(-1)
        blocks = dtypes.int64(get_block_num())
        if self._query_rows >= blocks * 8:
            if (
                s2_end > 0
                and self.block_idx + 1 < blocks
                and (fa_s2_start == 0 or fa_m_start != m_end)
            ):
                adjacent = fa + FA_METADATA_SIZE
                if (
                    _i64(metadata_gm, adjacent) != 0
                    and _i64(metadata_gm, adjacent + FA_S2_START_INDEX) == s2_end
                ):
                    neighbor_batch = _i64(metadata_gm, adjacent + FA_BN2_END_INDEX)
                    neighbor_end = _query_start(
                        self._cu_q, self._seq, neighbor_batch
                    ) + _i64(metadata_gm, adjacent + FA_M_END_INDEX)
                    if neighbor_end > m_end:
                        fa_joint_cut = s2_end
                        fa_joint_slot = _i64(
                            metadata_gm, adjacent + FA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX
                        )
            if fa_s2_start > 0 and m_end > fa_m_start and self.block_idx > 0:
                previous = fa - FA_METADATA_SIZE
                previous_batch = _i64(metadata_gm, previous + FA_BN2_START_INDEX)
                previous_start = _query_start(
                    self._cu_q, self._seq, previous_batch
                ) + _i64(metadata_gm, previous + FA_M_START_INDEX)
                if (
                    _i64(metadata_gm, previous) != 0
                    and _i64(metadata_gm, previous + FA_S2_END_INDEX) == fa_s2_start
                    and (
                        _i64(metadata_gm, previous + FA_S2_START_INDEX) == 0
                        or previous_start != fa_m_start
                    )
                ):
                    fa_m_start = fa_m_start + 1
                    fa_s2_start = dtypes.int64(0)
                    row_count = row_count - 1
                    fa_first_fd = fa_first_fd + 1
        self._m_start = fa_m_start
        self._s2_start = fa_s2_start
        self._first_fd = fa_first_fd
        self._joint_cut = fa_joint_cut
        self._joint_slot = fa_joint_slot
        self._first_split_row = (
            dtypes.int64(0) if self._s2_start > 0 else dtypes.int64(-1)
        )
        self._last_split_row = row_count - 1 if s2_end > 0 else dtypes.int64(-1)
        if self._joint_cut > 0:
            s2_end = dtypes.int64(0)
        self._init_pipeline()

        if is_aic():
            self.pipeline_cube(row_count, s2_end)
        else:
            self.pipeline_vector(row_count, s2_end)

        # Library metadata schedules useful work only. In particular, an
        # all-padding/all-empty batch can have no enabled FA cores at all.
        # Partition empty physical rows independently of FA/FD ownership so
        # every O/LSE row is initialized, including unscheduled padding tails.
        # Drain the pipeline first: finalize_empty reuses its output buffers.
        for m_idx in range(
            self._query_rows * self.block_idx // blocks,
            self._query_rows * (self.block_idx + 1) // blocks,
        ):
            if self._n_end_rt(m_idx) == 0:
                o_tile = self.output_view(m_idx)
                lse_base = self.lse_base(m_idx)
                self.vector.finalize_empty(o_tile, self._lse, lse_base)

        # The FD records follow one FA record per launched MIX block.
        # The first FD enable bit is a uniform gate for the barrier.
        fd_base = blocks * FA_METADATA_SIZE
        fd_any = _i64(metadata_gm, fd_base + FD_CORE_ENABLE_INDEX)
        if fd_any != 0:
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
                fd_row = _query_start(self._cu_q, self._seq, fd_bn2) + fd_m
                fd_ws = _i64(metadata_gm, fd_metadata_base + FD_WORKSPACE_IDX_INDEX)
                fd_k = _i64(metadata_gm, fd_metadata_base + FD_WORKSPACE_NUM_INDEX)
                fd_h0 = _i64(metadata_gm, fd_metadata_base + FD_M_START_INDEX)
                fd_o, fd_ms = self._fd_workspace_views()
                fd_heads = _i64(metadata_gm, fd_metadata_base + FD_M_NUM_INDEX)
                vector.fd_reduce(
                    fd_o,
                    fd_ms,
                    vector.fd_ub,
                    self._out,
                    self._lse,
                    fd_row,
                    fd_ws,
                    fd_k,
                    fd_h0,
                    fd_heads,
                )

    @jit
    def _prepare_pa_offsets(self, wave_start):
        has_precomputed = False
        if const_expr(self.has_ori and self.layout_kv == "PA_BBND"):
            has_precomputed = self._ori_offsets.shape[1] > 1
        if const_expr(self.has_cmp and self.layout_kv == "PA_BBND"):
            has_precomputed = has_precomputed or self._cmp_offsets.shape[1] > 1
        if has_precomputed and not self.inline_pa:
            if not is_aic():
                block, blocks = (
                    dtypes.int64(get_block_idx()),
                    dtypes.int64(get_block_num()),
                )
                if const_expr(self.consistent):
                    # One query per producer, with a wave-local row in the GM offset table.
                    first_row = wave_start
                    start = first_row + block
                    end = min(start + 1, self._query_rows)
                else:
                    first_row = dtypes.int64(0)
                    start = self._query_rows * block // blocks
                    end = self._query_rows * (block + 1) // blocks
                _precompute_mqsmla_pa_offsets(
                    self._cu_q,
                    self._seq,
                    self._seqused_q,
                    self._has_seqused_q,
                    self._pa_phys,
                    self._ori_bt,
                    self._ori_idx,
                    self._ori_topk_length,
                    self._ori_offsets,
                    self._pa_phys_cmp,
                    self._cmp_bt,
                    self._cmp_idx,
                    self._cmp_topk_length,
                    self._cmp_offsets,
                    first_row,
                    start,
                    end,
                )
            # Address rows have a unique producer and may be read by several FA
            # cores when a query is split. Publish all writes before reclaiming UB.
            global_sync_all()
        onchip_rewind(reset_sync_id=False)

    def _init_pipeline(self):
        self.matmul = Matmul(self.tile_cube_m, self.tile_n, full_heads=self.full_heads)
        self.p_l1 = self.matmul.p_l1
        self._setup_main_ub()

    @jit
    def _consistent_geometry(self, row):
        ori = self._ori_valid_w(row)
        cmp = dtypes.int64(0)
        if const_expr(self.has_cmp):
            cmp = self._cmp_topk_len(row)
        # AscendC aligns ceil(total / 32) to a whole number of base tiles.
        unit = _CONSISTENCY_TARGET_PARTS * self.tile_n
        span = max(dtypes.int64(1), (ori + cmp + unit - 1) // unit)
        ori_tiles = (ori + self.tile_n - 1) // self.tile_n
        cmp_tiles = (cmp + self.tile_n - 1) // self.tile_n
        ori_parts = (ori_tiles + span - 1) // span
        parts = ori_parts + (cmp_tiles + span - 1) // span
        return span, ori_tiles, ori_parts, ori_tiles + cmp_tiles, parts

    @jit
    def _run_consistent(self, metadata, wave_start):
        # Each logical job is one fixed reduction block in one query. Metadata
        # assigns contiguous job intervals to FA cores. FA ownership can change
        # with the batch, while slot order and all arithmetic stay row-local.
        blocks = self._ws.shape[0]
        self._wave_start = wave_start
        self._parts = self._ws.shape[1] // (FD_SLOT_ELEMS * 4)
        wave_end = min(wave_start + blocks, self._query_rows)
        lower, upper = wave_start * self._parts, wave_end * self._parts
        fa = self.block_idx * FA_METADATA_SIZE
        start = dtypes.int64(0)
        stop = dtypes.int64(0)
        if _i64(metadata, fa) != 0:
            b0 = _i64(metadata, fa + FA_BN2_START_INDEX)
            b1 = _i64(metadata, fa + FA_BN2_END_INDEX)
            r0 = _query_start(self._cu_q, self._seq, b0) + _i64(
                metadata, fa + FA_M_START_INDEX
            )
            r1 = _query_start(self._cu_q, self._seq, b1) + _i64(
                metadata, fa + FA_M_END_INDEX
            )
            start = max(
                lower,
                r0 * self._parts
                + min(self._parts, _i64(metadata, fa + FA_S2_START_INDEX)),
            )
            stop = min(
                upper,
                r1 * self._parts
                + min(self._parts, _i64(metadata, fa + FA_S2_END_INDEX)),
            )
        self._m_start = start
        self._s2_start = dtypes.int64(0)
        self._last_split_row = dtypes.int64(-1)
        self._joint_cut = dtypes.int64(-1)
        self._init_pipeline()
        jobs = max(dtypes.int64(0), stop - start)
        if is_aic():
            self.pipeline_cube(jobs, dtypes.int64(0))
        else:
            self.pipeline_vector(jobs, dtypes.int64(0))
        row = wave_start + self.block_idx
        if row < wave_end:
            if self._n_end_rt(row) == 0:
                self.vector.finalize_empty(
                    self.output_view(row), self._lse, self.lse_base(row)
                )
        global_sync_all()
        onchip_rewind(reset_sync_id=False)
        self.vector._setup_fd_reduce_buffers()
        if row < wave_end:
            if self._n_end_rt(row) > 0:
                span, ori_tiles, ori_parts, tiles, parts = self._consistent_geometry(
                    row
                )
                fd_o, fd_ms = self._fd_workspace_views()
                self.vector.fd_left_fold(
                    fd_o,
                    fd_ms,
                    self._out,
                    self._lse,
                    row,
                    self.block_idx * self._parts,
                    parts,
                )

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
            data_format="nd",
        )
        self.qk_ub = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.tile_cube_m, tile_n)),
            depth=1,
            data_format="nd",
        )
        self.vector = Vector(
            self.tile_cube_m,
            tile_n,
            self.tile_d,
            full_heads=self.full_heads,
            num_heads=self.num_heads(),
            has_sinks=(self._sinks is not None),
        )
        if const_expr(self._sinks is not None):
            self.vector.load_sinks(self._sinks)
        if const_expr(self.has_ori):
            self.fp8_lut = Buffer(MemLoc.UB, dtypes.uint16, make_layout((256,)))
            self._init_fp8_lut()
        self.raw_kv = RingBuffer(
            MemLoc.UB,
            dtypes.uint8,
            make_layout((tile_n // 2, _COMBINE_DIM)),
            depth=_V0_INPUT_DEPTH,
        )
        if const_expr(self.inline_pa):
            self._inline_pages = Buffer(
                MemLoc.UB, dtypes.int32, make_layout((_INLINE_ADDR_PAGE_ENTRIES,))
            )
            self._inline_indices = Buffer(
                MemLoc.UB, dtypes.int32, make_layout((_INLINE_ADDR_COLUMNS,))
            )
            self._inline_offsets = Buffer(
                MemLoc.UB, dtypes.int32, make_layout((1, _INLINE_ADDR_COLUMNS))
            )
        else:
            self.kv_offsets = Buffer(
                MemLoc.UB, dtypes.int64, make_layout((tile_n // 2,))
            )
        # A saved FD maximum can span several gathers on the shared offset buffer.
        self._split_max = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((self.tile_cube_m,))
        )
        self._v0_out = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((_KV_FEATURES // 16, _NZ_PAD_ROWS, 16)),
            depth=2,
        )

    # m_seq is the core-local query index; m_idx is the global query index.
    # n spans ORI then CMP tiles; tick increases continuously across queries.
    # Each pool uses its valid prefix for both gather and softmax masking.
    # CMP tile coordinates subtract the ORI tile count.
    # S2 start values are sparse-index column offsets, not token values.

    def _m_idx(self, m_seq: int):
        # Map the local query index with the preloaded metadata start.
        if const_expr(self.consistent):
            return (self._m_start + m_seq) // self._parts
        return self._m_start + m_seq

    @jit
    def _query_valid(self, m_idx: int):
        batch = _query_batch(self._cu_q, self._seq, m_idx)
        position = m_idx - _query_start(self._cu_q, self._seq, batch)
        return position < _i64(self._seqused_q, batch)

    def _cmp_tiles_rt(self, m_idx: int):
        w = self._csa_valid_w(m_idx)
        return (w + self.tile_n - 1) // self.tile_n

    @jit
    def _ori_valid_w(self, m_idx: int):
        # ORI width is min(K1, topk_length), or K1 when lengths are absent.
        # Promote it to runtime Int64 even without lengths so FD tile-bound
        # predicates remain SSA values rather than Python booleans.
        if const_expr(not self.has_ori):
            return dtypes.int64(0)
        if const_expr(self._ori_topk_length is not None):
            return min(self._ori_idx.shape[1], _i64(self._ori_topk_length, m_idx))
        return dtypes.int64(self._ori_idx.shape[1])

    @jit
    def _cmp_topk_len(self, m_idx: int):
        if const_expr(self._cmp_topk_length is not None):
            return min(self._cmp_idx.shape[1], _i64(self._cmp_topk_length, m_idx))
        return dtypes.int64(self._cmp_idx.shape[1])

    def _ori_tiles_rt(self, m_idx: int):
        w = self._ori_valid_w(m_idx)
        return (w + self.tile_n - 1) // self.tile_n

    @jit
    def _padding_n_end_rt(self, m_idx: int):
        tiles = self._ori_tiles_rt(m_idx)
        if const_expr(self.has_cmp):
            tiles = tiles + self._cmp_tiles_rt(m_idx)
        return tiles if self._query_valid(m_idx) else dtypes.int64(0)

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
    def _actual_n(self, m_idx: int, n):
        # Return the selected pool tile width for exponent and P masks.
        # The unselected conditional width does not describe an actual task.
        if const_expr(not self.has_ori):
            return self._cmp_valid(m_idx, n)
        ori_w = self._ori_width(m_idx, n)
        if const_expr(not self.has_cmp):
            return ori_w
        ori_tiles = self._ori_tiles_rt(m_idx)
        cmp_tile_index = n - ori_tiles
        cmp_w = self._cmp_valid(m_idx, cmp_tile_index)
        return cmp_w if n >= ori_tiles else ori_w

    @jit
    def _ori_width(self, m_idx: int, n):
        w = self._ori_valid_w(m_idx)
        return min(self.tile_n, w - n * self.tile_n)

    def _csa_valid_w(self, m_idx: int):
        return self._cmp_topk_len(m_idx)

    @jit
    def _cmp_valid(self, m_idx: int, c):
        return min(self.tile_n, self._csa_valid_w(m_idx) - c * self.tile_n)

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
            data_format="nd",
        )
        with vf(mode="simd"):
            m16, _ = rr.update_mask(_VL, elem_bits=16)
            row_bf16, row_fp8 = _ROW_BF16, _COMBINE_DIM

            for i in range(subtile_rows):
                group_scales = rr.vreinterpret_lanes(
                    rr.vload_broadcast(
                        scale_view,
                        _SCALE_BF16_OFF + i * row_bf16 + 8 * feature_half,
                        mode="elem2datablock",
                    ),
                    dtypes.bfloat16,
                )
                s0, s1 = rr.vinterleave(group_scales, group_scales)
                scale_vectors = (s0, s1)
                for j in range_constexpr(_KV_FEATURES // _KV_NUM_PER_LOOP):
                    src_j = feature_half * _KV_FEATURES + j * _KV_NUM_PER_LOOP
                    dst_j = j * _KV_NUM_PER_LOOP
                    s = i * row_fp8 + src_j
                    unpacked = rr.vload_unpack(kv_fp8, s, unpack_mode="b8_to_b16")
                    encoded = rr.vreinterpret_lanes(unpacked, dtypes.uint16)
                    indices = rr.vbitwise_and(
                        encoded, rr.vdups(255, dtypes.uint16), mask=m16
                    )
                    raw = rr.vreinterpret_lanes(
                        rr.vgather(self.fp8_lut, indices, mask=m16), dtypes.bfloat16
                    )
                    svec = scale_vectors[j]
                    packed = rr.vmul(raw, svec, mask=m16)
                    self._v0_store(out, i, dst_j, packed, m16)

    @jit
    def _init_fp8_lut(self):
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=16)
            for start in (0, 128):
                encoded = rr.varange(start, dtypes.uint16)
                values = self._fp8_e4m3_to_bf16(encoded, mask)
                rr.vstore(
                    self.fp8_lut,
                    start,
                    rr.vreinterpret_lanes(values, dtypes.uint16),
                    mask,
                )

    @staticmethod
    def _fp8_e4m3_to_bf16(encoded, mask):
        # The 9201 compiler package does not define the E4M3-to-FP32 v3
        # intrinsic. Widen the E4M3 bit fields directly to exact BF16 values.
        sign = rr.vshl(
            rr.vbitwise_and(encoded, rr.vdups(0x80, dtypes.uint16), mask=mask),
            8,
            mask=mask,
        )
        absolute = rr.vbitwise_and(encoded, rr.vdups(0x7F, dtypes.uint16), mask=mask)
        normal = rr.vadds(rr.vshl(absolute, 4, mask=mask), 120 << 7, mask=mask)
        # Subnormal E4M3 values are multiples of 2**-9. The leading bit
        # selects one of three exact BF16 exponents.
        subnormal = rr.vselect(
            rr.vdups(118 << 7, dtypes.uint16),
            rr.vdups(0, dtypes.uint16),
            cond_mask=rr.veqs(absolute, 1, mask=mask),
        )
        subnormal = rr.vselect(
            rr.vadds(rr.vshl(absolute, 6, mask=mask), (119 << 7) - 128, mask=mask),
            subnormal,
            cond_mask=rr.vges(absolute, 2, mask=mask),
        )
        subnormal = rr.vselect(
            rr.vadds(rr.vshl(absolute, 5, mask=mask), (120 << 7) - 128, mask=mask),
            subnormal,
            cond_mask=rr.vges(absolute, 4, mask=mask),
        )
        value = rr.vselect(subnormal, normal, cond_mask=rr.vlts(absolute, 8, mask=mask))
        value = rr.vselect(
            rr.vdups(0x7FC0, dtypes.uint16),
            value,
            cond_mask=rr.veqs(absolute, 0x7F, mask=mask),
        )
        return rr.vreinterpret_lanes(
            rr.vbitwise_or(value, sign, mask=mask), dtypes.bfloat16
        )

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
            data_format="nd",
        )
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
                    u = rr.vload_unpack(
                        kv_fp8, src_p + i * row_fp8, unpack_mode=rr.UnpackMode.UNPACK4
                    )
                    f4 = rr.vreinterpret_lanes(u, dtypes.fp4x2_e2m1)
                    vals = rr.vcast(
                        f4, dtypes.bfloat16, mask=fm, reg_layout=rr.RegLayout.ZERO
                    )
                    scales = rr.vreinterpret_lanes(
                        rr.vload_broadcast(
                            scale_view,
                            scale_off
                            + i * _ROW_BF16
                            + feature_half * (_KV_FEATURES // 16)
                            + 8 * p,
                            mode="elem2datablock",
                        ),
                        dtypes.bfloat16,
                    )
                    packed = rr.vmul(vals, scales, mask=m16)
                    self._v0_store(out, i, dst_p, packed, m16)

    def _v0_store(self, out, i, col, val, mask):
        # i is the token row and col the D column; offsets use BF16 elements.
        # NZ65 address = (col//16)*(65*16) + i*16 + col%16.
        # Each 16-column store advances by 65 blocks of 32 bytes; row 65 is padding.
        rr.vstore_strided(
            out,
            (col // 16) * _NZ_CHUNK + i * _NZ_ROW,
            val,
            mask,
            block_stride=_NZ_PAD_ROWS,
            repeat_stride=0,
        )

    @jit
    def _gather_side(self, pool, address_table, row, start, raw_half, fp4, first_half):
        row_bytes = KV_ROW_BYTES_CMP if fp4 else KV_ROW_BYTES_ORI
        page_stride = dtypes.int64(pool.stride[0])
        storage_bytes = (dtypes.int64(pool.shape[0]) - 1) * page_stride + pool.shape[
            1
        ] * row_bytes
        storage = from_tensor(pool, layout=make_layout((storage_bytes,)))
        half_tokens = self.tile_n // 2
        if const_expr(self.layout_kv != "PA_BBND"):
            batch = _query_batch(self._cu_q, self._seq, row)
            if const_expr(fp4):
                indices, prefix = self._cmp_idx, self._cmp_bt
                length = self._cmp_topk_len(row)
            else:
                indices, prefix = self._ori_idx, self._ori_bt
                length = self._ori_valid_w(row)
            if const_expr(self.layout_kv == "TND"):
                base = _i64(prefix, batch) * row_bytes
            else:
                base = batch * page_stride
            for lane in range(half_tokens):
                token = _i64(indices, row, min(start + lane, length - 1))
                self.kv_offsets[lane] = base + token * row_bytes
        elif const_expr(self.inline_pa):
            # Non-consistent traversal replays each active row from tile zero.
            # Consecutive tiles share this group's source offsets.
            if first_half and start % _INLINE_ADDR_COLUMNS == 0:
                if const_expr(fp4):
                    indices, table = self._cmp_idx, self._cmp_bt
                    length = self._cmp_topk_len(row)
                else:
                    indices, table = self._ori_idx, self._ori_bt
                    length = self._ori_valid_w(row)
                batch = _query_batch(self._cu_q, self._seq, row)
                width = table.shape[1]
                _copy_kv_address_input(self._inline_pages, table, batch * width, width)
                begin = start // _INLINE_ADDR_COLUMNS * _INLINE_ADDR_COLUMNS
                columns = min(_INLINE_ADDR_COLUMNS, length - begin)
                padded = (columns + TILE_N - 1) // TILE_N * TILE_N
                _copy_kv_address_input(
                    self._inline_indices,
                    indices,
                    row * indices.shape[1] + begin,
                    columns,
                )
                offset_words = from_tensor(
                    self._inline_offsets,
                    layout=make_layout((_INLINE_ADDR_COLUMNS,)),
                    dtype=dtypes.uint32,
                    data_format="nd",
                )
                _emit_short_pa_row(
                    self._inline_pages,
                    self._inline_indices,
                    offset_words,
                    columns,
                    padded,
                    page_stride,
                    row_bytes,
                    False,
                )
            offset_tile = (start % _INLINE_ADDR_COLUMNS) // half_tokens
            offsets = tile_slice(
                self._inline_offsets, (1, half_tokens), (0, offset_tile)
            )
            self._gather_raw(
                raw_half,
                storage,
                offsets.view(half_tokens),
                half_tokens,
                row_bytes,
                fp4,
            )
            return
        elif address_table.shape[1] > 1:
            offset_row = row - self._wave_start if const_expr(self.consistent) else row
            mem_copy(
                self.kv_offsets.view(1, half_tokens),
                address_table[offset_row : offset_row + 1, start : start + half_tokens],
            )
        else:
            if const_expr(fp4):
                indices, table = self._cmp_idx, self._cmp_bt
                length = self._cmp_topk_len(row)
            else:
                indices, table = self._ori_idx, self._ori_bt
                length = self._ori_valid_w(row)
            batch = _query_batch(self._cu_q, self._seq, row)
            page_size = dtypes.int64(pool.shape[1])
            for lane in range(half_tokens):
                token = _i64(indices, row, min(start + lane, length - 1))
                page = token // page_size
                in_page = token - page * page_size
                self.kv_offsets[lane] = (
                    _i64(table, batch, page) * page_stride + in_page * row_bytes
                )
        self._gather_raw(
            raw_half, storage, self.kv_offsets, half_tokens, row_bytes, fp4
        )

    @jit
    def _gather_raw(self, raw_half, storage, offsets, half_tokens, row_bytes, fp4):
        aligned = (
            self._cmp_gather_aligned if const_expr(fp4) else self._ori_gather_aligned
        )
        if aligned == 0:
            for token in range(half_tokens):
                address = dtypes.int64(offsets[token])
                mem_copy(
                    raw_half[token : token + 1, 0:row_bytes],
                    storage[address : address + row_bytes,].view(1, row_bytes),
                )
        elif const_expr(fp4):
            if self._cmp_cacheable:
                gather_gm2ub(
                    raw_half,
                    storage,
                    offsets,
                    offset_num=half_tokens,
                    burst_len=row_bytes,
                    dst_stride=_COMBINE_DIM,
                )
            else:
                gather_gm2ub(
                    raw_half,
                    storage,
                    offsets,
                    offset_num=half_tokens,
                    burst_len=row_bytes,
                    dst_stride=_COMBINE_DIM,
                    l2_cache_ctl=4,
                )
        elif self._query_rows < self._batch * _KV_L2_PREFILL_MIN_QUERIES:
            gather_gm2ub(
                raw_half,
                storage,
                offsets,
                offset_num=half_tokens,
                burst_len=row_bytes,
                dst_stride=_COMBINE_DIM,
                l2_cache_ctl=4,
            )
        else:
            gather_gm2ub(
                raw_half,
                storage,
                offsets,
                offset_num=half_tokens,
                burst_len=row_bytes,
                dst_stride=_COMBINE_DIM,
            )

    @jit
    def _dequant_half(self, raw, destination, token_half, feature_half, fp4):
        l1_rows = from_tensor(
            destination,
            layout=make_layout((_KV_FEATURES // 16, self.tile_n * 16)),
            data_format="nd",
        )
        nz = self._v0_out.next_write()
        if const_expr(fp4):
            self._antiquant_vf_fp4_g16(raw, nz, feature_half)
        else:
            self._antiquant_vf_fp8_g32(raw, nz, feature_half)
        shape = (_KV_FEATURES // 16, _TILE_ROWS * 16)
        source = from_tensor(nz, layout=make_layout(shape, stride=(_NZ_CHUNK, 1)))
        mem_copy(tile_slice(l1_rows, shape, (0, token_half)), source)

    @jit
    def stage_antiquant(self, task, raw, destination, token_half, feature_half):
        if const_expr(not self.has_ori):
            self._dequant_half(raw, destination, token_half, feature_half, True)
        elif const_expr(not self.has_cmp):
            self._dequant_half(raw, destination, token_half, feature_half, False)
        elif task.n >= task.ori_tiles:
            self._dequant_half(raw, destination, token_half, feature_half, True)
        else:
            self._dequant_half(raw, destination, token_half, feature_half, False)

    @jit
    def gather_quantized(self, m_seq, tile, half, ori_tiles):
        raw_half = self.raw_kv.next_write()
        row = self._m_idx(m_seq)
        start = tile * self.tile_n + half * (self.tile_n // 2)
        if const_expr(not self.has_ori):
            self._gather_side(
                self._pa_phys_cmp,
                self._cmp_offsets,
                row,
                start,
                raw_half,
                True,
                half == 0,
            )
        elif const_expr(not self.has_cmp):
            self._gather_side(
                self._pa_phys,
                self._ori_offsets,
                row,
                start,
                raw_half,
                False,
                half == 0,
            )
        elif tile >= ori_tiles:
            start = start - ori_tiles * self.tile_n
            self._gather_side(
                self._pa_phys_cmp,
                self._cmp_offsets,
                row,
                start,
                raw_half,
                True,
                half == 0,
            )
        else:
            self._gather_side(
                self._pa_phys,
                self._ori_offsets,
                row,
                start,
                raw_half,
                False,
                half == 0,
            )

    def lse_base(self, row):
        if const_expr(self._lse is None):
            return None
        return row * self.num_heads()

    @jit
    def stage_softmax(self, task, score, p_l1_write):
        vector = self.vector
        if (task.m == 0 and self._s2_start > 0 and task.n == self._s2_start) or (
            task.m == self._last_split_row and task.n == self._joint_cut
        ):
            if task.m == self._last_split_row and task.n == self._joint_cut:
                vector.copy_maximum(task.sum_slot, self._split_max, False)
            vector.reset_partial_sum(task.sum_slot)
        has_sink = self._sinks is not None
        if self.consistent and task.first != 0 and task.n != 0:
            if task.valid == self.tile_n:
                vector.softmax_rest_full(
                    task.sum_slot,
                    task.t,
                    self._scale,
                    True,
                    True,
                    score,
                    vector.p_out,
                    task.valid,
                    False,
                )
            else:
                vector.softmax_rest_full(
                    task.sum_slot,
                    task.t,
                    self._scale,
                    True,
                    False,
                    score,
                    vector.p_out,
                    task.valid,
                    False,
                )
        elif task.valid == self.tile_n:
            if task.n == 0:
                vector.softmax_rest_full(
                    task.sum_slot,
                    task.t,
                    self._scale,
                    True,
                    True,
                    score,
                    vector.p_out,
                    task.valid,
                    has_sink,
                )
            else:
                vector.softmax_rest_full(
                    task.sum_slot,
                    task.t,
                    self._scale,
                    False,
                    True,
                    score,
                    vector.p_out,
                    task.valid,
                    has_sink,
                )
        elif task.n == 0:
            vector.softmax_rest_full(
                task.sum_slot,
                task.t,
                self._scale,
                True,
                False,
                score,
                vector.p_out,
                task.valid,
                has_sink,
            )
        else:
            vector.softmax_rest_full(
                task.sum_slot,
                task.t,
                self._scale,
                False,
                False,
                score,
                vector.p_out,
                task.valid,
                has_sink,
            )
        # Each 16-token NZ panel has a padding row in UB and 64 rows in L1.
        source = vector.p_out.view(self.tile_n // 16, (self.tile_cube_m + 1) * 16)[
            None, 0 : self.tile_cube_m * 16
        ]
        target = from_tensor(
            p_l1_write,
            layout=make_layout((self.tile_n // 16, self.tile_cube_m * 16)),
            data_format="nd",
        )
        mem_copy(target, source)
        if task.m == self._last_split_row and task.n + 1 == self._joint_cut:
            vector.copy_maximum(task.sum_slot, self._split_max, True)

    def next_kv(self, write):
        if const_expr(write):
            return self.matmul.kv_l1[0].next_write(), self.matmul.kv_l1[1].next_write()
        return self.matmul.kv_l1[0].next_read(), self.matmul.kv_l1[1].next_read()

    @jit
    def matmul_qk(self, job, kv_l1):
        self.matmul.bmm1_fanout_q(job, kv_l1)
        self.matmul.store_s(self.qk_ub.next_write())

    @jit
    def cube_pv(self, kv_l1, m_seq, n, first):
        if (m_seq == 0 and self._s2_start > 0 and n == self._s2_start) or (
            m_seq == self._last_split_row and n == self._joint_cut
        ):
            first = 1
        self.matmul.compute_pv_fanout(
            self.p_l1.next_read(), self.result_channel, kv_l1, first
        )

    @jit
    def query_tile_range(self, m_seq, row_count, s2_end):
        if const_expr(self.consistent):
            row = self._m_idx(m_seq)
            part = (self._m_start + m_seq) % self._parts
            span, ori_tiles, ori_parts, tiles, parts = self._consistent_geometry(row)
            begin = (
                part * span
                if part < ori_parts
                else ori_tiles + (part - ori_parts) * span
            )
            end = min(begin + span, ori_tiles if part < ori_parts else tiles)
            if self._has_seqused_q != 0:
                end = end if self._query_valid(row) else begin
            return begin, end
        tiles = self._n_end_rt(self._m_idx(m_seq))
        # Recover the serial running max before the assigned FD interval.
        begin = dtypes.int64(0)
        end = (s2_end if s2_end > 0 else tiles) if m_seq == row_count - 1 else tiles
        return begin, end

    @jit
    def next_query(self, m_seq, row_count, s2_end):
        stop = row_count
        while m_seq < stop:
            begin, end = self.query_tile_range(m_seq, row_count, s2_end)
            stop = m_seq if end > begin else stop
            m_seq = m_seq if end > begin else m_seq + 1
        return m_seq

    def num_heads(self):
        # Preserve the established shape-read sites for sink specializations.
        return self._sinks.shape[1] if self._sinks is not None else self._num_heads

    def query_view(self, m_seq):
        if const_expr(self.full_heads):
            return self._q.view(
                self._q.shape[0] // self.tile_cube_m, self.tile_cube_m, self.tile_d
            )[self._m_idx(m_seq), None, None]
        return self._q.view(self._query_rows, self.num_heads(), self.tile_d)[
            self._m_idx(m_seq), None, None
        ]

    def output_view(self, m_idx):
        if const_expr(self.full_heads):
            return tile_slice(self._out, (self.tile_cube_m, self.tile_d), (m_idx, 0))
        return self._out.view(self._query_rows, self.num_heads(), self.tile_d)[
            m_idx, None, None
        ].view(self.num_heads(), self.tile_d)

    @jit
    def pipeline_cube(self, row_count, s2_end):
        m_seq = self.next_query(dtypes.int64(0), row_count, s2_end)
        job = dtypes.int64(0)
        if m_seq < row_count:
            begin, end = self.query_tile_range(m_seq, row_count, s2_end)
            self.matmul.load_q_wide(self.query_view(m_seq), job, False)
            self.matmul.load_q_wide(self.query_view(m_seq), job, True)
            kv_l1 = self.next_kv(False)
            self.matmul_qk(job, kv_l1)
            active_rows = dtypes.int64(0)
            for row in range(row_count):
                row_begin, row_end = self.query_tile_range(row, row_count, s2_end)
                active_rows += 1 if row_end > row_begin else 0
            for _ in range(active_rows):
                next_m = self.next_query(m_seq + 1, row_count, s2_end)
                if next_m < row_count:
                    self.matmul.load_q_wide(self.query_view(next_m), job + 1, False)
                for n in range(begin, end - 1):
                    previous_kv_l1 = kv_l1
                    kv_l1 = self.next_kv(False)
                    self.matmul_qk(job, kv_l1)
                    self.cube_pv(previous_kv_l1, m_seq, n, 1 if n == begin else 0)

                previous_kv_l1 = kv_l1
                if next_m < row_count:
                    self.matmul.load_q_wide(self.query_view(next_m), job + 1, True)
                    kv_l1 = self.next_kv(False)
                    self.matmul_qk(job + 1, kv_l1)
                self.cube_pv(
                    previous_kv_l1, m_seq, end - 1, 1 if end - begin == 1 else 0
                )
                m_seq = next_m
                job = job + 1
                if m_seq < row_count:
                    begin, end = self.query_tile_range(m_seq, row_count, s2_end)

    @jit
    def consume_pv_half(self, task, half):
        slot = self.result_channel.next_read()
        shape = (self.tile_cube_m, 256)
        self.vector.bind_result(
            tile_slice(slot, shape, (half, 0)),
            tile_slice(slot, shape, (2, 0)),
        )
        self.stage_update(task, self.vector, half)

    @jit
    def run_vector_pipeline_step(self, delay, tick, draining, kv_l1):
        score = self.qk_ub.next_read()
        p_l1_write = self.p_l1.next_write()
        gather = delay.tap(0)
        kv = delay.tap(1)
        softmax = delay.tap(3)
        update = delay.tap(4)
        # Retire the preceding PV while the next probability tile becomes ready.
        if tick >= 4 and update.n >= 0:
            self.consume_pv_half(update, 0)
        if tick >= 3 and softmax.n >= 0:
            self.stage_softmax(softmax, score, p_l1_write)
        if tick >= 4 and update.n >= 0:
            self.consume_pv_half(update, 1)
        if tick >= 1 and kv.n >= 0:
            raw0 = self.raw_kv.next_read()
            raw1 = self.raw_kv.next_read()
            # Make the first two K fragments ready while Vector decodes the last two.
            self.stage_antiquant(kv, raw0, kv_l1[0], 0, 0)
            self.stage_antiquant(kv, raw1, kv_l1[0], 1, 0)
            self.stage_antiquant(kv, raw0, kv_l1[1], 0, 1)
            if not draining:
                self.gather_quantized(gather.m, gather.n, 0, gather.ori_tiles)
            self.stage_antiquant(kv, raw1, kv_l1[1], 1, 1)
            kv_l1 = self.next_kv(True)
        elif not draining:
            self.gather_quantized(gather.m, gather.n, 0, gather.ori_tiles)
        if not draining:
            self.gather_quantized(gather.m, gather.n, 1, gather.ori_tiles)
        delay.advance()
        return kv_l1

    @jit
    def pipeline_vector(self, row_count, s2_end):
        delay = SlotMajorDelayLineGroup()
        tick = dtypes.int64(0)
        job = dtypes.int64(0)
        kv_l1 = self.next_kv(True)
        for m_seq in range(row_count):
            begin, end = self.query_tile_range(m_seq, row_count, s2_end)
            m_idx = self._m_idx(m_seq)
            ori_length = self._ori_valid_w(m_idx)
            ori_tiles = (ori_length + self.tile_n - 1) // self.tile_n
            cmp_length = dtypes.int64(0)
            if const_expr(self.has_cmp):
                cmp_length = self._cmp_topk_len(m_idx)
            for n in range(begin, end):
                valid = min(self.tile_n, ori_length - n * self.tile_n)
                if const_expr(self.has_cmp):
                    if n >= ori_tiles:
                        valid = min(
                            self.tile_n, cmp_length - (n - ori_tiles) * self.tile_n
                        )
                delay.push(
                    m=m_seq,
                    n=n,
                    t=tick,
                    last=1
                    if n == end - 1
                    or (m_seq == self._last_split_row and n + 1 == self._joint_cut)
                    else 0,
                    first=1
                    if n == begin
                    or (m_seq == 0 and n == self._s2_start)
                    or (m_seq == self._last_split_row and n == self._joint_cut)
                    else 0,
                    sum_slot=(job + 1) % 2
                    if m_seq == self._last_split_row
                    and self._joint_cut > 0
                    and n >= self._joint_cut
                    else job % 2,
                    valid=valid,
                    ori_tiles=ori_tiles,
                )
                kv_l1 = self.run_vector_pipeline_step(delay, tick, False, kv_l1)
                tick = tick + 1
            job = job + (1 if end > begin else 0)
        for _ in range(4):
            delay.push(
                m=0, n=-1, t=tick, last=0, first=0, sum_slot=0, valid=0, ori_tiles=0
            )
            kv_l1 = self.run_vector_pipeline_step(delay, tick, True, kv_l1)
            tick = tick + 1

    @jit
    def stage_update(self, task, vector, half):
        exp_idx, sum_idx = task.t % 2, task.sum_slot
        row = self._m_idx(task.m)
        if task.last == 1:
            if const_expr(self.consistent):
                split = True
            else:
                split = (
                    task.m == self._first_split_row or task.m == self._last_split_row
                )
            if split:
                if task.first == 1:
                    vector.update_o(True, True, exp_idx, sum_idx, False)
                else:
                    vector.update_o(False, True, exp_idx, sum_idx, False)
                if const_expr(self.consistent):
                    slot = self._m_start + task.m - self._wave_start * self._parts
                else:
                    part = 1 if task.m != 0 and self._s2_start > 0 else 0
                    slot = self._first_fd + part
                    if (
                        task.m == self._last_split_row
                        and self._joint_cut > 0
                        and task.n >= self._joint_cut
                    ):
                        slot = self._joint_slot
                fd_o, fd_ms = self._fd_workspace_views()
                mem_copy(
                    tile_slice(fd_o, (self.tile_cube_m, 256), (slot, half)),
                    vector.accumulator,
                )
                if const_expr(half == 1):
                    vector.stage_partial_stats(fd_ms, slot, sum_idx)
            else:
                if task.first == 1:
                    vector.update_o(True, True, exp_idx, sum_idx, True)
                else:
                    vector.update_o(False, True, exp_idx, sum_idx, True)
                vector.finalize_o(
                    self.output_view(row),
                    half,
                    sum_idx,
                    lse_gm=self._lse,
                    lse_base=self.lse_base(row),
                )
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
    def _fd_workspace_views(self):
        # FD views are needed only by split-row staging and final reduction.
        blocks = self._ws.shape[0] // WS_BYTES_PER_CORE
        slots = blocks * FD_SLOTS_PER_CORE
        if const_expr(self.consistent):
            slots = self._ws.shape[0] * self._parts
        fd_o0 = dtypes.int64(0)
        ws_f32 = self._ws.view(dtypes.float32)
        if const_expr(self.consistent):
            ws_f32 = ws_f32.view(slots * FD_SLOT_ELEMS)
        fd_o = ws_f32[fd_o0 : fd_o0 + slots * FD_O_ELEMS,].view(slots * N1, D)
        fd_ms0 = fd_o0 + slots * FD_O_ELEMS
        fd_ms = ws_f32[fd_ms0 : fd_ms0 + slots * FD_MS_ELEMS,].view(slots * FD_MS_ELEMS)
        return fd_o, fd_ms


def _get_cube_core_num(device):
    """Return the available 1:1 Cube/Vector block count used by metadata."""
    from ...mixed_quant_sparse_flash_mla import _get_available_core_counts

    cubes, vectors = _get_available_core_counts(device)
    blocks = min(cubes, vectors)
    if not 0 < blocks <= AIC_CORE_MAX_NUM:
        raise ValueError(
            f"Invalid input: core count must be in 1..{AIC_CORE_MAX_NUM}, got {blocks}"
        )
    return blocks


def construct_workspace(metadata):
    # Workspace capacity determines the same launch grid as the metadata.
    ws_bytes = _get_cube_core_num(metadata.device) * WS_BYTES_PER_CORE
    return torch.empty(ws_bytes, dtype=torch.uint8, device=metadata.device)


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
    inline_pa: Constexpr[bool] = False,
):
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
    if const_expr(sinks_gm is not None):
        q_flat = q_gm.view(rows * heads, D)
    else:
        q_flat = q_gm.view(rows, heads, D)
    out_flat = out_gm.view(rows * heads, D)
    sinks_k = None
    if const_expr(sinks_gm is not None):
        sinks_k = sinks_gm.view(1, heads)
    lse_flat = None
    if const_expr(lse_gm is not None):
        lse_flat = lse_gm.view(rows * heads)
    ori_idx_flat = ori_len_flat = None
    if const_expr(ori_kv_gm is not None):
        ori_idx_flat = ori_idx_gm.view(rows, ori_idx_gm.shape[-1])
        ori_len_flat = ori_len_gm.view(rows)
    cmp_idx_flat = cmp_len_flat = None
    if const_expr(cmp_kv_gm is not None):
        cmp_idx_flat = cmp_idx_gm.view(rows, cmp_idx_gm.shape[-1])
        cmp_len_flat = cmp_len_gm.view(rows)
    ori_pool = ori_kv_gm
    cmp_pool = cmp_kv_gm
    if const_expr(layout_kv in ("TND", "TND_FIXED")):
        if const_expr(ori_kv_gm is not None):
            ori_pool = _tnd_pool_view(ori_kv_gm, batch, layout_kv)
        if const_expr(cmp_kv_gm is not None):
            cmp_pool = _tnd_pool_view(cmp_kv_gm, batch, layout_kv)
    tile_m = N1
    op = MqsmlaKernel(
        tile_cube_m=tile_m,
        tile_n=TILE_N,
        has_cmp=(cmp_kv_gm is not None),
        full_heads=(head_bucket == 64),
        has_ori=(ori_kv_gm is not None),
        layout_kv=layout_kv,
        consistent=consistent,
        inline_pa=inline_pa,
    )
    # Each core has two FD staging slots; workspace capacity determines the dynamic launch grid.
    blocks = workspace_gm.shape[0] // WS_BYTES_PER_CORE
    if const_expr(consistent):
        blocks = workspace_gm.shape[0]
    op[blocks](
        out_flat,
        q_flat,
        sinks_k,
        ori_pool,
        ori_offsets,
        workspace_gm,
        cmp_pool,
        cmp_offsets,
        cmp_idx_flat,
        ori_idx_flat,
        cu_seqlens_q,
        lse_flat,
        ori_len_flat,
        cmp_len_flat,
        metadata_gm,
        softmax_scale,
        seqused_q,
        has_seqused_q,
        ori_bt_gm,
        cmp_bt_gm,
        ori_gather_aligned,
        cmp_gather_aligned,
        seq,
    )


def _head_bucket(num_heads):
    return N1 if num_heads == N1 else N1 - 1


@aot.compile_cache
def _compile_ascend960_variant(
    has_cmp,
    has_lse,
    head_bucket=64,
    layout_kv="PA_BBND",
    consistent=False,
    inline_pa=False,
    has_ori=True,
    layout_q="TND",
):
    """Build a dynamic signature for the supplied KV pools and address layout."""
    heads = N1 if head_bucket == N1 else Dim("N1", min=1, max=head_bucket)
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
    paged = layout_kv == "PA_BBND"

    def pool_spec(side, row_bytes):
        if layout_kv in ("TND", "TND_FIXED"):
            return TensorSpec((Dim(side + "_TOKENS"), N2, row_bytes), dtypes.uint8)
        span = Dim(side + "_BS", min=1, max=_MAX_PA_BLOCK_SIZE if paged else None)
        return TensorSpec(
            (Dim(side + "_PAGES") if paged else batch, span, N2, row_bytes),
            dtypes.uint8,
            stride=(Dim(side + "_STRIDE"), row_bytes, row_bytes, 1),
        )

    ori_table_width = Dim("ORI_BT", min=1)
    cmp_table_width = Dim("CMP_BT", min=1)
    ori_slots = Dim("K1", min=1)
    cmp_slots = Dim("K2", min=1)
    # Divisibility lets the kernel recover its runtime launch grid.
    workspace_bytes = Dim(
        "WORKSPACE_BYTES", min=WS_BYTES_PER_CORE, multiple_of=WS_BYTES_PER_CORE
    )
    i32 = dtypes.int32
    # Argument order matches _run_mqsmla, including absent optional tensors.
    specs = (
        TensorSpec((*query_axes, heads, D), dtypes.bfloat16),
        pool_spec("ORI", KV_ROW_BYTES_ORI) if has_ori else None,
        TensorSpec((*query_axes, N2, ori_slots), i32) if has_ori else None,
        (
            TensorSpec((batch, ori_table_width), i32)
            if paged
            else TensorSpec((query_boundaries,), i32)
            if layout_kv == "TND"
            else None
        )
        if has_ori
        else None,
        TensorSpec((*query_axes, N2), i32) if has_ori else None,
        TensorSpec((*query_axes, heads, D), dtypes.bfloat16),
        TensorSpec((heads,), dtypes.float32),
        TensorSpec((query_boundaries,), i32) if layout_q == "TND" else None,
        TensorSpec((Dim("METADATA_SIZE", min=1024),), i32),
        TensorSpec(
            (Dim("CORES", min=1), Dim("FD_BYTES", min=FD_SLOT_ELEMS * 4)), dtypes.uint8
        )
        if consistent
        else TensorSpec((workspace_bytes,), dtypes.uint8),
        pool_spec("CMP", KV_ROW_BYTES_CMP) if has_cmp else None,
        TensorSpec((*query_axes, N2, cmp_slots), i32) if has_cmp else None,
        (
            TensorSpec((batch, cmp_table_width), i32)
            if paged
            else TensorSpec((query_boundaries,), i32)
            if layout_kv == "TND"
            else None
        )
        if has_cmp
        else None,
        TensorSpec((*query_axes, N2), i32) if has_cmp else None,
        TensorSpec(lse_axes, dtypes.float32) if has_lse else None,
        dtypes.float32,
        TensorSpec((Dim("SEQUSED_SIZE", min=1),), i32),
        i32,
        TensorSpec(
            (Dim("ORI_ADDR_ROWS", min=1), Dim("ORI_ADDR_K", min=1)), dtypes.int64
        )
        if has_ori and paged
        else None,
        TensorSpec(
            (Dim("CMP_ADDR_ROWS", min=1), Dim("CMP_ADDR_K", min=1)), dtypes.int64
        )
        if has_cmp and paged
        else None,
        i32,
        i32,
        head_bucket,
        layout_kv,
        consistent,
        inline_pa,
    )
    return cannbotdsl.compile(_run_mqsmla, *specs)


def _mixed_quant_sparse_flash_mla_out(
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
    quant_mode,
    rope_head_dim=None,
    softmax_scale=None,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="TND",
    layout_kv="PA_BBND",
    topk_value_mode=1,
    return_softmax_lse=False,
    key_dtype=None,
    value_dtype=None,
    kv_batch_strides=None,
    out,
    lse,
):
    """Run MQSMLA with zero-copy query views and direct KV layout addressing."""
    # OpKit discovers this source outside the Torch package.
    from ..arch35.mixed_quant_sparse_flash_mla import _batch_consistency_enabled

    from .mixed_quant_sparse_flash_mla_checks import (
        MixedQuantRawInputs,
        mixed_quant_sparse_flash_mla_checker,
    )

    call = MixedQuantRawInputs(
        q=q,
        quant_mode=quant_mode,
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
        rope_head_dim=rope_head_dim,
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
        key_dtype=key_dtype,
        value_dtype=value_dtype,
        kv_batch_strides=kv_batch_strides,
        attention_out=out,
        softmax_lse=lse,
    )
    scale = mixed_quant_sparse_flash_mla_checker.process(call)
    if quant_mode != 4:
        raise NotImplementedError(
            f"Ascend960 DSL kernel for quant_mode={quant_mode} is not implemented"
        )
    layout_q, layout_kv = call.layout_q, call.layout_kv
    has_ori, has_cmp = ori_kv is not None, cmp_kv is not None
    n1 = q.shape[-2]
    ori_gather_aligned = _pa_gather_aligned(ori_kv)
    cmp_gather_aligned = _pa_gather_aligned(cmp_kv)
    rows = q.shape[0] * q.shape[1] if layout_q == "BSND" else q.shape[0]
    consistent = _batch_consistency_enabled()
    if consistent:
        blocks = _get_cube_core_num(metadata.device)
        # Two independently rounded pools need at most 33 logical blocks.
        capacity = min(
            _CONSISTENCY_TARGET_PARTS + 1,
            sum(
                (idx.shape[-1] + TILE_N - 1) // TILE_N
                for idx in (ori_sparse_indices, cmp_sparse_indices)
                if idx is not None
            ),
        )
        workspace = torch.empty(
            (blocks, capacity * FD_SLOT_ELEMS * 4), dtype=torch.uint8, device=q.device
        )
    else:
        workspace = construct_workspace(metadata)
    ori_offsets = cmp_offsets = None
    # The hardware gather accepts signed 32-bit offsets for the short PA path.
    inline_pa = (
        not consistent
        and layout_kv == "PA_BBND"
        and rows >= 256
        and all(
            pool.shape[1] == TILE_N
            and table.shape[1] <= _INLINE_ADDR_PAGE_ENTRIES
            and (pool.shape[0] - 1) * pool.stride(0) + pool.shape[1] * pool.shape[3]
            <= _INLINE_OFFSET_SPAN
            for pool, table in ((ori_kv, ori_block_table), (cmp_kv, cmp_block_table))
            if pool is not None
        )
    )
    if layout_kv == "PA_BBND":
        offset_rows = min(rows, blocks) if consistent else rows
        ori_offsets = _pa_offsets_workspace(
            ori_sparse_indices, ori_block_table, offset_rows, inline_pa
        )
        cmp_offsets = _pa_offsets_workspace(
            cmp_sparse_indices, cmp_block_table, offset_rows, inline_pa
        )
    elif layout_kv == "TND":
        if kv_batch_strides is None:
            ori_block_table = cu_seqlens_ori_kv
            cmp_block_table = cu_seqlens_cmp_kv
        else:
            layout_kv = "TND_FIXED"
    tensors = (
        q,
        ori_kv,
        ori_sparse_indices,
        ori_block_table,
        ori_topk_length,
        out,
        sinks,
        cu_seqlens_q,
        metadata,
        workspace,
        cmp_kv,
        cmp_sparse_indices,
        cmp_block_table,
        cmp_topk_length,
        lse if return_softmax_lse else None,
    )
    compiled = _compile_ascend960_variant(
        has_cmp,
        return_softmax_lse,
        _head_bucket(n1),
        layout_kv,
        consistent,
        inline_pa,
        has_ori,
        layout_q,
    )
    # AOT fixes absent Tensor parameters at compile time and removes them from
    # the runtime signature. Remaining Tensor arguments keep their order.
    args = (
        *(tensor for tensor in tensors if tensor is not None),
        scale,
        # Reuse an existing int32 descriptor for the unread optional slot.
        seqused_q if seqused_q is not None else metadata,
        int(seqused_q is not None),
        *(offsets for offsets in (ori_offsets, cmp_offsets) if offsets is not None),
        ori_gather_aligned,
        cmp_gather_aligned,
    )
    compiled(*args)


def _pa_gather_aligned(pool):
    return int(
        pool is not None
        and pool.data_ptr() % _GATHER_ALIGNMENT == 0
        and pool.stride(0) % _GATHER_ALIGNMENT == 0
    )


def _pa_offsets_workspace(indices, block_table, rows, inline_pa=False):
    if indices is None:
        return None
    if inline_pa or block_table.shape[1] > _ADDR_PAGE_ENTRIES:
        # A one-column descriptor selects inline/scalar address generation.
        return torch.empty((1, 1), dtype=torch.int64, device=indices.device)
    columns = (indices.shape[-1] + TILE_N - 1) // TILE_N * TILE_N
    return torch.empty((rows, columns), dtype=torch.int64, device=indices.device)


def mixed_quant_sparse_flash_mla(
    q,
    quant_mode,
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
    rope_head_dim=None,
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
    key_dtype=None,
    value_dtype=None,
):
    """Execute the mode-4 Torch API with packed FP8 ORI and FP4 CMP KV."""
    from .mixed_quant_sparse_flash_mla_checks import (
        check_query_from_wrapper,
        normalize_layouts,
        softmax_lse_shape,
    )

    layout_q, layout_kv = normalize_layouts(layout_q, layout_kv)
    check_query_from_wrapper(q, layout_q)
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    lse_shape = softmax_lse_shape(q, layout_q) if return_softmax_lse else (0,)
    lse = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
    _mixed_quant_sparse_flash_mla_out(
        q,
        quant_mode=quant_mode,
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
        rope_head_dim=rope_head_dim,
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
        key_dtype=key_dtype,
        value_dtype=value_dtype,
        out=out,
        lse=lse,
    )
    return out, lse


def _variant_calls():
    for layouts, head_bucket, has_lse, pools in product(
        (
            ("BSND", "PA_BBND"),
            ("BSND", "BSND"),
            ("TND", "PA_BBND"),
            ("TND", "TND"),
            ("TND", "TND_FIXED"),
        ),
        (N1, N1 - 1),
        (True, False),
        ((True, True), (True, False), (False, True)),
    ):
        has_ori, has_cmp = pools
        layout_q, layout_kv = layouts
        args = (has_cmp, has_lse, head_bucket, layout_kv)
        for consistent in (False, True):
            yield (*args, consistent, False, has_ori, layout_q)
        if layout_kv == "PA_BBND":
            yield (*args, False, True, has_ori, layout_q)


@aot.export("mixed_quant_sparse_flash_mla_ascend960_dsl")
def export_mqsmla():
    """Compile the supported configurations for AOT publication."""
    for args in _variant_calls():
        _compile_ascend960_variant(*args)
