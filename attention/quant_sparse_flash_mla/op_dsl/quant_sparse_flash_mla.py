# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""QSMLA on dav-9201. One AIV consumes all Cube rows in a head group."""

from collections import namedtuple
from importlib import import_module
from itertools import product

import cannbotdsl as dsl
from cannbotdsl import (
    Constexpr,
    Dim,
    MemLoc,
    Tensor,
    TensorSpec,
    aot,
    dtypes,
    from_tensor,
    host,
    is_aic,
    make_layout,
)
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg
from cannbotdsl.ops.arch import get_block_idx, is_aiv
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.sync import global_sync_all, onchip_rewind, vec_sync_all
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice

_paged = import_module(
    f"{__package__}.paged_attention" if __package__ else "paged_attention"
)


_fa_range = _paged._fa_range
_fa_tiles = _paged._fa_tiles
_batch_for_row = _paged._batch_for_row
_publish_gathered_kv = _paged._publish_gathered_kv
_span = _paged._span

DIM = 512
_MAX_PAGE_STRIDE = (1 << 31) - 1
TILE = 128
PV_COLUMNS = 256
LANES = 64
PART_WIDTH = DIM + 2 * LANES
BC_SLOTS = 33
FAST_ROWS = 1 << 6


# Keep the Native argument order shared by the GM bindings and kernel schedules.
_AttentionBuffers = namedtuple(
    "_AttentionBuffers",
    (
        # Cache inputs and sparsity
        "q",
        "ori_kv",
        "cmp_kv",
        "ori_block_table",
        "cmp_block_table",
        "ori_sparse_indices",
        "cmp_sparse_indices",
        "ori_topk_length",
        "cmp_topk_length",
        # Outputs, scheduling metadata and scratch
        "out",
        "lse",
        "metadata",
        "workspace",
    ),
)
_LaunchTensors = namedtuple(
    "_LaunchTensors",
    (
        *_AttentionBuffers._fields,
        # Sequence lengths
        "cu_seqlens_q",
        "cu_seqlens_ori_kv",
        "cu_seqlens_cmp_kv",
        "seqused_q",
        "seqused_ori_kv",
        "seqused_cmp_kv",
        "cmp_residual_kv",
        # Scales and sinks
        "q_descale",
        "ori_kv_descale",
        "cmp_kv_descale",
        "input_sinks",
    ),
)
_KernelInputs = namedtuple(
    "_KernelInputs",
    (
        *_LaunchTensors._fields,
        # Core and page geometry
        "workers",
        "ori_page_size",
        "cmp_page_size",
        "ori_page_stride",
        "cmp_page_stride",
        # Attention parameters
        "cmp_ratio",
        "ori_mask_mode",
        "cmp_mask_mode",
        "ori_win_left",
        "ori_win_right",
        "flags",
        "softmax_scale",
        # Sequence bounds and dispatch
        "q_capacity",
        "ori_capacity",
        "cmp_capacity",
        "prep_flags",
        "batch",
    ),
)
_RowBounds = namedtuple("_RowBounds", "first last limit width ori_blocks count cmp_n")
_BatchSpans = namedtuple(
    "_BatchSpans", "base physical used obase ori_len cbase cmp_len tail"
)


@jit
def _bounds(inputs, spans, pos, row):
    used_q, ori_len, cmp_len, residual_len = (
        spans.used,
        spans.ori_len,
        spans.cmp_len,
        spans.tail,
    )
    oi, ci, ol, cl = (
        inputs.ori_sparse_indices,
        inputs.cmp_sparse_indices,
        inputs.ori_topk_length,
        inputs.cmp_topk_length,
    )
    ratio, omask, cmask = inputs.cmp_ratio, inputs.ori_mask_mode, inputs.cmp_mask_mode
    left, right, flags = inputs.ori_win_left, inputs.ori_win_right, inputs.flags
    first, last = _paged._ori_window(ori_len, used_q, pos, omask, left, right)
    limit = _paged._cmp_visible(cmp_len, used_q, pos, residual_len, ratio, cmask)
    ori_n, cmp_n = max(0, last - first), limit
    if (flags & 1) != 0:
        ori_n = min(ori_n, oi.shape[1])
        if omask == 0 and (flags & 4) != 0:
            ori_n = min(ori_n, ol[row])
    if (flags & 2) != 0:
        cmp_n = min(cmp_n, ci.shape[1])
        if cmask == 0 and (flags & 8) != 0:
            cmp_n = min(cmp_n, cl[row])
    width = dtypes.int64(TILE)
    if (flags & 32) != 0:
        width = max(1, (ori_n + cmp_n + 32 * TILE - 1) // (32 * TILE)) * TILE
    ori_blocks = (ori_n + width - 1) // width
    count = ori_blocks + (cmp_n + width - 1) // width
    return _RowBounds(first, last, limit, width, ori_blocks, count, cmp_n)


@jit
def _bc_group(metadata, workers, b, pos):
    group = 0
    for v in range(workers):
        base = 9 * workers + v * 8
        if metadata[base] != 0 and metadata[base + 5] == 0:
            bn, query = metadata[base + 1], metadata[base + 2]
            if bn < b or (bn == b and query < pos):
                group += 1
    return group


@jit
def _reset_partial(state, acc):
    with vf(mode="simd"):
        mask = reg.full_mask(elem_bits=32)
        reg.vstore(
            state,
            0,
            reg.vreinterpret(reg.vdups(0xFF800000, dtypes.uint32), dtypes.float32),
            mask,
        )
        reg.vstore(state, LANES, reg.vdups(1.0, dtypes.float32), mask)
        for i in range_constexpr(DIM // LANES):
            reg.vstore(acc, i * LANES, reg.vdups(0.0, dtypes.float32), mask)


@jit
def _merge_partial(state, acc, other, pv):
    # State holds unnormalized PV at 16x scale, so only the exponential
    # rescaling is needed for the numerator. Divide once before BF16 packing.
    with vf(mode="simd"):
        mask = reg.full_mask(elem_bits=32)
        m, n = reg.vload(state, 0), reg.vload(other, 0)
        maximum = reg.vmax(m, n, mask=mask)
        a, b = reg.vexp_sub(m, maximum, mask=mask), reg.vexp_sub(n, maximum, mask=mask)
        total = reg.vadd(
            reg.vmul(reg.vload(state, LANES), a, mask=mask),
            reg.vmul(reg.vload(other, LANES), b, mask=mask),
            mask=mask,
        )
        for i in range_constexpr(DIM // LANES):
            previous = reg.vmul(reg.vload(acc, i * LANES), a, mask=mask)
            current = reg.vmul(reg.vload(pv, i * LANES), b, mask=mask)
            reg.vstore(acc, i * LANES, reg.vadd(previous, current, mask=mask), mask)
        reg.vstore(state, 0, maximum, mask)
        reg.vstore(state, LANES, total, mask)


@jit
def _store_row(acc, state, output):
    with vf(mode="simd"):
        mask = reg.full_mask(elem_bits=32)
        divisor = reg.vload(state, LANES)
        for i in range_constexpr(DIM // LANES):
            value = reg.vdiv(
                reg.vload(acc, i * LANES), divisor, mask=mask, precision_mode=True
            )
            packed = reg.vcast(
                reg.vmuls(value, 0.0625, mask=mask),
                dtypes.bfloat16,
                mask=mask,
                rounding=reg.RoundingMode.RNA,
            )
            reg.vstore_pack(
                output, i * LANES, packed, mask, pack_mode=reg.PackMode.B32_TO_B16
            )


@jit
def _write_lse(state, valid):
    with vf(mode="simd"):
        mask = reg.full_mask(elem_bits=32)
        value = reg.vdups(0.0, dtypes.float32)
        if valid:
            value = reg.vadd(
                reg.vload(state, 0),
                reg.vlog(reg.vload(state, LANES), mask=mask),
                mask=mask,
            )
        reg.vstore(state, 0, value, mask)


@jit
def _finish(out_flat, output, lse, offset, state, acc, valid, has_lse: Constexpr[bool]):
    _store_row(acc, state, output.view(DIM))
    vec_sync_all()
    mem_copy(out_flat[offset : offset + 1, None], output)
    if const_expr(has_lse):
        _write_lse(state, valid)
        vec_sync_all()
        mem_copy(lse[offset : offset + 1], state[0:1])
    # Output and LSE staging are reused for the next head on this core.
    vec_sync_all()


@jit
def _reduce_split(
    inputs, has_ori: Constexpr[bool], has_cmp: Constexpr[bool], has_lse: Constexpr[bool]
):
    v = get_block_idx()
    fd = 9 * inputs.workers + 8 * v
    if inputs.metadata[fd] != 0:
        b, pos = inputs.metadata[fd + 1], inputs.metadata[fd + 2]
        spans = _batch_spans(inputs, b, has_ori, has_cmp)
        row = spans.base + pos
        valid = pos < spans.used
        heads = inputs.out.shape[1]
        out_flat = inputs.out.view(inputs.out.shape[0] * heads, DIM)
        slot, count = (
            dtypes.int64(inputs.metadata[fd + 3]),
            dtypes.int64(inputs.metadata[fd + 4]),
        )
        if not valid:
            count = dtypes.int64(0)
        elif (inputs.flags & 32) != 0:
            group = _bc_group(inputs.metadata, inputs.workers, b, pos)
            slot = dtypes.int64(group) * BC_SLOTS
            count = _bounds(inputs, spans, pos, row).count
        _merge_split_heads(
            (fd, count, slot),
            (out_flat, inputs.lse),
            inputs.metadata,
            heads,
            inputs.workspace,
            valid,
            has_lse,
            row,
        )


@jit
def _merge_split_heads(
    task, outputs, metadata, heads, work, valid, has_lse: Constexpr[bool], row
):
    fd, count, slot = task
    out_flat, lse = outputs
    state = Buffer(MemLoc.UB, dtypes.float32, make_layout((2 * LANES,)))
    acc = Buffer(MemLoc.UB, dtypes.float32, make_layout((DIM,)))
    other = Buffer(MemLoc.UB, dtypes.float32, make_layout((2 * LANES,)))
    pv = Buffer(MemLoc.UB, dtypes.float32, make_layout((DIM,)))
    output = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, DIM)))
    for head in range(metadata[fd + 5], metadata[fd + 5] + metadata[fd + 6]):
        _reset_partial(state, acc)
        for part in range(count):
            start = ((slot + part) * heads + head) * PART_WIDTH
            mem_copy(other, work[start : start + 2 * LANES])
            mem_copy(pv, work[start + 2 * LANES : start + PART_WIDTH])
            vec_sync_all()
            if other[0] >= -3.4028234663852886e38:
                _merge_partial(state, acc, other, pv)
                vec_sync_all()
        _finish(out_flat, output, lse, row * heads + head, state, acc, valid, has_lse)


@jit
def _batch_spans(inputs, b, has_ori: Constexpr[bool], has_cmp: Constexpr[bool]):
    pq, po, pc = inputs.cu_seqlens_q, inputs.cu_seqlens_ori_kv, inputs.cu_seqlens_cmp_kv
    uq, uo, uc = inputs.seqused_q, inputs.seqused_ori_kv, inputs.seqused_cmp_kv
    qcap, ocap, ccap = inputs.q_capacity, inputs.ori_capacity, inputs.cmp_capacity
    flags, residual = inputs.prep_flags, inputs.cmp_residual_kv
    base, physical, used = _span(b, qcap, pq, uq, flags & 1)
    obase, ori_len = dtypes.int64(0), dtypes.int64(0)
    cbase, cmp_len = dtypes.int64(0), dtypes.int64(0)
    if const_expr(has_ori):
        obase, _, ori_len = _span(b, ocap, po, uo, flags & 2)
    if const_expr(has_cmp):
        cbase, _, cmp_len = _span(b, ccap, pc, uc, flags & 4)
    tail = dtypes.int64(0)
    if (flags & 16) != 0:
        tail = dtypes.int64(residual[b])
    return _BatchSpans(base, physical, used, obase, ori_len, cbase, cmp_len, tail)


class GeneralWholeRowAttention:
    """Keep one query/head group's state across bounded ORI and CMP tiles."""

    def __init__(
        self, has_ori, has_cmp, has_lse, wide_heads, tile_heads, paged, serial
    ):
        self.serial = serial
        self.has_ori = has_ori
        self.paged = paged
        self.has_cmp = has_cmp
        self.has_lse = has_lse
        self.wide_heads = wide_heads
        self.tile_heads = tile_heads

    def _allocate(self):
        byte, hif, fp = dtypes.uint8, dtypes.hifloat8, dtypes.float32
        scratch = self._allocate_kv(byte)
        self._allocate_pipeline(byte, hif, fp)
        # Two rescale vectors keep the previous softmax live until its PV update.
        self.stats = Buffer(MemLoc.UB, fp, make_layout((4 * LANES,)))
        self.acc = Buffer(MemLoc.UB, fp, make_layout((self.tile_heads, DIM)))
        self.bc_stats = Buffer(MemLoc.UB, fp, make_layout((2 * LANES,)))
        if self.tile_heads == 32:
            # Sparse batch-consistency keeps the merged numerator live across gathers.
            self.bc_acc = Buffer(MemLoc.UB, fp, make_layout((self.tile_heads, DIM)))
        else:
            # The 64-head batch-consistency route is dense on both sides.
            self.bc_acc = from_tensor(
                scratch, dtype=fp, layout=make_layout((self.tile_heads, DIM))
            )
        # Write BF16 into the allocation opposite the live FP32 numerator.
        self.out_from_acc = from_tensor(
            self.acc, dtype=dtypes.bfloat16, layout=make_layout((self.tile_heads, DIM))
        )
        self.out_from_scratch = from_tensor(
            scratch, dtype=dtypes.bfloat16, layout=make_layout((self.tile_heads, DIM))
        )
        if self.has_lse:
            self.lse = Buffer(MemLoc.UB, fp, make_layout((LANES,)))
        self.partial = Buffer(MemLoc.UB, fp, make_layout((2 * LANES,)))

    def _allocate_kv(self, byte):
        self.query = Buffer(
            MemLoc.L1, byte, make_layout((self.tile_heads, DIM)), data_format="nz"
        )
        self.dense0 = RingBuffer(
            MemLoc.L1, byte, make_layout((TILE, DIM)), depth=1, data_format="nz"
        )
        if not self.serial:
            self.dense1 = RingBuffer(
                MemLoc.L1, byte, make_layout((TILE, DIM)), depth=1, data_format="nz"
            )
            self.dense2 = RingBuffer(
                MemLoc.L1, byte, make_layout((TILE, DIM)), depth=1, data_format="nz"
            )
        gather_input_bytes = TILE * DIM
        scratch_bytes = gather_input_bytes + (TILE + 1) * DIM
        scratch = Buffer(MemLoc.UB, byte, make_layout((scratch_bytes,)))
        self.gather_offsets = Buffer(MemLoc.UB, dtypes.int64, make_layout((TILE,)))
        self.gather_in = scratch[0:gather_input_bytes].view(TILE, DIM)
        self.gather_nz = scratch[gather_input_bytes:scratch_bytes].view(
            DIM // 32, (TILE + 1) * 32
        )
        self.sparse0 = RingBuffer(
            MemLoc.L1, byte, make_layout((TILE, DIM)), depth=1, data_format="nz"
        )
        if not self.serial:
            self.sparse1 = RingBuffer(
                MemLoc.L1, byte, make_layout((TILE, DIM)), depth=1, data_format="nz"
            )
            self.sparse2 = RingBuffer(
                MemLoc.L1, byte, make_layout((TILE, DIM)), depth=1, data_format="nz"
            )
        return scratch

    def _allocate_pipeline(self, byte, hif, fp):
        self.p = RingBuffer(
            MemLoc.L1,
            byte,
            make_layout((self.tile_heads, TILE)),
            depth=2,
            data_format="nz",
        )
        self.a = RingBuffer(
            MemLoc.L0A,
            hif,
            make_layout((self.tile_heads, TILE)),
            depth=2,
            data_format="nz",
        )
        self.b = RingBuffer(
            MemLoc.L0B, hif, make_layout((PV_COLUMNS, TILE)), depth=2, data_format="nz"
        )
        self.l0s = Buffer(MemLoc.L0C, fp, make_layout((self.tile_heads, TILE)))
        self.l0v = Buffer(MemLoc.L0C, fp, make_layout((self.tile_heads, PV_COLUMNS)))
        self.score = RingBuffer(
            MemLoc.UB, fp, make_layout((self.tile_heads, TILE)), depth=1
        )
        self.product = RingBuffer(
            MemLoc.UB, fp, make_layout((self.tile_heads, PV_COLUMNS)), depth=1
        )
        self.packed = Buffer(
            MemLoc.UB, byte, make_layout((TILE // 32, self.tile_heads * 32))
        )

    @jit
    def _reset(self, stats, acc, sinks, head, live, use_sink):
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=32)
            reg.vstore(
                stats,
                0,
                reg.vreinterpret(reg.vdups(0xFF800000, dtypes.uint32), dtypes.float32),
                m,
            )
            reg.vstore(stats, LANES, reg.vdups(1.0, dtypes.float32), m)
            for chunk in range(self.tile_heads * DIM // LANES):
                reg.vstore(acc, chunk * LANES, reg.vdups(0.0, dtypes.float32), m)
        if use_sink:
            mem_copy(stats[0:live], sinks[head : head + live])

    @jit
    def _qk(self, kv_tile, count):
        q = from_tensor(self.query, dtype=dtypes.hifloat8)
        kv = from_tensor(kv_tile, dtype=dtypes.hifloat8)
        n = LANES if count <= LANES else TILE
        score = from_tensor(self.l0s, layout=make_layout((self.tile_heads, n)))
        for k in range_constexpr(DIM // TILE):
            a = self.a.next_write()
            b = from_tensor(self.b.next_write(), layout=make_layout((n, TILE)))
            mem_copy(a, tile_slice(q, (self.tile_heads, TILE), (0, k)))
            mem_copy(b, tile_slice(kv, (TILE, TILE), (0, k))[0:n, None])
            matmul(
                score, a, b, init=(k == 0), unit_flag=3 if k == DIM // TILE - 1 else 2
            )
        mem_copy(self.score.next_write()[None, 0:n], score, copy_options(unit_flag=3))

    @jit
    def _softmax(
        self,
        live,
        count,
        scale,
        width: Constexpr[int],
        alpha_offset: Constexpr[int],
        full: Constexpr[bool],
    ):
        score = self.score.next_read()
        packed = self.packed.view(self.tile_heads * TILE)
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=32)
            bytes64, _ = reg.update_mask(64, elem_bits=8)
            lane = reg.varange(0, dtypes.int32)
            pad0 = reg.vges(lane, dtypes.int32(count), mask=m)
            pad1 = reg.vges(lane, dtypes.int32(count - LANES), mask=m)
            minus_inf = reg.vreinterpret(
                reg.vdups(0xFF800000, dtypes.uint32), dtypes.float32
            )
            for h in range(live):
                x = reg.vmuls(reg.vload(score, h * TILE), scale, mask=m)
                if const_expr(not full):
                    x = reg.vselect(minus_inf, x, cond_mask=pad0)
                y = minus_inf
                if const_expr(width > LANES):
                    y = reg.vmuls(reg.vload(score, h * TILE + LANES), scale, mask=m)
                    if const_expr(not full):
                        y = reg.vselect(minus_inf, y, cond_mask=pad1)
                x, y = self._update_softmax_stats(h, m, x, y, alpha_offset)
                self._pack_probabilities(width, x, y, m, packed, h, bytes64)
        p_l1 = self.p.next_write()
        dst = from_tensor(
            p_l1,
            layout=make_layout((TILE // 32, self.tile_heads * 32)),
            data_format="nd",
        )
        mem_copy(dst[0 : width // 32, None], self.packed[0 : width // 32, None])

    @jit
    def _pack_probabilities(self, width: Constexpr[int], x, y, m, packed, h, bytes64):
        for half in range_constexpr(width // LANES):
            w = x if half == 0 else y
            p = reg.vcast(
                reg.vmuls(w, 16.0, mask=m),
                dtypes.hifloat8,
                rounding=reg.RoundingMode.RNA,
                reg_layout=reg.RegLayout.ZERO,
                mask=m,
            )
            bits = reg.vreinterpret_lanes(p, dtypes.uint32)
            u8 = reg.vpack(
                reg.vpack(bits, dtypes.uint16, part="lower"),
                dtypes.uint8,
                part="lower",
            )
            reg.vstore_strided(
                packed,
                h * 32 + half * LANES * self.tile_heads,
                u8,
                bytes64,
                block_stride=self.tile_heads,
                repeat_stride=0,
            )

    @jit
    def _update_softmax_stats(self, h, m, x, y, alpha_offset: Constexpr[int]):
        old = reg.vload_broadcast(self.stats, h)
        maximum = reg.vmax(
            old,
            reg.vdup(reg.vreduce_max(reg.vmax(x, y, mask=m), mask=m), mask=m),
            mask=m,
        )
        alpha = reg.vexp_sub(old, maximum, mask=m)
        x, y = (
            reg.vexp_sub(x, maximum, mask=m),
            reg.vexp_sub(y, maximum, mask=m),
        )
        subtotal = reg.vdup(reg.vreduce_sum(reg.vadd(x, y, mask=m), mask=m), mask=m)
        total = reg.vadd(
            reg.vmul(reg.vload_broadcast(self.stats, LANES + h), alpha, mask=m),
            subtotal,
            mask=m,
        )
        reg.vstore_first(self.stats, h, maximum)
        reg.vstore_first(self.stats, LANES + h, total)
        reg.vstore_first(self.stats, 2 * LANES + alpha_offset + h, alpha)
        return x, y

    @jit
    def _softmax_tile(self, live, count, scale, alpha_offset: Constexpr[int]):
        if count == TILE:
            self._softmax(live, count, scale, TILE, alpha_offset, True)
        elif count <= LANES:
            self._softmax(live, count, scale, LANES, alpha_offset, False)
        else:
            self._softmax(live, count, scale, TILE, alpha_offset, False)

    @jit
    def _pv(self, kv_tile, count):
        kv = from_tensor(kv_tile, dtype=dtypes.hifloat8)
        probs = from_tensor(self.p.next_read(), dtype=dtypes.hifloat8)
        a = from_tensor(
            self.a.next_write(), layout=make_layout((self.tile_heads, count))
        )
        mem_copy(a, probs[None, 0:count])
        for col in range_constexpr(DIM // PV_COLUMNS):
            b = from_tensor(
                self.b.next_write(), layout=make_layout((PV_COLUMNS, count))
            )
            v = tile_slice(kv, (TILE, PV_COLUMNS), (0, col))[0:count, None]
            mem_copy(b, v.permute(1, 0))
            matmul(self.l0v, a, b, init=True, unit_flag=3)
            mem_copy(self.product.next_write(), self.l0v, copy_options(unit_flag=3))

    @jit
    def _update(self, live, tick, scale, first_scale, alpha_offset: Constexpr[int]):
        for col in range_constexpr(DIM // PV_COLUMNS):
            pv = self.product.next_read()
            with vf(mode="simd"):
                m = reg.full_mask(elem_bits=32)
                for h in range(live):
                    alpha = reg.vload_broadcast(
                        self.stats, 2 * LANES + alpha_offset + h
                    )
                    for i in range_constexpr(PV_COLUMNS // LANES):
                        offset = h * DIM + col * PV_COLUMNS + i * LANES
                        result = reg.vload(pv, h * PV_COLUMNS + i * LANES)
                        if tick > 0:
                            previous = reg.vload(self.acc, offset)
                            if tick == 1:
                                previous = reg.vmuls(previous, first_scale, mask=m)
                            result = reg.vadd(
                                reg.vmul(previous, alpha, mask=m),
                                reg.vmuls(result, scale, mask=m),
                                mask=m,
                            )
                        reg.vstore(self.acc, offset, result, m)

    @jit
    def _full_page256_offsets(
        self, cache, table, indices, batch, row, pos, first, stop
    ):
        # A full block can use vector page lookup when every input and physical page is valid.
        words = from_tensor(
            self.gather_in, dtype=dtypes.int32, layout=make_layout((TILE * DIM // 4,))
        )
        pages, tokens, bounds = (
            words[0:1024],
            words[1024 : 1024 + TILE],
            words[1152:1160],
        )
        mem_copy(tokens, indices[row, pos : pos + TILE].view(TILE))
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=32)
            x, y = reg.vload(tokens, 0), reg.vload(tokens, LANES)
            reg.vstore_first(bounds, 0, reg.vreduce_min(reg.vmin(x, y, mask=m), mask=m))
            reg.vstore_first(bounds, 1, reg.vreduce_max(reg.vmax(x, y, mask=m), mask=m))
        valid = dtypes.int64(0)
        if self._within_page_table(bounds, first, stop, table):
            mem_copy(pages[0 : table.shape[1]], table[batch, None].view(table.shape[1]))
            self._translate_full_page(tokens, pages, bounds)
            if min(bounds[2], bounds[4]) >= 0 and max(
                bounds[3], bounds[5]
            ) < cache.shape[0] // (256 * DIM):
                valid = dtypes.int64(TILE)
        return valid

    @jit
    def _translate_full_page(self, tokens, pages, bounds):
        offsets = from_tensor(
            self.gather_offsets,
            dtype=dtypes.uint32,
            layout=make_layout((2 * TILE,)),
        )
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=32)
            for part in range_constexpr(TILE // LANES):
                idx = reg.vreinterpret(reg.vload(tokens, part * LANES), dtypes.uint32)
                phys = reg.vgather(pages, reg.vshr(idx, 8, mask=m), mask=m)
                reg.vstore_first(bounds, 2 + 2 * part, reg.vreduce_min(phys, mask=m))
                reg.vstore_first(bounds, 3 + 2 * part, reg.vreduce_max(phys, mask=m))
                page_id = reg.vreinterpret(phys, dtypes.uint32)
                inner = reg.vbitwise_and(idx, reg.vdups(255, dtypes.uint32), mask=m)
                low = reg.vadd(
                    reg.vshl(page_id, 17, mask=m),
                    reg.vshl(inner, 9, mask=m),
                    mask=m,
                )
                high = reg.vshr(page_id, 15, mask=m)
                a, b = reg.vinterleave(low, high)
                reg.vstore(offsets, 2 * part * LANES, a, m)
                reg.vstore(offsets, (2 * part + 1) * LANES, b, m)

    @jit
    def _within_page_table(self, bounds, first, stop, table):
        return (
            bounds[0] >= 0
            and bounds[0] >= first
            and bounds[1] < stop
            and bounds[1] // 256 < table.shape[1]
        )

    @jit
    def _compact_page256(self, page, pitch, table):
        return (
            const_expr(self.paged)
            and page == 256
            and pitch == 256 * DIM
            and table.shape[1] <= 1024
        )

    @jit
    def _next_kv(
        self,
        source,
        layout,
        window,
        selection,
        cursor,
        bank,
        sparse: Constexpr[bool],
        cube: Constexpr[bool],
    ):
        cache, table, indices = source
        batch, row, base, page, pitch = layout
        first, stop = window

        pos, end, selected = cursor
        count = dtypes.int64(0)
        if const_expr(sparse):
            pos, selected, count = self._next_sparse_kv(
                source,
                layout,
                window,
                selection,
                (pos, end, selected),
                cube,
                count,
                bank,
            )
        else:
            if pos < end:
                if const_expr(cube):
                    pos, count = _paged._dense_tile(
                        (cache, table),
                        (batch, base, page, pitch),
                        (first, pos, end),
                        bank.next_write(),
                        True,
                        self.paged,
                    )
                    if count == 0:
                        # Balance a reservation whose entire remaining page range was invalid.
                        bank.next_read()
                else:
                    pos, count = _paged._dense_tile(
                        (cache, table),
                        (batch, base, page, pitch),
                        (first, pos, end),
                        cache,
                        False,
                        self.paged,
                    )
        return pos, selected, count

    @jit
    def _scan_indices(
        self, source, layout, window, selection, cursor, count, cube: Constexpr[bool]
    ):
        cache, table, indices = source
        batch, row, base, page, pitch = layout
        first, stop = window
        lo, hi = selection
        pos, end, selected = cursor
        while pos < end and selected < hi and count < TILE:
            token = dtypes.int64(indices[row, pos])
            pos += 1
            if token == -1:
                pos = end
            elif token >= first and token < stop:
                if selected >= lo:
                    at = _paged._kv_address(
                        table, batch, base, token, page, pitch, self.paged
                    )
                    if at >= 0 and at + DIM <= cache.shape[0]:
                        if const_expr(not cube):
                            self.gather_offsets[count] = at
                        count += 1
                selected += 1
        return pos, selected, count

    @jit
    def _next_sparse_kv(
        self,
        source,
        layout,
        window,
        selection,
        cursor,
        cube: Constexpr[bool],
        count,
        bank,
    ):
        cache, table, indices = source
        batch, row, base, page, pitch = layout
        first, stop = window
        lo, hi = selection
        pos, end, selected = cursor
        if const_expr(not cube):
            if self._compact_page256(page, pitch, table):
                if pos + TILE <= end and selected >= lo and selected + TILE <= hi:
                    count = self._full_page256_offsets(
                        cache, table, indices, batch, row, pos, first, stop
                    )
                    pos += count
                    selected += count
        pos, selected, count = self._scan_indices(
            source, layout, window, selection, (pos, end, selected), count, cube
        )
        if const_expr(not cube):
            if count > 0:
                vec_sync_all()
                _paged._gather_rows(self.gather_in, cache, self.gather_offsets, count)
                _publish_gathered_kv(self.gather_in, self.gather_nz, bank, count, TILE)
        return pos, selected, count

    @jit
    def _finish_cube_tiles(
        self,
        source,
        layout,
        window,
        selection,
        cursor,
        banks,
        first_tile,
        tick,
        sparse: Constexpr[bool],
    ):
        bank1, bank2 = banks
        k0, n0, n1 = first_tile
        k1 = bank1.next_read()
        self._qk(k1, n1)
        pos, selected, n2 = self._next_kv(
            source, layout, window, selection, cursor, bank2, sparse, True
        )
        self._pv(k0, n0)
        if n2 > 0:
            k2 = bank2.next_read()
            self._qk(k2, n2)
            self._pv(k1, n1)
            self._pv(k2, n2)
            tick += 3
        else:
            self._pv(k1, n1)
            tick += 2

        return pos, selected, tick

    @jit
    def _staggered_banks(self, sparse: Constexpr[bool]):
        if const_expr(sparse):
            return self.sparse0, self.sparse1, self.sparse2
        return self.dense0, self.dense1, self.dense2

    # Advance QK ahead of PV within the three independently owned KV banks.
    @jit
    def _staggered_side_cube(
        self,
        source,
        layout,
        window,
        selection,
        positions,
        state,
        scales,
        sparse: Constexpr[bool],
    ):
        _, hi = selection
        pos, end = positions
        _, tick, first_scale = state
        _, dv = scales
        bank0, bank1, bank2 = self._staggered_banks(sparse)
        selected = dtypes.int64(0)
        while pos < end and selected < hi:
            pos, selected, n0 = self._next_kv(
                source,
                layout,
                window,
                selection,
                (pos, end, selected),
                bank0,
                sparse,
                True,
            )
            if n0 > 0:
                if tick == 0:
                    first_scale = dv
                k0 = bank0.next_read()
                self._qk(k0, n0)
                pos, selected, n1 = self._next_kv(
                    source,
                    layout,
                    window,
                    selection,
                    (pos, end, selected),
                    bank1,
                    sparse,
                    True,
                )
                if n1 > 0:
                    pos, selected, tick = self._finish_cube_tiles(
                        source,
                        layout,
                        window,
                        selection,
                        (pos, end, selected),
                        (bank1, bank2),
                        (k0, n0, n1),
                        tick,
                        sparse,
                    )
                else:
                    self._pv(k0, n0)
                    tick += 1
        return tick, first_scale

    @jit
    def _finish_vector_tiles(
        self,
        source,
        layout,
        window,
        selection,
        cursor,
        bank2,
        state,
        scales,
        n1,
        sparse: Constexpr[bool],
    ):
        live, tick, first_scale = state
        qk_scale, dv = scales
        pos, selected, n2 = self._next_kv(
            source, layout, window, selection, cursor, bank2, sparse, False
        )
        self._softmax_tile(live, n1, qk_scale, LANES)
        self._update(live, tick, dv, first_scale, 0)
        if n2 > 0:
            self._softmax_tile(live, n2, qk_scale, 0)
            self._update(live, tick + 1, dv, first_scale, LANES)
            self._update(live, tick + 2, dv, first_scale, 0)
            tick += 3
        else:
            self._update(live, tick + 1, dv, first_scale, LANES)
            tick += 2

        return pos, selected, tick

    @jit
    def _staggered_side_vector(
        self,
        source,
        layout,
        window,
        selection,
        positions,
        state,
        scales,
        sparse: Constexpr[bool],
    ):
        _, hi = selection
        pos, end = positions
        live, tick, first_scale = state
        qk_scale, dv = scales
        bank0, bank1, bank2 = self._staggered_banks(sparse)
        selected = dtypes.int64(0)
        while pos < end and selected < hi:
            pos, selected, n0 = self._next_kv(
                source,
                layout,
                window,
                selection,
                (pos, end, selected),
                bank0,
                sparse,
                False,
            )
            if n0 > 0:
                if tick == 0:
                    first_scale = dv
                pos, selected, n1 = self._next_kv(
                    source,
                    layout,
                    window,
                    selection,
                    (pos, end, selected),
                    bank1,
                    sparse,
                    False,
                )
                self._softmax_tile(live, n0, qk_scale, 0)
                if n1 > 0:
                    pos, selected, tick = self._finish_vector_tiles(
                        source,
                        layout,
                        window,
                        selection,
                        (pos, end, selected),
                        bank2,
                        (live, tick, first_scale),
                        scales,
                        n1,
                        sparse,
                    )
                else:
                    self._update(live, tick, dv, first_scale, 0)
                    tick += 1
        return tick, first_scale

    @jit
    def _serial_side(
        self,
        source,
        layout,
        window,
        selection,
        positions,
        state,
        scales,
        sparse: Constexpr[bool],
        cube: Constexpr[bool],
    ):
        lo, hi = selection
        pos, end = positions
        live, tick, first_scale = state
        qk_scale, dv = scales
        bank = self.sparse0 if const_expr(sparse) else self.dense0
        selected = dtypes.int64(0)
        while pos < end and selected < hi:
            pos, selected, n = self._next_kv(
                source,
                layout,
                window,
                selection,
                (pos, end, selected),
                bank,
                sparse,
                cube,
            )
            if n > 0:
                if tick == 0:
                    first_scale = dv
                if const_expr(cube):
                    kv = bank.next_read()
                    self._qk(kv, n)
                    self._pv(kv, n)
                else:
                    self._softmax_tile(live, n, qk_scale, 0)
                    self._update(live, tick, dv, first_scale, 0)
                tick += 1
        return tick, first_scale

    @jit
    def _side_range(self, row, window, selection, bounds, sparse: Constexpr[bool]):
        first, stop = window
        lo, hi = selection
        lengths, has_length, last_range, scan_cap = bounds
        if const_expr(sparse):
            pos, end = dtypes.int64(0), scan_cap
            if last_range:
                hi = end
            if has_length != 0:
                end = min(end, dtypes.int64(lengths[row]))
        else:
            pos, end = lo, min(hi, stop - first)

        return lo, hi, pos, end

    @jit
    def _run_side(
        self,
        source,
        layout,
        window,
        selection,
        state,
        scales,
        bounds,
        sparse: Constexpr[bool],
    ):
        _, row, _, _, _ = layout
        _, tick, first_scale = state
        lo, hi, pos, end = self._side_range(row, window, selection, bounds, sparse)
        if is_aic():
            if const_expr(self.serial):
                tick, first_scale = self._serial_side(
                    source,
                    layout,
                    window,
                    (lo, hi),
                    (pos, end),
                    state,
                    scales,
                    sparse,
                    True,
                )
            else:
                tick, first_scale = self._staggered_side_cube(
                    source, layout, window, (lo, hi), (pos, end), state, scales, sparse
                )
        else:
            if const_expr(self.serial):
                tick, first_scale = self._serial_side(
                    source,
                    layout,
                    window,
                    (lo, hi),
                    (pos, end),
                    state,
                    scales,
                    sparse,
                    False,
                )
            else:
                tick, first_scale = self._staggered_side_vector(
                    source, layout, window, (lo, hi), (pos, end), state, scales, sparse
                )
        return tick, first_scale

    @jit
    def _side(self, source, layout, window, selection, state, scales, bounds, sparse):
        live, tick, first_scale = state

        if sparse != 0:
            tick, first_scale = self._run_side(
                source,
                layout,
                window,
                selection,
                (live, tick, first_scale),
                scales,
                bounds,
                True,
            )
        else:
            tick, first_scale = self._run_side(
                source,
                layout,
                window,
                selection,
                (live, tick, first_scale),
                scales,
                bounds,
                False,
            )
        return tick, first_scale

    @jit
    def _scale_first(self, live, scale):
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=32)
            for chunk in range(live * DIM // LANES):
                i = chunk * LANES
                reg.vstore(
                    self.acc, i, reg.vmuls(reg.vload(self.acc, i), scale, mask=m), m
                )

    @jit
    def _combine_block(self, live):
        for h in range(live):
            if self.stats[h] >= -3.4028234663852886e38:
                with vf(mode="simd"):
                    m = reg.full_mask(elem_bits=32)
                    old = reg.vload_broadcast(self.bc_stats, h)
                    now = reg.vload_broadcast(self.stats, h)
                    maximum = reg.vmax(old, now, mask=m)
                    a, b = (
                        reg.vexp_sub(old, maximum, mask=m),
                        reg.vexp_sub(now, maximum, mask=m),
                    )
                    denom = reg.vadd(
                        reg.vmul(
                            reg.vload_broadcast(self.bc_stats, LANES + h), a, mask=m
                        ),
                        reg.vmul(reg.vload_broadcast(self.stats, LANES + h), b, mask=m),
                        mask=m,
                    )
                    for col in range_constexpr(DIM // LANES):
                        at = h * DIM + col * LANES
                        val = reg.vadd(
                            reg.vmul(reg.vload(self.bc_acc, at), a, mask=m),
                            reg.vmul(reg.vload(self.acc, at), b, mask=m),
                            mask=m,
                        )
                        reg.vstore(self.bc_acc, at, val, m)
                    reg.vstore_first(self.bc_stats, h, maximum)
                    reg.vstore_first(self.bc_stats, LANES + h, denom)

    @jit
    def _save_part(self, work, slot, head, heads, live):
        for h in range(live):
            start = (slot * heads + head + h) * PART_WIDTH
            with vf(mode="simd"):
                mask = reg.full_mask(elem_bits=32)
                reg.vstore(self.partial, 0, reg.vload_broadcast(self.stats, h), mask)
                reg.vstore(
                    self.partial,
                    LANES,
                    reg.vload_broadcast(self.stats, LANES + h),
                    mask,
                )
            mem_copy(work[start : start + 2 * LANES], self.partial)
            mem_copy(
                work[start + 2 * LANES : start + PART_WIDTH],
                self.acc[h : h + 1, None].view(DIM),
            )
            vec_sync_all()

    @jit
    def _finish(self, stats, acc, packed_out, out, lse, offset, live, valid):
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=32)
            for h in range(live):
                denom = reg.vload_broadcast(stats, LANES + h)
                for col in range_constexpr(DIM // LANES):
                    at = h * DIM + col * LANES
                    v = reg.vdiv(reg.vload(acc, at), denom, mask=m, precision_mode=True)
                    bf = reg.vcast(
                        reg.vmuls(v, 0.0625, mask=m),
                        dtypes.bfloat16,
                        rounding=reg.RoundingMode.RNA,
                        reg_layout=reg.RegLayout.ZERO,
                        mask=m,
                    )
                    reg.vstore_pack(
                        packed_out, at, bf, m, pack_mode=reg.PackMode.B32_TO_B16
                    )
                if const_expr(self.has_lse):
                    z = reg.vdups(0.0, dtypes.float32)
                    if valid:
                        z = reg.vadd(
                            reg.vload_broadcast(stats, h),
                            reg.vlog(denom, mask=m),
                            mask=m,
                        )
                    reg.vstore_first(self.lse, h, z)
        mem_copy(out[offset : offset + live, None], packed_out[0:live, None])
        if const_expr(self.has_lse):
            mem_copy(lse[offset : offset + live], self.lse[0:live])
        vec_sync_all()

    @jit
    def _finish_bc_block(self, state, work, location, split):
        live, tick, first_scale = state
        group, block, head, heads = location
        if tick == 1:
            self._scale_first(live, first_scale)
        if split:
            self._save_part(work, group * BC_SLOTS + block, head, heads, live)
        else:
            self._combine_block(live)

    @jit
    def _next_group_block(self, block, high, obi, flags):
        next_block = block + 1
        if (flags & 32) == 0:
            # Scan each sparse list once across adjacent tiles on the same side.
            next_block = min(obi, high) if block < obi else high

        return next_block

    @jit
    def _group(
        self,
        original,
        compressed,
        scales,
        bounds,
        outputs,
        position,
        partition,
        sink_config,
        q,
        flags,
    ):
        first, last, limit, width, obi, count, cmp_cap = bounds
        out, lse, work = outputs
        batch, _, row, _, head = position
        split, first_part, slot, group, low, high = partition
        sinks, _ = sink_config
        heads = q.shape[1]
        live, offset, valid, tick, first_scale = self._init_group(
            q, heads, position, sink_config, first_part, flags
        )
        block = low
        while block < high:
            next_block = self._next_group_block(block, high, obi, flags)
            if (flags & 32) != 0 and block > low:
                tick = dtypes.int64(0)
                if is_aiv():
                    self._reset(self.stats, self.acc, sinks, head, live, False)
            tick, first_scale = self._compute_side_range(
                original,
                compressed,
                scales,
                bounds,
                (batch, row),
                (block, next_block),
                (live, tick, first_scale),
                flags,
            )
            if is_aiv():
                if (flags & 32) != 0:
                    self._finish_bc_block(
                        (live, tick, first_scale),
                        work,
                        (group, block, head, heads),
                        split,
                    )
            block = next_block
        if is_aiv():
            self._finish_group(
                (live, tick, first_scale),
                outputs,
                (heads, head, offset, valid),
                (split, slot),
                flags,
                q,
                count,
            )

    @jit
    def _compute_side_range(
        self, original, compressed, scales, bounds, position, interval, state, flags
    ):
        ori, ot, oi, ol, obase, opage, opitch = original
        cmp, ct, ci, cl, cbase, cpage, cpitch = compressed
        sq, so, sc, scale = scales
        first, last, limit, width, obi, count, cmp_cap = bounds
        batch, row = position
        block, next_block = interval
        live, tick, first_scale = state
        if const_expr(not self.has_cmp) or (const_expr(self.has_ori) and block < obi):
            tick, first_scale = self._side(
                (ori, ot, oi),
                (batch, row, obase, opage, opitch),
                (first, last),
                (block * width, next_block * width),
                (live, tick, first_scale),
                (scale * sq[0] * so[0], so[0]),
                (ol, flags & 4, next_block == obi, dtypes.int64(oi.shape[1])),
                flags & 1,
            )
        else:
            start = (block - obi) * width
            tick, first_scale = self._side(
                (cmp, ct, ci),
                (batch, row, cbase, cpage, cpitch),
                (0, limit),
                (start, (next_block - obi) * width),
                (live, tick, first_scale),
                (scale * sq[0] * sc[0], sc[0]),
                (cl, flags & 8, next_block == count, cmp_cap),
                flags & 2,
            )
        return tick, first_scale

    @jit
    def _finish_group(self, state, outputs, position, partition, flags, q, count):
        live, tick, first_scale = state
        out, lse, work = outputs
        heads, head, offset, valid = position
        split, slot = partition
        if (flags & 32) == 0 and tick == 1:
            self._scale_first(live, first_scale)
        if not split:
            flat_out = out.view(q.shape[0] * heads, DIM)
            if (flags & 32) != 0 and count > 0:
                self._finish(
                    self.bc_stats,
                    self.bc_acc,
                    self.out_from_acc,
                    flat_out,
                    lse,
                    offset,
                    live,
                    valid,
                )
            else:
                self._finish(
                    self.stats,
                    self.acc,
                    self.out_from_scratch,
                    flat_out,
                    lse,
                    offset,
                    live,
                    valid,
                )
        elif (flags & 32) == 0:
            self._save_part(work, slot, head, heads, live)

    @jit
    def _init_group(self, q, heads, position, sink_config, first_part, flags):
        _, pos, row, used, head = position
        sinks, has_sinks = sink_config
        live = min(self.tile_heads, heads - head)
        offset = row * heads + head
        valid = pos < used
        tick = dtypes.int64(0)
        first_scale = dtypes.float32(1.0)
        flat = q.view(q.shape[0] * heads, DIM)
        if is_aic():
            mem_copy(self.query[0:live, None], flat[offset : offset + live, None])
        else:
            self._reset(
                self.stats, self.acc, sinks, head, live, first_part and has_sinks != 0
            )
            if (flags & 32) != 0:
                self._reset(self.bc_stats, self.bc_acc, sinks, head, live, False)
        return live, offset, valid, tick, first_scale

    @jit
    def _run_row_heads(
        self, inputs, spans, bounds, position, partition, head_begin, heads
    ):
        b, pos, row = position
        for head in range(head_begin, min(heads, head_begin + 64), self.tile_heads):
            self._group(
                (
                    inputs.ori_kv,
                    inputs.ori_block_table,
                    inputs.ori_sparse_indices,
                    inputs.ori_topk_length,
                    spans.obase,
                    inputs.ori_page_size,
                    inputs.ori_page_stride,
                ),
                (
                    inputs.cmp_kv,
                    inputs.cmp_block_table,
                    inputs.cmp_sparse_indices,
                    inputs.cmp_topk_length,
                    spans.cbase,
                    inputs.cmp_page_size,
                    inputs.cmp_page_stride,
                ),
                (
                    inputs.q_descale,
                    inputs.ori_kv_descale,
                    inputs.cmp_kv_descale,
                    inputs.softmax_scale,
                ),
                bounds,
                (inputs.out, inputs.lse, inputs.workspace),
                (b, pos, row, spans.used, head),
                partition,
                (inputs.input_sinks, inputs.prep_flags & 8),
                inputs.q,
                inputs.flags,
            )

    @jit
    def clear_rows(self, inputs):
        self._allocate()
        rows, heads = inputs.q.shape[0], inputs.q.shape[1]
        out = inputs.out.view(rows * heads, DIM)
        if is_aiv():
            self._reset(
                self.stats, self.acc, inputs.input_sinks, 0, self.tile_heads, False
            )
            for row in range(get_block_idx(), rows, inputs.workers):
                for head in range(0, heads, self.tile_heads):
                    self._finish(
                        self.stats,
                        self.acc,
                        self.out_from_scratch,
                        out,
                        inputs.lse,
                        row * heads + head,
                        min(self.tile_heads, heads - head),
                        False,
                    )

    @jit
    def run(self, inputs):
        self._allocate()
        core = get_block_idx()
        rows, heads = inputs.q.shape[0], inputs.q.shape[1]
        stride = max(dtypes.int64(0), inputs.q_capacity)
        first_row, last_row, s2_begin, s2_end, slot = _fa_range(
            inputs.metadata, core, inputs.cu_seqlens_q, stride, inputs.batch, rows
        )
        head_begin = (core % 2) * 64 if self.wide_heads else 0
        for row in range(first_row, min(rows, last_row + (1 if s2_end > 0 else 0))):
            b = _batch_for_row(inputs.cu_seqlens_q, inputs.batch, row, rows, stride)
            spans = _batch_spans(inputs, b, self.has_ori, self.has_cmp)
            pos = row - spans.base
            bounds = _bounds(inputs, spans, pos, row)
            first, last, limit, width, obi, count, cmp_cap = bounds
            if pos >= spans.used:
                count = 0
            low, high, split = _fa_tiles(
                row, first_row, last_row, s2_begin, s2_end, count
            )
            first_part = row != first_row or s2_begin == 0
            group = 0
            if split and (inputs.flags & 32) != 0:
                group = _bc_group(inputs.metadata, inputs.workers, b, pos)
            self._run_row_heads(
                inputs,
                spans,
                (first, last, limit, width, obi, count, cmp_cap),
                (b, pos, row),
                (split, first_part, slot, group, low, high),
                head_begin,
                heads,
            )
            if split:
                slot += 1


class GeneralWholeRowSchedule:
    def __init__(self, has_ori, has_cmp, has_lse, wide_heads, paged, serial=False):
        self.has_ori = has_ori
        self.has_cmp = has_cmp
        self.has_lse = has_lse
        self.wide_heads = wide_heads
        self.group32 = GeneralWholeRowAttention(
            has_ori, has_cmp, has_lse, wide_heads, 32, paged, serial
        )
        self.group64 = GeneralWholeRowAttention(
            has_ori, has_cmp, has_lse, wide_heads, 64, paged, serial
        )

    @jit
    def run(self, inputs):
        head_begin = (get_block_idx() % 2) * 64 if self.wide_heads else 0
        has_fd = inputs.metadata[inputs.workers * 9] != 0
        sparse_bc = (inputs.flags & 32) != 0 and (inputs.flags & 3) != 0
        if inputs.q.shape[1] - head_begin > 32 and not has_fd and not sparse_bc:
            self.group64.run(inputs)
        else:
            onchip_rewind(reset_sync_id=True)
            self.group32.run(inputs)


@jit
def _prepare_sparse_rows(ci, work, workers, rows, short: Constexpr[bool]):
    onchip_rewind(reset_sync_id=True)
    if ci.shape[1] % LANES == 0 and rows <= work.shape[0] // 16:
        if const_expr(short):
            _paged._stage_short_bounds(ci, work, workers)
        elif rows >= 1024:
            _paged._stage_sparse_bounds(ci, work, workers, True)
        else:
            _paged._stage_sparse_bounds(ci, work, workers, False)
        global_sync_all()
        onchip_rewind(reset_sync_id=False)


@jit
def _cache_storage(cache):
    # Include page gaps in the addressable span, but never the trailing gap.
    if const_expr(cache.rank == 4):
        size = (cache.shape[0] - 1) * cache.stride[0] + cache.shape[1] * DIM
    else:
        size = cache.shape[0] * DIM
    return from_tensor(cache, layout=make_layout((size,)))


@jit
def _index_rows(indices):
    if const_expr(indices.rank == 4):
        rows = indices.shape[0] * indices.shape[1]
        width = indices.shape[3]
    else:
        rows = indices.shape[0]
        width = indices.shape[2]
    return from_tensor(indices, layout=make_layout((rows, width)))


@jit
def _length_rows(lengths):
    if const_expr(lengths.rank == 3):
        rows = lengths.shape[0] * lengths.shape[1]
    else:
        rows = lengths.shape[0]
    return from_tensor(lengths, layout=make_layout((rows,)))


@jit
def _kernel_buffers(buffers, has_lse):
    q, ori, cmp, ot, ct, oi, ci, ol, cl, out, lse, metadata, work = buffers
    if const_expr(q.rank == 4):
        rows = q.shape[0] * q.shape[1]
        heads = q.shape[2]
    else:
        rows = q.shape[0]
        heads = q.shape[1]
    if const_expr(has_lse):
        lse = from_tensor(lse, layout=make_layout((rows * heads,)))
    return _AttentionBuffers(
        from_tensor(q, layout=make_layout((rows, heads, DIM))),
        _cache_storage(ori),
        _cache_storage(cmp),
        ot,
        ct,
        _index_rows(oi),
        _index_rows(ci),
        _length_rows(ol),
        _length_rows(cl),
        from_tensor(out, layout=make_layout((rows, heads, DIM))),
        lse,
        metadata,
        work,
    )


@kernel(profile=dsl.ProfileSpec(name="qsmla_mq_arch92"))
class QuantSparseFlashMlaKernel:
    """MQSMLA QK/PV fanout with one 1-byte KV row shared by both matmuls."""

    def __init__(self, has_ori, has_cmp, has_lse, wide_heads, paged, whole_sparse_ori):
        self.whole_sparse_ori = whole_sparse_ori
        self.has_ori = has_ori
        self.paged = paged
        self.has_cmp = has_cmp
        self.has_lse = has_lse
        self.wide_heads = wide_heads
        self.general_rows = GeneralWholeRowSchedule(
            has_ori, has_cmp, has_lse, wide_heads, paged
        )
        if has_cmp:
            self.general_csa_rows = GeneralWholeRowSchedule(
                has_ori, has_cmp, has_lse, wide_heads, paged, serial=True
            )
        self._init_windows(wide_heads, paged, has_lse)
        self._init_dense_rows(wide_heads, paged, has_lse, has_cmp)
        self._init_sparse_rows(wide_heads, paged, has_lse, whole_sparse_ori)

    def _init_windows(self, wide_heads, paged, has_lse):
        self.short_window = _paged.WholeRowAttention(
            "swa", wide_heads, paged=paged, has_lse=has_lse
        )
        self.small_window = _paged.WholeRowAttention(
            "swa", wide_heads, small_heads=True, paged=paged, has_lse=has_lse
        )
        self.short_window.single_tile_pair = True
        self.short_window.reuse_window_kv = True
        self.short_window.prefetch_window_v = True
        self.short_window.prefetch_window_softmax = not has_lse
        self.small_window.single_tile_pair = True
        self.split_window = _paged.WholeRowAttention(
            "swa", wide_heads, small_heads=True, paged=paged, has_lse=has_lse
        )
        self.split_window.tile_heads = 32
        self.split_window.output_heads = 32
        self.split_window.single_tile_pair = True
        self.split_window.share_idle_core = True
        self.small_multi = _paged.WholeRowAttention(
            "dense_row", wide_heads, small_heads=True, paged=paged, has_lse=has_lse
        )

    def _init_dense_rows(self, wide_heads, paged, has_lse, has_cmp):
        self.dense_rows = _paged.WholeRowAttention(
            "hca", wide_heads, paged=paged, has_lse=has_lse
        )
        self.ori_pair = _paged.WholeRowAttention(
            "hca", wide_heads, paged=paged, has_lse=has_lse
        )
        self.ori_pair.same_side_pair = True
        self.resident_hca = _paged.WholeRowAttention(
            "hca", wide_heads, paged=False, has_lse=has_lse
        )
        self.resident_hca.resident_cmp = True
        # The prefill and paged schedules can stream two 256-column PV halves.
        # The two-block pair path uses a single 512-column PV and keeps its own buffers.
        self.resident_hca.prefetch_dn = not wide_heads and not has_lse
        if self.resident_hca.prefetch_dn:
            self.resident_hca.pv_width = 256
        self.decode_hca = _paged.WholeRowAttention(
            "hca", wide_heads, paged=paged, has_lse=has_lse
        )
        self.decode_hca.prefetch_dn = (
            paged and has_cmp and not wide_heads and not has_lse
        )
        if self.decode_hca.prefetch_dn:
            self.decode_hca.pv_width = 256
        self.split_dense = _paged.WholeRowAttention(
            "hca", wide_heads, small_heads=True, paged=paged, has_lse=has_lse
        )
        self.split_dense.share_idle_core = True

    def _init_sparse_rows(self, wide_heads, paged, has_lse, whole_sparse_ori):
        self.sparse_rows = _paged.WholeRowAttention(
            "csa", wide_heads, paged=paged, has_lse=has_lse
        )
        self.sparse_rows.prefetch_dn = not paged and wide_heads and not has_lse
        self.short_sparse_rows = _paged.WholeRowAttention(
            "csa", wide_heads, short_sparse=True, paged=paged, has_lse=has_lse
        )
        self.small_dense_rows = _paged.WholeRowAttention(
            "hca", wide_heads, small_heads=True, paged=paged, has_lse=has_lse
        )
        self.small_sparse_rows = _paged.WholeRowAttention(
            "csa", wide_heads, small_heads=True, paged=paged, has_lse=has_lse
        )
        if whole_sparse_ori:
            self.sparse_ori_rows = _paged.WholeRowAttention(
                "csa", wide_heads, paged=paged, has_lse=has_lse
            )
            self.sparse_ori_rows.ori_sparse = True
            self.sparse_ori_rows.cmp_sparse = False
            self.dual_sparse_rows = _paged.WholeRowAttention(
                "csa", wide_heads, paged=paged, has_lse=has_lse
            )
            self.dual_sparse_rows.ori_sparse = True

    @jit
    def _certified_hca(self, inputs, stride, cmp_ceiling):
        onchip_rewind(reset_sync_id=True)
        if is_aiv():
            _paged._check_dominance_inputs(
                inputs.q,
                inputs.ori_kv,
                inputs.cmp_kv,
                inputs.input_sinks,
                inputs.workspace,
                inputs.workers,
                inputs.prep_flags & 8,
            )
        global_sync_all()
        onchip_rewind(reset_sync_id=False)
        tested = True
        for core in range(inputs.workers):
            if inputs.workspace[core * 16] != 0:
                tested = False
        if tested:
            self.dense_rows._whole_rows(
                (None, None, False, 4, None, False),
                (False, cmp_ceiling, inputs.workers),
                (True, False, False),
                inputs,
                inputs.cmp_kv_descale,
                stride,
                False,
                1,
            )
            global_sync_all()
            onchip_rewind(reset_sync_id=False)
        self.dense_rows._whole_rows(
            (None, None, False, 4, None, False),
            (tested, cmp_ceiling, inputs.workers),
            (True, True, False),
            inputs,
            inputs.cmp_kv_descale,
            stride,
            False,
            2,
        )

    def __call__(self, buffers, lengths, descales, schedule):
        device_buffers = _kernel_buffers(buffers, self.has_lse)
        inputs = _KernelInputs(*device_buffers, *lengths, *descales, *schedule)
        if const_expr(not self.has_ori and not self.has_cmp):
            self.general_rows.group64.clear_rows(inputs)
            return
        small_dense, has_fd, requires_unsplit = self._row_policy(inputs)
        use_general = (inputs.prep_flags & FAST_ROWS) == 0 and not small_dense
        if use_general or (has_fd and requires_unsplit):
            self._dispatch_general(inputs)
        else:
            self._dispatch_whole_rows(inputs, has_fd, small_dense)
        self._merge_fd(inputs, has_fd)

    @jit
    def _dispatch_general(self, inputs):
        if const_expr(self.has_cmp) and (inputs.flags & 2) != 0:
            onchip_rewind(reset_sync_id=True)
            self.general_csa_rows.run(inputs)
        else:
            onchip_rewind(reset_sync_id=True)
            self.general_rows.run(inputs)

    @jit
    def _scales_allow_pruning(self, cq, oq, sc, so):
        return (
            cq * 128 < oq
            and oq < 1.0e24
            and -1.0e20 < sc[0]
            and sc[0] < 1.0e20
            and -1.0e20 < so[0]
            and so[0] < 1.0e20
        )

    @jit
    def _dominance_bound(self, inputs, has_fd, short_window):
        certify = False
        cmp_ceiling = dtypes.float32(0.0)
        if const_expr(self.has_ori and self.has_cmp and not self.paged):
            # For finite HiFloat8 Q and abs(CMP) <= 15, D=512 gives
            # abs(Q dot CMP) <= 251658240. The 2**29 bound leaves room
            # for FP32 arithmetic, and the margin makes exp exactly zero.
            cq = inputs.softmax_scale * inputs.q_descale[0] * inputs.cmp_kv_descale[0]
            oq = inputs.softmax_scale * inputs.q_descale[0] * inputs.ori_kv_descale[0]
            cq = -cq if cq < 0 else cq
            oq = -oq if oq < 0 else oq
            certify = (
                not has_fd
                and short_window
                and (inputs.flags & 47) == 0
                and inputs.cmp_mask_mode == 3
                and (inputs.q.shape[1] == 64 or inputs.q.shape[1] == 128)
                and inputs.q.shape[0] >= inputs.batch * TILE
                and inputs.cmp_kv.shape[0] >= inputs.batch * DIM * TILE
                and (inputs.workers + inputs.q.shape[0] * (2 if self.wide_heads else 1))
                * 16
                <= inputs.workspace.shape[0]
                and self._scales_allow_pruning(
                    cq, oq, inputs.cmp_kv_descale, inputs.ori_kv_descale
                )
            )
            cmp_ceiling = cq * 536870912.0 + 256.0
        return certify, cmp_ceiling

    @jit
    def _dispatch_sparse_original(self, inputs, stride, has_fd):
        if const_expr(self.has_cmp) and (inputs.flags & 2) != 0:
            onchip_rewind(reset_sync_id=True)
            self.dual_sparse_rows._whole_rows(
                (
                    inputs.ori_sparse_indices,
                    inputs.ori_topk_length,
                    inputs.flags & 4 != 0,
                    inputs.ori_mask_mode,
                    inputs.cmp_topk_length,
                    inputs.flags & 8 != 0,
                ),
                (False, 0.0, 0),
                (self.has_ori, self.has_cmp, False),
                inputs,
                inputs.cmp_kv_descale,
                stride,
                has_fd,
                0,
            )
        else:
            onchip_rewind(reset_sync_id=True)
            self.sparse_ori_rows._whole_rows(
                (
                    inputs.ori_sparse_indices,
                    inputs.ori_topk_length,
                    inputs.flags & 4 != 0,
                    inputs.ori_mask_mode,
                    None,
                    False,
                ),
                (False, 0.0, 0),
                (self.has_ori, self.has_cmp, False),
                inputs,
                inputs.cmp_kv_descale,
                stride,
                has_fd,
                0,
            )

    @jit
    def _prepare_compressed_rows(self, inputs, has_fd, short: Constexpr[bool]):
        if not has_fd and (inputs.flags & 8) == 0:
            _prepare_sparse_rows(
                inputs.cmp_sparse_indices,
                inputs.workspace,
                inputs.workers,
                inputs.q.shape[0],
                short,
            )
        else:
            onchip_rewind(reset_sync_id=True)

    @jit
    def _dispatch_sparse_compressed(self, inputs, has_fd, stride):
        sparse = (
            None,
            None,
            False,
            inputs.ori_mask_mode,
            inputs.cmp_topk_length,
            inputs.flags & 8 != 0,
        )
        if const_expr(not self.wide_heads) and inputs.q.shape[1] <= 32:
            self._prepare_compressed_rows(inputs, has_fd, False)
            self.small_sparse_rows._whole_rows(
                sparse,
                (False, 0.0, 0),
                (self.has_ori, self.has_cmp, False),
                inputs,
                inputs.cmp_kv_descale,
                stride,
                has_fd,
                0,
            )
        elif inputs.q.shape[0] < 1024 and inputs.cmp_sparse_indices.shape[1] <= 1024:
            self._prepare_compressed_rows(inputs, has_fd, True)
            self.short_sparse_rows._whole_rows(
                sparse,
                (False, 0.0, 0),
                (self.has_ori, self.has_cmp, False),
                inputs,
                inputs.cmp_kv_descale,
                stride,
                has_fd,
                0,
            )
        else:
            self._prepare_compressed_rows(inputs, has_fd, False)
            self.sparse_rows._whole_rows(
                sparse,
                (False, 0.0, 0),
                (self.has_ori, self.has_cmp, False),
                inputs,
                inputs.cmp_kv_descale,
                stride,
                has_fd,
                0,
            )

    @jit
    def _use_small_window(self, inputs, short_window, has_fd):
        return (
            const_expr(not self.has_cmp and not self.wide_heads)
            and inputs.q.shape[1] <= 16
            and short_window
            and not has_fd
        )

    @jit
    def _use_split_dense(self, inputs, has_fd):
        return (
            not has_fd
            and const_expr(self.has_ori and not self.wide_heads)
            and inputs.q.shape[1] == 64
            and inputs.workers == 64
            and inputs.q.shape[0] <= 32
            and inputs.ori_win_right < 0
            and const_expr(self.paged)
            and inputs.metadata[9 * (32 + get_block_idx() % 32)] == 0
        )

    @jit
    def _use_split_window(self, inputs, short_window, has_fd):
        return (
            const_expr(self.paged and not self.wide_heads and not self.has_cmp)
            and short_window
            and not has_fd
            and inputs.q.shape[1] == 64
            and inputs.workers == 64
            and inputs.q.shape[0] <= 32
            and inputs.metadata[9 * (32 + get_block_idx() % 32)] == 0
        )

    @jit
    def _use_ori_pair(self, inputs, has_fd, stride):
        return (
            const_expr(
                self.paged
                and self.has_ori
                and not self.has_cmp
                and not self.wide_heads
                and not self.has_lse
            )
            and not has_fd
            and (inputs.prep_flags & 2) != 0
            and inputs.q.shape[1] == 64
            and (inputs.flags & 47) == 0
            and inputs.ori_mask_mode == 4
            and inputs.ori_win_left >= 0
            and inputs.ori_win_right < 0
            and _paged._fits_ori_pair(
                inputs.metadata,
                inputs.cu_seqlens_q,
                inputs.seqused_q,
                stride,
                inputs.batch,
                inputs.q.shape[0],
                inputs.ori_win_left,
                inputs.prep_flags,
            )
        )

    @jit
    def _use_dense_pair(self, inputs, short_window, has_fd, stride):
        return (
            const_expr(self.has_ori and self.has_cmp)
            and short_window
            and not has_fd
            and _paged._short_compressed_rows(
                inputs.metadata,
                inputs.cu_seqlens_q,
                stride,
                inputs.batch,
                inputs.q.shape[0],
                inputs.cmp_capacity,
                inputs.cu_seqlens_cmp_kv,
                inputs.seqused_cmp_kv,
                inputs.prep_flags,
            )
        )

    @jit
    def _use_resident_hca(self, inputs, short_window, has_fd):
        return (
            const_expr(
                self.has_ori and self.has_cmp and not self.paged and not self.wide_heads
            )
            and inputs.q.shape[1] == 64
            and inputs.q.shape[0] >= inputs.batch * TILE
            and short_window
            and not has_fd
        )

    @jit
    def _dispatch_hca(self, inputs, has_fd, stride, short_window):
        if self._use_ori_pair(inputs, has_fd, stride):
            onchip_rewind(reset_sync_id=True)
            self.ori_pair._whole_rows(
                (None, None, False, inputs.ori_mask_mode, None, False),
                (False, 0.0, 0),
                (True, False, True),
                inputs,
                inputs.ori_kv_descale,
                stride,
                False,
                0,
            )
        elif self._use_dense_pair(inputs, short_window, has_fd, stride):
            onchip_rewind(reset_sync_id=True)
            self.dense_rows._whole_rows(
                (None, None, False, inputs.ori_mask_mode, None, False),
                (False, 0.0, 0),
                (self.has_ori, self.has_cmp, True),
                inputs,
                inputs.cmp_kv_descale,
                stride,
                has_fd,
                0,
            )
        elif self._use_resident_hca(inputs, short_window, has_fd):
            onchip_rewind(reset_sync_id=True)
            self.resident_hca._whole_rows(
                (None, None, False, inputs.ori_mask_mode, None, False),
                (False, 0.0, 0),
                (True, True, False),
                inputs,
                inputs.cmp_kv_descale,
                stride,
                False,
                0,
            )
        else:
            onchip_rewind(reset_sync_id=True)
            self.decode_hca._whole_rows(
                (None, None, False, inputs.ori_mask_mode, None, False),
                (False, 0.0, 0),
                (self.has_ori, self.has_cmp, False),
                inputs,
                inputs.cmp_kv_descale,
                stride,
                has_fd,
                0,
            )

    @jit
    def _dispatch_dense(self, inputs, short_window, has_fd, stride, small_dense):
        descale = inputs.cmp_kv_descale
        dense = (None, None, False, inputs.ori_mask_mode, None, False)
        certificate = (False, 0.0, 0)
        routing = (self.has_ori, self.has_cmp, False)
        if self._use_small_window(inputs, short_window, has_fd):
            onchip_rewind(reset_sync_id=True)
            self.small_window._whole_rows(
                dense, certificate, routing, inputs, descale, stride, has_fd, 0
            )
        elif small_dense:
            onchip_rewind(reset_sync_id=True)
            self.small_multi._whole_rows(
                dense, certificate, routing, inputs, descale, stride, has_fd, 0
            )
        elif self._use_split_dense(inputs, has_fd):
            onchip_rewind(reset_sync_id=True)
            self.split_dense._whole_rows(
                dense, certificate, routing, inputs, descale, stride, has_fd, 0
            )
        elif const_expr(not self.wide_heads) and inputs.q.shape[1] <= 32:
            onchip_rewind(reset_sync_id=True)
            self.small_dense_rows._whole_rows(
                dense, certificate, routing, inputs, descale, stride, has_fd, 0
            )
        elif self._use_split_window(inputs, short_window, has_fd):
            onchip_rewind(reset_sync_id=True)
            self.split_window._whole_rows(
                dense, certificate, routing, inputs, descale, stride, has_fd, 0
            )
        elif const_expr(not self.has_cmp) and short_window and not has_fd:
            onchip_rewind(reset_sync_id=True)
            self.short_window._whole_rows(
                dense, certificate, routing, inputs, descale, stride, has_fd, 0
            )
        else:
            self._dispatch_hca(inputs, has_fd, stride, short_window)

    @jit
    def _dispatch_whole_rows(self, inputs, has_fd, small_dense):
        stride = max(dtypes.int64(0), inputs.q_capacity)
        short_window = (
            inputs.ori_mask_mode == 4
            and inputs.ori_win_left >= 0
            and inputs.ori_win_left < TILE
            and inputs.ori_win_right >= 0
            and inputs.ori_win_right < TILE - inputs.ori_win_left
        )
        certify, cmp_ceiling = self._dominance_bound(inputs, has_fd, short_window)
        if const_expr(self.has_ori and self.has_cmp and not self.paged) and certify:
            self._certified_hca(inputs, stride, cmp_ceiling)
        elif const_expr(self.whole_sparse_ori):
            self._dispatch_sparse_original(inputs, stride, has_fd)
        elif const_expr(self.has_cmp) and (inputs.flags & 2) != 0:
            self._dispatch_sparse_compressed(inputs, has_fd, stride)
        else:
            self._dispatch_dense(inputs, short_window, has_fd, stride, small_dense)

    @jit
    def _merge_fd(self, inputs, has_fd):
        if has_fd:
            global_sync_all()
            onchip_rewind(reset_sync_id=False)
            if is_aiv():
                _reduce_split(inputs, self.has_ori, self.has_cmp, self.has_lse)

    @jit
    def _row_policy(self, inputs):
        small_dense = (
            const_expr(self.has_ori and not self.wide_heads)
            and inputs.q.shape[1] <= 16
            and (inputs.flags & 47) == 0
            and inputs.ori_mask_mode == 4
            and (const_expr(not self.has_cmp) or inputs.cmp_mask_mode == 3)
        )
        has_fd = inputs.metadata[inputs.workers * 9] != 0
        # The general row path interprets FD intervals for the newly admitted masks
        # and explicit CMP lengths, and retains the deterministic BC merge.
        small_heads = inputs.q.shape[1] <= 32
        expanded_bounds = (const_expr(self.has_ori) and inputs.ori_mask_mode != 4) or (
            inputs.flags & 8
        ) != 0
        if const_expr(self.has_cmp):
            expanded_bounds = expanded_bounds or (
                inputs.cmp_mask_mode == 0
                and (const_expr(self.has_ori) or (inputs.flags & 2) != 0)
            )
        requires_unsplit = (
            const_expr(self.whole_sparse_ori) or small_heads or expanded_bounds
        )
        return small_dense, has_fd, requires_unsplit


@host
def _run(
    *,
    q: Tensor,
    ori_kv: Tensor,
    cmp_kv: Tensor,
    ori_block_table: Tensor,
    cmp_block_table: Tensor,
    ori_sparse_indices: Tensor,
    cmp_sparse_indices: Tensor,
    ori_topk_length: Tensor,
    cmp_topk_length: Tensor,
    out: Tensor,
    lse: Tensor,
    metadata: Tensor,
    workspace: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_ori_kv: Tensor,
    cu_seqlens_cmp_kv: Tensor,
    seqused_q: Tensor,
    seqused_ori_kv: Tensor,
    seqused_cmp_kv: Tensor,
    cmp_residual_kv: Tensor,
    q_descale: Tensor,
    ori_kv_descale: Tensor,
    cmp_kv_descale: Tensor,
    input_sinks: Tensor,
    workers: dtypes.int32,
    ori_page_size: dtypes.int32,
    cmp_page_size: dtypes.int32,
    ori_page_stride: dtypes.int64,
    cmp_page_stride: dtypes.int64,
    cmp_ratio: dtypes.int32,
    ori_mask_mode: dtypes.int32,
    cmp_mask_mode: dtypes.int32,
    ori_win_left: dtypes.int64,
    ori_win_right: dtypes.int64,
    flags: dtypes.int32,
    softmax_scale: dtypes.float32,
    q_capacity: dtypes.int64,
    ori_capacity: dtypes.int64,
    cmp_capacity: dtypes.int64,
    prep_flags: dtypes.int32,
    batch: dtypes.int64,
    has_ori: Constexpr[bool],
    has_cmp: Constexpr[bool],
    has_lse: Constexpr[bool],
    wide_heads: Constexpr[bool],
    paged: Constexpr[bool],
    whole_sparse_ori: Constexpr[bool],
):
    attention = QuantSparseFlashMlaKernel(
        has_ori, has_cmp, has_lse, wide_heads, paged, whole_sparse_ori
    )
    buffers = (
        q,
        ori_kv,
        cmp_kv,
        ori_block_table,
        cmp_block_table,
        ori_sparse_indices,
        cmp_sparse_indices,
        ori_topk_length,
        cmp_topk_length,
        out,
        lse,
        metadata,
        workspace,
    )
    lengths = (
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        seqused_q,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_residual_kv,
    )
    descales = (q_descale, ori_kv_descale, cmp_kv_descale, input_sinks)
    schedule = (
        workers,
        ori_page_size,
        cmp_page_size,
        ori_page_stride,
        cmp_page_stride,
        cmp_ratio,
        ori_mask_mode,
        cmp_mask_mode,
        ori_win_left,
        ori_win_right,
        flags,
        softmax_scale,
        q_capacity,
        ori_capacity,
        cmp_capacity,
        prep_flags,
        batch,
    )
    attention[workers](buffers, lengths, descales, schedule)


def _kv_spec(side, batched, paged):
    rows = Dim(side + "_tokens", min=1 if paged else 0)
    if paged:
        pages = Dim(side + "_pages", min=0)
        pitch = Dim(side + "_page_stride", min=1)
        return TensorSpec(
            (pages, rows, 1, DIM), dtypes.uint8, stride=(pitch, DIM, DIM, 1)
        )
    prefix = (Dim("batch_size", min=1), rows) if batched else (rows,)
    return TensorSpec((*prefix, 1, DIM), dtypes.uint8)


def _sparse_spec(name, batched, indices):
    prefix = (Dim(name + "_rows", min=1),)
    if batched:
        prefix = (Dim(name + "_batch", min=1), *prefix)
    suffix = (Dim(name + "_width", min=1),) if indices else ()
    return TensorSpec((*prefix, 1, *suffix), dtypes.int32)


def attention_specs(wide_heads, batched, paged, has_lse):
    heads = Dim("heads", min=65, max=128) if wide_heads else Dim("heads", min=1, max=64)
    rows = Dim("rows", min=1)
    batch = Dim("batch_size", min=1)
    prefix = (batch, rows) if batched else (rows,)
    lse_shape = (batch, 1, rows, heads) if batched else (1, rows, heads)
    return _AttentionBuffers(
        TensorSpec((*prefix, heads, DIM), dtypes.uint8),
        *(_kv_spec(side, batched, paged) for side in ("ori", "cmp")),
        *(
            TensorSpec(
                (Dim(side + "_rows", min=1), Dim(side + "_cols", min=1)), dtypes.int32
            )
            for side in ("ori_table", "cmp_table")
        ),
        *(_sparse_spec(name, batched, True) for name in ("ori_indices", "cmp_indices")),
        *(
            _sparse_spec(name, batched, False)
            for name in ("ori_lengths", "cmp_lengths")
        ),
        TensorSpec((*prefix, heads, DIM), dtypes.bfloat16),
        TensorSpec(lse_shape if has_lse else (1,), dtypes.float32),
        TensorSpec((Dim("metadata_size", min=1),), dtypes.int32),
        TensorSpec((Dim("workspace_size", min=1),), dtypes.float32),
    )


def attention_scalars():
    i32, i64 = dtypes.int32, dtypes.int64
    specs = (i32, i32, i32, i64, i64, i32, i32, i32, i64, i64, i32, dtypes.float32)
    return specs


def program_specs(wide_heads, batched, paged, has_lse):
    i32, i64, f32 = dtypes.int32, dtypes.int64, dtypes.float32
    return _KernelInputs(
        *attention_specs(wide_heads, batched, paged, has_lse),
        *(
            TensorSpec((Dim(name, min=1),), i32)
            for name in ("pq", "po", "pc", "uq", "uo", "uc", "residual")
        ),
        *(TensorSpec((1,), f32) for _ in range(3)),
        TensorSpec((Dim("input_heads", min=1),), f32),
        *attention_scalars(),
        i64,
        i64,
        i64,
        i32,
        i64,
    )


@aot.compile_cache
def _program(has_ori, has_cmp, has_lse, wide_heads, paged, batched=False):
    return dsl.compile(
        _run,
        **program_specs(wide_heads, batched, paged, has_lse)._asdict(),
        has_ori=has_ori,
        has_cmp=has_cmp,
        has_lse=has_lse,
        wide_heads=wide_heads,
        paged=paged,
        whole_sparse_ori=False,
    )


@aot.compile_cache
def _program_sparse_ori(has_cmp, has_lse, wide_heads, paged, batched=False):
    return dsl.compile(
        _run,
        **program_specs(wide_heads, batched, paged, has_lse)._asdict(),
        has_ori=True,
        has_cmp=has_cmp,
        has_lse=has_lse,
        wide_heads=wide_heads,
        paged=paged,
        whole_sparse_ori=True,
    )


@aot.export("quant_sparse_flash_mla_dsl")
def export_qsmla():
    for (has_ori, has_cmp), has_lse, wide_heads, paged, batched in product(
        ((True, False), (False, True), (True, True), (False, False)),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
    ):
        _program(has_ori, has_cmp, has_lse, wide_heads, paged, batched)


@aot.export("quant_sparse_flash_mla_dsl_ori_sparse")
def export_qsmla_sparse_ori():
    for has_cmp, has_lse, wide_heads, paged, batched in product(
        (False, True), repeat=5
    ):
        _program_sparse_ori(has_cmp, has_lse, wide_heads, paged, batched)


_Query = namedtuple("_Query", "q descale batch capacity layout_kv")
_Cache = namedtuple(
    "_Cache", "tensor table indices lengths capacity descale page pitch"
)
_Options = namedtuple(
    "_Options", "has_ori has_cmp ratio omask cmask left right scale lse"
)
_SequenceLengths = namedtuple("_SequenceLengths", "pq po pc uq uo uc residual")


def _invalid(name, reason):
    dsl.log.error_for_invalid_argument_with_reason("QuantSparseFlashMla", name, reason)
    raise ValueError(f"{name}: {reason}")


def _require(tensor, name, shape, dtype, device, *, paged=False, capacity_axes=0):
    import torch

    if not isinstance(tensor, torch.Tensor):
        _invalid(name, "expected a tensor")
    if tensor.device != device or tensor.dtype != dtype:
        _invalid(
            name, f"expected {dtype} on {device}, got {tensor.dtype} on {tensor.device}"
        )
    if tensor.ndim != len(shape) or any(
        size is not None and size != tensor.shape[i] for i, size in enumerate(shape)
    ):
        _invalid(name, f"expected shape {shape}, got {tuple(tensor.shape)}")
    # Explicit sizes (including zero) must match above. Only dynamic capacity axes may vanish.
    if any(
        expected is None and not actual
        for expected, actual in zip(shape[capacity_axes:], tensor.shape[capacity_axes:])
    ):
        _invalid(name, "fixed dimensions must be positive")
    if not paged and not tensor.is_contiguous():
        _invalid(name, "expected contiguous storage")


def _capacity(layout, tensor, prefix, used, batch, table, name):
    import torch

    device = tensor.device
    if layout == "TND":
        _require(prefix, "cu_seqlens_" + name, (batch + 1,), torch.int32, device)
        if not batch and tensor.shape[0]:
            _invalid(name, "nonzero T requires a batch")
        capacity = -1
    elif layout == "BSND":
        if tensor.shape[0] != batch:
            _invalid(name, f"batch dimension must equal {batch}")
        capacity = tensor.shape[1]
    else:
        _require(
            table,
            name.removesuffix("_kv") + "_block_table",
            (batch, None),
            torch.int32,
            device,
            capacity_axes=2 if tensor.shape[0] == 0 else 1,
        )
        capacity = 0
    if used is not None or layout == "PA_BBND":
        _require(used, "seqused_" + name, (batch,), torch.int32, device)
    return capacity


def _validate_options(layout_q, layout_kv, quant_mode, topk_value_mode, opts):
    if (layout_q, layout_kv) not in (
        ("BSND", "BSND"),
        ("TND", "TND"),
        ("BSND", "PA_BBND"),
        ("TND", "PA_BBND"),
    ):
        _invalid("layout_q/layout_kv", f"unsupported layouts {layout_q}/{layout_kv}")

    if quant_mode != 1:
        _invalid("quant_mode", "expected 1 for HiFloat8")
    if topk_value_mode != 1:
        _invalid("topk_value_mode", "expected 1 for logical indices")
    if not opts.has_ori and not opts.has_cmp:
        _invalid("ori_kv/cmp_kv", "at least one cache is required")
    if opts.has_ori:
        invalid_window = opts.omask == 4 and min(opts.left, opts.right) < -1
        if opts.omask not in (0, 3, 4) or invalid_window:
            _invalid(
                "ori_mask_mode", "expected 0, 3 or 4 and window bounds >= -1 for mode 4"
            )
    if opts.has_cmp and (opts.cmask not in (0, 3) or not 1 <= opts.ratio <= 128):
        _invalid(
            "cmp_mask_mode/cmp_ratio", "expected mask 0 or 3 and ratio in [1, 128]"
        )


def _prepare_query(
    q, metadata, q_descale, layout_q, layout_kv, cu_seqlens_q, seqused_q
):
    import torch

    if not isinstance(q, torch.Tensor):
        _invalid("q", "expected a tensor")
    device = q.device
    _require(metadata, "metadata", (None,), torch.int32, device)
    _require(
        q,
        "q",
        ((None, None) if layout_q == "BSND" else (None,)) + (None, DIM),
        torch.uint8,
        device,
        capacity_axes=q.ndim - 2,
    )
    heads = q.shape[-2]
    if not 1 <= heads <= 128:
        _invalid("q", "head count must be in [1, 128]")
    if layout_q == "TND" and (cu_seqlens_q is None or cu_seqlens_q.numel() < 1):
        _invalid("cu_seqlens_q", "TND requires at least one entry")
    batch = q.shape[0] if layout_q == "BSND" else cu_seqlens_q.numel() - 1
    qcap = _capacity(layout_q, q, cu_seqlens_q, seqused_q, batch, None, "q")
    _require_descale(q_descale, "q_descale", q)

    return _Query(q, q_descale, batch, qcap, layout_kv)


def _require_descale(descale, name, tensor):
    import torch

    shape = (
        (0,) if not tensor.numel() and getattr(descale, "shape", None) == (0,) else (1,)
    )
    _require(descale, name, shape, torch.float32, tensor.device)


def _validate_sparse(q, name, indices, lengths, mask):
    import torch

    device = q.device
    if indices is not None:
        _require(
            indices,
            name.removesuffix("_kv") + "_sparse_indices",
            (*q.shape[:-2], 1, None),
            torch.int32,
            device,
        )
        if mask == 0 and lengths is None:
            _invalid(
                name.removesuffix("_kv") + "_topk_length",
                "required for sparse indices with mask 0",
            )
    if lengths is not None:
        _require(
            lengths,
            name.removesuffix("_kv") + "_topk_length",
            (*q.shape[:-2], 1),
            torch.int32,
            device,
        )
        if indices is None:
            _invalid(
                name.removesuffix("_kv") + "_topk_length", "requires sparse indices"
            )


def _page_layout(cache, name):
    page = cache.shape[1]
    if not 1 <= page <= 1024:
        _invalid(name, "page size must be in [1, 1024]")
    strides = cache.stride()
    if not 1 <= strides[0] <= _MAX_PAGE_STRIDE:
        _invalid(name, f"axis 0 stride {strides[0]} must be in [1, {_MAX_PAGE_STRIDE}]")
    n2, dim = cache.shape[-2:]
    for axis, expected in enumerate((n2 * dim, dim, 1), start=1):
        if strides[axis] != expected:
            _invalid(name, f"axis {axis} stride {strides[axis]} must be {expected}")
    return page, strides[0]


def _prepare_cache(
    query, name, cache, descale, prefix, used, table, indices, lengths, mask
):
    import torch

    if cache is None:
        extras = (indices, lengths, table, used, prefix, descale)
        if any(t is not None for t in extras):
            _invalid(name, "optional cache parameters require the corresponding cache")
        return _Cache(None, None, None, None, 0, query.descale, 0, 0)
    device = query.q.device
    paged = query.layout_kv == "PA_BBND"
    kv_shape = ((None,) if query.layout_kv == "TND" else (None, None)) + (1, DIM)
    _require(
        cache,
        name,
        kv_shape,
        torch.uint8,
        device,
        paged=paged,
        capacity_axes=1 if paged else len(kv_shape) - 2,
    )
    _require_descale(descale, name + "_descale", cache)
    capacity = _capacity(query.layout_kv, cache, prefix, used, query.batch, table, name)
    _validate_sparse(query.q, name, indices, lengths, mask)
    page, pitch = _page_layout(cache, name) if paged else (0, 0)
    if not cache.numel():
        return _Cache(None, None, None, None, 0, query.descale, 0, 0)
    return _Cache(
        cache,
        table if paged else None,
        indices,
        lengths,
        capacity,
        descale,
        page,
        pitch,
    )


def _presence_bits(*values):
    return sum(1 << bit for bit, value in enumerate(values) if value is not None)


def _use_fast_rows(heads, flags, ori, cmp):
    sparse_ori = bool(flags & 1)
    fast_heads = heads in (64, 128) or (heads <= 32 and not sparse_ori)
    if flags & 32 or not fast_heads:
        return False
    return (not sparse_ori or ori.indices.shape[-1] <= 2048) and (
        not flags & 2 or cmp.indices.shape[-1] <= 2048
    )


def _optional_pair(first, second, rank, device):
    """Reuse the present side or reserve one unused workspace slot of the ABI rank."""
    import torch

    if first is None and second is None:
        first = torch.empty((1,) * rank, dtype=torch.int32, device=device)
    return (second if first is None else first, first if second is None else second)


def _launch_tensors(query, ori, cmp, metadata, lengths, sinks, outputs, work):
    q = query.q
    out, lse = outputs
    # Presence flags guard all reads of omitted inputs. No host tensor transforms.
    return _LaunchTensors(
        q,
        ori.tensor if ori.tensor is not None else cmp.tensor,
        cmp.tensor if cmp.tensor is not None else ori.tensor,
        *_optional_pair(ori.table, cmp.table, 2, q.device),
        *_optional_pair(ori.indices, cmp.indices, q.ndim, q.device),
        *_optional_pair(ori.lengths, cmp.lengths, q.ndim - 1, q.device),
        out,
        lse if lse.numel() else query.descale,
        metadata,
        work,
        *(metadata if item is None else item for item in lengths),
        query.descale,
        ori.descale,
        cmp.descale,
        query.descale if sinks is None else sinks,
    )


def _dispatch_program(launch, opts, paged):
    wide_heads = launch.q.shape[-2] > 64
    batched = launch.q.ndim == 4
    if launch.flags & 1 and launch.prep_flags & FAST_ROWS:
        program = _program_sparse_ori(
            opts.has_cmp, bool(opts.lse), wide_heads, paged, batched
        )
    else:
        program = _program(
            opts.has_ori, opts.has_cmp, bool(opts.lse), wide_heads, paged, batched
        )
    program(**launch._asdict())


def _prepare_outputs(query, lengths, sinks, opts):
    import torch

    device = query.q.device
    heads = query.q.shape[-2]
    if lengths.residual is not None:
        if not opts.has_cmp:
            _invalid("cmp_residual_kv", "requires compressed KV")
        _require(
            lengths.residual, "cmp_residual_kv", (query.batch,), torch.int32, device
        )
    if sinks is not None:
        _require(sinks, "sinks", (heads,), torch.float32, device)
    return_lse = opts.lse
    out = torch.empty(query.q.shape, dtype=torch.bfloat16, device=device)
    if query.capacity == -1:
        lse_shape = (1, *query.q.shape[:-1])
    else:
        lse_shape = (query.batch, 1, *query.q.shape[1:-1])
    lse = torch.empty(
        lse_shape if return_lse else (0,), dtype=torch.float32, device=device
    )
    return out, lse


def _prepare_launch(query, ori, cmp, metadata, lengths, sinks, opts, outputs, workers):
    import torch

    device = query.q.device
    heads = query.q.shape[-2]
    flags = _presence_bits(ori.indices, cmp.indices, ori.lengths, cmp.lengths)
    flags |= 16 if opts.lse else 0
    level = getattr(torch.npu, "_get_deterministic_level", lambda: 0)()
    if level == 3:
        flags |= 32
    out, lse = outputs
    rows = query.q.numel() // (heads * DIM)
    slots = BC_SLOTS * min(workers, rows) if level == 3 else 2 * workers

    prep_flags = _presence_bits(
        lengths.uq, lengths.uo, lengths.uc, sinks, lengths.residual
    )
    if _use_fast_rows(heads, flags, ori, cmp):
        prep_flags |= FAST_ROWS
    size = slots * heads * PART_WIDTH if opts.has_ori or opts.has_cmp else 1
    work = torch.empty((size,), dtype=torch.float32, device=device)
    tensors = _launch_tensors(
        query, ori, cmp, metadata, lengths, sinks, (out, lse), work
    )
    launch = _KernelInputs(
        *tensors,
        workers,
        ori.page,
        cmp.page,
        ori.pitch,
        cmp.pitch,
        opts.ratio if opts.has_cmp else 1,
        opts.omask,
        opts.cmask,
        opts.left,
        opts.right,
        flags,
        DIM**-0.5 if opts.scale is None else opts.scale,
        query.capacity,
        ori.capacity,
        cmp.capacity,
        prep_flags,
        query.batch,
    )
    return launch


def _prepare_caches(query, lengths, opts, original, compressed):
    ori_kv, ori_descale, ori_table, ori_indices, ori_topk = original
    cmp_kv, cmp_descale, cmp_table, cmp_indices, cmp_topk = compressed
    ori = _prepare_cache(
        query,
        "ori_kv",
        ori_kv,
        ori_descale,
        lengths.po,
        lengths.uo,
        ori_table,
        ori_indices,
        ori_topk,
        opts.omask,
    )
    cmp = _prepare_cache(
        query,
        "cmp_kv",
        cmp_kv,
        cmp_descale,
        lengths.pc,
        lengths.uc,
        cmp_table,
        cmp_indices,
        cmp_topk,
        opts.cmask,
    )
    return ori, cmp


def quant_sparse_flash_mla(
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
    """Run HiFloat8 attention with independent original and compressed KV sides."""

    has_ori, has_cmp = ori_kv is not None, cmp_kv is not None
    opts = _Options(
        has_ori,
        has_cmp,
        cmp_ratio,
        ori_mask_mode,
        cmp_mask_mode,
        ori_win_left,
        ori_win_right,
        softmax_scale,
        return_softmax_lse,
    )
    _validate_options(layout_q, layout_kv, quant_mode, topk_value_mode, opts)
    query = _prepare_query(
        q, metadata, q_descale, layout_q, layout_kv, cu_seqlens_q, seqused_q
    )
    prefixes = (cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv)
    used = (seqused_q, seqused_ori_kv, seqused_cmp_kv)
    lengths = _SequenceLengths(*prefixes, *used, cmp_residual_kv)

    ori, cmp = _prepare_caches(
        query,
        lengths,
        opts,
        (ori_kv, ori_kv_descale, ori_block_table, ori_sparse_indices, ori_topk_length),
        (cmp_kv, cmp_kv_descale, cmp_block_table, cmp_sparse_indices, cmp_topk_length),
    )
    from ..quant_sparse_flash_mla import _get_available_core_counts

    workers = min(_get_available_core_counts(q.device))
    if metadata.numel() < workers * 17:
        _invalid("metadata", f"expected at least {workers * 17} FA/FD elements")
    outputs = _prepare_outputs(query, lengths, sinks, opts)
    if not q.numel():
        return outputs
    if has_ori and ori.tensor is None:
        lengths = lengths._replace(po=None, uo=None)
        opts = opts._replace(has_ori=False, omask=0, left=-1, right=-1)
    if has_cmp and cmp.tensor is None:
        lengths = lengths._replace(pc=None, uc=None, residual=None)
        opts = opts._replace(has_cmp=False, cmask=0, ratio=1)
    if not opts.has_ori and not opts.has_cmp:
        # Both unused KV slots share one empty view. DSL computes the BSND
        # batch stride as S * DIM (zero), while torch defaults to DIM.
        empty = ori_kv if ori_kv is not None else cmp_kv
        stride = (DIM, DIM, 1)
        if empty.ndim == 4:
            stride = (empty.shape[1] * DIM, *stride)
        ori = ori._replace(tensor=empty.as_strided(empty.shape, stride))
    launch = _prepare_launch(
        query, ori, cmp, metadata, lengths, sinks, opts, outputs, workers
    )
    _dispatch_program(launch, opts, layout_kv == "PA_BBND")
    return outputs
