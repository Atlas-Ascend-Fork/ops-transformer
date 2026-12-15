# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Layout-aware KV producers and whole-row attention for dav-9201."""

from collections import namedtuple

from cannbotdsl import Constexpr, MemLoc, dtypes, from_tensor, is_aic, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg
from cannbotdsl.ops.arch import get_block_idx, is_aiv
from cannbotdsl.ops.arch92 import gather_gm2ub
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.sync import vec_sync_all
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice


_Partition = namedtuple("_Partition", "split first on cn cmp_start oticks")

HEADS = 64
PAGE = 128
QK_PV_GROUP = 5
DIM = 512
CHUNK = 64


@jit
def _metadata_row(cu, stride, batches, rows, b, pos):
    row = dtypes.int64(rows)
    if b < batches:
        if stride == 0:
            row = dtypes.int64(cu[b]) + pos
        else:
            row = dtypes.int64(b) * stride + pos
    return row


@jit
def _fa_range(metadata, core, cu, stride, batches, rows):
    # FA stores a half-open (batch, query, S2) interval and the first FD slot.
    rec = 9 * core
    first, last = dtypes.int64(0), dtypes.int64(0)
    low, high, slot = dtypes.int64(0), dtypes.int64(0), dtypes.int64(0)
    if metadata[rec] != 0:
        first = _metadata_row(
            cu, stride, batches, rows, metadata[rec + 1], metadata[rec + 2]
        )
        last = _metadata_row(
            cu, stride, batches, rows, metadata[rec + 4], metadata[rec + 5]
        )
        low, high = dtypes.int64(metadata[rec + 3]), dtypes.int64(metadata[rec + 6])
        slot = dtypes.int64(metadata[rec + 7])
    return first, last, low, high, slot


@jit
def _fa_tiles(row, first, last, low, high, tiles):
    begin, end = dtypes.int64(0), tiles
    if row == first:
        begin = min(low, tiles)
    if row == last:
        end = min(high, tiles)
    split = (row == first and low > 0) or (row == last and high > 0)
    return begin, end, split


@jit
def _batch_for_row(cu, batch, row, rows, stride):
    # BSND has fixed-size rows. Uniform TND usually resolves in a single probe.
    b = row * batch // rows
    if stride == 0:
        if row < cu[b] or row >= cu[b + 1]:
            lo, hi = 0, batch
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if cu[mid] <= row:
                    lo = mid
                else:
                    hi = mid
            b = lo
    return b


@jit
def _query_span(cu, qlen, b, stride, has_qlen):
    base, capacity = b * dtypes.int64(stride), dtypes.int64(stride)
    if stride == 0:
        base = dtypes.int64(cu[b])
        capacity = dtypes.int64(cu[b + 1]) - base
    used = capacity
    if has_qlen:
        used = dtypes.int64(qlen[b])
    return base, capacity, used


@jit
def _span(b, capacity, prefix, used, has_used):
    # A negative capacity denotes packed TND, zero denotes a paged cache.
    start = dtypes.int64(b) * capacity
    size = capacity
    if capacity < 0:
        start = dtypes.int64(prefix[b])
        size = dtypes.int64(prefix[b + 1]) - start
    length = size
    if has_used != 0:
        length = dtypes.int64(used[b])
    return start, size, length


@jit
def _ori_window(length, used, pos, mask, left, right):
    anchor = length - used + pos
    first, stop = dtypes.int64(0), length
    if mask == 3:
        stop = min(length, anchor + 1)
    if mask == 4:
        if left >= 0:
            first = max(0, anchor - left)
        if right >= 0:
            stop = min(length, anchor + right + 1)
    return first, stop


@jit
def _cmp_visible(length, used, pos, tail, ratio, mask):
    limit = length
    if mask == 3:
        limit = min(length, max(0, length * ratio + tail - used + pos + 1) // ratio)
    return limit


@jit
def _kv_address(table, batch, base, token, page_size, pitch, paged: Constexpr[bool]):
    address = (base + token) * DIM
    if const_expr(paged):
        if page_size == PAGE and pitch == PAGE * DIM:
            column = token // PAGE
            address = dtypes.int64(-1)
            if column < table.shape[1]:
                address = (
                    dtypes.int64(table[batch, column]) * PAGE + token % PAGE
                ) * DIM
        else:
            column = token // page_size
            address = dtypes.int64(-1)
            if column < table.shape[1]:
                address = (
                    dtypes.int64(table[batch, column]) * pitch
                    + (token % page_size) * DIM
                )
    return address


@jit
def _dense_tile(
    source, location, span, dst, copy: Constexpr[bool], paged: Constexpr[bool]
):
    cache, table = source
    batch, base, page_size, pitch = location
    first, pos, end = span
    stop = min(pos + PAGE, end)
    count = dtypes.int64(0)
    if const_expr(not paged):
        at = (base + first + pos) * DIM
        count = stop - pos
        if const_expr(copy):
            mem_copy(dst[0:count, None], cache[at : at + count * DIM].view(count, DIM))
    elif page_size == PAGE and pitch == PAGE * DIM:
        count = max(0, stop - pos)
        if const_expr(copy):
            if count > 0:
                token = first + pos
                column = token // PAGE
                in_page = token % PAGE
                left = min(count, PAGE - in_page)
                at = (dtypes.int64(table[batch, column]) * PAGE + in_page) * DIM
                mem_copy(dst[0:left, None], cache[at : at + left * DIM].view(left, DIM))
                if left < count:
                    at = dtypes.int64(table[batch, column + 1]) * PAGE * DIM
                    rest = count - left
                    mem_copy(
                        dst[left:count, None],
                        cache[at : at + rest * DIM].view(rest, DIM),
                    )
    else:
        while pos < stop:
            token = first + pos
            step = min(stop - pos, page_size - token % page_size)
            at = _kv_address(table, batch, base, token, page_size, pitch, paged)
            if at >= 0 and at + step * DIM <= cache.shape[0]:
                if const_expr(copy):
                    mem_copy(
                        dst[count : count + step, None],
                        cache[at : at + step * DIM].view(step, DIM),
                    )
                count += step
            pos += step
    return stop, count


@jit
def _dense_ori_page_tile(
    dst, cache, table, batch, column, in_page, valid, page_size, pitch
):
    # Continue the logical window across physical pages in the same L1 slot.
    copied = dtypes.int64(0)
    remaining = valid
    if page_size == PAGE and pitch == PAGE * DIM:
        step = min(remaining, PAGE - in_page)
        at = (dtypes.int64(table[batch, column]) * PAGE + in_page) * DIM
        mem_copy(dst[0:step, None], cache[at : at + step * DIM].view(step, DIM))
        in_page += step
        if in_page == PAGE:
            column += 1
            in_page = dtypes.int64(0)
        if step < remaining:
            at = dtypes.int64(table[batch, column]) * PAGE * DIM
            in_page = remaining - step
            mem_copy(
                dst[step:remaining, None],
                cache[at : at + in_page * DIM].view(in_page, DIM),
            )
    else:
        while remaining > 0:
            step = min(remaining, page_size - in_page)
            at = dtypes.int64(-1)
            if column < table.shape[1]:
                at = dtypes.int64(table[batch, column]) * pitch + in_page * DIM
            if at >= 0 and at + step * DIM <= cache.shape[0]:
                mem_copy(
                    dst[copied : copied + step, None],
                    cache[at : at + step * DIM].view(step, DIM),
                )
                copied += step
            remaining -= step
            in_page += step
            if in_page == page_size:
                column += 1
                in_page = dtypes.int64(0)
    return column, in_page


@jit
def _gather_rows(dst, cache, offsets, count):
    gather_gm2ub(dst, cache, offsets, offset_num=count, burst_len=DIM, dst_stride=DIM)


@jit
def _publish_gathered_kv(raw, nz_buffer, slots, valid, issued):
    nz = nz_buffer.view((PAGE + 1) * DIM)
    if valid < issued:
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=8)
            z = reg.vdups(0, dtypes.uint8)
            for i in range(((PAGE + 1) * DIM) // 256):
                reg.vstore(nz, i * 256, z, m)
    if valid > 0:
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=8)
            for t in range(valid):
                for half in range_constexpr(2):
                    data = reg.vload(raw, t * DIM + half * 256)
                    reg.vstore_strided(
                        nz,
                        t * 32 + half * (PAGE + 1) * 256,
                        data,
                        m,
                        block_stride=PAGE + 1,
                        repeat_stride=0,
                    )
    buf = slots.next_write()
    mem_copy(
        from_tensor(
            buf,
            dtype=dtypes.uint8,
            layout=make_layout((DIM // 32, PAGE * 32)),
            data_format="nd",
        ),
        nz_buffer[None, 0 : PAGE * 32],
    )


@jit
def _signed_offsets(pages, indices, offsets, chunks, shift: Constexpr[int]):
    with vf(mode="simd"):
        m = reg.full_mask(elem_bits=32)
        for chunk in range(chunks):
            start = chunk * CHUNK
            idx = reg.vreinterpret(reg.vload(indices, start), dtypes.uint32)
            page = reg.vshr(idx, shift, mask=m)
            block = reg.vreinterpret(reg.vgather(pages, page, mask=m), dtypes.uint32)
            within = reg.vbitwise_and(
                idx, reg.vdups((1 << shift) - 1, dtypes.uint32), mask=m
            )
            lo = reg.vadd(
                reg.vshl(block, shift + 9, mask=m), reg.vshl(within, 9, mask=m), mask=m
            )
            hi = reg.vshr(block, 23 - shift, mask=m)
            a, b = reg.vinterleave(lo, hi)
            reg.vstore(offsets, 2 * start, a, m)
            reg.vstore(offsets, 2 * start + CHUNK, b, m)


@jit
def _linear_offsets(indices, offsets, chunks, row_base):
    # One high word covers 2^23 rows of 512 bytes. Preserve the carry from the low rows.
    with vf(mode="simd"):
        m = reg.full_mask(elem_bits=32)
        low = reg.vdups(dtypes.uint32(row_base % 8388608), dtypes.uint32)
        high = reg.vdups(dtypes.uint32(row_base // 8388608), dtypes.uint32)
        for chunk in range(chunks):
            start = chunk * CHUNK
            idx = reg.vreinterpret(reg.vload(indices, start), dtypes.uint32)
            row = reg.vadd(idx, low, mask=m)
            a, b = reg.vinterleave(
                reg.vshl(row, 9, mask=m),
                reg.vadd(high, reg.vshr(row, 23, mask=m), mask=m),
            )
            reg.vstore(offsets, 2 * start, a, m)
            reg.vstore(offsets, 2 * start + CHUNK, b, m)


@jit
def _certified_linear_offsets(indices, row, width, offsets, staging, base):
    # The prepass proved that all entries before the first sentinel lie inside the visible prefix.
    if width > 0:
        tokens = from_tensor(staging, dtype=dtypes.int32, layout=make_layout((2048,)))
        chunks = (width + CHUNK - 1) // CHUNK
        # The prepass is only used for whole chunks. The rounded load
        # stays in this row, and gather never consumes offsets past width.
        size = chunks * CHUNK
        mem_copy(tokens[0:size], indices[row, 0:size].view(size))
        off32 = from_tensor(offsets, dtype=dtypes.uint32, layout=make_layout((4096,)))
        _linear_offsets(tokens, off32, chunks, base)


@jit
def _row_offsets(
    source,
    selection,
    scratch,
    layout,
    capacity: Constexpr[int],
    paged: Constexpr[bool],
    first,
):
    """Form a compact physical address list in vector-local storage."""
    indices, table = source
    batch, row, width, limit = selection
    offsets, staging = scratch
    base, page_size, pitch = layout
    words = from_tensor(
        staging, dtype=dtypes.int32, layout=make_layout((CHUNK * DIM // 4,))
    )
    pages, tokens = words[0:1024], words[1024 : 1024 + capacity]
    bounds = words[1024 + capacity : 1032 + capacity]
    compact128, compact = _compact_page_modes(paged, capacity, page_size, pitch, table)
    one_page = (
        const_expr(paged and capacity == 2048)
        and limit <= page_size
        and pitch % DIM == 0
        and table.shape[1] > 0
    )
    count = width
    if width > 0:
        # Clear the unused lanes before the unmasked vector table lookup.
        chunks = _stage_offset_tokens(
            width, tokens, indices, row, compact128, pages, table, batch, bounds
        )
        if bounds[0] < first or bounds[1] >= limit:
            count, chunks = _compact_offset_tokens(width, tokens, first, limit)
        _translate_offsets(
            (offsets, pages, tokens),
            (table, batch, base, page_size, pitch),
            (compact128, one_page, compact),
            capacity,
            chunks,
            count,
            paged,
        )
    return count


@jit
def _compact_page_modes(
    paged: Constexpr[bool], capacity: Constexpr[int], page_size, pitch, table
):
    compact128 = (
        const_expr(paged and capacity == 1024)
        and page_size == PAGE
        and pitch == PAGE * DIM
        and table.shape[1] <= 1024
    )
    power_page = const_expr(paged and capacity == 2048) and (
        page_size == 16
        or page_size == 32
        or page_size == 64
        or page_size == 128
        or page_size == 256
        or page_size == 512
        or page_size == 1024
    )
    compact = power_page and pitch == page_size * DIM and table.shape[1] <= 1024
    return compact128, compact


@jit
def _stage_offset_tokens(
    width, tokens, indices, row, compact128, pages, table, batch, bounds
):
    chunks = (width + CHUNK - 1) // CHUNK
    for tail in range(width, chunks * CHUNK):
        tokens[tail] = 0
    mem_copy(tokens[0:width], indices[row, 0:width].view(width))
    if compact128:
        mem_copy(pages[0 : table.shape[1]], table[batch, None].view(table.shape[1]))
    with vf(mode="simd"):
        m = reg.full_mask(elem_bits=32)
        low = reg.vload(tokens, 0)
        high = low
        for chunk in range(1, chunks):
            value = reg.vload(tokens, chunk * CHUNK)
            low = reg.vmin(low, value, mask=m)
            high = reg.vmax(high, value, mask=m)
        reg.vstore_first(bounds, 0, reg.vreduce_min(low, mask=m))
        reg.vstore_first(bounds, 1, reg.vreduce_max(high, mask=m))
    return chunks


@jit
def _compact_offset_tokens(width, tokens, first, limit):
    count = dtypes.int64(0)
    i = 0
    while i < width:
        idx = tokens[i]
        i += 1
        if idx == -1:
            i = width
        if idx >= first and idx < limit:
            tokens[count] = idx
            count += 1
    chunks = (count + CHUNK - 1) // CHUNK
    for tail in range(count, chunks * CHUNK):
        tokens[tail] = 0
    return count, chunks


@jit
def _translate_power_pages(pages, table, batch, page_size, tokens, off32, chunks):
    mem_copy(pages[0 : table.shape[1]], table[batch, None].view(table.shape[1]))
    if page_size == 128:
        _signed_offsets(pages, tokens, off32, chunks, 7)
    elif page_size == 256:
        _signed_offsets(pages, tokens, off32, chunks, 8)
    elif page_size == 16:
        _signed_offsets(pages, tokens, off32, chunks, 4)
    elif page_size == 32:
        _signed_offsets(pages, tokens, off32, chunks, 5)
    elif page_size == 64:
        _signed_offsets(pages, tokens, off32, chunks, 6)
    elif page_size == 512:
        _signed_offsets(pages, tokens, off32, chunks, 9)
    else:
        _signed_offsets(pages, tokens, off32, chunks, 10)


@jit
def _translate_offsets(
    scratch,
    source,
    layout,
    capacity: Constexpr[int],
    chunks,
    count,
    paged: Constexpr[bool],
):
    offsets, pages, tokens = scratch
    table, batch, base, page_size, pitch = source
    compact128, one_page, compact = layout
    off32 = from_tensor(
        offsets, dtype=dtypes.uint32, layout=make_layout((2 * capacity,))
    )
    if const_expr(capacity == 1024):
        if compact128:
            _signed_offsets(pages, tokens, off32, chunks, 7)
        else:
            for i in range(count):
                offsets[i] = _kv_address(
                    table,
                    batch,
                    base,
                    dtypes.int64(tokens[i]),
                    page_size,
                    pitch,
                    paged,
                )
    elif const_expr(not paged):
        _linear_offsets(tokens, off32, chunks, base)
    elif one_page:
        _linear_offsets(
            tokens, off32, chunks, dtypes.int64(table[batch, 0]) * (pitch // DIM)
        )
    elif compact:
        _translate_power_pages(pages, table, batch, page_size, tokens, off32, chunks)
    else:
        for i in range(count):
            offsets[i] = _kv_address(
                table, batch, base, dtypes.int64(tokens[i]), page_size, pitch, paged
            )


@jit
def _count_row_indices(indices, row, width, first, limit):
    i, count = dtypes.int64(0), dtypes.int64(0)
    while i < width:
        token = indices[row, i]
        i += 1
        if token == -1:
            i = width
        elif token >= first and token < limit:
            count += 1
    return count


@jit
def _stage_short_bounds(indices, work, workers):
    # A core transfers consecutive rows together. Each row still owns a 64-byte cache line.
    tokens = Buffer(MemLoc.UB, dtypes.int32, make_layout((16 * 1024,)))
    bounds = Buffer(MemLoc.UB, dtypes.int32, make_layout((16 * 16,)))
    words = from_tensor(work, dtype=dtypes.int32, layout=make_layout((work.shape[0],)))
    rows, width = indices.shape[0], indices.shape[1]
    if is_aiv() and width > 0:
        core = get_block_idx()
        first = rows * core // workers
        stop = rows * (core + 1) // workers
        flat = indices.view(rows * width)
        for row in range(first, stop, 16):
            count = min(stop - row, 16)
            mem_copy(
                tokens[0 : count * width], flat[row * width : (row + count) * width]
            )
            with vf(mode="simd"):
                m = reg.full_mask(elem_bits=32)
                zero = reg.vdups(0, dtypes.int32)
                for c in range_constexpr(4):
                    reg.vstore(bounds, c * CHUNK, zero, m)
                reg.vmem_bar("vst_vst")
                for r in range(count):
                    offset = r * width
                    low = reg.vload(tokens, offset)
                    high = low
                    for chunk in range(1, width // CHUNK):
                        value = reg.vload(tokens, offset + chunk * CHUNK)
                        low = reg.vmin(low, value, mask=m)
                        high = reg.vmax(high, value, mask=m)
                    reg.vstore_first(bounds, r * 16, reg.vreduce_min(low, mask=m))
                    reg.vstore_first(bounds, r * 16 + 1, reg.vreduce_max(high, mask=m))
            at = row * 16
            mem_copy(words[at : at + count * 16], bounds[0 : count * 16])


@jit
def _stage_sparse_bounds(indices, work, workers, find_prefix: Constexpr[bool]):
    # A core transfers consecutive rows together. Each row still owns a 64-byte cache line.
    tokens = Buffer(MemLoc.UB, dtypes.int32, make_layout((16 * 1024,)))
    bounds = Buffer(MemLoc.UB, dtypes.int32, make_layout((16 * 16,)))
    words = from_tensor(work, dtype=dtypes.int32, layout=make_layout((work.shape[0],)))
    rows, width = indices.shape[0], indices.shape[1]
    if is_aiv() and width > 0:
        core = get_block_idx()
        first = rows * core // workers
        stop = rows * (core + 1) // workers
        flat = indices.view(rows * width)
        batch_rows = min(16, (16 * 1024) // width)
        for row in range(first, stop, batch_rows):
            count = min(stop - row, batch_rows)
            mem_copy(
                tokens[0 : count * width], flat[row * width : (row + count) * width]
            )
            _reduce_sparse_bounds(bounds, count, width, tokens, find_prefix)
            at = row * 16
            mem_copy(words[at : at + count * 16], bounds[0 : count * 16])


@jit
def _reduce_sparse_bounds(bounds, count, width, tokens, find_prefix: Constexpr[bool]):
    with vf(mode="simd"):
        m = reg.full_mask(elem_bits=32)
        zero = reg.vdups(0, dtypes.int32)
        for c in range_constexpr(4):
            reg.vstore(bounds, c * CHUNK, zero, m)
        reg.vmem_bar("vst_vst")
        for r in range(count):
            offset = r * width
            low = reg.vload(tokens, offset)
            high = low
            lanes = reg.varange(0, dtypes.int32)
            end = reg.vdups(dtypes.int32(width), dtypes.int32)
            first_negative = end
            if const_expr(find_prefix):
                first_negative = reg.vselect(
                    end, lanes, cond_mask=reg.vges(low, 0, mask=m)
                )
            for chunk in range(1, width // CHUNK):
                value = reg.vload(tokens, offset + chunk * CHUNK)
                low = reg.vmin(low, value, mask=m)
                high = reg.vmax(high, value, mask=m)
                if const_expr(find_prefix):
                    position = reg.vadd(
                        lanes,
                        reg.vdups(dtypes.int32(chunk * CHUNK), dtypes.int32),
                        mask=m,
                    )
                    stopped = reg.vselect(
                        end, position, cond_mask=reg.vges(value, 0, mask=m)
                    )
                    first_negative = reg.vmin(first_negative, stopped, mask=m)
            reg.vstore_first(bounds, r * 16, reg.vreduce_min(low, mask=m))
            reg.vstore_first(bounds, r * 16 + 1, reg.vreduce_max(high, mask=m))
            if const_expr(find_prefix):
                reg.vstore_first(
                    bounds, r * 16 + 2, reg.vreduce_min(first_negative, mask=m)
                )


@jit
def _zero_byte(bits, mask):
    # Detect any zero byte in each uint32 word.
    ones = reg.vdups(0x01010101, dtypes.uint32)
    high = reg.vdups(0x80808080, dtypes.uint32)
    return reg.vbitwise_and(
        reg.vbitwise_and(
            reg.vsub(bits, ones, mask=mask), reg.vnot(bits, mask=mask), mask=mask
        ),
        high,
        mask=mask,
    )


@jit
def _check_hifloat8(raw, workers, staging, seen, cap15: Constexpr[bool]):
    size = raw.shape[0] // 4
    words = from_tensor(raw, dtype=dtypes.uint32, layout=make_layout((size,)))
    chunk = 4096
    for offset in range(
        dtypes.int64(get_block_idx()) * chunk, size, dtypes.int64(workers) * chunk
    ):
        live = min(chunk, size - offset)
        mem_copy(staging[0:live], words[offset : offset + live])
        with vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            invalid = reg.vload(seen, 0)
            sign = reg.vdups(0x80808080, dtypes.uint32)
            for j in range(live // HEADS):
                bits = reg.vload(staging, j * HEADS)
                # The sign-only encoding is NaN. The two infinity codes have magnitude 0x6f.
                nan = _zero_byte(reg.vbitwise_xor(bits, sign, mask=mask), mask)
                if const_expr(cap15):
                    # Magnitude codes 0x40–0x4f and 0x60–0x6f exceed 15 or encode infinity.
                    bit6 = reg.vdups(0x40404040, dtypes.uint32)
                    big = reg.vbitwise_and(
                        reg.vbitwise_and(bits, bit6, mask=mask),
                        reg.vshl(reg.vnot(bits, mask=mask), 2, mask=mask),
                        mask=mask,
                    )
                else:
                    mag = reg.vbitwise_and(
                        bits, reg.vdups(0x7F7F7F7F, dtypes.uint32), mask=mask
                    )
                    big = _zero_byte(
                        reg.vbitwise_xor(
                            mag, reg.vdups(0x6F6F6F6F, dtypes.uint32), mask=mask
                        ),
                        mask,
                    )
                invalid = reg.vbitwise_or(
                    invalid, reg.vbitwise_or(nan, big, mask=mask), mask=mask
                )
            reg.vstore(seen, 0, invalid, mask)


@jit
def _check_dominance_inputs(q, ori, cmp, sinks, work, workers, has_sink):
    core = get_block_idx()
    staging = Buffer(MemLoc.UB, dtypes.uint32, make_layout((4096,)))
    seen = Buffer(MemLoc.UB, dtypes.uint32, make_layout((HEADS,)))
    result = Buffer(MemLoc.UB, dtypes.float32, make_layout((HEADS,)))
    with vf(mode="simd"):
        mask = reg.full_mask(elem_bits=32)
        reg.vstore(seen, 0, reg.vdups(0, dtypes.uint32), mask)
    _check_hifloat8(
        q.view(q.shape[0] * q.shape[1] * DIM), workers, staging, seen, False
    )
    _check_hifloat8(ori, workers, staging, seen, False)
    _check_hifloat8(cmp, workers, staging, seen, True)
    bad_sink = False
    if has_sink:
        for head in range(core, q.shape[1], workers):
            value = sinks[head]
            if not (-3.4028234663852886e38 <= value and value <= 3.4028234663852886e38):
                bad_sink = True
    with vf(mode="simd"):
        mask = reg.full_mask(elem_bits=32)
        nz = reg.vne(reg.vload(seen, 0), reg.vdups(0, dtypes.uint32), mask=mask)
        bad = reg.vdups(1.0, dtypes.float32)
        if not bad_sink:
            bad = reg.vselect(bad, reg.vdups(0.0, dtypes.float32), cond_mask=nz)
            bad = reg.vdup(reg.vreduce_max(bad, mask=mask), mask=mask)
        reg.vstore(result, 0, bad, mask)
    mem_copy(work[core * 16 : core * 16 + 16], result[0:16])
    vec_sync_all()


@jit
def _short_compressed_rows(metadata, cu, stride, batch, rows, ccap, pc, uc, prep_flags):
    start, end, _, _, _ = _fa_range(metadata, get_block_idx(), cu, stride, batch, rows)
    fits = True
    if start < end:
        b = _batch_for_row(cu, batch, start, rows, stride)
        last = _batch_for_row(cu, batch, end - 1, rows, stride)
        while b <= last and fits:
            _, _, length = _span(b, ccap, pc, uc, prep_flags & 4)
            fits = length <= PAGE
            b += 1
    return fits


@jit
def _fits_ori_pair(metadata, cu, used_q, stride, batch, rows, left, prep_flags):
    # With an open right window, each query sees at most used_q + left ORI tokens.
    start, end, _, _, _ = _fa_range(metadata, get_block_idx(), cu, stride, batch, rows)
    fits = True
    if start < end:
        b = _batch_for_row(cu, batch, start, rows, stride)
        last = _batch_for_row(cu, batch, end - 1, rows, stride)
        while b <= last and fits:
            _, _, used = _query_span(cu, used_q, b, stride, prep_flags & 1)
            fits = used + left <= 2 * PAGE
            b += 1
    return fits


class WholeRowAttention:
    def __init__(
        self,
        mode,
        wide_heads,
        small_heads=False,
        short_sparse=False,
        paged=False,
        has_lse=False,
    ):
        self.has_lse = has_lse
        self.groups = 2 if wide_heads else 1
        self.mode = mode
        self.ori_sparse = False
        self.cmp_sparse = mode == "csa"
        self.swa = mode in ("swa", "dense_row")
        self.multi_swa = mode == "dense_row"
        self.same_side_pair = False
        self.single_tile_pair = False
        self.reuse_window_kv = False
        self.prefetch_window_v = False
        self.prefetch_window_softmax = False
        self.resident_cmp = False
        # Use full-row Q DMA, prefetch V and scale partial sums as they arrive.
        self.prefetch_dn = False
        self.small_heads = small_heads
        self.short_sparse = short_sparse
        self.prefetch_sparse_v = (
            short_sparse and paged and not wide_heads and not has_lse
        )
        self.paged = paged
        self.offset_capacity = 1024 if short_sparse else 2048
        self.tile_heads = (16 if self.swa else 32) if small_heads else HEADS
        self.live_heads = HEADS
        self.output_heads = self.tile_heads
        self.share_idle_core = False
        self.pv_width = 2 * PAGE if mode == "csa" and not small_heads else DIM

    def _buffers(self, pair: Constexpr[bool]):
        fp, byte, hf = dtypes.float32, dtypes.uint8, dtypes.hifloat8
        self._allocate_query_and_kv(byte, hf)
        matrix, dual = self._allocate_cube_tiles(byte, hf, fp)
        self._allocate_row_stats(matrix, fp, dual, pair)
        # Keep the two 32-byte P fragments on different UB banks.
        self.p_stride = PAGE + 1 if self.prefetch_dn and self.cmp_sparse else PAGE
        self._allocate_probability_views(byte, matrix, hf)

    def _allocate_query_and_kv(self, byte, hf):
        if self.prefetch_dn:
            self.full_query = Buffer(
                MemLoc.L1, byte, make_layout((HEADS, DIM)), data_format="nz"
            )
            self.query = [
                tile_slice(self.full_query, (HEADS, 256), (0, i)) for i in range(2)
            ]
        elif self.prefetch_window_softmax:
            self.queries = RingBuffer(
                MemLoc.L1, byte, make_layout((HEADS, DIM)), depth=2, data_format="nz"
            )
        else:
            self.query = [
                Buffer(
                    MemLoc.L1,
                    byte,
                    make_layout((self.tile_heads, 256)),
                    data_format="nz",
                )
                for _ in range(2)
            ]
        if not (self.ori_sparse and self.cmp_sparse):
            if self.reuse_window_kv:
                self.window_kv = [
                    Buffer(MemLoc.L1, hf, make_layout((PAGE, DIM)), data_format="nz")
                    for _ in range(2)
                ]
            else:
                self.kv = RingBuffer(
                    MemLoc.L1,
                    hf,
                    make_layout((PAGE, DIM)),
                    depth=2 if self.single_tile_pair else 3,
                    data_format="nz",
                )
        if self.resident_cmp:
            self.cmp_bank = [
                Buffer(MemLoc.L1, hf, make_layout((PAGE, DIM)), data_format="nz")
                for _ in range(4)
            ]

    def _allocate_cube_tiles(self, byte, hf, fp):
        matrix = (self.tile_heads, PAGE) if self.swa else (PAGE, self.tile_heads)
        self.p = RingBuffer(
            MemLoc.L1,
            byte,
            make_layout(matrix),
            depth=1
            if self.single_tile_pair and not self.prefetch_window_softmax
            else 2,
            data_format="nz",
        )
        self.a = RingBuffer(
            MemLoc.L0A, hf, make_layout((PAGE, 256)), depth=2, data_format="nz"
        )
        dual = (self.prefetch_dn or self.prefetch_sparse_v) and self.pv_width == 256
        self.b = RingBuffer(
            MemLoc.L0B,
            hf,
            make_layout((self.pv_width, PAGE)),
            depth=2 if dual else 1,
            data_format="nz",
        )
        self.l0score = Buffer(MemLoc.L0C, fp, make_layout(matrix))
        if dual:
            self.pv_tiles = RingBuffer(
                MemLoc.L0C, fp, make_layout((self.tile_heads, self.pv_width)), depth=2
            )
        else:
            self.l0out = Buffer(
                MemLoc.L0C, fp, make_layout((self.tile_heads, self.pv_width))
            )
        return matrix, dual

    def _allocate_row_stats(self, matrix, fp, dual, pair: Constexpr[bool]):
        # DN softmax reads a 64-float register. The last 32-head row needs a guard row.
        score_storage = (
            (PAGE + 1, self.tile_heads) if self.small_heads and not self.swa else matrix
        )
        self.score = RingBuffer(MemLoc.UB, fp, make_layout(score_storage), depth=1)
        self.product = RingBuffer(
            MemLoc.UB,
            fp,
            make_layout((self.tile_heads, self.pv_width)),
            depth=2 if dual and not self.cmp_sparse else 1,
        )
        if pair:
            self.original_pv = RingBuffer(
                MemLoc.UB, fp, make_layout((HEADS, DIM)), depth=1
            )
        elif not self.single_tile_pair:
            self.acc = Buffer(MemLoc.UB, fp, make_layout((self.tile_heads, DIM)))
        self.stats = Buffer(
            MemLoc.UB, fp, make_layout(((4 if self.single_tile_pair else 5) * HEADS,))
        )
        if self.prefetch_window_softmax or self.same_side_pair:
            self.next_stats = Buffer(MemLoc.UB, fp, make_layout((4 * HEADS,)))

    def _allocate_sparse_channels(self, hf):
        if self.cmp_sparse:
            self.cmp_sparse_kv = RingBuffer(
                MemLoc.L1, hf, make_layout((PAGE, DIM)), depth=2, data_format="nz"
            )
            if self.ori_sparse:
                self.ori_sparse_kv = RingBuffer(
                    MemLoc.L1,
                    hf,
                    make_layout((PAGE, DIM)),
                    depth=2,
                    data_format="nz",
                )
        else:
            self.sparse0 = RingBuffer(
                MemLoc.L1, hf, make_layout((PAGE, DIM)), depth=1, data_format="nz"
            )
            self.sparse1 = RingBuffer(
                MemLoc.L1, hf, make_layout((PAGE, DIM)), depth=1, data_format="nz"
            )
            self.sparse2 = RingBuffer(
                MemLoc.L1, hf, make_layout((PAGE, DIM)), depth=1, data_format="nz"
            )

    def _allocate_gather_views(self, byte):
        self.gather_in = Buffer(MemLoc.UB, byte, make_layout((PAGE, DIM)))
        self.gather_nz = Buffer(
            MemLoc.UB, byte, make_layout((DIM // 32, (PAGE + 1) * 32))
        )
        if not self.short_sparse and not self.prefetch_dn:
            # Long prefill uses this storage after P is published to L1.
            self.nz_p = self.gather_nz.view((PAGE + 1) * DIM)[
                0 : PAGE * self.tile_heads
            ].view(self.tile_heads // 32, PAGE * 32)
        self.row_offsets = Buffer(
            MemLoc.UB, dtypes.int64, make_layout((self.offset_capacity,))
        )
        if self.prefetch_dn:
            self.row_out = from_tensor(
                self.gather_in.view(PAGE * DIM),
                dtype=dtypes.bfloat16,
                layout=make_layout((self.tile_heads, DIM)),
            )
        self.out = from_tensor(
            self.gather_in.view(PAGE * DIM),
            dtype=dtypes.bfloat16,
            layout=make_layout((self.tile_heads, self.pv_width)),
        )

    def _allocate_probability_views(self, byte, matrix, hf):
        if self.mode == "csa":
            if self.short_sparse or self.prefetch_dn:
                self.nz_p = Buffer(
                    MemLoc.UB,
                    byte,
                    make_layout(
                        (
                            matrix[1] // 32,
                            (
                                matrix[0]
                                + (1 if self.prefetch_dn and self.cmp_sparse else 0)
                            )
                            * 32,
                        )
                    ),
                )
            self._allocate_sparse_channels(hf)
            self._allocate_gather_views(byte)
        else:
            self.nz_p = Buffer(
                MemLoc.UB,
                byte,
                make_layout(
                    (
                        matrix[1] // 32,
                        (matrix[0] + (1 if self.prefetch_dn and self.cmp_sparse else 0))
                        * 32,
                    )
                ),
            )
            self.out = Buffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((self.output_heads, self.pv_width)),
            )

    @jit
    def _load_query(self, target, query, group, start: Constexpr[int]):
        if const_expr(self.prefetch_dn):
            mem_copy(
                self.full_query,
                query[group : group + HEADS, None],
                copy_options(l2_cache_ctl=4),
            )
        elif const_expr(self.small_heads):
            live = self.live_heads
            mem_copy(
                target[0:live, None],
                query[group : group + live, start : start + 256],
                copy_options(l2_cache_ctl=4),
            )
        else:
            mem_copy(
                target,
                query[group : group + HEADS, start : start + 256],
                copy_options(l2_cache_ctl=4),
            )

    @jit
    def _cube_score(self, kv, n: Constexpr[int], query, group, load_tail):
        score = from_tensor(
            self.l0score,
            layout=make_layout(
                (n, self.tile_heads) if not self.swa else (self.tile_heads, n)
            ),
        )
        # Two 256-wide issues cover D=512, with both MTE1 operands prepared
        # together before each MMAD. Each ping-pong L0A slot fits in 32 KiB.
        if const_expr(self.prefetch_window_softmax):
            whole = self.queries.next_read()
        for half in range_constexpr(2):
            ks = tile_slice(kv, (PAGE, 256), (0, half))[0:n, None]
            if const_expr(not self.swa):
                a = from_tensor(self.a.next_write(), layout=make_layout((n, 256)))
                b = from_tensor(
                    self.b.next_write(), layout=make_layout((self.tile_heads, 256))
                )
                mem_copy(a, ks)
                mem_copy(b, from_tensor(self.query[half], dtype=dtypes.hifloat8))
            else:
                a = from_tensor(
                    self.a.next_write(), layout=make_layout((self.tile_heads, 256))
                )
                b = from_tensor(self.b.next_write(), layout=make_layout((n, 256)))
                if const_expr(self.prefetch_window_softmax):
                    part = tile_slice(whole, (HEADS, 256), (0, half))
                    mem_copy(a, from_tensor(part, dtype=dtypes.hifloat8))
                else:
                    mem_copy(a, from_tensor(self.query[half], dtype=dtypes.hifloat8))
                mem_copy(b, ks)
            matmul(score, a, b, init=half == 0, unit_flag=3 if half == 1 else 2)
            if const_expr(
                half == 0 and not self.prefetch_dn and not self.prefetch_window_softmax
            ):
                if load_tail:
                    self._load_query(self.query[1], query, group, 256)
        score_ub = self.score.next_write()
        if const_expr(not self.swa):
            mem_copy(score_ub[0:n, None], score, copy_options(unit_flag=3))
        else:
            mem_copy(score_ub[None, 0:n], score, copy_options(unit_flag=3))

    @jit
    def _cube_pv(self, kv, valid, pair: Constexpr[bool], keep_original):
        if const_expr((self.prefetch_dn or self.prefetch_sparse_v) and not pair):
            # Start loading V before waiting for the score's softmax.
            self._prefetched_pv(valid, kv)
        elif const_expr(self.prefetch_window_v):
            # Read V through MTE1 before that pipe waits for probabilities.
            v = from_tensor(self.b.next_write(), layout=make_layout((DIM, valid)))
            tile = tile_slice(kv, (PAGE, DIM), (0, 0))[0:valid, None]
            mem_copy(v, tile.permute(1, 0))
            p = from_tensor(self.p.next_read(), dtype=dtypes.hifloat8)
            a = from_tensor(
                self.a.next_write(), layout=make_layout((self.tile_heads, valid))
            )
            mem_copy(a, p[None, 0:valid])
            product = self.l0out
            matmul(product, a, v, init=True, unit_flag=3)
            mem_copy(self.product.next_write(), product, copy_options(unit_flag=3))
        else:
            self._tiled_pv(valid, kv, pair, keep_original)

    @jit
    def _prefetched_pv(self, valid, kv):
        v = from_tensor(self.b.next_write(), layout=make_layout((self.pv_width, valid)))
        tile = tile_slice(kv, (PAGE, self.pv_width), (0, 0))[0:valid, None]
        mem_copy(v, tile.permute(1, 0))
        p = from_tensor(self.p.next_read(), dtype=dtypes.hifloat8)
        a = from_tensor(
            self.a.next_write(), layout=make_layout((self.tile_heads, valid))
        )
        mem_copy(a, p[0:valid, None].permute(1, 0))
        if const_expr(self.pv_width == 256):
            first = self.pv_tiles.next_write()
            matmul(first, a, v, init=True, unit_flag=3)
            mem_copy(self.product.next_write(), first, copy_options(unit_flag=3))
            v1 = from_tensor(
                self.b.next_write(), layout=make_layout((self.pv_width, valid))
            )
            tile1 = tile_slice(kv, (PAGE, self.pv_width), (0, 1))[0:valid, None]
            mem_copy(v1, tile1.permute(1, 0))
            second = self.pv_tiles.next_write()
            matmul(second, a, v1, init=True, unit_flag=3)
            mem_copy(self.product.next_write(), second, copy_options(unit_flag=3))
        else:
            matmul(self.l0out, a, v, init=True, unit_flag=3)
            mem_copy(self.product.next_write(), self.l0out, copy_options(unit_flag=3))

    @jit
    def _tiled_pv(self, valid, kv, pair: Constexpr[bool], keep_original):
        # P is published as [token, head] NZ. Both operands are transposed
        # for PV. Restrict K to valid tokens even on shared HCA prefix tiles.
        p = self.p.next_read()
        a = from_tensor(
            self.a.next_write(), layout=make_layout((self.tile_heads, valid))
        )
        if const_expr(not self.swa):
            probs = from_tensor(p, dtype=dtypes.hifloat8)
            mem_copy(a, probs[0:valid, None].permute(1, 0))
        else:
            probs = from_tensor(p, dtype=dtypes.hifloat8)
            mem_copy(a, probs[None, 0:valid])
        for col in range_constexpr(DIM // self.pv_width):
            b = from_tensor(
                self.b.next_write(), layout=make_layout((self.pv_width, valid))
            )
            ks = tile_slice(kv, (PAGE, self.pv_width), (0, col))[0:valid, None]
            mem_copy(b, ks.permute(1, 0))
            product = self.l0out
            matmul(product, a, b, init=True, unit_flag=3)
            if const_expr(pair):
                if keep_original:
                    mem_copy(
                        self.original_pv.next_write(),
                        product,
                        copy_options(unit_flag=3),
                    )
                else:
                    mem_copy(
                        self.product.next_write(),
                        product,
                        copy_options(unit_flag=3),
                    )
            else:
                mem_copy(self.product.next_write(), product, copy_options(unit_flag=3))

    @jit
    def _update(
        self,
        first: Constexpr[bool],
        finish: Constexpr[bool],
        scale,
        previous_scale,
        out,
        group,
        alpha_slot: Constexpr[int] = 2,
        scaled_acc: Constexpr[bool] = False,
        stats_slot: Constexpr[int] = 0,
    ):
        stats = self.stats if const_expr(stats_slot == 0) else self.next_stats
        for col in range_constexpr(DIM // self.pv_width):
            pv = self.product.next_read()
            with vf(mode="simd"):
                m = reg.full_mask(elem_bits=32)
                for h in range(self.live_heads):
                    alpha = reg.vload_broadcast(stats, alpha_slot * HEADS + h)
                    norm = reg.vload_broadcast(stats, 3 * HEADS + h)
                    for lane in range_constexpr(self.pv_width // HEADS):
                        offset = h * self.pv_width + lane * HEADS
                        off = h * DIM + col * self.pv_width + lane * HEADS
                        x = reg.vload(pv, offset)
                        if const_expr(not first):
                            old = reg.vload(self.acc, off)
                            if const_expr(not scaled_acc):
                                old = reg.vmuls(old, previous_scale, mask=m)
                            x = reg.vadd(
                                reg.vmul(old, alpha, mask=m),
                                reg.vmuls(x, scale, mask=m),
                                mask=m,
                            )
                        elif const_expr(finish or scaled_acc):
                            x = reg.vmuls(x, scale, mask=m)
                        if const_expr(finish):
                            self._store_final_lanes(x, norm, m, off, offset)
                        else:
                            reg.vstore(self.acc, off, x, m)
            if const_expr(finish and not (self.prefetch_dn and self.cmp_sparse)):
                self._store_output(out, group, col)
        if const_expr(finish and self.prefetch_dn and self.cmp_sparse):
            mem_copy(out[group : group + HEADS, None], self.row_out)

    @jit
    def _store_final_lanes(self, x, norm, m, off, offset):
        y = reg.vmul(x, norm, mask=m)
        bf = reg.vcast(
            y,
            dtypes.bfloat16,
            mask=m,
            rounding=reg.RoundingMode.RNA,
        )
        if const_expr(self.prefetch_dn and self.cmp_sparse):
            reg.vstore_pack(
                self.row_out,
                off,
                bf,
                m,
                pack_mode=reg.PackMode.B32_TO_B16,
            )
        else:
            reg.vstore_pack(
                self.out,
                offset,
                bf,
                m,
                pack_mode=reg.PackMode.B32_TO_B16,
            )

    @jit
    def _store_output(self, out, group, col: Constexpr[int]):
        if const_expr(self.small_heads):
            live = self.live_heads
            mem_copy(
                out[
                    group : group + live,
                    col * self.pv_width : (col + 1) * self.pv_width,
                ],
                self.out[0:live, None],
            )
        else:
            mem_copy(
                out[
                    group : group + HEADS,
                    col * self.pv_width : (col + 1) * self.pv_width,
                ],
                self.out,
            )

    @jit
    def _issue_sparse(self, source, start, count):
        if count > 0:
            _gather_rows(
                self.gather_in, source, self.row_offsets[start : start + count], count
            )

    @jit
    def _softmax_rows(self, score, valid, qk_scale, stats_slot: Constexpr[int] = 0):
        # Each head fits in two FP32 registers. Keep both halves live through
        # max, exp and sum, then write the HiFloat8 probabilities in L1 order.
        stats = self.stats if const_expr(stats_slot == 0) else self.next_stats
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=32)
            byte_mask, _ = reg.update_mask(64, elem_bits=8)
            lane = reg.varange(0, dtypes.int32)
            invalid0 = reg.vges(lane, dtypes.int32(valid), mask=m)
            invalid1 = reg.vges(lane, dtypes.int32(valid - 64), mask=m)
            neg_inf = reg.vreinterpret(
                reg.vdups(0xFF800000, dtypes.uint32), dtypes.float32
            )
            nz = self.nz_p.view(self.tile_heads * PAGE)
            for h in range(self.live_heads):
                x, y = self._normalize_row(
                    qk_scale, score, m, h, neg_inf, invalid0, invalid1, stats
                )
                self._pack_row_halves(x, y, m, nz, h, byte_mask)
        # PV consumes P independently of the reciprocal used by the output stage.
        p = self.p.next_write()
        mem_copy(
            from_tensor(
                p, layout=make_layout((4, self.tile_heads * 32)), data_format="nd"
            ),
            self.nz_p,
        )
        with vf(mode="simd"):
            reg.vmem_bar("vst_vld")
            m = reg.full_mask(elem_bits=32)
            one = reg.vdups(1.0, dtypes.float32)
            sums = reg.vmuls(reg.vload(stats, HEADS), 16.0, mask=m)
            reg.vstore(
                stats, 3 * HEADS, reg.vdiv(one, sums, mask=m, precision_mode=True), m
            )

    @jit
    def _pack_row_halves(self, x, y, m, nz, h, byte_mask):
        for half in range_constexpr(2):
            w = x if half == 0 else y
            encoded = reg.vcast(
                reg.vmuls(w, 16.0, mask=m),
                dtypes.hifloat8,
                rounding=reg.RoundingMode.RNA,
                reg_layout=reg.RegLayout.ZERO,
                mask=m,
            )
            bits = reg.vreinterpret_lanes(encoded, dtypes.uint32)
            packed = reg.vpack(
                reg.vpack(bits, dtypes.uint16, part="lower"),
                dtypes.uint8,
                part="lower",
            )
            reg.vstore_strided(
                nz,
                h * 32 + half * 64 * self.tile_heads,
                packed,
                byte_mask,
                block_stride=self.tile_heads,
                repeat_stride=0,
            )

    @jit
    def _normalize_row(self, qk_scale, score, m, h, neg_inf, invalid0, invalid1, stats):
        x = reg.vmuls(reg.vload(score, h * PAGE), qk_scale, mask=m)
        y = reg.vmuls(reg.vload(score, h * PAGE + 64), qk_scale, mask=m)
        x = reg.vselect(neg_inf, x, cond_mask=invalid0)
        y = reg.vselect(neg_inf, y, cond_mask=invalid1)
        old = reg.vload_broadcast(stats, h)
        maximum = reg.vdup(reg.vreduce_max(reg.vmax(x, y, mask=m), mask=m), mask=m)
        maximum = reg.vmax(maximum, old, mask=m)
        alpha = reg.vexp_sub(old, maximum, mask=m)
        x = reg.vexp_sub(x, maximum, mask=m)
        y = reg.vexp_sub(y, maximum, mask=m)
        partial = reg.vdup(reg.vreduce_sum(reg.vadd(x, y, mask=m), mask=m), mask=m)
        if const_expr(self.multi_swa):
            prev = reg.vload_broadcast(stats, HEADS + h)
            total = reg.vadd(reg.vmul(prev, alpha, mask=m), partial, mask=m)
            reg.vstore_first(stats, h, maximum)
            reg.vstore_first(stats, 2 * HEADS + h, alpha)
        else:
            total = reg.vadd(alpha, partial, mask=m)
            if const_expr(self.has_lse):
                reg.vstore_first(stats, 2 * HEADS + h, maximum)
        reg.vstore_first(stats, HEADS + h, total)
        return x, y

    def _pack_dn_probability(self, nz, token, weight, mask, byte_mask):
        encoded = reg.vcast(
            reg.vmuls(weight, 16.0, mask=mask),
            dtypes.hifloat8,
            rounding=reg.RoundingMode.RNA,
            reg_layout=reg.RegLayout.ZERO,
            mask=mask,
        )
        bits = reg.vreinterpret_lanes(encoded, dtypes.uint32)
        packed = reg.vpack(
            reg.vpack(bits, dtypes.uint16, part="lower"), dtypes.uint8, part="lower"
        )
        reg.vstore_strided(
            nz,
            token * 32,
            packed,
            byte_mask,
            block_stride=self.p_stride,
            repeat_stride=0,
        )

    @jit
    def _softmax_dn(
        self, score, valid, scale, last, scale_min_once: Constexpr[bool] = False
    ):
        # Lanes hold independent heads. Reduce four tokens at a time
        # without horizontal reductions or scalar broadcasts per head.
        aligned = valid // 4 * 4
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=32)
            if const_expr(self.small_heads):
                m, _ = reg.update_mask(self.live_heads, elem_bits=32)
            mb, _ = reg.update_mask(self.live_heads, elem_bits=8)
            old = reg.vload(self.stats, 0)
            maximum = old
            maximum = self._dn_maximum(
                scale_min_once, valid, scale, aligned, score, m, old, maximum
            )
            alpha = reg.vexp_sub(old, maximum, mask=m)
            if const_expr(self.mode == "csa"):
                if valid == 0:
                    alpha = reg.vdups(1.0, dtypes.float32)
            total = reg.vmul(reg.vload(self.stats, HEADS), alpha, mask=m)
            nz = self.nz_p.view(self.p_stride * self.tile_heads)
            total = self._pack_aligned_scores(
                aligned, scale, score, m, maximum, total, nz, mb
            )
            total = self._pack_tail_scores(
                aligned, valid, scale, score, m, maximum, total, nz, mb
            )
            self._store_dn_stats(maximum, m, total, alpha, last)
        self._publish_dn_probability()

    @jit
    def _max_from_negative_scale(self, aligned, score, m, valid, old, scale):
        # A negative finite FP32 scale turns the raw minimum into the scaled maximum.
        raw_min = reg.vreinterpret(reg.vdups(0x7F800000, dtypes.uint32), dtypes.float32)
        for i in range(aligned // 4):
            token = i * 4
            a = reg.vload(score, token * self.tile_heads)
            b = reg.vload(score, (token + 1) * self.tile_heads)
            c = reg.vload(score, (token + 2) * self.tile_heads)
            d = reg.vload(score, (token + 3) * self.tile_heads)
            pair0 = reg.vmin(a, b, mask=m)
            pair1 = reg.vmin(c, d, mask=m)
            raw_min = reg.vmin(raw_min, reg.vmin(pair0, pair1, mask=m), mask=m)
        for token in range(aligned, valid):
            raw_min = reg.vmin(
                raw_min, reg.vload(score, token * self.tile_heads), mask=m
            )
        maximum = reg.vmax(old, reg.vmuls(raw_min, scale, mask=m), mask=m)
        return maximum

    @jit
    def _max_from_positive_scale(self, aligned, score, m, valid, old, scale):
        # For positive finite scales, reduce before applying the scale.
        raw_max = reg.vreinterpret(reg.vdups(0xFF800000, dtypes.uint32), dtypes.float32)
        for i in range(aligned // 4):
            token = i * 4
            a = reg.vload(score, token * self.tile_heads)
            b = reg.vload(score, (token + 1) * self.tile_heads)
            c = reg.vload(score, (token + 2) * self.tile_heads)
            d = reg.vload(score, (token + 3) * self.tile_heads)
            pair0 = reg.vmax(a, b, mask=m)
            pair1 = reg.vmax(c, d, mask=m)
            raw_max = reg.vmax(raw_max, reg.vmax(pair0, pair1, mask=m), mask=m)
        for token in range(aligned, valid):
            raw_max = reg.vmax(
                raw_max, reg.vload(score, token * self.tile_heads), mask=m
            )
        maximum = reg.vmax(old, reg.vmuls(raw_max, scale, mask=m), mask=m)
        return maximum

    @jit
    def _max_from_scaled_scores(self, aligned, scale, score, m, maximum, valid):
        for i in range(aligned // 4):
            t = i * 4
            a = reg.vmuls(reg.vload(score, (t + 0) * self.tile_heads), scale, mask=m)
            b = reg.vmuls(reg.vload(score, (t + 1) * self.tile_heads), scale, mask=m)
            c = reg.vmuls(reg.vload(score, (t + 2) * self.tile_heads), scale, mask=m)
            d = reg.vmuls(reg.vload(score, (t + 3) * self.tile_heads), scale, mask=m)
            maximum = reg.vmax(
                maximum,
                reg.vmax(reg.vmax(a, b, mask=m), reg.vmax(c, d, mask=m), mask=m),
                mask=m,
            )
        for t in range(aligned, valid):
            maximum = reg.vmax(
                maximum,
                reg.vmuls(reg.vload(score, t * self.tile_heads), scale, mask=m),
                mask=m,
            )
        return maximum

    @jit
    def _dn_maximum(
        self,
        scale_min_once: Constexpr[bool],
        valid,
        scale,
        aligned,
        score,
        m,
        old,
        maximum,
    ):
        use_raw_min = False
        if const_expr(scale_min_once):
            use_raw_min = valid > 0 and scale < 0.0 and scale >= -3.4028234663852886e38
        use_raw_max = False
        if const_expr(self.prefetch_dn and not self.resident_cmp):
            use_raw_max = valid > 0 and scale > 0.0 and scale <= 3.4028234663852886e38
        if use_raw_min:
            maximum = self._max_from_negative_scale(
                aligned, score, m, valid, old, scale
            )
        elif use_raw_max:
            maximum = self._max_from_positive_scale(
                aligned, score, m, valid, old, scale
            )
        else:
            maximum = self._max_from_scaled_scores(
                aligned, scale, score, m, maximum, valid
            )
        return maximum

    @jit
    def _pack_aligned_scores(self, aligned, scale, score, m, maximum, total, nz, mb):
        for i in range(aligned // 4):
            t = i * 4
            a = reg.vexp_sub(
                reg.vmuls(reg.vload(score, t * self.tile_heads), scale, mask=m),
                maximum,
                mask=m,
            )
            b = reg.vexp_sub(
                reg.vmuls(reg.vload(score, (t + 1) * self.tile_heads), scale, mask=m),
                maximum,
                mask=m,
            )
            c = reg.vexp_sub(
                reg.vmuls(reg.vload(score, (t + 2) * self.tile_heads), scale, mask=m),
                maximum,
                mask=m,
            )
            d = reg.vexp_sub(
                reg.vmuls(reg.vload(score, (t + 3) * self.tile_heads), scale, mask=m),
                maximum,
                mask=m,
            )
            total = reg.vadd(
                total,
                reg.vadd(reg.vadd(a, b, mask=m), reg.vadd(c, d, mask=m), mask=m),
                mask=m,
            )
            self._pack_dn_probability(nz, t, a, m, mb)
            self._pack_dn_probability(nz, t + 1, b, m, mb)
            self._pack_dn_probability(nz, t + 2, c, m, mb)
            self._pack_dn_probability(nz, t + 3, d, m, mb)
        return total

    @jit
    def _pack_tail_scores(
        self, aligned, valid, scale, score, m, maximum, total, nz, mb
    ):
        for t in range(aligned, valid):
            weight = reg.vexp_sub(
                reg.vmuls(reg.vload(score, t * self.tile_heads), scale, mask=m),
                maximum,
                mask=m,
            )
            total = reg.vadd(total, weight, mask=m)
            self._pack_dn_probability(nz, t, weight, m, mb)
        if const_expr(self.mode == "csa"):
            if valid < PAGE:
                zero = reg.vdups(0, dtypes.uint8)
                # PV reads only valid K. Zero the last physical 32-byte block.
                stop = (
                    ((valid + 31) // 32) * 32 if const_expr(self.prefetch_dn) else PAGE
                )
                for t in range(valid, stop):
                    reg.vstore_strided(
                        nz,
                        t * 32,
                        zero,
                        mb,
                        block_stride=self.p_stride,
                        repeat_stride=0,
                    )
        return total

    @jit
    def _store_dn_stats(self, maximum, m, total, alpha, last):
        reg.vstore(self.stats, 0, maximum, m)
        reg.vstore(self.stats, HEADS, total, m)
        if const_expr(self.prefetch_dn and self.mode == "hca"):
            reg.vstore(self.stats, 4 * HEADS, reg.vload(self.stats, 2 * HEADS), m)
        reg.vstore(self.stats, 2 * HEADS, alpha, m)
        if last:
            denom = reg.vmuls(total, 16.0, mask=m)
            reg.vstore(
                self.stats,
                3 * HEADS,
                reg.vdiv(
                    reg.vdups(1.0, dtypes.float32),
                    denom,
                    mask=m,
                    precision_mode=True,
                ),
                m,
            )

    @jit
    def _publish_dn_probability(self):
        p = self.p.next_write()
        if const_expr(self.prefetch_dn and self.cmp_sparse):
            mem_copy(
                from_tensor(
                    p,
                    layout=make_layout((self.tile_heads // 32, PAGE * 32)),
                    data_format="nd",
                ),
                self.nz_p[None, 0 : PAGE * 32],
            )
        else:
            mem_copy(
                from_tensor(
                    p,
                    layout=make_layout((self.tile_heads // 32, PAGE * 32)),
                    data_format="nd",
                ),
                self.nz_p,
            )

    @jit
    def _finish_pair(self, output, group, ori_scale, cmp_scale):
        # Both PV matrices are resident in UB. Apply the second tile's
        # online correction and normalize directly into BF16.
        stats = self.next_stats if const_expr(self.same_side_pair) else self.stats
        original = self.original_pv.next_read()
        compressed = self.product.next_read()
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=32)
            for h in range(HEADS):
                alpha = reg.vload_broadcast(stats, 2 * HEADS + h)
                inv = reg.vload_broadcast(stats, 3 * HEADS + h)
                for lane in range_constexpr(DIM // HEADS):
                    offset = h * DIM + lane * HEADS
                    a = reg.vmuls(reg.vload(original, offset), ori_scale, mask=m)
                    b = reg.vmuls(reg.vload(compressed, offset), cmp_scale, mask=m)
                    if const_expr(self.same_side_pair):
                        combined = reg.vadd(reg.vmul(a, alpha, mask=m), b, mask=m)
                    else:
                        combined = reg.vmadd(a, alpha, b, mask=m)
                    value = reg.vmul(combined, inv, mask=m)
                    bf16 = reg.vcast(
                        value,
                        dtypes.bfloat16,
                        rounding=reg.RoundingMode.RNA,
                        reg_layout=reg.RegLayout.ZERO,
                        mask=m,
                    )
                    reg.vstore_pack(
                        self.out, offset, bf16, m, pack_mode=reg.PackMode.B32_TO_B16
                    )
        mem_copy(output[group : group + HEADS, None], self.out)

    @jit
    def _zero_output(self, out, group):
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=16)
            zero = reg.vdups(0.0, dtypes.bfloat16)
            for i in range(self.tile_heads * self.pv_width // 128):
                reg.vstore(self.out, i * 128, zero, m)
        for col in range_constexpr(DIM // self.pv_width):
            self._store_output(out, group, col)

    @jit
    def _write_lse(self, lse, sinks, group, head_base, has_sink, valid, has_tiles):
        if const_expr(self.has_lse):
            scratch = self.stats[3 * HEADS : 4 * HEADS]
            if has_tiles:
                max_offset = 2 * HEADS if self.swa and not self.multi_swa else 0
                with vf(mode="simd"):
                    m, _ = reg.update_mask(self.live_heads, elem_bits=32)
                    maximum = reg.vload(self.stats, max_offset)
                    total = reg.vload(self.stats, HEADS)
                    reg.vstore(
                        scratch,
                        0,
                        reg.vadd(maximum, reg.vlog(total, mask=m), mask=m),
                        m,
                    )
            elif valid and has_sink:
                mem_copy(
                    scratch[0 : self.live_heads],
                    sinks[head_base : head_base + self.live_heads],
                )
            else:
                with vf(mode="simd"):
                    m, _ = reg.update_mask(self.live_heads, elem_bits=32)
                    value = reg.vdups(0.0, dtypes.float32)
                    if valid:
                        value = reg.vreinterpret(
                            reg.vdups(0xFF800000, dtypes.uint32), dtypes.float32
                        )
                    reg.vstore(scratch, 0, value, m)
            mem_copy(lse[group : group + self.live_heads], scratch[0 : self.live_heads])
            vec_sync_all()

    @jit
    def _publish_ori_minimum(self, work, at, populated):
        with vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            minimum = reg.vreinterpret(
                reg.vdups(0xFF800000, dtypes.uint32), dtypes.float32
            )
            if populated:
                minimum = reg.vdup(
                    reg.vreduce_min(reg.vload(self.stats, 0), mask=mask), mask=mask
                )
            reg.vstore(self.partial, 0, minimum, mask)
        mem_copy(work[at : at + 16], self.partial[0:16])
        vec_sync_all()

    @jit
    def _save_partial(self, work, slot, heads, head_base, tiles, first_scale):
        # The shared FD reducer reads [max x 64, sum x 64, unnormalized PV x 512].
        for h in range(self.live_heads):
            start = (slot * heads + head_base + h) * (2 * HEADS + DIM)
            with vf(mode="simd"):
                m = reg.full_mask(elem_bits=32)
                reg.vstore(self.partial, 0, reg.vload_broadcast(self.stats, h), m)
                reg.vstore(
                    self.partial, HEADS, reg.vload_broadcast(self.stats, HEADS + h), m
                )
                if tiles == 1:
                    for c in range_constexpr(DIM // HEADS):
                        at = h * DIM + c * HEADS
                        value = reg.vmuls(reg.vload(self.acc, at), first_scale, mask=m)
                        reg.vstore(self.acc, at, value, m)
                elif tiles == 0:
                    for c in range_constexpr(DIM // HEADS):
                        reg.vstore(
                            self.acc,
                            h * DIM + c * HEADS,
                            reg.vdups(0.0, dtypes.float32),
                            m,
                        )
            mem_copy(work[start : start + 2 * HEADS], self.partial)
            mem_copy(
                work[start + 2 * HEADS : start + 2 * HEADS + DIM],
                self.acc[h : h + 1, None].view(DIM),
            )
            vec_sync_all()

    @jit
    def _next_window(self, lengths, layout, window, row, end):
        cu, po, uq, uo = lengths
        stride, batch, rows, ocap, flags = layout
        left, right = window
        b, base, first, count = (
            dtypes.int64(0),
            dtypes.int64(0),
            dtypes.int64(0),
            dtypes.int64(0),
        )
        while row < end and count == 0:
            b = _batch_for_row(cu, batch, row, rows, stride)
            start, _, used = _query_span(cu, uq, b, stride, flags & 1)
            pos = row - start
            if pos < used:
                base, _, length = _span(b, ocap, po, uo, flags & 2)
                anchor = length - used + pos
                first = max(0, anchor - left)
                count = max(0, min(length, anchor + right + 1) - first)
            if count == 0:
                row += 1
        return row, b, base, first, count

    @jit
    def _window_qk(self, source, span, q, group):
        ori, table, page_size, pitch = source
        b, base, first, count = span
        self._load_query(self.query[0], q, group, 0)
        _dense_tile(
            (ori, table),
            (b, base, page_size, pitch),
            (first, 0, count),
            from_tensor(self.kv.next_write(), dtype=dtypes.uint8),
            True,
            self.paged,
        )
        kv = self.kv.next_read()
        self._direct_score(kv, count, q, group, True)
        return kv

    @jit
    def _reuse_window_qk(self, source, span, prior, storage, q, group):
        ori, table, page_size, pitch = source
        batch, base, first, count = span
        prior_batch, prior_first, cursor = prior
        if const_expr(self.prefetch_window_softmax):
            mem_copy(
                self.queries.next_write(),
                q[group : group + HEADS, None],
                copy_options(l2_cache_ctl=4),
            )
        kv = from_tensor(storage, dtype=dtypes.uint8)
        if count == PAGE and batch == prior_batch and first == prior_first + 2:
            # Each slot serves every second query. Replace its two retired
            # tokens after PV has read the preceding window from this slot.
            _dense_tile(
                (ori, table),
                (batch, base, page_size, pitch),
                (first + PAGE - 2, 0, 2),
                kv[cursor : cursor + 2, None],
                True,
                self.paged,
            )
            cursor = (cursor + 2) % PAGE
        else:
            _dense_tile(
                (ori, table),
                (batch, base, page_size, pitch),
                (first, 0, count),
                kv,
                True,
                self.paged,
            )
            cursor = dtypes.int64(0)
        if const_expr(not self.prefetch_window_softmax):
            self._load_query(self.query[0], q, group, 0)
        # A full ring can present its KV in physical order. QK produces P
        # in that same order, and PV consumes P with the same physical V.
        self._direct_score(storage, count, q, group, True)
        return cursor

    @jit
    def _prime_window_slots(self, source, span, q, row, head_group):
        heads, head_base = head_group
        _, _, first, _ = span
        cursor = self._reuse_window_qk(
            source,
            span,
            (dtypes.int64(-1), first, dtypes.int64(0)),
            self.window_kv[0],
            q,
            row * heads + head_base,
        )
        # The second slot has no reusable KV until the first pair is issued.
        return cursor, dtypes.int64(-1), dtypes.int64(0), dtypes.int64(0)

    @jit
    def _reuse_window_cube_rows(
        self, lengths, layout, window, source, head_group, q, start, end
    ):
        heads, head_base = head_group
        row0, b0, base0, first0, count0 = self._next_window(
            lengths, layout, window, start, end
        )
        if row0 < end:
            cursor0, old_b1, old_first1, cursor1 = self._prime_window_slots(
                source, (b0, base0, first0, count0), q, row0, head_group
            )
            while row0 < end:
                row1, b1, base1, first1, count1 = self._next_window(
                    lengths, layout, window, row0 + 1, end
                )
                if row1 < end:
                    cursor1 = self._reuse_window_qk(
                        source,
                        (b1, base1, first1, count1),
                        (old_b1, old_first1, cursor1),
                        self.window_kv[1],
                        q,
                        row1 * heads + head_base,
                    )
                    old_b1 = b1 if count1 == PAGE else dtypes.int64(-1)
                    old_first1 = first1
                    self._cube_pv(self.window_kv[0], count0, False, False)
                    old_b0 = b0 if count0 == PAGE else dtypes.int64(-1)
                    old_first0 = first0
                    row0, b0, base0, first0, count0 = self._next_window(
                        lengths, layout, window, row1 + 1, end
                    )
                    if row0 < end:
                        # Refill the retired slot while the other row's P is in flight.
                        cursor0 = self._reuse_window_qk(
                            source,
                            (b0, base0, first0, count0),
                            (old_b0, old_first0, cursor0),
                            self.window_kv[0],
                            q,
                            row0 * heads + head_base,
                        )
                    self._cube_pv(self.window_kv[1], count1, False, False)
                else:
                    self._cube_pv(self.window_kv[0], count0, False, False)
                    row0 = end

    @jit
    def _window_cube_rows(
        self, lengths, layout, window, source, head_group, q, start, end
    ):
        heads, head_base = head_group
        row = start
        while row < end:
            row0, b0, base0, first0, count0 = self._next_window(
                lengths, layout, window, row, end
            )
            row = row0 + 1
            if row0 < end:
                kv0 = self._window_qk(
                    source, (b0, base0, first0, count0), q, row0 * heads + head_base
                )
                row1, b1, base1, first1, count1 = self._next_window(
                    lengths, layout, window, row, end
                )
                row = row1 + 1
                if row1 < end:
                    kv1 = self._window_qk(
                        source, (b1, base1, first1, count1), q, row1 * heads + head_base
                    )
                    self._cube_pv(kv0, count0, False, False)
                    row2, b2, base2, first2, count2 = self._next_window(
                        lengths, layout, window, row, end
                    )
                    row = row2 + 1
                    if row2 < end:
                        kv2 = self._window_qk(
                            source,
                            (b2, base2, first2, count2),
                            q,
                            row2 * heads + head_base,
                        )
                        self._cube_pv(kv1, count1, False, False)
                        self._cube_pv(kv2, count2, False, False)
                    else:
                        self._cube_pv(kv1, count1, False, False)
                else:
                    self._cube_pv(kv0, count0, False, False)

    @jit
    def _window_prepare(
        self,
        lengths,
        layout,
        window,
        head_group,
        scales,
        flat_out,
        sinks,
        row,
        end,
        slot: Constexpr[int],
    ):
        cu, po, uq, uo = lengths
        stride, batch, rows, ocap, flags = layout
        left, right = window
        heads, head_base = head_group
        scale, sq, so = scales
        count = dtypes.int64(0)
        if row < end:
            b = _batch_for_row(cu, batch, row, rows, stride)
            base, _, used = _query_span(cu, uq, b, stride, flags & 1)
            pos = row - base
            if pos < used:
                _, _, length = _span(b, ocap, po, uo, flags & 2)
                anchor = length - used + pos
                first = max(0, anchor - left)
                count = max(0, min(length, anchor + right + 1) - first)
            if count > 0:
                self._softmax_rows(
                    self.score.next_read(), count, scale * sq[0] * so[0], slot
                )
            else:
                self._zero_output(flat_out, row * heads + head_base)
        return count

    @jit
    def _window_vector_rows(
        self, lengths, layout, window, head_group, scales, out, sinks, start, end
    ):
        stride, batch, rows, ocap, flags = layout

        heads, head_base = head_group
        scale, sq, so = scales
        if flags & 8:
            mem_copy(self.stats[0:HEADS], sinks[head_base : head_base + HEADS])
            mem_copy(self.next_stats[0:HEADS], sinks[head_base : head_base + HEADS])
        else:
            with vf(mode="simd"):
                m = reg.full_mask(elem_bits=32)
                inf = reg.vreinterpret(
                    reg.vdups(0xFF800000, dtypes.uint32), dtypes.float32
                )
                reg.vstore(self.stats, 0, inf, m)
                reg.vstore(self.next_stats, 0, inf, m)
        row = start
        count0 = self._window_prepare(
            lengths, layout, window, head_group, scales, out, sinks, row, end, 0
        )
        while row < end:
            count1 = self._window_prepare(
                lengths, layout, window, head_group, scales, out, sinks, row + 1, end, 1
            )
            if count0 > 0:
                self._update(True, True, so[0], 1.0, out, row * heads + head_base)
            count0 = self._window_prepare(
                lengths, layout, window, head_group, scales, out, sinks, row + 2, end, 0
            )
            if count1 > 0:
                self._update(
                    True,
                    True,
                    so[0],
                    1.0,
                    out,
                    (row + 1) * heads + head_base,
                    stats_slot=1,
                )
            row += 2

    @jit
    def _window_row(
        self,
        out,
        lse,
        sinks,
        group,
        head_base,
        count,
        scale,
        q_descale,
        kv_descale,
        has_sink,
    ):
        if count > 0:
            with vf(mode="simd"):
                mask = reg.full_mask(elem_bits=32)
                reg.vstore(
                    self.stats,
                    0,
                    reg.vreinterpret(
                        reg.vdups(0xFF800000, dtypes.uint32), dtypes.float32
                    ),
                    mask,
                )
            if has_sink:
                mem_copy(
                    self.stats[0 : self.live_heads],
                    sinks[head_base : head_base + self.live_heads],
                )
            self._softmax_rows(
                self.score.next_read(), count, scale * q_descale[0] * kv_descale[0]
            )
            self._update(True, True, kv_descale[0], 1.0, out, group)
        else:
            self._zero_output(out, group)
        self._write_lse(lse, sinks, group, head_base, has_sink, True, count > 0)

    @jit
    def _cached_hca_cube(self, source, span, layout, q, group, reload):
        ori, cmp, ot, ct = source
        b, first, on, cn, cmp_length = span
        obase, cbase, opage, opitch = layout
        self._reload_cmp_bank(reload, cn, cmp_length, cmp, ct, b, cbase)
        if on > 0 or cn > 0:
            self._load_query(self.query[0], q, group, 0)
        n0 = min(PAGE, cn)
        if on > 0:
            _dense_tile(
                (ori, ot),
                (b, obase, opage, opitch),
                (first, 0, on),
                from_tensor(self.kv.next_write(), dtype=dtypes.uint8),
                True,
                False,
            )
            original = self.kv.next_read()
            self._cached_hca_score(original, on, q, group, True)
            if n0 > 0:
                self._cached_hca_score(self.cmp_bank[0], n0, q, group, False)
            self._cube_pv(original, on, False, False)
        elif n0 > 0:
            self._cached_hca_score(self.cmp_bank[0], n0, q, group, True)

        # Issue the next QK before consuming the previous block's P.
        # Each KV block stays resident until its corresponding PV.
        for block in range_constexpr(3):
            current = min(PAGE, cn - block * PAGE)
            following = min(PAGE, cn - (block + 1) * PAGE)
            if following > 0:
                self._cached_hca_score(
                    self.cmp_bank[block + 1], following, q, group, False
                )
            if current > 0:
                self._cube_pv(self.cmp_bank[block], current, False, False)
        n3 = min(PAGE, cn - 3 * PAGE)
        if n3 > 0:
            self._cube_pv(self.cmp_bank[3], n3, False, False)

    @jit
    def _reload_cmp_bank(self, reload, cn, cmp_length, cmp, ct, b, cbase):
        if cn > 0 and reload:
            for block in range_constexpr(4):
                if block * PAGE < cmp_length:
                    _dense_tile(
                        (cmp, ct),
                        (b, cbase, 0, 0),
                        (0, block * PAGE, cmp_length),
                        from_tensor(self.cmp_bank[block], dtype=dtypes.uint8),
                        True,
                        False,
                    )

    @jit
    def _cached_hca_score(self, kv, n, q, group, first):
        if n <= CHUNK:
            self._cube_score(kv, CHUNK, q, group, first)
        else:
            self._cube_score(kv, PAGE, q, group, first)

    @jit
    def _cached_hca_vector(self, outputs, counts, scales, head, group, has_sink):
        out, lse, sinks = outputs
        on, cn, oticks, tiles = counts
        sq, so, sc, scale = scales
        self._init_cached_stats(has_sink, sinks, head)
        qscale = scale * sq[0]
        if tiles > 0:
            valid = on if oticks > 0 else min(PAGE, cn)
            first_scale = so[0] if oticks > 0 else sc[0]
            self._softmax_dn(
                self.score.next_read(),
                valid,
                qscale * first_scale,
                tiles == 1,
                scale_min_once=True,
            )
            self._consume_cached_tiles(
                tiles, cn, oticks, qscale, sc, first_scale, out, group
            )
            if tiles == 1:
                self._update(True, True, first_scale, 1.0, out, group)
            else:
                self._update(False, True, sc[0], 1.0, out, group, scaled_acc=True)
        else:
            self._zero_output(out, group)
        self._write_lse(lse, sinks, group, head, has_sink, True, tiles > 0)

    @jit
    def _init_cached_stats(self, has_sink, sinks, head):
        with vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            neg_inf = reg.vreinterpret(
                reg.vdups(0xFF800000, dtypes.uint32), dtypes.float32
            )
            reg.vstore(self.stats, 0, neg_inf, mask)
            reg.vstore(self.stats, HEADS, reg.vdups(1.0, dtypes.float32), mask)
        if has_sink:
            if const_expr(self.prefetch_dn):
                with vf(mode="simd"):
                    m = reg.full_mask(elem_bits=32)
                    reg.vstore(self.stats, 0, reg.vload(self.row_sink, 0), m)
            else:
                mem_copy(self.stats[0:HEADS], sinks[head : head + HEADS])

    @jit
    def _consume_cached_tiles(
        self, tiles, cn, oticks, qscale, sc, first_scale, out, group
    ):
        for tile in range(1, tiles):
            # The next softmax overwrites alpha. Preserve the preceding
            # tile's alpha until its PV is folded into the accumulator.
            if const_expr(not self.prefetch_dn):
                with vf(mode="simd"):
                    mask = reg.full_mask(elem_bits=32)
                    reg.vstore(
                        self.stats,
                        4 * HEADS,
                        reg.vload(self.stats, 2 * HEADS),
                        mask,
                    )
            valid = min(PAGE, cn - (tile - oticks) * PAGE)
            self._softmax_dn(
                self.score.next_read(),
                valid,
                qscale * sc[0],
                tile + 1 == tiles,
                scale_min_once=True,
            )
            if tile == 1:
                self._update(True, False, first_scale, 1.0, out, group, scaled_acc=True)
            else:
                self._update(False, False, sc[0], 1.0, out, group, 4, scaled_acc=True)

    @jit
    def _direct_cube(
        self, source, layout, span, q, group, tiles, pair: Constexpr[bool]
    ):
        b, first, on, cn, oticks, cmp_start = span
        if tiles > 0:
            self._load_query(self.query[0], q, group, 0)
            if const_expr(self.cmp_sparse):
                self._direct_csa_cube(source, layout, span, q, group, tiles, pair)
            elif const_expr(self.ori_sparse):
                for start in range(0, oticks, 3):
                    self._direct_sparse_group(q, group, on, start)
                for start in range(oticks, tiles, QK_PV_GROUP):
                    self._direct_pv_group(
                        source,
                        layout,
                        span,
                        (0, 0, 0),
                        q,
                        group,
                        tiles,
                        pair,
                        start,
                        min(start + QK_PV_GROUP, tiles),
                    )
            else:
                for start in range(0, tiles, QK_PV_GROUP):
                    self._direct_pv_group(
                        source,
                        layout,
                        span,
                        (0, 0, 0),
                        q,
                        group,
                        tiles,
                        pair,
                        start,
                        min(start + QK_PV_GROUP, tiles),
                    )

    @jit
    def _direct_csa_cube(
        self, source, layout, span, q, group, tiles, pair: Constexpr[bool]
    ):
        obase, cbase, opage, cpage, opitch, cpitch = layout
        b, first, on, cn, oticks, cmp_start = span
        ori_column, ori_in_page = dtypes.int64(0), dtypes.int64(0)
        ori_tail = on - (oticks - 1) * PAGE
        if const_expr(self.paged and not self.ori_sparse):
            if oticks > 0:
                ori_column, ori_in_page = first // opage, first % opage
        for tile in range(oticks):
            if const_expr(self.ori_sparse):
                valid = min(PAGE, on - tile * PAGE)
                kv = self.ori_sparse_kv.next_read()
            else:
                kv, valid, ori_column, ori_in_page = self._direct_kv(
                    source, layout, span, (ori_column, ori_in_page, ori_tail), tile
                )
            self._direct_score(kv, valid, q, group, tile == 0)
            self._cube_pv(kv, valid, pair, tile + 1 < tiles)
        for tile in range(oticks, tiles):
            valid = min(PAGE, cn - (tile - oticks) * PAGE)
            kv = self.cmp_sparse_kv.next_read()
            self._direct_score(kv, valid, q, group, tile == 0)
            self._cube_pv(kv, valid, pair, tile + 1 < tiles)

    @jit
    def _direct_pv_group(
        self,
        source,
        layout,
        span,
        cursor,
        q,
        group,
        tiles,
        pair: Constexpr[bool],
        start,
        stop,
    ):
        ori_column, ori_in_page, ori_tail = cursor
        kv0, n0, ori_column, ori_in_page = self._direct_kv(
            source, layout, span, (ori_column, ori_in_page, ori_tail), start + 0
        )
        self._direct_score(kv0, n0, q, group, start == 0)
        if start + 1 < stop:
            kv1, n1, ori_column, ori_in_page = self._direct_kv(
                source, layout, span, (ori_column, ori_in_page, ori_tail), start + 1
            )
            self._direct_score(kv1, n1, q, group, False)
            self._cube_pv(kv0, n0, pair, True)
            if start + 2 < stop:
                kv2, n2, ori_column, ori_in_page = self._direct_kv(
                    source, layout, span, (ori_column, ori_in_page, ori_tail), start + 2
                )
                self._direct_score(kv2, n2, q, group, False)
                self._cube_pv(kv1, n1, pair, True)
                if start + 3 < stop:
                    kv3, n3, ori_column, ori_in_page = self._direct_kv(
                        source,
                        layout,
                        span,
                        (ori_column, ori_in_page, ori_tail),
                        start + 3,
                    )
                    self._direct_score(kv3, n3, q, group, False)
                    self._cube_pv(kv2, n2, pair, True)
                    if start + 4 < stop:
                        kv4, n4, ori_column, ori_in_page = self._direct_kv(
                            source,
                            layout,
                            span,
                            (ori_column, ori_in_page, ori_tail),
                            start + 4,
                        )
                        self._direct_score(kv4, n4, q, group, False)
                        self._cube_pv(kv3, n3, pair, True)
                        self._cube_pv(kv4, n4, pair, start + 5 < tiles)
                    else:
                        self._cube_pv(kv3, n3, pair, start + 4 < tiles)
                else:
                    self._cube_pv(kv2, n2, pair, start + 3 < tiles)
            else:
                self._cube_pv(kv1, n1, pair, start + 2 < tiles)
        else:
            self._cube_pv(kv0, n0, pair, start + 1 < tiles)
        return ori_column, ori_in_page

    @jit
    def _direct_sparse_group(self, q, group, count, start):
        offset = start * PAGE
        n0 = min(PAGE, count - offset)
        k0 = self.sparse0.next_read()
        self._direct_score(k0, n0, q, group, start == 0)
        n1 = min(PAGE, count - offset - PAGE)
        if n1 > 0:
            k1 = self.sparse1.next_read()
            self._direct_score(k1, n1, q, group, False)
            self._cube_pv(k0, n0, False, False)
            n2 = min(PAGE, count - offset - 2 * PAGE)
            if n2 > 0:
                k2 = self.sparse2.next_read()
                self._direct_score(k2, n2, q, group, False)
                self._cube_pv(k1, n1, False, False)
                self._cube_pv(k2, n2, False, False)
            else:
                self._cube_pv(k1, n1, False, False)
        else:
            self._cube_pv(k0, n0, False, False)

    @jit
    def _publish_sparse(self, tile, valid, ori_side: Constexpr[bool] = False):
        if const_expr(self.cmp_sparse):
            if const_expr(ori_side):
                _publish_gathered_kv(
                    self.gather_in, self.gather_nz, self.ori_sparse_kv, valid, valid
                )
            else:
                _publish_gathered_kv(
                    self.gather_in, self.gather_nz, self.cmp_sparse_kv, valid, valid
                )
        elif tile % 3 == 0:
            _publish_gathered_kv(
                self.gather_in, self.gather_nz, self.sparse0, valid, valid
            )
        elif tile % 3 == 1:
            _publish_gathered_kv(
                self.gather_in, self.gather_nz, self.sparse1, valid, valid
            )
        else:
            _publish_gathered_kv(
                self.gather_in, self.gather_nz, self.sparse2, valid, valid
            )

    @jit
    def _direct_kv(self, source, layout, span, cursor, tile):
        ori, cmp, ot, ct = source
        obase, cbase, opage, cpage, opitch, cpitch = layout
        b, first, on, cn, oticks, cmp_start = span
        ori_column, ori_in_page, ori_tail = cursor
        if const_expr(self.mode == "csa" and not self.ori_sparse):
            return self._load_csa_original(
                (ori, ot), (b, obase, opage, opitch), cursor, oticks, tile, first, on
            )
        ori_tile = tile < oticks
        pos = (tile - oticks) * PAGE
        valid = min(PAGE, on - tile * PAGE) if ori_tile else min(PAGE, cn - pos)
        if ori_tile:
            _dense_tile(
                (ori, ot),
                (b, obase, opage, opitch),
                (first, tile * PAGE, on),
                from_tensor(self.kv.next_write(), dtype=dtypes.uint8),
                True,
                self.paged,
            )
        else:
            _dense_tile(
                (cmp, ct),
                (b, cbase, cpage, cpitch),
                (cmp_start, pos, cn),
                from_tensor(self.kv.next_write(), dtype=dtypes.uint8),
                True,
                self.paged,
            )
        return self.kv.next_read(), valid, ori_column, ori_in_page

    @jit
    def _load_csa_original(self, source, layout, cursor, oticks, tile, first, on):
        ori, ot = source
        b, obase, opage, opitch = layout
        ori_column, ori_in_page, ori_tail = cursor
        if const_expr(self.paged and self.cmp_sparse):
            valid = ori_tail if tile + 1 == oticks else dtypes.int64(PAGE)
            column, in_page = _dense_ori_page_tile(
                from_tensor(self.kv.next_write(), dtype=dtypes.uint8),
                ori,
                ot,
                b,
                ori_column,
                ori_in_page,
                valid,
                opage,
                opitch,
            )
            return self.kv.next_read(), valid, column, in_page
        _dense_tile(
            source,
            layout,
            (first, tile * PAGE, on),
            from_tensor(self.kv.next_write(), dtype=dtypes.uint8),
            True,
            self.paged,
        )
        return (
            self.kv.next_read(),
            min(PAGE, on - tile * PAGE),
            ori_column,
            ori_in_page,
        )

    @jit
    def _direct_score(self, kv, valid, q, group, first):
        if (
            const_expr(self.multi_swa or (self.prefetch_dn and self.paged))
            and valid <= 16
        ):
            self._cube_score(kv, 16, q, group, first)
        elif valid <= CHUNK:
            self._cube_score(kv, CHUNK, q, group, first)
        else:
            self._cube_score(kv, PAGE, q, group, first)

    @jit
    def _direct_vector(
        self,
        counts,
        scales,
        outputs,
        partition,
        caches,
        sparse_row,
        cmp_layout,
        pair: Constexpr[bool],
        sparse_start,
    ):
        on, cn, oticks, tiles = counts
        sq, so, sc, scale = scales
        out, lse, sinks, head_base, has_sink = outputs
        work, slot, split = partition
        ori, cmp = caches
        indices, ct, batch, group, heads, cmp_width, cmp_limit = sparse_row

        self._init_direct_stats(
            oticks, cn, cmp, sparse_start, has_sink, sinks, head_base
        )
        self._prime_sparse_tiles(
            (on, cn, oticks), sparse_row, cmp_layout, ori, cmp, sparse_start
        )
        ori_tail = on - (oticks - 1) * PAGE
        for tile in range(tiles):
            group_width, group_tile, side_end = self._direct_group_position(
                tile, oticks, pair
            )
            next_ori, next_valid = self._prefetch_sparse_tiles(
                counts, sparse_row, cmp_layout, tile, ori, cmp, sparse_start
            )
            dv, last = self._direct_softmax(counts, scales, tile, side_end, ori_tail)
            if const_expr(self.ori_sparse):
                if next_ori > 0:
                    self._publish_sparse(tile + 1, next_ori, True)
            if const_expr(self.cmp_sparse):
                if next_valid > 0:
                    self._publish_sparse(tile + 1 - oticks, next_valid)
            self._consume_direct_pv(
                (group_tile, group_width, side_end),
                (so, sc),
                pair,
                last,
                tile,
                dv,
                out,
                group,
                oticks,
                split,
            )
        self._finish_direct_row(
            outputs, partition, (so, sc), pair, heads, tiles, oticks, group
        )

    @jit
    def _consume_current_pv(self, oticks, so, sc, tile, split, last, dv, out, group):
        first_scale = so[0] if oticks > 0 else sc[0]
        previous_scale = first_scale if tile == 1 else 1.0
        if tile == 0:
            if split or not last:
                self._update(
                    True,
                    False,
                    dv,
                    1.0,
                    out,
                    group,
                    scaled_acc=self.prefetch_dn,
                )
            else:
                self._update(True, True, dv, 1.0, out, group)
        elif split or not last:
            self._update(
                False,
                False,
                dv,
                previous_scale,
                out,
                group,
                scaled_acc=self.prefetch_dn,
            )
        else:
            self._update(
                False,
                True,
                dv,
                previous_scale,
                out,
                group,
                scaled_acc=self.prefetch_dn,
            )

    @jit
    def _consume_previous_pv(self, oticks, so, sc, tile, out, group):
        prior_scale = so[0] if tile - 1 < oticks else sc[0]
        if tile == 1:
            self._update(
                True,
                False,
                prior_scale,
                1.0,
                out,
                group,
                scaled_acc=self.prefetch_dn,
            )
        else:
            first_scale = so[0] if oticks > 0 else sc[0]
            self._update(
                False,
                False,
                prior_scale,
                first_scale if tile == 2 else 1.0,
                out,
                group,
                4,
                scaled_acc=self.prefetch_dn,
            )

    @jit
    def _consume_direct_pv(
        self,
        boundary,
        scales,
        pair: Constexpr[bool],
        last,
        tile,
        dv,
        out,
        group,
        oticks,
        split,
    ):
        group_tile, group_width, side_end = boundary
        so, sc = scales
        if const_expr(pair):
            if last:
                if tile == 0:
                    self._update(True, True, dv, 1.0, out, group)
                else:
                    self._finish_pair(out, group, so[0], sc[0])
        else:
            if const_expr(not self.cmp_sparse) and group_tile % group_width != 0:
                self._consume_previous_pv(oticks, so, sc, tile, out, group)
            if self._flush_pv_group(last, side_end, group_tile, group_width):
                self._consume_current_pv(
                    oticks, so, sc, tile, split, last, dv, out, group
                )

    @jit
    def _direct_softmax(self, counts, scales, tile, side_end, ori_tail):
        on, cn, oticks, tiles = counts
        sq, so, sc, scale = scales
        if const_expr(
            self.mode == "csa"
            and self.paged
            and not self.ori_sparse
            and self.cmp_sparse
        ):
            valid, dv = dtypes.int64(PAGE), so[0]
            if tile >= oticks:
                valid = min(PAGE, cn - (tile - oticks) * PAGE)
                dv = sc[0]
            elif side_end:
                valid = ori_tail
        else:
            valid, dv = min(PAGE, on - tile * PAGE), so[0]
            if tile >= oticks:
                valid = min(PAGE, cn - (tile - oticks) * PAGE)
                dv = sc[0]
        score = self.score.next_read()
        last = tile + 1 == tiles
        if const_expr(self.swa):
            self._softmax_rows(score, valid, scale * sq[0] * dv)
        else:
            self._softmax_dn(score, valid, scale * sq[0] * dv, last)
        return dv, last

    @jit
    def _prefetch_sparse_tiles(
        self, counts, sparse_row, cmp_layout, tile, ori, cmp, sparse_start
    ):
        on, cn, oticks, tiles = counts
        indices, ct, batch, group, heads, cmp_width, cmp_limit = sparse_row

        next_ori = dtypes.int64(0)
        next_valid = dtypes.int64(0)
        if const_expr(self.ori_sparse):
            if tile + 1 < oticks:
                next_ori = min(PAGE, on - (tile + 1) * PAGE)
                self._issue_sparse(ori, (tile + 1) * PAGE, next_ori)
        if const_expr(self.cmp_sparse):
            following = tile + 1 - oticks
            if following >= 0 and tile + 1 < tiles:
                next_valid = min(PAGE, cn - following * PAGE)
                if const_expr(self.ori_sparse):
                    if following == 0:
                        # The last ORI gather is already published. CMP can now
                        # reuse the offset list and the gather input staging.
                        _row_offsets(
                            (indices, ct),
                            (batch, group // heads, cmp_width, cmp_limit),
                            (
                                self.row_offsets.view(self.offset_capacity),
                                self.gather_in,
                            ),
                            cmp_layout,
                            self.offset_capacity,
                            self.paged,
                            0,
                        )
                if const_expr(not self.prefetch_dn) or oticks != 1 or tile != 0:
                    self._issue_sparse(cmp, sparse_start + following * PAGE, next_valid)
        return next_ori, next_valid

    @jit
    def _direct_group_position(self, tile, oticks, pair: Constexpr[bool]):
        group_width = dtypes.int64(QK_PV_GROUP)
        group_tile = tile
        side_end = False
        if const_expr(self.mode == "csa"):
            side_end = tile + 1 == oticks
            if const_expr(not self.cmp_sparse and self.ori_sparse):
                group_width = 3 if tile < oticks else QK_PV_GROUP
                group_tile = tile if tile < oticks else tile - oticks
        if const_expr(not pair and not self.cmp_sparse and not self.prefetch_dn):
            if group_tile % group_width != 0:
                with vf(mode="simd"):
                    mask = reg.full_mask(elem_bits=32)
                    reg.vstore(
                        self.stats,
                        4 * HEADS,
                        reg.vload(self.stats, 2 * HEADS),
                        mask,
                    )
        return group_width, group_tile, side_end

    @jit
    def _init_direct_stats(
        self, oticks, cn, cmp, sparse_start, has_sink, sinks, head_base
    ):
        if const_expr(self.prefetch_dn and self.cmp_sparse):
            if oticks == 1 and cn > 0:
                self._issue_sparse(cmp, sparse_start, min(PAGE, cn))
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=32)
            initial = reg.vreinterpret(
                reg.vdups(0xFF800000, dtypes.uint32), dtypes.float32
            )
            if const_expr(self.prefetch_dn):
                if has_sink:
                    initial = reg.vload(self.row_sink, 0)
            reg.vstore(self.stats, 0, initial, m)
            reg.vstore(self.stats, HEADS, reg.vdups(1.0, dtypes.float32), m)
        if const_expr(not self.prefetch_dn) and has_sink:
            mem_copy(
                self.stats[0 : self.live_heads],
                sinks[head_base : head_base + self.live_heads],
            )

    @jit
    def _prime_sparse_tiles(
        self, initial_counts, sparse_row, cmp_layout, ori, cmp, sparse_start
    ):
        on, cn, oticks = initial_counts
        indices, ct, batch, group, heads, cmp_width, cmp_limit = sparse_row

        if const_expr(self.ori_sparse):
            if on > 0:
                n = min(PAGE, on)
                self._issue_sparse(ori, 0, n)
                self._publish_sparse(0, n, True)
        if const_expr(self.cmp_sparse):
            if cn > 0 and oticks == 0:
                n = min(PAGE, cn)
                if const_expr(self.ori_sparse):
                    _row_offsets(
                        (indices, ct),
                        (batch, group // heads, cmp_width, cmp_limit),
                        (self.row_offsets.view(self.offset_capacity), self.gather_in),
                        cmp_layout,
                        self.offset_capacity,
                        self.paged,
                        0,
                    )
                self._issue_sparse(cmp, sparse_start, n)
                self._publish_sparse(0, n)

    @jit
    def _finish_direct_row(
        self,
        outputs,
        partition,
        scales,
        pair: Constexpr[bool],
        heads,
        tiles,
        oticks,
        group,
    ):
        out, lse, sinks, head_base, has_sink = outputs
        work, slot, split = partition
        so, sc = scales
        if const_expr(not pair):
            if split:
                self._save_partial(
                    work,
                    slot,
                    heads,
                    head_base,
                    tiles,
                    1.0
                    if const_expr(self.prefetch_dn)
                    else (so[0] if oticks > 0 else sc[0]),
                )
            elif tiles == 0:
                self._zero_output(out, group)
        elif tiles == 0:
            self._zero_output(out, group)
        if not split:
            self._write_lse(lse, sinks, group, head_base, has_sink, True, tiles > 0)

    @jit
    def _ori_pair_rows(
        self, source, lengths, layout, q, out, start, stop, qk_scale, descale
    ):
        ori, table, page, pitch = source
        cu, uq, uo = lengths
        stride, batch, rows, flags, left = layout
        previous = dtypes.int64(0)
        for row in range(start, stop + 1):
            count = dtypes.int64(0)
            if row < stop:
                b = _batch_for_row(cu, batch, row, rows, stride)
                base, _, used = _query_span(cu, uq, b, stride, flags & 1)
                pos = row - base
                if pos < used:
                    length = dtypes.int64(uo[b])
                    first = max(0, length - used + pos - left)
                    count = length - first
                    if count > 0:
                        if is_aic():
                            self._ori_pair_cube(
                                q, row, ori, table, b, first, count, page, pitch
                            )
                        else:
                            self._ori_pair_softmax(count, qk_scale)
            if is_aiv():
                self._retire_ori_pair(row, start, previous, out, descale, count)
                previous = count

    @jit
    def _ori_pair_cube(self, q, row, ori, table, b, first, count, page, pitch):
        self._load_query(self.query[0], q, row * HEADS, 0)
        _dense_tile(
            (ori, table),
            (b, 0, page, pitch),
            (first, 0, count),
            from_tensor(self.kv.next_write(), dtype=dtypes.uint8),
            True,
            True,
        )
        kv = self.kv.next_read()
        self._direct_score(kv, min(PAGE, count), q, row * HEADS, True)
        if count > PAGE:
            _dense_tile(
                (ori, table),
                (b, 0, page, pitch),
                (first, PAGE, count),
                from_tensor(self.kv.next_write(), dtype=dtypes.uint8),
                True,
                True,
            )
            tail = self.kv.next_read()
            self._direct_score(tail, count - PAGE, q, row * HEADS, False)
            self._cube_pv(kv, PAGE, True, True)
            self._cube_pv(tail, count - PAGE, True, False)
        else:
            self._cube_pv(kv, count, True, False)

    @jit
    def _ori_pair_softmax(self, count, qk_scale):
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=32)
            reg.vstore(self.stats, 0, reg.vload(self.initial_max, 0), m)
            reg.vstore(self.stats, HEADS, reg.vdups(1.0, dtypes.float32), m)
        for i in range(0, count, PAGE):
            self._softmax_dn(
                self.score.next_read(),
                min(PAGE, count - i),
                qk_scale,
                i + PAGE >= count,
            )

    @jit
    def _retire_ori_pair(self, row, start, previous, out, descale, count):
        if row > start:
            group = (row - 1) * HEADS
            if previous > PAGE:
                self._finish_pair(out, group, descale, descale)
            elif previous > 0:
                self._update(True, True, descale, 1.0, out, group, stats_slot=1)
            else:
                self._zero_output(out, group)
        if count > 0:
            with vf(mode="simd"):
                m = reg.full_mask(elem_bits=32)
                reg.vstore(
                    self.next_stats,
                    2 * HEADS,
                    reg.vload(self.stats, 2 * HEADS),
                    m,
                )
                reg.vstore(
                    self.next_stats,
                    3 * HEADS,
                    reg.vload(self.stats, 3 * HEADS),
                    m,
                )

    @jit
    def _whole_rows(
        self,
        sparse_args,
        certificate_args,
        routing,
        inputs,
        sc,
        stride,
        has_fd,
        dominance_phase: Constexpr[int],
    ):
        has_ori, has_cmp, pair = routing
        if const_expr(self.small_heads):
            self.live_heads = inputs.q.shape[1]
        self._buffers(pair)
        if const_expr(not pair and (not self.swa or self.multi_swa)):
            self.partial = Buffer(MemLoc.UB, dtypes.float32, make_layout((2 * HEADS,)))
        core, rows, heads = get_block_idx(), inputs.q.shape[0], inputs.q.shape[1]
        owner = core
        head_base = (core % self.groups) * HEADS
        if const_expr(self.share_idle_core):
            # The upper partner has no FA record. Split the lower record's 64 heads between them.
            owner = core % 32
            head_base = (core // 32) * 32
            self.live_heads = 32
        first_row, end_row, s2_begin, s2_end, slot = _fa_range(
            inputs.metadata, owner, inputs.cu_seqlens_q, stride, inputs.batch, rows
        )
        flat_q = inputs.q.view(rows * inputs.q.shape[1], DIM)
        flat_out = inputs.out.view(rows * inputs.q.shape[1], DIM)
        stop_row = min(rows, end_row + (1 if s2_end > 0 else 0))
        if const_expr(self.swa and not self.multi_swa):
            self._run_window_rows(
                inputs,
                flat_q,
                first_row,
                stop_row,
                stride,
                rows,
                heads,
                head_base,
                flat_out,
            )
            return
        if const_expr(self.same_side_pair):
            self._run_paired_rows(
                inputs, flat_q, flat_out, first_row, stop_row, stride, rows
            )
            return
        self._run_mixed_rows(
            sparse_args,
            (first_row, end_row, s2_begin, s2_end),
            certificate_args,
            (flat_q, flat_out, head_base, heads, rows),
            routing,
            (core, stride, stop_row, slot),
            inputs,
            dominance_phase,
            has_fd,
            sc,
        )

    @jit
    def _window_output_rows(
        self, inputs, first_row, stop_row, rows, stride, head_base, heads, flat_out
    ):
        for row in range(first_row, stop_row):
            b = _batch_for_row(inputs.cu_seqlens_q, inputs.batch, row, rows, stride)
            base, _, used = _query_span(
                inputs.cu_seqlens_q, inputs.seqused_q, b, stride, inputs.prep_flags & 1
            )
            pos = row - base
            group = row * heads + head_base
            if pos < used:
                _, _, length = _span(
                    b,
                    inputs.ori_capacity,
                    inputs.cu_seqlens_ori_kv,
                    inputs.seqused_ori_kv,
                    inputs.prep_flags & 2,
                )
                anchor = length - used + pos
                first = max(0, anchor - inputs.ori_win_left)
                count = max(0, min(length, anchor + inputs.ori_win_right + 1) - first)
                self._window_row(
                    flat_out,
                    inputs.lse,
                    inputs.input_sinks,
                    group,
                    head_base,
                    count,
                    inputs.softmax_scale,
                    inputs.q_descale,
                    inputs.ori_kv_descale,
                    inputs.prep_flags & 8,
                )
            else:
                self._zero_output(flat_out, group)
                self._write_lse(
                    inputs.lse,
                    inputs.input_sinks,
                    group,
                    head_base,
                    False,
                    False,
                    False,
                )

    @jit
    def _check_cmp_prefix(self, has_fd, cmp_has_lengths, width, rows, work, row, limit):
        checked = False
        if self._can_use_bounds(has_fd, cmp_has_lengths, width, rows, work):
            bounds = from_tensor(
                work,
                dtype=dtypes.int32,
                layout=make_layout((work.shape[0],)),
            )
            low, high = bounds[row * 16], bounds[row * 16 + 1]
            checked = low >= 0 and high < limit
            if self._has_valid_prefix(rows, low, high, limit):
                # All nonnegative entries are valid. Entries following the first -1 are ignored.
                width = dtypes.int64(bounds[row * 16 + 2])
                checked = True
        width = min(width, limit)
        return width, checked

    @jit
    def _resolve_cmp_offsets(self, inputs, checked, width, row, cbase, b, limit, cn):
        if is_aiv():
            if const_expr(not self.short_sparse and not self.paged) and checked:
                cn = dtypes.int64(width)
                _certified_linear_offsets(
                    inputs.cmp_sparse_indices,
                    row,
                    width,
                    self.row_offsets,
                    self.gather_in,
                    cbase,
                )
            else:
                cn = _row_offsets(
                    (inputs.cmp_sparse_indices, inputs.cmp_block_table),
                    (b, row, width, limit),
                    (self.row_offsets.view(self.offset_capacity), self.gather_in),
                    (cbase, inputs.cmp_page_size, inputs.cmp_page_stride),
                    self.offset_capacity,
                    self.paged,
                    0,
                )
        else:
            cn = dtypes.int64(width)
            if not checked:
                cn = dtypes.int64(0)
                i = 0
                while i < width:
                    token = inputs.cmp_sparse_indices[row, i]
                    i += 1
                    if token == -1:
                        i = width
                    elif token >= 0 and token < limit:
                        cn += 1
        return cn

    @jit
    def _sparse_cmp_size(
        self, lengths, origin, inputs, limit, row, has_fd, rows, cn, cmp_width
    ):
        cmp_has_lengths, cmp_lengths = lengths
        b, cbase = origin
        width = inputs.cmp_sparse_indices.shape[1] if limit > 0 else 0
        if cmp_has_lengths:
            width = max(0, min(width, cmp_lengths[row]))
        if const_expr(self.ori_sparse):
            cmp_width = min(width, limit)
            cn = _count_row_indices(inputs.cmp_sparse_indices, row, cmp_width, 0, limit)
        else:
            width, checked = self._check_cmp_prefix(
                has_fd, cmp_has_lengths, width, rows, inputs.workspace, row, limit
            )
            cn = self._resolve_cmp_offsets(
                inputs, checked, width, row, cbase, b, limit, cn
            )
        return cmp_width, cn

    @jit
    def _original_span(
        self, inputs, has_ori: Constexpr[bool], row_position, sparse_args
    ):
        b, used, pos, row, _ = row_position
        ori_indices, ori_lengths, ori_has_lengths, omask, _, _ = sparse_args
        obase, first, on = dtypes.int64(0), dtypes.int64(0), dtypes.int64(0)
        if const_expr(has_ori):
            obase, _, length = _span(
                b,
                inputs.ori_capacity,
                inputs.cu_seqlens_ori_kv,
                inputs.seqused_ori_kv,
                inputs.prep_flags & 2,
            )
            first, end = _ori_window(
                length, used, pos, omask, inputs.ori_win_left, inputs.ori_win_right
            )
            if const_expr(self.ori_sparse):
                width = ori_indices.shape[1] if end > first else 0
                if ori_has_lengths:
                    width = max(0, min(width, ori_lengths[row]))
                if is_aiv():
                    on = _row_offsets(
                        (ori_indices, inputs.ori_block_table),
                        (b, row, width, end),
                        (self.row_offsets.view(self.offset_capacity), self.gather_in),
                        (obase, inputs.ori_page_size, inputs.ori_page_stride),
                        self.offset_capacity,
                        self.paged,
                        first,
                    )
                else:
                    on = _count_row_indices(ori_indices, row, width, first, end)
            else:
                on = max(0, end - first)
        return obase, first, on

    @jit
    def _compressed_span(
        self, inputs, has_cmp: Constexpr[bool], row_position, sparse_args, has_fd, rows
    ):
        b, used, pos, row, _ = row_position
        _, _, _, _, cmp_lengths, cmp_has_lengths = sparse_args
        cbase = dtypes.int64(0)
        cn, limit, cmp_width = (
            dtypes.int64(0),
            dtypes.int64(0),
            dtypes.int64(0),
        )
        cmp_length = dtypes.int64(0)
        if const_expr(has_cmp):
            cbase, _, length = _span(
                b,
                inputs.cmp_capacity,
                inputs.cu_seqlens_cmp_kv,
                inputs.seqused_cmp_kv,
                inputs.prep_flags & 4,
            )
            cmp_length = length
            tail = dtypes.int64(0)
            if inputs.cmp_mask_mode == 3 and (inputs.prep_flags & 16) != 0:
                tail = dtypes.int64(inputs.cmp_residual_kv[b])
            limit = _cmp_visible(
                length, used, pos, tail, inputs.cmp_ratio, inputs.cmp_mask_mode
            )
            cn = limit
            if const_expr(self.cmp_sparse):
                cmp_width, cn = self._sparse_cmp_size(
                    (cmp_has_lengths, cmp_lengths),
                    (b, cbase),
                    inputs,
                    limit,
                    row,
                    has_fd,
                    rows,
                    cn,
                    cmp_width,
                )
        return cbase, cn, limit, cmp_width, cmp_length

    @jit
    def _partition_row(self, fa_range, counts, part, has_fd, limit, indices, row):
        first_row, end_row, s2_begin, s2_end = fa_range
        first, on, cn, oticks = counts
        split, cmp_start = part
        if has_fd:
            # S2 counts logical blocks. Sparse partitions count accepted
            # indices, and the final partition consumes the whole remainder.
            cmp_blocks = (cn + PAGE - 1) // PAGE
            if const_expr(self.mode == "csa"):
                cmp_blocks = (min(limit, indices.shape[1]) + PAGE - 1) // PAGE
            blocks = oticks + cmp_blocks
            begin, end, split = _fa_tiles(
                row, first_row, end_row, s2_begin, s2_end, blocks
            )
            if split:
                ori_start = min(begin, oticks) * PAGE
                on = max(0, min(on, min(end, oticks) * PAGE) - ori_start)
                first += ori_start
                cmp_start = max(0, begin - oticks) * PAGE
                cmp_end = max(0, end - oticks) * PAGE
                if end == blocks and begin < end and end > oticks:
                    cmp_end = cn
                cn = max(0, min(cn, cmp_end) - cmp_start)
                oticks = (on + PAGE - 1) // PAGE
        return _Partition(split, first, on, cn, cmp_start, oticks)

    @jit
    def _issue_row_cube(
        self,
        counts,
        location,
        cache_span,
        inputs,
        resident,
        flat_q,
        cached_batch,
        pair: Constexpr[bool],
    ):
        on, cn, oticks, tiles = counts
        b, group, first = location
        obase, cbase, cmp_length, cmp_start = cache_span
        if const_expr(self.resident_cmp) and resident:
            self._cached_hca_cube(
                (
                    inputs.ori_kv,
                    inputs.cmp_kv,
                    inputs.ori_block_table,
                    inputs.cmp_block_table,
                ),
                (b, first, on, cn, cmp_length),
                (obase, cbase, inputs.ori_page_size, inputs.ori_page_stride),
                flat_q,
                group,
                b != cached_batch,
            )
            if cn > 0:
                cached_batch = b
        else:
            self._direct_cube(
                (
                    inputs.ori_kv,
                    inputs.cmp_kv,
                    inputs.ori_block_table,
                    inputs.cmp_block_table,
                ),
                (
                    obase,
                    cbase,
                    inputs.ori_page_size,
                    inputs.cmp_page_size,
                    inputs.ori_page_stride,
                    inputs.cmp_page_stride,
                ),
                (b, first, on, cn, oticks, cmp_start),
                flat_q,
                group,
                tiles,
                pair,
            )
        return cached_batch

    @jit
    def _issue_row_vector(
        self,
        counts,
        position,
        output_group,
        split_info,
        cmp_span,
        dominance,
        inputs,
        resident,
        sc,
        pair: Constexpr[bool],
    ):
        on, cn, oticks, tiles = counts
        row, first_row, s2_begin = position
        flat_out, head_base, group, heads = output_group
        slot, split = split_info
        b, cbase, cmp_start, cmp_width, limit = cmp_span
        dominance_phase, certificate = dominance
        first_part = row != first_row or s2_begin == 0
        has_sink = (inputs.prep_flags & 8) if first_part else 0
        if const_expr(self.resident_cmp) and resident:
            self._cached_hca_vector(
                (flat_out, inputs.lse, inputs.input_sinks),
                counts,
                (inputs.q_descale, inputs.ori_kv_descale, sc, inputs.softmax_scale),
                head_base,
                group,
                has_sink,
            )
        else:
            self._direct_vector(
                counts,
                (inputs.q_descale, inputs.ori_kv_descale, sc, inputs.softmax_scale),
                (flat_out, inputs.lse, inputs.input_sinks, head_base, has_sink),
                (inputs.workspace, slot, split),
                (inputs.ori_kv, inputs.cmp_kv),
                (
                    inputs.cmp_sparse_indices,
                    inputs.cmp_block_table,
                    b,
                    group,
                    heads,
                    cmp_width,
                    limit,
                ),
                (cbase, inputs.cmp_page_size, inputs.cmp_page_stride),
                pair,
                cmp_start,
            )
        if const_expr(dominance_phase == 1):
            self._publish_ori_minimum(inputs.workspace, certificate, on > 0)

    @jit
    def _plan_row(
        self, inputs, sparse_args, fa_range, row_position, routing, has_fd, rows
    ):
        _, _, _, row, _ = row_position
        has_ori, has_cmp, pair = routing
        obase, first, on = self._original_span(
            inputs, has_ori, row_position, sparse_args
        )
        oticks = (on + PAGE - 1) // PAGE
        cbase, cn, limit, cmp_width, cmp_length = self._compressed_span(
            inputs, has_cmp, row_position, sparse_args, has_fd, rows
        )
        split = False
        cmp_start = dtypes.int64(0)
        part = self._partition_row(
            fa_range,
            (first, on, cn, oticks),
            (split, cmp_start),
            has_fd,
            limit,
            inputs.cmp_sparse_indices,
            row,
        )
        tiles = part.oticks + (part.cn + PAGE - 1) // PAGE
        resident = False
        if const_expr(self.resident_cmp and has_cmp and not pair):
            resident = not has_fd and part.on <= PAGE and cmp_length <= 4 * PAGE
        return part, (obase, cbase, cmp_length, cmp_width, limit), tiles, resident

    @jit
    def _compute_row(
        self,
        sparse_args,
        fa_range,
        row_position,
        output_group,
        routing,
        dominance,
        row_state,
        inputs,
        has_fd,
        sc,
    ):
        first_row, _, s2_begin, _ = fa_range
        b, _, _, row, group = row_position
        flat_q, flat_out, head_base, heads, rows = output_group
        _, _, pair = routing
        slot, cached_batch = row_state
        part, spans, tiles, resident = self._plan_row(
            inputs, sparse_args, fa_range, row_position, routing, has_fd, rows
        )
        obase, cbase, cmp_length, cmp_width, limit = spans
        counts = (part.on, part.cn, part.oticks, tiles)
        if is_aic():
            cached_batch = self._issue_row_cube(
                counts,
                (b, group, part.first),
                (obase, cbase, cmp_length, part.cmp_start),
                inputs,
                resident,
                flat_q,
                cached_batch,
                pair,
            )
        else:
            self._issue_row_vector(
                counts,
                (row, first_row, s2_begin),
                (flat_out, head_base, group, heads),
                (slot, part.split),
                (b, cbase, part.cmp_start, cmp_width, limit),
                dominance,
                inputs,
                resident,
                sc,
                pair,
            )
        if part.split:
            slot += 1
        return cached_batch, slot

    @jit
    def _check_certificate(
        self,
        dominance_phase: Constexpr[int],
        workers,
        core,
        row,
        tested,
        cmp_ceiling,
        work,
    ):
        execute = True
        certificate = dtypes.int64(0)
        if const_expr(dominance_phase != 0):
            certificate = (workers + row * self.groups + core % self.groups) * 16
            if const_expr(dominance_phase == 2):
                if tested:
                    execute = not (work[certificate] > cmp_ceiling)
        return execute, certificate

    @jit
    def _run_window_rows(
        self,
        inputs,
        flat_q,
        first_row,
        stop_row,
        stride,
        rows,
        heads,
        head_base,
        flat_out,
    ):
        lengths = (
            inputs.cu_seqlens_q,
            inputs.cu_seqlens_ori_kv,
            inputs.seqused_q,
            inputs.seqused_ori_kv,
        )
        geometry = (stride, inputs.batch, rows, inputs.ori_capacity, inputs.prep_flags)
        group = (heads, head_base)
        window = (inputs.ori_win_left, inputs.ori_win_right)
        cache = (
            inputs.ori_kv,
            inputs.ori_block_table,
            inputs.ori_page_size,
            inputs.ori_page_stride,
        )
        if is_aic():
            if const_expr(self.reuse_window_kv):
                self._reuse_window_cube_rows(
                    lengths, geometry, window, cache, group, flat_q, first_row, stop_row
                )
            else:
                self._window_cube_rows(
                    lengths, geometry, window, cache, group, flat_q, first_row, stop_row
                )
        elif const_expr(self.prefetch_window_softmax):
            self._window_vector_rows(
                lengths,
                geometry,
                window,
                group,
                (inputs.softmax_scale, inputs.q_descale, inputs.ori_kv_descale),
                flat_out,
                inputs.input_sinks,
                first_row,
                stop_row,
            )
        else:
            self._window_output_rows(
                inputs, first_row, stop_row, rows, stride, head_base, heads, flat_out
            )

    @jit
    def _run_paired_rows(
        self, inputs, flat_q, flat_out, first_row, stop_row, stride, rows
    ):
        self.initial_max = Buffer(MemLoc.UB, dtypes.float32, make_layout((HEADS,)))
        if is_aiv():
            if inputs.prep_flags & 8:
                mem_copy(self.initial_max, inputs.input_sinks[0:HEADS])
            else:
                with vf(mode="simd"):
                    m = reg.full_mask(elem_bits=32)
                    reg.vstore(
                        self.initial_max,
                        0,
                        reg.vreinterpret(
                            reg.vdups(0xFF800000, dtypes.uint32), dtypes.float32
                        ),
                        m,
                    )
        self._ori_pair_rows(
            (
                inputs.ori_kv,
                inputs.ori_block_table,
                inputs.ori_page_size,
                inputs.ori_page_stride,
            ),
            (inputs.cu_seqlens_q, inputs.seqused_q, inputs.seqused_ori_kv),
            (stride, inputs.batch, rows, inputs.prep_flags, inputs.ori_win_left),
            flat_q,
            flat_out,
            first_row,
            stop_row,
            inputs.softmax_scale * inputs.q_descale[0] * inputs.ori_kv_descale[0],
            inputs.ori_kv_descale[0],
        )

    @jit
    def _prefetch_row_sink(self, inputs, head_base):
        if const_expr(self.prefetch_dn):
            self.row_sink = Buffer(MemLoc.UB, dtypes.float32, make_layout((HEADS,)))
            if is_aiv() and (inputs.prep_flags & 8):
                mem_copy(
                    self.row_sink, inputs.input_sinks[head_base : head_base + HEADS]
                )

    @jit
    def _run_mixed_rows(
        self,
        sparse_args,
        fa_range,
        certificate_args,
        output_group,
        routing,
        interval,
        inputs,
        dominance_phase: Constexpr[int],
        has_fd,
        sc,
    ):
        first_row, end_row, s2_begin, s2_end = fa_range
        tested, cmp_ceiling, workers = certificate_args
        flat_q, flat_out, head_base, heads, rows = output_group

        work = inputs.workspace
        prefix = inputs.cu_seqlens_q
        core, stride, stop_row, slot = interval
        self._prefetch_row_sink(inputs, head_base)
        cached_batch = dtypes.int64(-1)
        for row in range(first_row, stop_row):
            execute, certificate = self._check_certificate(
                dominance_phase, workers, core, row, tested, cmp_ceiling, work
            )
            if execute:
                b = _batch_for_row(prefix, inputs.batch, row, rows, stride)
                base, _, used = _query_span(
                    prefix, inputs.seqused_q, b, stride, inputs.prep_flags & 1
                )
                pos = row - base
                group = row * inputs.q.shape[1] + head_base
                if pos < used:
                    cached_batch, slot = self._compute_row(
                        sparse_args,
                        fa_range,
                        (b, used, pos, row, group),
                        output_group,
                        routing,
                        (dominance_phase, certificate),
                        (slot, cached_batch),
                        inputs,
                        has_fd,
                        sc,
                    )
                elif is_aiv() and self._owns_padding(
                    has_fd, row, first_row, end_row, s2_begin, s2_end
                ):
                    self._zero_output(flat_out, group)
                    self._write_lse(
                        inputs.lse,
                        inputs.input_sinks,
                        group,
                        head_base,
                        False,
                        False,
                        False,
                    )
                    if const_expr(dominance_phase == 1):
                        self._publish_ori_minimum(work, certificate, False)
                elif has_fd:
                    slot += 1

    @jit
    def _owns_padding(self, has_fd, row, first_row, end_row, s2_begin, s2_end):
        return not has_fd or not (
            (row == first_row and s2_begin > 0) or (row == end_row and s2_end > 0)
        )

    @jit
    def _flush_pv_group(self, last, side_end, group_tile, group_width):
        return (
            const_expr(self.cmp_sparse)
            or last
            or side_end
            or (group_tile + 1) % group_width == 0
        )

    @jit
    def _can_use_bounds(self, has_fd, cmp_has_lengths, width, rows, work):
        return (
            not has_fd
            and not cmp_has_lengths
            and (const_expr(not self.short_sparse) or is_aic())
            and width > 0
            and width % CHUNK == 0
            and rows <= work.shape[0] // 16
        )

    @jit
    def _has_valid_prefix(self, rows, low, high, limit):
        return (
            const_expr(not self.short_sparse)
            and rows >= 1024
            and low >= -1
            and high < limit
        )
