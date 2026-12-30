# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""从分页或连续存储中收集候选 K 和 scale，分开写入 Cube 读取的 GM 工作区。"""

from __future__ import annotations

from typing import NamedTuple
import cannbotdsl as cbd
import cannbotdsl.reg as reg
from cannbotdsl.ops.arch92 import gather_gm2ub

from .quant_sparse_lightning_indexer_common import (
    CANDIDATE_BLOCKS_PER_TILE,
    CANDIDATE_BLOCK_SIZE,
    CANDIDATE_CAPACITY,
    GATHER_ALIGNMENT,
    KEY_BLOCK_BYTES,
    MAX_PACKED_ADDRESS32_BYTES,
    PACKED_BLOCK_BYTES,
    PACKED_D,
    PA_TABLE_CACHE_ENTRIES,
    SCALE_BLOCK_BYTES,
    SCALE_BYTES_PER_TOKEN,
    STAGING_DEPTH,
    TILE_N,
    V0_BUFFER_COUNT,
    VECTOR0_READY_ID,)


class GatherTask(NamedTuple):
    row: object
    valid_blocks: object
    batch: object
    tile: object
    worker: object
    length: object


@cbd.jit
def _publish_packed_k(packed_ub, staging_key, staging_scale, staging_row):
    """按 544 字节的块间距分别写出 K 和 scale，供 Cube 按各自的布局搬入 L1。"""
    key_target = staging_key[staging_row : staging_row + TILE_N, 0:PACKED_D].view(
        CANDIDATE_BLOCKS_PER_TILE, KEY_BLOCK_BYTES)
    scale_target = staging_scale[staging_row : staging_row + TILE_N, 0:SCALE_BYTES_PER_TOKEN].view(
        CANDIDATE_BLOCKS_PER_TILE, SCALE_BLOCK_BYTES)
    cbd.mem_copy(key_target, packed_ub[None, 0:KEY_BLOCK_BYTES])
    cbd.mem_copy(scale_target, packed_ub[None, KEY_BLOCK_BYTES:PACKED_BLOCK_BYTES])


def _split_page(value, reciprocal, divisor, mask):
    _, page = reg.vmull(value, reciprocal, cbd.dtypes.uint32, mask=mask)
    product = reg.vmul(page, divisor, mask=mask)
    page = reg.vselect(reg.vsub(page, reg.vdups(1, cbd.dtypes.uint32, mask=mask), mask=mask), page,
                       cond_mask=reg.vgt(product, value, mask=mask))
    return page, reg.vsub(value, reg.vmul(page, divisor, mask=mask), mask=mask)


_WORD_BASE = 1 << 32


def _stride_words(stride, need_high, mask):
    low = reg.vdups(cbd.dtypes.uint32(stride % _WORD_BASE), cbd.dtypes.uint32, mask=mask)
    high = None
    if cbd.const_expr(need_high):
        high = reg.vdups(cbd.dtypes.uint32(stride // _WORD_BASE), cbd.dtypes.uint32, mask=mask)
    return low, high


def _store_offsets(buffer, first, index, stride, inner, width, wide, mask):
    """TND 按块号乘块宽；PA 按物理页号乘页跨度，再累加页内偏移。"""
    stride_low, stride_high = stride
    if cbd.const_expr(inner is not None):
        relative = reg.vmuls(inner, width, mask=mask)
    if cbd.const_expr(wide):
        low, high = reg.vmull(index, stride_low, cbd.dtypes.uint32, mask=mask)
        if cbd.const_expr(inner is not None):
            carry, low = reg.vaddco(low, relative, mask=mask)
            _, high = reg.vaddc(high, reg.vmul(index, stride_high, mask=mask), carry, mask=mask)
        lo, hi = reg.vinterleave(low, high)
        reg.vstore(buffer, first * 2, lo, mask)
        reg.vstore(buffer, first * 2 + CANDIDATE_BLOCKS_PER_TILE, hi, mask)
    else:
        value = reg.vmul(index, stride_low, mask=mask)
        if cbd.const_expr(inner is not None):
            value = reg.vadd(value, relative, mask=mask)
        reg.vstore(buffer, first, value, mask)


class QsliVector0:
    """编译期确定寻址方式和存储格式。一个 AIV 每次收集 64 个候选块。

    UB 双缓冲由 MTE2 写入，MTE3 读完后归还。
    GM staging 四槽由 MTE3 发布，Cube 搬入 L1 后归还。
    """

    def __init__(self, paged, combine, page_reciprocal):
        self.paged = paged
        self.combine = combine
        self.page_reciprocal = page_reciprocal
        self.key_width = PACKED_BLOCK_BYTES if combine else KEY_BLOCK_BYTES
        self._allocate_buffers()

    def _allocate_buffers(self):
        # Combine 逐块交错存放 K 和 scale，Dispatch 在同一槽内先放全部 K，再放全部 scale。
        shape = ((CANDIDATE_BLOCKS_PER_TILE, PACKED_BLOCK_BYTES) if self.combine
                 else (CANDIDATE_BLOCKS_PER_TILE * PACKED_BLOCK_BYTES,))
        self.buffers = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.uint8, cbd.make_layout(shape), depth=V0_BUFFER_COUNT)
        self.candidate_ub = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, CANDIDATE_CAPACITY)))
        # 两种布局均复用同一块 UB，按需解释为 int32 或 int64 偏移。
        offset_layout = cbd.make_layout((CANDIDATE_CAPACITY * 2,))
        self.key_offsets = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint32, offset_layout)
        if not self.combine:
            self.scale_offsets = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint32, offset_layout)
        if self.paged:
            self.page_table_ub = cbd.Buffer(
                cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, PA_TABLE_CACHE_ENTRIES)))
        elif not self.combine:
            self.max_block = cbd.Buffer(
                cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((CANDIDATE_CAPACITY // CANDIDATE_BLOCKS_PER_TILE,)))

    @cbd.jit
    def bind(self, inputs, sequences, schedule):
        """每次启动只构造一次偏移表视图。分页 K 与 scale 的第 0 轴可分别带 padding。"""
        self.gather_aligned = schedule.gather_aligned != 0
        self.l2_cache_ctl = schedule.gather_l2_ctl
        address_layout = cbd.make_layout((CANDIDATE_CAPACITY,))
        self.key_offsets64 = cbd.from_tensor(self.key_offsets, cbd.dtypes.int64, address_layout)
        self.key_offsets32 = cbd.from_tensor(self.key_offsets, dtype=cbd.dtypes.int32)
        if cbd.const_expr(not self.combine):
            self.scale_offsets64 = cbd.from_tensor(self.scale_offsets, cbd.dtypes.int64, address_layout)
            self.scale_offsets32 = cbd.from_tensor(self.scale_offsets, dtype=cbd.dtypes.int32)
        if cbd.const_expr(self.paged):
            key = inputs.key
            self.blocks_per_page = key.shape[1]
            self.key_stride = cbd.dtypes.int64(key.stride[0])
            self.cached = sequences.key_index.shape[1] <= PA_TABLE_CACHE_ENTRIES
            extent = cbd.dtypes.int64(key.shape[0]) * self.key_stride
            self.keys = cbd.from_tensor(key, cbd.dtypes.uint8, cbd.make_layout((extent,)))
            if cbd.const_expr(not self.combine):
                scale = inputs.key_scale
                self.scale_stride = cbd.dtypes.int64(scale.stride[0])
                scale_extent = cbd.dtypes.int64(scale.shape[0]) * self.scale_stride
                self.scales = cbd.from_tensor(scale, cbd.dtypes.uint8, cbd.make_layout((scale_extent,)))
                extent = max(extent, scale_extent)
            self.wide = extent > MAX_PACKED_ADDRESS32_BYTES or not self.cached
            self.vector_offsets = self.gather_aligned and self.cached
        else:
            self.key_stride = self.key_width
            self.scale_stride = SCALE_BLOCK_BYTES

    @cbd.jit
    def bind_tnd(self, inputs, base, length):
        """偏移相对于当前序列。Combine 的 base 以块计，Dispatch 的 base 以 token 计。"""
        blocks = (length + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
        self.wide = blocks > MAX_PACKED_ADDRESS32_BYTES // self.key_width
        self.keys = inputs.key[base:, None]
        self.vector_offsets = self.gather_aligned
        if cbd.const_expr(not self.combine):
            self.scales = inputs.key_scale[base:, None]
            self.scale_flat = self.scales.view(self.scales.shape[0] * SCALE_BYTES_PER_TOKEN)
            self.vector_offsets = self.gather_aligned and (base * SCALE_BYTES_PER_TOKEN) % GATHER_ALIGNMENT == 0

    @cbd.jit
    def preload_table(self, table, batch):
        if self.cached:
            cbd.mem_copy(self.page_table_ub[0:1, 0 : table.shape[1]], table[batch : batch + 1, 0 : table.shape[1]])

    @cbd.jit
    def _load_candidates(self, candidates, row):
        cbd.mem_copy(
            self.candidate_ub,
            cbd.tile_slice(candidates, (1, 1, CANDIDATE_CAPACITY), (row, 0, 0)).view(
                1, CANDIDATE_CAPACITY),)
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.V, 0)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.V, 0)

    @cbd.jit
    def prepare_addresses(self, candidates, row, valid_blocks, begin, end):
        """逐行准备逻辑顺序的偏移，尾部无效位置复用最后一个有效地址。"""
        if self.vector_offsets:
            self._load_candidates(candidates, row)
            if self.wide:
                self._prepare_offsets(valid_blocks, begin, end, wide=True)
            else:
                self._prepare_offsets(valid_blocks, begin, end, wide=False)
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.MTE2, 6)
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.MTE2, 6)
            if cbd.const_expr(not self.paged and not self.combine):
                cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.S, 6)
                cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.S, 6)

    @cbd.jit
    def _prepare_offsets(self, valid_blocks, candidate_begin, candidate_end, wide):
        """先按布局取页号或序列内块号，再统一生成 GatherDMA 字节偏移。"""
        with cbd.vf(mode="simd"):
            mask = reg.full_mask()
            lanes = reg.varange(0, cbd.dtypes.uint32)
            if cbd.const_expr(self.paged):
                reciprocal = reg.vdups(self.page_reciprocal, cbd.dtypes.uint32, mask=mask)
                divisor = reg.vdups(self.blocks_per_page, cbd.dtypes.uint32, mask=mask)
            key_stride = _stride_words(self.key_stride, self.paged and wide, mask)
            if cbd.const_expr(not self.combine):
                scale_stride = _stride_words(self.scale_stride, self.paged and wide, mask)
            for chunk in cbd.range(candidate_begin // CANDIDATE_BLOCKS_PER_TILE,
                                   candidate_end // CANDIDATE_BLOCKS_PER_TILE, unroll=1):
                first = chunk * CANDIDATE_BLOCKS_PER_TILE
                positions = reg.vadds(lanes, cbd.dtypes.uint32(first), mask=mask)
                safe = reg.vmins(positions, cbd.dtypes.uint32(valid_blocks - 1), mask=mask)
                ids = reg.vmaxs(reg.vgather(self.candidate_ub, safe, mask=mask), 0, mask=mask)
                index = reg.vreinterpret(ids, cbd.dtypes.uint32)
                inner = None
                if cbd.const_expr(self.paged):
                    page, inner = _split_page(index, reciprocal, divisor, mask)
                    physical = reg.vgather(self.page_table_ub, page, mask=mask)
                    index = reg.vreinterpret(physical, cbd.dtypes.uint32)
                elif cbd.const_expr(not self.combine):
                    reg.vstore_first(self.max_block, chunk, reg.vreduce_max(ids, mask=mask))
                _store_offsets(self.key_offsets, first, index, key_stride, inner, self.key_width, wide, mask)
                if cbd.const_expr(not self.combine):
                    _store_offsets(self.scale_offsets, first, index, scale_stride, inner, SCALE_BLOCK_BYTES, wide, mask)

    @cbd.jit
    def _read_blocks(self, key_ub, scale_ub, first, wide):
        offsets = self.key_offsets64 if cbd.const_expr(wide) else self.key_offsets32
        gather_gm2ub(key_ub, self.keys, offsets[first:first + CANDIDATE_BLOCKS_PER_TILE],
                     offset_num=CANDIDATE_BLOCKS_PER_TILE, burst_len=self.key_width, dst_stride=self.key_width,
                     l2_cache_ctl=self.l2_cache_ctl)
        if cbd.const_expr(not self.combine):
            scales = self.scale_offsets64 if cbd.const_expr(wide) else self.scale_offsets32
            gather_gm2ub(scale_ub, self.scales, scales[first:first + CANDIDATE_BLOCKS_PER_TILE],
                         offset_num=CANDIDATE_BLOCKS_PER_TILE, burst_len=SCALE_BLOCK_BYTES, dst_stride=SCALE_BLOCK_BYTES,
                         l2_cache_ctl=self.l2_cache_ctl)

    @cbd.jit
    def _prepare_pa_scalar(self, inputs, table, task, key_ub, scale_ub, first):
        """标量查页表，未对齐的页直接拷贝，对齐的页写入 64 位偏移表。"""
        for lane in range(CANDIDATE_BLOCKS_PER_TILE):
            pos = min(first + lane, cbd.dtypes.int64(task.valid_blocks) - 1)
            block = cbd.dtypes.int64(inputs.candidate_block_indices[task.row, 0, pos])
            physical = cbd.dtypes.int64(table[task.batch, block // self.blocks_per_page])
            inner = block % self.blocks_per_page
            address = physical * self.key_stride + inner * self.key_width
            if self.gather_aligned:
                self.key_offsets64[first + lane] = address
            else:
                cbd.mem_copy(key_ub[lane : lane + 1, None],
                             self.keys[address : address + self.key_width].view(1, self.key_width))
            if cbd.const_expr(not self.combine):
                start = physical * self.scale_stride + inner * SCALE_BLOCK_BYTES
                if self.gather_aligned:
                    self.scale_offsets64[first + lane] = start
                else:
                    cbd.mem_copy(scale_ub[lane : lane + 1, None],
                                 self.scales[start : start + SCALE_BLOCK_BYTES].view(1, SCALE_BLOCK_BYTES))

    @cbd.jit
    def _copy_tail(self, key_target, scale_target, source_row, count):
        """仅读取本序列的有效 token。复制末行 K，缺失的 scale 填充为 E8M0 的 1。"""
        key_source = self.keys[source_row : source_row + count, None]
        cbd.mem_copy(key_target[0:count, None], key_source)
        for row in cbd.range_constexpr(count, CANDIDATE_BLOCK_SIZE):
            cbd.mem_copy(key_target[row : row + 1, None], key_source[count - 1 : count, None])
        scale_offset = source_row * SCALE_BYTES_PER_TOKEN
        scale_count = count * SCALE_BYTES_PER_TOKEN
        scale_tail = self.scale_flat[scale_offset : scale_offset + scale_count].view(1, scale_count)
        cbd.mem_copy(scale_target, scale_tail.pad((0, SCALE_BLOCK_BYTES - scale_count), value=127))

    @cbd.jit
    def _copy_tnd_blocks(self, key_ub, scale_ub, candidates, task, first):
        """未对齐或含尾块时逐块复制；所有源地址均相对当前序列。"""
        for lane in range(CANDIDATE_BLOCKS_PER_TILE):
            pos = min(first + lane, cbd.dtypes.int64(task.valid_blocks) - 1)
            block = cbd.dtypes.int64(candidates[task.row, 0, pos])
            key_target = key_ub[lane : lane + 1, None]
            if cbd.const_expr(self.combine):
                cbd.mem_copy(key_target, self.keys[block:block + 1, None])
            else:
                start = block * CANDIDATE_BLOCK_SIZE
                count = min(cbd.dtypes.int64(CANDIDATE_BLOCK_SIZE), task.length - start)
                rows = key_target.view(CANDIDATE_BLOCK_SIZE, PACKED_D)
                scale_target = scale_ub[lane : lane + 1, None]
                if count == CANDIDATE_BLOCK_SIZE:
                    cbd.mem_copy(rows, self.keys[start : start + CANDIDATE_BLOCK_SIZE, None])
                    cbd.mem_copy(scale_target.view(CANDIDATE_BLOCK_SIZE, SCALE_BYTES_PER_TOKEN),
                                 self.scales[start : start + CANDIDATE_BLOCK_SIZE, None])
                else:
                    for tail in cbd.range_constexpr(1, CANDIDATE_BLOCK_SIZE):
                        if count == tail:
                            self._copy_tail(rows, scale_target, start, tail)

    @cbd.jit
    def gather(self, inputs, sequences, workspace, task):
        """每次收集推进一对 UB 读写游标。K 和 scale 均写回 GM 后通知 Cube。"""
        first = cbd.dtypes.int64(task.tile) * CANDIDATE_BLOCKS_PER_TILE
        row = (task.worker * STAGING_DEPTH + task.tile % STAGING_DEPTH) * TILE_N
        buf = self.buffers.next_write()
        if cbd.const_expr(self.combine):
            key_ub = buf
            scale_ub = buf
        else:
            cut = CANDIDATE_BLOCKS_PER_TILE * KEY_BLOCK_BYTES
            key_ub = buf[:cut].view(CANDIDATE_BLOCKS_PER_TILE, KEY_BLOCK_BYTES)
            scale_ub = buf[cut:].view(CANDIDATE_BLOCKS_PER_TILE, SCALE_BLOCK_BYTES)
        if cbd.const_expr(self.paged):
            if not self.vector_offsets:
                self._prepare_pa_scalar(inputs, sequences.key_index, task, key_ub, scale_ub, first)
            use_gather = self.gather_aligned
        else:
            use_gather = self.vector_offsets
            if cbd.const_expr(not self.combine):
                if self.vector_offsets:
                    # Dispatch 只有完整的块可以整块读取。
                    use_gather = cbd.dtypes.int64(self.max_block[task.tile]) < task.length // CANDIDATE_BLOCK_SIZE
            if not use_gather:
                self._copy_tnd_blocks(key_ub, scale_ub, inputs.candidate_block_indices, task, first)
        if use_gather:
            if self.wide:
                self._read_blocks(key_ub, scale_ub, first, wide=True)
            else:
                self._read_blocks(key_ub, scale_ub, first, wide=False)
        ready = self.buffers.next_read()
        if cbd.const_expr(self.combine):
            _publish_packed_k(ready, workspace.staging_key, workspace.staging_scale, row)
        else:
            cbd.mem_copy(workspace.staging_key[row:row + TILE_N, None], ready[:cut].view(TILE_N, PACKED_D))
            cbd.mem_copy(workspace.staging_scale[row:row + TILE_N, None],
                         ready[cut:].view(TILE_N, SCALE_BYTES_PER_TOKEN))
        cbd.vec_sync_intra_arrive(cbd.PIPE.MTE3, VECTOR0_READY_ID + task.tile % STAGING_DEPTH)

    @cbd.jit
    def wait_staging_ready(self, tile):
        slot = tile % STAGING_DEPTH
        cbd.cube_sync_intra_wait(cbd.PIPE.MTE2, VECTOR0_READY_ID + slot)

    @cbd.jit
    def wait_staging_reusable(self, tile):
        cbd.vec_sync_intra_wait(cbd.PIPE.MTE2, 10 + tile % STAGING_DEPTH)

    @cbd.jit
    def signal_staging_consumed(self, tile):
        slot = tile % STAGING_DEPTH
        cbd.cube_sync_intra_arrive(cbd.PIPE.MTE2, 10 + slot)
