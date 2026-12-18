# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""PA 与 TND 的候选 K 收集和 staging 槽位同步。"""

from __future__ import annotations

from typing import NamedTuple
import cannbotdsl as cbd
import cannbotdsl.reg as reg

from .quant_sparse_lightning_indexer_common import (
    CANDIDATE_BLOCKS_PER_HALF,
    CANDIDATE_BLOCKS_PER_TILE,
    CANDIDATE_BLOCK_SIZE,
    CANDIDATE_CAPACITY,
    HALVES_PER_TILE,
    KEY_BLOCK_BYTES,
    MAX_COPY_SOURCE_GAP_BYTES,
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


class _QsliVector0GatherHalfSource(NamedTuple):
    half: object
    key: object
    candidate_block_indices: object
    candidate_block_length: object
    block_table: object


class GatherTask(NamedTuple):
    task_query_row: object
    batch_idx: object
    candidate_tile: object


class _QsliVector0GatherHalfStaging(NamedTuple):
    staging_key: object
    staging_scale: object
    task_idx: object
    has_block_table: object
    packed_ub: object
    slot: object


class PaGatherSource(NamedTuple):
    key: object
    candidate_block_indices: object
    candidate_block_length: object
    block_table: object


class PaGatherStaging(NamedTuple):
    staging_key: object
    staging_scale: object
    task_idx: object
    has_block_table: object


class _QsliTndGatherGatherHalfTndSource(NamedTuple):
    key: object
    key_scale: object
    candidates: object
    candidate_length: object
    base: object
    length: object


class _TndHalfTask(NamedTuple):
    half: object
    query_row: object
    tile: object


class _QsliTndGatherGatherHalfTndStaging(NamedTuple):
    staging_key: object
    staging_scale: object
    worker: object
    packed_ub: object
    slot: object


class TndGatherSource(NamedTuple):
    key: object
    key_scale: object
    candidate_block_indices: object
    candidate_block_length: object
    cu_seqlens_k: object
    fixed_k: object


class TndGatherStaging(NamedTuple):
    staging_key: object
    staging_scale: object
    task_idx: object


@cbd.jit
def _copy_pa_row(packed_ub, block_idx, key_storage, address):
    destination = cbd.tile_slice(packed_ub, (1, PACKED_BLOCK_BYTES), (block_idx, 0))
    source = key_storage[address : address + PACKED_BLOCK_BYTES,].view(1, PACKED_BLOCK_BYTES)
    cbd.mem_copy(destination, source)


@cbd.jit
def _copy_pa_pair(packed_ub, pair, key_storage, first, second):
    gap = second - first
    pair_ok = (
        (1 if gap - PACKED_BLOCK_BYTES <= MAX_COPY_SOURCE_GAP_BYTES else 0)
        if gap >= PACKED_BLOCK_BYTES
        else 0)
    if pair_ok != 0:
        source = key_storage[first : first + gap + PACKED_BLOCK_BYTES,]
        first_source = source[0:PACKED_BLOCK_BYTES,].view(1, PACKED_BLOCK_BYTES)
        second_source = source[gap : gap + PACKED_BLOCK_BYTES,].view(1, PACKED_BLOCK_BYTES)
        cbd.mem_copy(
            cbd.tile_slice(packed_ub, (2, PACKED_BLOCK_BYTES), (pair, 0)), (first_source, second_source))
    else:
        _copy_pa_row(packed_ub, pair * 2, key_storage, first)
        _copy_pa_row(packed_ub, pair * 2 + 1, key_storage, second)


@cbd.jit
def _publish_packed_k(packed_ub, staging_key, staging_scale, staging_row):
    key_target = staging_key[staging_row : staging_row + TILE_N // 2, 0:PACKED_D].view(
        CANDIDATE_BLOCKS_PER_HALF, KEY_BLOCK_BYTES)
    scale_target = staging_scale[staging_row : staging_row + TILE_N // 2, 0:4].view(
        CANDIDATE_BLOCKS_PER_HALF, 32)
    cbd.mem_copy(key_target, packed_ub[None, 0:KEY_BLOCK_BYTES])
    cbd.mem_copy(scale_target, packed_ub[None, KEY_BLOCK_BYTES:PACKED_BLOCK_BYTES])


def _split_page(value, reciprocal, divisor, mask):
    _, page = reg.vmull(value, reciprocal, cbd.dtypes.uint32, mask=mask)
    product = reg.vmul(page, divisor, mask=mask)
    page = reg.vselect(reg.vsub(page, reg.vdups(1, cbd.dtypes.uint32, mask=mask), mask=mask), page,
                       cond_mask=reg.vgt(product, value, mask=mask))
    return page, reg.vsub(value, reg.vmul(page, divisor, mask=mask), mask=mask)


class QsliVector0:
    """Each AIV gathers packed K/scales through two UB buffers into the GM ring."""

    def __init__(self, blocks_per_page=None, page_reciprocal=None):
        self.blocks_per_page = blocks_per_page
        self.page_reciprocal = page_reciprocal
        self._allocate_buffers()

    def _allocate_buffers(self):
        # 每个 AIV 每槽接收 32 个候选块：32 * 544 = 17408 字节。
        # MTE2/MTE3 通过事件 2 + half 交接固定地址。每次 gather 均按 half 选槽。
        self.packed_buffers = [
            cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint8,
                       cbd.make_layout((CANDIDATE_BLOCKS_PER_HALF, PACKED_BLOCK_BYTES)))
            for _ in range(V0_BUFFER_COUNT)
        ]
        self.candidate_ub = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, CANDIDATE_CAPACITY)))
        self.pair_swaps = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.uint32, cbd.make_layout((1, CANDIDATE_CAPACITY)))
        self.physical_blocks = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.uint32, cbd.make_layout((1, CANDIDATE_CAPACITY * 2)))
        self.pa_table_capacity = (
            PA_TABLE_CACHE_ENTRIES  # UB cache capacity; larger tables use the scalar path.
        )
        self.page_table_ub = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, self.pa_table_capacity)))

    @cbd.jit
    def preload_table(self, table, batch, has_block_table):
        if has_block_table and table.shape[1] <= self.pa_table_capacity:
            cbd.mem_copy(
                self.page_table_ub[0:1, 0 : table.shape[1]], table[batch : batch + 1, 0 : table.shape[1]])
            # Complete the page-table DMA before issuing address generation for this batch.
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.S, 7)
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.S, 7)

    @cbd.jit
    def prepare_addresses(self, candidates, row, valid_blocks, key_stride, candidate_begin, candidate_end,
                          key_extent_bytes, table_length, has_block_table):
        if has_block_table and table_length <= self.pa_table_capacity:
            if key_extent_bytes <= MAX_PACKED_ADDRESS32_BYTES:
                self._prepare_addresses32(
                    candidates, row, valid_blocks, key_stride, candidate_begin, candidate_end)
            else:
                self._prepare_addresses64(
                    candidates, row, valid_blocks, key_stride, candidate_begin, candidate_end)
        else:
            # The scalar fallback preserves candidate order.
            with cbd.vf(mode="simd"):
                mask = reg.full_mask()
                zero = reg.vdups(0, cbd.dtypes.uint32, mask=mask)
                for chunk in cbd.range(CANDIDATE_CAPACITY // 64, unroll=1):
                    reg.vstore(self.pair_swaps, chunk * 64, zero, mask)

    @cbd.jit
    def _prepare_addresses32(self, candidates, row, valid_blocks, key_stride, candidate_begin, candidate_end):
        cbd.mem_copy(
            self.candidate_ub,
            cbd.tile_slice(candidates, (1, 1, CANDIDATE_CAPACITY), (row, 0, 0)).view(
                1, CANDIDATE_CAPACITY),)
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.V, 0)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.V, 0)
        with cbd.vf(mode="simd"):
            mask = reg.full_mask()
            all_lanes = mask
            lane_position = reg.varange(0, cbd.dtypes.uint32)
            lane = lane_position
            position_offsets = lane_position
            reciprocal = reg.vdups(self.page_reciprocal, cbd.dtypes.uint32, mask=mask)
            divisor = reg.vdups(self.blocks_per_page, cbd.dtypes.uint32, mask=mask)
            stride_low = reg.vdups(
                cbd.dtypes.uint32(key_stride % 4294967296), cbd.dtypes.uint32, mask=mask)
            even_lane = reg.vbitwise_and(
                lane, reg.vdups(0xFFFFFFFE, cbd.dtypes.uint32, mask=mask), mask=mask)
            odd_lane = reg.vadd(even_lane, reg.vdups(1, cbd.dtypes.uint32, mask=mask), mask=mask)
            one = reg.vdups(1, cbd.dtypes.uint32, mask=mask)
            zero = reg.vdups(0, cbd.dtypes.uint32, mask=mask)
            for chunk in cbd.range(candidate_begin // 64, candidate_end // 64, unroll=1):
                logical_position = reg.vadds(position_offsets, cbd.dtypes.uint32(chunk * 64), mask=mask)
                safe_position = reg.vmins(
                    logical_position, cbd.dtypes.uint32(valid_blocks - 1), mask=mask)
                candidate = reg.vmaxs(
                    reg.vgather(self.candidate_ub, safe_position, mask=mask), 0, mask=mask)
                unsigned_candidate = reg.vreinterpret(candidate, cbd.dtypes.uint32)
                page, offset = _split_page(unsigned_candidate, reciprocal, divisor, mask)
                physical = reg.vgather(
                    self.page_table_ub, reg.vreinterpret(page, cbd.dtypes.uint32), mask=mask)
                physical = reg.vreinterpret(physical, cbd.dtypes.uint32)
                low = reg.vmul(physical, stride_low, mask=mask)
                offset_bytes = reg.vreinterpret(
                    reg.vmuls(offset, PACKED_BLOCK_BYTES, mask=mask), cbd.dtypes.uint32)
                low = reg.vadd(low, offset_bytes, mask=mask)
                even_low = reg.vgather_reg(low, even_lane)
                odd_low = reg.vgather_reg(low, odd_lane)
                low_gt = reg.vselect(one, zero, cond_mask=reg.vgt(even_low, odd_low, mask=all_lanes))
                swap = low_gt
                permutation = reg.vbitwise_xor(lane, swap, mask=all_lanes)
                low = reg.vgather_reg(low, permutation)
                reg.vstore(
                    self.pair_swaps,
                    chunk * CANDIDATE_BLOCKS_PER_TILE,
                    reg.vmuls(swap, 4, mask=all_lanes),
                    reg.update_mask(
                        (candidate_end // 64 - chunk) * CANDIDATE_BLOCKS_PER_TILE, elem_bits=32)[0],)
                reg.vstore(
                    self.physical_blocks,
                    chunk * CANDIDATE_BLOCKS_PER_TILE,
                    low,
                    reg.update_mask(
                        (candidate_end // 64 - chunk) * CANDIDATE_BLOCKS_PER_TILE, elem_bits=32)[0],)
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.S, 6)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.S, 6)

    @cbd.jit
    def _prepare_addresses64(self, candidates, row, valid_blocks, key_stride, candidate_begin, candidate_end):
        cbd.mem_copy(
            self.candidate_ub,
            cbd.tile_slice(candidates, (1, 1, CANDIDATE_CAPACITY), (row, 0, 0)).view(
                1, CANDIDATE_CAPACITY),)
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.V, 0)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.V, 0)
        with cbd.vf(mode="simd"):
            mask = reg.full_mask()
            all_lanes = mask
            lane_position = reg.varange(0, cbd.dtypes.uint32)
            lane = lane_position
            position_offsets = lane_position
            reciprocal = reg.vdups(self.page_reciprocal, cbd.dtypes.uint32, mask=mask)
            divisor = reg.vdups(self.blocks_per_page, cbd.dtypes.uint32, mask=mask)
            stride_low = reg.vdups(
                cbd.dtypes.uint32(key_stride % 4294967296), cbd.dtypes.uint32, mask=mask)
            stride_high = reg.vdups(
                cbd.dtypes.uint32(key_stride // 4294967296), cbd.dtypes.uint32, mask=mask)
            even_lane = reg.vbitwise_and(
                lane, reg.vdups(0xFFFFFFFE, cbd.dtypes.uint32, mask=mask), mask=mask)
            odd_lane = reg.vadd(even_lane, reg.vdups(1, cbd.dtypes.uint32, mask=mask), mask=mask)
            one = reg.vdups(1, cbd.dtypes.uint32, mask=mask)
            zero = reg.vdups(0, cbd.dtypes.uint32, mask=mask)
            for chunk in cbd.range(candidate_begin // 64, candidate_end // 64, unroll=1):
                logical_position = reg.vadds(position_offsets, cbd.dtypes.uint32(chunk * 64), mask=mask)
                safe_position = reg.vmins(
                    logical_position, cbd.dtypes.uint32(valid_blocks - 1), mask=mask)
                candidate = reg.vmaxs(
                    reg.vgather(self.candidate_ub, safe_position, mask=mask), 0, mask=mask)
                unsigned_candidate = reg.vreinterpret(candidate, cbd.dtypes.uint32)
                page, offset = _split_page(unsigned_candidate, reciprocal, divisor, mask)
                physical = reg.vgather(
                    self.page_table_ub, reg.vreinterpret(page, cbd.dtypes.uint32), mask=mask)
                physical = reg.vreinterpret(physical, cbd.dtypes.uint32)
                low, high = reg.vmull(physical, stride_low, cbd.dtypes.uint32, mask=mask)
                offset_bytes = reg.vreinterpret(
                    reg.vmuls(offset, PACKED_BLOCK_BYTES, mask=mask), cbd.dtypes.uint32)
                carry, low = reg.vaddco(low, offset_bytes, mask=mask)
                carry_out, high = reg.vaddc(
                    high, reg.vmul(physical, stride_high, mask=mask), carry, mask=mask)
                even_low = reg.vgather_reg(low, even_lane)
                odd_low = reg.vgather_reg(low, odd_lane)
                even_high = reg.vgather_reg(high, even_lane)
                odd_high = reg.vgather_reg(high, odd_lane)
                low_gt = reg.vselect(one, zero, cond_mask=reg.vgt(even_low, odd_low, mask=all_lanes))
                high_gt = reg.vselect(one, zero, cond_mask=reg.vgt(even_high, odd_high, mask=all_lanes))
                swap = reg.vselect(
                    low_gt, high_gt, cond_mask=reg.veq(even_high, odd_high, mask=all_lanes))
                permutation = reg.vbitwise_xor(lane, swap, mask=all_lanes)
                low = reg.vgather_reg(low, permutation)
                high = reg.vgather_reg(high, permutation)
                reg.vstore(
                    self.pair_swaps,
                    chunk * CANDIDATE_BLOCKS_PER_TILE,
                    reg.vmuls(swap, 4, mask=all_lanes),
                    reg.update_mask(
                        (candidate_end // 64 - chunk) * CANDIDATE_BLOCKS_PER_TILE, elem_bits=32)[0],)
                interleaved0, interleaved1 = reg.vinterleave(low, high)
                store_mask = reg.full_mask()
                first_address = chunk * CANDIDATE_BLOCKS_PER_TILE * 2
                reg.vstore(self.physical_blocks, first_address, interleaved0, store_mask)
                tail_mask = store_mask
                reg.vstore(self.physical_blocks, first_address + 64, interleaved1, tail_mask)
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.S, 6)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.S, 6)

    @cbd.jit
    def _gather_half(self, source, task, staging):
        half, key, candidate_block_indices, candidate_block_length, block_table = source
        task_query_row, batch_idx, candidate_tile = task
        staging_key, staging_scale, task_idx, has_block_table, packed_ub, slot = staging
        if not has_block_table or block_table.shape[1] > self.pa_table_capacity:
            self._gather_half_scalar(
                _QsliVector0GatherHalfSource(half=half, key=key, candidate_block_indices=candidate_block_indices,
                                             candidate_block_length=candidate_block_length, block_table=block_table),
                GatherTask(
                    task_query_row=task_query_row, batch_idx=batch_idx, candidate_tile=candidate_tile),
                _QsliVector0GatherHalfStaging(staging_key=staging_key, staging_scale=staging_scale,
                                              task_idx=task_idx, has_block_table=has_block_table,
                                              packed_ub=packed_ub, slot=slot),)
        elif cbd.dtypes.int64(key.shape[0]) * cbd.dtypes.int64(key.stride[0]) <= 2147483648:
            self._gather_half32(
                _QsliVector0GatherHalfSource(half=half, key=key, candidate_block_indices=candidate_block_indices,
                                             candidate_block_length=candidate_block_length, block_table=block_table),
                GatherTask(
                    task_query_row=task_query_row, batch_idx=batch_idx, candidate_tile=candidate_tile),
                _QsliVector0GatherHalfStaging(staging_key=staging_key, staging_scale=staging_scale,
                                              task_idx=task_idx, has_block_table=has_block_table,
                                              packed_ub=packed_ub, slot=slot),)
        else:
            self._gather_half64(
                _QsliVector0GatherHalfSource(half=half, key=key, candidate_block_indices=candidate_block_indices,
                                             candidate_block_length=candidate_block_length, block_table=block_table),
                GatherTask(
                    task_query_row=task_query_row, batch_idx=batch_idx, candidate_tile=candidate_tile),
                _QsliVector0GatherHalfStaging(staging_key=staging_key, staging_scale=staging_scale,
                                              task_idx=task_idx, has_block_table=has_block_table,
                                              packed_ub=packed_ub, slot=slot),)

    @cbd.jit
    def _gather_half_scalar(self, source, task, staging):
        half, key, candidate_block_indices, candidate_block_length, block_table = source
        task_query_row, batch_idx, candidate_tile = task
        staging_key, staging_scale, task_idx, has_block_table, packed_ub, slot = staging
        staging_row = (
            cbd.dtypes.int64(task_idx) * STAGING_DEPTH + cbd.dtypes.int64(candidate_tile) % STAGING_DEPTH
        ) * TILE_N + cbd.dtypes.int64(half) * (TILE_N // 2)
        first_candidate = (
            cbd.dtypes.int64(candidate_tile) * CANDIDATE_BLOCKS_PER_TILE
            + cbd.dtypes.int64(half) * CANDIDATE_BLOCKS_PER_HALF)
        valid_blocks = cbd.dtypes.int64(candidate_block_length)
        if slot == 0:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)
        if self.batch_consistency != 0:
            for block_idx in range(CANDIDATE_BLOCKS_PER_HALF):
                pos = first_candidate + block_idx
                safe_pos = cbd.dtypes.int64((pos if pos < valid_blocks else valid_blocks - 1))
                block = cbd.dtypes.int64(candidate_block_indices[task_query_row, 0, safe_pos])
                page = block // self.blocks_per_page
                within_page = block % self.blocks_per_page
                physical = page
                if has_block_table:
                    physical = cbd.dtypes.int64(block_table[batch_idx, page])
                address = physical * key.stride[0] + within_page * PACKED_BLOCK_BYTES
                _copy_pa_row(packed_ub, block_idx, self.key_storage, address)
        else:
            for pair in range(CANDIDATE_BLOCKS_PER_HALF // 2):
                addresses = []
                for item in cbd.range_constexpr(2):
                    block_idx = pair * 2 + item
                    pos = first_candidate + block_idx
                    safe_pos = cbd.dtypes.int64((pos if pos < valid_blocks else valid_blocks - 1))
                    block = cbd.dtypes.int64(candidate_block_indices[task_query_row, 0, safe_pos])
                    page = block // self.blocks_per_page
                    within_page = block % self.blocks_per_page
                    physical = page
                    if has_block_table:
                        physical = cbd.dtypes.int64(block_table[batch_idx, page])
                    address = physical * key.stride[0] + within_page * PACKED_BLOCK_BYTES
                    addresses.append(address)
                _copy_pa_pair(packed_ub, pair, self.key_storage, addresses[0], addresses[1])
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        _publish_packed_k(packed_ub, staging_key, staging_scale, staging_row)
        if slot == 0:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)

    @cbd.jit
    def _gather_half32(self, source, task, staging):
        half, key, candidate_block_indices, candidate_block_length, block_table = source
        task_query_row, batch_idx, candidate_tile = task
        staging_key, staging_scale, task_idx, has_block_table, packed_ub, slot = staging
        staging_row = (
            cbd.dtypes.int64(task_idx) * STAGING_DEPTH + cbd.dtypes.int64(candidate_tile) % STAGING_DEPTH
        ) * TILE_N + cbd.dtypes.int64(half) * (TILE_N // 2)
        first_candidate = cbd.dtypes.int64(candidate_tile) * CANDIDATE_BLOCKS_PER_TILE
        first_candidate += cbd.dtypes.int64(half) * CANDIDATE_BLOCKS_PER_HALF
        if slot == 0:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)
        if self.batch_consistency != 0:
            for block_idx in range(CANDIDATE_BLOCKS_PER_HALF):
                pos = first_candidate + block_idx
                address = cbd.dtypes.int64(self.physical_blocks[0, pos])
                _copy_pa_row(packed_ub, block_idx, self.key_storage, address)
        else:
            for pair in range(CANDIDATE_BLOCKS_PER_HALF // 2):
                packed_pair = cbd.from_tensor(self.physical_blocks, cbd.dtypes.uint64,
                                              cbd.make_layout((1, CANDIDATE_CAPACITY // 2)))[0,
                                                  first_candidate // 2 + pair]
                first = cbd.dtypes.int64(cbd.dtypes.uint32(packed_pair))
                second = cbd.dtypes.int64(packed_pair // 4294967296)
                _copy_pa_pair(packed_ub, pair, self.key_storage, first, second)
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        _publish_packed_k(packed_ub, staging_key, staging_scale, staging_row)
        if slot == 0:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)

    @cbd.jit
    def _gather_half64(self, source, task, staging):
        half, key, candidate_block_indices, candidate_block_length, block_table = source
        task_query_row, batch_idx, candidate_tile = task
        staging_key, staging_scale, task_idx, has_block_table, packed_ub, slot = staging
        staging_row = (
            cbd.dtypes.int64(task_idx) * STAGING_DEPTH + cbd.dtypes.int64(candidate_tile) % STAGING_DEPTH
        ) * TILE_N + cbd.dtypes.int64(half) * (TILE_N // 2)
        first_candidate = cbd.dtypes.int64(candidate_tile) * CANDIDATE_BLOCKS_PER_TILE
        first_candidate += cbd.dtypes.int64(half) * CANDIDATE_BLOCKS_PER_HALF
        if slot == 0:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)
        if self.batch_consistency != 0:
            for block_idx in range(CANDIDATE_BLOCKS_PER_HALF):
                pos = first_candidate + block_idx
                address = cbd.from_tensor(
                    self.physical_blocks, cbd.dtypes.int64, cbd.make_layout((1, CANDIDATE_CAPACITY)))[0, pos]
                _copy_pa_row(packed_ub, block_idx, self.key_storage, address)
        else:
            for pair in range(CANDIDATE_BLOCKS_PER_HALF // 2):
                first = cbd.from_tensor(
                    self.physical_blocks, cbd.dtypes.int64, cbd.make_layout((1, CANDIDATE_CAPACITY))
                )[0, first_candidate + pair * 2]
                second = cbd.from_tensor(
                    self.physical_blocks, cbd.dtypes.int64, cbd.make_layout((1, CANDIDATE_CAPACITY))
                )[0, first_candidate + pair * 2 + 1]
                _copy_pa_pair(packed_ub, pair, self.key_storage, first, second)
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        _publish_packed_k(packed_ub, staging_key, staging_scale, staging_row)
        if slot == 0:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)

    @cbd.jit
    def gather(self, source, task, staging):
        key, candidate_block_indices, candidate_block_length, block_table = source
        task_query_row, batch_idx, candidate_tile = task
        staging_key, staging_scale, task_idx, has_block_table = staging
        # Ping-pong across consecutive half tiles on the same AIV.
        for half in cbd.range_constexpr(HALVES_PER_TILE):
            self._gather_half(
                _QsliVector0GatherHalfSource(half=half, key=key, candidate_block_indices=candidate_block_indices,
                                             candidate_block_length=candidate_block_length, block_table=block_table),
                GatherTask(
                    task_query_row=task_query_row, batch_idx=batch_idx, candidate_tile=candidate_tile),
                _QsliVector0GatherHalfStaging(staging_key=staging_key, staging_scale=staging_scale,
                                              task_idx=task_idx, has_block_table=has_block_table,
                                              packed_ub=self.packed_buffers[half], slot=half),)
        cbd.vec_sync_intra_arrive(cbd.PIPE.MTE3, VECTOR0_READY_ID + candidate_tile % STAGING_DEPTH)

    @cbd.jit
    def begin_buffers(self):
        # 两槽 UB 由 MTE2/MTE3 交接，四槽 GM staging 要等 Cube 消费后才能覆盖。
        for slot in cbd.range_constexpr(2):
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2 + slot)

    @cbd.jit
    def drain_buffers(self):
        for slot in cbd.range_constexpr(2):
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2 + slot)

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


class QsliTndGather(QsliVector0):
    """Gather contiguous TND blocks, including a partial final block."""

    def _allocate_buffers(self):
        # 每个 AIV 每槽接收 32 个候选块：32 * 544 = 17408 字节。
        # MTE2/MTE3 通过事件 2 + half 交接固定地址。每次 gather 均按 half 选槽。
        self.packed_buffers = [
            cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint8,
                       cbd.make_layout((CANDIDATE_BLOCKS_PER_HALF, PACKED_BLOCK_BYTES)))
            for _ in range(V0_BUFFER_COUNT)
        ]
        self.pair_swaps = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.uint32, cbd.make_layout((1, CANDIDATE_CAPACITY)))

    @cbd.jit
    def reset_pair_swaps(self):
        with cbd.vf(mode="simd"):
            mask = reg.full_mask()
            zero = reg.vdups(0, cbd.dtypes.uint32, mask=mask)
            for chunk in cbd.range(CANDIDATE_CAPACITY // 64, unroll=1):
                reg.vstore(self.pair_swaps, chunk * 64, zero, mask)

    @cbd.jit
    def _copy_block(self, packed_ub, block_idx, key, key_scale, source_row, count):
        key_source = key[source_row : source_row + count, None]
        scale_source = key_scale[source_row : source_row + count, None]
        key_target = cbd.tile_slice(packed_ub, (1, 512), (block_idx, 0)).view(8, 64)
        scale_target = packed_ub[block_idx : block_idx + 1, 512:PACKED_BLOCK_BYTES].view(8, 4)
        if count == 8:
            if key.stride[0] == PACKED_D and key_scale.stride[0] == 4:
                key_flat = key.view(key.shape[0] * PACKED_D)
                scale_flat = key_scale.view(key_scale.shape[0] * 4)
                cbd.mem_copy(key_target.view(1, 512),
                             key_flat[source_row * PACKED_D : (source_row + 8) * PACKED_D,].view(1, 512))
                cbd.mem_copy(scale_target.view(1, 32),
                             scale_flat[source_row * 4 : (source_row + 8) * 4,].view(1, 32))
            else:
                cbd.mem_copy(key_target, key_source)
                cbd.mem_copy(scale_target, scale_source)
        else:
            # A6's ordinary DMA can move the aligned 64-byte key rows.
            # Masking handles the padded positions, so duplicate the last key
            # row and use finite E8M0 bits for the scale padding.
            cbd.mem_copy(key_target[0:count, None], key_source)
            for row in cbd.range_constexpr(count, CANDIDATE_BLOCK_SIZE):
                cbd.mem_copy(key_target[row : row + 1, None], key_source[count - 1 : count, None])

            scale_offset = source_row * SCALE_BYTES_PER_TOKEN
            scale_count = count * SCALE_BYTES_PER_TOKEN
            scale_flat = key_scale.view(key_scale.shape[0] * SCALE_BYTES_PER_TOKEN)
            scale_tail = scale_flat[scale_offset : scale_offset + scale_count].view(1, scale_count)
            cbd.mem_copy(scale_target.view(1, SCALE_BLOCK_BYTES),
                         scale_tail.pad((0, SCALE_BLOCK_BYTES - scale_count), value=127))

    @cbd.jit
    def _gather_half_tnd(self, source, task, staging):
        key, key_scale, candidates, candidate_length, base, length = source
        half, query_row, tile = task
        staging_key, staging_scale, worker, packed_ub, slot = staging
        staging_row = (
            cbd.dtypes.int64(worker) * STAGING_DEPTH + cbd.dtypes.int64(tile) % STAGING_DEPTH
        ) * TILE_N + cbd.dtypes.int64(half) * (TILE_N // 2)
        first_candidate = (
            cbd.dtypes.int64(tile) * CANDIDATE_BLOCKS_PER_TILE
            + cbd.dtypes.int64(half) * CANDIDATE_BLOCKS_PER_HALF)
        if slot == 0:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)
        for block_idx in range(CANDIDATE_BLOCKS_PER_HALF):
            pos = first_candidate + block_idx
            safe_pos = cbd.dtypes.int64(
                (
                    pos
                    if pos < cbd.dtypes.int64(candidate_length)
                    else cbd.dtypes.int64(candidate_length) - 1))
            block = cbd.dtypes.int64(candidates[query_row, 0, safe_pos])
            start = block * CANDIDATE_BLOCK_SIZE
            count = min(cbd.dtypes.int64(8), length - start)
            if count == 8:
                self._copy_block(packed_ub, block_idx, key, key_scale, base + start, 8)
            else:
                # Padding attributes are static; only the matching branch runs.
                for tail in cbd.range_constexpr(1, 8):
                    if count == tail:
                        self._copy_block(packed_ub, block_idx, key, key_scale, base + start, tail)
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        _publish_packed_k(packed_ub, staging_key, staging_scale, staging_row)
        if slot == 0:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)

    @cbd.jit
    def gather(self, source, task, staging):
        key, key_scale, candidate_block_indices, candidate_block_length, cu_k, fixed_k = source
        task_query_row, batch_idx, candidate_tile = task
        staging_key, staging_scale, task_idx = staging
        base = cbd.dtypes.int64(batch_idx * fixed_k)
        length = cbd.dtypes.int64(fixed_k)
        if cu_k.shape[0] > 0:
            base = cbd.dtypes.int64(cu_k[batch_idx])
            length = cbd.dtypes.int64(cu_k[batch_idx + 1]) - base
        # Ping-pong across consecutive half tiles on the same AIV.
        for half in cbd.range_constexpr(HALVES_PER_TILE):
            self._gather_half_tnd(
                _QsliTndGatherGatherHalfTndSource(key=key, key_scale=key_scale, candidates=candidate_block_indices,
                                                  candidate_length=candidate_block_length, base=base, length=length),
                _TndHalfTask(
                    half=half, query_row=task_query_row, tile=candidate_tile),
                _QsliTndGatherGatherHalfTndStaging(staging_key=staging_key, staging_scale=staging_scale,
                                                   worker=task_idx, packed_ub=self.packed_buffers[half],
                                                   slot=half),)
        cbd.vec_sync_intra_arrive(cbd.PIPE.MTE3, VECTOR0_READY_ID + candidate_tile % STAGING_DEPTH)
