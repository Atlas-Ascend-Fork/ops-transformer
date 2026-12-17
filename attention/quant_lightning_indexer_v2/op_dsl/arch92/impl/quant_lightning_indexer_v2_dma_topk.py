# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""Page sampling and DMA selection for long rows."""

from __future__ import annotations

import cannbotdsl as cbd

from .quant_lightning_indexer_v2_common import (DMA_TOPK_SELECT_PAGE_BITS, DMA_TOPK_SELECT_PAGE_SIZE,
                                                DMA_TOPK_SELECT_TOPK, _UbPool, _decode_bf16_sort_key, _ub_buffer,
                                                _ub_ring_buffer)
from .quant_lightning_indexer_v2_topk import _begin_compaction, _store_compacted


DMA_TOPK_SELECT_POOL_CAPACITY = 18432
DMA_TOPK_SELECT_COMPACT_LIMIT = 2048
DMA_TOPK_SELECT_GROUP_SIZE = 16384
POOL_ALIGNMENT_ELEMENTS = 128


class DmaTopKSelector:
    """Filter to one global candidate pool; exact selection is delegated."""

    def __init__(self, original, prefetch=False):
        self.prefetch = bool(prefetch)
        pool = _UbPool()
        self.values = _ub_buffer(pool, (DMA_TOPK_SELECT_POOL_CAPACITY,), cbd.dtypes.uint16)
        self.global_indices = _ub_buffer(pool, (DMA_TOPK_SELECT_POOL_CAPACITY,), cbd.dtypes.int32)
        self.page_map = _ub_buffer(pool, (1024,), cbd.dtypes.int32)
        self.filter_counts = _ub_buffer(pool, (32,), cbd.dtypes.uint32)
        self.original = original
        self.positions = _ub_buffer(pool, (DMA_TOPK_SELECT_POOL_CAPACITY,), cbd.dtypes.uint16)
        self.selected_values = _ub_buffer(pool, (DMA_TOPK_SELECT_TOPK,), cbd.dtypes.uint16)
        self.selected_global_indices = _ub_buffer(pool, (DMA_TOPK_SELECT_TOPK,), cbd.dtypes.int32)
        self.threshold = _ub_buffer(pool, (16,), cbd.dtypes.uint16)
        self.output_indices = _ub_ring_buffer(pool, (1, DMA_TOPK_SELECT_TOPK), cbd.dtypes.int32)
        depth = 2 if self.prefetch else 1
        input_base = (max((end for _, end in pool.regions)) + 127) // 128 * 128
        self.input_slots = _ub_ring_buffer(pool, (1, DMA_TOPK_SELECT_GROUP_SIZE), cbd.dtypes.uint16, depth=depth,
                                           addr=input_base)
        self.output_bits = original.output_value_bits_stage
        self.ub_end = max(end for _, end in pool.regions)
        assert self.ub_end <= 225280, self.ub_end

    # 在当前 VF 内过滤一组输入并压缩相对位置；调用方保留分组和同步边界。
    @cbd.jit
    def _filter_group_vf(self, source, start, count, threshold, position_base):
        cursor = _begin_compaction(self.positions)
        for chunk in cbd.range((count + 127) // 128, unroll=1):
            mask = cbd.reg.update_mask(count - chunk * 128, elem_bits=16)[0]
            keep = cbd.reg.vgt(cbd.reg.vload(source, start + chunk * 128), threshold, mask=mask)
            positions = cbd.reg.varange(chunk * 128, cbd.dtypes.uint16)
            _store_compacted(self.positions, position_base, positions, cursor, mask=keep)
        cbd.reg.vsqueeze_and_storeunalign_finalize(self.positions, position_base, cursor)

    # 将筛选命中值及其原始位置追加到候选池。
    @cbd.jit
    def _append(self, source, start, global_base, selected_count, target, position_base=0):
        with cbd.vf(mode="simd"):
            full16 = cbd.reg.update_mask(128, elem_bits=16)[0]
            zero = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            for chunk in cbd.range((selected_count + 127) // 128, unroll=1):
                mask = cbd.reg.update_mask(selected_count - chunk * 128, elem_bits=16)[0]
                positions = cbd.reg.vload(self.positions, position_base + chunk * 128)
                values = cbd.reg.vgather(source, cbd.reg.vadds(positions, start, mask=mask), mask=mask)
                cbd.reg.vstore(self.values, target + chunk * 128, cbd.reg.vselect(values, zero, cond_mask=mask), full16)
            full32 = cbd.reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range((selected_count + 127) // 128 * 2, unroll=1):
                mask = cbd.reg.update_mask(selected_count - chunk * 64, elem_bits=32)[0]
                positions = cbd.reg.vunpack(cbd.reg.vload(self.positions, position_base + chunk * 64),
                                            cbd.dtypes.uint32, part="lower")
                indices = cbd.reg.vadds(cbd.reg.vreinterpret(positions, cbd.dtypes.int32), global_base, mask=mask)
                cbd.reg.vstore(
                    self.global_indices,
                    target + chunk * 64,
                    cbd.reg.vselect(indices, cbd.reg.vdups(-1, cbd.dtypes.int32, mask=full32), cond_mask=mask),
                    full32,
                )
            cbd.reg.vmem_bar("vst_vld")

    # 将逻辑页号映射到伪随机访问的物理页号。
    @cbd.jit
    def _physical_page_offset(self, logical_page, length, seed0, seed1):
        """TopKSelect's page permutation; seed is derived from this query's input."""
        num_pages = (
            length + DMA_TOPK_SELECT_PAGE_SIZE - 1
        ) // DMA_TOPK_SELECT_PAGE_SIZE
        start = logical_page * DMA_TOPK_SELECT_PAGE_SIZE
        if num_pages > 2:
            if logical_page == 1:
                start = (length - DMA_TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128
            elif logical_page == num_pages - 1:
                start = (num_pages - 2) * DMA_TOPK_SELECT_PAGE_SIZE
            else:
                size = cbd.dtypes.uint32(num_pages - 2)
                value = cbd.dtypes.uint32(logical_page)
                if logical_page >= 2:
                    value = cbd.dtypes.uint32(logical_page - 1)
                if num_pages > 256:
                    value = (value + seed0) % size
                else:
                    value = (value * cbd.dtypes.uint32(65537) + seed0) % size
                if value <= seed1:
                    value = seed1 - value
                else:
                    value = size + seed1 - value
                page = cbd.dtypes.uint32(0)
                if num_pages > 256:
                    page = (value + seed1) % size
                else:
                    page = (value * cbd.dtypes.uint32(65521) + seed1) % size
                start = cbd.dtypes.int64(page) * DMA_TOPK_SELECT_PAGE_SIZE
        return start

    # 在 VF 内计算页号映射所需的取模。
    @cbd.jit
    def _mod_pages_vf(self, value, size, mask):
        denominator = cbd.reg.vdups(size, cbd.dtypes.uint32, mask=mask)
        value_f = cbd.reg.vcast(cbd.reg.vreinterpret(value, cbd.dtypes.int32), cbd.dtypes.float32, mask=mask)
        denominator_f = cbd.reg.vcast(cbd.reg.vreinterpret(denominator, cbd.dtypes.int32), cbd.dtypes.float32,
                                      mask=mask)
        quotient_i = cbd.reg.vcast(cbd.reg.vdiv(value_f, denominator_f, mask=mask, precision_mode=True),
                                   cbd.dtypes.int32, mask=mask, rounding="rz")
        quotient = cbd.reg.vreinterpret(quotient_i, cbd.dtypes.uint32)
        product = cbd.reg.vmul(quotient, denominator, mask=mask)
        remainder = cbd.reg.vsub(value, product, mask=mask)
        remainder = cbd.reg.vselect(cbd.reg.vadd(remainder, denominator, mask=mask), remainder,
                                    cond_mask=cbd.reg.vgt(product, value, mask=mask))
        remainder = cbd.reg.vselect(cbd.reg.vsub(remainder, denominator, mask=mask), remainder,
                                    cond_mask=cbd.reg.vge(remainder, denominator, mask=mask))
        return remainder

    @cbd.jit
    def _page_offsets_vf(self, logical, length, num_pages, seed0, seed1, mask):
        offsets = cbd.reg.vmuls(logical, DMA_TOPK_SELECT_PAGE_SIZE, mask=mask)
        if num_pages > 2:
            value = cbd.reg.vselect(logical, cbd.reg.vadds(logical, 4294967295, mask=mask),
                                    cond_mask=cbd.reg.veqs(logical, 0, mask=mask))
            if num_pages > 256:
                value = cbd.reg.vadds(value, seed0, mask=mask)
            else:
                value = cbd.reg.vadds(cbd.reg.vmuls(value, 65537, mask=mask), seed0, mask=mask)
            value = self._mod_pages_vf(value, cbd.dtypes.uint32(num_pages - 2), mask)
            pivot = cbd.reg.vdups(seed1, cbd.dtypes.uint32, mask=mask)
            reflected = cbd.reg.vsub(pivot, value, mask=mask)
            value = cbd.reg.vselect(reflected, cbd.reg.vadds(reflected, cbd.dtypes.uint32(num_pages - 2), mask=mask),
                                    cond_mask=cbd.reg.vge(pivot, value, mask=mask))
            if num_pages > 256:
                value = cbd.reg.vadds(value, seed1, mask=mask)
            else:
                value = cbd.reg.vadds(cbd.reg.vmuls(value, 65521, mask=mask), seed1, mask=mask)
            value = self._mod_pages_vf(value, cbd.dtypes.uint32(num_pages - 2), mask)
            offsets = cbd.reg.vmuls(value, DMA_TOPK_SELECT_PAGE_SIZE, mask=mask)
            offsets = cbd.reg.vselect(
                cbd.reg.vdups(
                    cbd.dtypes.uint32(
                        (length - DMA_TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128
                    ),
                    cbd.dtypes.uint32,
                    mask=mask,
                ),
                offsets,
                cond_mask=cbd.reg.veqs(logical, 1, mask=mask),
            )
            offsets = cbd.reg.vselect(
                cbd.reg.vdups(cbd.dtypes.uint32((num_pages - 2) * DMA_TOPK_SELECT_PAGE_SIZE), cbd.dtypes.uint32,
                              mask=mask),
                offsets,
                cond_mask=cbd.reg.veqs(logical, cbd.dtypes.uint32(num_pages - 1), mask=mask),
            )
        return offsets

    @cbd.jit
    def _init_page_map(self, length, seed0, seed1):
        num_pages = (
            length + DMA_TOPK_SELECT_PAGE_SIZE - 1
        ) // DMA_TOPK_SELECT_PAGE_SIZE
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((min(num_pages, 1024) + 63) // 64, unroll=1):
                mask = cbd.reg.update_mask(min(num_pages, 1024) - chunk * 64, elem_bits=32)[
                    0
                ]
                logical = cbd.reg.varange(chunk * 64, cbd.dtypes.uint32)
                offsets = self._page_offsets_vf(logical, length, num_pages, seed0, seed1, mask)
                cbd.reg.vstore(self.page_map, chunk * 64, cbd.reg.vreinterpret(offsets, cbd.dtypes.int32), mask)
            cbd.reg.vmem_bar("vst_vld")

    @cbd.jit
    def _load_pages(self, gm_keys, row, logical_begin, page_limit, length, seed0, seed1):
        """Pack up to four physical pages into one double-buffered scan block."""
        slot = self.input_slots.next_write()
        num_pages = (
            length + DMA_TOPK_SELECT_PAGE_SIZE - 1
        ) // DMA_TOPK_SELECT_PAGE_SIZE
        for page in cbd.range(page_limit, unroll=1):
            logical_page = logical_begin + page
            if logical_page < num_pages:
                offset = cbd.dtypes.int64(0)
                if logical_page < 1024:
                    offset = cbd.dtypes.int64(self.page_map[logical_page])
                else:
                    offset = self._physical_page_offset(logical_page, length, seed0, seed1)
                count = cbd.dtypes.int64(DMA_TOPK_SELECT_PAGE_SIZE)
                if logical_page == 1:
                    count = (
                        length - (length - DMA_TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128
                    )
                elif logical_page == num_pages - 1:
                    count = (length - DMA_TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128 - (
                        num_pages - 2
                    ) * DMA_TOPK_SELECT_PAGE_SIZE
                if count == DMA_TOPK_SELECT_PAGE_SIZE:
                    cbd.mem_copy(
                        cbd.tile_slice(slot, (1, DMA_TOPK_SELECT_PAGE_SIZE), (0, page)),
                        cbd.tile_slice(gm_keys[row : row + 1, offset:], (1, DMA_TOPK_SELECT_PAGE_SIZE), (0, 0)),
                    )
                else:
                    cbd.mem_copy(
                        slot[
                            0:1,
                            page * DMA_TOPK_SELECT_PAGE_SIZE : page
                            * DMA_TOPK_SELECT_PAGE_SIZE
                            + count,
                        ],
                        gm_keys[row : row + 1, offset : offset + count],
                    )

    @cbd.jit
    def _seed(self, source, start, count, global_base, target):
        with cbd.vf(mode="simd"):
            mask16 = cbd.reg.update_mask(128, elem_bits=16)[0]
            for chunk in cbd.range((count + 127) // 128, unroll=1):
                mask16 = cbd.reg.update_mask(count - chunk * 128, elem_bits=16)[0]
                cbd.reg.vstore(self.values, target + chunk * 128, cbd.reg.vload(source, start + chunk * 128), mask16)
            mask32 = cbd.reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range((count + 63) // 64, unroll=1):
                mask32 = cbd.reg.update_mask(count - chunk * 64, elem_bits=32)[0]
                cbd.reg.vstore(self.global_indices, target + chunk * 64,
                               cbd.reg.varange(global_base + chunk * 64, cbd.dtypes.int32), mask32)
            cbd.reg.vmem_bar("vst_vld")

    @cbd.jit
    def _compact_pool(self, count):
        with cbd.vf(mode="simd"):
            self.original.find_indices_vf(self.values, count, self.positions, self.threshold)
            cbd.reg.vmem_bar("vst_vld")
            mask16 = cbd.reg.update_mask(128, elem_bits=16)[0]
            for chunk in cbd.range(DMA_TOPK_SELECT_TOPK // 128, unroll=1):
                positions = cbd.reg.vload(self.positions, chunk * 128)
                cbd.reg.vstore(self.selected_values, chunk * 128, cbd.reg.vgather(self.values, positions, mask=mask16),
                               mask16)
            mask32 = cbd.reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range(DMA_TOPK_SELECT_TOPK // 64, unroll=1):
                positions = cbd.reg.vunpack(cbd.reg.vload(self.positions, chunk * 64), cbd.dtypes.uint32, part="lower")
                cbd.reg.vstore(self.selected_global_indices, chunk * 64,
                               cbd.reg.vgather(self.global_indices, positions, mask=mask32), mask32)
            cbd.reg.vmem_bar("vst_vld")
            for chunk in cbd.range(DMA_TOPK_SELECT_TOPK // 128, unroll=1):
                cbd.reg.vstore(self.values, chunk * 128, cbd.reg.vload(self.selected_values, chunk * 128), mask16)
            for chunk in cbd.range(DMA_TOPK_SELECT_TOPK // 64, unroll=1):
                cbd.reg.vstore(self.global_indices, chunk * 64, cbd.reg.vload(self.selected_global_indices, chunk * 64),
                               mask32)
            cbd.reg.vmem_bar("vst_vld")

    @cbd.jit
    def _write_topk_result(self, count, gm_indices, index_base, gm_bits, need_values, length, seed0, seed1):
        out = self.output_indices.next_write()
        with cbd.vf(mode="simd"):
            self.original.find_indices_vf(self.values, count, self.positions)
            cbd.reg.vmem_bar("vst_vld")
            mask32 = cbd.reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range(DMA_TOPK_SELECT_TOPK // 64, unroll=1):
                positions = cbd.reg.vunpack(cbd.reg.vload(self.positions, chunk * 64), cbd.dtypes.uint32, part="lower")
                virtual = cbd.reg.vgather(self.global_indices, positions, mask=mask32)
                page = cbd.reg.vshr(cbd.reg.vreinterpret(virtual, cbd.dtypes.uint32), DMA_TOPK_SELECT_PAGE_BITS,
                                    mask=mask32)
                within = cbd.reg.vbitwise_and(
                    virtual,
                    cbd.reg.vdups(DMA_TOPK_SELECT_PAGE_SIZE - 1, cbd.dtypes.int32, mask=mask32),
                    mask=mask32,
                )
                num_pages = (
                    length + DMA_TOPK_SELECT_PAGE_SIZE - 1
                ) // DMA_TOPK_SELECT_PAGE_SIZE
                page_offset = cbd.reg.vdups(0, cbd.dtypes.int32, mask=mask32)
                if num_pages <= 1024:
                    page_offset = cbd.reg.vgather(self.page_map, page, mask=mask32)
                else:
                    page_offset = cbd.reg.vreinterpret(
                        self._page_offsets_vf(page, length, num_pages, seed0, seed1, mask32),
                        cbd.dtypes.int32,
                    )
                physical = cbd.reg.vadd(page_offset, within, mask=mask32)
                cbd.reg.vstore(out, chunk * 64, cbd.reg.vadds(physical, index_base, mask=mask32), mask32)
            cbd.reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_indices, self.output_indices.next_read())
        if need_values != 0:
            out = self.output_bits.next_write()
            with cbd.vf(mode="simd"):
                mask = cbd.reg.update_mask(128, elem_bits=16)[0]
                for chunk in cbd.range(DMA_TOPK_SELECT_TOPK // 128, unroll=1):
                    positions = cbd.reg.vload(self.positions, chunk * 128)
                    keys = cbd.reg.vgather(self.values, positions, mask=mask)
                    bits = _decode_bf16_sort_key(keys, mask)
                    cbd.reg.vstore(out, chunk * 128, bits, mask)
                cbd.reg.vmem_bar("vst_vld")
            cbd.mem_copy(gm_bits, self.output_bits.next_read())

    # 在同一个 VF 内完成一批四组阈值过滤。
    @cbd.jit
    def _filter_batch(self, source, start, count):
        with cbd.vf(mode="simd"):
            full = cbd.reg.update_mask(128, elem_bits=16)[0]
            threshold = cbd.reg.vdup(cbd.reg.vload(self.threshold, 0), mask=full)
            for group in cbd.range(
                (count + DMA_TOPK_SELECT_GROUP_SIZE - 1) // DMA_TOPK_SELECT_GROUP_SIZE,
                unroll=1,
            ):
                group_count = count - group * DMA_TOPK_SELECT_GROUP_SIZE
                if group_count > DMA_TOPK_SELECT_GROUP_SIZE:
                    group_count = cbd.dtypes.int64(DMA_TOPK_SELECT_GROUP_SIZE)
                self._filter_group_vf(source, start + group * DMA_TOPK_SELECT_GROUP_SIZE, group_count, threshold,
                                      group * DMA_TOPK_SELECT_GROUP_SIZE)
            cbd.reg.vmem_bar("vst_vld")

    @cbd.jit
    def _build_candidate_pool(self, gm_keys, length, row):
        num_pages = (
            length + DMA_TOPK_SELECT_PAGE_SIZE - 1
        ) // DMA_TOPK_SELECT_PAGE_SIZE
        low = cbd.dtypes.uint32(gm_keys[row, 0])
        high = cbd.dtypes.uint32(gm_keys[row, 1])
        seed0 = (low ^ cbd.dtypes.uint32(length)) % cbd.dtypes.uint32(65536)
        seed1 = (
            (high ^ cbd.dtypes.uint32(length) // cbd.dtypes.uint32(65536))
            % cbd.dtypes.uint32(65536)
            % cbd.dtypes.uint32(max(num_pages - 2, 1))
        )
        self._init_page_map(length, seed0, seed1)
        self._load_pages(gm_keys, row, 0, 2, length, seed0, seed1)
        source = self.input_slots.next_read()
        count1 = length - (length - DMA_TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128
        self._seed(source, 0, DMA_TOPK_SELECT_PAGE_SIZE, 0, 0)
        self._seed(source, DMA_TOPK_SELECT_PAGE_SIZE, count1, DMA_TOPK_SELECT_PAGE_SIZE, DMA_TOPK_SELECT_PAGE_SIZE)
        self._compact_pool(DMA_TOPK_SELECT_PAGE_SIZE + count1)
        pool_used_elements = cbd.dtypes.int64(DMA_TOPK_SELECT_TOPK)
        stable_pages = num_pages - 2
        batches = (stable_pages + 3) // 4
        self._load_pages(gm_keys, row, 2, 4, length, seed0, seed1)
        for block in cbd.range(batches, unroll=1):
            logical_begin = 2 + block * 4
            source = self.input_slots.next_read()
            if logical_begin + 4 < num_pages:
                self._load_pages(gm_keys, row, logical_begin + 4, 4, length, seed0, seed1)
            pages = num_pages - logical_begin
            if pages > 4:
                pages = cbd.dtypes.int64(4)
            count = pages * DMA_TOPK_SELECT_PAGE_SIZE
            if logical_begin + pages == num_pages:
                tail = (length - DMA_TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128 - (
                    num_pages - 2
                ) * DMA_TOPK_SELECT_PAGE_SIZE
                count = (pages - 1) * DMA_TOPK_SELECT_PAGE_SIZE + tail
            self._filter_batch(source, 0, count)
            selected_count = cbd.dtypes.int64(cbd.get_squeeze_status()) // 2
            self._append(source, 0, logical_begin * DMA_TOPK_SELECT_PAGE_SIZE, selected_count, pool_used_elements, 0)
            pool_used_elements += (
                (selected_count + POOL_ALIGNMENT_ELEMENTS - 1)
                // POOL_ALIGNMENT_ELEMENTS
                * POOL_ALIGNMENT_ELEMENTS
            )
            if (
                pool_used_elements > DMA_TOPK_SELECT_COMPACT_LIMIT
                and block + 1 < batches
            ):
                self._compact_pool(pool_used_elements)
                pool_used_elements = cbd.dtypes.int64(DMA_TOPK_SELECT_TOPK)
        return pool_used_elements, seed0, seed1

    @cbd.jit
    def select_topk_from_gm(self, gm_keys, workspace_row, length, gm_indices, gm_bits, index_base, need_values):
        candidate_count, seed0, seed1 = self._build_candidate_pool(gm_keys, length, workspace_row)
        self._write_topk_result(candidate_count, gm_indices, index_base, gm_bits, need_values, length, seed0, seed1)
