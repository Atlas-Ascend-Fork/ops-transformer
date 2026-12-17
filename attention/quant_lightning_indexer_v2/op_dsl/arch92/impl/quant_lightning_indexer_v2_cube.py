# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""Owner Q/K transfers, paired matrix products and FIXPIPE writes."""

from __future__ import annotations

import cannbotdsl as cbd

from .quant_lightning_indexer_v2_common import (KEY_SCALE_STORAGE_ROW_ELEMENTS, KEY_STORAGE_ROW_ELEMENTS, LOGICAL_D, N1,
                                                OWNER_KEY_L1_DEPTH, OWNER_PAIR_COUNT, OWNER_PAIR_ROWS,
                                                OWNER_SCORE_COLUMNS, PACKED_D, QUERY_TILE_ROWS, TILE_N)


class OwnerCube512:
    """Stage up to six query rows and one 512-token key tile for paired M64 products."""

    def __init__(self, key_copy_rows, pa_block_size, n1, tnd_layout, k_capacity):
        self.n1 = n1
        self.tile_m = N1 * QUERY_TILE_ROWS
        self.k_capacity = k_capacity
        self.key_tile_columns = OWNER_SCORE_COLUMNS
        self.copy_rows = min(self.key_tile_columns, key_copy_rows)
        self.pa_block_size = pa_block_size
        self.tnd_layout = tnd_layout
        self._allocate_buffers()

    def _allocate_buffers(self):
        self.q_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((self.tile_m, LOGICAL_D)),
                                   depth=1, data_format="nz")
        self.k_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.fp4x2_e2m1,
                                   cbd.make_layout((OWNER_SCORE_COLUMNS, LOGICAL_D)), depth=OWNER_KEY_L1_DEPTH,
                                   data_format="nz")
        self.q_scale_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.float8_e8m0, cbd.make_layout((4, self.tile_m)),
                                         depth=1, data_format="nz")
        self.k_scale_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.float8_e8m0,
                                         cbd.make_layout((4, OWNER_SCORE_COLUMNS)), depth=OWNER_KEY_L1_DEPTH,
                                         data_format="nz")
        self.l0b = cbd.make_ring_buffer(
            [
                cbd.from_tensor(cbd.L0B.view(65536), dtype=cbd.dtypes.fp4x2_e2m1,
                                layout=cbd.make_layout((OWNER_SCORE_COLUMNS, LOGICAL_D)), offset=i * 32768,
                                data_format="nz")
                for i in range(2)
            ]
        )
        self.l0c_root = cbd.L0C.view(262144)
        self.micro_l0c = cbd.make_ring_buffer(
            [
                cbd.from_tensor(self.l0c_root, dtype=cbd.dtypes.float32,
                                layout=cbd.make_layout((OWNER_PAIR_ROWS, OWNER_SCORE_COLUMNS)), offset=0,
                                data_format="nz"),
                cbd.from_tensor(self.l0c_root, dtype=cbd.dtypes.float32,
                                layout=cbd.make_layout((OWNER_PAIR_ROWS, OWNER_SCORE_COLUMNS)), offset=131072,
                                data_format="nz"),
            ]
        )
        self.scale_a = None
        self.scale_b = None
        self.micro_queries = tuple(
            cbd.RingBuffer(cbd.MemLoc.L0A, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((OWNER_PAIR_ROWS, LOGICAL_D)),
                           depth=1)
            for _ in range(OWNER_PAIR_COUNT)
        )

    @cbd.jit
    def _load_query_l1(self, query, query_scale, query_token_start, span):
        q_dst = cbd.from_tensor(self.q_l1.next_write(), dtype=cbd.dtypes.uint8,
                                layout=cbd.make_layout((self.tile_m, PACKED_D)), data_format="nz")
        scale_dst = self.q_scale_l1.next_write().permute(1, 0)
        source = cbd.dtypes.int64(query_token_start) * self.n1
        if self.n1 == N1:
            count = cbd.dtypes.int64(span) * N1
            cbd.mem_copy(q_dst, query[source : source + count, None])
            cbd.mem_copy(scale_dst[:count, None], query_scale[source : source + count, None],
                         options=self.scale_a)
        else:
            # Pack only valid heads into the front of each M64 pair. Vector skips the suffix.
            for pair in cbd.range_constexpr(OWNER_PAIR_COUNT):
                if span > 2 * pair:
                    start = source + 2 * pair * self.n1
                    rows = min(cbd.dtypes.int64(2), cbd.dtypes.int64(span) - 2 * pair) * self.n1
                    pair_dst = cbd.tile_slice(q_dst, (OWNER_PAIR_ROWS, PACKED_D), (pair, 0))
                    pair_scale = cbd.tile_slice(scale_dst, (OWNER_PAIR_ROWS, 4), (pair, 0))
                    cbd.mem_copy(pair_dst, query[start : start + rows, None])
                    cbd.mem_copy(pair_scale[:rows, None], query_scale[start : start + rows, None],
                                 options=self.scale_a)
        return self.q_l1.next_read(), self.q_scale_l1.next_read().permute(1, 0)

    @cbd.jit
    def prefetch_key(self, key, key_scale, block_table, batch_idx, actual_s2, key_stride0, key_dequant_scale_stride0,
                     has_block_table, token_tile):
        key_write = self.k_l1.next_write()
        scale_write = self.k_scale_l1.next_write()
        key_dst = cbd.from_tensor(key_write, dtype=cbd.dtypes.uint8,
                                  layout=cbd.make_layout((self.key_tile_columns, PACKED_D)), data_format="nz")
        if cbd.const_expr(self.tnd_layout):
            base = cbd.dtypes.int64(batch_idx) * self.k_capacity
            if has_block_table:
                base = cbd.dtypes.int64(block_table[batch_idx])
            logical_row = token_tile * TILE_N
            count = min(cbd.dtypes.int64(self.key_tile_columns), cbd.dtypes.int64(actual_s2) - logical_row)
            source_row = base + logical_row
            # Tile windows pin the full NZ frame while the dynamic source slice
            # keeps the copy height clamped to the available key rows.
            cbd.mem_copy(key_dst, key[source_row : source_row + count, None])
            cbd.mem_copy(
                cbd.tile_slice(scale_write, (4, self.key_tile_columns), (0, 0)),
                key_scale[source_row : source_row + count, None, None]
                .flatten(1, 2)
                .permute(1, 0),
                options=self.scale_b,
            )
        else:
            for piece in range(self.key_tile_columns // self.copy_rows):
                logical_row = token_tile * TILE_N + piece * self.copy_rows
                safe_row = logical_row
                if logical_row >= cbd.dtypes.int64(actual_s2):
                    safe_row = 0
                logical_page = safe_row // self.pa_block_size
                page_offset = safe_row % self.pa_block_size
                physical_page = logical_page
                if has_block_table:
                    physical_page = cbd.dtypes.int64(block_table[batch_idx, logical_page])
                # MXFP4 pages may start on a half-row boundary. Keep both byte strides exact.
                addr = physical_page * key_stride0 + page_offset * KEY_STORAGE_ROW_ELEMENTS
                scale_addr = physical_page * key_dequant_scale_stride0 + page_offset * KEY_SCALE_STORAGE_ROW_ELEMENTS
                cbd.mem_copy(cbd.tile_slice(key_dst, (self.copy_rows, PACKED_D), (piece, 0)),
                             key[addr : addr + self.copy_rows * PACKED_D].view(self.copy_rows, PACKED_D),
                             options=cbd.copy_options(l2_cache_ctl=0))
                cbd.mem_copy(
                    cbd.tile_slice(scale_write, (4, self.copy_rows), (0, piece)),
                    key_scale[scale_addr : scale_addr + self.copy_rows * 4].view(self.copy_rows, 4).permute(1, 0),
                    options=cbd.copy_options(self.scale_b, l2_cache_ctl=0),
                )

    # 每两行 Q 常驻一块 L0A，最多三块共用当前 L0B 中的 K。
    @cbd.jit
    def load_micro_query(self, query, query_scale, query_token_start, span):
        query_read, scale_read = self._load_query_l1(query, query_scale, query_token_start, span)
        for pair in cbd.range_constexpr(len(self.micro_queries)):
            if span > 2 * pair:
                cbd.mem_copy(
                    self.micro_queries[pair].next_write(),
                    cbd.tile_slice(query_read, (OWNER_PAIR_ROWS, LOGICAL_D), (pair, 0)),
                    options=cbd.copy_options(mx_scale=cbd.tile_slice(scale_read, (OWNER_PAIR_ROWS, 4), (pair, 0))),
                )

    @cbd.jit
    def load_key_l0b(self):
        """All query pairs reuse this K tile and its scale."""
        cbd.mem_copy(self.l0b.next_write(), self.k_l1.next_read(),
                     options=cbd.copy_options(mx_scale=self.k_scale_l1.next_read()))
        return self.l0b.next_read()

    @cbd.jit
    def compute_pair_qk(self, pair: cbd.Constexpr, key_read, qk_slot):
        cbd.matmul(
            cbd.from_tensor(self.micro_l0c.next_write(),
                            layout=cbd.make_layout((OWNER_PAIR_ROWS, OWNER_SCORE_COLUMNS))),
            self.micro_queries[pair].next_read(),
            key_read,
            init=True,
            mx_mode=True,
            unit_flag=0,
        )
        fixpipe_options = cbd.copy_options(unit_flag=0)
        cbd.mem_copy(
            qk_slot,
            cbd.from_tensor(self.micro_l0c.next_read(),
                            layout=cbd.make_layout((OWNER_PAIR_ROWS, OWNER_SCORE_COLUMNS))).relu(),
            options=fixpipe_options,
        )
