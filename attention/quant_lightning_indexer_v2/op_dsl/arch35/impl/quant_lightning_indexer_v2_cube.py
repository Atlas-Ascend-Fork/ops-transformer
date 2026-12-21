# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""QLIv2 的 Q/K 搬运、矩阵乘和 QK 槽交接。"""

from __future__ import annotations

import cannbotdsl as cbd

from . import quant_lightning_indexer_v2_common as qlicommon


class QliCube:
    """每个 K tile 读取 512 列，供同组的 M64 查询块复用。"""

    def __init__(self, key_copy_rows, pa_block_size, n1, tnd_layout, candidate_enabled, active_heads):
        self.tnd_layout = tnd_layout
        self.key_tile_columns = qlicommon.SCORE_TILE_COLUMNS
        self.n1 = active_heads
        self.head_capacity = int(n1)
        # 在 64 个物理行内装入完整的 Q token，保留偶数行供 Vector1 成对打分。
        self.rows_per_tile = 8 if n1 <= 8 else (4 if n1 <= 16 else 2)
        self.pa_block_size = pa_block_size
        self.copy_rows = min(self.key_tile_columns, key_copy_rows)
        # Candidate 还需搬出块分数，按页交错预取。仅输出 Token 时将同类搬运连续发出。
        self.pieces_per_group = 1 if candidate_enabled else self.key_tile_columns // self.copy_rows
        self._allocate_buffers()

    @cbd.jit
    def _load_query_l1(self, query, query_scale, query_token_start, span):
        # 每对 query 占一个 M64 帧，实际头数不足 32 时只搬有效行。
        q_dst = cbd.from_tensor(self.q_l1.next_write(), dtype=cbd.dtypes.uint8,
                                layout=cbd.make_layout((self.query_l1_rows, qlicommon.PACKED_D)), data_format="nz")
        scale_dst = self.q_scale_l1.next_write().permute(1, 0)
        source = cbd.dtypes.int64(query_token_start) * self.n1
        if self.n1 == self.head_capacity:
            count = cbd.dtypes.int64(span) * self.head_capacity
            if cbd.const_expr(self.head_capacity != qlicommon.MAX_QUERY_HEADS):
                count = min(count, max(cbd.dtypes.int64(query.shape[0]) - source, cbd.dtypes.int64(0)))
            cbd.mem_copy(q_dst, query[source : source + count, None])
            cbd.mem_copy(scale_dst[:count, None], query_scale[source : source + count, None])
        else:
            for pair in cbd.range_constexpr(qlicommon.MAX_QUERY_ROWS_PER_TASK // 2):
                if span > 2 * pair:
                    start = source + 2 * pair * self.n1
                    rows = min(cbd.dtypes.int64(2), cbd.dtypes.int64(span) - 2 * pair) * self.n1
                    frame = cbd.tile_slice(q_dst, (64, qlicommon.PACKED_D), (pair, 0))
                    scale = cbd.tile_slice(scale_dst, (64, 4), (pair, 0))
                    cbd.mem_copy(frame, query[start : start + rows, None])
                    cbd.mem_copy(scale[:rows, None], query_scale[start : start + rows, None])
        return self.q_l1.next_read(), self.q_scale_l1.next_read().permute(1, 0)

    @cbd.jit
    def prefetch_key(self, key, key_scale, block_table, key_base, actual_s2, key_stride0, key_dequant_scale_stride0,
                     token_tile):
        key_write = cbd.from_tensor(self.k_l1.next_write(), dtype=cbd.dtypes.uint8,
                                    layout=cbd.make_layout((self.key_tile_columns, qlicommon.PACKED_D)),
                                    data_format="nz")
        scale_write = self.k_scale_l1.next_write()
        # TND 使用请求的 K 起点，PA 使用批次号查物理页。
        if cbd.const_expr(self.tnd_layout):
            logical_row = token_tile * qlicommon.TILE_N
            count = min(cbd.dtypes.int64(self.key_tile_columns), cbd.dtypes.int64(actual_s2) - logical_row)
            source_row = key_base + logical_row
            # 固定 NZ 目标布局，源切片只搬可用行。
            cbd.mem_copy(key_write, key[source_row : source_row + count, None])
            cbd.mem_copy(
                cbd.tile_slice(scale_write, (4, self.key_tile_columns), (0, 0)),
                key_scale[source_row : source_row + count, None, None]
                .flatten(1, 2)
                .permute(1, 0))
        else:
            pieces = self.key_tile_columns // self.copy_rows
            # 页大小和 K 块宽均是搬运段长的整倍数。末块越界段复用最后一个有效段。
            per_page = cbd.dtypes.uint32(self.pa_block_size) // self.copy_rows
            first_piece = token_tile * (qlicommon.TILE_N // self.copy_rows)
            last_piece = max(actual_s2 - 1, 0) // self.copy_rows
            for group in cbd.range_constexpr(pieces // self.pieces_per_group):
                scale_rows = ()
                for lane in cbd.range_constexpr(self.pieces_per_group):
                    piece = group * self.pieces_per_group + lane
                    index = cbd.dtypes.uint32(min(first_piece + piece, last_piece))
                    logical_page = index // per_page
                    page_offset = cbd.dtypes.int64(index % per_page) * self.copy_rows
                    physical_page = cbd.dtypes.int64(block_table[key_base, logical_page])
                    # K 页首可按 32B 对齐，保留字节跨度以支持半行间隙。
                    source_byte = physical_page * key_stride0 + page_offset * qlicommon.PACKED_D
                    scale_rows = scale_rows + (physical_page * key_dequant_scale_stride0 + page_offset,)
                    cbd.mem_copy(
                        cbd.tile_slice(key_write, (self.copy_rows, qlicommon.PACKED_D), (piece, 0)),
                        key[source_byte : source_byte + self.copy_rows * qlicommon.PACKED_D].view(
                            self.copy_rows, qlicommon.PACKED_D),
                        options=cbd.copy_options(l2_cache_ctl=0))
                for lane in cbd.range_constexpr(self.pieces_per_group):
                    piece = group * self.pieces_per_group + lane
                    scale_row = scale_rows[lane]
                    cbd.mem_copy(
                        cbd.tile_slice(scale_write, (4, self.copy_rows), (0, piece)),
                        key_scale[scale_row : scale_row + self.copy_rows, None, None]
                        .flatten(1, 2)
                        .permute(1, 0),
                        options=cbd.copy_options(l2_cache_ctl=0))

    def _allocate_buffers(self):
        self.query_l1_rows = qlicommon.MAX_QUERY_ROWS_PER_TASK * qlicommon.MAX_QUERY_HEADS
        self.q_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.fp4x2_e2m1,
                                   cbd.make_layout((self.query_l1_rows, qlicommon.LOGICAL_D)),
                                   depth=1, data_format="nz")
        self.k_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.fp4x2_e2m1,
                                   cbd.make_layout((self.key_tile_columns, qlicommon.LOGICAL_D)),
                                   depth=qlicommon.KEY_L1_DEPTH, data_format="nz")
        self.q_scale_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.float8_e8m0,
                                         cbd.make_layout((4, self.query_l1_rows)), depth=1, data_format="nz")
        self.k_scale_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.float8_e8m0,
                                         cbd.make_layout((4, self.key_tile_columns)),
                                         depth=qlicommon.KEY_L1_DEPTH, data_format="nz")
        self.l0b = cbd.RingBuffer(cbd.MemLoc.L0B, cbd.dtypes.fp4x2_e2m1,
                                  cbd.make_layout((self.key_tile_columns, qlicommon.LOGICAL_D)),
                                  depth=2, data_format="nz")
        self.micro_l0c = cbd.RingBuffer(cbd.MemLoc.L0C, cbd.dtypes.float32,
                                        cbd.make_layout((64, self.key_tile_columns)), depth=2, data_format="nz")
        self.micro_queries = tuple(
            cbd.RingBuffer(cbd.MemLoc.L0A, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((64, qlicommon.LOGICAL_D)), depth=1)
            for _ in range(qlicommon.MAX_QUERY_ROWS_PER_TASK // self.rows_per_tile))

    @cbd.jit
    def _query_height(self, span, group: cbd.Constexpr):
        # L0A 的 NZ 分形跨度、矩阵乘和 FIXPIPE 使用同一份 M，槽容量固定为 64 行。
        rows = min(self.rows_per_tile, span - group * self.rows_per_tile)
        return (rows * self.n1 + 15) // 16 * 16

    @cbd.jit
    def _load_query_l0a(self, query_read, scale_read, span, group: cbd.Constexpr, frame: cbd.Constexpr):
        height = self._query_height(span, group)
        lhs = cbd.from_tensor(self.micro_queries[group].next_write(),
                              layout=cbd.make_layout((height, qlicommon.LOGICAL_D)))
        query = cbd.tile_slice(query_read, (64, qlicommon.LOGICAL_D), (frame, 0))
        scale = cbd.tile_slice(scale_read, (64, 4), (frame, 0))
        cbd.mem_copy(lhs, query[:height, None], options=cbd.copy_options(mx_scale=scale[:height, None]))

    # 每个查询块常驻一块 L0A，同组查询块共用 L0B 中的 K。
    @cbd.jit
    def load_micro_query(self, query, query_scale, query_token_start, span):
        if cbd.const_expr(self.head_capacity == qlicommon.MAX_QUERY_HEADS):
            query_read, scale_read = self._load_query_l1(query, query_scale, query_token_start, span)
            for pair in cbd.range_constexpr(qlicommon.MAX_QUERY_ROWS_PER_TASK // 2):
                if span > 2 * pair:
                    self._load_query_l0a(query_read, scale_read, span, pair, pair)
        else:
            for group in cbd.range_constexpr(qlicommon.MAX_QUERY_ROWS_PER_TASK // self.rows_per_tile):
                if span > self.rows_per_tile * group:
                    first = self.rows_per_tile * group
                    rows = min(span - first, self.rows_per_tile)
                    query_read, scale_read = self._load_query_l1(query, query_scale, query_token_start + first, rows)
                    self._load_query_l0a(query_read, scale_read, span, group, 0)

    @cbd.jit
    def load_key_l0b(self):
        """每个 N512 tile 只装一次 K 和 scale，供各 query pair 共读。"""
        cbd.mem_copy(self.l0b.next_write(), self.k_l1.next_read(),
                     options=cbd.copy_options(mx_scale=self.k_scale_l1.next_read()))
        return self.l0b.next_read()

    @cbd.jit
    def compute_tile_qk(self, group: cbd.Constexpr, key_read, target_aiv, qk_slot, span):
        height = self._query_height(span, group)
        query = cbd.from_tensor(self.micro_queries[group].next_read(),
                                layout=cbd.make_layout((height, qlicommon.LOGICAL_D)))
        tile = cbd.make_layout((height, self.key_tile_columns))
        cbd.matmul(cbd.from_tensor(self.micro_l0c.next_write(), layout=tile), query, key_read,
                   init=True, mx_mode=True, unit_flag=3)
        cbd.mem_copy(cbd.from_tensor(qk_slot, layout=tile),
                     cbd.from_tensor(self.micro_l0c.next_read(), layout=tile).relu(),
                     options=cbd.copy_options(dst_subblock=target_aiv, unit_flag=3))
