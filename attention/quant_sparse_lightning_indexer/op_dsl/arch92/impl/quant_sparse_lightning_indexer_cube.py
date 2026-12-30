# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""MXFP4 的 Q 和 K 装载、矩阵乘与 QK 双槽交接。"""

from __future__ import annotations

import cannbotdsl as cbd

from .quant_sparse_lightning_indexer_common import LOGICAL_D, N1, PACKED_D, TILE_N


class QsliCube:
    """AIC-owned native MXFP4 QK resources."""

    def __init__(self):
        self.tile_m = N1
        self.q_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((self.tile_m, LOGICAL_D)),
                                   depth=1, data_format="nz")
        self.k_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((TILE_N, LOGICAL_D)),
                                   depth=2, data_format="nz")
        self.q_scale_l1 = cbd.Buffer(
            cbd.MemLoc.L1, cbd.dtypes.float8_e8m0, cbd.make_layout((4, self.tile_m)), data_format="nz")
        self.k_scale_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.float8_e8m0, cbd.make_layout((4, TILE_N)),
                                         depth=2, data_format="nz")
        self.l0a = cbd.RingBuffer(
            cbd.MemLoc.L0A, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((self.tile_m, LOGICAL_D)), depth=1)
        self.l0b = cbd.RingBuffer(cbd.MemLoc.L0B, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((TILE_N, LOGICAL_D)),
                                  depth=2, data_format="nz")
        # 单槽 32 * 512 * 4 = 65536 字节；两槽交替供 MAC 与 FIXP 使用。
        self.l0c = cbd.RingBuffer(
            cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((self.tile_m, TILE_N)), depth=2)
        self.scale_a = None
        self.scale_b = None

    def load_query(self, query, query_scale):
        """每行只加载一次有效 Q 和 scale，后续候选 tile 复用 L0A 中的数据。"""
        cbd.mem_copy(
            cbd.from_tensor(self.q_l1.next_write(), dtype=cbd.dtypes.uint8,
                            layout=cbd.make_layout((self.tile_m, PACKED_D)), data_format="nz"),
            query,)
        scale = self.q_scale_l1.permute(1, 0)
        cbd.mem_copy(scale, query_scale, options=self.scale_a)
        cbd.mem_copy(self.l0a.next_write(), self.q_l1.next_read(),
                     options=cbd.copy_options(mx_scale=scale))

    def compute_qk(self, key_tile, key_scale_tile, qk_handoff):
        """K 和 scale 分别载入 L1，一起装入 L0B。FIXPIPE 将完整的 32×512 结果交给配对的 AIV。"""
        cbd.mem_copy(self.k_l1.next_write(), key_tile)
        cbd.mem_copy(self.k_scale_l1.next_write(), key_scale_tile.flatten(1, 2).permute(1, 0), options=self.scale_b)
        cbd.mem_copy(self.l0b.next_write(), self.k_l1.next_read(),
                     options=cbd.copy_options(mx_scale=self.k_scale_l1.next_read()))
        l0c = self.l0c.next_write()
        cbd.matmul(l0c, self.l0a.next_read(), self.l0b.next_read(), init=True, mx_mode=True, unit_flag=0)
        l0c_read = self.l0c.next_read()
        cbd.mem_copy(qk_handoff, l0c_read,
                     options=cbd.copy_options(dst_subblock=0, unit_flag=0))
