# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega KDA Cube 公共计算，包含输入投影、辅助投影、输出投影及矩阵分块搬运。"""

from __future__ import annotations

from cannbotdsl import MemLoc, Tensor, dtypes, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.sync import cube_sync_all, vec_sync_all
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import ceil_div, from_tensor, make_tiler, tile_slice

if __package__:
    from .mega_recurrent_kda_common import (
        BETA_TILE_WIDTH,
        HEAD_DIM,
        INPUT_PROJ_L0_K,
        INPUT_PROJ_L1_K,
        OUTPUT_PROJ_L0_K,
        OUTPUT_PROJ_L1_K,
        PROJ_TILE_K,
        PROJ_TILE_M,
        PROJ_TILE_N,
        S6_HALF_HEAD_WIDTH,
        TP16_HEADS,
        TP8_HEADS,
        copy_weight_with_policy,
    )
    from .mega_recurrent_kda_vector_common import (
        Projection384Cast,
        ProjectionCast,
        ResidentProjectionCast,
    )
else:
    from mega_recurrent_kda_common import (
        BETA_TILE_WIDTH,
        HEAD_DIM,
        INPUT_PROJ_L0_K,
        INPUT_PROJ_L1_K,
        OUTPUT_PROJ_L0_K,
        OUTPUT_PROJ_L1_K,
        PROJ_TILE_K,
        PROJ_TILE_M,
        PROJ_TILE_N,
        S6_HALF_HEAD_WIDTH,
        TP16_HEADS,
        TP8_HEADS,
        copy_weight_with_policy,
    )
    from mega_recurrent_kda_vector_common import (
        Projection384Cast,
        ProjectionCast,
        ResidentProjectionCast,
    )


class ProjectionOps(ProjectionCast):
    """为缓冲区布局各异的计算阶段提供共用投影操作。"""

    projection_fp32: object

    @jit
    def matmul_hidden(self, hidden_gm: Tensor, weight_gm: Tensor, output_tile, k_tiles):
        """使用模型布局 [out,in] 的权重计算 hidden @ weight.T。"""
        accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        if const_expr(self.tile_width == BETA_TILE_WIDTH):
            beta_l1 = Buffer(
                MemLoc.L1,
                weight_gm.dtype,
                weight_gm.layout,
                physical_layout=weight_gm.physical_layout,
            )
            mem_copy(
                beta_l1,
                weight_gm,
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
            )
        # 以 L1 的归约宽度遍历隐藏维，当前输入行块与同一段权重配对。
        for kc_idx in range(k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K):
            a_l1_slot = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                a_l1_slot,
                tile_slice(
                    hidden_gm, (self.row_capacity, INPUT_PROJ_L1_K), (0, kc_idx)
                ),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            if const_expr(self.tile_width == BETA_TILE_WIDTH):
                self._accumulate_panel(
                    accumulator,
                    a_l1_slot,
                    beta_l1,
                    kc_idx * (INPUT_PROJ_L1_K // INPUT_PROJ_L0_K),
                    kc_idx == 0,
                )
            else:
                # 权重按输出列分块读取，L0 阶段再沿归约维拆分。
                b_l1_slot = self.b_l1.next_write()
                mem_copy(
                    b_l1_slot,
                    tile_slice(
                        weight_gm,
                        (self.tile_width, INPUT_PROJ_L1_K),
                        (output_tile, kc_idx),
                    ),
                    options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
                )
                self._accumulate_panel(
                    accumulator, a_l1_slot, b_l1_slot, 0, kc_idx == 0
                )

    @jit
    def _accumulate_panel(
        self, accumulator, a_l1_slot, b_l1_slot, first_k, initialize_accumulator
    ):
        # 将L1分块拆成L0矩阵乘，首块按调用方要求初始化累加器。
        for ks_idx in range(INPUT_PROJ_L1_K // INPUT_PROJ_L0_K):
            l0a_slot = from_tensor(
                self.l0a.next_write(),
                layout=make_layout(self.l0a_shape),
                data_format="nz",
            )
            l0b_slot = self.l0b.next_write()
            mem_copy(
                l0a_slot,
                tile_slice(
                    a_l1_slot, (self.row_capacity, INPUT_PROJ_L0_K), (0, ks_idx)
                ),
            )
            mem_copy(
                l0b_slot,
                tile_slice(
                    b_l1_slot, (self.tile_width, INPUT_PROJ_L0_K), (0, first_k + ks_idx)
                ),
            )
            matmul(
                accumulator,
                l0a_slot,
                l0b_slot,
                init=initialize_accumulator and ks_idx == 0,
            )

    @jit
    def matmul_resident(self, resident_l1, weight_l1):
        """使用驻留 L1 的 BF16 分块计算一次 K=128 投影。"""
        accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        for ks_idx in range(HEAD_DIM // INPUT_PROJ_L0_K):
            l0a_slot = from_tensor(
                self.l0a.next_write(),
                layout=make_layout(self.l0a_shape),
                data_format="nz",
            )
            l0a_slot_source = tile_slice(
                resident_l1, (self.row_capacity, INPUT_PROJ_L0_K), (0, ks_idx)
            )
            l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source.shape))]
            mem_copy(l0a_slot, l0a_slot_source)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source = tile_slice(
                weight_l1, (self.tile_width, INPUT_PROJ_L0_K), (0, ks_idx)
            )
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source.shape))]
            mem_copy(l0b_slot, l0b_slot_source)
            matmul(accumulator, l0a_slot, l0b_slot, init=ks_idx == 0)

    @jit
    def acquire_result(self):
        """将 L0C 发送给两个配对 AIV，并保留 FP32 半块。"""
        mem_copy(
            self.projection_half,
            from_tensor(
                self.l0c.next_read(),
                layout=make_layout(self.l0c_shape),
                data_format="nz",
            ).partition(dim=0),
        )
        self.projection_fp32 = self.projection_half

    @jit
    def project(self, hidden_gm: Tensor, weight_gm: Tensor, n_idx, k_tiles):
        """计算一个输出分块，并转换当前 AIV 负责的半块。"""
        self.matmul_hidden(hidden_gm, weight_gm, n_idx, k_tiles)
        self.cast_result()

    @jit
    def project_to_gm(self, hidden_gm, weight_gm, workspace_tile, n_idx, k_tiles):
        """通过 Fixpipe 将完整投影舍入为 BF16，无需 AIV 再做类型转换。"""
        self.matmul_hidden(hidden_gm, weight_gm, n_idx, k_tiles)
        self.publish_result(workspace_tile)

    @jit
    def publish_result(self, workspace_tile):
        # 将投影结果写到指定的工作区分块。
        mem_copy(
            workspace_tile[0 : self.row_count, 0 : self.tile_width],
            from_tensor(
                self.l0c.next_read(),
                layout=make_layout(self.l0c_shape),
                data_format="nz",
            ),
        )

    def publish(self, workspace_tile, subblock_idx):
        # 按当前分块布局交付投影结果。
        out_half = tile_slice(
            workspace_tile,
            make_tiler((self.row_block, self.tile_width), alignment=(1, 1)),
            (subblock_idx, 0),
        )
        mem_copy(out_half, self.projection_bf16)

    def publish_source(self, workspace_tile, source, subblock_idx):
        # 将指定来源的数据按子核分工写入工作区。
        out_half = tile_slice(
            workspace_tile,
            make_tiler((self.row_block, self.tile_width), alignment=(1, 1)),
            (subblock_idx, 0),
        )
        mem_copy(out_half, source)


class _N384Results:
    """按输出顺序接收 N384 投影的三个结果分块。"""

    @jit
    def acquire_result0(self):
        # 取得第一块矩阵乘结果。
        self.projection_fp32 = self.projection_half0

    @jit
    def acquire_result1(self):
        # 取得第二块矩阵乘结果。
        self.projection_fp32 = self.projection_half1

    @jit
    def acquire_result2(self):
        # 取得第三块矩阵乘结果。
        self.projection_fp32 = self.projection_half2


class Projection384Ops(_N384Results, Projection384Cast):
    """为缓冲区布局各异的计算阶段提供共用投影操作。"""

    projection_fp32: object

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        # 沿隐藏维累加三个相邻的输出分块。
        # 一个 N384 块覆盖三个头宽，三路输出共享同一份输入行块。
        for kc_idx in range(k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K):
            a_l1_slot = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                a_l1_slot,
                tile_slice(hidden_gm, (self.rows, INPUT_PROJ_L1_K), (m_group, kc_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            b_l1_slot = self.b_l1.next_write()
            mem_copy(
                b_l1_slot,
                tile_slice(
                    weight_gm, (3 * PROJ_TILE_N, INPUT_PROJ_L1_K), (n_macro, kc_idx)
                ),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
            )
            # 每轮只搬入本次矩阵乘所需的 K 段，同一份 L0A 依次与三块权重相乘。
            for ks_idx in range(INPUT_PROJ_L1_K // INPUT_PROJ_L0_K):
                l0a_slot = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout(self.l0a_shape),
                    data_format="nz",
                )
                l0a_slot_source_3 = tile_slice(
                    a_l1_slot, (self.rows, INPUT_PROJ_L0_K), (0, ks_idx)
                )
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_3.shape))]
                mem_copy(l0a_slot, l0a_slot_source_3)
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_8 = tile_slice(
                    b_l1_slot, (PROJ_TILE_N, INPUT_PROJ_L0_K), (0, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_8.shape))]
                mem_copy(l0b_slot, l0b_slot_source_8)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                # 每路独立累加，只有内外两层归约都到末段时才向子核交付结果。
                if (
                    kc_idx == k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K - 1
                    and ks_idx == INPUT_PROJ_L1_K // INPUT_PROJ_L0_K - 1
                ):
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_9 = tile_slice(
                    b_l1_slot, (PROJ_TILE_N, INPUT_PROJ_L0_K), (1, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_9.shape))]
                mem_copy(l0b_slot, l0b_slot_source_9)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K - 1
                    and ks_idx == INPUT_PROJ_L1_K // INPUT_PROJ_L0_K - 1
                ):
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_10 = tile_slice(
                    b_l1_slot, (PROJ_TILE_N, INPUT_PROJ_L0_K), (2, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_10.shape))]
                mem_copy(l0b_slot, l0b_slot_source_10)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K - 1
                    and ks_idx == INPUT_PROJ_L1_K // INPUT_PROJ_L0_K - 1
                ):
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    @jit
    def publish(self, workspace_gm, m_group, output_head, subblock_idx, source):
        # 按当前分块布局交付投影结果。
        if const_expr(self.allow_tail):
            start = m_group * self.rows + subblock_idx * (self.rows // 2)
            valid = workspace_gm.shape[0] - start
            if valid > self.rows // 2:
                valid = self.rows // 2
            if valid > 0:
                mem_copy(
                    workspace_gm[
                        start : start + valid,
                        output_head * PROJ_TILE_N : (output_head + 1) * PROJ_TILE_N,
                    ],
                    source[0:valid, None],
                )
        else:
            self.publish_full(workspace_gm, m_group, output_head, subblock_idx, source)

    def publish_full(self, workspace_gm, m_group, output_head, subblock_idx, source):
        # 写回完整的输出块。
        whole_tile = tile_slice(
            workspace_gm, (self.rows, PROJ_TILE_N), (m_group, output_head)
        )
        out_half = tile_slice(
            whole_tile,
            make_tiler((self.rows // 2, PROJ_TILE_N), alignment=(1, 1)),
            (subblock_idx, 0),
        )
        mem_copy(out_half, source)


class Core32ProjectionOps(Projection384Ops):
    """为缓冲区布局各异的计算阶段提供共用投影操作。"""

    @jit
    def _copy_projection_weight(self, weight_dst, weight_src):
        # 按当前模板的缓存策略加载投影权重。
        mem_copy(
            weight_dst,
            weight_src,
            options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
        )

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        # 沿隐藏维累加三个相邻的输出分块。
        # 每个 K 段只取一次输入，连续三组权重分别对应三个输出头。
        for kc_idx in range(k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K):
            a_l1_slot = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                a_l1_slot,
                tile_slice(
                    hidden_gm,
                    make_tiler((self.rows, INPUT_PROJ_L1_K), alignment=(16, 16)),
                    (m_group, kc_idx),
                ),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            b_l1_slot = self.b_l1.next_write()
            self._copy_projection_weight(
                b_l1_slot,
                tile_slice(
                    weight_gm, (3 * PROJ_TILE_N, INPUT_PROJ_L1_K), (n_macro, kc_idx)
                ),
            )
            # 将 L1 中的大块拆成 L0 可容纳的小块，三路累加器各自保留部分和。
            for ks_idx in range(INPUT_PROJ_L1_K // INPUT_PROJ_L0_K):
                l0a_slot = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout(self.l0a_shape),
                    data_format="nz",
                )
                l0a_slot_source_4 = tile_slice(
                    a_l1_slot, (128, 128), (0, ks_idx * INPUT_PROJ_L0_K // 128)
                )[0 : self.rows, None]
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_4.shape))]
                mem_copy(l0a_slot, l0a_slot_source_4)
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_11 = tile_slice(
                    b_l1_slot, (PROJ_TILE_N, INPUT_PROJ_L0_K), (0, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_11.shape))]
                mem_copy(l0b_slot, l0b_slot_source_11)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                # 仅在最后一次矩阵乘后把结果按行分给向量子核，避免交付中间值。
                if (
                    kc_idx == k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K - 1
                    and ks_idx == INPUT_PROJ_L1_K // INPUT_PROJ_L0_K - 1
                ):
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_12 = tile_slice(
                    b_l1_slot, (PROJ_TILE_N, INPUT_PROJ_L0_K), (1, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_12.shape))]
                mem_copy(l0b_slot, l0b_slot_source_12)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K - 1
                    and ks_idx == INPUT_PROJ_L1_K // INPUT_PROJ_L0_K - 1
                ):
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_13 = tile_slice(
                    b_l1_slot, (PROJ_TILE_N, INPUT_PROJ_L0_K), (2, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_13.shape))]
                mem_copy(l0b_slot, l0b_slot_source_13)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K - 1
                    and ks_idx == INPUT_PROJ_L1_K // INPUT_PROJ_L0_K - 1
                ):
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    def publish_full(self, workspace_gm, m_group, output_head, subblock_idx, source):
        # 写回完整的输出块。
        whole_tile = tile_slice(
            workspace_gm,
            make_tiler((self.rows, PROJ_TILE_N), alignment=(16, 16)),
            (m_group, output_head),
        )
        out_half = tile_slice(
            whole_tile,
            make_tiler((self.rows // 2, PROJ_TILE_N), alignment=(1, 1)),
            (subblock_idx, 0),
        )
        mem_copy(out_half, source)

    @jit
    def matmul_hidden2(self, x, w, group, macro):
        # 沿隐藏维累加两个相邻的输出分块。
        # H7168 沿归约维拆成 28 段，两个相邻头共享每段输入。
        for kc in range(28):
            a = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            b = self.b_l1.next_write()
            # 尾组只搬运剩余的有效行，完整组仍使用固定行数的视图。
            if const_expr(self.allow_tail):
                valid = x.shape[0] - group * self.rows
                if valid > self.rows:
                    valid = self.rows
                mem_copy(
                    a[0:valid, None],
                    x[
                        group * self.rows : group * self.rows + valid,
                        kc * 256 : (kc + 1) * 256,
                    ],
                    options=copy_options(l2_cache_ctl=0),
                )
            else:
                mem_copy(
                    a,
                    tile_slice(
                        x, make_tiler((self.rows, 256), alignment=(16, 16)), (group, kc)
                    ),
                    options=copy_options(l2_cache_ctl=0),
                )
            self._copy_projection_weight(b, tile_slice(w, (256, 256), (macro, kc)))
            # 每段再分四次矩阵乘，首次初始化累加器，其余轮次叠加部分和。
            for ks in range(4):
                l0a = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout(self.l0a_shape),
                    data_format="nz",
                )
                l0a_source_2 = tile_slice(a, (256, 64), (0, ks * 64 // 64))[
                    0 : self.rows, None
                ]
                l0a = l0a[tuple(map(slice, l0a_source_2.shape))]
                mem_copy(l0a, l0a_source_2)
                l0b = self.l0b.next_write()
                l0b_source_3 = tile_slice(b, (128, 64), (0, ks))
                l0b = l0b[tuple(map(slice, l0b_source_3.shape))]
                mem_copy(l0b, l0b_source_3)
                matmul(self.l0c0, l0a, l0b, init=kc == 0 and ks == 0)
                l0b = self.l0b.next_write()
                l0b_source_4 = tile_slice(b, (128, 64), (1, ks))
                l0b = l0b[tuple(map(slice, l0b_source_4.shape))]
                mem_copy(l0b, l0b_source_4)
                matmul(self.l0c1, l0a, l0b, init=kc == 0 and ks == 0)


class DynamicProjectionOps(Core32ProjectionOps):
    """复用投影组件，并在运行时选择权重缓存策略。"""

    @jit
    def _copy_projection_weight(self, weight_dst, weight_src):
        # 按当前模板的缓存策略加载投影权重。
        copy_weight_with_policy(weight_dst, weight_src, self.weight_l2_cache_ctl)


class ProjectionStage(ProjectionOps):
    """对全部 BSH 行执行 Cube 投影，并由配对 AIV 发布结果。"""

    def __init__(
        self,
        row_count: int = PROJ_TILE_M,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0,
        tile_width: int = PROJ_TILE_N,
        row_capacity: int = 128,
    ):
        # 配置投影分块和矩阵乘所需的片上资源。
        self.row_count = row_count
        self.row_capacity = int(row_capacity)
        self.tile_width = int(tile_width)
        self.row_block = self.row_count // 2
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.row_capacity * INPUT_PROJ_L1_K,)),
            depth=2,
            data_format="nd",
        )
        self.a_l1_shape = (self.row_count, INPUT_PROJ_L1_K)
        # 常规权重按输出列宽分配 L1 槽，beta 列数较少，使用单独的缓冲布局。
        if self.tile_width != BETA_TILE_WIDTH:
            self.b_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.tile_width, INPUT_PROJ_L1_K)),
                depth=2,
            )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((self.row_capacity * INPUT_PROJ_L0_K,)),
            depth=2,
            data_format="nd",
        )
        self.l0a_shape = (self.row_count, INPUT_PROJ_L0_K)
        self.l0b = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((self.tile_width, INPUT_PROJ_L0_K)),
            depth=2,
        )
        self.l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.row_capacity * self.tile_width,)),
            depth=2,
            data_format="nd",
        )
        # L0C 按可容纳的行数分配，实际计算的行数由当前分块视图决定。
        self.l0c_shape = (self.row_count, self.tile_width)
        self.projection_half = (
            RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((self.row_capacity // 2 * self.tile_width,)),
                depth=1,
            )
            .next_write()
            .view((self.row_block, self.tile_width))
        )
        self.projection_bf16 = Buffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((self.row_capacity // 2 * self.tile_width,)),
        ).view(self.row_block, self.tile_width)
        self.projection_fp32: object


class _ResidentN384ProjectionStage(_N384Results, ResidentProjectionCast):
    """采用 M128xN384 投影，为三个输出复用同一 hidden 数据面板。"""

    def __init__(self, input_l2_cache_ctl: int = 0, weight_l2_cache_ctl: int = 0):
        # 按N384列宽配置输入、权重和结果分块。
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((PROJ_TILE_M, INPUT_PROJ_L1_K)),
            depth=2,
        )
        self.a_l1_shape = (PROJ_TILE_M, INPUT_PROJ_L1_K)
        self.b_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((3 * PROJ_TILE_N, INPUT_PROJ_L1_K)),
            depth=2,
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((PROJ_TILE_M, INPUT_PROJ_L0_K)),
            depth=2,
        )
        self.l0a_shape = (PROJ_TILE_M, INPUT_PROJ_L0_K)
        self.l0b = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((PROJ_TILE_N, INPUT_PROJ_L0_K)),
            depth=2,
        )
        self.l0c0 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((PROJ_TILE_M, PROJ_TILE_N)), depth=1
        ).next_write()
        # 三个输出块共享输入，但各有独立的累加位置，避免不同头的部分和相互覆盖。
        self.l0c1 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((PROJ_TILE_M, PROJ_TILE_N)), depth=1
        ).next_write()
        self.l0c2 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((PROJ_TILE_M, PROJ_TILE_N)), depth=1
        ).next_write()
        self.projection_half0 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((PROJ_TILE_M // 2, PROJ_TILE_N)),
            depth=1,
        ).next_write()
        self.projection_half1 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((PROJ_TILE_M // 2, PROJ_TILE_N)),
            depth=1,
        ).next_write()
        self.projection_half2 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((PROJ_TILE_M // 2, PROJ_TILE_N)),
            depth=1,
        ).next_write()
        self.projection_bf16 = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((PROJ_TILE_M // 2, PROJ_TILE_N))
        )
        self.projection_fp32: object

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        # 沿隐藏维累加三个相邻的输出分块。
        for kc_idx in range(k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K):
            a_l1_slot = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                a_l1_slot,
                tile_slice(
                    hidden_gm, (PROJ_TILE_M, INPUT_PROJ_L1_K), (m_group, kc_idx)
                ),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            b_l1_slot = self.b_l1.next_write()
            mem_copy(
                b_l1_slot,
                tile_slice(
                    weight_gm, (3 * PROJ_TILE_N, INPUT_PROJ_L1_K), (n_macro, kc_idx)
                ),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
            )
            # 将一份输入分块用于三组权重，三块 L0C 分别累加相邻的输出列。
            for ks_idx in range(INPUT_PROJ_L1_K // INPUT_PROJ_L0_K):
                l0a_slot = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout(self.l0a_shape),
                    data_format="nz",
                )
                l0a_slot_source_2 = tile_slice(
                    a_l1_slot, (PROJ_TILE_M, INPUT_PROJ_L0_K), (0, ks_idx)
                )
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_2.shape))]
                mem_copy(l0a_slot, l0a_slot_source_2)
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_5 = tile_slice(
                    b_l1_slot, (PROJ_TILE_N, INPUT_PROJ_L0_K), (0, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_5.shape))]
                mem_copy(l0b_slot, l0b_slot_source_5)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                # 内外两层 K 循环均到达最后一段后，才能把累加结果按行交给向量侧。
                if (
                    kc_idx == k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K - 1
                    and ks_idx == INPUT_PROJ_L1_K // INPUT_PROJ_L0_K - 1
                ):
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_6 = tile_slice(
                    b_l1_slot, (PROJ_TILE_N, INPUT_PROJ_L0_K), (1, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_6.shape))]
                mem_copy(l0b_slot, l0b_slot_source_6)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K - 1
                    and ks_idx == INPUT_PROJ_L1_K // INPUT_PROJ_L0_K - 1
                ):
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_7 = tile_slice(
                    b_l1_slot, (PROJ_TILE_N, INPUT_PROJ_L0_K), (2, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_7.shape))]
                mem_copy(l0b_slot, l0b_slot_source_7)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K - 1
                    and ks_idx == INPUT_PROJ_L1_K // INPUT_PROJ_L0_K - 1
                ):
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    @staticmethod
    def publish(workspace_gm, m_group, output_head, subblock_idx, source):
        # 按当前分块布局交付投影结果。
        whole_tile = tile_slice(
            workspace_gm, (PROJ_TILE_M, PROJ_TILE_N), (m_group, output_head)
        )
        out_half = tile_slice(
            whole_tile,
            make_tiler((PROJ_TILE_M // 2, PROJ_TILE_N), alignment=(1, 1)),
            (subblock_idx, 0),
        )
        mem_copy(out_half, source)


class LowRankDecayStage:
    """将 f_a 保留在 L1，随后计算六个依赖它的 f_b 分块。"""

    def __init__(self, projection_stage: ProjectionStage, num_heads: int):
        # 准备低秩投影的中间结果和第二级权重。
        self.projection_stage = projection_stage
        self.num_heads = int(num_heads)
        self.fa_l1 = from_tensor(
            RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.projection_stage.row_capacity * HEAD_DIM,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((self.projection_stage.row_count, HEAD_DIM)),
            data_format="nz",
        )
        self.fb_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((HEAD_DIM, HEAD_DIM)), depth=1
        ).next_write()

    @jit
    def project(
        self,
        decay_workspace_gm: Tensor,
        hidden_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        k_tiles,
        subblock_idx,
        fa_cache=None,
        write_cache=True,
    ):
        """计算 f_b(f_a(hidden))，中间结果不经 GM 中转。"""
        self.projection_stage.matmul_hidden(hidden_gm, fa_weight_gm, 0, k_tiles)
        fa_result = from_tensor(
            self.projection_stage.l0c.next_read(),
            layout=make_layout(self.projection_stage.l0c_shape),
            data_format="nz",
        )
        mem_copy(self.fa_l1, fa_result)
        if const_expr(fa_cache is not None):
            if write_cache:
                mem_copy(fa_cache[0 : self.projection_stage.row_count, None], fa_result)
        # 第一级的中间结果由各头复用，第二级逐头更换权重并写入相应列区间。
        for output_head in range(self.num_heads):
            mem_copy(
                self.fb_l1,
                tile_slice(fb_weight_gm, (HEAD_DIM, HEAD_DIM), (output_head, 0)),
                options=copy_options(
                    l2_cache_ctl=self.projection_stage.weight_l2_cache_ctl
                ),
            )
            self.projection_stage.matmul_resident(self.fa_l1, self.fb_l1)
            self.projection_stage.publish_result(
                tile_slice(
                    decay_workspace_gm,
                    (self.projection_stage.row_capacity, HEAD_DIM),
                    (0, output_head),
                )
            )
            vec_sync_all()


class _BaseProjection384(Projection384Ops):
    """采用 MxN384 投影，为三个输出复用同一 hidden 数据面板。"""

    def __init__(self, rows=128, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        # 按N384列宽配置输入、权重和结果分块。
        self.rows = int(rows)
        self.allow_tail = False
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.rows, INPUT_PROJ_L1_K)),
            depth=2,
        )
        self.a_l1_shape = (self.rows, INPUT_PROJ_L1_K)
        self.b_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((3 * PROJ_TILE_N, INPUT_PROJ_L1_K)),
            depth=2,
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((self.rows, INPUT_PROJ_L0_K)),
            depth=2,
        )
        self.l0a_shape = (self.rows, INPUT_PROJ_L0_K)
        self.l0b = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((PROJ_TILE_N, INPUT_PROJ_L0_K)),
            depth=2,
        )
        # 为三组输出列分别保存 FP32 累加结果，完成 K 维归约后才交给向量子核。
        self.l0c0 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((self.rows, PROJ_TILE_N)), depth=1
        ).next_write()
        self.l0c1 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((self.rows, PROJ_TILE_N)), depth=1
        ).next_write()
        self.l0c2 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((self.rows, PROJ_TILE_N)), depth=1
        ).next_write()
        self.projection_half0 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.rows // 2, PROJ_TILE_N)),
            depth=1,
        ).next_write()
        self.projection_half1 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.rows // 2, PROJ_TILE_N)),
            depth=1,
        ).next_write()
        self.projection_half2 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.rows // 2, PROJ_TILE_N)),
            depth=1,
        ).next_write()
        self.projection_bf16 = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((self.rows // 2, PROJ_TILE_N))
        )
        self.projection_fp32: object


class _N256ResultOps:
    """将两个 N128 累加器的结果分别搬到配对的向量核。"""

    @jit
    def acquire_result0(self):
        # 取得第一块矩阵乘结果。
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c0.partition(dim=0))

    @jit
    def acquire_result1(self):
        # 取得第二块矩阵乘结果。
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c1.partition(dim=0))


class _BaseProjection256(_N256ResultOps, Projection384Ops):
    """使用两个 N128 累加器，并考虑 M256 下的 L0C 容量边界。"""

    def __init__(self, rows, allow_tail=False):
        # 按N256列宽配置输入、权重和结果分块。
        self.rows = int(rows)
        self.allow_tail = bool(allow_tail)
        self.input_l2_cache_ctl = 0
        self.weight_l2_cache_ctl = 4
        self.a_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((rows, 256)), depth=2
        )
        self.a_l1_shape = (rows, 256)
        self.b_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((256, 256)), depth=2
        )
        # L0A 存放输入行块，L0B 存放相同归约区间内的权重块。
        self.l0a = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((rows, 64)), depth=2
        )
        self.l0a_shape = (rows, 64)
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((128, 64)), depth=2
        )
        self.l0c0 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((rows, 128)), depth=1
        ).next_write()
        self.l0c1 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((rows, 128)), depth=1
        ).next_write()
        self.half = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((rows // 2, 128)), depth=1
        )
        self.half_shape = (rows // 2, 128)
        self.projection_bf16 = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((rows // 2, 128))
        )

    @jit
    def matmul_hidden2(self, x, w, group, macro):
        # 沿隐藏维累加两个相邻的输出分块。
        for kc in range(28):
            a = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            b = self.b_l1.next_write()
            if const_expr(self.allow_tail):
                valid = x.shape[0] - group * self.rows
                if valid > self.rows:
                    valid = self.rows
                mem_copy(
                    a[0:valid, None],
                    x[
                        group * self.rows : group * self.rows + valid,
                        kc * 256 : (kc + 1) * 256,
                    ],
                    options=copy_options(l2_cache_ctl=0),
                )
            else:
                mem_copy(
                    a,
                    tile_slice(x, (self.rows, 256), (group, kc)),
                    options=copy_options(l2_cache_ctl=0),
                )
            mem_copy(
                b,
                tile_slice(w, (256, 256), (macro, kc)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
            )
            for ks in range(4):
                l0a = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout(self.l0a_shape),
                    data_format="nz",
                )
                # 两路输出读取同一段输入，各自选择对应的半块权重。
                l0a_source = tile_slice(a, (self.rows, 64), (0, ks))
                l0a = l0a[tuple(map(slice, l0a_source.shape))]
                mem_copy(l0a, l0a_source)
                l0b = self.l0b.next_write()
                l0b_source = tile_slice(b, (128, 64), (0, ks))
                l0b = l0b[tuple(map(slice, l0b_source.shape))]
                mem_copy(l0b, l0b_source)
                matmul(self.l0c0, l0a, l0b, init=kc == 0 and ks == 0)
                l0b = self.l0b.next_write()
                l0b_source_2 = tile_slice(b, (128, 64), (1, ks))
                l0b = l0b[tuple(map(slice, l0b_source_2.shape))]
                mem_copy(l0b, l0b_source_2)
                matmul(self.l0c1, l0a, l0b, init=kc == 0 and ks == 0)


class BetaProjectionStage(ProjectionOps):
    def __init__(
        self,
        rows,
        input_l2_cache_ctl=0,
        weight_l2_cache_ctl=0,
        tile_width=16,
        row_capacity=128,
    ):
        # 按beta列宽配置投影分块和累加缓冲。
        self.row_count = int(rows)
        self.row_capacity = int(row_capacity)
        self.tile_width = int(tile_width)
        self.row_block = self.row_count // 2
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((rows, 128)), depth=2
        )
        self.a_l1_shape = (rows, 128)
        self.l0a = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((rows, 64)), depth=2
        )
        self.l0a_shape = (rows, 64)
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((tile_width, 64)), depth=2
        )
        self.l0c = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((rows, tile_width)), depth=2
        )
        self.l0c_shape = (rows, tile_width)

    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles, k_begin=0):
        # 沿隐藏维遍历输入与权重，累加当前投影块。
        accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        beta_l1 = Buffer(
            MemLoc.L1,
            weight_gm.dtype,
            weight_gm.layout,
            physical_layout=weight_gm.physical_layout,
        )
        mem_copy(
            beta_l1,
            weight_gm,
            options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
        )
        # beta 列宽小于普通投影，沿隐藏维分段取数以复用窄权重缓冲。
        for kc_idx in range(k_tiles):
            a = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                a,
                tile_slice(hidden_gm, (self.row_capacity, 128), (0, kc_idx + k_begin)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            for ks_idx in range(2):
                l0a = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout(self.l0a_shape),
                    data_format="nz",
                )
                l0b = self.l0b.next_write()
                mem_copy(l0a, tile_slice(a, (self.row_capacity, 64), (0, ks_idx)))
                mem_copy(
                    l0b,
                    tile_slice(
                        beta_l1,
                        (self.tile_width, 64),
                        (0, (kc_idx + k_begin) * 2 + ks_idx),
                    ),
                )
                matmul(accumulator, l0a, l0b, init=kc_idx == 0 and ks_idx == 0)


class FaResident(BetaProjectionStage):
    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles, k_begin=0):
        # 沿隐藏维遍历输入与权重，累加当前投影块。
        accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        wb = Buffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.tile_width, hidden_gm.shape[1])),
        )
        mem_copy(wb, weight_gm, options=copy_options(l2_cache_ctl=0))
        for kc in range(k_tiles):
            a = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(a, tile_slice(hidden_gm, (self.row_count, 128), (0, kc + k_begin)))
            for ks in range(2):
                la = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout(self.l0a_shape),
                    data_format="nz",
                )
                # 权重切片与本轮 L0A 输入的 K 起点一致，避免跨段累加。
                lb = self.l0b.next_write()
                mem_copy(la, tile_slice(a, (self.row_count, 64), (0, ks)))
                mem_copy(
                    lb,
                    tile_slice(wb, (self.tile_width, 64), (0, (kc + k_begin) * 2 + ks)),
                )
                matmul(accumulator, la, lb, init=kc == 0 and ks == 0)


class _N384Buffers:
    """固定核数和动态调度共用的 N384 投影片上缓冲区。"""

    def __init__(self, rows=128, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        # 按N384列宽配置输入、权重和结果分块。
        self.rows = rows
        self.allow_tail = False
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((128 * INPUT_PROJ_L1_K,)),
            depth=2,
            data_format="nd",
        )
        self.a_l1_shape = (self.rows, INPUT_PROJ_L1_K)
        self.b_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((3 * PROJ_TILE_N, INPUT_PROJ_L1_K)),
            depth=2,
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((128 * INPUT_PROJ_L0_K,)),
            depth=2,
            data_format="nd",
        )
        self.l0a_shape = (self.rows, INPUT_PROJ_L0_K)
        self.l0b = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((PROJ_TILE_N, INPUT_PROJ_L0_K)),
            depth=2,
        )
        # N384 分成三个独立的头宽输出，保留各自的累加器直到归约结束。
        self.l0c0 = from_tensor(
            RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((128 * PROJ_TILE_N,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((self.rows, PROJ_TILE_N)),
            data_format="nz",
        )
        self.l0c1 = from_tensor(
            RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((128 * PROJ_TILE_N,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((self.rows, PROJ_TILE_N)),
            data_format="nz",
        )
        self.l0c2 = from_tensor(
            RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((128 * PROJ_TILE_N,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((self.rows, PROJ_TILE_N)),
            data_format="nz",
        )
        # 每个向量子核只需要其负责的行，分区后的投影结果在片上交给卷积。
        self.projection_half0 = (
            RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout(((128 // 2) * PROJ_TILE_N,)),
                depth=1,
            )
            .next_write()
            .view((self.rows // 2, PROJ_TILE_N))
        )
        self.projection_half1 = (
            RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout(((128 // 2) * PROJ_TILE_N,)),
                depth=1,
            )
            .next_write()
            .view((self.rows // 2, PROJ_TILE_N))
        )
        self.projection_half2 = (
            RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout(((128 // 2) * PROJ_TILE_N,)),
                depth=1,
            )
            .next_write()
            .view((self.rows // 2, PROJ_TILE_N))
        )
        self.projection_bf16 = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((128 // 2 * PROJ_TILE_N,))
        ).view(self.rows // 2, PROJ_TILE_N)
        self.projection_fp32: object


class _Core32Projection384(_N384Buffers, Core32ProjectionOps):
    """逻辑行数为 M32/M64/M128，片上容量固定为 M128。"""


class _N256Buffers(_N256ResultOps):
    """固定核数和动态调度共用的 N256 投影片上缓冲区。"""

    def __init__(self, rows, allow_tail=False):
        # 按N256列宽配置输入、权重和结果分块。
        self.rows = rows
        self.allow_tail = bool(allow_tail)
        self.input_l2_cache_ctl = 0
        self.weight_l2_cache_ctl = 4
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((256 * 256,)),
            depth=2,
            data_format="nd",
        )
        self.a_l1_shape = (rows, 256)
        self.b_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((256, 256)), depth=2
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((256 * 64,)),
            depth=2,
            data_format="nd",
        )
        self.l0a_shape = (rows, 64)
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((128, 64)), depth=2
        )
        self.l0c0 = from_tensor(
            RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((256 * 128,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((rows, 128)),
            data_format="nz",
        )
        # N256 的两个相邻头共享输入，第二个累加器保存后一组列的部分和。
        self.l0c1 = from_tensor(
            RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((256 * 128,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((rows, 128)),
            data_format="nz",
        )
        self.half = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout(((256 // 2) * 128,)), depth=1
        )
        self.half_shape = (rows // 2, 128)
        self.projection_bf16 = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((256 // 2 * 128,))
        ).view(rows // 2, 128)


class _Core32Projection256(_N256Buffers, Core32ProjectionOps):
    """逻辑行数为 M32/M64/M128/M256，容量固定为 M256，并对尾部使用掩码。"""


class DynamicBetaStage(BetaProjectionStage):
    """沿用 Beta 投影，分块宽度和行数由调度方指定。"""


class N384ProjectionStage(_N384Buffers, DynamicProjectionOps):
    """N384 投影根据运行时策略加载权重。"""


class N256ProjectionStage(_N256Buffers, DynamicProjectionOps):
    """N256 投影根据运行时策略加载权重。"""


class S4ProjectionStage(ProjectionStage):
    """采用 N128 投影，逻辑行数为 M16～M128，片上容量固定。

    仅对逻辑有效行执行读取、累加和发布。较大的分配空间表示编译器容量，
    不表示对 hidden 输入填充，也不会扩大 GM 搬运范围。
    """

    def __init__(self, rows, width=128):
        # 配置投影分块和矩阵乘所需的片上资源。
        super().__init__(rows, 0, 0, tile_width=width, row_capacity=128)

    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles):
        # 沿隐藏维遍历输入与权重，累加当前投影块。
        accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        for kc in range(k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K):
            left = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            if self.row_count % 16:
                # 局部分块号乘 L1 归约宽度得到全局起始列，输入和权重使用相同的列区间。
                first_k = kc * INPUT_PROJ_L1_K
                mem_copy(
                    left,
                    hidden_gm[0 : self.row_count, first_k : first_k + INPUT_PROJ_L1_K],
                )
            else:
                mem_copy(
                    left,
                    tile_slice(
                        hidden_gm,
                        make_tiler(
                            (self.row_count, INPUT_PROJ_L1_K), alignment=(16, 16)
                        ),
                        (0, kc),
                    ),
                )
            right = self.b_l1.next_write()
            copy_weight_with_policy(
                right,
                tile_slice(
                    weight_gm, (self.tile_width, INPUT_PROJ_L1_K), (output_tile, kc)
                ),
                self.weight_l2_cache_ctl,
            )
            self.accumulate_panel(accumulator, left, right, 0, kc == 0)

    @jit
    def accumulate_panel(self, accumulator, left, right, first_k, init):
        # 将当前K分块的乘积累加到结果中。
        for ks in range(INPUT_PROJ_L1_K // INPUT_PROJ_L0_K):
            a = from_tensor(
                self.l0a.next_write(),
                layout=make_layout(self.l0a_shape),
                data_format="nz",
            )
            b = self.l0b.next_write()
            mem_copy(
                a,
                tile_slice(left, (self.row_capacity, INPUT_PROJ_L0_K), (0, ks))[
                    0 : self.row_count, None
                ],
            )
            mem_copy(
                b,
                tile_slice(
                    right, (self.tile_width, INPUT_PROJ_L0_K), (0, first_k + ks)
                ),
            )
            matmul(accumulator, a, b, init=init and ks == 0)

    @jit
    def matmul_resident(self, resident_l1, weight_l1):
        # 使用已驻留在L1的输入和权重执行矩阵乘。
        accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        for ks in range(HEAD_DIM // INPUT_PROJ_L0_K):
            a = from_tensor(
                self.l0a.next_write(),
                layout=make_layout(self.l0a_shape),
                data_format="nz",
            )
            b = self.l0b.next_write()
            mem_copy(
                a,
                tile_slice(resident_l1, (self.row_capacity, INPUT_PROJ_L0_K), (0, ks))[
                    0 : self.row_count, None
                ],
            )
            mem_copy(b, tile_slice(weight_l1, (PROJ_TILE_N, INPUT_PROJ_L0_K), (0, ks)))
            matmul(accumulator, a, b, init=ks == 0)


class S6PairedLowRankStage(S4ProjectionStage):
    """Expand two contiguous heads with one K128 MMA from resident Fa."""

    def __init__(self, rows, heads):
        # 准备低秩投影的中间结果和第二级权重。
        self.row_count = rows
        self.row_capacity = PROJ_TILE_M
        self.tile_width = PROJ_TILE_N
        self.head_pairs = heads // 2
        self.pair_width = 2 * PROJ_TILE_N
        self.weight_l2_cache_ctl = 4
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.row_capacity * INPUT_PROJ_L1_K,)),
            depth=2,
            data_format="nd",
        )
        self.a_l1_shape = (rows, INPUT_PROJ_L1_K)
        self.b_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((PROJ_TILE_N, INPUT_PROJ_L1_K)),
            depth=2,
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((self.row_capacity * INPUT_PROJ_L0_K,)),
            depth=2,
            data_format="nd",
        )
        self.l0a_shape = (rows, INPUT_PROJ_L0_K)
        self.l0c_shape = (rows, HEAD_DIM)
        # Fa and the pair use different views of the same L0B and L0C roots.
        self.l0b = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((self.pair_width * HEAD_DIM,)),
            depth=1,
            data_format="nd",
        )
        self.l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.row_capacity * self.pair_width,)),
            depth=1,
            data_format="nd",
        )
        self.fa_l1 = from_tensor(
            Buffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.row_capacity * HEAD_DIM,)),
                data_format="nd",
            ),
            layout=make_layout((self.row_count, HEAD_DIM)),
            data_format="nz",
        )
        self.fb_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.pair_width, HEAD_DIM)),
            depth=2,
        )

    @jit
    def accumulate_panel(self, accumulator, left, right, first_k, init):
        # 将当前K分块的乘积累加到结果中。
        for ks in range(INPUT_PROJ_L1_K // INPUT_PROJ_L0_K):
            a = from_tensor(
                self.l0a.next_write(),
                layout=make_layout(self.l0a_shape),
                data_format="nz",
            )
            b = from_tensor(
                self.l0b.next_write(),
                layout=make_layout((PROJ_TILE_N, INPUT_PROJ_L0_K)),
                data_format="nz",
            )
            mem_copy(
                a,
                tile_slice(left, (self.row_capacity, INPUT_PROJ_L0_K), (0, ks))[
                    0 : self.row_count, None
                ],
            )
            mem_copy(
                b, tile_slice(right, (PROJ_TILE_N, INPUT_PROJ_L0_K), (0, first_k + ks))
            )
            matmul(accumulator, a, b, init=init and ks == 0)

    @jit
    def preload_fb(self, weight, pair):
        # 提前载入低秩投影的第二级权重。
        mem_copy(
            self.fb_l1.next_write(),
            tile_slice(weight, (self.pair_width, HEAD_DIM), (pair, 0)),
            options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
        )

    @jit
    def project_pairs(self, output, hidden, fa_weight, fb_weight):
        # 成对计算相邻的投影分块。
        self.matmul_hidden(hidden, fa_weight, 0, hidden.shape[1] // PROJ_TILE_K)
        fa = from_tensor(
            self.l0c.next_read(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        mem_copy(self.fa_l1, fa)
        resident_a = from_tensor(
            self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format="nz"
        )
        mem_copy(resident_a, self.fa_l1)
        self.preload_fb(fb_weight, 0)
        for pair in range(self.head_pairs):
            weight = self.fb_l1.next_read()
            if pair + 1 < self.head_pairs:
                self.preload_fb(fb_weight, pair + 1)
            b = from_tensor(
                self.l0b.next_write(),
                layout=make_layout((self.pair_width, HEAD_DIM)),
                data_format="nz",
            )
            c = from_tensor(
                self.l0c.next_write(),
                layout=make_layout((self.row_count, self.pair_width)),
                data_format="nz",
            )
            mem_copy(b, weight)
            matmul(c, resident_a, b, init=True)
            result = from_tensor(
                self.l0c.next_read(),
                layout=make_layout((self.row_count, self.pair_width)),
                data_format="nz",
            )
            mem_copy(
                tile_slice(output, (self.row_count, self.pair_width), (0, pair)), result
            )


class _S4BetaProjectionOps:
    """共享 Beta 投影的 NZ 缓冲区分配和矩阵乘法。"""

    def __init__(self, rows, width):
        # K128 数据面板使完整的 N32 NZ 权重和两个 A 槽位
        # 能放入与现有 DynamicBetaStage 相同的 L1 容量预算。
        self.row_count = rows
        self.row_capacity = 128
        self.tile_width = width
        self.row_block = rows // 2
        self.weight_l2_cache_ctl = 0
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((128 * 128,)),
            depth=2,
            data_format="nd",
        )
        # 每个输入行块沿隐藏维分段，L1 中的逻辑形状保留真实行数。
        self.a_l1_shape = (rows, 128)
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((128 * 64,)),
            depth=2,
            data_format="nd",
        )
        self.l0a_shape = (rows, 64)
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((width, 64)), depth=2
        )
        self.l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((128 * width,)),
            depth=2,
            data_format="nd",
        )
        self.l0c_shape = (rows, width)

    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles):
        # 沿隐藏维遍历输入与权重，累加当前投影块。
        accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        resident = Buffer(
            MemLoc.L1,
            weight_gm.dtype,
            weight_gm.layout,
            physical_layout=weight_gm.physical_layout,
        )
        copy_weight_with_policy(resident, weight_gm, self.weight_l2_cache_ctl)
        for kc in range(k_tiles):
            left = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                left,
                tile_slice(
                    hidden_gm,
                    make_tiler((self.row_count, 128), alignment=(16, 16)),
                    (0, kc),
                ),
            )
            for ks in range(2):
                a = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout(self.l0a_shape),
                    data_format="nz",
                )
                # 切换权重槽时保留当前输入，累加结果按相应输出列写入。
                b = self.l0b.next_write()
                mem_copy(
                    a,
                    tile_slice(left, (self.row_capacity, 64), (0, ks))[
                        0 : self.row_count, None
                    ],
                )
                mem_copy(
                    b, tile_slice(resident, (self.tile_width, 64), (0, kc * 2 + ks))
                )
                matmul(accumulator, a, b, init=kc == 0 and ks == 0)


class S4BetaProjectionStage(_S4BetaProjectionOps, S4ProjectionStage):
    """保留完整的 NZ beta 分配及其 head 维度的物理填充。"""


class S4LowRankStage(LowRankDecayStage):
    """融合 Fa/Fb，严格限定逻辑行范围，并保留 Fa 到 BF16 的舍入。"""

    @jit
    def project(self, decay, x, wa, wb, k_tiles, subblock):
        # 衔接低秩投影的两个阶段。
        stage = self.projection_stage
        stage.matmul_hidden(x, wa, 0, k_tiles)
        result = from_tensor(
            stage.l0c.next_read(), layout=make_layout(stage.l0c_shape), data_format="nz"
        )
        mem_copy(self.fa_l1, result)
        for head in range(self.num_heads):
            copy_weight_with_policy(
                self.fb_l1,
                tile_slice(wb, (HEAD_DIM, HEAD_DIM), (head, 0)),
                stage.weight_l2_cache_ctl,
            )
            stage.matmul_resident(self.fa_l1, self.fb_l1)
            stage.publish_result(
                decay[0 : stage.row_count, head * HEAD_DIM : (head + 1) * HEAD_DIM]
            )
            vec_sync_all()


class SequenceProjectionStage:
    """共用 Cube 投影，支持 BF16 输出和 FP32 原始 QKV。"""

    def __init__(self, out_width=128):
        # 配置投影分块和矩阵乘所需的片上资源。
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((128 * 128,)),
            depth=2,
            data_format="nd",
        )
        self.b_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((out_width, 128)), depth=2
        )
        # 两级缓冲分别按搬运宽度和矩阵乘宽度准备，避免将整段 L1 数据同时展开到 L0。
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((128 * 128,)),
            depth=2,
            data_format="nd",
        )
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((128, 128)), depth=2
        )
        self.l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((128 * 128,)),
            depth=1,
            data_format="nd",
        )

    @jit
    def project_half(self, c, x, weight, column, begin_k, end_k, resident=False):
        for k_tile_idx in range(begin_k, end_k):
            input_l1 = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout((32, 128)),
                data_format="nz",
            )
            mem_copy(input_l1, tile_slice(x, (32, 128), (0, k_tile_idx)))
            if const_expr(resident):
                weight_l1 = tile_slice(weight, (128, 128), (0, k_tile_idx - begin_k))
            else:
                weight_l1 = from_tensor(
                    self.b_l1.next_write(),
                    layout=make_layout((128, 128)),
                    data_format="nz",
                )
                mem_copy(
                    weight_l1, tile_slice(weight, (128, 128), (column, k_tile_idx))
                )
            input_l0a = from_tensor(
                self.l0a.next_write(),
                layout=make_layout((32, 128)),
                data_format="nz",
            )
            weight_l0b = self.l0b.next_write()
            mem_copy(input_l0a, input_l1)
            mem_copy(weight_l0b, weight_l1)
            matmul(c, input_l0a, weight_l0b, init=k_tile_idx == 0)

    @jit
    def project_half160(self, c, x, weight, column, begin_k, end_k, resident=False):
        for kt in range(begin_k, end_k):
            left = from_tensor(
                self.a_l1.next_write(), layout=make_layout((32, 128)), data_format="nz"
            )
            mem_copy(left, tile_slice(x, (32, 128), (0, kt)))
            if const_expr(resident):
                right = tile_slice(weight, (160, 128), (0, kt - begin_k))
            else:
                right = self.b_l1.next_write()
                mem_copy(right, tile_slice(weight, (160, 128), (column, kt)))
            # K64 双缓冲，单槽不超过 32 KiB。
            for ks in range(2):
                a = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout((32, 64)),
                    data_format="nz",
                )
                b = from_tensor(
                    self.l0b.next_write(),
                    layout=make_layout((160, 64)),
                    data_format="nz",
                )
                mem_copy(a, tile_slice(left, (32, 64), (0, ks)))
                mem_copy(b, tile_slice(right, (160, 64), (0, ks)))
                matmul(c, a, b, init=kt == 0 and ks == 0)

    @jit
    def project_tile(self, out, x, weight, row, column, tile_rows=128):
        # 计算指定行列位置的投影块。
        c = from_tensor(
            self.l0c.next_write(),
            layout=make_layout((tile_rows, 128)),
            data_format="nz",
        )
        for k_tile_idx in range(x.shape[1] // 128):
            input_l1 = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout((tile_rows, 128)),
                data_format="nz",
            )
            weight_l1 = self.b_l1.next_write()
            mem_copy(input_l1, tile_slice(x, (tile_rows, 128), (row, k_tile_idx)))
            mem_copy(weight_l1, tile_slice(weight, (128, 128), (column, k_tile_idx)))
            input_l0a = from_tensor(
                self.l0a.next_write(),
                layout=make_layout((tile_rows, 128)),
                data_format="nz",
            )
            weight_l0b = self.l0b.next_write()
            mem_copy(input_l0a, input_l1)
            mem_copy(weight_l0b, weight_l1)
            matmul(c, input_l0a, weight_l0b, init=k_tile_idx == 0)
        mem_copy(tile_slice(out, (tile_rows, 128), (row, column)), c)

    @jit
    def project_valid_tile(self, out, x, weight, row, column, count):
        """在 128 行的物理槽内缩小尾块的矩阵乘，权重和 K 轴遍历顺序保持不变。"""
        remaining = count - row * PROJ_TILE_M
        if remaining <= 32:
            self.project_tile(out, x, weight, row * 4, column, 32)
        elif remaining <= 64:
            self.project_tile(out, x, weight, row * 2, column, 64)
        else:
            self.project_tile(out, x, weight, row, column)

    @jit
    def project_direct_tile(self, out, x, weight, row, column, count, tile_rows=128):
        # 计算指定行列位置的投影块。
        c = from_tensor(
            self.l0c.next_write(),
            layout=make_layout((tile_rows, 128)),
            data_format="nz",
        )
        for k_tile_idx in range(x.shape[1] // 128):
            input_l1 = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout((tile_rows, 128)),
                data_format="nz",
            )
            weight_l1 = self.b_l1.next_write()
            mem_copy(input_l1, tile_slice(x, (tile_rows, 128), (row, k_tile_idx)))
            mem_copy(weight_l1, tile_slice(weight, (128, 128), (column, k_tile_idx)))
            input_l0a = from_tensor(
                self.l0a.next_write(),
                layout=make_layout((tile_rows, 128)),
                data_format="nz",
            )
            weight_l0b = self.l0b.next_write()
            mem_copy(input_l0a, input_l1)
            mem_copy(weight_l0b, weight_l1)
            matmul(c, input_l0a, weight_l0b, init=k_tile_idx == 0)
        first_out = row * tile_rows
        valid = min(tile_rows, count - first_out)
        mem_copy(
            out[first_out : first_out + valid, column * 128 : column * 128 + 128],
            c[0:valid, None],
        )

    @jit
    def project_direct_valid(self, out, x, weight, row, column, count):
        """在 128 行的物理槽内缩小尾块的矩阵乘，权重和 K 轴遍历顺序保持不变。"""
        remaining = count - row * PROJ_TILE_M
        if remaining <= 32:
            self.project_direct_tile(out, x, weight, row * 4, column, count, 32)
        elif remaining <= 64:
            self.project_direct_tile(out, x, weight, row * 2, column, count, 64)
        else:
            self.project_direct_tile(out, x, weight, row, column, count)

    @jit
    def project(self, out, x, weight):
        # 按行列分块计算投影并写出有效结果。
        columns = weight.shape[0] // 128
        for task in range(
            get_block_idx(), x.shape[0] // 128 * columns, get_block_num()
        ):
            self.project_tile(out, x, weight, task // columns, task % columns)


class _TailMaskedProjection384(_Core32Projection384):
    def __init__(self, rows, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        # 允许末块仅写回有效行。
        super().__init__(rows, input_l2_cache_ctl, weight_l2_cache_ctl)
        self.allow_tail = True

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        # 沿隐藏维累加三个相邻的输出分块。
        for kc_idx in range(k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K):
            a_l1_slot = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            # 用总行数减掉已处理行数，尾块不足一个完整分块时只搬入剩余行。
            valid_rows = hidden_gm.shape[0] - m_group * self.rows
            if valid_rows > self.rows:
                valid_rows = self.rows
            mem_copy(
                a_l1_slot[0:valid_rows, None],
                hidden_gm[
                    m_group * self.rows : m_group * self.rows + valid_rows,
                    kc_idx * INPUT_PROJ_L1_K : (kc_idx + 1) * INPUT_PROJ_L1_K,
                ],
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            b_l1_slot = self.b_l1.next_write()
            self._copy_projection_weight(
                b_l1_slot,
                tile_slice(
                    weight_gm, (3 * PROJ_TILE_N, INPUT_PROJ_L1_K), (n_macro, kc_idx)
                ),
            )
            # 输入行可能不满，但 K 维仍需完整归约，三个输出分块使用同一有效行范围。
            for ks_idx in range(INPUT_PROJ_L1_K // INPUT_PROJ_L0_K):
                l0a_slot = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout(self.l0a_shape),
                    data_format="nz",
                )
                l0a_slot_source_4 = tile_slice(
                    a_l1_slot, (128, 128), (0, ks_idx * INPUT_PROJ_L0_K // 128)
                )[0 : self.rows, None]
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_4.shape))]
                mem_copy(l0a_slot, l0a_slot_source_4)
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_11 = tile_slice(
                    b_l1_slot, (PROJ_TILE_N, INPUT_PROJ_L0_K), (0, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_11.shape))]
                mem_copy(l0b_slot, l0b_slot_source_11)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                # 所有归约分块已消费后再发布结果，避免向量侧看到部分和。
                if (
                    kc_idx == k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K - 1
                    and ks_idx == INPUT_PROJ_L1_K // INPUT_PROJ_L0_K - 1
                ):
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_12 = tile_slice(
                    b_l1_slot, (PROJ_TILE_N, INPUT_PROJ_L0_K), (1, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_12.shape))]
                mem_copy(l0b_slot, l0b_slot_source_12)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K - 1
                    and ks_idx == INPUT_PROJ_L1_K // INPUT_PROJ_L0_K - 1
                ):
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_13 = tile_slice(
                    b_l1_slot, (PROJ_TILE_N, INPUT_PROJ_L0_K), (2, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_13.shape))]
                mem_copy(l0b_slot, l0b_slot_source_13)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * PROJ_TILE_K // INPUT_PROJ_L1_K - 1
                    and ks_idx == INPUT_PROJ_L1_K // INPUT_PROJ_L0_K - 1
                ):
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))


class GateDecayProjectionStage:
    """为门控 head 3～5 和 decay Fa 共享一次 hidden 的 K128 遍历。"""

    def __init__(self, input_l2_cache_ctl: int = 0, weight_l2_cache_ctl: int = 0):
        # 配置投影分块和矩阵乘所需的片上资源。
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((PROJ_TILE_M, PROJ_TILE_K)), depth=2
        )
        self.a_l1_shape = (PROJ_TILE_M, PROJ_TILE_K)
        self.g_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((3 * PROJ_TILE_N, PROJ_TILE_K)),
            depth=2,
        )
        self.fa_weight_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((HEAD_DIM, PROJ_TILE_K)), depth=2
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((PROJ_TILE_M, PROJ_TILE_K)),
            depth=2,
        )
        self.l0a_shape = (PROJ_TILE_M, PROJ_TILE_K)
        self.l0b = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((PROJ_TILE_N, PROJ_TILE_K)),
            depth=2,
        )
        self.l0c0 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((PROJ_TILE_M, PROJ_TILE_N)), depth=1
        ).next_write()
        self.l0c1 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((PROJ_TILE_M, PROJ_TILE_N)), depth=1
        ).next_write()
        # 第三个输出块单独累加，后续可与前两块按不同用途发布。
        self.l0c2 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((PROJ_TILE_M, PROJ_TILE_N)), depth=1
        ).next_write()
        self.l0c_fa = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((PROJ_TILE_M, HEAD_DIM)), depth=1
        ).next_write()
        self.fa_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((PROJ_TILE_M, HEAD_DIM)), depth=1
        ).next_write()
        self.fb_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((HEAD_DIM, HEAD_DIM)), depth=1
        ).next_write()

    @jit
    def matmul_hidden3_fa(
        self, hidden_gm, gate_weight_gm, fa_weight_gm, m_group, k_tiles
    ):
        # 在主投影分块计算中处理低秩中间结果Fa。
        for k_idx in range(k_tiles):
            a_l1_slot = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                a_l1_slot,
                tile_slice(hidden_gm, (PROJ_TILE_M, PROJ_TILE_K), (m_group, k_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            g_l1_slot = self.g_l1.next_write()
            mem_copy(
                g_l1_slot,
                tile_slice(gate_weight_gm, (3 * PROJ_TILE_N, PROJ_TILE_K), (1, k_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
            )
            fa_weight_l1_slot = self.fa_weight_l1.next_write()
            mem_copy(
                fa_weight_l1_slot,
                tile_slice(fa_weight_gm, (HEAD_DIM, PROJ_TILE_K), (0, k_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
            )
            l0a_slot = from_tensor(
                self.l0a.next_write(),
                layout=make_layout(self.l0a_shape),
                data_format="nz",
            )
            l0a_slot = l0a_slot[tuple(map(slice, a_l1_slot.shape))]
            mem_copy(l0a_slot, a_l1_slot)
            # 沿用当前输入块切换到下一组权重，减少重复读取隐藏状态。
            l0b_slot = self.l0b.next_write()
            l0b_slot_source_2 = tile_slice(
                g_l1_slot, (PROJ_TILE_N, PROJ_TILE_K), (0, 0)
            )
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_2.shape))]
            mem_copy(l0b_slot, l0b_slot_source_2)
            matmul(self.l0c0, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source_3 = tile_slice(
                g_l1_slot, (PROJ_TILE_N, PROJ_TILE_K), (1, 0)
            )
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_3.shape))]
            mem_copy(l0b_slot, l0b_slot_source_3)
            matmul(self.l0c1, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source_4 = tile_slice(
                g_l1_slot, (PROJ_TILE_N, PROJ_TILE_K), (2, 0)
            )
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_4.shape))]
            mem_copy(l0b_slot, l0b_slot_source_4)
            matmul(self.l0c2, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write()
            l0b_slot = l0b_slot[tuple(map(slice, fa_weight_l1_slot.shape))]
            mem_copy(l0b_slot, fa_weight_l1_slot)
            matmul(self.l0c_fa, l0a_slot, l0b_slot, init=k_idx == 0)

    @jit
    def _publish_l0c(
        self, workspace_gm, source_l0c, m_group, output_head, subblock_idx
    ):
        # 将矩阵乘累加器中的结果交给下一阶段。
        whole_tile = tile_slice(
            workspace_gm, (PROJ_TILE_M, PROJ_TILE_N), (m_group, output_head)
        )
        mem_copy(whole_tile, source_l0c)

    @jit
    def publish_gate(self, output_gate_workspace_gm, m_group, subblock_idx):
        # 写出当前门控投影块。
        self._publish_l0c(output_gate_workspace_gm, self.l0c0, m_group, 3, subblock_idx)
        self._publish_l0c(output_gate_workspace_gm, self.l0c1, m_group, 4, subblock_idx)
        self._publish_l0c(output_gate_workspace_gm, self.l0c2, m_group, 5, subblock_idx)

    @jit
    def project_fb(self, decay_workspace_gm, fb_weight_gm, m_group, subblock_idx):
        # 使用第二级权重完成低秩投影。
        mem_copy(self.fa_l1, self.l0c_fa)
        for output_head in range(TP16_HEADS):
            mem_copy(
                self.fb_l1,
                tile_slice(fb_weight_gm, (HEAD_DIM, HEAD_DIM), (output_head, 0)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
            )
            l0a_slot = from_tensor(
                self.l0a.next_write(),
                layout=make_layout(self.l0a_shape),
                data_format="nz",
            )
            l0a_slot = l0a_slot[tuple(map(slice, self.fa_l1.shape))]
            mem_copy(l0a_slot, self.fa_l1)
            l0b_slot = self.l0b.next_write()
            l0b_slot = l0b_slot[tuple(map(slice, self.fb_l1.shape))]
            mem_copy(l0b_slot, self.fb_l1)
            matmul(self.l0c_fa, l0a_slot, l0b_slot, init=True)
            self._publish_l0c(
                decay_workspace_gm, self.l0c_fa, m_group, output_head, subblock_idx
            )


class BetaZSharedStage:
    """为最后一个门控 head 和 Beta 共享一次 hidden KC 读取。"""

    def __init__(self, rows, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        # 按beta列宽配置投影分块和累加缓冲。
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.rows = rows
        self.half = rows // 2
        self.a = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((128 * 256,)),
            depth=2,
            data_format="nd",
        )
        self.a_shape = (rows, 256)
        self.z = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((128, 256)), depth=2
        )
        self.la = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((128 * 128,)),
            depth=2,
            data_format="nd",
        )
        self.la_shape = (rows, 128)
        self.lz = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((128, 128)), depth=1
        ).next_write()
        self.lb = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((16, 128)), depth=2
        )
        # 门控向量与 beta 的输出列宽不同，使用各自的累加视图。
        self.cz = from_tensor(
            RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((128 * 128,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((rows, 128)),
            data_format="nz",
        )
        self.cb = from_tensor(
            RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((128 * 16,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((rows, 16)),
            data_format="nz",
        )

    @jit
    def project(self, hidden_gm, z_weight_gm, beta_weight_gm, z_gm, beta_gm, subblock):
        # 计算辅助分支的投影结果。
        beta_l1 = Buffer(
            MemLoc.L1,
            beta_weight_gm.dtype,
            beta_weight_gm.layout,
            physical_layout=beta_weight_gm.physical_layout,
        )
        mem_copy(
            beta_l1,
            beta_weight_gm,
            options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
        )
        # 先按 L1 可容纳的归约宽度切分输入，再将每段拆到 L0 执行。
        for kc in range(hidden_gm.shape[1] // INPUT_PROJ_L1_K):
            a_slot = from_tensor(
                self.a.next_write(), layout=make_layout(self.a_shape), data_format="nz"
            )
            mem_copy(
                a_slot,
                tile_slice(hidden_gm, (128, 256), (0, kc)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            z_slot = self.z.next_write()
            mem_copy(
                z_slot,
                tile_slice(z_weight_gm, (128, 256), (5, kc)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
            )
            for ks in range(2):
                la_slot = from_tensor(
                    self.la.next_write(),
                    layout=make_layout(self.la_shape),
                    data_format="nz",
                )
                la_slot_source = tile_slice(a_slot, (128, 128), (0, ks))
                la_slot = la_slot[tuple(map(slice, la_slot_source.shape))]
                mem_copy(la_slot, la_slot_source)
                mem_copy(self.lz, tile_slice(z_slot, (128, 128), (0, ks)))
                matmul(self.cz, la_slot, self.lz, init=kc == 0 and ks == 0)
                lb_slot = self.lb.next_write()
                mem_copy(lb_slot, tile_slice(beta_l1, (16, 128), (0, kc * 2 + ks)))
                matmul(self.cb, la_slot, lb_slot, init=kc == 0 and ks == 0)
        mem_copy(z_gm[0 : self.rows, None], self.cz)
        mem_copy(beta_gm[0 : self.rows, None], self.cb)
        cube_sync_all()


class S6ProjectionStage:
    """共用 Cube 投影，支持 BF16 输出和 FP32 原始 QKV。"""

    def __init__(self, rows=128, prefetch=False):
        # 配置投影分块和矩阵乘所需的片上资源。
        self.rows = int(rows)
        # ks 控制一次矩阵乘的 K 宽度，kc 控制一次 L1 搬运的宽度，较多行会占用更多片上空间。
        self.ks = 64 if rows > 128 else 128
        self.prefetch = bool(prefetch)
        self.kc = (
            (512 if rows == 16 else 256)
            if self.prefetch
            else (512 if rows == 16 else (256 if rows > 128 else 128))
        )
        self.depth = (3 if rows <= 192 else 2) if self.prefetch else 2
        self.ahead = self.depth - 1
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.rows * self.kc,)),
            depth=self.depth,
            data_format="nd",
        )
        self.b_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((128 * self.kc,)),
            depth=self.depth,
            data_format="nd",
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((self.rows * self.ks,)),
            depth=2,
            data_format="nd",
        )
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((128, self.ks)), depth=2
        )
        self.l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.rows * 128,)),
            depth=1,
            data_format="nd",
        )

    @jit
    def preload_panel(self, x, weight, row, column, k_tile_idx):
        # 提前载入矩阵乘需要的分块。
        input_l1 = from_tensor(
            self.a_l1.next_write(),
            layout=make_layout((self.rows, self.kc)),
            data_format="nz",
        )
        weight_l1 = from_tensor(
            self.b_l1.next_write(), layout=make_layout((128, self.kc)), data_format="nz"
        )
        mem_copy(input_l1, tile_slice(x, (self.rows, self.kc), (row, k_tile_idx)))
        mem_copy(
            weight_l1,
            tile_slice(weight, (128, self.kc), (column, k_tile_idx)),
            options=copy_options(l2_cache_ctl=4),
        )

    @jit
    def project_tile(self, out, x, weight, row, column):
        # 计算指定行列位置的投影块。
        if const_expr(self.prefetch):
            c = from_tensor(
                self.l0c.next_write(),
                layout=make_layout((self.rows, 128)),
                data_format="nz",
            )
            # 先填充预取队列，使主循环从第一个 K 分块开始就能读取数据。
            for p in dsl_range(0, self.ahead, 1, unroll=self.ahead):
                self.preload_panel(x, weight, row, column, p)
            for k_tile_idx in range(x.shape[1] // self.kc):
                input_l1 = from_tensor(
                    self.a_l1.next_read(),
                    layout=make_layout((self.rows, self.kc)),
                    data_format="nz",
                )
                weight_l1 = from_tensor(
                    self.b_l1.next_read(),
                    layout=make_layout((128, self.kc)),
                    data_format="nz",
                )
                # 当前槽读出后补入未来的 K 分块，收尾阶段只读不补。
                if k_tile_idx + self.ahead < x.shape[1] // self.kc:
                    self.preload_panel(x, weight, row, column, k_tile_idx + self.ahead)
                for part in dsl_range(
                    0, self.kc // self.ks, 1, unroll=self.kc // self.ks
                ):
                    input_l0a = from_tensor(
                        self.l0a.next_write(),
                        layout=make_layout((self.rows, self.ks)),
                        data_format="nz",
                    )
                    weight_l0b = self.l0b.next_write()
                    mem_copy(
                        input_l0a, tile_slice(input_l1, (self.rows, self.ks), (0, part))
                    )
                    mem_copy(
                        weight_l0b, tile_slice(weight_l1, (128, self.ks), (0, part))
                    )
                    matmul(c, input_l0a, weight_l0b, init=k_tile_idx == 0 and part == 0)
            mem_copy(tile_slice(out, (self.rows, 128), (row, column)), c)
        else:
            c = from_tensor(
                self.l0c.next_write(),
                layout=make_layout((self.rows, 128)),
                data_format="nz",
            )
            # 关闭预取时在本轮直接搬入输入和权重，不读取预先排队的槽。
            for k_tile_idx in range(x.shape[1] // self.kc):
                input_l1 = from_tensor(
                    self.a_l1.next_write(),
                    layout=make_layout((self.rows, self.kc)),
                    data_format="nz",
                )
                weight_l1 = from_tensor(
                    self.b_l1.next_write(),
                    layout=make_layout((128, self.kc)),
                    data_format="nz",
                )
                mem_copy(
                    input_l1, tile_slice(x, (self.rows, self.kc), (row, k_tile_idx))
                )
                mem_copy(
                    weight_l1,
                    tile_slice(weight, (128, self.kc), (column, k_tile_idx)),
                    options=copy_options(l2_cache_ctl=4),
                )
                for part in dsl_range(
                    0, self.kc // self.ks, 1, unroll=self.kc // self.ks
                ):
                    input_l0a = from_tensor(
                        self.l0a.next_write(),
                        layout=make_layout((self.rows, self.ks)),
                        data_format="nz",
                    )
                    weight_l0b = self.l0b.next_write()
                    mem_copy(
                        input_l0a, tile_slice(input_l1, (self.rows, self.ks), (0, part))
                    )
                    mem_copy(
                        weight_l0b, tile_slice(weight_l1, (128, self.ks), (0, part))
                    )
                    matmul(c, input_l0a, weight_l0b, init=k_tile_idx == 0 and part == 0)
            mem_copy(tile_slice(out, (self.rows, 128), (row, column)), c)

    @jit
    def project(self, out, x, weight):
        # 按行列分块计算投影并写出有效结果。
        columns = weight.shape[0] // 128
        for task in range(
            get_block_idx(), x.shape[0] // self.rows * columns, get_block_num()
        ):
            self.project_tile(out, x, weight, task // columns, task % columns)

    @jit
    def accumulate_group(self, c, x, weight, first_head, last_head):
        # 将当前分组的贡献累加到投影结果。
        row = 0
        column = get_block_idx()
        for k_tile_idx in range(
            first_head * 128 // self.kc, last_head * 128 // self.kc
        ):
            input_l1 = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout((self.rows, self.kc)),
                data_format="nz",
            )
            weight_l1 = from_tensor(
                self.b_l1.next_write(),
                layout=make_layout((128, self.kc)),
                data_format="nz",
            )
            mem_copy(input_l1, tile_slice(x, (self.rows, self.kc), (row, k_tile_idx)))
            mem_copy(
                weight_l1,
                tile_slice(weight, (128, self.kc), (column, k_tile_idx)),
                options=copy_options(l2_cache_ctl=4),
            )
            for part in dsl_range(0, self.kc // self.ks, 1, unroll=self.kc // self.ks):
                # 从同一头组的输入和权重中取出匹配的 K 子段，继续累加当前输出。
                input_l0a = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout((self.rows, self.ks)),
                    data_format="nz",
                )
                weight_l0b = self.l0b.next_write()
                mem_copy(
                    input_l0a, tile_slice(input_l1, (self.rows, self.ks), (0, part))
                )
                mem_copy(weight_l0b, tile_slice(weight_l1, (128, self.ks), (0, part)))
                matmul(c, input_l0a, weight_l0b, init=k_tile_idx == 0 and part == 0)


class S6B1PrefetchProjectionStage(S6ProjectionStage):
    """共用 Cube 投影，支持 BF16 输出和 FP32 原始 QKV。"""

    def __init__(self, rows=128):
        # 配置投影分块和矩阵乘所需的片上资源。
        self.rows = int(rows)
        self.ks = 64 if rows > 128 else 128
        self.kc = 512 if rows == 16 else (256 if rows > 128 else 128)
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.rows * self.kc,)),
            depth=3,
            data_format="nd",
        )
        self.b_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((128 * self.kc,)),
            depth=3,
            data_format="nd",
        )
        # L0 只需保留本次矩阵乘使用的归约段，下一段通过缓冲槽轮换送入。
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((self.rows * self.ks,)),
            depth=2,
            data_format="nd",
        )
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((128, self.ks)), depth=2
        )
        self.l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.rows * 128,)),
            depth=1,
            data_format="nd",
        )

    @jit
    def project_tile(self, out, x, weight, row, column):
        # 计算指定行列位置的投影块。
        c = from_tensor(
            self.l0c.next_write(),
            layout=make_layout((self.rows, 128)),
            data_format="nz",
        )
        self.preload_panel(x, weight, row, column, 0)
        if x.shape[1] // self.kc > 1:
            self.preload_panel(x, weight, row, column, 1)
        for k_tile_idx in range(x.shape[1] // self.kc):
            # 按预取顺序取出输入与权重，避免将不同 K 分块配对。
            input_l1 = from_tensor(
                self.a_l1.next_read(),
                layout=make_layout((self.rows, self.kc)),
                data_format="nz",
            )
            weight_l1 = from_tensor(
                self.b_l1.next_read(),
                layout=make_layout((128, self.kc)),
                data_format="nz",
            )
            if k_tile_idx + 2 < x.shape[1] // self.kc:
                self.preload_panel(x, weight, row, column, k_tile_idx + 2)
            for part in dsl_range(0, self.kc // self.ks, 1, unroll=self.kc // self.ks):
                input_l0a = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout((self.rows, self.ks)),
                    data_format="nz",
                )
                weight_l0b = self.l0b.next_write()
                mem_copy(
                    input_l0a, tile_slice(input_l1, (self.rows, self.ks), (0, part))
                )
                mem_copy(weight_l0b, tile_slice(weight_l1, (128, self.ks), (0, part)))
                matmul(c, input_l0a, weight_l0b, init=k_tile_idx == 0 and part == 0)
        mem_copy(tile_slice(out, (self.rows, 128), (row, column)), c)

    @jit
    def accumulate_group(self, c, x, weight, first_head, last_head):
        # 将当前分组的贡献累加到投影结果。
        row = 0
        column = get_block_idx()
        if first_head < last_head:
            self.preload_panel(x, weight, row, column, first_head * 128 // self.kc)
            if first_head * 128 // self.kc + 1 < last_head * 128 // self.kc:
                self.preload_panel(
                    x, weight, row, column, first_head * 128 // self.kc + 1
                )
        for k_tile_idx in range(
            first_head * 128 // self.kc, last_head * 128 // self.kc
        ):
            input_l1 = from_tensor(
                self.a_l1.next_read(),
                layout=make_layout((self.rows, self.kc)),
                data_format="nz",
            )
            weight_l1 = from_tensor(
                self.b_l1.next_read(),
                layout=make_layout((128, self.kc)),
                data_format="nz",
            )
            if k_tile_idx + 2 < last_head * 128 // self.kc:
                self.preload_panel(x, weight, row, column, k_tile_idx + 2)
            for part in dsl_range(0, self.kc // self.ks, 1, unroll=self.kc // self.ks):
                input_l0a = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout((self.rows, self.ks)),
                    data_format="nz",
                )
                weight_l0b = self.l0b.next_write()
                mem_copy(
                    input_l0a, tile_slice(input_l1, (self.rows, self.ks), (0, part))
                )
                mem_copy(weight_l0b, tile_slice(weight_l1, (128, self.ks), (0, part)))
                matmul(c, input_l0a, weight_l0b, init=k_tile_idx == 0 and part == 0)


class S6B1WideAuxiliary:
    """Keep exact BF16 FA in L1; publish two FB/GB heads per instruction."""

    def __init__(self):
        # L1分别暂存输入与权重，L0A、L0B按归约分块送入矩阵乘，L0C保存累加值。
        self.input_l1_buffer = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((16 * 512,)),
            depth=3,
            data_format="nd",
        )
        self.weight_l1_buffer = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((128 * 512,)),
            depth=3,
            data_format="nd",
        )
        self.fa = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((16, 128)), depth=1
        ).next_write()
        self.input_l0a_buffer = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((16 * 128,)),
            depth=2,
            data_format="nd",
        )
        self.weight_l0b_buffer = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((256 * 128,)),
            depth=1,
            data_format="nd",
        )
        self.accumulator_l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((16 * 512,)),
            depth=1,
            data_format="nd",
        )

    @jit
    def preload_hidden(self, x, wa, k_tile_idx):
        # 将隐藏状态分块提前搬入片上缓冲区。
        input_l1 = from_tensor(
            self.input_l1_buffer.next_write(),
            layout=make_layout((16, 512)),
            data_format="nz",
        )
        weight_l1 = from_tensor(
            self.weight_l1_buffer.next_write(),
            layout=make_layout((128, 512)),
            data_format="nz",
        )
        mem_copy(input_l1, tile_slice(x, (16, 512), (0, k_tile_idx)))
        mem_copy(
            weight_l1,
            tile_slice(wa, (128, 512), (0, k_tile_idx)),
            options=copy_options(l2_cache_ctl=4),
        )

    @jit
    def preload_fb(self, wb, first, pair):
        # 提前载入低秩投影的第二级权重。
        weight_l1 = from_tensor(
            self.weight_l1_buffer.next_write(),
            layout=make_layout((512, 128)),
            data_format="nz",
        )
        mem_copy(
            weight_l1,
            tile_slice(wb, (512, 128), (first // 4 + pair, 0)),
            options=copy_options(l2_cache_ctl=4),
        )

    @jit
    def project(self, target, x, wa, wb, first, count, cache, write_cache):
        # 计算辅助分支的投影结果。
        c = from_tensor(
            self.accumulator_l0c.next_write(),
            layout=make_layout((16, 128)),
            data_format="nz",
        )
        self.preload_hidden(x, wa, 0)
        self.preload_hidden(x, wa, 1)
        for k_tile_idx in range(8):
            input_l1 = from_tensor(
                self.input_l1_buffer.next_read(),
                layout=make_layout((16, 512)),
                data_format="nz",
            )
            weight_l1 = from_tensor(
                self.weight_l1_buffer.next_read(),
                layout=make_layout((128, 512)),
                data_format="nz",
            )
            # 流水领先两块，接近尾部时停止补充新输入，继续消费已有分块。
            if k_tile_idx + 2 < 8:
                self.preload_hidden(x, wa, k_tile_idx + 2)
            for part in dsl_range(0, 4, 1, unroll=4):
                input_l0a = from_tensor(
                    self.input_l0a_buffer.next_write(),
                    layout=make_layout((16, 128)),
                    data_format="nz",
                )
                weight_l0b = from_tensor(
                    self.weight_l0b_buffer.next_write(),
                    layout=make_layout((128, 128)),
                    data_format="nz",
                )
                mem_copy(input_l0a, tile_slice(input_l1, (16, 128), (0, part)))
                mem_copy(weight_l0b, tile_slice(weight_l1, (128, 128), (0, part)))
                matmul(c, input_l0a, weight_l0b, init=k_tile_idx == 0 and part == 0)
        mem_copy(self.fa, c)
        if write_cache:
            mem_copy(cache, c)
        self.preload_fb(wb, first, 0)
        if count // 4 > 1:
            self.preload_fb(wb, first, 1)
        # 第二级投影成对推进，每对权重复用第一级生成的中间结果。
        for pair in range(count // 4):
            weight_l1 = from_tensor(
                self.weight_l1_buffer.next_read(),
                layout=make_layout((512, 128)),
                data_format="nz",
            )
            if pair + 2 < count // 4:
                self.preload_fb(wb, first, pair + 2)
            c = from_tensor(
                self.accumulator_l0c.next_write(),
                layout=make_layout((16, 512)),
                data_format="nz",
            )
            for part in dsl_range(0, 2, 1, unroll=2):
                input_l0a = from_tensor(
                    self.input_l0a_buffer.next_write(),
                    layout=make_layout((16, 64)),
                    data_format="nz",
                )
                weight_l0b = from_tensor(
                    self.weight_l0b_buffer.next_write(),
                    layout=make_layout((512, 64)),
                    data_format="nz",
                )
                mem_copy(input_l0a, tile_slice(self.fa, (16, 64), (0, part)))
                mem_copy(weight_l0b, tile_slice(weight_l1, (512, 64), (0, part)))
                matmul(c, input_l0a, weight_l0b, init=part == 0)
            mem_copy(
                target[0:16, (first + pair * 4) * 128 : (first + pair * 4 + 4) * 128], c
            )


class S6B1QKVTile:
    """B1-only QKV tile; independent of the output-projection scratch."""

    def __init__(self):
        # 配置投影分块和矩阵乘所需的片上资源。
        self.rows, self.n, self.kc, self.ks = 16, 256, 128, 64
        # L1分别暂存输入与权重，L0A、L0B按归约分块送入矩阵乘，L0C保存累加值。
        self.input_l1_buffer = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((16 * self.kc,)),
            depth=7,
            data_format="nd",
        )
        self.weight_l1_buffer = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((self.n, self.kc)), depth=7
        )
        self.input_l0a_buffer = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((16 * self.ks,)),
            depth=2,
            data_format="nd",
        )
        self.weight_l0b_buffer = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((self.n, self.ks)), depth=2
        )
        self.accumulator_l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((16 * self.n,)),
            depth=1,
            data_format="nd",
        )

    @jit
    def preload(self, x, w, column, k_tile_idx, weight_cache_ctl):
        # 提前载入当前投影依赖的数据。
        input_l1 = from_tensor(
            self.input_l1_buffer.next_write(),
            layout=make_layout((16, self.kc)),
            data_format="nz",
        )
        weight_l1 = self.weight_l1_buffer.next_write()
        mem_copy(input_l1, tile_slice(x, (16, self.kc), (0, k_tile_idx)))
        mem_copy(
            weight_l1,
            tile_slice(w, (self.n, self.kc), (column, k_tile_idx)),
            options=copy_options(l2_cache_ctl=weight_cache_ctl),
        )

    @jit
    def project_tile(self, out, x, w, row, column, weight_cache_ctl):
        # 计算指定行列位置的投影块。
        c = from_tensor(
            self.accumulator_l0c.next_write(),
            layout=make_layout((16, self.n)),
            data_format="nz",
        )
        self.preload(x, w, column, 0, weight_cache_ctl)
        self.preload(x, w, column, 1, weight_cache_ctl)
        self.preload(x, w, column, 2, weight_cache_ctl)
        self.preload(x, w, column, 3, weight_cache_ctl)
        self.preload(x, w, column, 4, weight_cache_ctl)
        self.preload(x, w, column, 5, weight_cache_ctl)
        for k_tile_idx in range(4096 // self.kc):
            # 消费已经预取的 L1 分块，在 L0 按更窄的归约宽度完成矩阵乘。
            input_l1 = from_tensor(
                self.input_l1_buffer.next_read(),
                layout=make_layout((16, self.kc)),
                data_format="nz",
            )
            weight_l1 = self.weight_l1_buffer.next_read()
            if k_tile_idx + 6 < 4096 // self.kc:
                self.preload(x, w, column, k_tile_idx + 6, weight_cache_ctl)
            for part in dsl_range(0, self.kc // self.ks, 1, unroll=self.kc // self.ks):
                input_l0a = from_tensor(
                    self.input_l0a_buffer.next_write(),
                    layout=make_layout((16, self.ks)),
                    data_format="nz",
                )
                weight_l0b = self.weight_l0b_buffer.next_write()
                mem_copy(input_l0a, tile_slice(input_l1, (16, self.ks), (0, part)))
                mem_copy(
                    weight_l0b, tile_slice(weight_l1, (self.n, self.ks), (0, part))
                )
                matmul(c, input_l0a, weight_l0b, init=k_tile_idx == 0 and part == 0)
        mem_copy(tile_slice(out, (16, self.n), (0, column)), c)


class ExperimentalCubeTile:
    def __init__(
        self,
        m,
        n,
        kc,
        k0,
        input_l1_depth=2,
        weight_l1_depth=2,
        l0a_depth=2,
        l0b_depth=2,
        l0c_depth=1,
        prefetch=True,
        cache=4,
    ):
        # kc和k0分别是L1搬运与L0矩阵乘的归约宽度，深度按各级容量单独校验。
        self.m, self.n, self.kc, self.k0 = (m, n, kc, k0)
        self.input_l1_depth, self.weight_l1_depth, self.prefetch, self.cache = (
            input_l1_depth,
            weight_l1_depth,
            prefetch,
            cache,
        )
        row_alignment = 16
        self.physical_rows = (m + row_alignment - 1) // row_alignment * row_alignment
        capacity = self.physical_rows
        assert 4096 % kc == 0 and kc % k0 == 0
        assert 2 * kc * (capacity * input_l1_depth + n * weight_l1_depth) <= 512 * 1024
        assert (
            2 * capacity * k0 * l0a_depth <= 64 * 1024
            and 2 * n * k0 * l0b_depth <= 64 * 1024
        )
        assert 4 * capacity * n * l0c_depth <= 256 * 1024
        # L1分别暂存输入与权重，L0A、L0B按归约分块送入矩阵乘，L0C保存累加值。
        self.input_l1_buffer = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((capacity * kc,)),
            depth=input_l1_depth,
            data_format="nd",
        )
        self.weight_l1_buffer = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((n * kc,)),
            depth=weight_l1_depth,
            data_format="nd",
        )
        self.input_l0a_buffer = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((capacity * k0,)),
            depth=l0a_depth,
            data_format="nd",
        )
        self.weight_l0b_buffer = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((n, k0)), depth=l0b_depth
        )
        self.accumulator_l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((capacity * n,)),
            depth=l0c_depth,
            data_format="nd",
        )

    @jit
    def load_a(self, x, row, k_tile_idx):
        # 将输入矩阵的当前行块与K分块搬入L1。
        input_l1 = from_tensor(
            self.input_l1_buffer.next_write(),
            layout=make_layout((self.m, self.kc)),
            data_format="nz",
        )
        if const_expr(self.m != self.physical_rows):
            begin = row * self.m
            first_k = k_tile_idx * self.kc
            mem_copy(input_l1, x[begin : begin + self.m, first_k : first_k + self.kc])
        else:
            mem_copy(input_l1, tile_slice(x, (self.m, self.kc), (row, k_tile_idx)))

    @jit
    def load_b(self, w, column_idx, k_tile_idx):
        # 将权重矩阵的当前列块与K分块搬入L1。
        weight_l1 = from_tensor(
            self.weight_l1_buffer.next_write(),
            layout=make_layout((self.n, self.kc)),
            data_format="nz",
        )
        mem_copy(
            weight_l1,
            tile_slice(w, (self.n, self.kc), (column_idx, k_tile_idx)),
            options=copy_options(l2_cache_ctl=self.cache),
        )

    @jit
    def project_tile(self, out, x, w, row, column_idx, store_live_rows=False):
        # 计算指定行列位置的投影块。
        accumulator = from_tensor(
            self.accumulator_l0c.next_write(),
            layout=make_layout((self.m, self.n)),
            data_format="nz",
        )
        self.accumulate_tile(
            accumulator, x, w, row, column_idx, 0, x.shape[1] // self.kc
        )
        if const_expr(store_live_rows):
            mem_copy(
                out[0 : out.shape[0], column_idx * self.n : (column_idx + 1) * self.n],
                accumulator[0 : out.shape[0], None],
            )
        else:
            mem_copy(tile_slice(out, (self.m, self.n), (row, column_idx)), accumulator)

    @jit
    def accumulate_tile(self, accumulator, x, w, row, column_idx, first, last):
        # 按预取深度准备L1数据，再逐个L0分块累加。
        # 输入和权重的缓冲深度可以不同，各自预装深度减一块，留出轮转空间。
        if const_expr(self.prefetch):
            for p in dsl_range(
                0, self.input_l1_depth - 1, 1, unroll=max(1, self.input_l1_depth - 1)
            ):
                self.load_a(x, row, first + p)
            for p in dsl_range(
                0, self.weight_l1_depth - 1, 1, unroll=max(1, self.weight_l1_depth - 1)
            ):
                self.load_b(w, column_idx, first + p)
        for k_tile_idx in range(first, last):
            # 深度为一时没有空闲槽预取，当前分块要在使用前直接装载。
            if const_expr(not self.prefetch or self.input_l1_depth == 1):
                self.load_a(x, row, k_tile_idx)
            if const_expr(not self.prefetch or self.weight_l1_depth == 1):
                self.load_b(w, column_idx, k_tile_idx)
            input_l1 = from_tensor(
                self.input_l1_buffer.next_read(),
                layout=make_layout((self.m, self.kc)),
                data_format="nz",
            )
            weight_l1 = from_tensor(
                self.weight_l1_buffer.next_read(),
                layout=make_layout((self.n, self.kc)),
                data_format="nz",
            )
            # 两个队列按各自领先距离补充数据，不能共用同一个下一块索引。
            if const_expr(self.prefetch and self.input_l1_depth > 1):
                if k_tile_idx + self.input_l1_depth - 1 < last:
                    self.load_a(x, row, k_tile_idx + self.input_l1_depth - 1)
            if const_expr(self.prefetch and self.weight_l1_depth > 1):
                if k_tile_idx + self.weight_l1_depth - 1 < last:
                    self.load_b(w, column_idx, k_tile_idx + self.weight_l1_depth - 1)
            # 一个 L1 分块包含多个 L0 分块，只有整个归约区间的第一段需要清空累加器。
            for p in dsl_range(0, self.kc // self.k0, 1, unroll=self.kc // self.k0):
                input_l0a = from_tensor(
                    self.input_l0a_buffer.next_write(),
                    layout=make_layout((self.m, self.k0)),
                    data_format="nz",
                )
                weight_l0b = self.weight_l0b_buffer.next_write()
                mem_copy(input_l0a, tile_slice(input_l1, (self.m, self.k0), (0, p)))
                mem_copy(weight_l0b, tile_slice(weight_l1, (self.n, self.k0), (0, p)))
                matmul(
                    accumulator, input_l0a, weight_l0b, init=k_tile_idx == 0 and p == 0
                )


class S6ExactQKV:
    def __init__(self, rows):
        # 配置投影分块和矩阵乘所需的片上资源。
        rows = int(rows)
        if rows <= 128:
            self.n = 512
            self.tile = ExperimentalCubeTile(rows, 512, 128, 32, 2, 3, 2, 2, 1, True, 4)
        else:
            self.n = 256
            self.tile = ExperimentalCubeTile(rows, 256, 128, 64, 2, 3, 2, 2, 1, True, 4)

    @jit
    def project_tile(self, out, x, w, row, head):
        # 计算指定行列位置的投影块。
        self.tile.project_tile(out, x, w, row, head * 128 // self.n)


class S6OutputTile(ExperimentalCubeTile):
    """为 N128 输出投影单独配置双缓冲搬运分块。"""

    def __init__(self, rows, mma_k, group_heads):
        # 按头组宽度和片上容量选择可用的双缓冲深度。
        row_alignment = 16
        physical_rows = (rows + row_alignment - 1) // row_alignment * row_alignment
        output_width = PROJ_TILE_N
        l1_depth = 2
        bf16_bytes = 2
        l1_capacity = 512 * 1024
        panel_row_bytes = bf16_bytes * l1_depth * (physical_rows + output_width)
        group_widths = tuple(heads * HEAD_DIM for heads in group_heads)
        for panel_k in (4 * PROJ_TILE_K, 2 * PROJ_TILE_K, PROJ_TILE_K):
            if (
                panel_k % mma_k == 0
                and panel_k * panel_row_bytes <= l1_capacity
                and all(width % panel_k == 0 for width in group_widths)
            ):
                # The base tile also validates the L0A/B/C allocation sizes.
                super().__init__(
                    rows,
                    output_width,
                    panel_k,
                    mma_k,
                    input_l1_depth=l1_depth,
                    weight_l1_depth=l1_depth,
                )
                break
        else:
            raise ValueError(
                "No double-buffered S6 output panel fits the published groups"
            )


class S6ExactOutput:
    def __init__(self, rows, group_heads):
        # 配置投影分块和矩阵乘所需的片上资源。
        rows = int(rows)
        mma_k = PROJ_TILE_K if rows <= PROJ_TILE_M else PROJ_TILE_K // 2
        self.tile = S6OutputTile(rows, mma_k, group_heads)

    @jit
    def project(self, out, x, w, store_live_rows=False):
        # 把各头结果投影回隐藏维。
        for column in range(get_block_idx(), 32, get_block_num()):
            self.tile.project_tile(out, x, w, 0, column, store_live_rows)


class BalancedWidthTile(ExperimentalCubeTile):
    @jit
    def accumulate_head128(self, x, w, row, column_idx):
        # 沿归约维累加一个头宽的投影。
        accumulator = from_tensor(
            self.accumulator_l0c.next_write(),
            layout=make_layout((self.m, 128)),
            data_format="nz",
        )
        # 单头输出固定为 128 列，先分别预装输入块和单头权重块。
        if const_expr(self.prefetch):
            for p in dsl_range(
                0, self.input_l1_depth - 1, 1, unroll=max(1, self.input_l1_depth - 1)
            ):
                self.load_a(x, row, p)
            for p in dsl_range(
                0, self.weight_l1_depth - 1, 1, unroll=max(1, self.weight_l1_depth - 1)
            ):
                self.load_b128(w, column_idx, p)
        for k_tile_idx in range(x.shape[1] // self.kc):
            if const_expr(not self.prefetch or self.input_l1_depth == 1):
                self.load_a(x, row, k_tile_idx)
            if const_expr(not self.prefetch or self.weight_l1_depth == 1):
                self.load_b128(w, column_idx, k_tile_idx)
            input_l1 = from_tensor(
                self.input_l1_buffer.next_read(),
                layout=make_layout((self.m, self.kc)),
                data_format="nz",
            )
            weight_l1 = from_tensor(
                self.weight_l1_buffer.next_read(),
                layout=make_layout((128, self.kc)),
                data_format="nz",
            )
            # 从已消费的位置向前补充各自队列，最后几轮不再发起越界预取。
            if const_expr(self.prefetch and self.input_l1_depth > 1):
                if k_tile_idx + self.input_l1_depth - 1 < x.shape[1] // self.kc:
                    self.load_a(x, row, k_tile_idx + self.input_l1_depth - 1)
            if const_expr(self.prefetch and self.weight_l1_depth > 1):
                if k_tile_idx + self.weight_l1_depth - 1 < x.shape[1] // self.kc:
                    self.load_b128(w, column_idx, k_tile_idx + self.weight_l1_depth - 1)
            # 每次矩阵乘只消费当前分块的一个 K 子段，累加器跨子段保留。
            for p in dsl_range(0, self.kc // self.k0, 1, unroll=self.kc // self.k0):
                input_l0a = from_tensor(
                    self.input_l0a_buffer.next_write(),
                    layout=make_layout((self.m, self.k0)),
                    data_format="nz",
                )
                weight_l0b = from_tensor(
                    self.weight_l0b_buffer.next_write(),
                    layout=make_layout((128, self.k0)),
                    data_format="nz",
                )
                mem_copy(input_l0a, tile_slice(input_l1, (self.m, self.k0), (0, p)))
                mem_copy(weight_l0b, tile_slice(weight_l1, (128, self.k0), (0, p)))
                matmul(
                    accumulator, input_l0a, weight_l0b, init=k_tile_idx == 0 and p == 0
                )
        return accumulator

    @jit
    def project_head128(self, out, x, w, row, column_idx):
        # 计算并写回单个头宽的投影。
        accumulator = self.accumulate_head128(x, w, row, column_idx)
        mem_copy(tile_slice(out, (self.m, PROJ_TILE_N), (row, column_idx)), accumulator)

    @jit
    def load_b128(self, w, column_idx, k_tile_idx):
        # 载入单个头宽的权重分块。
        weight_l1 = from_tensor(
            self.weight_l1_buffer.next_write(),
            layout=make_layout((128, self.kc)),
            data_format="nz",
        )
        mem_copy(
            weight_l1,
            tile_slice(w, (128, self.kc), (column_idx, k_tile_idx)),
            options=copy_options(l2_cache_ctl=self.cache),
        )


class S6HeadFlowProjection(BalancedWidthTile):
    def __init__(
        self,
        rows,
        handoff=False,
        weight_depth=3,
        shared_qk=False,
        k0=64,
        weight_panel=128,
    ):
        # 配置按头流水的分块及阶段交接方式。
        super().__init__(rows, 256, weight_panel, k0, 2, weight_depth, 2, 2, 1, True, 4)
        self.handoff = None
        if handoff:
            self.handoff = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((rows, 128)), depth=1
            )
        if shared_qk:
            self.key_b1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.n * self.kc,)),
                depth=self.weight_l1_depth,
                data_format="nd",
            )
            self.key_c0 = Buffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((self.physical_rows * self.n,)),
                data_format="nd",
            )

    @jit
    def load_key_weights(self, weight, column, panel):
        # 预取K投影权重供后续累加。
        bank = from_tensor(
            self.key_b1.next_write(),
            layout=make_layout((self.n, self.kc)),
            data_format="nz",
        )
        mem_copy(
            bank,
            tile_slice(weight, (self.n, self.kc), (column, panel)),
            options=copy_options(l2_cache_ctl=self.cache),
        )

    @jit
    def accumulate_qk(self, x, weight, query_column, key_column):
        # 累加查询和键的投影结果。
        shape = make_layout((self.m, self.n))
        query = from_tensor(
            self.accumulator_l0c.next_write(), layout=shape, data_format="nz"
        )
        key = from_tensor(self.key_c0, layout=shape, data_format="nz")
        num_panels = x.shape[1] // self.kc
        for panel in dsl_range(
            0, self.input_l1_depth - 1, 1, unroll=self.input_l1_depth - 1
        ):
            self.load_a(x, 0, panel)
        for panel in dsl_range(
            0, self.weight_l1_depth - 1, 1, unroll=self.weight_l1_depth - 1
        ):
            self.load_b(weight, query_column, panel)
            self.load_key_weights(weight, key_column, panel)
        for panel in range(num_panels):
            input_l1 = from_tensor(
                self.input_l1_buffer.next_read(),
                layout=make_layout((self.m, self.kc)),
                data_format="nz",
            )
            # Q 和 K 共用输入块，权重分别由两个队列提供，避免交错读取时混淆投影类型。
            q_weight = from_tensor(
                self.weight_l1_buffer.next_read(),
                layout=make_layout((self.n, self.kc)),
                data_format="nz",
            )
            k_weight = from_tensor(
                self.key_b1.next_read(),
                layout=make_layout((self.n, self.kc)),
                data_format="nz",
            )
            if panel + self.input_l1_depth - 1 < num_panels:
                self.load_a(x, 0, panel + self.input_l1_depth - 1)
            if panel + self.weight_l1_depth - 1 < num_panels:
                self.load_b(weight, query_column, panel + self.weight_l1_depth - 1)
                self.load_key_weights(
                    weight, key_column, panel + self.weight_l1_depth - 1
                )
            for part in dsl_range(0, self.kc // self.k0, 1, unroll=self.kc // self.k0):
                input_l0a = from_tensor(
                    self.input_l0a_buffer.next_write(),
                    layout=make_layout((self.m, self.k0)),
                    data_format="nz",
                )
                mem_copy(input_l0a, tile_slice(input_l1, (self.m, self.k0), (0, part)))
                query_b = self.weight_l0b_buffer.next_write()
                mem_copy(query_b, tile_slice(q_weight, (self.n, self.k0), (0, part)))
                matmul(query, input_l0a, query_b, init=panel == 0 and part == 0)
                key_b = self.weight_l0b_buffer.next_write()
                mem_copy(key_b, tile_slice(k_weight, (self.n, self.k0), (0, part)))
                matmul(key, input_l0a, key_b, init=panel == 0 and part == 0)
        return query, key

    @jit
    def load_tail_weight(self, weight, column, plane_column, plane_width, gap, panel):
        # 载入尾块投影权重。
        width = 3 * S6_HALF_HEAD_WIDTH
        target = from_tensor(
            self.weight_l1_buffer.next_write(),
            layout=make_layout((width, self.kc)),
            data_format="nz",
        )
        first_k = panel * self.kc
        last_k = first_k + self.kc
        policy = copy_options(l2_cache_ctl=self.cache)
        if plane_column == plane_width - HEAD_DIM:
            mem_copy(
                target[0:HEAD_DIM, None],
                weight[column : column + HEAD_DIM, first_k:last_k],
                options=policy,
            )
            next_column = column + HEAD_DIM + gap
            mem_copy(
                target[HEAD_DIM:width, None],
                weight[next_column : next_column + S6_HALF_HEAD_WIDTH, first_k:last_k],
                options=policy,
            )
        elif plane_column == plane_width - S6_HALF_HEAD_WIDTH:
            mem_copy(
                target[0:S6_HALF_HEAD_WIDTH, None],
                weight[column : column + S6_HALF_HEAD_WIDTH, first_k:last_k],
                options=policy,
            )
            # 第一段占半个头宽，第二段需要跳过列间隔，再读一个完整头宽。
            next_column = column + S6_HALF_HEAD_WIDTH + gap
            mem_copy(
                target[S6_HALF_HEAD_WIDTH:width, None],
                weight[next_column : next_column + HEAD_DIM, first_k:last_k],
                options=policy,
            )
        else:
            mem_copy(
                target, weight[column : column + width, first_k:last_k], options=policy
            )

    @jit
    def store_tail_tile(self, raw, accumulator, column, plane_column, plane_width, gap):
        # 写回尾块对应的有效输出。
        width = 3 * S6_HALF_HEAD_WIDTH
        if plane_column == plane_width - HEAD_DIM:
            mem_copy(
                raw[0 : self.m, column : column + HEAD_DIM],
                accumulator[None, 0:HEAD_DIM],
            )
            next_column = column + HEAD_DIM + gap
            mem_copy(
                raw[0 : self.m, next_column : next_column + S6_HALF_HEAD_WIDTH],
                accumulator[None, HEAD_DIM:width],
            )
        elif plane_column == plane_width - S6_HALF_HEAD_WIDTH:
            mem_copy(
                raw[0 : self.m, column : column + S6_HALF_HEAD_WIDTH],
                accumulator[None, 0:S6_HALF_HEAD_WIDTH],
            )
            next_column = column + S6_HALF_HEAD_WIDTH + gap
            mem_copy(
                raw[0 : self.m, next_column : next_column + HEAD_DIM],
                accumulator[None, S6_HALF_HEAD_WIDTH:width],
            )
        else:
            mem_copy(raw[0 : self.m, column : column + width], accumulator)

    @jit
    def accumulate_balanced_tail(self, x, weight, heads):
        # 按尾块宽度累加投影。
        # 尾部按三个半头宽度合并，列范围与整头投影不同。
        width = 3 * S6_HALF_HEAD_WIDTH
        tail_heads = heads // 4
        plane_width = tail_heads * HEAD_DIM
        gap = (heads - tail_heads) * HEAD_DIM
        task = get_block_idx() * width
        plane_column = task % plane_width
        column = task // plane_width * heads * HEAD_DIM + gap + plane_column
        accumulator = from_tensor(
            self.accumulator_l0c.next_write(),
            layout=make_layout((self.m, width)),
            data_format="nz",
        )
        panels = x.shape[1] // self.kc
        self.load_a(x, 0, 0)
        for panel in dsl_range(
            0, self.weight_l1_depth - 1, 1, unroll=self.weight_l1_depth - 1
        ):
            self.load_tail_weight(weight, column, plane_column, plane_width, gap, panel)
        for panel in range(panels):
            input_l1 = from_tensor(
                self.input_l1_buffer.next_read(),
                layout=make_layout((self.m, self.kc)),
                data_format="nz",
            )
            weight_l1 = from_tensor(
                self.weight_l1_buffer.next_read(),
                layout=make_layout((width, self.kc)),
                data_format="nz",
            )
            # 输入和权重采用不同的预取距离，各自检查剩余分块再申请写槽。
            if panel + 1 < panels:
                self.load_a(x, 0, panel + 1)
            if panel + self.weight_l1_depth - 1 < panels:
                self.load_tail_weight(
                    weight,
                    column,
                    plane_column,
                    plane_width,
                    gap,
                    panel + self.weight_l1_depth - 1,
                )
            for part in dsl_range(0, self.kc // self.k0, 1, unroll=self.kc // self.k0):
                input_l0a = from_tensor(
                    self.input_l0a_buffer.next_write(),
                    layout=make_layout((self.m, self.k0)),
                    data_format="nz",
                )
                weight_l0b = from_tensor(
                    self.weight_l0b_buffer.next_write(),
                    layout=make_layout((width, self.k0)),
                    data_format="nz",
                )
                mem_copy(input_l0a, tile_slice(input_l1, (self.m, self.k0), (0, part)))
                mem_copy(weight_l0b, tile_slice(weight_l1, (width, self.k0), (0, part)))
                matmul(
                    accumulator, input_l0a, weight_l0b, init=panel == 0 and part == 0
                )
        return accumulator, column, plane_column, plane_width, gap

    @jit
    def project_balanced_tail(self, raw, x, weight, heads):
        # 完成尾块的矩阵乘与写回。
        accumulator, column, plane_column, plane_width, gap = (
            self.accumulate_balanced_tail(x, weight, heads)
        )
        self.store_tail_tile(raw, accumulator, column, plane_column, plane_width, gap)

    @jit
    def project_onchip(self, out, x, w, row, column_idx):
        # 计算供片上后续阶段直接消费的投影。
        accumulator = from_tensor(
            self.accumulator_l0c.next_write(),
            layout=make_layout((self.m, self.n)),
            data_format="nz",
        )
        if const_expr(self.prefetch):
            for p in dsl_range(
                0, self.input_l1_depth - 1, 1, unroll=max(1, self.input_l1_depth - 1)
            ):
                self.load_a(x, row, p)
            for p in dsl_range(
                0, self.weight_l1_depth - 1, 1, unroll=max(1, self.weight_l1_depth - 1)
            ):
                self.load_b(w, column_idx, p)
        for k_tile_idx in range(x.shape[1] // self.kc):
            if const_expr(not self.prefetch or self.input_l1_depth == 1):
                self.load_a(x, row, k_tile_idx)
            if const_expr(not self.prefetch or self.weight_l1_depth == 1):
                self.load_b(w, column_idx, k_tile_idx)
            # 先取本轮需要的输入和权重，再为未来的归约分块补充预取队列。
            input_l1 = from_tensor(
                self.input_l1_buffer.next_read(),
                layout=make_layout((self.m, self.kc)),
                data_format="nz",
            )
            weight_l1 = from_tensor(
                self.weight_l1_buffer.next_read(),
                layout=make_layout((self.n, self.kc)),
                data_format="nz",
            )
            if const_expr(self.prefetch and self.input_l1_depth > 1):
                if k_tile_idx + self.input_l1_depth - 1 < x.shape[1] // self.kc:
                    self.load_a(x, row, k_tile_idx + self.input_l1_depth - 1)
            if const_expr(self.prefetch and self.weight_l1_depth > 1):
                if k_tile_idx + self.weight_l1_depth - 1 < x.shape[1] // self.kc:
                    self.load_b(w, column_idx, k_tile_idx + self.weight_l1_depth - 1)
            for p in dsl_range(0, self.kc // self.k0, 1, unroll=self.kc // self.k0):
                input_l0a = from_tensor(
                    self.input_l0a_buffer.next_write(),
                    layout=make_layout((self.m, self.k0)),
                    data_format="nz",
                )
                weight_l0b = self.weight_l0b_buffer.next_write()
                mem_copy(input_l0a, tile_slice(input_l1, (self.m, self.k0), (0, p)))
                mem_copy(weight_l0b, tile_slice(weight_l1, (self.n, self.k0), (0, p)))
                matmul(
                    accumulator, input_l0a, weight_l0b, init=k_tile_idx == 0 and p == 0
                )
        mem_copy(self.handoff.next_write(), accumulator.partition(dim=1))

    @jit
    def accumulate_group(self, accumulator, x, weight, first_head, last_head):
        # 将当前分组的贡献累加到投影结果。
        row = 0
        column = get_block_idx()
        for k_tile_idx in range(
            first_head * 128 // self.kc, last_head * 128 // self.kc
        ):
            input_l1 = from_tensor(
                self.input_l1_buffer.next_write(),
                layout=make_layout((self.m, self.kc)),
                data_format="nz",
            )
            weight_l1 = from_tensor(
                self.weight_l1_buffer.next_write(),
                layout=make_layout((128, self.kc)),
                data_format="nz",
            )
            mem_copy(input_l1, tile_slice(x, (self.m, self.kc), (row, k_tile_idx)))
            mem_copy(
                weight_l1,
                tile_slice(weight, (128, self.kc), (column, k_tile_idx)),
                options=copy_options(l2_cache_ctl=4),
            )
            for part in dsl_range(0, self.kc // self.k0, 1, unroll=self.kc // self.k0):
                # 对当前头组的归约段做矩阵乘，组间保留已有输出部分和。
                input_l0a = from_tensor(
                    self.input_l0a_buffer.next_write(),
                    layout=make_layout((self.m, self.k0)),
                    data_format="nz",
                )
                weight_l0b = from_tensor(
                    self.weight_l0b_buffer.next_write(),
                    layout=make_layout((128, self.k0)),
                    data_format="nz",
                )
                mem_copy(input_l0a, tile_slice(input_l1, (self.m, self.k0), (0, part)))
                mem_copy(weight_l0b, tile_slice(weight_l1, (128, self.k0), (0, part)))
                matmul(
                    accumulator,
                    input_l0a,
                    weight_l0b,
                    init=k_tile_idx == 0 and part == 0,
                )


class S6Head48Projection(BalancedWidthTile):
    def __init__(self, rows, handoff=False):
        # 配置48头分组路径的行数与任务交接。
        super().__init__(
            m=int(rows),
            n=192,
            kc=128,
            k0=32,
            input_l1_depth=2,
            weight_l1_depth=3,
            l0a_depth=2,
            l0b_depth=2,
            l0c_depth=1,
            prefetch=True,
            cache=4,
        )
        self.handoff = None
        if handoff:
            # Pad each lane's 96 columns so its last FP32 vector load stays in-bounds.
            self.handoff = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((self.physical_rows, PROJ_TILE_N)),
                depth=1,
            )

    @jit
    def load_b_at(self, weight, column, k_tile_idx):
        # 按指定列偏移加载权重块。
        weight_l1 = from_tensor(
            self.weight_l1_buffer.next_write(),
            layout=make_layout((self.n, self.kc)),
            data_format="nz",
        )
        mem_copy(
            weight_l1,
            weight[
                column : column + self.n,
                k_tile_idx * self.kc : (k_tile_idx + 1) * self.kc,
            ],
            options=copy_options(l2_cache_ctl=self.cache),
        )

    @jit
    def project_at(self, out, x, weight, column):
        # 计算指定位置的投影。
        accumulator = from_tensor(
            self.accumulator_l0c.next_write(),
            layout=make_layout((self.m, self.n)),
            data_format="nz",
        )
        # 先填充输入和权重环形缓冲，各自保留一个槽供计算期间继续搬运。
        for p in dsl_range(
            0, self.input_l1_depth - 1, 1, unroll=self.input_l1_depth - 1
        ):
            self.load_a(x, 0, p)
        for p in dsl_range(
            0, self.weight_l1_depth - 1, 1, unroll=self.weight_l1_depth - 1
        ):
            self.load_b_at(weight, column, p)
        for k_tile_idx in range(4096 // self.kc):
            input_l1 = from_tensor(
                self.input_l1_buffer.next_read(),
                layout=make_layout((self.m, self.kc)),
                data_format="nz",
            )
            weight_l1 = from_tensor(
                self.weight_l1_buffer.next_read(),
                layout=make_layout((self.n, self.kc)),
                data_format="nz",
            )
            # 两路缓冲独立推进，任一路到达 K 维末尾后都不再补充新块。
            if k_tile_idx + self.input_l1_depth - 1 < 4096 // self.kc:
                self.load_a(x, 0, k_tile_idx + self.input_l1_depth - 1)
            if k_tile_idx + self.weight_l1_depth - 1 < 4096 // self.kc:
                self.load_b_at(weight, column, k_tile_idx + self.weight_l1_depth - 1)
            for part in dsl_range(0, self.kc // self.k0, 1, unroll=self.kc // self.k0):
                input_l0a = from_tensor(
                    self.input_l0a_buffer.next_write(),
                    layout=make_layout((self.m, self.k0)),
                    data_format="nz",
                )
                weight_l0b = self.weight_l0b_buffer.next_write()
                mem_copy(input_l0a, tile_slice(input_l1, (self.m, self.k0), (0, part)))
                mem_copy(
                    weight_l0b, tile_slice(weight_l1, (self.n, self.k0), (0, part))
                )
                matmul(
                    accumulator,
                    input_l0a,
                    weight_l0b,
                    init=k_tile_idx == 0 and part == 0,
                )
        if const_expr(self.handoff is not None):
            slot = self.handoff.next_write()
            if const_expr(self.m != self.physical_rows):
                mem_copy(
                    slot[0 : self.m, 0 : self.n // 2], accumulator.partition(dim=1)
                )
            else:
                mem_copy(slot[None, 0 : self.n // 2], accumulator.partition(dim=1))
        else:
            mem_copy(out[0 : self.m, column : column + self.n], accumulator)

    @jit
    def new_output_accumulator(self):
        # 为当前输出块取得新的累加缓冲区。
        return from_tensor(
            self.accumulator_l0c.next_write(),
            layout=make_layout((self.m, 128)),
            data_format="nz",
        )

    @jit
    def accumulate_output_group(self, accumulator, x, weight, first_head, last_head):
        # 累加当前头组对输出投影的贡献。
        column = get_block_idx()
        for p in dsl_range(
            0, self.input_l1_depth - 1, 1, unroll=self.input_l1_depth - 1
        ):
            self.load_a(x, 0, first_head + p)
        for p in dsl_range(
            0, self.weight_l1_depth - 1, 1, unroll=self.weight_l1_depth - 1
        ):
            self.load_b128(weight, column, first_head + p)
        for k_tile_idx in range(first_head, last_head):
            input_l1 = from_tensor(
                self.input_l1_buffer.next_read(),
                layout=make_layout((self.m, self.kc)),
                data_format="nz",
            )
            weight_l1 = from_tensor(
                self.weight_l1_buffer.next_read(),
                layout=make_layout((128, self.kc)),
                data_format="nz",
            )
            if k_tile_idx + self.input_l1_depth - 1 < last_head:
                self.load_a(x, 0, k_tile_idx + self.input_l1_depth - 1)
            if k_tile_idx + self.weight_l1_depth - 1 < last_head:
                self.load_b128(weight, column, k_tile_idx + self.weight_l1_depth - 1)
            for p in dsl_range(0, self.kc // self.k0, 1, unroll=self.kc // self.k0):
                # 当前头的贡献累加到已有输出上，只有首个归约段从零开始。
                input_l0a = from_tensor(
                    self.input_l0a_buffer.next_write(),
                    layout=make_layout((self.m, self.k0)),
                    data_format="nz",
                )
                weight_l0b = from_tensor(
                    self.weight_l0b_buffer.next_write(),
                    layout=make_layout((128, self.k0)),
                    data_format="nz",
                )
                mem_copy(input_l0a, tile_slice(input_l1, (self.m, self.k0), (0, p)))
                mem_copy(weight_l0b, tile_slice(weight_l1, (128, self.k0), (0, p)))
                matmul(
                    accumulator, input_l0a, weight_l0b, init=k_tile_idx == 0 and p == 0
                )


class H7168LowRankDecayStage(LowRankDecayStage):
    """将 f_a 保留在 L1，随后计算六个依赖它的 f_b 分块。"""

    @jit
    def project(
        self,
        decay_workspace_gm: Tensor,
        hidden_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        k_tiles,
        subblock_idx,
    ):
        """计算 f_b(f_a(hidden))，中间结果不经 GM 中转。"""
        self.projection_stage.matmul_hidden(hidden_gm, fa_weight_gm, 0, k_tiles)
        fa_result = from_tensor(
            self.projection_stage.l0c.next_read(),
            layout=make_layout(self.projection_stage.l0c_shape),
            data_format="nz",
        )
        mem_copy(self.fa_l1, fa_result)
        for output_head in range(self.num_heads):
            mem_copy(
                self.fb_l1,
                tile_slice(fb_weight_gm, (HEAD_DIM, HEAD_DIM), (output_head, 0)),
                options=copy_options(
                    l2_cache_ctl=self.projection_stage.weight_l2_cache_ctl
                ),
            )
            self.projection_stage.matmul_resident(self.fa_l1, self.fb_l1)
            # 第二级投影按头写入衰减工作区，输出列由本地头号决定。
            self.projection_stage.publish_result(
                tile_slice(
                    decay_workspace_gm,
                    (self.projection_stage.row_capacity, HEAD_DIM),
                    (0, output_head),
                )
            )
            vec_sync_all()


class H7168S4ProjectionStage(S4ProjectionStage):
    """采用 N128 投影，逻辑行数为 M16～M128，片上容量固定。

    仅对逻辑有效行执行读取、累加和发布。较大的分配空间表示编译器容量，
    不表示对 hidden 输入填充，也不会扩大 GM 搬运范围。
    """

    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles):
        # 沿隐藏维遍历输入与权重，累加当前投影块。
        accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        for kc in range(k_tiles * PROJ_TILE_N // INPUT_PROJ_L1_K):
            left = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                left,
                tile_slice(
                    hidden_gm,
                    make_tiler((self.row_count, INPUT_PROJ_L1_K), alignment=(16, 16)),
                    (0, kc),
                ),
            )
            # 右矩阵按输出列选块，K 维起点与当前输入保持一致。
            right = self.b_l1.next_write()
            copy_weight_with_policy(
                right,
                tile_slice(
                    weight_gm, (self.tile_width, INPUT_PROJ_L1_K), (output_tile, kc)
                ),
                self.weight_l2_cache_ctl,
            )
            self.accumulate_panel(accumulator, left, right, 0, kc == 0)


class H7168S4BetaProjectionStage(_S4BetaProjectionOps, H7168S4ProjectionStage):
    """保留完整的 NZ beta 分配及其 head 维度的物理填充。"""


class CubeOnlyLowRankDecayStage(LowRankDecayStage):
    """将 f_a 保留在 L1，供该行片段的全部 f_b 分块复用。"""

    @jit
    def project(
        self,
        decay_workspace_gm: Tensor,
        hidden_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        k_tiles,
        subblock_idx,
    ):
        """计算 f_b(f_a(hidden))，中间结果不经 GM 中转。"""
        self.projection_stage.matmul_hidden(hidden_gm, fa_weight_gm, 0, k_tiles)
        fa_result = from_tensor(
            self.projection_stage.l0c.next_read(),
            layout=make_layout(self.projection_stage.l0c_shape),
            data_format="nz",
        )
        mem_copy(self.fa_l1, fa_result)
        for output_head in range(self.num_heads):
            mem_copy(
                self.fb_l1,
                tile_slice(fb_weight_gm, (HEAD_DIM, HEAD_DIM), (output_head, 0)),
                options=copy_options(
                    l2_cache_ctl=self.projection_stage.weight_l2_cache_ctl
                ),
            )
            # 第二级直接读取已驻留的中间结果和当前头的权重。
            self.projection_stage.matmul_resident(self.fa_l1, self.fb_l1)
            self.projection_stage.publish_result(
                tile_slice(
                    decay_workspace_gm,
                    (self.projection_stage.row_capacity, HEAD_DIM),
                    (0, output_head),
                )
            )


class H7168CubeProjectionStage:
    """H7168 projection: M512 uses KS32 to fit double-buffered L0A.

    M512 is used only by the aligned N6 large-window specialization.
    Legacy S6ProjectionStage remains unchanged.
    """

    def __init__(
        self, rows=128, weight_policy=4, input_columns=7168, output_columns=128
    ):
        # 配置投影分块和矩阵乘所需的片上资源。
        self.weight_policy = int(weight_policy)
        self.rows = int(rows)
        self.columns = int(output_columns)
        assert self.columns in (128, 224)
        assert self.rows * self.columns * 4 <= 256 * 1024
        # 7168 = 32 * 224: keep one WO column tile on every Cube.
        # Wider WO panels need smaller L0 K fragments, even for small M.
        self.ks = (
            32 if rows > 256 else (64 if rows > 128 or self.columns > 128 else 128)
        )
        self.kc = (
            128
            if rows > 256
            else (
                256
                if rows > 128 or self.columns > 128
                else (512 if input_columns % 512 == 0 else 128)
            )
        )
        assert input_columns % self.kc == 0
        assert 2 * 2 * self.rows * self.ks <= 64 * 1024
        assert 2 * 2 * self.columns * self.ks <= 64 * 1024
        assert 2 * 2 * self.kc * (self.rows + self.columns) <= 512 * 1024
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.rows * self.kc,)),
            depth=2,
            data_format="nd",
        )
        self.b_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((self.columns, self.kc)), depth=2
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((self.rows * self.ks,)),
            depth=2,
            data_format="nd",
        )
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((self.columns, self.ks)), depth=2
        )
        self.l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.rows * self.columns,)),
            depth=1,
            data_format="nd",
        )

    @jit
    def project_tile(self, out, x, weight, row, column):
        # 计算指定行列位置的投影块。
        c = from_tensor(
            self.l0c.next_write(),
            layout=make_layout((self.rows, self.columns)),
            data_format="nz",
        )
        # 按 L1 分块遍历隐藏维，投影行号和输出列号在整个归约过程中保持不变。
        for k_tile_idx in range(x.shape[1] // self.kc):
            input_l1 = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout((self.rows, self.kc)),
                data_format="nz",
            )
            weight_l1 = self.b_l1.next_write()
            mem_copy(input_l1, tile_slice(x, (self.rows, self.kc), (row, k_tile_idx)))
            mem_copy(
                weight_l1,
                tile_slice(weight, (self.columns, self.kc), (column, k_tile_idx)),
                options=copy_options(l2_cache_ctl=self.weight_policy),
            )
            # 沿 K 维切出 L0 的输入与权重片段，累加到当前行列块对应的 L0C。
            for part in dsl_range(0, self.kc // self.ks, 1, unroll=self.kc // self.ks):
                input_l0a = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout((self.rows, self.ks)),
                    data_format="nz",
                )
                weight_l0b = self.l0b.next_write()
                mem_copy(
                    input_l0a, tile_slice(input_l1, (self.rows, self.ks), (0, part))
                )
                mem_copy(
                    weight_l0b,
                    tile_slice(weight_l1, (self.columns, self.ks), (0, part)),
                )
                matmul(c, input_l0a, weight_l0b, init=k_tile_idx == 0 and part == 0)
        mem_copy(tile_slice(out, (self.rows, self.columns), (row, column)), c)

    @jit
    def project(self, out, x, weight):
        # 按行列分块计算投影并写出有效结果。
        columns = weight.shape[0] // self.columns
        # 将二维行列任务展平，各核从自己的编号开始按总核数跨步领取。
        for task in range(
            get_block_idx(), x.shape[0] // self.rows * columns, get_block_num()
        ):
            self.project_tile(out, x, weight, task // columns, task % columns)


class OutputProjectionStage:
    """共用输出投影，分块映射和缓冲区大小在编译期确定。"""

    def __init__(
        self,
        tile_width: int = 128,
        row_count: int = PROJ_TILE_M,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0,
        store_l2_cache_ctl: int = 0,
        tiles_per_core: int = 2,
        *,
        kc: int = OUTPUT_PROJ_L1_K,
        resident_input: bool = False,
        resident_weight: bool = False,
        tile_stride: int = 1,
        l0c_depth: int = 1,
        row_capacity: int = 64,
        num_heads: int,
        allow_tail: bool = False,
    ):
        # 配置输出投影的行列分块和缓存策略。
        self.allow_tail = bool(allow_tail)
        self.num_heads = int(num_heads)
        self.tiles_per_core = int(tiles_per_core)
        self.tile_width = int(tile_width)
        self.row_count = row_count
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.store_l2_cache_ctl = int(store_l2_cache_ctl)
        self.kc = int(kc)
        self.resident_input = resident_input
        self.resident_weight = resident_weight
        self.tile_stride = int(tile_stride)
        self.row_capacity = int(row_capacity)
        self.ks = OUTPUT_PROJ_L0_K
        # 权重驻留时按可保留的权重行数分配空间，非驻留时按单次搬运量分配。
        if self.resident_weight:
            self.resident_weight_rows = self.tile_width * self.tiles_per_core
            self.b_l1 = Buffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.resident_weight_rows, self.num_heads * HEAD_DIM)),
            )
        else:
            self.b_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.tile_width, self.kc)),
                depth=2,
            )
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout(
                (
                    self.row_capacity
                    * (self.num_heads * HEAD_DIM if self.resident_input else self.kc),
                )
            ),
            depth=1 if self.resident_input else 2,
            data_format="nd",
        )
        self.a_l1_shape = (
            self.row_count,
            self.num_heads * HEAD_DIM if self.resident_input else self.kc,
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((self.row_capacity * self.ks,)),
            depth=2,
            data_format="nd",
        )
        self.l0a_shape = (self.row_count, self.ks)
        self.l0b = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((self.tile_width, self.ks)),
            depth=2,
        )
        self.l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.row_capacity * self.tile_width,)),
            depth=l0c_depth,
            data_format="nd",
        )
        self.l0c_shape = (self.row_count, self.tile_width)

    @jit
    def prefetch_weight(self, weight_gm: Tensor):
        """将当前 AIC 负责的完整输出宽度、K768 的 NZ 权重分片保留在 L1。"""
        if const_expr(self.resident_weight):
            resident_shards = ceil_div(weight_gm.shape[0], self.resident_weight_rows)
            if get_block_idx() < resident_shards:
                mem_copy(
                    self.b_l1,
                    tile_slice(
                        weight_gm,
                        (self.resident_weight_rows, self.num_heads * HEAD_DIM),
                        (get_block_idx(), 0),
                    ),
                    options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
                )

    @jit
    def project(
        self,
        out_gm: Tensor,
        gated_workspace_gm: Tensor,
        weight_gm: Tensor,
        k_tiles: int,
        row_tile: int,
    ):
        """计算分配给各 AIC 的输出分块。"""
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        wave_start = row_tile * self.row_count
        wave_end = wave_start + self.row_count
        # 最后一波可能不足一个行块，先裁剪有效区间再计算读写范围。
        if const_expr(self.allow_tail):
            if wave_end > out_gm.shape[0]:
                wave_end = out_gm.shape[0]
        valid = wave_end - wave_start
        gated_wave = gated_workspace_gm[wave_start:wave_end, None]
        out_wave = out_gm[wave_start:wave_end, None]
        if const_expr(self.resident_input):
            resident_a = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                resident_a,
                tile_slice(
                    gated_wave, (self.row_capacity, self.num_heads * HEAD_DIM), (0, 0)
                ),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
        first_tile = get_block_idx() * self.tiles_per_core
        # 每核可负责多个输出列块，列号由驻留方式与块间步长共同确定。
        for local_tile in range(self.tiles_per_core):
            if const_expr(self.resident_input):
                output_tile = get_block_idx() * self.tiles_per_core + local_tile
            elif const_expr(self.tile_stride != 1):
                output_tile = get_block_idx() + local_tile * self.tile_stride
            else:
                output_tile = first_tile + local_tile
            if output_tile < tile_count:
                accumulator = from_tensor(
                    self.l0c.next_write(),
                    layout=make_layout(self.l0c_shape),
                    data_format="nz",
                )
                # 同一输出块沿 K 维累加，驻留的操作数可以跳过重复搬运。
                for kc_idx in range(k_tiles * HEAD_DIM // self.kc):
                    if const_expr(self.resident_input):
                        a_panel = tile_slice(
                            resident_a, (self.row_capacity, self.kc), (0, kc_idx)
                        )
                    else:
                        a_panel = from_tensor(
                            self.a_l1.next_write(),
                            layout=make_layout(self.a_l1_shape),
                            data_format="nz",
                        )
                        if const_expr(self.allow_tail):
                            mem_copy(
                                a_panel[0:valid, None],
                                gated_wave[
                                    None, kc_idx * self.kc : (kc_idx + 1) * self.kc
                                ],
                                options=copy_options(
                                    l2_cache_ctl=self.input_l2_cache_ctl
                                ),
                            )
                        else:
                            mem_copy(
                                a_panel,
                                tile_slice(
                                    gated_wave,
                                    (self.row_capacity, self.kc),
                                    (0, kc_idx),
                                ),
                                options=copy_options(
                                    l2_cache_ctl=self.input_l2_cache_ctl
                                ),
                            )
                    if const_expr(self.resident_weight):
                        b_panel = tile_slice(
                            self.b_l1, (self.tile_width, self.kc), (local_tile, kc_idx)
                        )
                    else:
                        b_panel = self.b_l1.next_write()
                        mem_copy(
                            b_panel,
                            tile_slice(
                                weight_gm,
                                (self.tile_width, self.kc),
                                (output_tile, kc_idx),
                            ),
                            options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
                        )
                    # 把当前 L1 分块继续切到 L0，首次乘法初始化累加器，其余分块累加。
                    for ks_idx in range(self.kc // self.ks):
                        l0a_slot = from_tensor(
                            self.l0a.next_write(),
                            layout=make_layout(self.l0a_shape),
                            data_format="nz",
                        )
                        l0a_slot_source_6 = tile_slice(
                            a_panel, (self.row_capacity, self.ks), (0, ks_idx)
                        )
                        l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_6.shape))]
                        mem_copy(l0a_slot, l0a_slot_source_6)
                        l0b_slot = self.l0b.next_write()
                        l0b_slot_source_15 = tile_slice(
                            b_panel, (self.tile_width, self.ks), (0, ks_idx)
                        )
                        l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_15.shape))]
                        mem_copy(l0b_slot, l0b_slot_source_15)
                        matmul(
                            accumulator,
                            l0a_slot,
                            l0b_slot,
                            init=kc_idx == 0 and ks_idx == 0,
                        )
                # 尾块只写有效行，避免将填充部分写到下一个窗口。
                if const_expr(self.allow_tail):
                    if valid < self.row_count:
                        for row in range(valid // 32):
                            mem_copy(
                                tile_slice(
                                    out_wave, (32, self.tile_width), (row, output_tile)
                                ),
                                tile_slice(
                                    accumulator, (32, self.tile_width), (row, 0)
                                ),
                                options=copy_options(
                                    l2_cache_ctl=self.store_l2_cache_ctl
                                ),
                            )
                    else:
                        mem_copy(
                            tile_slice(
                                out_wave,
                                (self.row_capacity, self.tile_width),
                                (0, output_tile),
                            ),
                            accumulator,
                            options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl),
                        )
                else:
                    mem_copy(
                        tile_slice(
                            out_wave,
                            (self.row_capacity, self.tile_width),
                            (0, output_tile),
                        ),
                        accumulator,
                        options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl),
                    )


class _HeadOutputAccumulation:
    """统一按头累加的调用顺序，各分片保留自己的分块和缓冲。"""

    @jit
    def accumulate(self, out, gated, weight, first_head, last_head):
        # 将当前头的投影贡献累加到输出。
        tensors = (out, gated, weight)
        head_range = (first_head, last_head)
        column = get_block_idx()
        stride = get_block_num()
        self._accumulate_tile(tensors, self.c0, column, head_range)
        self._accumulate_tile(tensors, self.c1, column + stride, head_range)
        self._accumulate_tile(tensors, self.c2, column + 2 * stride, head_range)
        self._accumulate_tile(tensors, self.c3, column + 3 * stride, head_range)


class TP4HeadOutputStage(_HeadOutputAccumulation):
    """每个 AIC 为至多四个列分块保留输出部分和。"""

    def __init__(self, rows, heads):
        # 按头分块准备输入、权重和输出累加缓冲。
        self.rows = rows
        self.heads = heads
        self.panel_width = 256
        self.a_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((rows, self.panel_width)), depth=2
        )
        self.a_l1_shape = (rows, self.panel_width)
        self.b_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((256, self.panel_width)), depth=2
        )
        self.l0a = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((rows, OUTPUT_PROJ_L0_K)), depth=2
        )
        self.l0a_shape = (rows, OUTPUT_PROJ_L0_K)
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((256, OUTPUT_PROJ_L0_K)), depth=2
        )
        self.c0 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1
        ).next_write()
        self.c1 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1
        ).next_write()
        self.c2 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1
        ).next_write()
        self.c3 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1
        ).next_write()

    @jit
    def _accumulate_tile(self, tensors, accumulator, column, head_range):
        # 沿归约维累加当前输出分块。
        out, gated, weight = tensors
        first_head, last_head = head_range
        if column < out.shape[1] // 256:
            if get_block_num() <= 24:
                for head in range(first_head, last_head, 2):
                    a = from_tensor(
                        self.a_l1.next_write(),
                        layout=make_layout(self.a_l1_shape),
                        data_format="nz",
                    )
                    b = self.b_l1.next_write()
                    mem_copy(a, tile_slice(gated, (self.rows, 256), (0, head // 2)))
                    mem_copy(b, tile_slice(weight, (256, 256), (column, head // 2)))
                    for ks in range(4):
                        la = from_tensor(
                            self.l0a.next_write(),
                            layout=make_layout(self.l0a_shape),
                            data_format="nz",
                        )
                        lb = self.l0b.next_write()
                        mem_copy(
                            la, tile_slice(a, (self.rows, OUTPUT_PROJ_L0_K), (0, ks))
                        )
                        mem_copy(lb, tile_slice(b, (256, OUTPUT_PROJ_L0_K), (0, ks)))
                        matmul(accumulator, la, lb, init=head == 0 and ks == 0)
            else:
                for head in range(first_head, last_head):
                    a = from_tensor(
                        self.a_l1.next_write(),
                        layout=make_layout(self.a_l1_shape),
                        data_format="nz",
                    )
                    b = self.b_l1.next_write()
                    mem_copy(
                        tile_slice(a, (self.rows, HEAD_DIM), (0, 0)),
                        tile_slice(gated, (self.rows, HEAD_DIM), (0, head)),
                    )
                    # 切换到下一组操作数时，仍将部分和累加到同一输出分块。
                    mem_copy(
                        tile_slice(b, (256, HEAD_DIM), (0, 0)),
                        tile_slice(weight, (256, HEAD_DIM), (column, head)),
                    )
                    for ks in range(HEAD_DIM // OUTPUT_PROJ_L0_K):
                        la = from_tensor(
                            self.l0a.next_write(),
                            layout=make_layout(self.l0a_shape),
                            data_format="nz",
                        )
                        lb = self.l0b.next_write()
                        mem_copy(
                            la, tile_slice(a, (self.rows, OUTPUT_PROJ_L0_K), (0, ks))
                        )
                        mem_copy(lb, tile_slice(b, (256, OUTPUT_PROJ_L0_K), (0, ks)))
                        matmul(accumulator, la, lb, init=head == 0 and ks == 0)
            if last_head == self.heads:
                mem_copy(tile_slice(out, (self.rows, 256), (0, column)), accumulator)


class DynamicOutputStage(OutputProjectionStage):
    @jit
    def project(self, out_gm, gated_workspace_gm, weight_gm, k_tiles, row_tile):
        # 把各头结果投影回隐藏维。
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        wave_start = row_tile * self.row_count
        valid = out_gm.shape[0] - wave_start
        if valid > self.row_count:
            valid = self.row_count
        gated_wave = gated_workspace_gm[wave_start : wave_start + valid, None]
        out_wave = out_gm[wave_start : wave_start + valid, None]
        if const_expr(self.resident_input):
            resident_a = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                resident_a[0:valid, None],
                gated_wave[None, 0 : self.num_heads * HEAD_DIM],
            )
        for output_tile in range(get_block_idx(), tile_count, get_block_num()):
            accumulator = from_tensor(
                self.l0c.next_write(),
                layout=make_layout(self.l0c_shape),
                data_format="nz",
            )
            for kc_idx in range(k_tiles * HEAD_DIM // self.kc):
                if const_expr(self.resident_input):
                    a_panel = tile_slice(
                        resident_a, (self.row_capacity, self.kc), (0, kc_idx)
                    )
                else:
                    a_panel = from_tensor(
                        self.a_l1.next_write(),
                        layout=make_layout(self.a_l1_shape),
                        data_format="nz",
                    )
                    mem_copy(
                        a_panel[0:valid, None],
                        gated_wave[None, kc_idx * self.kc : (kc_idx + 1) * self.kc],
                        options=copy_options(),
                    )
                if const_expr(self.resident_weight):
                    b_panel = tile_slice(
                        self.b_l1, (self.tile_width, self.kc), (0, kc_idx)
                    )
                else:
                    b_panel = self.b_l1.next_write()
                    mem_copy(
                        b_panel,
                        tile_slice(
                            weight_gm, (self.tile_width, self.kc), (output_tile, kc_idx)
                        ),
                    )
                for ks in range(self.kc // self.ks):
                    a = from_tensor(
                        self.l0a.next_write(),
                        layout=make_layout(self.l0a_shape),
                        data_format="nz",
                    )
                    b = self.l0b.next_write()
                    mem_copy(
                        a, tile_slice(a_panel, (self.row_capacity, self.ks), (0, ks))
                    )
                    # 从当前权重分块切出与输入匹配的 K 段，列位置在本次归约内保持不变。
                    mem_copy(
                        b, tile_slice(b_panel, (self.tile_width, self.ks), (0, ks))
                    )
                    matmul(accumulator, a, b, init=kc_idx == 0 and ks == 0)
            if valid < self.row_count:
                for row in range(valid // 32):
                    mem_copy(
                        tile_slice(out_wave, (32, self.tile_width), (row, output_tile)),
                        tile_slice(accumulator, (32, self.tile_width), (row, 0)),
                    )
            else:
                mem_copy(
                    tile_slice(
                        out_wave, (self.row_capacity, self.tile_width), (0, output_tile)
                    ),
                    accumulator,
                    options=copy_options(),
                )
            cube_sync_all()


class S4OutputProjectionStage(OutputProjectionStage):
    """输出投影仅处理有效行，在所有支持的核数配额下覆盖全部输出分块。"""

    def __init__(self, rows, heads, resident=False):
        # 配置输出投影的行列分块和缓存策略。
        super().__init__(
            256,
            rows,
            kc=384 if resident else 256,
            row_capacity=64 if resident else 128,
            num_heads=heads,
            resident_weight=resident,
            tiles_per_core=1,
        )

    @jit
    def prefetch_weight(self, weight):
        # 提前搬入下一块投影权重。
        if const_expr(self.resident_weight):
            if get_block_idx() < weight.shape[0] // self.tile_width:
                copy_weight_with_policy(
                    self.b_l1,
                    tile_slice(
                        weight,
                        (self.tile_width, self.num_heads * HEAD_DIM),
                        (get_block_idx(), 0),
                    ),
                    self.weight_l2_cache_ctl,
                )

    @jit
    def project(self, out, gated, weight, heads, chunk):
        # 把各头结果投影回隐藏维。
        start = chunk * self.row_count
        wave = gated[start : start + self.row_count, None]
        for column in range(
            get_block_idx(), out.shape[1] // self.tile_width, get_block_num()
        ):
            accumulator = from_tensor(
                self.l0c.next_write(),
                layout=make_layout(self.l0c_shape),
                data_format="nz",
            )
            for kc in range(heads * HEAD_DIM // self.kc):
                left = from_tensor(
                    self.a_l1.next_write(),
                    layout=make_layout(self.a_l1_shape),
                    data_format="nz",
                )
                mem_copy(left, wave[None, kc * self.kc : (kc + 1) * self.kc])
                if const_expr(self.resident_weight):
                    right = tile_slice(self.b_l1, (self.tile_width, self.kc), (0, kc))
                else:
                    right = self.b_l1.next_write()
                    copy_weight_with_policy(
                        right,
                        tile_slice(weight, (self.tile_width, self.kc), (column, kc)),
                        self.weight_l2_cache_ctl,
                    )
                for ks in range(self.kc // self.ks):
                    a = from_tensor(
                        self.l0a.next_write(),
                        layout=make_layout(self.l0a_shape),
                        data_format="nz",
                    )
                    b = self.l0b.next_write()
                    # 左右操作数从同一归约位置取数，保证输入列与权重列对应。
                    mem_copy(
                        a,
                        tile_slice(left, (self.row_capacity, self.ks), (0, ks))[
                            0 : self.row_count, None
                        ],
                    )
                    mem_copy(b, tile_slice(right, (self.tile_width, self.ks), (0, ks)))
                    matmul(accumulator, a, b, init=kc == 0 and ks == 0)
            mem_copy(
                out[
                    start : start + self.row_count,
                    column * self.tile_width : (column + 1) * self.tile_width,
                ],
                accumulator,
            )
        cube_sync_all()


class DelayedGateProjection(ProjectionOps):
    """执行完整门控投影，不分配仅用于类型转换的 Vector 缓冲区。"""

    def __init__(
        self,
        row_count: int = PROJ_TILE_M,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0,
        tile_width: int = PROJ_TILE_N,
        row_capacity: int = 128,
    ):
        # 配置延后执行的门控投影及其窗口资源。
        self.row_count = row_count
        self.row_capacity = int(row_capacity)
        self.tile_width = int(tile_width)
        self.row_block = self.row_count // 2
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.row_capacity * INPUT_PROJ_L1_K,)),
            depth=2,
            data_format="nd",
        )
        self.a_l1_shape = (self.row_count, INPUT_PROJ_L1_K)
        if self.tile_width != BETA_TILE_WIDTH:
            self.b_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.tile_width, INPUT_PROJ_L1_K)),
                depth=2,
            )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((self.row_capacity * INPUT_PROJ_L0_K,)),
            depth=2,
            data_format="nd",
        )
        self.l0a_shape = (self.row_count, INPUT_PROJ_L0_K)
        self.l0b = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((self.tile_width, INPUT_PROJ_L0_K)),
            depth=2,
        )
        self.l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.row_capacity * self.tile_width,)),
            depth=2,
            data_format="nd",
        )
        self.l0c_shape = (self.row_count, self.tile_width)


class TP8HeadOutputStage(_HeadOutputAccumulation):
    """每个 AIC 为至多四个列分块保留输出部分和。"""

    def __init__(self, rows, heads):
        # 按头分块准备输入、权重和输出累加缓冲。
        self.rows = rows
        self.heads = heads
        self.panel_width = HEAD_DIM
        self.a_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((rows, self.panel_width)), depth=2
        )
        self.a_l1_shape = (rows, self.panel_width)
        self.b_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((256, self.panel_width)), depth=2
        )
        self.l0a = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((rows, OUTPUT_PROJ_L0_K)), depth=2
        )
        self.l0a_shape = (rows, OUTPUT_PROJ_L0_K)
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((256, OUTPUT_PROJ_L0_K)), depth=2
        )
        self.c0 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1
        ).next_write()
        self.c1 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1
        ).next_write()
        self.c2 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1
        ).next_write()
        self.c3 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1
        ).next_write()

    @jit
    def _accumulate_tile(self, tensors, accumulator, column, head_range):
        # 沿归约维累加当前输出分块。
        out, gated, weight = tensors
        first_head, last_head = head_range
        if column < out.shape[1] // 256:
            for head in range(first_head, last_head):
                a = from_tensor(
                    self.a_l1.next_write(),
                    layout=make_layout(self.a_l1_shape),
                    data_format="nz",
                )
                b = self.b_l1.next_write()
                mem_copy(
                    tile_slice(a, (self.rows, HEAD_DIM), (0, 0)),
                    tile_slice(gated, (self.rows, HEAD_DIM), (0, head)),
                )
                mem_copy(
                    tile_slice(b, (256, HEAD_DIM), (0, 0)),
                    tile_slice(weight, (256, HEAD_DIM), (column, head)),
                )
                for ks in range(HEAD_DIM // OUTPUT_PROJ_L0_K):
                    la = from_tensor(
                        self.l0a.next_write(),
                        layout=make_layout(self.l0a_shape),
                        data_format="nz",
                    )
                    lb = self.l0b.next_write()
                    mem_copy(la, tile_slice(a, (self.rows, OUTPUT_PROJ_L0_K), (0, ks)))
                    mem_copy(lb, tile_slice(b, (256, OUTPUT_PROJ_L0_K), (0, ks)))
                    matmul(accumulator, la, lb, init=head == 0 and ks == 0)
            if last_head == self.heads:
                mem_copy(tile_slice(out, (self.rows, 256), (0, column)), accumulator)


class HeadStreamOutput(OutputProjectionStage):
    def __init__(self):
        # 保留跨头分块累加的输出。
        super().__init__(
            224,
            256,
            kc=256,
            tiles_per_core=1,
            resident_weight=False,
            row_capacity=256,
            num_heads=TP8_HEADS,
        )
        self.accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )

    @jit
    def prefetch_panel(self, weight, panel):
        # 预取当前头分块的输出投影输入。
        mem_copy(
            self.b_l1.next_write(),
            tile_slice(weight, (224, 256), (get_block_idx(), panel)),
            options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
        )

    @jit
    def accumulate_panel(self, q, panel, chunk):
        # 将当前K分块的乘积累加到结果中。
        a = from_tensor(
            self.a_l1.next_write(),
            layout=make_layout(self.a_l1_shape),
            data_format="nz",
        )
        mem_copy(
            a,
            tile_slice(q, (256, 256), (chunk, panel)),
            options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
        )
        b = self.b_l1.next_read()
        for ks in range(4):
            la = from_tensor(
                self.l0a.next_write(),
                layout=make_layout(self.l0a_shape),
                data_format="nz",
            )
            src_a = tile_slice(a, (256, 64), (0, ks))
            la = la[tuple(map(slice, src_a.shape))]
            mem_copy(la, src_a)
            lb = self.l0b.next_write()
            src_b = tile_slice(b, (224, 64), (0, ks))
            lb = lb[tuple(map(slice, src_b.shape))]
            mem_copy(lb, src_b)
            matmul(self.accumulator, la, lb, init=panel == 0 and ks == 0)

    @jit
    def finish(self, out, chunk):
        # 完成头分块累加并写回输出。
        mem_copy(
            tile_slice(out, (256, 224), (chunk, get_block_idx())),
            self.accumulator,
            options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl),
        )


class TiledOutputProjectionStage:
    """共用输出投影，分块映射和缓冲区大小在编译期确定。"""

    def __init__(
        self,
        tile_width: int = 128,
        row_count: int = PROJ_TILE_M,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0,
        store_l2_cache_ctl: int = 0,
        tiles_per_core: int = 2,
        *,
        kc: int = OUTPUT_PROJ_L1_K,
        resident_input: bool = False,
        resident_weight: bool = False,
        tile_stride: int = 1,
        l0c_depth: int = 1,
        row_capacity: int = 64,
    ):
        # 配置输出投影的行列分块和缓存策略。
        self.tiles_per_core = int(tiles_per_core)
        self.tile_width = int(tile_width)
        self.row_count = row_count
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.store_l2_cache_ctl = int(store_l2_cache_ctl)
        self.kc = int(kc)
        self.resident_input = resident_input
        self.resident_weight = resident_weight
        self.tile_stride = int(tile_stride)
        self.row_capacity = int(row_capacity)
        self.ks = OUTPUT_PROJ_L0_K
        if self.resident_weight:
            self.resident_weight_rows = self.tile_width * self.tiles_per_core
            self.b_l1 = Buffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.resident_weight_rows, TP16_HEADS * HEAD_DIM)),
            )
        else:
            self.b_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.tile_width, self.kc)),
                depth=2,
            )
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout(
                (self.row_capacity * (768 if self.resident_input else self.kc),)
            ),
            depth=1 if self.resident_input else 2,
            data_format="nd",
        )
        # 输入的行容量与单次归约宽度共同决定 L1 视图，权重则按输出列方向分块。
        self.a_l1_shape = (self.row_count, 768 if self.resident_input else self.kc)
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((self.row_capacity * self.ks,)),
            depth=2,
            data_format="nd",
        )
        self.l0a_shape = (self.row_count, self.ks)
        self.l0b = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((self.tile_width, self.ks)),
            depth=2,
        )
        self.l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.row_capacity * self.tile_width,)),
            depth=l0c_depth,
            data_format="nd",
        )
        self.l0c_shape = (self.row_count, self.tile_width)

    @jit
    def prefetch_weight(self, weight_gm: Tensor):
        """将当前 AIC 负责的完整输出宽度、K768 的 NZ 权重分片保留在 L1。"""
        if const_expr(self.resident_weight):
            resident_shards = ceil_div(weight_gm.shape[0], self.resident_weight_rows)
            if get_block_idx() < resident_shards:
                mem_copy(
                    self.b_l1,
                    tile_slice(
                        weight_gm,
                        (self.resident_weight_rows, TP16_HEADS * HEAD_DIM),
                        (get_block_idx(), 0),
                    ),
                    options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
                )

    @jit
    def project(
        self,
        out_gm: Tensor,
        gated_workspace_gm: Tensor,
        weight_gm: Tensor,
        k_tiles: int,
        row_tile: int,
    ):
        """计算分配给各 AIC 的输出分块。"""
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        wave_start = row_tile * self.row_count
        wave_end = wave_start + self.row_count
        gated_wave = gated_workspace_gm[wave_start:wave_end, None]
        out_wave = out_gm[wave_start:wave_end, None]
        if const_expr(self.resident_input):
            resident_a = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                resident_a,
                tile_slice(gated_wave, (self.row_capacity, 768), (0, 0)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
        first_tile = get_block_idx() * self.tiles_per_core
        # 每个核心可连续处理多个输出块，先依据驻留方式确定列块编号。
        for local_tile in range(self.tiles_per_core):
            if const_expr(self.resident_input):
                output_tile = get_block_idx() * self.tiles_per_core + local_tile
            elif const_expr(self.tile_stride != 1):
                output_tile = get_block_idx() + local_tile * self.tile_stride
            else:
                output_tile = first_tile + local_tile
            if output_tile < tile_count:
                accumulator = from_tensor(
                    self.l0c.next_write(),
                    layout=make_layout(self.l0c_shape),
                    data_format="nz",
                )
                # 逐段累加隐藏维上的贡献，只有未驻留的操作数需要重新从外部搬入。
                for kc_idx in range(k_tiles * HEAD_DIM // self.kc):
                    if const_expr(self.resident_input):
                        a_panel = tile_slice(
                            resident_a, (self.row_capacity, self.kc), (0, kc_idx)
                        )
                    else:
                        a_panel = from_tensor(
                            self.a_l1.next_write(),
                            layout=make_layout(self.a_l1_shape),
                            data_format="nz",
                        )
                        mem_copy(
                            a_panel,
                            tile_slice(
                                gated_wave, (self.row_capacity, self.kc), (0, kc_idx)
                            ),
                            options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
                        )
                    if const_expr(self.resident_weight):
                        b_panel = tile_slice(
                            self.b_l1, (self.tile_width, self.kc), (local_tile, kc_idx)
                        )
                    else:
                        b_panel = self.b_l1.next_write()
                        mem_copy(
                            b_panel,
                            tile_slice(
                                weight_gm,
                                (self.tile_width, self.kc),
                                (output_tile, kc_idx),
                            ),
                            options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
                        )
                    # L1 分块按单次矩阵乘宽度切分，L0C 在各段之间保留累加值。
                    for ks_idx in range(self.kc // self.ks):
                        l0a_slot = from_tensor(
                            self.l0a.next_write(),
                            layout=make_layout(self.l0a_shape),
                            data_format="nz",
                        )
                        l0a_slot_source_5 = tile_slice(
                            a_panel, (self.row_capacity, self.ks), (0, ks_idx)
                        )
                        l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_5.shape))]
                        mem_copy(l0a_slot, l0a_slot_source_5)
                        l0b_slot = self.l0b.next_write()
                        l0b_slot_source_14 = tile_slice(
                            b_panel, (self.tile_width, self.ks), (0, ks_idx)
                        )
                        l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_14.shape))]
                        mem_copy(l0b_slot, l0b_slot_source_14)
                        matmul(
                            accumulator,
                            l0a_slot,
                            l0b_slot,
                            init=kc_idx == 0 and ks_idx == 0,
                        )
                mem_copy(
                    tile_slice(
                        out_wave, (self.row_capacity, self.tile_width), (0, output_tile)
                    ),
                    accumulator,
                    options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl),
                )


class S4TP16Output:
    """AIC 数量至少为 28 且容量允许时，跨 S4 行组将各 OProj 权重分片保留在 L1。"""

    @jit
    def execute(self, out, gated, weight, rows, policy):
        # 按核分工处理递推结果并完成输出投影。
        if get_block_num() >= 28:
            self.project(out, gated, weight, rows if rows <= 64 else 64, policy, True)
        else:
            self.project(out, gated, weight, rows, policy, False)

    @jit
    def project(self, out, gated, weight, rows, policy, resident):
        # 把各头结果投影回隐藏维。
        stage = S4OutputProjectionStage(rows, TP16_HEADS, resident)
        stage.weight_l2_cache_ctl = policy
        stage.prefetch_weight(weight)
        for chunk in range(out.shape[0] // rows):
            stage.project(out, gated, weight, TP16_HEADS, chunk)
