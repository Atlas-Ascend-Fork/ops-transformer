# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Cube 的输入投影、低秩衰减、门控及输出投影计算。"""

from __future__ import annotations

from cannbotdsl import dtypes, make_layout, MemLoc, Tensor
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import PackMode, update_mask, vcast, vload, vstore_pack
from cannbotdsl.ops.sync import cube_sync_all, vec_sync_all
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import ceil_div, make_tiler, tile_slice

if __package__:
    from .mega_recurrent_kda_common import (
        BETA_TILE,
        from_tensor,
        HIDDEN_SIZE,
        OPROJ_KC,
        OPROJ_KS,
        PROJECTION_KC,
        PROJECTION_KS,
        PROJECTION_ROW_GROUP,
        TILE,
        TP16_HEADS,
        TP8_HEADS,
        VL,
    )
else:
    from mega_recurrent_kda_common import (
        BETA_TILE,
        from_tensor,
        HIDDEN_SIZE,
        OPROJ_KC,
        OPROJ_KS,
        PROJECTION_KC,
        PROJECTION_KS,
        PROJECTION_ROW_GROUP,
        TILE,
        TP16_HEADS,
        TP8_HEADS,
        VL,
    )


class _ProjectionOperations:
    """为缓冲区布局各异的计算阶段提供共用投影操作。"""

    projection_fp32: object

    @jit
    def matmul_hidden(self, hidden_gm: Tensor, weight_gm: Tensor, output_tile, k_tiles):
        """使用模型布局 [out,in] 的权重计算 hidden @ weight.T。"""
        accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        if const_expr(self.tile_width == BETA_TILE):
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
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                a_l1_slot,
                tile_slice(hidden_gm, (self.row_capacity, PROJECTION_KC), (0, kc_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            if const_expr(self.tile_width == BETA_TILE):
                self._accumulate_panel(
                    accumulator,
                    a_l1_slot,
                    beta_l1,
                    kc_idx * (PROJECTION_KC // PROJECTION_KS),
                    kc_idx == 0,
                )
            else:
                b_l1_slot = self.b_l1.next_write()
                mem_copy(
                    b_l1_slot,
                    tile_slice(
                        weight_gm,
                        (self.tile_width, PROJECTION_KC),
                        (output_tile, kc_idx),
                    ),
                    options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
                )
                self._accumulate_panel(
                    accumulator, a_l1_slot, b_l1_slot, 0, kc_idx == 0
                )

    @jit
    def _accumulate_panel(self, accumulator, a_l1_slot, b_l1_slot, first_k, init):
        for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
            l0a_slot = from_tensor(
                self.l0a.next_write(),
                layout=make_layout(self.l0a_shape),
                data_format="nz",
            )
            l0b_slot = self.l0b.next_write()
            mem_copy(
                l0a_slot,
                tile_slice(a_l1_slot, (self.row_capacity, PROJECTION_KS), (0, ks_idx)),
            )
            mem_copy(
                l0b_slot,
                tile_slice(
                    b_l1_slot, (self.tile_width, PROJECTION_KS), (0, first_k + ks_idx)
                ),
            )
            matmul(accumulator, l0a_slot, l0b_slot, init=init and ks_idx == 0)

    @jit
    def matmul_resident(self, resident_l1, weight_l1):
        """使用驻留 L1 的 BF16 分块计算一次 K=128 投影。"""
        accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        for ks_idx in range(TILE // PROJECTION_KS):
            l0a_slot = from_tensor(
                self.l0a.next_write(),
                layout=make_layout(self.l0a_shape),
                data_format="nz",
            )
            l0a_slot_source = tile_slice(
                resident_l1, (self.row_capacity, PROJECTION_KS), (0, ks_idx)
            )
            l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source.shape))]
            mem_copy(l0a_slot, l0a_slot_source)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source = tile_slice(
                weight_l1, (self.tile_width, PROJECTION_KS), (0, ks_idx)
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
    def cast_result(self):
        """将 L0C 发送给两个配对 AIV，再分别转换各 AIV 负责的半块。"""
        self.acquire_result()
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(self.row_block * self.tile_width // VL):
                offset = segment * VL
                projected = vload(self.projection_fp32, offset)
                projected_bf16 = vcast(projected, dtypes.bfloat16, mask=full)
                vstore_pack(
                    self.projection_bf16,
                    offset,
                    projected_bf16,
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )
        vec_sync_all()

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
        mem_copy(
            workspace_tile[0 : self.row_count, 0 : self.tile_width],
            from_tensor(
                self.l0c.next_read(),
                layout=make_layout(self.l0c_shape),
                data_format="nz",
            ),
        )

    def publish(self, workspace_tile, subblock_idx):
        out_half = tile_slice(
            workspace_tile,
            make_tiler((self.row_block, self.tile_width), alignment=(1, 1)),
            (subblock_idx, 0),
        )
        mem_copy(out_half, self.projection_bf16)

    def publish_source(self, workspace_tile, source, subblock_idx):
        out_half = tile_slice(
            workspace_tile,
            make_tiler((self.row_block, self.tile_width), alignment=(1, 1)),
            (subblock_idx, 0),
        )
        mem_copy(out_half, source)


@jit
def _copy_weight_with_policy(dst, src, policy):
    if policy == 0:
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=0))
    else:
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=4))


class _Projection384Operations:
    """为缓冲区布局各异的计算阶段提供共用投影操作。"""

    projection_fp32: object

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                a_l1_slot,
                tile_slice(hidden_gm, (self.rows, PROJECTION_KC), (m_group, kc_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            b_l1_slot = self.b_l1.next_write()
            mem_copy(
                b_l1_slot,
                tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
            )
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout(self.l0a_shape),
                    data_format="nz",
                )
                l0a_slot_source_3 = tile_slice(
                    a_l1_slot, (self.rows, PROJECTION_KS), (0, ks_idx)
                )
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_3.shape))]
                mem_copy(l0a_slot, l0a_slot_source_3)
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_8 = tile_slice(
                    b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_8.shape))]
                mem_copy(l0b_slot, l0b_slot_source_8)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * TILE // PROJECTION_KC - 1
                    and ks_idx == PROJECTION_KC // PROJECTION_KS - 1
                ):
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_9 = tile_slice(
                    b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_9.shape))]
                mem_copy(l0b_slot, l0b_slot_source_9)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * TILE // PROJECTION_KC - 1
                    and ks_idx == PROJECTION_KC // PROJECTION_KS - 1
                ):
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_10 = tile_slice(
                    b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_10.shape))]
                mem_copy(l0b_slot, l0b_slot_source_10)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * TILE // PROJECTION_KC - 1
                    and ks_idx == PROJECTION_KC // PROJECTION_KS - 1
                ):
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.projection_half0

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.projection_half1

    @jit
    def acquire_result2(self):
        self.projection_fp32 = self.projection_half2

    @jit
    def cast_result(self):
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(self.rows // 2 * TILE // VL):
                offset = segment * VL
                value = vcast(
                    vload(self.projection_fp32, offset), dtypes.bfloat16, mask=full
                )
                vstore_pack(
                    self.projection_bf16,
                    offset,
                    value,
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )

    @jit
    def publish(self, workspace_gm, m_group, output_head, subblock_idx, source):
        if const_expr(self.allow_tail):
            start = m_group * self.rows + subblock_idx * (self.rows // 2)
            valid = workspace_gm.shape[0] - start
            if valid > self.rows // 2:
                valid = self.rows // 2
            if valid > 0:
                mem_copy(
                    workspace_gm[
                        start : start + valid,
                        output_head * TILE : (output_head + 1) * TILE,
                    ],
                    source[0:valid, None],
                )
        else:
            self.publish_full(workspace_gm, m_group, output_head, subblock_idx, source)

    def publish_full(self, workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(workspace_gm, (self.rows, TILE), (m_group, output_head))
        out_half = tile_slice(
            whole_tile,
            make_tiler((self.rows // 2, TILE), alignment=(1, 1)),
            (subblock_idx, 0),
        )
        mem_copy(out_half, source)


class _Core32ProjectionOperations(_Projection384Operations):
    """为缓冲区布局各异的计算阶段提供共用投影操作。"""

    @jit
    def _copy_projection_weight(self, dst, src):
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                a_l1_slot,
                tile_slice(
                    hidden_gm,
                    make_tiler((self.rows, PROJECTION_KC), alignment=(16, 16)),
                    (m_group, kc_idx),
                ),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            b_l1_slot = self.b_l1.next_write()
            self._copy_projection_weight(
                b_l1_slot,
                tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)),
            )
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout(self.l0a_shape),
                    data_format="nz",
                )
                l0a_slot_source_4 = tile_slice(
                    a_l1_slot, (128, 128), (0, ks_idx * PROJECTION_KS // 128)
                )[0 : self.rows, None]
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_4.shape))]
                mem_copy(l0a_slot, l0a_slot_source_4)
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_11 = tile_slice(
                    b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_11.shape))]
                mem_copy(l0b_slot, l0b_slot_source_11)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * TILE // PROJECTION_KC - 1
                    and ks_idx == PROJECTION_KC // PROJECTION_KS - 1
                ):
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_12 = tile_slice(
                    b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_12.shape))]
                mem_copy(l0b_slot, l0b_slot_source_12)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * TILE // PROJECTION_KC - 1
                    and ks_idx == PROJECTION_KC // PROJECTION_KS - 1
                ):
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_13 = tile_slice(
                    b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_13.shape))]
                mem_copy(l0b_slot, l0b_slot_source_13)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * TILE // PROJECTION_KC - 1
                    and ks_idx == PROJECTION_KC // PROJECTION_KS - 1
                ):
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    def publish_full(self, workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(
            workspace_gm,
            make_tiler((self.rows, TILE), alignment=(16, 16)),
            (m_group, output_head),
        )
        out_half = tile_slice(
            whole_tile,
            make_tiler((self.rows // 2, TILE), alignment=(1, 1)),
            (subblock_idx, 0),
        )
        mem_copy(out_half, source)

    @jit
    def matmul_hidden2(self, x, w, group, macro):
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
                    tile_slice(
                        x, make_tiler((self.rows, 256), alignment=(16, 16)), (group, kc)
                    ),
                    options=copy_options(l2_cache_ctl=0),
                )
            self._copy_projection_weight(b, tile_slice(w, (256, 256), (macro, kc)))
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


class _DynamicProjectionOperations(_Core32ProjectionOperations):
    """复用投影组件，并在运行时选择权重缓存策略。"""

    @jit
    def _copy_projection_weight(self, dst, src):
        _copy_weight_with_policy(dst, src, self.weight_l2_cache_ctl)


# 输入投影与低秩衰减。
class ProjectionStage(_ProjectionOperations):
    """对全部 BSH 行执行 Cube 投影，并由配对 AIV 发布结果。"""

    def __init__(
        self,
        row_count: int = TILE,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0,
        tile_width: int = TILE,
        row_capacity: int = 128,
    ):
        self.row_count = row_count
        self.row_capacity = int(row_capacity)
        self.tile_width = int(tile_width)
        self.row_block = self.row_count // 2
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.row_capacity * PROJECTION_KC,)),
            depth=2,
            data_format="nd",
        )
        self.a_l1_shape = (self.row_count, PROJECTION_KC)
        if self.tile_width != BETA_TILE:
            self.b_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.tile_width, PROJECTION_KC)),
                depth=2,
            )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((self.row_capacity * PROJECTION_KS,)),
            depth=2,
            data_format="nd",
        )
        self.l0a_shape = (self.row_count, PROJECTION_KS)
        self.l0b = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((self.tile_width, PROJECTION_KS)),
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


class _ResidentN384ProjectionStage:
    """采用 M128xN384 投影，为三个输出复用同一 hidden 数据面板。"""

    def __init__(self, input_l2_cache_ctl: int = 0, weight_l2_cache_ctl: int = 0):
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((TILE, PROJECTION_KC)), depth=2
        )
        self.a_l1_shape = (TILE, PROJECTION_KC)
        self.b_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2
        )
        self.l0a = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2
        )
        self.l0a_shape = (TILE, PROJECTION_KS)
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2
        )
        self.l0c0 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1
        ).next_write()
        self.l0c1 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1
        ).next_write()
        self.l0c2 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1
        ).next_write()
        self.projection_half0 = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((TILE // 2, TILE)), depth=1
        ).next_write()
        self.projection_half1 = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((TILE // 2, TILE)), depth=1
        ).next_write()
        self.projection_half2 = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((TILE // 2, TILE)), depth=1
        ).next_write()
        self.projection_bf16 = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((TILE // 2, TILE))
        )
        self.projection_fp32: object

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                a_l1_slot,
                tile_slice(hidden_gm, (TILE, PROJECTION_KC), (m_group, kc_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            b_l1_slot = self.b_l1.next_write()
            mem_copy(
                b_l1_slot,
                tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
            )
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout(self.l0a_shape),
                    data_format="nz",
                )
                l0a_slot_source_2 = tile_slice(
                    a_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx)
                )
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_2.shape))]
                mem_copy(l0a_slot, l0a_slot_source_2)
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_5 = tile_slice(
                    b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_5.shape))]
                mem_copy(l0b_slot, l0b_slot_source_5)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * TILE // PROJECTION_KC - 1
                    and ks_idx == PROJECTION_KC // PROJECTION_KS - 1
                ):
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_6 = tile_slice(
                    b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_6.shape))]
                mem_copy(l0b_slot, l0b_slot_source_6)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * TILE // PROJECTION_KC - 1
                    and ks_idx == PROJECTION_KC // PROJECTION_KS - 1
                ):
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_7 = tile_slice(
                    b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_7.shape))]
                mem_copy(l0b_slot, l0b_slot_source_7)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * TILE // PROJECTION_KC - 1
                    and ks_idx == PROJECTION_KC // PROJECTION_KS - 1
                ):
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.projection_half0

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.projection_half1

    @jit
    def acquire_result2(self):
        self.projection_fp32 = self.projection_half2

    @jit
    def cast_result(self):
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(TILE // 2 * TILE // VL):
                offset = segment * VL
                value = vcast(
                    vload(self.projection_fp32, offset), dtypes.bfloat16, mask=full
                )
                vstore_pack(
                    self.projection_bf16,
                    offset,
                    value,
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )

    @staticmethod
    def publish(workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(workspace_gm, (TILE, TILE), (m_group, output_head))
        out_half = tile_slice(
            whole_tile,
            make_tiler((TILE // 2, TILE), alignment=(1, 1)),
            (subblock_idx, 0),
        )
        mem_copy(out_half, source)


class LowRankDecayStage:
    """将 f_a 保留在 L1，随后计算六个依赖它的 f_b 分块。"""

    def __init__(self, projection_stage: ProjectionStage, num_heads: int):
        self.projection_stage = projection_stage
        self.num_heads = int(num_heads)
        self.fa_l1 = from_tensor(
            RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.projection_stage.row_capacity * TILE,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((self.projection_stage.row_count, TILE)),
            data_format="nz",
        )
        self.fb_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1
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
                tile_slice(fb_weight_gm, (TILE, TILE), (output_head, 0)),
                options=copy_options(
                    l2_cache_ctl=self.projection_stage.weight_l2_cache_ctl
                ),
            )
            self.projection_stage.matmul_resident(self.fa_l1, self.fb_l1)
            self.projection_stage.publish_result(
                tile_slice(
                    decay_workspace_gm,
                    (self.projection_stage.row_capacity, TILE),
                    (0, output_head),
                )
            )
            vec_sync_all()


class _BaseProjection384(_Projection384Operations):
    """采用 MxN384 投影，为三个输出复用同一 hidden 数据面板。"""

    def __init__(self, rows=128, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        self.rows = int(rows)
        self.allow_tail = False
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((self.rows, PROJECTION_KC)), depth=2
        )
        self.a_l1_shape = (self.rows, PROJECTION_KC)
        self.b_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((self.rows, PROJECTION_KS)),
            depth=2,
        )
        self.l0a_shape = (self.rows, PROJECTION_KS)
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2
        )
        self.l0c0 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((self.rows, TILE)), depth=1
        ).next_write()
        self.l0c1 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((self.rows, TILE)), depth=1
        ).next_write()
        self.l0c2 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((self.rows, TILE)), depth=1
        ).next_write()
        self.projection_half0 = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((self.rows // 2, TILE)), depth=1
        ).next_write()
        self.projection_half1 = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((self.rows // 2, TILE)), depth=1
        ).next_write()
        self.projection_half2 = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((self.rows // 2, TILE)), depth=1
        ).next_write()
        self.projection_bf16 = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((self.rows // 2, TILE))
        )
        self.projection_fp32: object


class _BaseProjection256(_Projection384Operations):
    """使用两个 N128 累加器，并考虑 M256 下的 L0C 容量边界。"""

    def __init__(self, rows, allow_tail=False):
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

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c0.partition(dim=0))

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c1.partition(dim=0))


class BetaProjectionStage(_ProjectionOperations):
    def __init__(
        self,
        rows,
        input_l2_cache_ctl=0,
        weight_l2_cache_ctl=0,
        tile_width=16,
        row_capacity=128,
    ):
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
        accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        wb = Buffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, HIDDEN_SIZE))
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
                lb = self.l0b.next_write()
                mem_copy(la, tile_slice(a, (self.row_count, 64), (0, ks)))
                mem_copy(
                    lb,
                    tile_slice(wb, (self.tile_width, 64), (0, (kc + k_begin) * 2 + ks)),
                )
                matmul(accumulator, la, lb, init=kc == 0 and ks == 0)


class _Core32Projection384(_Core32ProjectionOperations):
    """逻辑行数为 M32/M64/M128，片上容量固定为 M128。"""

    def __init__(self, rows=128, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        self.rows = rows
        self.allow_tail = False
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((128 * PROJECTION_KC,)),
            depth=2,
            data_format="nd",
        )
        self.a_l1_shape = (self.rows, PROJECTION_KC)
        self.b_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((128 * PROJECTION_KS,)),
            depth=2,
            data_format="nd",
        )
        self.l0a_shape = (self.rows, PROJECTION_KS)
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2
        )
        self.l0c0 = from_tensor(
            RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((128 * TILE,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((self.rows, TILE)),
            data_format="nz",
        )
        self.l0c1 = from_tensor(
            RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((128 * TILE,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((self.rows, TILE)),
            data_format="nz",
        )
        self.l0c2 = from_tensor(
            RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((128 * TILE,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((self.rows, TILE)),
            data_format="nz",
        )
        self.projection_half0 = (
            RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1
            )
            .next_write()
            .view((self.rows // 2, TILE))
        )
        self.projection_half1 = (
            RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1
            )
            .next_write()
            .view((self.rows // 2, TILE))
        )
        self.projection_half2 = (
            RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1
            )
            .next_write()
            .view((self.rows // 2, TILE))
        )
        self.projection_bf16 = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((128 // 2 * TILE,))
        ).view(self.rows // 2, TILE)
        self.projection_fp32: object


class _Core32Projection256(_Core32ProjectionOperations):
    """逻辑行数为 M32/M64/M128/M256，容量固定为 M256，并对尾部使用掩码。"""

    def __init__(self, rows, allow_tail=False):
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

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c0.partition(dim=0))

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c1.partition(dim=0))


class DynamicBetaStage(BetaProjectionStage):
    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles, k_begin=0):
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


class N384ProjectionStage(_DynamicProjectionOperations):
    def __init__(self, rows=128, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        self.rows = rows
        self.allow_tail = False
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((128 * PROJECTION_KC,)),
            depth=2,
            data_format="nd",
        )
        self.a_l1_shape = (self.rows, PROJECTION_KC)
        self.b_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((128 * PROJECTION_KS,)),
            depth=2,
            data_format="nd",
        )
        self.l0a_shape = (self.rows, PROJECTION_KS)
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2
        )
        self.l0c0 = from_tensor(
            RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((128 * TILE,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((self.rows, TILE)),
            data_format="nz",
        )
        self.l0c1 = from_tensor(
            RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((128 * TILE,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((self.rows, TILE)),
            data_format="nz",
        )
        self.l0c2 = from_tensor(
            RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((128 * TILE,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((self.rows, TILE)),
            data_format="nz",
        )
        self.projection_half0 = (
            RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1
            )
            .next_write()
            .view((self.rows // 2, TILE))
        )
        self.projection_half1 = (
            RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1
            )
            .next_write()
            .view((self.rows // 2, TILE))
        )
        self.projection_half2 = (
            RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1
            )
            .next_write()
            .view((self.rows // 2, TILE))
        )
        self.projection_bf16 = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((128 // 2 * TILE,))
        ).view(self.rows // 2, TILE)
        self.projection_fp32: object


class N256ProjectionStage(_DynamicProjectionOperations):
    def __init__(self, rows, allow_tail=False):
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

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c0.partition(dim=0))

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c1.partition(dim=0))


# 序列网格中的投影任务映射、输入分块复用和输出投影。
@jit
def projection_coordinates(task, rows, columns, grouped):
    if const_expr(grouped):
        span = PROJECTION_ROW_GROUP * columns
        first = task // span * PROJECTION_ROW_GROUP
        height = PROJECTION_ROW_GROUP
        if first + height > rows:
            height = rows - first
        local = task % span
        return first + local % height, local // height
    else:
        return task // columns, task % columns


class SequenceProjectionStage:
    """共用 Cube 投影，支持 BF16 输出和 FP32 原始 QKV。"""

    def __init__(self, rows=TILE, *, paired=False, grouped=False, panel_k=TILE):
        self.rows = rows
        self.paired = paired
        self.grouped = grouped
        self.input_k_panel = panel_k > TILE
        self.panel_k = panel_k
        if paired:
            self.second_acc = Buffer(
                MemLoc.L0C, dtypes.float32, make_layout((rows, TILE)), data_format="nz"
            )
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((rows * panel_k,)),
            depth=2,
            data_format="nd",
        )
        self.b_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((TILE, panel_k)), depth=2
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((rows * TILE,)),
            depth=2,
            data_format="nd",
        )
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2
        )
        self.l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((rows * TILE,)),
            depth=1,
            data_format="nd",
        )

    @jit
    def project(self, out, x, weight, clip_rows=False, task_base=None):
        columns = weight.shape[0] // TILE
        blocks = get_block_num()
        first_task = get_block_idx()
        if const_expr(task_base is not None):
            first_task = (first_task + blocks - task_base % blocks) % blocks
        for task in range(first_task, x.shape[0] // self.rows * columns, blocks):
            row, column = projection_coordinates(
                task, x.shape[0] // self.rows, columns, False
            )
            c = self.accumulate(x, weight, row, column)
            destination = tile_slice(out, (self.rows, TILE), (row, column))
            if const_expr(clip_rows):
                mem_copy(destination, c[: destination.shape[0], None])
            else:
                mem_copy(destination, c)

    @jit
    def project_output_row(self, out, gated, wo, row):
        for column in range(get_block_idx(), wo.shape[0] // TILE, get_block_num()):
            acc = self.accumulate(gated, wo, row, column)
            dst = tile_slice(out, (self.rows, TILE), (row, column))
            mem_copy(dst, acc[: dst.shape[0], None])

    @jit
    def project_inputs(self, out, x, weight, task_base):
        columns = weight.shape[0] // TILE
        lanes = 2 if self.paired else 1
        tasks_per_row = columns // lanes
        rows = x.shape[0] // self.rows
        blocks = get_block_num()
        first = (get_block_idx() + blocks - task_base % blocks) % blocks
        for task in range(first, rows * tasks_per_row, blocks):
            row, group = projection_coordinates(task, rows, tasks_per_row, self.grouped)
            column = group * lanes
            if const_expr(self.paired):
                acc = self.accumulate_pair(x, weight, row, column)
                mem_copy(
                    tile_slice(out, (self.rows, TILE), (row, column + 1)),
                    self.second_acc,
                )
            else:
                acc = self.accumulate(x, weight, row, column)
            mem_copy(tile_slice(out, (self.rows, TILE), (row, column)), acc)

    @jit
    def accumulate_pair(self, x, weight, row, column):
        shape = make_layout((self.rows, TILE))
        first = from_tensor(self.l0c.next_write(), layout=shape, data_format="nz")
        if const_expr(self.input_k_panel):
            self.accumulate_paired_input_panels(first, x, weight, row, column)
        else:
            self.accumulate_pair_tiles(first, x, weight, row, column)
        return first

    @jit
    def accumulate_pair_tiles(self, first, x, weight, row, column):
        shape = make_layout((self.rows, TILE))
        for ki in range(x.shape[1] // TILE):
            a1 = from_tensor(self.a_l1.next_write(), layout=shape, data_format="nz")
            a0 = from_tensor(self.l0a.next_write(), layout=shape, data_format="nz")
            mem_copy(a1, tile_slice(x, (self.rows, TILE), (row, ki)))
            mem_copy(a0, a1)
            b10 = self.b_l1.next_write()
            b11 = self.b_l1.next_write()
            mem_copy(b10, tile_slice(weight, (TILE, TILE), (column, ki)))
            mem_copy(b11, tile_slice(weight, (TILE, TILE), (column + 1, ki)))
            b00 = self.l0b.next_write()
            b01 = self.l0b.next_write()
            mem_copy(b00, b10)
            mem_copy(b01, b11)
            matmul(first, a0, b00, init=ki == 0)
            matmul(self.second_acc, a0, b01, init=ki == 0)

    @jit
    def accumulate(self, x, weight, row, column):
        c = from_tensor(
            self.l0c.next_write(),
            layout=make_layout((self.rows, TILE)),
            data_format="nz",
        )
        if const_expr(self.input_k_panel):
            self.accumulate_input_panels(c, x, weight, row, column)
        else:
            for ki in range(x.shape[1] // TILE):
                a1 = from_tensor(
                    self.a_l1.next_write(),
                    layout=make_layout((self.rows, TILE)),
                    data_format="nz",
                )
                b1 = self.b_l1.next_write()
                mem_copy(a1, tile_slice(x, (self.rows, TILE), (row, ki)))
                mem_copy(b1, tile_slice(weight, (TILE, TILE), (column, ki)))
                a0 = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout((self.rows, TILE)),
                    data_format="nz",
                )
                b0 = self.l0b.next_write()
                mem_copy(a0, a1)
                mem_copy(b0, b1)
                matmul(c, a0, b0, init=ki == 0)
        return c

    @jit
    def load_input_panel(self, x, weight, row, column, panel):
        panel_k = self.panel_k
        left = from_tensor(
            self.a_l1.next_write(),
            layout=make_layout((self.rows, panel_k)),
            data_format="nz",
        )
        right = self.b_l1.next_write()
        mem_copy(left, tile_slice(x, (self.rows, panel_k), (row, panel)))
        mem_copy(right, tile_slice(weight, (TILE, panel_k), (column, panel)))
        return left, right

    @jit
    def accumulate_input_panels(self, acc, x, weight, row, column):
        panel_k = self.panel_k
        for panel in range(x.shape[1] // panel_k):
            left, right = self.load_input_panel(x, weight, row, column, panel)
            for step in range(panel_k // TILE):
                self.consume_panel(
                    acc,
                    tile_slice(left, (self.rows, TILE), (0, step)),
                    tile_slice(right, (TILE, TILE), (0, step)),
                    panel == 0 and step == 0,
                )

    @jit
    def accumulate_paired_input_panels(self, first, x, weight, row, column):
        panel_k = self.panel_k
        left_layout = make_layout((self.rows, TILE))
        for panel in range(x.shape[1] // panel_k):
            left, right = self.load_input_panel(x, weight, row, column, panel)
            right_second = self.b_l1.next_write()
            mem_copy(
                right_second, tile_slice(weight, (TILE, panel_k), (column + 1, panel))
            )
            # 两个累加器都按原来的 K128 顺序计算，共用相同的左操作数。
            for step in range(panel_k // TILE):
                a0 = from_tensor(
                    self.l0a.next_write(), layout=left_layout, data_format="nz"
                )
                b0 = self.l0b.next_write()
                b0_second = self.l0b.next_write()
                mem_copy(a0, tile_slice(left, (self.rows, TILE), (0, step)))
                mem_copy(b0, tile_slice(right, (TILE, TILE), (0, step)))
                mem_copy(b0_second, tile_slice(right_second, (TILE, TILE), (0, step)))
                init = panel == 0 and step == 0
                matmul(first, a0, b0, init=init)
                matmul(self.second_acc, a0, b0_second, init=init)

    @jit
    def consume_panel(self, acc, left, right, init):
        a0 = from_tensor(
            self.l0a.next_write(),
            layout=make_layout((self.rows, TILE)),
            data_format="nz",
        )
        b0 = self.l0b.next_write()
        mem_copy(a0, left)
        mem_copy(b0, right)
        matmul(acc, a0, b0, init=init)


class _TailMaskedProjection384(_Core32Projection384):
    def __init__(self, rows, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        super().__init__(rows, input_l2_cache_ctl, weight_l2_cache_ctl)
        self.allow_tail = True

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            valid_rows = hidden_gm.shape[0] - m_group * self.rows
            if valid_rows > self.rows:
                valid_rows = self.rows
            mem_copy(
                a_l1_slot[0:valid_rows, None],
                hidden_gm[
                    m_group * self.rows : m_group * self.rows + valid_rows,
                    kc_idx * PROJECTION_KC : (kc_idx + 1) * PROJECTION_KC,
                ],
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            b_l1_slot = self.b_l1.next_write()
            self._copy_projection_weight(
                b_l1_slot,
                tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)),
            )
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout(self.l0a_shape),
                    data_format="nz",
                )
                l0a_slot_source_4 = tile_slice(
                    a_l1_slot, (128, 128), (0, ks_idx * PROJECTION_KS // 128)
                )[0 : self.rows, None]
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_4.shape))]
                mem_copy(l0a_slot, l0a_slot_source_4)
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_11 = tile_slice(
                    b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_11.shape))]
                mem_copy(l0b_slot, l0b_slot_source_11)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * TILE // PROJECTION_KC - 1
                    and ks_idx == PROJECTION_KC // PROJECTION_KS - 1
                ):
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_12 = tile_slice(
                    b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_12.shape))]
                mem_copy(l0b_slot, l0b_slot_source_12)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * TILE // PROJECTION_KC - 1
                    and ks_idx == PROJECTION_KC // PROJECTION_KS - 1
                ):
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_13 = tile_slice(
                    b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx)
                )
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_13.shape))]
                mem_copy(l0b_slot, l0b_slot_source_13)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if (
                    kc_idx == k_tiles * TILE // PROJECTION_KC - 1
                    and ks_idx == PROJECTION_KC // PROJECTION_KS - 1
                ):
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))


class GateDecayProjectionStage:
    """为门控 head 3～5 和 decay Fa 共享一次 hidden 的 K128 遍历。"""

    def __init__(self, input_l2_cache_ctl: int = 0, weight_l2_cache_ctl: int = 0):
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2
        )
        self.a_l1_shape = (TILE, TILE)
        self.g_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, TILE)), depth=2
        )
        self.fa_weight_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2
        )
        self.l0a = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2
        )
        self.l0a_shape = (TILE, TILE)
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2
        )
        self.l0c0 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1
        ).next_write()
        self.l0c1 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1
        ).next_write()
        self.l0c2 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1
        ).next_write()
        self.l0c_fa = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1
        ).next_write()
        self.fa_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1
        ).next_write()
        self.fb_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1
        ).next_write()

    @jit
    def matmul_hidden3_fa(
        self, hidden_gm, gate_weight_gm, fa_weight_gm, m_group, k_tiles
    ):
        for k_idx in range(k_tiles):
            a_l1_slot = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                a_l1_slot,
                tile_slice(hidden_gm, (TILE, TILE), (m_group, k_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            g_l1_slot = self.g_l1.next_write()
            mem_copy(
                g_l1_slot,
                tile_slice(gate_weight_gm, (3 * TILE, TILE), (1, k_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
            )
            fa_weight_l1_slot = self.fa_weight_l1.next_write()
            mem_copy(
                fa_weight_l1_slot,
                tile_slice(fa_weight_gm, (TILE, TILE), (0, k_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
            )
            l0a_slot = from_tensor(
                self.l0a.next_write(),
                layout=make_layout(self.l0a_shape),
                data_format="nz",
            )
            l0a_slot = l0a_slot[tuple(map(slice, a_l1_slot.shape))]
            mem_copy(l0a_slot, a_l1_slot)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source_2 = tile_slice(g_l1_slot, (TILE, TILE), (0, 0))
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_2.shape))]
            mem_copy(l0b_slot, l0b_slot_source_2)
            matmul(self.l0c0, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source_3 = tile_slice(g_l1_slot, (TILE, TILE), (1, 0))
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_3.shape))]
            mem_copy(l0b_slot, l0b_slot_source_3)
            matmul(self.l0c1, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source_4 = tile_slice(g_l1_slot, (TILE, TILE), (2, 0))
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
        whole_tile = tile_slice(workspace_gm, (TILE, TILE), (m_group, output_head))
        mem_copy(whole_tile, source_l0c)

    @jit
    def publish_gate(self, output_gate_workspace_gm, m_group, subblock_idx):
        self._publish_l0c(output_gate_workspace_gm, self.l0c0, m_group, 3, subblock_idx)
        self._publish_l0c(output_gate_workspace_gm, self.l0c1, m_group, 4, subblock_idx)
        self._publish_l0c(output_gate_workspace_gm, self.l0c2, m_group, 5, subblock_idx)

    @jit
    def project_fb(self, decay_workspace_gm, fb_weight_gm, m_group, subblock_idx):
        mem_copy(self.fa_l1, self.l0c_fa)
        for output_head in range(TP16_HEADS):
            mem_copy(
                self.fb_l1,
                tile_slice(fb_weight_gm, (TILE, TILE), (output_head, 0)),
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
        for kc in range(HIDDEN_SIZE // PROJECTION_KC):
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


# 输出投影与各 TP 的列分块。
class OutputProjectionStage:
    """共用输出投影，分块映射和缓冲区大小在编译期确定。"""

    def __init__(
        self,
        tile_width: int = 128,
        row_count: int = TILE,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0,
        store_l2_cache_ctl: int = 0,
        tiles_per_core: int = 2,
        *,
        kc: int = OPROJ_KC,
        resident_input: bool = False,
        resident_weight: bool = False,
        tile_stride: int = 1,
        l0c_depth: int = 1,
        row_capacity: int = 64,
        num_heads: int,
        allow_tail: bool = False,
    ):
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
        self.ks = OPROJ_KS
        if self.resident_weight:
            self.resident_weight_rows = self.tile_width * self.tiles_per_core
            self.b_l1 = Buffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.resident_weight_rows, self.num_heads * TILE)),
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
                    * (self.num_heads * TILE if self.resident_input else self.kc),
                )
            ),
            depth=1 if self.resident_input else 2,
            data_format="nd",
        )
        self.a_l1_shape = (
            self.row_count,
            self.num_heads * TILE if self.resident_input else self.kc,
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
                        (self.resident_weight_rows, self.num_heads * TILE),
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
                    gated_wave, (self.row_capacity, self.num_heads * TILE), (0, 0)
                ),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
        first_tile = get_block_idx() * self.tiles_per_core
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
                for kc_idx in range(k_tiles * TILE // self.kc):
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


class TP4HeadOutputStage:
    """每个 AIC 为至多四个列分块保留输出部分和。"""

    def __init__(self, rows, heads):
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
            MemLoc.L0A, dtypes.bfloat16, make_layout((rows, OPROJ_KS)), depth=2
        )
        self.l0a_shape = (rows, OPROJ_KS)
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((256, OPROJ_KS)), depth=2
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
        out, gated, weight = tensors
        first_head, last_head = head_range
        if column < HIDDEN_SIZE // 256:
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
                        mem_copy(la, tile_slice(a, (self.rows, OPROJ_KS), (0, ks)))
                        mem_copy(lb, tile_slice(b, (256, OPROJ_KS), (0, ks)))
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
                        tile_slice(a, (self.rows, TILE), (0, 0)),
                        tile_slice(gated, (self.rows, TILE), (0, head)),
                    )
                    mem_copy(
                        tile_slice(b, (256, TILE), (0, 0)),
                        tile_slice(weight, (256, TILE), (column, head)),
                    )
                    for ks in range(TILE // OPROJ_KS):
                        la = from_tensor(
                            self.l0a.next_write(),
                            layout=make_layout(self.l0a_shape),
                            data_format="nz",
                        )
                        lb = self.l0b.next_write()
                        mem_copy(la, tile_slice(a, (self.rows, OPROJ_KS), (0, ks)))
                        mem_copy(lb, tile_slice(b, (256, OPROJ_KS), (0, ks)))
                        matmul(accumulator, la, lb, init=head == 0 and ks == 0)
            if last_head == self.heads:
                mem_copy(tile_slice(out, (self.rows, 256), (0, column)), accumulator)

    @jit
    def accumulate(self, out, gated, weight, first_head, last_head):
        tensors = (out, gated, weight)
        head_range = (first_head, last_head)
        column = get_block_idx()
        stride = get_block_num()
        self._accumulate_tile(tensors, self.c0, column, head_range)
        self._accumulate_tile(tensors, self.c1, column + stride, head_range)
        self._accumulate_tile(tensors, self.c2, column + 2 * stride, head_range)
        self._accumulate_tile(tensors, self.c3, column + 3 * stride, head_range)


class DynamicOutputStage(OutputProjectionStage):
    @jit
    def project(self, out_gm, gated_workspace_gm, weight_gm, k_tiles, row_tile):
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
                resident_a[0:valid, None], gated_wave[None, 0 : self.num_heads * TILE]
            )
        for output_tile in range(get_block_idx(), tile_count, get_block_num()):
            accumulator = from_tensor(
                self.l0c.next_write(),
                layout=make_layout(self.l0c_shape),
                data_format="nz",
            )
            for kc_idx in range(k_tiles * TILE // self.kc):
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


class _DelayedGateProjection(_ProjectionOperations):
    """执行完整门控投影，不分配仅用于类型转换的 Vector 缓冲区。"""

    def __init__(
        self,
        row_count: int = TILE,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0,
        tile_width: int = TILE,
        row_capacity: int = 128,
    ):
        self.row_count = row_count
        self.row_capacity = int(row_capacity)
        self.tile_width = int(tile_width)
        self.row_block = self.row_count // 2
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.row_capacity * PROJECTION_KC,)),
            depth=2,
            data_format="nd",
        )
        self.a_l1_shape = (self.row_count, PROJECTION_KC)
        if self.tile_width != BETA_TILE:
            self.b_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.tile_width, PROJECTION_KC)),
                depth=2,
            )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((self.row_capacity * PROJECTION_KS,)),
            depth=2,
            data_format="nd",
        )
        self.l0a_shape = (self.row_count, PROJECTION_KS)
        self.l0b = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((self.tile_width, PROJECTION_KS)),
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


class TP8HeadOutputStage:
    """每个 AIC 为至多四个列分块保留输出部分和。"""

    def __init__(self, rows, heads):
        self.rows = rows
        self.heads = heads
        self.panel_width = TILE
        self.a_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((rows, self.panel_width)), depth=2
        )
        self.a_l1_shape = (rows, self.panel_width)
        self.b_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((256, self.panel_width)), depth=2
        )
        self.l0a = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((rows, OPROJ_KS)), depth=2
        )
        self.l0a_shape = (rows, OPROJ_KS)
        self.l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((256, OPROJ_KS)), depth=2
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
        out, gated, weight = tensors
        first_head, last_head = head_range
        if column < HIDDEN_SIZE // 256:
            for head in range(first_head, last_head):
                a = from_tensor(
                    self.a_l1.next_write(),
                    layout=make_layout(self.a_l1_shape),
                    data_format="nz",
                )
                b = self.b_l1.next_write()
                mem_copy(
                    tile_slice(a, (self.rows, TILE), (0, 0)),
                    tile_slice(gated, (self.rows, TILE), (0, head)),
                )
                mem_copy(
                    tile_slice(b, (256, TILE), (0, 0)),
                    tile_slice(weight, (256, TILE), (column, head)),
                )
                for ks in range(TILE // OPROJ_KS):
                    la = from_tensor(
                        self.l0a.next_write(),
                        layout=make_layout(self.l0a_shape),
                        data_format="nz",
                    )
                    lb = self.l0b.next_write()
                    mem_copy(la, tile_slice(a, (self.rows, OPROJ_KS), (0, ks)))
                    mem_copy(lb, tile_slice(b, (256, OPROJ_KS), (0, ks)))
                    matmul(accumulator, la, lb, init=head == 0 and ks == 0)
            if last_head == self.heads:
                mem_copy(tile_slice(out, (self.rows, 256), (0, column)), accumulator)

    @jit
    def accumulate(self, out, gated, weight, first_head, last_head):
        tensors = (out, gated, weight)
        head_range = (first_head, last_head)
        column = get_block_idx()
        stride = get_block_num()
        self._accumulate_tile(tensors, self.c0, column, head_range)
        self._accumulate_tile(tensors, self.c1, column + stride, head_range)
        self._accumulate_tile(tensors, self.c2, column + 2 * stride, head_range)
        self._accumulate_tile(tensors, self.c3, column + 3 * stride, head_range)


class _HeadStreamOutput(OutputProjectionStage):
    def __init__(self):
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
        mem_copy(
            self.b_l1.next_write(),
            tile_slice(weight, (224, 256), (get_block_idx(), panel)),
            options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl),
        )

    @jit
    def accumulate_panel(self, q, panel, chunk):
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
        mem_copy(
            tile_slice(out, (256, 224), (chunk, get_block_idx())),
            self.accumulator,
            options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl),
        )


class _TiledOutputProjectionStage:
    """共用输出投影，分块映射和缓冲区大小在编译期确定。"""

    def __init__(
        self,
        tile_width: int = 128,
        row_count: int = TILE,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0,
        store_l2_cache_ctl: int = 0,
        tiles_per_core: int = 2,
        *,
        kc: int = OPROJ_KC,
        resident_input: bool = False,
        resident_weight: bool = False,
        tile_stride: int = 1,
        l0c_depth: int = 1,
        row_capacity: int = 64,
    ):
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
        self.ks = OPROJ_KS
        if self.resident_weight:
            self.resident_weight_rows = self.tile_width * self.tiles_per_core
            self.b_l1 = Buffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.resident_weight_rows, TP16_HEADS * TILE)),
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
                        (self.resident_weight_rows, TP16_HEADS * TILE),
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
                for kc_idx in range(k_tiles * TILE // self.kc):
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
