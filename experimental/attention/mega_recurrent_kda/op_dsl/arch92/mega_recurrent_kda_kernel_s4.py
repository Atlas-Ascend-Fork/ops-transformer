# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""S4 投影与流水模板。分块 Beta 投影也供通用序列和 S8 使用。"""

from __future__ import annotations

from cannbotdsl import dtypes, make_layout, MemLoc, PIPE, Tensor
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.sync import (
    cube_sync_all,
    global_sync_all,
    onchip_rewind,
    vec_sync_all,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import ceil_div, make_tiler, tile_slice

if __package__:
    from .mega_recurrent_kda_common import (
        CONV_KERNEL,
        CONV_RAW_V_TO_MTE3_EVENT,
        from_tensor,
        HIDDEN_SIZE,
        PROJECTION_KC,
        PROJECTION_KS,
        publish_vector_grid_to_cube,
        replay_head,
        S4_SEQUENCE_LENGTH,
        Schedule,
        TILE,
        TP16_HEADS,
        _checkpoint_head,
        _conv_slot,
    )
    from .mega_recurrent_kda_cube_common import (
        LowRankDecayStage,
        N256ProjectionStage,
        N384ProjectionStage,
        OutputProjectionStage,
        ProjectionStage,
        _copy_weight_with_policy,
    )
    from .mega_recurrent_kda_vector_common import (
        ConvSiluStage,
        OutputGateStage,
        prefetch_checkpoint_state,
        prefetch_recurrent_item,
        RecurrentStage,
        run_recurrent_wave,
    )
else:
    from mega_recurrent_kda_common import (
        CONV_KERNEL,
        CONV_RAW_V_TO_MTE3_EVENT,
        from_tensor,
        HIDDEN_SIZE,
        PROJECTION_KC,
        PROJECTION_KS,
        publish_vector_grid_to_cube,
        replay_head,
        S4_SEQUENCE_LENGTH,
        Schedule,
        TILE,
        TP16_HEADS,
        _checkpoint_head,
        _conv_slot,
    )
    from mega_recurrent_kda_cube_common import (
        LowRankDecayStage,
        N256ProjectionStage,
        N384ProjectionStage,
        OutputProjectionStage,
        ProjectionStage,
        _copy_weight_with_policy,
    )
    from mega_recurrent_kda_vector_common import (
        ConvSiluStage,
        OutputGateStage,
        prefetch_checkpoint_state,
        prefetch_recurrent_item,
        RecurrentStage,
        run_recurrent_wave,
    )


# 保留原有 S4 投影分块。Beta 阶段可按实际行块宽度跨场景复用。
class S4ProjectionStage(ProjectionStage):
    """采用 N128 投影，逻辑行数为 M16～M128，片上容量固定。

    仅对逻辑有效行执行读取、累加和发布。较大的分配空间表示编译器容量，
    不表示对 hidden 输入填充，也不会扩大 GM 搬运范围。
    """

    def __init__(self, rows, width=128):
        super().__init__(rows, 0, 0, tile_width=width, row_capacity=128)

    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles):
        accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        for kc in range(k_tiles * TILE // PROJECTION_KC):
            left = from_tensor(
                self.a_l1.next_write(),
                layout=make_layout(self.a_l1_shape),
                data_format="nz",
            )
            mem_copy(
                left,
                tile_slice(
                    hidden_gm,
                    make_tiler((self.row_count, PROJECTION_KC), alignment=(16, 16)),
                    (0, kc),
                ),
            )
            right = self.b_l1.next_write()
            _copy_weight_with_policy(
                right,
                tile_slice(
                    weight_gm, (self.tile_width, PROJECTION_KC), (output_tile, kc)
                ),
                self.weight_l2_cache_ctl,
            )
            self.accumulate_panel(accumulator, left, right, 0, kc == 0)

    @jit
    def accumulate_panel(self, accumulator, left, right, first_k, init):
        for ks in range(PROJECTION_KC // PROJECTION_KS):
            a = from_tensor(
                self.l0a.next_write(),
                layout=make_layout(self.l0a_shape),
                data_format="nz",
            )
            b = self.l0b.next_write()
            mem_copy(
                a,
                tile_slice(left, (self.row_capacity, PROJECTION_KS), (0, ks))[
                    0 : self.row_count, None
                ],
            )
            mem_copy(
                b,
                tile_slice(right, (self.tile_width, PROJECTION_KS), (0, first_k + ks)),
            )
            matmul(accumulator, a, b, init=init and ks == 0)

    @jit
    def matmul_resident(self, resident_l1, weight_l1):
        accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        for ks in range(TILE // PROJECTION_KS):
            a = from_tensor(
                self.l0a.next_write(),
                layout=make_layout(self.l0a_shape),
                data_format="nz",
            )
            b = self.l0b.next_write()
            mem_copy(
                a,
                tile_slice(resident_l1, (self.row_capacity, PROJECTION_KS), (0, ks))[
                    0 : self.row_count, None
                ],
            )
            mem_copy(b, tile_slice(weight_l1, (TILE, PROJECTION_KS), (0, ks)))
            matmul(accumulator, a, b, init=ks == 0)


class S4BetaProjectionStage(S4ProjectionStage):
    """保留完整的 NZ beta 分配及其 head 维度的物理填充。"""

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
        accumulator = from_tensor(
            self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz"
        )
        resident = Buffer(
            MemLoc.L1,
            weight_gm.dtype,
            weight_gm.layout,
            physical_layout=weight_gm.physical_layout,
        )
        _copy_weight_with_policy(resident, weight_gm, self.weight_l2_cache_ctl)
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


class S4LowRankStage(LowRankDecayStage):
    """融合 Fa/Fb，严格限定逻辑行范围，并保留 Fa 到 BF16 的舍入。"""

    @jit
    def project(self, decay, x, wa, wb, k_tiles, subblock):
        stage = self.projection_stage
        stage.matmul_hidden(x, wa, 0, k_tiles)
        result = from_tensor(
            stage.l0c.next_read(), layout=make_layout(stage.l0c_shape), data_format="nz"
        )
        mem_copy(self.fa_l1, result)
        for head in range(self.num_heads):
            _copy_weight_with_policy(
                self.fb_l1,
                tile_slice(wb, (TILE, TILE), (head, 0)),
                stage.weight_l2_cache_ctl,
            )
            stage.matmul_resident(self.fa_l1, self.fb_l1)
            stage.publish_result(
                decay[0 : stage.row_count, head * TILE : (head + 1) * TILE]
            )
            vec_sync_all()


class TP4S4AuxiliarySchedule:
    """计算 Beta 并融合 Fa/Fb，避免 beta 重排和 Fa 经 GM 中转。"""

    def __init__(self, heads):
        self.heads = heads
        self.beta_width = 32

    @jit
    def beta_panel(self, beta, x, weight, group, rows, policy):
        onchip_rewind(reset_sync_id=True)
        stage = S4BetaProjectionStage(rows, self.beta_width)
        stage.weight_l2_cache_ctl = policy
        hidden = tile_slice(
            x, make_tiler((rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)
        )
        target = tile_slice(
            beta, make_tiler((rows, self.beta_width), alignment=(16, 16)), (group, 0)
        )
        stage.project_to_gm(hidden, weight, target, 0, 56)
        vec_sync_all()

    @jit
    def decay_panel(self, decay, x, wa, wb, group, rows, policy):
        onchip_rewind(reset_sync_id=True)
        stage = S4ProjectionStage(rows)
        stage.weight_l2_cache_ctl = policy
        low_rank = S4LowRankStage(stage, self.heads)
        low_rank.project(
            tile_slice(
                decay,
                make_tiler((rows, self.heads * TILE), alignment=(16, 16)),
                (group, 0),
            ),
            tile_slice(
                x, make_tiler((rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)
            ),
            wa,
            wb,
            56,
            get_subblock_id(),
        )
        vec_sync_all()

    @jit
    def execute(self, decay, beta, fa, x, wa, wb, wbeta, rows, policy):
        for group in range(get_block_idx(), x.shape[0] // rows, get_block_num()):
            self.beta_panel(beta, x, wbeta, group, rows, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        for group in range(get_block_idx(), x.shape[0] // rows, get_block_num()):
            self.decay_panel(decay, x, wa, wb, group, rows, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)


class S4ProjectionScheduleFrontendOperations:
    @jit
    def main(
        self,
        q,
        k,
        v,
        gate,
        x,
        wqkv,
        wz,
        conv,
        indices,
        accepted,
        wc,
        rows,
        width,
        policy,
        qkv_only=False,
    ):
        self.main_rows = rows
        self.num_heads = self.heads
        groups = x.shape[0] // rows
        subblock = get_subblock_id()
        if width == 128:
            count = groups * (
                3 * self.heads if const_expr(qkv_only) else 4 * self.heads
            )
            for task in range(get_block_idx(), count, get_block_num()):
                head = task // groups
                group = task % groups
                self.panel(
                    q,
                    k,
                    v,
                    gate,
                    x,
                    wqkv,
                    wz,
                    conv,
                    indices,
                    accepted,
                    wc,
                    group,
                    head,
                    rows,
                    policy,
                )
        elif width == 256:
            count = groups * (
                3 * self.heads // 2 if const_expr(qkv_only) else 2 * self.heads
            )
            for task in range(get_block_idx(), count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = N256ProjectionStage(rows)
                projection.weight_l2_cache_ctl = policy
                convolution = ConvSiluStage(4, rows // 2, 128)
                batches = rows // 8
                history = Buffer(
                    MemLoc.UB, dtypes.bfloat16, make_layout((32 * 3 * TILE,))
                ).view(batches * 3, TILE)
                if macro < 3 * self.heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.heads // 2)
                first = group * (rows // 4) + subblock * batches
                self._prefetch_n256_panel(
                    convolution,
                    history,
                    conv,
                    indices,
                    accepted,
                    wc,
                    macro,
                    first,
                    batches,
                    0,
                )
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(
                    projection,
                    convolution,
                    history,
                    tile_slice(convolution.weight, (4, 128), (0, 0)),
                    q,
                    k,
                    v,
                    gate,
                    conv,
                    indices,
                    group,
                    0,
                    first,
                    batches,
                    subblock,
                    macro * 2,
                )
                # 将共用历史槽位复用于下一个 PA head 前，
                # 数据面板消费者先完成其 Vector 搬运。
                self._prefetch_n256_panel(
                    convolution,
                    history,
                    conv,
                    indices,
                    accepted,
                    wc,
                    macro,
                    first,
                    batches,
                    1,
                )
                vec_sync_all()
                projection.acquire_result1()
                self._consume_n384_panel(
                    projection,
                    convolution,
                    history,
                    tile_slice(convolution.weight, (4, 128), (1, 0)),
                    q,
                    k,
                    v,
                    gate,
                    conv,
                    indices,
                    group,
                    0,
                    first,
                    batches,
                    subblock,
                    macro * 2 + 1,
                )
        else:
            count = groups * (
                self.heads if const_expr(qkv_only) else 4 * self.heads // 3
            )
            for task in range(get_block_idx(), count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = N384ProjectionStage(rows, 0, 0)
                projection.weight_l2_cache_ctl = policy
                convolution = ConvSiluStage(4, rows // 2, 64)
                batches = rows // 8
                history = Buffer(
                    MemLoc.UB, dtypes.bfloat16, make_layout((16 * 3 * TILE,))
                ).view(batches * 3, TILE)
                if macro < self.heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.heads, 56)
                self.consume_triplet(
                    projection,
                    convolution,
                    history,
                    q,
                    k,
                    v,
                    gate,
                    conv,
                    indices,
                    accepted,
                    wc,
                    group,
                    macro,
                    group * (rows // 4) + subblock * batches,
                    batches,
                    subblock,
                )

    @jit
    def consume_triplet(
        self,
        projection,
        convolution,
        history,
        q,
        k,
        v,
        gate,
        conv,
        indices,
        accepted,
        wc,
        group,
        macro,
        first,
        batches,
        subblock,
    ):
        # 复用一个元数据槽位，避免 S4 的 M 维容纳两倍 batch 时，
        # 将 S8 三个数据面板对应的历史缓存分配扩大一倍。
        self._prefetch_n384_panel(
            convolution, history, conv, indices, accepted, wc, macro, first, batches, 0
        )
        vec_sync_all()
        projection.acquire_result0()
        self._consume_n384_panel(
            projection,
            convolution,
            history,
            tile_slice(convolution.weight, (4, 128), (0, 0)),
            q,
            k,
            v,
            gate,
            conv,
            indices,
            group,
            macro,
            first,
            batches,
            subblock,
            0,
        )
        self._prefetch_n384_panel(
            convolution, history, conv, indices, accepted, wc, macro, first, batches, 1
        )
        vec_sync_all()
        projection.acquire_result1()
        self._consume_n384_panel(
            projection,
            convolution,
            history,
            tile_slice(convolution.weight, (4, 128), (1, 0)),
            q,
            k,
            v,
            gate,
            conv,
            indices,
            group,
            macro,
            first,
            batches,
            subblock,
            1,
        )
        self._prefetch_n384_panel(
            convolution, history, conv, indices, accepted, wc, macro, first, batches, 2
        )
        vec_sync_all()
        projection.acquire_result2()
        self._consume_n384_panel(
            projection,
            convolution,
            history,
            tile_slice(convolution.weight, (4, 128), (2, 0)),
            q,
            k,
            v,
            gate,
            conv,
            indices,
            group,
            macro,
            first,
            batches,
            subblock,
            2,
        )

    @jit
    def panel(
        self,
        q,
        k,
        v,
        gate,
        x,
        wqkv,
        wz,
        conv,
        indices,
        accepted,
        wc,
        group,
        head,
        rows,
        policy,
    ):
        onchip_rewind(reset_sync_id=True)
        projection = S4ProjectionStage(rows)
        projection.weight_l2_cache_ctl = policy
        convolution = ConvSiluStage(4, rows // 2, 64)
        hidden = tile_slice(
            x, make_tiler((rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)
        )
        tile = make_tiler((rows, self.heads * TILE), alignment=(16, 16))
        self.run_qkvg_task(
            projection,
            convolution,
            hidden,
            tile_slice(q, tile, (group, 0)),
            tile_slice(k, tile, (group, 0)),
            tile_slice(v, tile, (group, 0)),
            tile_slice(gate, tile, (group, 0)),
            wqkv,
            wz,
            conv,
            indices,
            accepted,
            wc,
            0 if head < 3 * self.heads else 1,
            head if head < 3 * self.heads else head - 3 * self.heads,
            group * (rows // 4),
            rows // 4,
            get_subblock_id(),
            56,
        )

    @jit
    def run_qkvg_task(
        self,
        projection_stage: ProjectionStage,
        conv_stage: ConvSiluStage,
        hidden_gm: Tensor,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        qkv_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        projection_kind,
        projection_head,
        batch_start,
        batch_count,
        subblock_idx,
        k_tiles,
    ):
        """执行一个完整的 QKV+Conv 任务或门控投影任务。"""
        if projection_kind == 0:
            projection_stage.matmul_hidden(
                hidden_gm, qkv_weight_gm, projection_head, k_tiles
            )
            batches_per_subblock = batch_count // 2
            selected_history = Buffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((16 * (CONV_KERNEL - 1) * TILE,)),
            ).view(batches_per_subblock * (CONV_KERNEL - 1), TILE)
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    projection = candidate_head // self.num_heads
                    value_head = candidate_head - projection * self.num_heads
                    conv_stage.load_weight(
                        tile_slice(
                            conv_weight_gm[projection, value_head, None, None],
                            (CONV_KERNEL, TILE),
                            (0, 0),
                        )
                    )
                    for local_batch in range(batches_per_subblock):
                        batch_index = (
                            batch_start
                            + subblock_idx * batches_per_subblock
                            + local_batch
                        )
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                        history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                        if cache_index >= 0:
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for history_row in range(CONV_KERNEL - 1):
                                mem_copy(
                                    tile_slice(
                                        selected_history,
                                        (1, TILE),
                                        (
                                            local_batch * (CONV_KERNEL - 1)
                                            + history_row,
                                            0,
                                        ),
                                    ),
                                    tile_slice(
                                        state_view,
                                        (1, TILE),
                                        (history_offset + history_row, candidate_head),
                                    ),
                                )
            projection_stage.acquire_result()
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    for local_batch in range(batches_per_subblock):
                        batch_index = (
                            batch_start
                            + subblock_idx * batches_per_subblock
                            + local_batch
                        )
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index < 0:
                            conv_stage.zero_sequence(local_batch)
                        else:
                            history_view = tile_slice(
                                selected_history,
                                (CONV_KERNEL - 1, TILE),
                                (local_batch, 0),
                            )
                            conv_stage.install_history(history_view)
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for cache_row in range(2):
                                mem_copy(
                                    tile_slice(
                                        state_view,
                                        (1, TILE),
                                        (cache_row, candidate_head),
                                    ),
                                    tile_slice(
                                        history_view, (1, TILE), (cache_row + 1, 0)
                                    ),
                                )
                            conv_stage.convolve_sequence(
                                local_batch,
                                projection_stage.projection_fp32,
                                tile_slice(
                                    conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)
                                ),
                            )
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    for local_batch in range(batches_per_subblock):
                        batch_index = (
                            batch_start
                            + subblock_idx * batches_per_subblock
                            + local_batch
                        )
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index >= 0:
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for cache_token in range(self.seq_len):
                                mem_copy(
                                    tile_slice(
                                        state_view,
                                        (1, TILE),
                                        (cache_token + 2, candidate_head),
                                    ),
                                    tile_slice(
                                        conv_stage.raw_bf16,
                                        (1, TILE),
                                        (local_batch * self.seq_len + cache_token, 0),
                                    ),
                                )
            vec_sync_all()
            if projection_head < self.num_heads:
                projection_stage.publish_source(
                    tile_slice(
                        q_workspace_gm,
                        (projection_stage.row_capacity, TILE),
                        (0, projection_head),
                    ),
                    conv_stage.output_bf16,
                    subblock_idx,
                )
            elif projection_head < 2 * self.num_heads:
                projection_stage.publish_source(
                    tile_slice(
                        k_workspace_gm,
                        (projection_stage.row_capacity, TILE),
                        (0, projection_head - self.num_heads),
                    ),
                    conv_stage.output_bf16,
                    subblock_idx,
                )
            else:
                projection_stage.publish_source(
                    tile_slice(
                        v_workspace_gm,
                        (projection_stage.row_capacity, TILE),
                        (0, projection_head - 2 * self.num_heads),
                    ),
                    conv_stage.output_bf16,
                    subblock_idx,
                )
        else:
            projection_stage.project(
                hidden_gm, output_gate_weight_gm, projection_head, k_tiles
            )
            projection_stage.publish(
                tile_slice(
                    output_gate_workspace_gm,
                    (projection_stage.row_capacity, TILE),
                    (0, projection_head),
                ),
                subblock_idx,
            )
        vec_sync_all()


class TP8S4AuxiliarySchedule:
    """计算 Beta 并融合 Fa/Fb，避免 beta 重排和 Fa 经 GM 中转。"""

    def __init__(self, heads, pipelined=False):
        self.heads = heads
        self.beta_width = 16
        self.pipelined = pipelined

    @jit
    def beta_panel(self, beta, x, weight, group, rows, policy):
        onchip_rewind(reset_sync_id=True)
        stage = S4BetaProjectionStage(rows, self.beta_width)
        stage.weight_l2_cache_ctl = policy
        hidden = tile_slice(
            x, make_tiler((rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)
        )
        target = tile_slice(
            beta, make_tiler((rows, self.beta_width), alignment=(16, 16)), (group, 0)
        )
        stage.project_to_gm(hidden, weight, target, 0, 56)
        vec_sync_all()

    @jit
    def decay_panel(self, decay, x, wa, wb, group, rows, policy):
        onchip_rewind(reset_sync_id=True)
        stage = S4ProjectionStage(rows)
        stage.weight_l2_cache_ctl = policy
        low_rank = S4LowRankStage(stage, self.heads)
        low_rank.project(
            tile_slice(
                decay,
                make_tiler((rows, self.heads * TILE), alignment=(16, 16)),
                (group, 0),
            ),
            tile_slice(
                x, make_tiler((rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)
            ),
            wa,
            wb,
            56,
            get_subblock_id(),
        )
        vec_sync_all()

    @jit
    def split_decay(self, decay, beta, fa, x, wa, wb, wbeta, rows, policy):
        """让 Beta 与 Fa 共用任务池，再按行组与 head 分散 Fb。"""
        groups = x.shape[0] // rows
        rank = get_block_idx()
        if const_expr(self.pipelined):
            qkv_groups = x.shape[0] // TILE
            offset = (qkv_groups * self.heads) % get_block_num()
            rank = (rank - offset + get_block_num()) % get_block_num()
        for task in range(rank, 2 * groups, get_block_num()):
            if task < groups:
                self.beta_panel(beta, x, wbeta, task, rows, policy)
            else:
                group = task - groups
                onchip_rewind(reset_sync_id=True)
                stage = S4ProjectionStage(rows)
                stage.weight_l2_cache_ctl = policy
                hidden = tile_slice(
                    x, make_tiler((rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)
                )
                stage.project_to_gm(
                    hidden,
                    wa,
                    tile_slice(
                        fa, make_tiler((rows, TILE), alignment=(16, 16)), (group, 0)
                    ),
                    0,
                    56,
                )
                cube_sync_all()
                vec_sync_all()
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        for task in range(get_block_idx(), groups * self.heads, get_block_num()):
            group = task // self.heads
            head = task % self.heads
            onchip_rewind(reset_sync_id=True)
            stage = S4ProjectionStage(rows)
            panels = LowRankDecayStage(stage, self.heads)
            a, b = panels.fa_l1, panels.fb_l1
            mem_copy(
                a,
                tile_slice(
                    fa, make_tiler((rows, TILE), alignment=(16, 16)), (group, 0)
                ),
            )
            _copy_weight_with_policy(b, tile_slice(wb, (TILE, TILE), (head, 0)), policy)
            stage.matmul_resident(a, b)
            stage.publish_result(
                tile_slice(
                    decay, make_tiler((rows, TILE), alignment=(16, 16)), (group, head)
                )
            )
            cube_sync_all()
            vec_sync_all()
        global_sync_all()
        onchip_rewind(reset_sync_id=True)

    @jit
    def execute(self, decay, beta, fa, x, wa, wb, wbeta, rows, policy):
        # 完整行块较多时，让原先串行的 Fb head 在 AIC 间并行。
        if const_expr(self.pipelined):
            self.split_decay(decay, beta, fa, x, wa, wb, wbeta, rows // 2, policy)
        elif get_block_num() == 32 and rows == TILE and x.shape[0] >= 2 * TILE:
            self.split_decay(decay, beta, fa, x, wa, wb, wbeta, rows, policy)
        else:
            self.execute_fused(decay, beta, x, wa, wb, wbeta, rows, policy)

    @jit
    def execute_fused(self, decay, beta, x, wa, wb, wbeta, rows, policy):
        for group in range(get_block_idx(), x.shape[0] // rows, get_block_num()):
            self.beta_panel(beta, x, wbeta, group, rows, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        for group in range(get_block_idx(), x.shape[0] // rows, get_block_num()):
            self.decay_panel(decay, x, wa, wb, group, rows, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)


class TP16S4AuxiliarySchedule:
    """计算 Beta 并融合 Fa/Fb，避免 beta 重排和 Fa 经 GM 中转。"""

    def __init__(self, heads):
        self.heads = heads
        self.beta_width = 16

    @jit
    def beta_panel(self, beta, x, weight, group, rows, policy):
        onchip_rewind(reset_sync_id=True)
        stage = S4BetaProjectionStage(rows, self.beta_width)
        stage.weight_l2_cache_ctl = policy
        hidden = tile_slice(
            x, make_tiler((rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)
        )
        target = tile_slice(
            beta, make_tiler((rows, self.beta_width), alignment=(16, 16)), (group, 0)
        )
        stage.project_to_gm(hidden, weight, target, 0, 56)
        vec_sync_all()

    @jit
    def decay_panel(self, decay, x, wa, wb, group, rows, policy):
        onchip_rewind(reset_sync_id=True)
        stage = S4ProjectionStage(rows)
        stage.weight_l2_cache_ctl = policy
        low_rank = S4LowRankStage(stage, self.heads)
        low_rank.project(
            tile_slice(
                decay,
                make_tiler((rows, self.heads * TILE), alignment=(16, 16)),
                (group, 0),
            ),
            tile_slice(
                x, make_tiler((rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)
            ),
            wa,
            wb,
            56,
            get_subblock_id(),
        )
        vec_sync_all()

    @jit
    def execute(self, decay, beta, fa, x, wa, wb, wbeta, rows, policy):
        for group in range(get_block_idx(), x.shape[0] // rows, get_block_num()):
            self.beta_panel(beta, x, wbeta, group, rows, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        for group in range(get_block_idx(), x.shape[0] // rows, get_block_num()):
            self.decay_panel(decay, x, wa, wb, group, rows, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)


# S4 输出投影与递推流水。
class S4OutputProjectionStage(OutputProjectionStage):
    """输出投影仅处理有效行，在所有支持的核数配额下覆盖全部输出分块。"""

    def __init__(self, rows, heads, resident=False):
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
        if const_expr(self.resident_weight):
            if get_block_idx() < HIDDEN_SIZE // self.tile_width:
                _copy_weight_with_policy(
                    self.b_l1,
                    tile_slice(
                        weight,
                        (self.tile_width, self.num_heads * TILE),
                        (get_block_idx(), 0),
                    ),
                    self.weight_l2_cache_ctl,
                )

    @jit
    def project(self, out, gated, weight, heads, chunk):
        start = chunk * self.row_count
        wave = gated[start : start + self.row_count, None]
        for column in range(
            get_block_idx(), HIDDEN_SIZE // self.tile_width, get_block_num()
        ):
            accumulator = from_tensor(
                self.l0c.next_write(),
                layout=make_layout(self.l0c_shape),
                data_format="nz",
            )
            for kc in range(heads * TILE // self.kc):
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
                    _copy_weight_with_policy(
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


class TP4S4BackendSchedule:
    """在一次内核启动中融合 FP32 U 递推与仅处理有效行的输出投影。"""

    def __init__(self, heads):
        self.heads = heads

    @jit
    def execute(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        gamma,
        wo,
        alog,
        bias,
        initial,
        replay_u,
        replay_k,
        replay_decay,
        scale,
        lower,
        eps,
        rows,
        policy,
    ):
        recurrent = RecurrentStage(128, self.heads, Schedule())
        output_gate = OutputGateStage()
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        stride = 2 * get_block_num()
        for item in range(first, replay_u.indices.shape[0] * self.heads, stride):
            run_recurrent_wave(
                recurrent,
                output_gate,
                q,
                k,
                v,
                decay,
                gate,
                beta,
                initial,
                replay_u,
                replay_k,
                replay_decay,
                item,
                item + 1,
                replay_u.indices.shape[0],
                4,
                self.heads,
                128,
                scale,
                lower,
                eps,
                defer_final_snapshot=True,
            )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.project_output(out, q, wo, rows, policy)
        global_sync_all()

    @jit
    def project_output(self, out, gated, weight, rows, policy):
        stage = S4OutputProjectionStage(rows, self.heads)
        stage.weight_l2_cache_ctl = policy
        for chunk in range(out.shape[0] // rows):
            stage.project(out, gated, weight, self.heads, chunk)


@jit
def run_s4_raw_item(recurrent, context, batch, head, raw, item):
    """保留 FP32 原始输出和 FP32 U，检查点始终只读。"""
    q, k, v, decay, beta, initial, replay_u, replay_k, replay_decay, scale, lower = (
        context
    )
    recurrent.load_state(_checkpoint_head(initial, batch, head))
    base = batch * 4
    recurrent.prefetch_inputs(
        tile_slice(k, (1, 128), (base, head)),
        tile_slice(q, (1, 128), (base, head)),
        tile_slice(decay, (1, 128), (base, head)),
        tile_slice(v, (1, 128), (base, head)),
        tile_slice(beta, (1, 1), (base, head)),
    )
    for token in range(4):
        recurrent.normalize_qk(scale)
        recurrent.publish_replay_k(
            tile_slice(replay_head(replay_k, batch, head), (1, 128), (token, 0))
        )
        recurrent.activate_g_beta(lower, head)
        recurrent.publish_replay_decay(
            tile_slice(replay_head(replay_decay, batch, head), (1, 128), (token, 0))
        )
        if token + 1 < 4:
            recurrent.prefetch_inputs(
                tile_slice(k, (1, 128), (base + token + 1, head)),
                tile_slice(q, (1, 128), (base + token + 1, head)),
                tile_slice(decay, (1, 128), (base + token + 1, head)),
                tile_slice(v, (1, 128), (base + token + 1, head)),
                tile_slice(beta, (1, 1), (base + token + 1, head)),
            )
        recurrent.compute_delta()
        recurrent.publish_replay_u(
            tile_slice(replay_head(replay_u, batch, head), (1, 128), (token, 0))
        )
        recurrent.update_state()
        mem_copy(tile_slice(raw, (1, 128), (item // 64 * 4 + token, 0)), recurrent.out)


class S4PipelinedBackendSchedule(TP4S4BackendSchedule):
    """按完整行块发布输出投影，并预取下一项递推状态。"""

    @jit
    def execute(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        gamma,
        wo,
        alog,
        bias,
        initial,
        replay_u,
        replay_k,
        replay_decay,
        scale,
        lower,
        eps,
        rows,
        policy,
    ):
        recurrent = RecurrentStage(128, self.heads, Schedule(), state_buffer_depth=2)
        output_gate = OutputGateStage()
        stage = S4OutputProjectionStage(rows, self.heads)
        stage.weight_l2_cache_ctl = policy
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        stride = 2 * get_block_num()
        batch = replay_u.indices.shape[0]
        total = batch * self.heads
        if first < total:
            prefetch_recurrent_item(
                recurrent,
                output_gate,
                q,
                k,
                v,
                decay,
                gate,
                beta,
                first,
                batch,
                4,
                self.heads,
                128,
            )
            prefetch_checkpoint_state(
                recurrent,
                initial,
                replay_k,
                replay_decay,
                first,
                batch,
                4,
                self.heads,
                128,
            )
        # 每个完整发布块对应一组连续 batch，AIV 可在 Cube 投影时递推下一组。
        chunk_items = rows // S4_SEQUENCE_LENGTH * self.heads
        for slot in range(ceil_div(total, stride)):
            item = slot * stride + first
            if item < total:
                run_recurrent_wave(
                    recurrent,
                    output_gate,
                    q,
                    k,
                    v,
                    decay,
                    gate,
                    beta,
                    initial,
                    replay_u,
                    replay_k,
                    replay_decay,
                    item,
                    item + 1,
                    batch,
                    4,
                    self.heads,
                    128,
                    scale,
                    lower,
                    eps,
                    defer_final_snapshot=True,
                    first_inputs_prefetched=True,
                    first_state_prefetched=True,
                    next_item_stride=stride,
                    checkpoint_prefetched=True,
                )
            ready_before = slot * stride // chunk_items
            ready_after = (
                (slot + 1) * stride if (slot + 1) * stride < total else total
            ) // chunk_items
            if ready_after > ready_before:
                publish_vector_grid_to_cube(3, 4, ack_flag=5)
                for chunk in range(ready_before, ready_after):
                    stage.project(out, q, wo, self.heads, chunk)
                cube_sync_all()
        global_sync_all()


class S4TP16Output:
    """AIC 数量至少为 28 且容量允许时，跨 S4 行组将各 OProj 权重分片保留在 L1。"""

    @jit
    def execute(self, out, gated, weight, rows, policy):
        if get_block_num() >= 28:
            # 将驻留 A 的容量限制为 M64，为完整的 N256xK768 权重分片
            # 留出空间，保持在原有 TP16 的 L1 容量预算内。
            self.project(out, gated, weight, rows if rows <= 64 else 64, policy, True)
        else:
            self.project(out, gated, weight, rows, policy, False)

    @jit
    def project(self, out, gated, weight, rows, policy, resident):
        stage = S4OutputProjectionStage(rows, TP16_HEADS, resident)
        stage.weight_l2_cache_ctl = policy
        stage.prefetch_weight(weight)
        for chunk in range(out.shape[0] // rows):
            stage.project(out, gated, weight, TP16_HEADS, chunk)


class TP16S4BackendSchedule:
    """在一次内核启动中融合 FP32 U 递推与仅处理有效行的输出投影。"""

    def __init__(self, heads):
        self.heads = heads
        self.tp16_output = S4TP16Output()

    @jit
    def execute(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        gamma,
        wo,
        alog,
        bias,
        initial,
        replay_u,
        replay_k,
        replay_decay,
        scale,
        lower,
        eps,
        rows,
        policy,
    ):
        recurrent = RecurrentStage(128, self.heads, Schedule())
        output_gate = OutputGateStage()
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        stride = 2 * get_block_num()
        for item in range(first, replay_u.indices.shape[0] * self.heads, stride):
            run_recurrent_wave(
                recurrent,
                output_gate,
                q,
                k,
                v,
                decay,
                gate,
                beta,
                initial,
                replay_u,
                replay_k,
                replay_decay,
                item,
                item + 1,
                replay_u.indices.shape[0],
                4,
                self.heads,
                128,
                scale,
                lower,
                eps,
                defer_final_snapshot=True,
            )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.project_output(out, q, wo, rows, policy)
        global_sync_all()

    @jit
    def project_output(self, out, gated, weight, rows, policy):
        self.tp16_output.execute(out, gated, weight, rows, policy)
