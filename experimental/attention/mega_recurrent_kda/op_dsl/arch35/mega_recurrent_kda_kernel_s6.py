# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega KDA S6 专用流水，按批量组织窗口、分头和片上流水。"""

from __future__ import annotations

from cannbotdsl import MemLoc, PIPE, dtypes, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    update_mask,
    vadd,
    vadds,
    vcast,
    vdiv,
    vdups,
    vexp,
    vload,
    vload_broadcast,
    vmul,
    vmuls,
    vneg,
    vstore,
)
from cannbotdsl.ops.sync import (
    cube_sync_all,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    global_sync_all,
    onchip_rewind,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import from_tensor, tile_slice

if __package__:
    from .mega_recurrent_kda_common import (
        FP32_VECTOR_SIZE,
        HEAD_DIM,
        PROJ_TILE_K,
        PROJ_TILE_M,
        PROJ_TILE_N,
        QKV_COUNT,
        ReplayPool,
        S6_BETA_TILE_WIDTH,
        replay_head,
    )
    from .mega_recurrent_kda_cube_common import (
        LowRankDecayStage,
        S4ProjectionStage,
        S6B1PrefetchProjectionStage,
        S6B1QKVTile,
        S6B1WideAuxiliary,
        S6ExactOutput,
        S6ExactQKV,
        S6Head48Projection,
        S6HeadFlowProjection,
        S6OutputTile,
        S6PairedLowRankStage,
        S6ProjectionStage,
    )
    from .mega_recurrent_kda_kernel import (
        S6ReplayDecayStage,
        VariableLengthMegaKernel,
        _WindowTransfer,
    )
    from .mega_recurrent_kda_vector_common import (
        CompactHeadStage,
        ConvOnChipS6,
        ConvOnChipS6Head48,
        ConvSmallBlockS6,
        ConvWindowS6,
        RotatedCompactHeadStage,
        SequenceRecurrentStage,
    )
else:
    from mega_recurrent_kda_common import (
        FP32_VECTOR_SIZE,
        HEAD_DIM,
        PROJ_TILE_K,
        PROJ_TILE_M,
        PROJ_TILE_N,
        QKV_COUNT,
        ReplayPool,
        S6_BETA_TILE_WIDTH,
        replay_head,
    )
    from mega_recurrent_kda_cube_common import (
        LowRankDecayStage,
        S4ProjectionStage,
        S6B1PrefetchProjectionStage,
        S6B1QKVTile,
        S6B1WideAuxiliary,
        S6ExactOutput,
        S6ExactQKV,
        S6Head48Projection,
        S6HeadFlowProjection,
        S6OutputTile,
        S6PairedLowRankStage,
        S6ProjectionStage,
    )
    from mega_recurrent_kda_kernel import (
        S6ReplayDecayStage,
        VariableLengthMegaKernel,
        _WindowTransfer,
    )
    from mega_recurrent_kda_vector_common import (
        CompactHeadStage,
        ConvOnChipS6,
        ConvOnChipS6Head48,
        ConvSmallBlockS6,
        ConvWindowS6,
        RotatedCompactHeadStage,
        SequenceRecurrentStage,
    )


class S6PipelinedHeadStage:
    """Publish independent QKV heads while auxiliary cores execute in parallel."""

    def __init__(
        self, heads, rows=128, precise_div=False, group_heads=0, prefetch=False
    ):
        # 按头数和行分块配置投影。
        self.group_heads = int(group_heads) if group_heads else int(heads)
        self.stream_aux = (
            int(rows) == 16 and int(group_heads) > 0 and int(group_heads) < int(heads)
        )
        self.precise_div = bool(precise_div)
        self.prefetch = bool(prefetch)
        self.heads = heads
        self.rows = int(rows)
        self.panel_rows = min(self.rows, 128)
        self.aux_rows = (
            (self.rows + self.panel_rows - 1) // self.panel_rows * self.panel_rows
        )

    @jit
    def execute(
        self,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wga,
        wgb,
        qkv_projection,
        decay,
        beta,
        gate,
        convolved,
        conv,
        indices,
        accepted,
        seq_offsets,
        conv_weight,
        conv_stride,
        window_start,
        window_end,
        first_sequence,
        uniform_length,
    ):
        # 按头和行分块执行投影与卷积。
        block = get_block_idx()
        qkv_cores = get_block_num() - 4
        # 主投影核负责 QKV 与卷积，剩余核按辅助任务号分工。
        if block < qkv_cores:
            projection = S6ProjectionStage(self.rows, prefetch=self.prefetch)
            convolution = ConvWindowS6(precise_silu_div=self.precise_div)
            rounds = (3 * self.group_heads + qkv_cores - 1 - block) // qkv_cores
            for iteration in range(rounds):
                task = block + iteration * qkv_cores
                channel = (
                    task // self.group_heads * self.heads + task % self.group_heads
                )
                projection.project_tile(qkv_projection, x, wqkv, 0, channel)
                cube_sync_block_arrive(PIPE.FIXPIPE, 4 + iteration % 10, mode=2)
                vec_sync_block_wait(PIPE.S, 4 + iteration % 10, mode=2)
                convolution.convolve(
                    convolved,
                    qkv_projection,
                    conv,
                    indices,
                    accepted,
                    seq_offsets,
                    conv_weight,
                    conv_stride,
                    window_start,
                    window_end,
                    first_sequence,
                    uniform_length,
                    channel,
                )
                # Smaller core quotas need more heads per core. Drain before
                # reusing the finite ready-flag range [4, 13].
                if iteration % 10 == 9:
                    vec_sync_block_arrive(PIPE.MTE3, 14, mode=2)
                    cube_sync_block_wait(PIPE.S, 14, mode=2)
            if rounds % 10 != 0:
                vec_sync_block_arrive(PIPE.MTE3, 14, mode=2)
                cube_sync_block_wait(PIPE.S, 14, mode=2)
        else:
            onchip_rewind(reset_sync_id=True)
            auxiliary = block - qkv_cores
            # beta 按行分块计算，每个分块覆盖本地所有头的标量系数。
            if auxiliary == 3:
                beta_stage = S4ProjectionStage(self.panel_rows, 64)
                beta_stage.weight_l2_cache_ctl = 4
                for panel in range(self.aux_rows // self.panel_rows):
                    beta_stage.project_to_gm(
                        x[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        wbeta,
                        beta[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        0,
                        x.shape[1] // 128,
                    )
            # Rewinding allocations does not wait for Beta's in-flight DMA.
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)
            # Independent A copies avoid a subgroup-wide dependency on QKV cores.
            projection = S4ProjectionStage(self.panel_rows)
            projection.weight_l2_cache_ctl = 4
            low_rank = LowRankDecayStage(
                projection,
                self.group_heads // 2 if self.stream_aux else self.heads // 2,
            )
            first_head = (auxiliary % 2) * (
                self.group_heads // 2 if self.stream_aux else self.heads // 2
            )
            begin = first_head * 128
            end = (
                begin
                + (self.group_heads // 2 if self.stream_aux else self.heads // 2) * 128
            )
            for panel in range(self.aux_rows // self.panel_rows):
                if auxiliary < 2:
                    low_rank.project(
                        decay[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            begin:end,
                        ],
                        x[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        wa,
                        wb[begin:end, None],
                        x.shape[1] // 128,
                        get_subblock_id(),
                        (x[16:32, 0:128] if auxiliary < 2 else x[32:48, 0:128])
                        if self.stream_aux
                        else None,
                        auxiliary % 2 == 0,
                    )
                else:
                    low_rank.project(
                        gate[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            begin:end,
                        ],
                        x[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        wga,
                        wgb[begin:end, None],
                        x.shape[1] // 128,
                        get_subblock_id(),
                        (x[16:32, 0:128] if auxiliary < 2 else x[32:48, 0:128])
                        if self.stream_aux
                        else None,
                        auxiliary % 2 == 0,
                    )


# 单批次路径缓存的 QKV 平面数。
B1_CACHED_QKV_PLANES = 1


class S6B1WideProjectionPipeline:
    """Publish independent QKV heads while auxiliary cores execute in parallel."""

    def __init__(self, heads, rows=128, precise_div=False, group_heads=0):
        # 按头数和行分块配置投影。
        self.group_heads = int(group_heads) if group_heads else int(heads)
        self.stream_aux = (
            int(rows) == 16 and int(group_heads) > 0 and int(group_heads) < int(heads)
        )
        self.precise_div = bool(precise_div)
        self.heads = heads
        self.rows = int(rows)
        self.panel_rows = min(self.rows, 128)
        self.aux_rows = (
            (self.rows + self.panel_rows - 1) // self.panel_rows * self.panel_rows
        )

    @jit
    def execute(
        self,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wga,
        wgb,
        qkv_projection,
        decay,
        beta,
        gate,
        convolved,
        conv,
        indices,
        accepted,
        seq_offsets,
        conv_weight,
        conv_stride,
        window_start,
        window_end,
        first_sequence,
        uniform_length,
        paired_replay=False,
    ):
        # 按头和行分块执行投影与卷积。
        block = get_block_idx()
        qkv_cores = get_block_num() - 4
        if block < qkv_cores:
            projection = S6B1QKVTile()
            convolution = ConvWindowS6(
                precise_silu_div=self.precise_div,
                single_aiv=True,
                return_state_slot=False,
            )
            head_pairs = self.group_heads // 2
            rounds = (QKV_COUNT * head_pairs + qkv_cores - 1 - block) // qkv_cores
            phase = block % QKV_COUNT
            for iteration in range(rounds):
                pair = block
                plane = iteration + phase
                # 计算核心数与头数不同时需要重排任务，确保每个投影头只处理一次。
                if qkv_cores != head_pairs:
                    task = block + iteration * qkv_cores
                    pair = task % head_pairs
                    plane = task // head_pairs + pair % QKV_COUNT
                if plane >= QKV_COUNT:
                    plane = plane - QKV_COUNT
                channel = plane * self.heads + 2 * pair
                # 可复用的权重优先放在片上，剩余投影按各自通道重新取数。
                if plane < B1_CACHED_QKV_PLANES:
                    projection.project_tile(qkv_projection, x, wqkv, 0, channel // 2, 0)
                else:
                    projection.project_tile(qkv_projection, x, wqkv, 0, channel // 2, 4)
                ready_flag = 4 + iteration % 10
                cube_sync_block_arrive(PIPE.FIXPIPE, ready_flag, mode=2)
                convolution.convolve(
                    convolved,
                    qkv_projection,
                    conv,
                    indices,
                    accepted,
                    seq_offsets,
                    conv_weight,
                    conv_stride,
                    window_start,
                    window_end,
                    first_sequence,
                    uniform_length,
                    channel + get_subblock_id(),
                    ready_flag,
                    paired_replay and indices.shape[0] == 1,
                )
                # Smaller core quotas need more heads per core. Drain before
                # reusing the finite ready-flag range [4, 13].
                if iteration % 10 == 9:
                    vec_sync_block_arrive(PIPE.MTE3, 14, mode=2)
                    cube_sync_block_wait(PIPE.S, 14, mode=2)
            # With one pair per Cube, the final convolution only feeds its own AIV.
            # The Cube can reuse its local projection scratch after publishing raw QKV.
            if not paired_replay:
                if rounds % 10 != 0:
                    vec_sync_block_arrive(PIPE.MTE3, 14, mode=2)
                    cube_sync_block_wait(PIPE.S, 14, mode=2)
        else:
            onchip_rewind(reset_sync_id=True)
            auxiliary = block - qkv_cores
            # 主投影以外的核心按辅助编号切分 beta 与门控、衰减任务。
            if auxiliary == 3:
                beta_stage = S4ProjectionStage(self.panel_rows, 64)
                beta_stage.weight_l2_cache_ctl = 4
                for panel in range(self.aux_rows // self.panel_rows):
                    beta_stage.project_to_gm(
                        x[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        wbeta,
                        beta[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        0,
                        x.shape[1] // 128,
                    )
            # Rewinding allocations does not wait for Beta's in-flight DMA.
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)
            stage = S6B1WideAuxiliary()
            begin = auxiliary % 2 * (self.group_heads // 2)
            if auxiliary < 2:
                stage.project(
                    decay,
                    x,
                    wa,
                    wb,
                    begin,
                    self.group_heads // 2,
                    x[16:32, 0:128],
                    auxiliary % 2 == 0,
                )
            else:
                stage.project(
                    gate,
                    x,
                    wga,
                    wgb,
                    begin,
                    self.group_heads // 2,
                    x[32:48, 0:128],
                    auxiliary % 2 == 0,
                )


class S6ProjectionOnlyStage:
    """Produce a complete future window while the Vector cores replay KDA."""

    def __init__(self, heads, rows=128):
        # 按头数和行分块配置投影。
        self.heads = heads
        self.rows = int(rows)
        self.panel_rows = min(int(rows), 128)

    @jit
    def project(
        self, x, wqkv, wa, wb, wbeta, wga, wgb, qkv_projection, decay, beta, gate
    ):
        # 按行分派主投影与辅助投影任务。
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        block = get_block_idx()
        qkv_cores = get_block_num() - 4
        if block < qkv_cores:
            projection = S6ProjectionStage(self.rows)
            # 只做投影时按通道跨步写入 QKV 工作区，卷积由后续阶段消费。
            for channel in range(block, 3 * self.heads, qkv_cores):
                projection.project_tile(qkv_projection, x, wqkv, 0, channel)
        else:
            onchip_rewind(reset_sync_id=True)
            auxiliary = block - qkv_cores
            if auxiliary == 3:
                beta_stage = S4ProjectionStage(self.panel_rows, 64)
                beta_stage.weight_l2_cache_ctl = 4
                for panel in range(self.rows // self.panel_rows):
                    beta_stage.project_to_gm(
                        x[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        wbeta,
                        beta[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        0,
                        x.shape[1] // 128,
                    )
            # beta 完成搬运后再重用片上空间，随后按头切分衰减和门控任务。
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)
            projection = S4ProjectionStage(self.panel_rows)
            projection.weight_l2_cache_ctl = 4
            low_rank = LowRankDecayStage(projection, self.heads // 2)
            begin = (auxiliary % 2) * (self.heads // 2) * 128
            end = begin + self.heads // 2 * 128
            for panel in range(self.rows // self.panel_rows):
                if auxiliary < 2:
                    low_rank.project(
                        decay[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            begin:end,
                        ],
                        x[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        wa,
                        wb[begin:end, None],
                        x.shape[1] // 128,
                        get_subblock_id(),
                    )
                else:
                    low_rank.project(
                        gate[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            begin:end,
                        ],
                        x[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        wga,
                        wgb[begin:end, None],
                        x.shape[1] // 128,
                        get_subblock_id(),
                    )


class S6ExactProjectionPipeline:
    """Publish independent QKV heads while auxiliary cores execute in parallel."""

    def __init__(
        self,
        heads,
        rows=128,
        precise_div=False,
        group_heads=0,
        prefetch=False,
        paired_owners=False,
    ):
        # 按头数和行分块配置投影。
        self.qkv_group = 4 if int(rows) <= 128 else 2
        self.group_heads = int(group_heads) if group_heads else int(heads)
        self.stream_aux = (
            int(rows) == 16 and int(group_heads) > 0 and int(group_heads) < int(heads)
        )
        self.precise_div = bool(precise_div)
        self.prefetch = bool(prefetch)
        self.paired_owners = paired_owners
        self.heads = heads
        self.rows = int(rows)
        self.panel_rows = min(self.rows, 128)
        self.aux_rows = (
            (self.rows + self.panel_rows - 1) // self.panel_rows * self.panel_rows
        )

    @jit
    def execute(
        self,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wga,
        wgb,
        qkv_projection,
        decay,
        beta,
        gate,
        convolved,
        conv,
        indices,
        accepted,
        seq_offsets,
        conv_weight,
        conv_stride,
        window_start,
        window_end,
        first_sequence,
        uniform_length,
    ):
        # 按头和行分块执行投影与卷积。
        block = get_block_idx()
        qkv_cores = get_block_num() - 4
        if block < qkv_cores:
            # 根据当前分组选择片上交接方式，交接缓冲必须覆盖同组的投影列。
            if const_expr(self.paired_owners):
                projection = S6HeadFlowProjection(
                    self.rows,
                    handoff=True,
                    weight_depth=7,
                    k0=32,
                    weight_panel=64,
                    shared_qk=True,
                )
                convolution = ConvOnChipS6(
                    precise_silu_div=self.precise_div,
                    single_aiv=True,
                    reuse_channel_weight=True,
                )
                query, key = projection.accumulate_qk(
                    x, wqkv, block, self.heads // 2 + block
                )
                channel = block * 2 + get_subblock_id()
                mem_copy(projection.handoff.next_write(), query.partition(dim=1))
                convolution.convolve(
                    convolved,
                    projection.handoff.next_read(),
                    conv,
                    indices,
                    accepted,
                    seq_offsets,
                    conv_weight,
                    conv_stride,
                    window_start,
                    window_end,
                    first_sequence,
                    uniform_length,
                    channel,
                )
                mem_copy(projection.handoff.next_write(), key.partition(dim=1))
                convolution.convolve(
                    convolved,
                    projection.handoff.next_read(),
                    conv,
                    indices,
                    accepted,
                    seq_offsets,
                    conv_weight,
                    conv_stride,
                    window_start,
                    window_end,
                    first_sequence,
                    uniform_length,
                    self.heads + channel,
                )
                projection.project_onchip(
                    qkv_projection, x, wqkv, 0, self.heads + block
                )
                convolution.convolve(
                    convolved,
                    projection.handoff.next_read(),
                    conv,
                    indices,
                    accepted,
                    seq_offsets,
                    conv_weight,
                    conv_stride,
                    window_start,
                    window_end,
                    first_sequence,
                    uniform_length,
                    2 * self.heads + channel,
                )
            else:
                projection = S6ExactQKV(self.rows)
                convolution = ConvWindowS6(
                    precise_silu_div=self.precise_div, reuse_channel_weight=True
                )
                rounds = (
                    3 * (self.group_heads // self.qkv_group) + qkv_cores - 1 - block
                ) // qkv_cores
                # 先按组宽拆解任务编号，再恢复该组在连续 QKV 列中的起点。
                for iteration in range(rounds):
                    task = block + iteration * qkv_cores
                    channel = (
                        task // (self.group_heads // self.qkv_group) * self.heads
                        + task % (self.group_heads // self.qkv_group) * self.qkv_group
                    )
                    projection.project_tile(qkv_projection, x, wqkv, 0, channel)
                    cube_sync_block_arrive(PIPE.FIXPIPE, 4 + iteration % 10, mode=2)
                    vec_sync_block_wait(PIPE.S, 4 + iteration % 10, mode=2)
                    # 一次投影产生多个头，按子组分别送入卷积，避免相邻头共用历史。
                    for subgroup in dsl_range(
                        0, self.qkv_group, 1, unroll=self.qkv_group
                    ):
                        convolution.convolve(
                            convolved,
                            qkv_projection,
                            conv,
                            indices,
                            accepted,
                            seq_offsets,
                            conv_weight,
                            conv_stride,
                            window_start,
                            window_end,
                            first_sequence,
                            uniform_length,
                            channel + subgroup,
                        )
                    # Smaller core quotas need more heads per core. Drain before
                    # reusing the finite ready-flag range [4, 13].
                    if iteration % 10 == 9:
                        vec_sync_block_arrive(PIPE.MTE3, 14, mode=2)
                        cube_sync_block_wait(PIPE.S, 14, mode=2)
                if rounds % 10 != 0:
                    vec_sync_block_arrive(PIPE.MTE3, 14, mode=2)
                    cube_sync_block_wait(PIPE.S, 14, mode=2)
        else:
            onchip_rewind(reset_sync_id=True)
            auxiliary = block - qkv_cores
            if auxiliary == 3:
                beta_stage = S4ProjectionStage(self.panel_rows, 64)
                beta_stage.weight_l2_cache_ctl = 4
                for panel in range(self.aux_rows // self.panel_rows):
                    beta_stage.project_to_gm(
                        x[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        wbeta,
                        beta[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        0,
                        x.shape[1] // 128,
                    )
            # Rewinding allocations does not wait for Beta's in-flight DMA.
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)
            if const_expr(self.paired_owners):
                # 按两半划分头范围，各辅助核只写自己负责的列。
                heads_per_core = self.heads // 2
                projection = S6PairedLowRankStage(self.panel_rows, heads_per_core)
                first = auxiliary % 2 * heads_per_core * HEAD_DIM
                last = first + heads_per_core * HEAD_DIM
                for panel in range(self.aux_rows // self.panel_rows):
                    begin = panel * self.panel_rows
                    end = begin + self.panel_rows
                    if auxiliary < 2:
                        projection.project_pairs(
                            decay[begin:end, first:last],
                            x[begin:end, None],
                            wa,
                            wb[first:last, None],
                        )
                    else:
                        projection.project_pairs(
                            gate[begin:end, first:last],
                            x[begin:end, None],
                            wga,
                            wgb[first:last, None],
                        )
            else:
                # Independent A copies avoid a subgroup-wide dependency on QKV cores.
                projection = S4ProjectionStage(self.panel_rows)
                projection.weight_l2_cache_ctl = 4
                low_rank = LowRankDecayStage(
                    projection,
                    self.group_heads // 2 if self.stream_aux else self.heads // 2,
                )
                first_head = (auxiliary % 2) * (
                    self.group_heads // 2 if self.stream_aux else self.heads // 2
                )
                begin = first_head * 128
                end = (
                    begin
                    + (self.group_heads // 2 if self.stream_aux else self.heads // 2)
                    * 128
                )
                for panel in range(self.aux_rows // self.panel_rows):
                    if auxiliary < 2:
                        low_rank.project(
                            decay[
                                panel * self.panel_rows : (panel + 1) * self.panel_rows,
                                begin:end,
                            ],
                            x[
                                panel * self.panel_rows : (panel + 1) * self.panel_rows,
                                None,
                            ],
                            wa,
                            wb[begin:end, None],
                            x.shape[1] // 128,
                            get_subblock_id(),
                            (x[16:32, 0:128] if auxiliary < 2 else x[32:48, 0:128])
                            if self.stream_aux
                            else None,
                            auxiliary % 2 == 0,
                        )
                    else:
                        low_rank.project(
                            gate[
                                panel * self.panel_rows : (panel + 1) * self.panel_rows,
                                begin:end,
                            ],
                            x[
                                panel * self.panel_rows : (panel + 1) * self.panel_rows,
                                None,
                            ],
                            wga,
                            wgb[begin:end, None],
                            x.shape[1] // 128,
                            get_subblock_id(),
                            (x[16:32, 0:128] if auxiliary < 2 else x[32:48, 0:128])
                            if self.stream_aux
                            else None,
                            auxiliary % 2 == 0,
                        )


def _s6_head_flow_auxiliary_panel_rows(rows):
    # 计算S6按头流水中每个辅助投影块覆盖的行数。
    panel_count = (rows + PROJ_TILE_M - 1) // PROJ_TILE_M
    row_alignment = 16
    second_panel_rows = rows - PROJ_TILE_M
    if panel_count == 2 and second_panel_rows <= PROJ_TILE_M // 4:
        # Round each half up to the ND-to-NZ row alignment.
        row_pair = 2 * row_alignment
        panel_rows = (rows + row_pair - 1) // row_pair * row_alignment
        return panel_rows
    return min(rows, PROJ_TILE_M)


@jit
def publish_s6_auxiliary(
    x,
    wa,
    wb,
    wga,
    wgb,
    gate,
    replay_decay,
    alog,
    bias,
    lower,
    total,
    auxiliary,
    panel_rows,
    panel_count,
    row_offset=0,
):
    # 计算并写出S6的衰减与门控分支。
    projection = S4ProjectionStage(panel_rows)
    projection.weight_l2_cache_ctl = 4
    heads_per_core = 16
    first_head = auxiliary % 4 * heads_per_core
    first = first_head * HEAD_DIM
    last = first + heads_per_core * HEAD_DIM
    if auxiliary < 4:
        decay_projection = S6ReplayDecayStage(projection, heads_per_core)
        decay_projection.load_alpha(alog)
        for panel in range(panel_count):
            begin = row_offset + panel * panel_rows
            stop = begin + panel_rows
            end = total if total < stop else stop
            decay_projection.project_to_replay(
                x[begin:stop, None],
                wa,
                wb[first:last, None],
                replay_decay,
                first_head,
                begin,
                end,
                bias,
                lower,
            )
    else:
        gate_projection = LowRankDecayStage(projection, heads_per_core)
        for panel in range(panel_count):
            begin = row_offset + panel * panel_rows
            end = begin + panel_rows
            gate_projection.project(
                gate[begin:end, first:last],
                x[begin:end, None],
                wga,
                wgb[first:last, None],
                x.shape[1] // PROJ_TILE_K,
                get_subblock_id(),
                None,
                True,
            )


@jit
def publish_s6_auxiliary_paired_gate(
    x,
    wa,
    wb,
    wga,
    wgb,
    gate,
    replay_decay,
    alog,
    bias,
    lower,
    total,
    auxiliary,
    panel_rows,
    panel_count,
    row_offset=0,
):
    # 将S6门控投影配对处理并发布衰减记录。
    heads_per_core = 16
    first_head = auxiliary % 4 * heads_per_core
    first = first_head * HEAD_DIM
    last = first + heads_per_core * HEAD_DIM
    if auxiliary < 4:
        projection = S4ProjectionStage(panel_rows)
        projection.weight_l2_cache_ctl = 4
        decay_projection = S6ReplayDecayStage(projection, heads_per_core)
        decay_projection.load_alpha(alog)
        for panel in range(panel_count):
            begin = row_offset + panel * panel_rows
            stop = begin + panel_rows
            end = total if total < stop else stop
            decay_projection.project_to_replay(
                x[begin:stop, None],
                wa,
                wb[first:last, None],
                replay_decay,
                first_head,
                begin,
                end,
                bias,
                lower,
            )
    else:
        gate_projection = S6PairedLowRankStage(panel_rows, heads_per_core)
        for panel in range(panel_count):
            begin = row_offset + panel * panel_rows
            end = begin + panel_rows
            gate_projection.project_pairs(
                gate[begin:end, first:last],
                x[begin:end, None],
                wga,
                wgb[first:last, None],
            )


@jit
def project_s6_auxiliary_rows(
    x,
    wa,
    wb,
    wbeta,
    wga,
    wgb,
    beta,
    gate,
    replay_decay,
    alog,
    bias,
    lower,
    total,
    auxiliary,
    rows,
    panel_rows,
    paired_gate=False,
):
    # 处理指定行范围内的beta、衰减和门控投影。
    full_panels = rows // panel_rows
    tail_begin = full_panels * panel_rows
    tail_rows = rows - tail_begin
    # beta 单独分配，完整行块和不足一块的尾行分别处理。
    if auxiliary == 7:
        if const_expr(full_panels > 0):
            beta_stage = S4ProjectionStage(panel_rows, S6_BETA_TILE_WIDTH)
            beta_stage.weight_l2_cache_ctl = 4
            for panel in range(full_panels):
                begin = panel * panel_rows
                end = begin + panel_rows
                beta_stage.project_to_gm(
                    x[begin:end, None],
                    wbeta,
                    beta[begin:end, None],
                    0,
                    x.shape[1] // PROJ_TILE_K,
                )
        if const_expr(tail_rows > 0):
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)
            tail_beta = S4ProjectionStage(tail_rows, S6_BETA_TILE_WIDTH)
            tail_beta.weight_l2_cache_ctl = 4
            tail_beta.project_to_gm(
                x[tail_begin:rows, None],
                wbeta,
                beta[tail_begin:rows, None],
                0,
                x.shape[1] // PROJ_TILE_K,
            )
    cube_sync_all()
    vec_sync_all()
    onchip_rewind(reset_sync_id=True)
    if const_expr(full_panels > 0):
        # 配对路径一次处理两组门控结果，其他布局沿用单组发布。
        if const_expr(paired_gate):
            publish_s6_auxiliary_paired_gate(
                x,
                wa,
                wb,
                wga,
                wgb,
                gate,
                replay_decay,
                alog,
                bias,
                lower,
                total,
                auxiliary,
                panel_rows,
                full_panels,
            )
        else:
            publish_s6_auxiliary(
                x,
                wa,
                wb,
                wga,
                wgb,
                gate,
                replay_decay,
                alog,
                bias,
                lower,
                total,
                auxiliary,
                panel_rows,
                full_panels,
            )
    # 尾部使用剩余行数重新确定视图，防止沿用完整块的写回范围。
    if const_expr(tail_rows > 0):
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        if const_expr(paired_gate):
            publish_s6_auxiliary_paired_gate(
                x,
                wa,
                wb,
                wga,
                wgb,
                gate,
                replay_decay,
                alog,
                bias,
                lower,
                total,
                auxiliary,
                tail_rows,
                1,
                row_offset=tail_begin,
            )
        else:
            publish_s6_auxiliary(
                x,
                wa,
                wb,
                wga,
                wgb,
                gate,
                replay_decay,
                alog,
                bias,
                lower,
                total,
                auxiliary,
                tail_rows,
                1,
                row_offset=tail_begin,
            )


class S6HeadFlowProjectionPipeline:
    def __init__(self, heads, rows, live_rows=0):
        # 配置按头流水的分块及阶段交接方式。
        self.heads = int(heads)
        self.rows = int(live_rows or rows)
        self.panel_rows = _s6_head_flow_auxiliary_panel_rows(rows)

    @jit
    def execute(
        self,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wga,
        wgb,
        qkv_projection,
        decay,
        beta,
        gate,
        convolved,
        conv,
        indices,
        accepted,
        seq_offsets,
        conv_weight,
        conv_stride,
        total,
        replay_decay,
        alog,
        bias,
        lower,
    ):
        # 按头组衔接投影、卷积、递推和输出。
        block = get_block_idx()
        # 前 24 个核推进按头的主投影，后面的核只领取辅助任务。
        if block < 24:
            # Two N256 FP32 accumulators fit in the 256 KiB L0C through M128.
            shared_qk = self.rows * 256 * 2 * 4 <= 256 * 1024
            projection = S6HeadFlowProjection(
                self.rows, handoff=True, shared_qk=shared_qk
            )
            convolution = ConvOnChipS6(
                precise_silu_div=False, single_aiv=True, reuse_channel_weight=True
            )
            if const_expr(shared_qk):
                query, key = projection.accumulate_qk(
                    x, wqkv, block, self.heads // 2 + block
                )
                channel = block * 2 + get_subblock_id()
                mem_copy(projection.handoff.next_write(), query.partition(dim=1))
                convolution.convolve(
                    convolved,
                    projection.handoff.next_read(),
                    conv,
                    indices,
                    accepted,
                    seq_offsets,
                    conv_weight,
                    conv_stride,
                    0,
                    total,
                    0,
                    6,
                    channel,
                )
                mem_copy(projection.handoff.next_write(), key.partition(dim=1))
                convolution.convolve(
                    convolved,
                    projection.handoff.next_read(),
                    conv,
                    indices,
                    accepted,
                    seq_offsets,
                    conv_weight,
                    conv_stride,
                    0,
                    total,
                    0,
                    6,
                    self.heads + channel,
                )
                projection.project_onchip(
                    qkv_projection, x, wqkv, 0, self.heads + block
                )
                convolution.convolve(
                    convolved,
                    projection.handoff.next_read(),
                    conv,
                    indices,
                    accepted,
                    seq_offsets,
                    conv_weight,
                    conv_stride,
                    0,
                    total,
                    0,
                    6,
                    2 * self.heads + channel,
                )
            else:
                for iteration in dsl_range(0, 3, 1, unroll=3):
                    task = block + iteration * 24
                    channel = task // 24 * 64 + task % 24 * 2
                    projection.project_onchip(qkv_projection, x, wqkv, 0, channel // 2)
                    raw_slot = projection.handoff.next_read()
                    convolution.convolve(
                        convolved,
                        raw_slot,
                        conv,
                        indices,
                        accepted,
                        seq_offsets,
                        conv_weight,
                        conv_stride,
                        0,
                        total,
                        0,
                        6,
                        channel + get_subblock_id(),
                    )
        else:
            onchip_rewind(reset_sync_id=True)
            project_s6_auxiliary_rows(
                x,
                wa,
                wb,
                wbeta,
                wga,
                wgb,
                beta,
                gate,
                replay_decay,
                alog,
                bias,
                lower,
                total,
                block - 24,
                self.rows,
                self.panel_rows,
                paired_gate=True,
            )


class S6Head48ProjectionPipeline:
    def __init__(self, heads, rows):
        # 配置48头分组路径的行数与任务交接。
        self.heads = int(heads)
        self.rows = int(rows)

    @jit
    def execute(
        self,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wga,
        wgb,
        qkv_projection,
        decay,
        beta,
        gate,
        convolved,
        conv,
        indices,
        accepted,
        seq_offsets,
        conv_weight,
        conv_stride,
        total,
        replay_decay,
        alog,
        bias,
        lower,
    ):
        # 按头和行分块执行投影与卷积。
        block = get_block_idx()
        if block < 24:
            projection = S6Head48Projection(self.rows, handoff=True)
            convolution = ConvOnChipS6Head48()
            for iteration in dsl_range(0, 2, 1, unroll=2):
                task = block + iteration * 24
                channel = task // 16 * 64 + task % 16 * 3
                for part in dsl_range(0, 2, 1, unroll=2):
                    column = channel * HEAD_DIM + part * projection.n
                    projection.project_at(qkv_projection, x, wqkv, column)
                    local_raw = projection.handoff.next_read()
                    lane_start = column + get_subblock_id() * convolution.columns
                    convolution.convolve_tile(
                        convolved,
                        local_raw,
                        conv,
                        indices,
                        accepted,
                        conv_weight,
                        conv_stride,
                        self.heads,
                        lane_start,
                    )
        else:
            onchip_rewind(reset_sync_id=True)
            project_s6_auxiliary_rows(
                x,
                wa,
                wb,
                wbeta,
                wga,
                wgb,
                beta,
                gate,
                replay_decay,
                alog,
                bias,
                lower,
                total,
                block - 24,
                self.rows,
                PROJ_TILE_M,
            )


# S6 流水和主机选型共用的核数、前缀头数和行对齐粒度。
_S6_CUBES = 32
_S6_EXACT_PREFIX_HEADS = 56
_S6_EXACT_ROW_ALIGNMENT = 16


class S6PipelinedKernel(_WindowTransfer, VariableLengthMegaKernel):
    """Alternate KDA/projection and Conv/output phases over two workspaces."""

    def __init__(self, heads, hidden_size, use_fixed_seq_len, low_rank_gate=False):
        # 配置窗口流水的递推和输出处理方式。
        self.checkpoint_accumulator_fma = False
        self.rolling_six_coefficients = False
        self.narrow_beta = False
        super().__init__(heads, hidden_size, use_fixed_seq_len, low_rank_gate)
        self.use_native_div = True
        self.use_s6_bulk_replay = True
        self.paired_owners = False
        self.live_input_rows = 0
        self.use_local_tail = False
        self.use_exact_m32 = False

    @jit
    def prepare_input(self, x, padded, window):
        self._prepare_input(x, padded, window, 252)

    @jit
    def prepare_single_projection_input(self, x, padded, rows):
        # Only initialize rows covered by the projection schedules.
        lane = get_block_idx() * 2 + get_subblock_id()
        lanes = get_block_num() * 2
        live = x.shape[0]
        row = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, self.hidden_size)))
        for index in range(lane, live, lanes):
            mem_copy(row, x[index : index + 1, None])
            mem_copy(padded[index : index + 1, None], row)
        if lane < rows - live:
            mem_copy(row, x[live - 1 : live, None])
            for offset in range(lane, rows - live, lanes):
                index = live + offset
                mem_copy(padded[index : index + 1, None], row)

    @jit
    def copy_output(self, out, padded, window):
        self._copy_output(out, padded, window, 252)

    @jit
    def replay_window(
        self,
        gated,
        convolved,
        decay,
        beta,
        gate,
        gamma,
        alog,
        bias,
        checkpoint,
        indices,
        seq_offsets,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        window,
        total,
        head_begin=0,
        head_end=0,
        stage=None,
    ):
        # 按窗口边界选择状态槽并执行递推。
        start = window * 252
        end = start + 252
        if end > total:
            end = total
        first = start // 6
        last = end // 6
        selected = indices[first:last,]
        replay_u_pool = ReplayPool(replay_u, selected, u_stride, self.heads, record_s)
        replay_k_pool = ReplayPool(replay_k, selected, k_stride, self.heads, record_s)
        replay_decay_pool = ReplayPool(
            replay_decay, selected, decay_stride, self.heads, record_s
        )
        # 调用方已绑定递推阶段时直接复用，否则按本窗口配置创建并设置数值模式。
        if const_expr(stage is None):
            stage = SequenceRecurrentStage(
                self.heads,
                use_token_window=True,
                use_aiv_subblocks=True,
                use_fixed_seq_len=True,
                use_strict_math=True,
                prefetch_state=True,
                use_native_div=self.use_native_div,
                use_s6_bulk_replay=self.use_s6_bulk_replay,
            )
            stage.checkpoint_accumulator_fma = self.checkpoint_accumulator_fma
            stage.rolling_six_coefficients = self.rolling_six_coefficients
            stage.narrow_beta = self.narrow_beta
        stage.replay(
            gated,
            convolved,
            decay,
            beta,
            gate,
            gamma,
            alog,
            bias,
            checkpoint,
            selected,
            seq_offsets,
            replay_u_pool,
            replay_k_pool,
            replay_decay_pool,
            checkpoint_stride,
            scale,
            lower,
            eps,
            start,
            end,
            carry0,
            carry1,
            first,
            6,
            head_begin,
            head_end,
        )

    @kernel
    def pipeline(
        self,
        out,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        wga,
        wgb,
        gamma,
        wo,
        wc,
        conv,
        checkpoint,
        indices,
        accepted,
        cu,
        alog,
        bias,
        replay_u,
        replay_k,
        replay_decay,
        padded_x,
        raw,
        decay,
        beta,
        gate,
        convolved,
        gated,
        padded_out,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        uniform_length,
    ):
        # 组织窗口内投影、卷积、递推和输出投影的执行顺序。
        # 按有效 token 数挑选能容纳完整请求的最小单窗口路径，一个 S6 请求占六行。
        if x.shape[0] == 6:
            onchip_rewind(reset_sync_id=True)
            small = S6HeadGroupedStage(self.heads, self.hidden_size, 16, 32)
            small.execute(
                out,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                wga,
                wgb,
                gamma,
                wo,
                wc,
                conv,
                checkpoint,
                indices,
                accepted,
                cu,
                alog,
                bias,
                replay_u,
                replay_k,
                replay_decay,
                padded_x,
                raw,
                decay,
                beta,
                gate,
                convolved,
                gated,
                padded_out,
                conv_stride,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                uniform_length,
            )
        elif x.shape[0] <= 60:
            onchip_rewind(reset_sync_id=True)
            single64 = S6SingleWindowStage(self.heads, self.hidden_size, 64)
            single64.execute(
                out,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                wga,
                wgb,
                gamma,
                wo,
                wc,
                conv,
                checkpoint,
                indices,
                accepted,
                cu,
                alog,
                bias,
                replay_u,
                replay_k,
                replay_decay,
                padded_x,
                raw,
                decay,
                beta,
                gate,
                convolved,
                gated,
                padded_out,
                conv_stride,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                uniform_length,
            )
        elif x.shape[0] <= 126:
            onchip_rewind(reset_sync_id=True)
            single128 = S6SingleWindowStage(self.heads, self.hidden_size, 128)
            single128.execute(
                out,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                wga,
                wgb,
                gamma,
                wo,
                wc,
                conv,
                checkpoint,
                indices,
                accepted,
                cu,
                alog,
                bias,
                replay_u,
                replay_k,
                replay_decay,
                padded_x,
                raw,
                decay,
                beta,
                gate,
                convolved,
                gated,
                padded_out,
                conv_stride,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                uniform_length,
            )
        elif x.shape[0] <= 252:
            onchip_rewind(reset_sync_id=True)
            single256 = S6SingleWindowStage(self.heads, self.hidden_size, 256)
            single256.execute(
                out,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                wga,
                wgb,
                gamma,
                wo,
                wc,
                conv,
                checkpoint,
                indices,
                accepted,
                cu,
                alog,
                bias,
                replay_u,
                replay_k,
                replay_decay,
                padded_x,
                raw,
                decay,
                beta,
                gate,
                convolved,
                gated,
                padded_out,
                conv_stride,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                uniform_length,
            )
        else:
            # 单窗口无法容纳全部请求，切换到交替读写两个工作区的流水。
            onchip_rewind(reset_sync_id=True)
            self.multi_window(
                out,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                wga,
                wgb,
                gamma,
                wo,
                wc,
                conv,
                checkpoint,
                indices,
                accepted,
                cu,
                alog,
                bias,
                replay_u,
                replay_k,
                replay_decay,
                padded_x,
                raw,
                decay,
                beta,
                gate,
                convolved,
                gated,
                padded_out,
                conv_stride,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                uniform_length,
            )

    @jit
    def multi_window(
        self,
        out,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        wga,
        wgb,
        gamma,
        wo,
        wc,
        conv,
        checkpoint,
        indices,
        accepted,
        cu,
        alog,
        bias,
        replay_u,
        replay_k,
        replay_decay,
        padded_x,
        raw,
        decay,
        beta,
        gate,
        convolved,
        gated,
        padded_out,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        uniform_length,
    ):
        # 在相邻窗口间传递状态并安排输入输出搬运。
        # 每个窗口有 252 个有效位置，恰好容纳 42 个请求。物理缓冲按 256 行对齐。
        windows = (x.shape[0] + 251) // 252
        self.prepare_input(x, padded_x[0:256, None], 0)
        self.prepare_input(x, padded_x[256:512, None], 1)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        first_end = dtypes.int64(252)
        if first_end > x.shape[0]:
            first_end = x.shape[0]
        projection_pipeline = S6PipelinedHeadStage(self.heads, 256)
        projection_pipeline.execute(
            padded_x[0:256, None],
            wqkv,
            wa,
            wb,
            wbeta,
            wga,
            wgb,
            raw[0:256, None],
            decay[0:256, None],
            beta[0:256, None],
            gate[0:256, None],
            convolved[0:256, None],
            conv,
            indices[0 : first_end // 6,],
            accepted[0 : first_end // 6,],
            cu,
            wc,
            conv_stride,
            0,
            first_end,
            0,
            6,
        )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        # 用窗口编号的奇偶选择工作区，逻辑起点按 252 递增，物理槽按 256 间隔。
        for window in range(windows):
            bank = window % 2
            offset = bank * 256
            if window > 0 and window + 1 < windows:
                previous = (window - 1) % 2 * 256
                self.copy_output(
                    out, padded_out[previous : previous + 256, None], window - 1
                )
                vec_sync_all()
                onchip_rewind(reset_sync_id=True)
            # AIV replays this window while AIC produces the next window.
            self.replay_window(
                gated[offset : offset + 256, None],
                convolved[offset : offset + 256, None],
                decay[offset : offset + 256, None],
                beta[offset : offset + 256, None],
                gate[offset : offset + 256, None],
                gamma,
                alog,
                bias,
                checkpoint,
                indices,
                cu,
                replay_u,
                replay_k,
                replay_decay,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                window,
                x.shape[0],
            )
            # 当前窗口递推时，另一槽可承接下一窗口的投影；短尾只需 64 行分块。
            if window + 1 < windows:
                next_offset = (1 - bank) * 256
                if x.shape[0] - (window + 1) * 252 <= 64:
                    projection = S6ProjectionOnlyStage(self.heads, 64)
                    projection.project(
                        padded_x[next_offset : next_offset + 64, None],
                        wqkv,
                        wa,
                        wb,
                        wbeta,
                        wga,
                        wgb,
                        raw[next_offset : next_offset + 64, None],
                        decay[next_offset : next_offset + 64, None],
                        beta[next_offset : next_offset + 64, None],
                        gate[next_offset : next_offset + 64, None],
                    )
                else:
                    onchip_rewind(reset_sync_id=True)
                    projection = S6ProjectionOnlyStage(self.heads, 256)
                    projection.project(
                        padded_x[next_offset : next_offset + 256, None],
                        wqkv,
                        wa,
                        wb,
                        wbeta,
                        wga,
                        wgb,
                        raw[next_offset : next_offset + 256, None],
                        decay[next_offset : next_offset + 256, None],
                        beta[next_offset : next_offset + 256, None],
                        gate[next_offset : next_offset + 256, None],
                    )
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)
            # 最后一个窗口没有下一次投影，利用这段时间补做前一个窗口的输出投影。
            if window + 1 == windows:
                previous = (window - 1) % 2 * 256
                output = S6ProjectionStage(256)
                output.project(
                    padded_out[previous : previous + 256, None],
                    gated[previous : previous + 256, None],
                    wo,
                )
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            # AIV consumes the next window while AIC projects this output.
            # 下一窗口按全局 token 边界找历史，按交替槽偏移读取投影数据。
            if window + 1 < windows:
                next_start = (window + 1) * 252
                next_end = next_start + 252
                if next_end > x.shape[0]:
                    next_end = x.shape[0]
                next_offset = (1 - bank) * 256
                convolution = ConvWindowS6()
                convolution.convolve(
                    convolved[next_offset : next_offset + 256, None],
                    raw[next_offset : next_offset + 256, None],
                    conv,
                    indices[next_start // 6 : next_end // 6,],
                    accepted[next_start // 6 : next_end // 6,],
                    cu,
                    wc,
                    conv_stride,
                    next_start,
                    next_end,
                    next_start // 6,
                    6,
                )
                # 本轮输入已消费，下下个窗口可以复用当前输入槽。
                if window + 2 < windows:
                    self.prepare_input(
                        x, padded_x[offset : offset + 256, None], window + 2
                    )
            if window + 1 == windows:
                previous = (window - 1) % 2 * 256
                self.copy_output(
                    out, padded_out[previous : previous + 256, None], window - 1
                )
            # 倒数第二个窗口的输出留到末轮处理，防止与下一窗口的投影争用资源。
            if window + 2 < windows or window + 1 == windows:
                if x.shape[0] - window * 252 <= 64:
                    output = S6ProjectionStage(64)
                    output.project(
                        padded_out[offset : offset + 64, None],
                        gated[offset : offset + 64, None],
                        wo,
                    )
                else:
                    onchip_rewind(reset_sync_id=True)
                    output = S6ProjectionStage(256)
                    output.project(
                        padded_out[offset : offset + 256, None],
                        gated[offset : offset + 256, None],
                        wo,
                    )
            if window + 2 == windows:
                # Conv and KDA map the same head to the same AIV. Only local
                # completion is needed before the final window's recurrence.
                cube_sync_all()
                vec_sync_all()
            else:
                global_sync_all()
            onchip_rewind(reset_sync_id=True)
        last_offset = (windows - 1) % 2 * 256
        self.copy_output(
            out, padded_out[last_offset : last_offset + 256, None], windows - 1
        )
        vec_sync_all()

    @host
    def _run_s6_pipeline(
        self,
        out,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        wga,
        wgb,
        gamma,
        wo,
        wc,
        conv,
        checkpoint,
        indices,
        accepted,
        cu,
        alog,
        bias,
        replay_u,
        replay_k,
        replay_decay,
        padded_x,
        raw,
        decay,
        beta,
        gate,
        convolved,
        gated,
        padded_out,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        uniform_length,
        cores,
    ):
        # 根据窗口数量和有效行选择S6流水入口。
        args = (
            out,
            x,
            wqkv,
            wa,
            wb,
            wbeta,
            wz,
            wga,
            wgb,
            gamma,
            wo,
            wc,
            conv,
            checkpoint,
            indices,
            accepted,
            cu,
            alog,
            bias,
            replay_u,
            replay_k,
            replay_decay,
            padded_x,
            raw,
            decay,
            beta,
            gate,
            convolved,
            gated,
            padded_out,
            conv_stride,
            checkpoint_stride,
            u_stride,
            k_stride,
            decay_stride,
            record_s,
            scale,
            lower,
            eps,
            carry0,
            carry1,
            uniform_length,
        )
        # 先按编译配置选候选实现，再核对实际核数是否满足固定的任务分工。
        if const_expr(self.paired_owners):
            if cores == _S6_CUBES:
                self.pipeline[_S6_CUBES](*args)
            else:
                self.pipeline_legacy[cores](*args)
        elif const_expr(self.live_input_rows or self.use_local_tail):
            if cores == _S6_CUBES:
                if const_expr(self.use_exact_m32):
                    exact = S6ExactKernel(
                        self.heads,
                        self.hidden_size,
                        True,
                        True,
                        self.exact_rows,
                        True,
                        self.live_input_rows,
                    )
                    exact.pipeline[_S6_CUBES](*args)
                else:
                    self.pipeline[_S6_CUBES](*args)
            else:
                fallback = S6HeadFlowKernel(
                    self.heads,
                    self.hidden_size,
                    True,
                    True,
                    self.exact_rows,
                    self.direct_input,
                )
                fallback.pipeline[cores](*args)
        else:
            self.pipeline[cores](*args)


class S6SingleWindowStage(S6PipelinedKernel):
    """Reuse the S6 stages without reading or copying an absent second window."""

    def __init__(self, heads, hidden_size, rows):
        # 固定单窗口处理的行数和除法模式。
        super().__init__(heads, hidden_size, True, True)
        self.single_rows = int(rows)
        self.use_s6_bulk_replay = True
        self.use_native_div = True

    @jit
    def execute(
        self,
        out,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        wga,
        wgb,
        gamma,
        wo,
        conv_weight,
        conv,
        checkpoint,
        indices,
        accepted,
        seq_offsets,
        alog,
        bias,
        replay_u,
        replay_k,
        replay_decay,
        padded_x,
        qkv_projection,
        decay,
        beta,
        gate,
        convolved,
        gated,
        padded_out,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        uniform_length,
    ):
        # 在单窗口内完成计算，无需预取下一窗口。
        self.prepare_input(x, padded_x, 0)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        projection_pipeline = S6PipelinedHeadStage(
            self.heads,
            self.single_rows,
            precise_div=False,
            prefetch=self.single_rows <= 128,
        )
        projection_pipeline.execute(
            padded_x,
            wqkv,
            wa,
            wb,
            wbeta,
            wga,
            wgb,
            qkv_projection,
            decay,
            beta,
            gate,
            convolved,
            conv,
            indices,
            accepted,
            seq_offsets,
            conv_weight,
            conv_stride,
            0,
            x.shape[0],
            0,
            6,
        )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.replay_window(
            gated,
            convolved,
            decay,
            beta,
            gate,
            gamma,
            alog,
            bias,
            checkpoint,
            indices,
            seq_offsets,
            replay_u,
            replay_k,
            replay_decay,
            checkpoint_stride,
            u_stride,
            k_stride,
            decay_stride,
            record_s,
            scale,
            lower,
            eps,
            carry0,
            carry1,
            0,
            x.shape[0],
        )
        # 投影阶段和递推按不同的粒度划分任务，切换前需要保证所有输入已就绪。
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        output = S6ProjectionStage(self.single_rows, prefetch=self.single_rows <= 128)
        output.project(
            padded_out[0 : self.single_rows, None],
            gated[0 : self.single_rows, None],
            wo,
        )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.copy_output(out, padded_out, 0)
        vec_sync_all()

    @jit
    def replay_group(
        self,
        stage,
        gated,
        convolved,
        decay,
        beta,
        gate,
        gamma,
        alog,
        bias,
        checkpoint,
        indices,
        seq_offsets,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        window,
        total,
        head_begin=0,
        head_end=0,
    ):
        # 将252行窗口换算成S6请求区间，只回放指定的头范围。
        start = window * 252
        end = start + 252
        if end > total:
            end = total
        first = start // 6
        last = end // 6
        selected = indices[first:last,]
        replay_u_pool = ReplayPool(replay_u, selected, u_stride, self.heads, record_s)
        replay_k_pool = ReplayPool(replay_k, selected, k_stride, self.heads, record_s)
        replay_decay_pool = ReplayPool(
            replay_decay, selected, decay_stride, self.heads, record_s
        )
        stage.replay(
            gated,
            convolved,
            decay,
            beta,
            gate,
            gamma,
            alog,
            bias,
            checkpoint,
            selected,
            seq_offsets,
            replay_u_pool,
            replay_k_pool,
            replay_decay_pool,
            checkpoint_stride,
            scale,
            lower,
            eps,
            start,
            end,
            carry0,
            carry1,
            first,
            6,
            head_begin,
            head_end,
        )


# 投影阶段占用标志 4 到 14，单批次辅助投影使用独立的核间和核对就绪标志及专用核。
_S6_B1_AUX_READY_CUBE_FLAG = 15
_S6_B1_AUX_READY_PAIR_FLAG = 2
_S6_B1_WIDE_AUX_CUBES = 4


class S6HeadGroupedStage(S6SingleWindowStage):
    """Produce QKV groups ahead of AIV recurrence and increment a live FP32 output C."""

    def __init__(self, heads, hidden_size, rows, group_heads):
        # 设置S6分组方式和有效输入范围。
        super().__init__(heads, hidden_size, rows)
        self.group_heads = int(group_heads)
        self.first_heads = 56

    @jit
    def auxiliary_half(self, projection, cache, weight, target, begin, count):
        # 计算当前半组的辅助投影。
        weights = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1
        )
        input_l1 = from_tensor(
            projection.a_l1.next_write(),
            layout=make_layout((self.single_rows, 128)),
            data_format="nz",
        )
        mem_copy(input_l1, cache)
        input_l1 = from_tensor(
            projection.a_l1.next_read(),
            layout=make_layout((self.single_rows, 128)),
            data_format="nz",
        )
        for head in range(begin, begin + count):
            weight_l1 = weights.next_write()
            mem_copy(
                weight_l1,
                tile_slice(weight, (128, 128), (head, 0)),
                options=copy_options(l2_cache_ctl=4),
            )
            input_l0a = from_tensor(
                projection.l0a.next_write(),
                layout=make_layout((self.single_rows, 128)),
                data_format="nz",
            )
            weight_l0b = projection.l0b.next_write()
            mem_copy(input_l0a, input_l1)
            mem_copy(weight_l0b, weight_l1)
            c = from_tensor(
                projection.l0c.next_write(),
                layout=make_layout((self.single_rows, 128)),
                data_format="nz",
            )
            matmul(c, input_l0a, weight_l0b, init=True)
            mem_copy(target[0 : self.single_rows, head * 128 : (head + 1) * 128], c)

    @jit
    def project_group(
        self, projection, x, wqkv, wb, wgb, qkv_projection, decay, gate, group
    ):
        # 完成指定头组的投影。
        block = get_block_idx()
        count = self.heads - self.first_heads
        if block < 28:
            for task in range(block, 3 * count, 28):
                channel = task // count * self.heads + self.first_heads + task % count
                projection.project_tile(qkv_projection, x, wqkv, 0, channel)
        else:
            auxiliary = block - 28
            begin = self.first_heads + auxiliary % 2 * (count // 2)
            if auxiliary < 2:
                self.auxiliary_half(
                    projection, x[16:32, 0:128], wb, decay, begin, count // 2
                )
            else:
                self.auxiliary_half(
                    projection, x[32:48, 0:128], wgb, gate, begin, count // 2
                )

    @jit
    def convolve_group(
        self,
        convolution,
        convolved,
        qkv_projection,
        conv,
        indices,
        accepted,
        seq_offsets,
        conv_weight,
        conv_stride,
        total,
        group,
    ):
        # 使用对应的历史状态对当前头组执行卷积。
        for task in range(
            get_block_idx() * 2 + get_subblock_id(),
            3 * (self.heads - self.first_heads),
            get_block_num() * 2,
        ):
            channel = (
                task // (self.heads - self.first_heads) * self.heads
                + self.first_heads
                + task % (self.heads - self.first_heads)
            )
            convolution.convolve(
                convolved,
                qkv_projection,
                conv,
                indices,
                accepted,
                seq_offsets,
                conv_weight,
                conv_stride,
                0,
                total,
                0,
                6,
                channel,
            )

    @jit
    def execute(
        self,
        out,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        wga,
        wgb,
        gamma,
        wo,
        conv_weight,
        conv,
        checkpoint,
        indices,
        accepted,
        seq_offsets,
        alog,
        bias,
        replay_u,
        replay_k,
        replay_decay,
        padded_x,
        qkv_projection,
        decay,
        beta,
        gate,
        convolved,
        gated,
        padded_out,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        uniform_length,
    ):
        # 按头组衔接投影、卷积、递推和输出。
        self.prepare_input(x, padded_x[0 : self.single_rows, None], 0)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        prefix_pairs = self.first_heads // 2
        paired_replay = get_block_num() == prefix_pairs + _S6_B1_WIDE_AUX_CUBES
        owns_prefix_pair = get_block_idx() < prefix_pairs
        # 前缀和剩余头组由不同任务负责，先为本组选择对应的回放范围。
        if paired_replay:
            if owns_prefix_pair:
                # Main Cubes contribute before QKV work. Only the auxiliary Cubes publish inputs here.
                cube_sync_block_arrive(PIPE.FIXPIPE, _S6_B1_AUX_READY_CUBE_FLAG, mode=0)
        projection_pipeline = S6B1WideProjectionPipeline(
            self.heads,
            self.single_rows,
            precise_div=False,
            group_heads=self.first_heads,
        )
        projection_pipeline.execute(
            padded_x,
            wqkv,
            wa,
            wb,
            wbeta,
            wga,
            wgb,
            qkv_projection,
            decay,
            beta,
            gate,
            convolved,
            conv,
            indices,
            accepted,
            seq_offsets,
            conv_weight,
            conv_stride,
            0,
            x.shape[0],
            0,
            6,
            paired_replay,
        )
        if paired_replay:
            if not owns_prefix_pair:
                # The auxiliary pipeline has published beta, decay, gate and the tail latents.
                cube_sync_all()
                cube_sync_block_arrive(PIPE.FIXPIPE, _S6_B1_AUX_READY_CUBE_FLAG, mode=0)
            # Release shared aux inputs while the local AIVs finish their last convolution.
            cube_sync_block_wait(PIPE.S, _S6_B1_AUX_READY_CUBE_FLAG, mode=0)
            cube_sync_block_arrive(PIPE.MTE3, _S6_B1_AUX_READY_PAIR_FLAG, mode=2)
            vec_sync_block_wait(PIPE.S, _S6_B1_AUX_READY_PAIR_FLAG, mode=2)
        else:
            global_sync_all()
        # Drain each AIV's convolution writes before its replay reads and UB reuse.
        # Keep both drains unconditional at the allocation epoch boundary.
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        projection = S6B1PrefetchProjectionStage(self.single_rows)
        convolution = ConvWindowS6(
            precise_silu_div=False, single_aiv=True, return_state_slot=False
        )
        recurrent = SequenceRecurrentStage(
            self.heads,
            use_token_window=True,
            use_aiv_subblocks=True,
            use_fixed_seq_len=True,
            use_strict_math=True,
            prefetch_state=False,
            use_native_div=False,
            use_s6_bulk_replay=True,
        )
        accumulator = from_tensor(
            RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((self.single_rows * 128,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((self.single_rows, 128)),
            data_format="nz",
        )
        # 当前组只回放所属头区间，分界头属于后一组，避免两组写同一槽位。
        for group in dsl_range(
            0, self.heads // self.group_heads, 1, unroll=self.heads // self.group_heads
        ):
            self.replay_group(
                recurrent,
                gated,
                convolved,
                decay,
                beta,
                gate,
                gamma,
                alog,
                bias,
                checkpoint,
                indices,
                seq_offsets,
                replay_u,
                replay_k,
                replay_decay,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                0,
                x.shape[0],
                (0 if group == 0 else self.first_heads),
                (self.first_heads if group == 0 else self.heads),
            )
            vec_sync_all()
            vec_sync_block_arrive(PIPE.MTE3, 3, mode=2)
            # AIC produces g+1 while AIV computes g. Every AIC then publishes g+1.
            if group + 1 < self.heads // self.group_heads:
                self.project_group(
                    projection,
                    padded_x,
                    wqkv,
                    wb,
                    wgb,
                    qkv_projection,
                    decay,
                    gate,
                    group + 1,
                )
                cube_sync_all()
                cube_sync_block_arrive(PIPE.FIXPIPE, 6, mode=0)
                cube_sync_block_wait(PIPE.S, 6, mode=0)
                cube_sync_block_arrive(PIPE.MTE3, 7, mode=2)
                vec_sync_block_wait(PIPE.S, 7, mode=2)
            # AIV consumes the next group's QKV while AIC accumulates this output.
            if group + 1 < self.heads // self.group_heads:
                self.convolve_group(
                    convolution,
                    convolved,
                    qkv_projection,
                    conv,
                    indices,
                    accepted,
                    seq_offsets,
                    conv_weight,
                    conv_stride,
                    x.shape[0],
                    group + 1,
                )
            cube_sync_block_wait(PIPE.S, 3, mode=2)
            cube_sync_block_arrive(PIPE.MTE3, 5, mode=2)
            vec_sync_block_wait(PIPE.S, 5, mode=2)
            cube_sync_block_arrive(PIPE.FIXPIPE, 4, mode=0)
            cube_sync_block_wait(PIPE.S, 4, mode=0)
            projection.accumulate_group(
                accumulator,
                gated,
                wo,
                (0 if group == 0 else self.first_heads),
                (self.first_heads if group == 0 else self.heads),
            )
            cube_sync_all()
            vec_sync_all()
            vec_sync_block_arrive(PIPE.MTE3, 8, mode=0)
            vec_sync_block_wait(PIPE.S, 8, mode=0)
        mem_copy(
            out[0:6, get_block_idx() * 128 : (get_block_idx() + 1) * 128],
            accumulator[0:6, None],
        )
        cube_sync_all()
        vec_sync_all()


class S6ExactStage(S6SingleWindowStage):
    def __init__(self, heads, hidden_size, rows, paired_owners=False, live_rows=0):
        # 设置S6分组方式和有效输入范围。
        super().__init__(heads, hidden_size, rows)
        self.checkpoint_accumulator_fma = True
        self.rolling_six_coefficients = True
        self.narrow_beta = True
        self.paired_owners = paired_owners
        self.live_input_rows = live_rows

    @jit
    def execute(
        self,
        out,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        wga,
        wgb,
        gamma,
        wo,
        conv_weight,
        conv,
        checkpoint,
        indices,
        accepted,
        seq_offsets,
        alog,
        bias,
        replay_u,
        replay_k,
        replay_decay,
        padded_x,
        qkv_projection,
        decay,
        beta,
        gate,
        convolved,
        gated,
        padded_out,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        uniform_length,
    ):
        # 对当前S6分块执行投影、卷积和递推。
        projection_rows = self.live_input_rows or self.single_rows
        input_x = x
        # 直接输入路径保留原张量，否则先构造满足投影对齐要求的输入视图。
        if const_expr(not self.live_input_rows):
            self.prepare_single_projection_input(x, padded_x, self.single_rows)
            global_sync_all()
            input_x = padded_x
        onchip_rewind(reset_sync_id=True)
        prefix_heads = _S6_EXACT_PREFIX_HEADS
        owns_prefix = get_block_idx() < prefix_heads // 2
        if const_expr(self.paired_owners):
            if owns_prefix:
                cube_sync_block_arrive(PIPE.FIXPIPE, _S6_B1_AUX_READY_CUBE_FLAG, mode=0)
        projection_pipeline = S6ExactProjectionPipeline(
            self.heads,
            projection_rows,
            precise_div=False,
            prefetch=self.single_rows <= 128,
            paired_owners=self.paired_owners,
        )
        projection_pipeline.execute(
            input_x,
            wqkv,
            wa,
            wb,
            wbeta,
            wga,
            wgb,
            qkv_projection,
            decay,
            beta,
            gate,
            convolved,
            conv,
            indices,
            accepted,
            seq_offsets,
            conv_weight,
            conv_stride,
            0,
            x.shape[0],
            0,
            6,
        )
        if const_expr(self.paired_owners):
            if not owns_prefix:
                cube_sync_all()
                cube_sync_block_arrive(PIPE.FIXPIPE, _S6_B1_AUX_READY_CUBE_FLAG, mode=0)
            cube_sync_block_wait(PIPE.S, _S6_B1_AUX_READY_CUBE_FLAG, mode=0)
            cube_sync_block_arrive(PIPE.MTE3, _S6_B1_AUX_READY_PAIR_FLAG, mode=2)
            vec_sync_block_wait(PIPE.S, _S6_B1_AUX_READY_PAIR_FLAG, mode=2)
            cube_sync_all()
            vec_sync_all()
        else:
            global_sync_all()
        onchip_rewind(reset_sync_id=True)
        # 成对分工时先限定前缀的头数，避免前缀和尾部分别回放同一个头。
        if const_expr(self.paired_owners):
            stage = CompactHeadStage(self.heads)
            stage.checkpoint_accumulator_fma = self.checkpoint_accumulator_fma
            stage.rolling_six_coefficients = self.rolling_six_coefficients
            stage.narrow_beta = self.narrow_beta
            stage.group_count = prefix_heads
            stage.replay_owned_heads = True
            records_u = ReplayPool(replay_u, indices, u_stride, self.heads, record_s)
            records_k = ReplayPool(replay_k, indices, k_stride, self.heads, record_s)
            records_decay = ReplayPool(
                replay_decay, indices, decay_stride, self.heads, record_s
            )
            stage.replay(
                gated,
                convolved,
                decay,
                beta,
                gate,
                gamma,
                alog,
                bias,
                checkpoint,
                indices,
                seq_offsets,
                records_u,
                records_k,
                records_decay,
                checkpoint_stride,
                scale,
                lower,
                eps,
                0,
                x.shape[0],
                carry0,
                carry1,
                0,
                6,
            )
            vec_sync_all()
            vec_sync_block_arrive(PIPE.MTE3, 3, mode=2)
            tail_heads = self.heads - prefix_heads
            block = get_block_idx()
            tail_tasks = 3 * tail_heads
            # The Cube can accumulate the tail while its Vectors still replay the prefix.
            # Only FIXPIPE must wait before reusing the Vectors' drained UB.
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)
            tail_projection = S6HeadFlowProjection(projection_rows, k0=32)
            lane_columns = PROJ_TILE_N // 2
            tail_handoff = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((projection_rows, PROJ_TILE_N)),
                depth=1,
            )
            # 只有分到尾部任务的核才计算剩余列，其他核仍要到达后续同步点。
            if block < tail_tasks:
                channel = (
                    block // tail_heads * self.heads + prefix_heads + block % tail_heads
                )
                tail_accumulator = tail_projection.accumulate_head128(
                    input_x, wqkv, 0, channel
                )
                cube_sync_block_wait(PIPE.S, 3, mode=2)
                mem_copy(
                    tail_handoff.next_write()[None, 0:lane_columns],
                    tail_accumulator.partition(dim=1),
                )
                first_column = channel * HEAD_DIM + get_subblock_id() * lane_columns
                tail_conv = ConvOnChipS6Head48()
                tail_conv.convolve_fragment(
                    convolved,
                    tail_handoff.next_read(),
                    conv,
                    indices,
                    accepted,
                    conv_weight,
                    conv_stride,
                    self.heads,
                    first_column,
                    lane_columns,
                    0,
                )
            else:
                cube_sync_block_wait(PIPE.S, 3, mode=2)
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)
            # The last drain publishes tail convolution before cross-lane replay.
            vec_sync_block_arrive(PIPE.MTE3, 8, mode=0)
            vec_sync_block_wait(PIPE.S, 8, mode=0)
            stage_tail = CompactHeadStage(self.heads)
            stage_tail.checkpoint_accumulator_fma = self.checkpoint_accumulator_fma
            stage_tail.rolling_six_coefficients = self.rolling_six_coefficients
            stage_tail.narrow_beta = self.narrow_beta
            stage_tail.group_begin = prefix_heads
            stage_tail.group_count = tail_heads
            cube_sync_block_arrive(PIPE.FIXPIPE, 4, mode=0)
            cube_sync_block_wait(PIPE.S, 4, mode=0)
            output_tile = S6ExactOutput(
                projection_rows, (prefix_heads, tail_heads)
            ).tile
            accumulator = from_tensor(
                output_tile.accumulator_l0c.next_write(),
                layout=make_layout((projection_rows, PROJ_TILE_N)),
                data_format="nz",
            )
            split = prefix_heads * HEAD_DIM // output_tile.kc
            output_tile.accumulate_tile(accumulator, gated, wo, 0, block, 0, split)
            stage_tail.replay(
                gated,
                convolved,
                decay,
                beta,
                gate,
                gamma,
                alog,
                bias,
                checkpoint,
                indices,
                seq_offsets,
                records_u,
                records_k,
                records_decay,
                checkpoint_stride,
                scale,
                lower,
                eps,
                0,
                x.shape[0],
                carry0,
                carry1,
                0,
                6,
            )
            vec_sync_all()
            vec_sync_block_arrive(PIPE.MTE3, 9, mode=2)
            cube_sync_block_wait(PIPE.S, 9, mode=2)
            cube_sync_block_arrive(PIPE.FIXPIPE, 5, mode=0)
            cube_sync_block_wait(PIPE.S, 5, mode=0)
            output_tile.accumulate_tile(
                accumulator,
                gated,
                wo,
                0,
                block,
                split,
                self.heads * HEAD_DIM // output_tile.kc,
            )
            mem_copy(
                out[0 : x.shape[0], block * PROJ_TILE_N : (block + 1) * PROJ_TILE_N],
                accumulator[0 : x.shape[0], None],
            )
        elif const_expr(self.single_rows <= 2 * _S6_EXACT_ROW_ALIGNMENT):
            stage = CompactHeadStage(self.heads)
            stage.checkpoint_accumulator_fma = self.checkpoint_accumulator_fma
            stage.rolling_six_coefficients = self.rolling_six_coefficients
            stage.narrow_beta = self.narrow_beta
            stage.wave_parameters_resident = True
            stage.rotate_wave_lanes = True
            stage.load_wave_parameters(gamma, alog, bias)
            group_heads = self.heads // 2
            output = S6ExactOutput(projection_rows, (group_heads, group_heads)).tile
            column = get_block_idx()
            accumulator = from_tensor(
                output.accumulator_l0c.next_write(),
                layout=make_layout((projection_rows, PROJ_TILE_N)),
                data_format="nz",
            )
            panels_per_group = group_heads * HEAD_DIM // output.kc
            # 沿头维逐组累加输出投影，每组负责归约维的一部分。
            for group in dsl_range(0, 2, 1, unroll=2):
                stage.group_begin = group * group_heads
                stage.group_count = group_heads
                self.replay_window(
                    gated,
                    convolved,
                    decay,
                    beta,
                    gate,
                    gamma,
                    alog,
                    bias,
                    checkpoint,
                    indices,
                    seq_offsets,
                    replay_u,
                    replay_k,
                    replay_decay,
                    checkpoint_stride,
                    u_stride,
                    k_stride,
                    decay_stride,
                    record_s,
                    scale,
                    lower,
                    eps,
                    carry0,
                    carry1,
                    0,
                    x.shape[0],
                    stage=stage,
                )
                vec_sync_all()
                vec_sync_block_arrive(PIPE.MTE3, 3 + group, mode=2)
                cube_sync_block_wait(PIPE.S, 3 + group, mode=2)
                cube_sync_block_arrive(PIPE.FIXPIPE, 5 + group, mode=0)
                cube_sync_block_wait(PIPE.S, 5 + group, mode=0)
                first_panel = group * panels_per_group
                output.accumulate_tile(
                    accumulator,
                    gated,
                    wo,
                    0,
                    column,
                    first_panel,
                    first_panel + panels_per_group,
                )
            mem_copy(
                out[0 : x.shape[0], column * PROJ_TILE_N : (column + 1) * PROJ_TILE_N],
                accumulator[0 : x.shape[0], None],
            )
            # Both replay groups are published. Smaller launches finish the
            # remaining columns with the same accumulator and full K order.
            cubes = get_block_num()
            # 主循环不能均分的输出列单独分派，避免漏写末尾的隐藏维。
            for extra_column in range(
                column + cubes, self.hidden_size // PROJ_TILE_K, cubes
            ):
                output.accumulate_tile(
                    accumulator, gated, wo, 0, extra_column, 0, 2 * panels_per_group
                )
                mem_copy(
                    out[
                        0 : x.shape[0],
                        extra_column * PROJ_TILE_N : (extra_column + 1) * PROJ_TILE_N,
                    ],
                    accumulator[0 : x.shape[0], None],
                )
        else:
            self.replay_window(
                gated,
                convolved,
                decay,
                beta,
                gate,
                gamma,
                alog,
                bias,
                checkpoint,
                indices,
                seq_offsets,
                replay_u,
                replay_k,
                replay_decay,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                0,
                x.shape[0],
            )
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            output = S6ExactOutput(projection_rows, (self.heads,))
            # The replay barrier above publishes every WO input. Each Cube
            # now writes its disjoint output columns directly to the live rows.
            output.project(
                out, gated[0:projection_rows, None], wo, store_live_rows=True
            )
        cube_sync_all()
        vec_sync_all()


class S6ExactKernel(S6PipelinedKernel):
    def __init__(
        self,
        heads,
        hidden_size,
        use_fixed_seq_len,
        low_rank_gate,
        rows,
        paired_owners=False,
        live_rows=0,
    ):
        # 设置S6分组方式和有效输入范围。
        super().__init__(heads, hidden_size, use_fixed_seq_len, low_rank_gate)
        self.exact_rows = int(rows)
        self.paired_owners = paired_owners
        self.live_input_rows = live_rows

    @kernel
    def pipeline(
        self,
        out,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        wga,
        wgb,
        gamma,
        wo,
        wc,
        conv,
        checkpoint,
        indices,
        accepted,
        cu,
        alog,
        bias,
        replay_u,
        replay_k,
        replay_decay,
        padded_x,
        raw,
        decay,
        beta,
        gate,
        convolved,
        gated,
        padded_out,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        uniform_length,
    ):
        # 组织窗口内投影、卷积、递推和输出投影的执行顺序。
        onchip_rewind(reset_sync_id=True)
        single = S6ExactStage(
            self.heads,
            self.hidden_size,
            self.exact_rows,
            self.paired_owners,
            self.live_input_rows,
        )
        single.execute(
            out,
            x,
            wqkv,
            wa,
            wb,
            wbeta,
            wz,
            wga,
            wgb,
            gamma,
            wo,
            wc,
            conv,
            checkpoint,
            indices,
            accepted,
            cu,
            alog,
            bias,
            replay_u,
            replay_k,
            replay_decay,
            padded_x,
            raw,
            decay,
            beta,
            gate,
            convolved,
            gated,
            padded_out,
            conv_stride,
            checkpoint_stride,
            u_stride,
            k_stride,
            decay_stride,
            record_s,
            scale,
            lower,
            eps,
            carry0,
            carry1,
            uniform_length,
        )

    @kernel
    def pipeline_legacy(
        self,
        out,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        wga,
        wgb,
        gamma,
        wo,
        wc,
        conv,
        checkpoint,
        indices,
        accepted,
        cu,
        alog,
        bias,
        replay_u,
        replay_k,
        replay_decay,
        padded_x,
        raw,
        decay,
        beta,
        gate,
        convolved,
        gated,
        padded_out,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        uniform_length,
    ):
        # 保留原有的单窗口流水执行顺序。
        onchip_rewind(reset_sync_id=True)
        single = S6ExactStage(self.heads, self.hidden_size, self.exact_rows)
        single.execute(
            out,
            x,
            wqkv,
            wa,
            wb,
            wbeta,
            wz,
            wga,
            wgb,
            gamma,
            wo,
            wc,
            conv,
            checkpoint,
            indices,
            accepted,
            cu,
            alog,
            bias,
            replay_u,
            replay_k,
            replay_decay,
            padded_x,
            raw,
            decay,
            beta,
            gate,
            convolved,
            gated,
            padded_out,
            conv_stride,
            checkpoint_stride,
            u_stride,
            k_stride,
            decay_stride,
            record_s,
            scale,
            lower,
            eps,
            carry0,
            carry1,
            uniform_length,
        )


class S6HeadFlowStage(S6SingleWindowStage):
    def __init__(
        self, heads, hidden_size, rows, direct_input, live_rows=0, use_local_tail=False
    ):
        # 配置按头流水的分块及阶段交接方式。
        super().__init__(heads, hidden_size, rows)
        self.direct_input = direct_input
        self.live_input_rows = live_rows
        self.use_local_tail = use_local_tail

    @jit
    def execute(
        self,
        out,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        wga,
        wgb,
        gamma,
        wo,
        conv_weight,
        conv,
        checkpoint,
        indices,
        accepted,
        seq_offsets,
        alog,
        bias,
        replay_u,
        replay_k,
        replay_decay,
        padded_x,
        qkv_projection,
        decay,
        beta,
        gate,
        convolved,
        gated,
        padded_out,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        uniform_length,
    ):
        # 按头组衔接投影、卷积、递推和输出。
        front = S6HeadFlowProjectionPipeline(
            self.heads, self.single_rows, self.live_input_rows
        )
        input_x = padded_x
        # 直接读取时使用真实输入行数，补齐路径使用工作区内的对齐行数。
        if const_expr(self.direct_input or self.live_input_rows):
            input_x = x
        else:
            self.prepare_single_projection_input(x, padded_x, self.single_rows)
            global_sync_all()
        onchip_rewind(reset_sync_id=True)
        published_decay = ReplayPool(
            replay_decay, indices, decay_stride, self.heads, record_s
        )
        front.execute(
            input_x,
            wqkv,
            wa,
            wb,
            wbeta,
            wga,
            wgb,
            qkv_projection,
            decay,
            beta,
            gate,
            convolved,
            conv,
            indices,
            accepted,
            seq_offsets,
            conv_weight,
            conv_stride,
            x.shape[0],
            published_decay,
            alog,
            bias,
            lower,
        )
        global_sync_all()
        # The three serial large-M projection_pipeline handoffs occupy their generated
        # counter IDs. Preserve their numbering through the tail handoff.
        onchip_rewind(
            reset_sync_id=not (self.use_local_tail and self.single_rows > PROJ_TILE_M)
        )
        projection = S6HeadFlowProjection(self.live_input_rows or self.single_rows)
        convolution = None
        if const_expr(not self.use_local_tail):
            convolution = ConvWindowS6(
                precise_silu_div=False, single_aiv=True, reuse_channel_weight=True
            )
        stage = CompactHeadStage(self.heads, precomputed_decay=True)
        stage.checkpoint_accumulator_fma = True
        stage.rolling_six_coefficients = True
        stage.narrow_beta = True
        stage.group_begin = dtypes.int64(0)
        stage.group_count = dtypes.int64(48)
        self.replay_group(
            stage,
            gated,
            convolved,
            decay,
            beta,
            gate,
            gamma,
            alog,
            bias,
            checkpoint,
            indices,
            seq_offsets,
            replay_u,
            replay_k,
            replay_decay,
            checkpoint_stride,
            u_stride,
            k_stride,
            decay_stride,
            record_s,
            scale,
            lower,
            eps,
            carry0,
            carry1,
            0,
            x.shape[0],
        )
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 3, mode=2)
        # 片上尾块先在 Cube 计算，等向量侧释放前缀临时空间后才交付结果。
        if const_expr(self.use_local_tail):
            # Tail Cube math still overlaps the preceding Vector replay.
            tail, _, _, _, _ = projection.accumulate_balanced_tail(
                input_x, wqkv, self.heads
            )
            cube_sync_block_wait(PIPE.S, 3, mode=2)
            # Only the handoff waits for the paired Vector's prefix scratch.
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=projection.physical_rows <= PROJ_TILE_M)
            lane_width = 3 * PROJ_TILE_N // 4
            if const_expr(projection.physical_rows > PROJ_TILE_M):
                # Single write; no earlier Vector consumer owns this slot.
                handoff = Buffer(
                    MemLoc.UB,
                    dtypes.float32,
                    make_layout((projection.physical_rows, PROJ_TILE_N)),
                )
                mem_copy(handoff[0 : projection.m, 0:lane_width], tail.partition(dim=1))
                cube_sync_block_arrive(PIPE.FIXPIPE, 14, mode=2)
                vec_sync_block_wait(PIPE.S, 14, mode=2)
                tail_rows = handoff
            else:
                handoff = RingBuffer(
                    MemLoc.UB,
                    dtypes.float32,
                    make_layout((projection.physical_rows, PROJ_TILE_N)),
                    depth=1,
                )
                mem_copy(
                    handoff.next_write()[0 : projection.m, 0:lane_width],
                    tail.partition(dim=1),
                )
                tail_rows = handoff.next_read()
            convolution_local = ConvOnChipS6Head48()
            convolution_local.convolve_balanced_tail(
                convolved,
                tail_rows,
                conv,
                indices,
                accepted,
                conv_weight,
                conv_stride,
                self.heads,
            )
            cube_sync_all()
        else:
            if get_block_num() == _S6_CUBES:
                projection.project_balanced_tail(
                    qkv_projection, input_x, wqkv, self.heads
                )
            elif get_block_idx() < 24:
                channel = get_block_idx() // 8 * 64 + 48 + get_block_idx() % 8 * 2
                projection.project_tile(qkv_projection, input_x, wqkv, 0, channel // 2)
            cube_sync_all()
            cube_sync_block_arrive(PIPE.FIXPIPE, 6, mode=0)
            cube_sync_block_wait(PIPE.S, 6, mode=0)
            cube_sync_block_arrive(PIPE.MTE3, 7, mode=2)
            vec_sync_block_wait(PIPE.S, 7, mode=2)
            for task in range(get_block_idx() * 2 + get_subblock_id(), 48, 64):
                channel = task // 16 * 64 + 48 + task % 16
                convolution.convolve(
                    convolved,
                    qkv_projection,
                    conv,
                    indices,
                    accepted,
                    seq_offsets,
                    conv_weight,
                    conv_stride,
                    0,
                    x.shape[0],
                    0,
                    6,
                    channel,
                )
            cube_sync_block_wait(PIPE.S, 3, mode=2)
            cube_sync_block_arrive(PIPE.MTE3, 5, mode=2)
            vec_sync_block_wait(PIPE.S, 5, mode=2)
        cube_sync_block_arrive(PIPE.FIXPIPE, 4, mode=0)
        cube_sync_block_wait(PIPE.S, 4, mode=0)
        # Tail QKV had its final Cube drain before publication. WO owns
        # the reclaimed Cube scratch and allocates no Vector buffers.
        onchip_rewind(reset_sync_id=False)
        prefix_heads = 48
        output_tile = S6OutputTile(
            projection.m, projection.k0, (prefix_heads, self.heads - prefix_heads)
        )
        accumulator = from_tensor(
            output_tile.accumulator_l0c.next_write(),
            layout=make_layout((projection.m, PROJ_TILE_N)),
            data_format="nz",
        )
        split = prefix_heads * HEAD_DIM // output_tile.kc
        block = get_block_idx()
        output_tile.accumulate_tile(accumulator, gated, wo, 0, block, 0, split)
        cube_sync_all()
        vec_sync_all()
        if const_expr(self.use_local_tail):
            onchip_rewind(reset_sync_id=True)
        vec_sync_block_arrive(PIPE.MTE3, 8, mode=0)
        vec_sync_block_wait(PIPE.S, 8, mode=0)
        # 前 48 个头已经处理，尾部递推从头号 48 开始，只覆盖余下 16 个头。
        if const_expr(self.use_local_tail):
            tail_stage = CompactHeadStage(self.heads, precomputed_decay=True)
            tail_stage.checkpoint_accumulator_fma = True
            tail_stage.rolling_six_coefficients = True
            tail_stage.narrow_beta = True
            tail_stage.group_begin = dtypes.int64(48)
            tail_stage.group_count = dtypes.int64(16)
            self.replay_group(
                tail_stage,
                gated,
                convolved,
                decay,
                beta,
                gate,
                gamma,
                alog,
                bias,
                checkpoint,
                indices,
                seq_offsets,
                replay_u,
                replay_k,
                replay_decay,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                0,
                x.shape[0],
            )
        else:
            stage.group_begin = dtypes.int64(48)
            stage.group_count = dtypes.int64(16)
            self.replay_group(
                stage,
                gated,
                convolved,
                decay,
                beta,
                gate,
                gamma,
                alog,
                bias,
                checkpoint,
                indices,
                seq_offsets,
                replay_u,
                replay_k,
                replay_decay,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                0,
                x.shape[0],
            )
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 9, mode=2)
        cube_sync_block_wait(PIPE.S, 9, mode=2)
        cube_sync_block_arrive(PIPE.FIXPIPE, 4, mode=0)
        cube_sync_block_wait(PIPE.S, 4, mode=0)
        output_tile.accumulate_tile(
            accumulator,
            gated,
            wo,
            0,
            block,
            split,
            self.heads * HEAD_DIM // output_tile.kc,
        )
        mem_copy(
            out[0 : x.shape[0], get_block_idx() * 128 : (get_block_idx() + 1) * 128],
            accumulator[0 : x.shape[0], None],
        )
        cube_sync_all()
        vec_sync_all()


class S6HeadFlowKernel(S6PipelinedKernel):
    def __init__(
        self,
        heads,
        hidden_size,
        use_fixed_seq_len,
        low_rank_gate,
        rows,
        direct_input=False,
        live_rows=0,
        use_local_tail=False,
        use_exact_m32=False,
    ):
        # 配置按头流水的分块及阶段交接方式。
        super().__init__(heads, hidden_size, use_fixed_seq_len, low_rank_gate)
        self.exact_rows = int(rows)
        self.direct_input = direct_input
        self.live_input_rows = live_rows
        self.use_local_tail = use_local_tail
        self.use_exact_m32 = use_exact_m32

    @kernel
    def pipeline(
        self,
        out,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        wga,
        wgb,
        gamma,
        wo,
        wc,
        conv,
        checkpoint,
        indices,
        accepted,
        cu,
        alog,
        bias,
        replay_u,
        replay_k,
        replay_decay,
        padded_x,
        raw,
        decay,
        beta,
        gate,
        convolved,
        gated,
        padded_out,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        uniform_length,
    ):
        # 组织窗口内投影、卷积、递推和输出投影的执行顺序。
        onchip_rewind(reset_sync_id=True)
        single = S6HeadFlowStage(
            self.heads,
            self.hidden_size,
            self.exact_rows,
            self.direct_input,
            self.live_input_rows,
            self.use_local_tail,
        )
        single.execute(
            out,
            x,
            wqkv,
            wa,
            wb,
            wbeta,
            wz,
            wga,
            wgb,
            gamma,
            wo,
            wc,
            conv,
            checkpoint,
            indices,
            accepted,
            cu,
            alog,
            bias,
            replay_u,
            replay_k,
            replay_decay,
            padded_x,
            raw,
            decay,
            beta,
            gate,
            convolved,
            gated,
            padded_out,
            conv_stride,
            checkpoint_stride,
            u_stride,
            k_stride,
            decay_stride,
            record_s,
            scale,
            lower,
            eps,
            carry0,
            carry1,
            uniform_length,
        )


class S6Head48Kernel(S6PipelinedKernel):
    def __init__(
        self,
        heads,
        hidden_size,
        use_fixed_seq_len,
        low_rank_gate,
        rows,
        rotation,
        direct_input=False,
        live_rows=0,
    ):
        # 配置48头分组路径的行数与任务交接。
        super().__init__(heads, hidden_size, use_fixed_seq_len, low_rank_gate)
        self.rows = int(rows)
        self.tail_rotation = int(rotation)
        self.direct_input = direct_input
        self.head48_live_rows = live_rows

    @jit
    def replay_group_full(
        self,
        stage,
        gated,
        convolved,
        decay,
        beta,
        gate,
        gamma,
        alog,
        bias,
        checkpoint,
        indices,
        seq_offsets,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        total,
    ):
        # 对完整请求范围执行本组的递推。
        selected = indices[0 : total // 6,]
        replay_u_pool = ReplayPool(replay_u, selected, u_stride, self.heads, record_s)
        replay_k_pool = ReplayPool(replay_k, selected, k_stride, self.heads, record_s)
        replay_decay_pool = ReplayPool(
            replay_decay, selected, decay_stride, self.heads, record_s
        )
        stage.replay(
            gated,
            convolved,
            decay,
            beta,
            gate,
            gamma,
            alog,
            bias,
            checkpoint,
            selected,
            seq_offsets,
            replay_u_pool,
            replay_k_pool,
            replay_decay_pool,
            checkpoint_stride,
            scale,
            lower,
            eps,
            0,
            total,
            carry0,
            carry1,
            0,
            6,
        )

    @kernel
    def pipeline(
        self,
        out,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        wga,
        wgb,
        gamma,
        wo,
        wc,
        conv,
        checkpoint,
        indices,
        accepted,
        cu,
        alog,
        bias,
        replay_u,
        replay_k,
        replay_decay,
        padded_x,
        raw,
        decay,
        beta,
        gate,
        convolved,
        gated,
        padded_out,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        uniform_length,
    ):
        # 组织窗口内投影、卷积、递推和输出投影的执行顺序。
        projection_rows = self.head48_live_rows or self.rows
        input_x = padded_x
        if const_expr(self.direct_input or self.head48_live_rows):
            input_x = x
        else:
            self.prepare_single_projection_input(x, padded_x, self.rows)
            global_sync_all()
        onchip_rewind(reset_sync_id=True)
        block = get_block_idx()
        uid = block * 2 + get_subblock_id()
        projection_pipeline = S6Head48ProjectionPipeline(self.heads, projection_rows)
        published_decay = ReplayPool(
            replay_decay, indices, decay_stride, self.heads, record_s
        )
        projection_pipeline.execute(
            input_x,
            wqkv,
            wa,
            wb,
            wbeta,
            wga,
            wgb,
            raw,
            decay,
            beta,
            gate,
            convolved,
            conv,
            indices,
            accepted,
            cu,
            wc,
            conv_stride,
            x.shape[0],
            published_decay,
            alog,
            bias,
            lower,
        )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        stage = RotatedCompactHeadStage(self.heads, precomputed_decay=True)
        stage.checkpoint_accumulator_fma = True
        stage.rolling_six_coefficients = True
        stage.narrow_beta = True
        convolution_tail = ConvSmallBlockS6(precise_silu_div=False, single_aiv=True)
        projection = S6Head48Projection(projection_rows)
        stage.group_begin = dtypes.int64(0)
        stage.group_count = dtypes.int64(48)
        stage.rotation = dtypes.int64(0)
        self.replay_group_full(
            stage,
            gated,
            convolved,
            decay,
            beta,
            gate,
            gamma,
            alog,
            bias,
            checkpoint,
            indices,
            cu,
            replay_u,
            replay_k,
            replay_decay,
            checkpoint_stride,
            u_stride,
            k_stride,
            decay_stride,
            record_s,
            scale,
            lower,
            eps,
            carry0,
            carry1,
            x.shape[0],
        )
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 3, mode=2)
        # Q、K、V 各用五个核处理尾部的前 15 个头，两个 192 列块合计覆盖三个头。
        if block < 15:
            channel = block // 5 * 64 + 48 + block % 5 * 3
            projection.project_at(raw, input_x, wqkv, channel * 128)
            projection.project_at(raw, input_x, wqkv, channel * 128 + 192)
        # 每个投影还剩第 63 号头，各用一个核补齐最后 128 列。
        elif block < 18:
            channel = (block - 15) * 64 + 63
            projection.project_head128(raw, input_x, wqkv, 0, channel)
        cube_sync_all()
        cube_sync_block_arrive(PIPE.FIXPIPE, 6, mode=0)
        cube_sync_block_wait(PIPE.S, 6, mode=0)
        cube_sync_block_arrive(PIPE.MTE3, 7, mode=2)
        vec_sync_block_wait(PIPE.S, 7, mode=2)
        cube_sync_block_wait(PIPE.S, 3, mode=2)
        cube_sync_all()
        cube_sync_block_arrive(PIPE.FIXPIPE, 4, mode=0)
        cube_sync_block_wait(PIPE.S, 4, mode=0)
        cube_sync_block_arrive(PIPE.MTE3, 5, mode=2)
        vec_sync_block_wait(PIPE.S, 5, mode=2)
        for task in range(uid, 48, 64):
            channel = task // 16 * 64 + 48 + task % 16
            convolution_tail.convolve(
                convolved,
                raw,
                conv,
                indices,
                accepted,
                cu,
                wc,
                conv_stride,
                0,
                x.shape[0],
                0,
                6,
                channel,
            )
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 8, mode=0)
        vec_sync_block_wait(PIPE.S, 8, mode=0)
        accumulator = projection.new_output_accumulator()
        projection.accumulate_output_group(accumulator, gated, wo, 0, 48)
        stage.group_begin = dtypes.int64(48)
        stage.group_count = dtypes.int64(16)
        stage.rotation = dtypes.int64(self.tail_rotation)
        self.replay_group_full(
            stage,
            gated,
            convolved,
            decay,
            beta,
            gate,
            gamma,
            alog,
            bias,
            checkpoint,
            indices,
            cu,
            replay_u,
            replay_k,
            replay_decay,
            checkpoint_stride,
            u_stride,
            k_stride,
            decay_stride,
            record_s,
            scale,
            lower,
            eps,
            carry0,
            carry1,
            x.shape[0],
        )
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 9, mode=2)
        cube_sync_block_wait(PIPE.S, 9, mode=2)
        cube_sync_all()
        cube_sync_block_arrive(PIPE.FIXPIPE, 10, mode=0)
        cube_sync_block_wait(PIPE.S, 10, mode=0)
        projection.accumulate_output_group(accumulator, gated, wo, 48, 64)
        mem_copy(
            out[0 : x.shape[0], block * 128 : (block + 1) * 128],
            accumulator[0 : x.shape[0], None],
        )
        cube_sync_all()
        vec_sync_all()
