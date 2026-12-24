# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega KDA 共享编译入口、变长序列、窗口搬运与 MXFP8 流水。"""

from __future__ import annotations

import cannbotdsl
from cannbotdsl import MemLoc, PIPE, Tensor, dtypes, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    RegLayout,
    UnpackMode,
    update_mask,
    vadd,
    varange,
    vbitwise_and,
    vcast,
    vdups,
    veq,
    vgather_reg,
    vload_unpack,
    vadds,
    vdiv,
    vexp,
    vload,
    vload_broadcast,
    vmuls,
    vneg,
    vstore,
    vmul,
    vreinterpret_lanes,
    vselect,
    vshl,
    vshr,
    vstore_strided,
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
from typing import NamedTuple

if __package__:
    from .mega_recurrent_kda_common import (
        BETA_TILE_WIDTH,
        CheckpointPool,
        ConvPool,
        H4096,
        H4096_TP4_HEADS,
        H7168,
        HEAD_DIM,
        INPUT_PROJ_L1_K,
        FP32_VECTOR_SIZE,
        PROJ_TILE_K,
        PROJ_TILE_M,
        ReplayPool,
        S8,
        TP16_HEADS,
        TP4_HEADS,
        TP8_HEADS,
        replay_head,
    )
    from .mega_recurrent_kda_cube_common import (
        H7168LowRankDecayStage,
        H7168S4BetaProjectionStage,
        H7168S4ProjectionStage,
        LowRankDecayStage,
        S6HeadFlowProjection,
        S4BetaProjectionStage,
        S4ProjectionStage,
        SequenceProjectionStage,
        ExperimentalCubeTile,
        S6PairedLowRankStage,
    )
    from .mega_recurrent_kda_kernel_s4 import (
        S4DelayedGateSchedule,
        S4ParallelSchedule,
        TP16S4MultiCoreSchedule,
        TP4S4MultiCoreSchedule,
        TP8S4MultiCoreSchedule,
    )
    from .mega_recurrent_kda_kernel_s8 import (
        TP16S8Dispatch,
        TP4S8Dispatch,
        TP8S8Dispatch,
    )
    from .mega_recurrent_kda_vector_common import (
        ConvOnChipS6Head48,
        ConvSequence,
        ConvWindowS6,
        ConvBlockS6,
        H7168SequenceRecurrentStage,
        TP4SixRowStage,
        SequenceRecurrentStage,
    )
else:
    from mega_recurrent_kda_common import (
        BETA_TILE_WIDTH,
        CheckpointPool,
        ConvPool,
        H4096,
        H4096_TP4_HEADS,
        H7168,
        HEAD_DIM,
        INPUT_PROJ_L1_K,
        FP32_VECTOR_SIZE,
        PROJ_TILE_K,
        PROJ_TILE_M,
        ReplayPool,
        S8,
        TP16_HEADS,
        TP4_HEADS,
        TP8_HEADS,
        replay_head,
    )
    from mega_recurrent_kda_cube_common import (
        H7168LowRankDecayStage,
        H7168S4BetaProjectionStage,
        H7168S4ProjectionStage,
        LowRankDecayStage,
        S6HeadFlowProjection,
        S4BetaProjectionStage,
        S4ProjectionStage,
        SequenceProjectionStage,
        ExperimentalCubeTile,
        S6PairedLowRankStage,
    )
    from mega_recurrent_kda_kernel_s4 import (
        S4DelayedGateSchedule,
        S4ParallelSchedule,
        TP16S4MultiCoreSchedule,
        TP4S4MultiCoreSchedule,
        TP8S4MultiCoreSchedule,
    )
    from mega_recurrent_kda_kernel_s8 import (
        TP16S8Dispatch,
        TP4S8Dispatch,
        TP8S8Dispatch,
    )
    from mega_recurrent_kda_vector_common import (
        ConvOnChipS6Head48,
        ConvSequence,
        ConvWindowS6,
        ConvBlockS6,
        H7168SequenceRecurrentStage,
        TP4SixRowStage,
        SequenceRecurrentStage,
    )


# 衰减和门控各使用两个核，最后一个核兼做 Beta 投影。
S6_AUXILIARY_CORES = 4


class S6HeadPipelineStage:
    """Publish independent QKV heads while auxiliary cores execute in parallel."""

    def __init__(self, heads):
        # 按头数和行分块配置投影。
        self.heads = heads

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
        qkv_cores = get_block_num() - S6_AUXILIARY_CORES
        if block < qkv_cores:
            projection = SequenceProjectionStage()
            convolution = ConvSequence(
                use_token_window=True, use_aiv_subblocks=True, use_fixed_seq_len=True
            )
            rounds = (3 * self.heads + qkv_cores - 1 - block) // qkv_cores
            # 每轮推进一个头任务，投影完成后由配对的向量子核继续卷积。
            for iteration in range(rounds):
                channel = block + iteration * qkv_cores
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
            # 不满十轮时也要回收最后一组信号，避免遗漏尾部消费确认。
            if rounds % 10 != 0:
                vec_sync_block_arrive(PIPE.MTE3, 14, mode=2)
                cube_sync_block_wait(PIPE.S, 14, mode=2)
        else:
            onchip_rewind(reset_sync_id=True)
            auxiliary = block - qkv_cores
            # 辅助核心中单独指定一个计算 beta，随后再安排低秩投影。
            if auxiliary == 3:
                beta_stage = S4ProjectionStage(128, 64)
                beta_stage.project_to_gm(x, wbeta, beta, 0, x.shape[1] // 128)
            # Rewinding allocations does not wait for Beta's in-flight DMA.
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)
            # Independent A copies avoid a subgroup-wide dependency on QKV cores.
            projection = S4ProjectionStage(128)
            low_rank = LowRankDecayStage(projection, self.heads // 2)
            first_head = (auxiliary % 2) * (self.heads // 2)
            begin = first_head * 128
            end = begin + self.heads // 2 * 128
            if auxiliary < 2:
                low_rank.project(
                    decay[None, begin:end],
                    x,
                    wa,
                    wb[begin:end, None],
                    x.shape[1] // 128,
                    get_subblock_id(),
                )
            else:
                low_rank.project(
                    gate[None, begin:end],
                    x,
                    wga,
                    wgb[begin:end, None],
                    x.shape[1] // 128,
                    get_subblock_id(),
                )


class TP4OptimizedKernel:
    """实现单个 TP，为 S8 和 S4 分别缓存编译后的可调用对象。"""

    def __init__(self, sequence, hidden_size=H7168):
        # 绑定定长序列长度，核数在下发时确定。
        self.sequence = sequence
        if sequence == S8:
            self.stage = TP4S8Dispatch(TP4_HEADS)
        else:
            self.stage = TP4S4MultiCoreSchedule(TP4_HEADS)
            self.delayed = S4DelayedGateSchedule()

    @kernel(
        profile=cannbotdsl.ProfileSpec(
            name="mega_recurrent_kda_tp4",
            op_type="MegaRecurrentKDA",
            outputs=("out", "replay_u", "replay_k", "replay_decay"),
            inouts=("conv",),
        )
    )
    def device(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        fa,
        norm,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        gamma,
        wo,
        alog,
        bias,
        checkpoint,
        conv,
        indices,
        accepted,
        wc,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride0,
        conv_stride0,
        conv_length,
        u_stride0,
        k_stride0,
        decay_stride0,
        record_s,
        scale,
        lower,
        eps,
        main_rows,
        width,
        policy,
        selector,
    ):
        # 在设备端划分任务并执行投影、递推和输出阶段。
        initial = CheckpointPool(checkpoint, indices, checkpoint_stride0)
        conv = ConvPool(conv, conv_stride0, conv_length, 3 * TP4_HEADS * HEAD_DIM)
        replay_u_pool = ReplayPool(replay_u, indices, u_stride0, TP4_HEADS, record_s)
        replay_k_pool = ReplayPool(replay_k, indices, k_stride0, TP4_HEADS, record_s)
        replay_decay_pool = ReplayPool(
            replay_decay, indices, decay_stride0, TP4_HEADS, record_s
        )
        if const_expr(self.sequence == S8):
            self.stage.execute(
                out,
                q,
                k,
                v,
                decay,
                gate,
                beta,
                fa,
                norm,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                gamma,
                wo,
                alog,
                bias,
                initial,
                replay_u_pool,
                replay_k_pool,
                replay_decay_pool,
                conv,
                indices,
                accepted,
                wc,
                scale,
                lower,
                eps,
                main_rows,
                width,
                policy,
                selector,
            )
        else:
            # S4 输出投影的行块上限为 128，主投影使用更大行块时需要再次拆分。
            output_rows = main_rows if main_rows <= 128 else 128
            if selector == 2:
                self.delayed.execute(
                    out,
                    q,
                    k,
                    v,
                    decay,
                    gate,
                    beta,
                    fa,
                    norm,
                    x,
                    wqkv,
                    wa,
                    wb,
                    wbeta,
                    wz,
                    gamma,
                    wo,
                    alog,
                    bias,
                    initial,
                    replay_u_pool,
                    replay_k_pool,
                    replay_decay_pool,
                    conv,
                    indices,
                    accepted,
                    wc,
                    scale,
                    lower,
                    eps,
                    main_rows,
                    width,
                    policy,
                    output_rows,
                )
            else:
                self.stage.execute(
                    out,
                    q,
                    k,
                    v,
                    decay,
                    gate,
                    beta,
                    fa,
                    norm,
                    x,
                    wqkv,
                    wa,
                    wb,
                    wbeta,
                    wz,
                    gamma,
                    wo,
                    alog,
                    bias,
                    initial,
                    replay_u_pool,
                    replay_k_pool,
                    replay_decay_pool,
                    conv,
                    indices,
                    accepted,
                    wc,
                    scale,
                    lower,
                    eps,
                    main_rows,
                    width,
                    policy,
                    output_rows,
                )

    @host
    def run(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        fa,
        norm,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        gamma,
        wo,
        alog,
        bias,
        checkpoint,
        conv,
        indices,
        accepted,
        wc,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride0,
        conv_stride0,
        conv_length,
        u_stride0,
        k_stride0,
        decay_stride0,
        record_s,
        scale,
        lower,
        eps,
        main_rows,
        width,
        policy,
        selector,
        cores,
    ):
        # 按核数启动设备内核，保持张量与步长参数的传递顺序。
        self.device[cores](
            out,
            q,
            k,
            v,
            decay,
            gate,
            beta,
            fa,
            norm,
            x,
            wqkv,
            wa,
            wb,
            wbeta,
            wz,
            gamma,
            wo,
            alog,
            bias,
            checkpoint,
            conv,
            indices,
            accepted,
            wc,
            replay_u,
            replay_k,
            replay_decay,
            checkpoint_stride0,
            conv_stride0,
            conv_length,
            u_stride0,
            k_stride0,
            decay_stride0,
            record_s,
            scale,
            lower,
            eps,
            main_rows,
            width,
            policy,
            selector,
        )


class TP8OptimizedKernel:
    """实现单个 TP，为 S8 和 S4 分别缓存编译后的可调用对象。"""

    def __init__(self, sequence, hidden_size=H7168):
        # 绑定定长序列长度，核数在下发时确定。
        self.sequence = sequence
        if sequence == S8:
            self.stage = TP8S8Dispatch(TP8_HEADS)
        else:
            self.stage = TP8S4MultiCoreSchedule(TP8_HEADS)
            self.parallel = S4ParallelSchedule()
            self.pipelined = TP8S4MultiCoreSchedule(TP8_HEADS, pipelined=True)

    @kernel(
        profile=cannbotdsl.ProfileSpec(
            name="mega_recurrent_kda_tp8",
            op_type="MegaRecurrentKDA",
            outputs=("out", "replay_u", "replay_k", "replay_decay"),
            inouts=("conv",),
        )
    )
    def device(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        fa,
        norm,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        gamma,
        wo,
        alog,
        bias,
        checkpoint,
        conv,
        indices,
        accepted,
        wc,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride0,
        conv_stride0,
        conv_length,
        u_stride0,
        k_stride0,
        decay_stride0,
        record_s,
        scale,
        lower,
        eps,
        main_rows,
        width,
        policy,
        selector,
    ):
        # 在设备端划分任务并执行投影、递推和输出阶段。
        initial = CheckpointPool(checkpoint, indices, checkpoint_stride0)
        conv = ConvPool(conv, conv_stride0, conv_length, 3 * TP8_HEADS * HEAD_DIM)
        replay_u_pool = ReplayPool(replay_u, indices, u_stride0, TP8_HEADS, record_s)
        replay_k_pool = ReplayPool(replay_k, indices, k_stride0, TP8_HEADS, record_s)
        replay_decay_pool = ReplayPool(
            replay_decay, indices, decay_stride0, TP8_HEADS, record_s
        )
        if const_expr(self.sequence == S8):
            self.stage.execute(
                out,
                q,
                k,
                v,
                decay,
                gate,
                beta,
                fa,
                norm,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                gamma,
                wo,
                alog,
                bias,
                initial,
                replay_u_pool,
                replay_k_pool,
                replay_decay_pool,
                conv,
                indices,
                accepted,
                wc,
                scale,
                lower,
                eps,
                main_rows,
                width,
                policy,
                selector,
            )
        else:
            output_rows = main_rows if main_rows <= 128 else 128
            # S4 的选择号来自主机端计划，分别对应并行、流水和常规执行路径。
            if selector == 1:
                self.parallel.execute(
                    out,
                    q,
                    k,
                    v,
                    decay,
                    gate,
                    beta,
                    fa,
                    norm,
                    x,
                    wqkv,
                    wa,
                    wb,
                    wbeta,
                    wz,
                    gamma,
                    wo,
                    alog,
                    bias,
                    initial,
                    replay_u_pool,
                    replay_k_pool,
                    replay_decay_pool,
                    conv,
                    indices,
                    accepted,
                    wc,
                    scale,
                    lower,
                    eps,
                    main_rows,
                    width,
                    policy,
                    output_rows,
                )
            elif selector == 2:
                self.pipelined.execute(
                    out,
                    q,
                    k,
                    v,
                    decay,
                    gate,
                    beta,
                    fa,
                    norm,
                    x,
                    wqkv,
                    wa,
                    wb,
                    wbeta,
                    wz,
                    gamma,
                    wo,
                    alog,
                    bias,
                    initial,
                    replay_u_pool,
                    replay_k_pool,
                    replay_decay_pool,
                    conv,
                    indices,
                    accepted,
                    wc,
                    scale,
                    lower,
                    eps,
                    main_rows,
                    width,
                    policy,
                    output_rows,
                )
            else:
                self.stage.execute(
                    out,
                    q,
                    k,
                    v,
                    decay,
                    gate,
                    beta,
                    fa,
                    norm,
                    x,
                    wqkv,
                    wa,
                    wb,
                    wbeta,
                    wz,
                    gamma,
                    wo,
                    alog,
                    bias,
                    initial,
                    replay_u_pool,
                    replay_k_pool,
                    replay_decay_pool,
                    conv,
                    indices,
                    accepted,
                    wc,
                    scale,
                    lower,
                    eps,
                    main_rows,
                    width,
                    policy,
                    output_rows,
                )

    @host
    def run(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        fa,
        norm,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        gamma,
        wo,
        alog,
        bias,
        checkpoint,
        conv,
        indices,
        accepted,
        wc,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride0,
        conv_stride0,
        conv_length,
        u_stride0,
        k_stride0,
        decay_stride0,
        record_s,
        scale,
        lower,
        eps,
        main_rows,
        width,
        policy,
        selector,
        cores,
    ):
        # 按核数启动设备内核，保持张量与步长参数的传递顺序。
        self.device[cores](
            out,
            q,
            k,
            v,
            decay,
            gate,
            beta,
            fa,
            norm,
            x,
            wqkv,
            wa,
            wb,
            wbeta,
            wz,
            gamma,
            wo,
            alog,
            bias,
            checkpoint,
            conv,
            indices,
            accepted,
            wc,
            replay_u,
            replay_k,
            replay_decay,
            checkpoint_stride0,
            conv_stride0,
            conv_length,
            u_stride0,
            k_stride0,
            decay_stride0,
            record_s,
            scale,
            lower,
            eps,
            main_rows,
            width,
            policy,
            selector,
        )


class TP16OptimizedKernel:
    """实现单个 TP，为 S8 和 S4 分别缓存编译后的可调用对象。"""

    def __init__(self, sequence, hidden_size=H7168):
        # 绑定定长序列长度，核数在下发时确定。
        self.sequence = sequence
        if sequence == S8:
            self.stage = TP16S8Dispatch(TP16_HEADS, hidden_size)
        else:
            self.stage = TP16S4MultiCoreSchedule(TP16_HEADS)

    @kernel(
        profile=cannbotdsl.ProfileSpec(
            name="mega_recurrent_kda_tp16",
            op_type="MegaRecurrentKDA",
            outputs=("out", "replay_u", "replay_k", "replay_decay"),
            inouts=("conv",),
        )
    )
    def device(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        fa,
        norm,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        gamma,
        wo,
        alog,
        bias,
        checkpoint,
        conv,
        indices,
        accepted,
        wc,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride0,
        conv_stride0,
        conv_length,
        u_stride0,
        k_stride0,
        decay_stride0,
        record_s,
        scale,
        lower,
        eps,
        main_rows,
        width,
        policy,
        selector,
    ):
        # 在设备端划分任务并执行投影、递推和输出阶段。
        initial = CheckpointPool(checkpoint, indices, checkpoint_stride0)
        conv = ConvPool(conv, conv_stride0, conv_length, 3 * TP16_HEADS * HEAD_DIM)
        replay_u_pool = ReplayPool(replay_u, indices, u_stride0, TP16_HEADS, record_s)
        replay_k_pool = ReplayPool(replay_k, indices, k_stride0, TP16_HEADS, record_s)
        replay_decay_pool = ReplayPool(
            replay_decay, indices, decay_stride0, TP16_HEADS, record_s
        )
        # S8 传递调度选择号，S4 则需要单独给出输出投影的行块大小。
        if const_expr(self.sequence == S8):
            self.stage.execute(
                out,
                q,
                k,
                v,
                decay,
                gate,
                beta,
                fa,
                norm,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                gamma,
                wo,
                alog,
                bias,
                initial,
                replay_u_pool,
                replay_k_pool,
                replay_decay_pool,
                conv,
                indices,
                accepted,
                wc,
                scale,
                lower,
                eps,
                main_rows,
                width,
                policy,
                selector,
            )
        else:
            output_rows = main_rows if main_rows <= 128 else 128
            self.stage.execute(
                out,
                q,
                k,
                v,
                decay,
                gate,
                beta,
                fa,
                norm,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                gamma,
                wo,
                alog,
                bias,
                initial,
                replay_u_pool,
                replay_k_pool,
                replay_decay_pool,
                conv,
                indices,
                accepted,
                wc,
                scale,
                lower,
                eps,
                main_rows,
                width,
                policy,
                output_rows,
            )

    @host
    def run(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        fa,
        norm,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        gamma,
        wo,
        alog,
        bias,
        checkpoint,
        conv,
        indices,
        accepted,
        wc,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride0,
        conv_stride0,
        conv_length,
        u_stride0,
        k_stride0,
        decay_stride0,
        record_s,
        scale,
        lower,
        eps,
        main_rows,
        width,
        policy,
        selector,
        cores,
    ):
        # 按核数启动设备内核，保持张量与步长参数的传递顺序。
        self.device[cores](
            out,
            q,
            k,
            v,
            decay,
            gate,
            beta,
            fa,
            norm,
            x,
            wqkv,
            wa,
            wb,
            wbeta,
            wz,
            gamma,
            wo,
            alog,
            bias,
            checkpoint,
            conv,
            indices,
            accepted,
            wc,
            replay_u,
            replay_k,
            replay_decay,
            checkpoint_stride0,
            conv_stride0,
            conv_length,
            u_stride0,
            k_stride0,
            decay_stride0,
            record_s,
            scale,
            lower,
            eps,
            main_rows,
            width,
            policy,
            selector,
        )


# TH 路径单个处理窗口的行数。
TH_WINDOW_ROWS = 4096


class S6ReplayDecayStage(LowRankDecayStage):
    """两个 AIV 各处理一个头的 64 列，在投影完成后立即发布衰减记录。"""

    def __init__(self, projection, heads_per_core):
        # 按向量宽度为衰减计算分配投影、激活和偏置缓冲。
        super().__init__(projection, heads_per_core)
        rows = projection.row_count
        self.raw = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((rows, FP32_VECTOR_SIZE)), depth=1
        )
        self.activated = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((rows, FP32_VECTOR_SIZE)), depth=2
        )
        self.alpha = Buffer(MemLoc.UB, dtypes.float32, make_layout((FP32_VECTOR_SIZE,)))
        self.bias = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, FP32_VECTOR_SIZE))
        )

    @jit
    def load_alpha(self, alog):
        # 载入衰减参数供回放记录计算使用。
        # TP1 有 64 个头，TP4 只读取前 16 个有效元素。
        mem_copy(self.alpha[0 : alog.shape[0],], alog)
        with vf(mode="simd"):
            mask, _ = update_mask(alog.shape[0], elem_bits=32)
            vstore(
                self.alpha,
                0,
                vneg(vexp(vload(self.alpha, 0), mask=mask), mask=mask),
                mask,
            )

    @jit
    def publish_records(self, expansion, pool, head, begin, end, bias, lower):
        # 把有效行的衰减结果写入回放池。
        mem_copy(self.raw.next_write(), expansion.partition(dim=1))
        raw = self.raw.next_read()
        activated_buffer = self.activated.next_write()
        first_column = get_subblock_id() * FP32_VECTOR_SIZE
        mem_copy(
            self.bias,
            bias[head : head + 1, first_column : first_column + FP32_VECTOR_SIZE],
        )
        with vf(mode="simd"):
            full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            one = vdups(1.0, dtypes.float32)
            alpha = vload_broadcast(self.alpha, head)
            dt_bias = vload(self.bias, 0)
            # 先按行处理激活，再把衰减结果转成回放池要求的行列顺序。
            for row in range(end - begin):
                offset = row * FP32_VECTOR_SIZE
                # Split-N FIX uses FP32; round once before applying the gate.
                rounded = vcast(vload(raw, offset), dtypes.bfloat16, mask=full)
                gate = vcast(rounded, dtypes.float32, mask=full)
                gate = vmul(alpha, vadd(gate, dt_bias, mask=full), mask=full)
                denom = vadds(vexp(gate, mask=full), 1.0, mask=full)
                activated = vdiv(one, denom, mask=full, precision_mode=False)
                decay = vexp(vmuls(activated, lower, mask=full), mask=full)
                vstore(activated_buffer, offset, decay, full)
        ready_buffer = self.activated.next_read()
        # 当前行块可能横跨多个六行请求。先求交集，再将全局行号分别换算成槽内和块内偏移。
        for batch in range(begin // 6, (end + 5) // 6):
            request = batch * 6
            lo = begin if begin > request else request
            hi = end if end < request + 6 else request + 6
            tile = replay_head(pool, batch, head)
            mem_copy(
                tile[
                    lo - request : hi - request,
                    first_column : first_column + FP32_VECTOR_SIZE,
                ],
                ready_buffer[lo - begin : hi - begin, None],
            )

    @jit
    def project_to_replay(
        self, hidden, fa_weight, fb_weight, pool, head_begin, begin, end, bias, lower
    ):
        # 将衰减投影结果直接送入回放记录。
        self.projection_stage.matmul_hidden(
            hidden, fa_weight, 0, hidden.shape[1] // PROJ_TILE_K
        )
        fa = from_tensor(
            self.projection_stage.l0c.next_read(),
            layout=make_layout(self.projection_stage.l0c_shape),
            data_format="nz",
        )
        mem_copy(self.fa_l1, fa)
        # 每个本地头独立写回放记录，列偏移只选择当前向量段。
        for local_head in range(self.num_heads):
            mem_copy(
                self.fb_l1,
                tile_slice(fb_weight, (HEAD_DIM, HEAD_DIM), (local_head, 0)),
                options=copy_options(
                    l2_cache_ctl=self.projection_stage.weight_l2_cache_ctl
                ),
            )
            self.projection_stage.matmul_resident(self.fa_l1, self.fb_l1)
            expansion = from_tensor(
                self.projection_stage.l0c.next_read(),
                layout=make_layout(self.projection_stage.l0c_shape),
                data_format="nz",
            )
            self.publish_records(
                expansion, pool, head_begin + local_head, begin, end, bias, lower
            )


class VariableLengthMegaKernel:
    def __init__(
        self, heads, hidden_size, use_fixed_seq_len, low_rank_gate=False, aux24=False
    ):
        self.aux24 = aux24
        # 按头数和序列布局选择窗口行数及门控路径。
        self.heads = heads
        self.hidden_size = hidden_size
        self.use_fixed_seq_len = use_fixed_seq_len
        self.low_rank_gate = low_rank_gate
        self.tp4_low_rank = (
            hidden_size == H4096 and heads == H4096_TP4_HEADS and low_rank_gate
        )
        self.window_rows = 126 if heads == 64 and use_fixed_seq_len else TH_WINDOW_ROWS
        self.beta_width = (
            (heads + BETA_TILE_WIDTH - 1) // BETA_TILE_WIDTH
        ) * BETA_TILE_WIDTH

    @jit
    def _qkv_prefix(self, m, c):
        # Charge Gate/Beta/Decay 2/1/2 projection slots. Decay wraps at m=10.
        slots = 53 * m
        quota = slots // 28 * c + max(0, c + slots % 28 - 28)
        debit = (
            2 * min(c, 3 * m) - min(max(0, c - m), m) + 2 * min(c, max(0, 3 * m - 28))
        )
        return quota - debit

    @jit
    def _next_projection_tile(self, rows, projection_index):
        """切换投影前排空本核流水，并返回当前核在下一路投影中的首个行块。"""
        if const_expr(self.tp4_low_rank):
            # 三路只读同一输入，输出互不重叠。复用片上空间前仅需等待本核读写结束。
            cube_sync_all()
            vec_sync_all()
            # 按 Gate、Beta、Decay 顺序连续编号行块，再轮转分核。单行块时分别落在核 0、1、2。
            cores = get_block_num()
            offset = (projection_index * (rows // PROJ_TILE_M)) % cores
            return (get_block_idx() + cores - offset) % cores
        else:
            global_sync_all()
            return get_block_idx()

    @kernel(
        profile=cannbotdsl.ProfileSpec(
            name="mega_recurrent_kda_variable",
            op_type="MegaRecurrentKDA",
            outputs=("out", "replay_u", "replay_k", "replay_decay"),
            inouts=("conv",),
        )
    )
    def device(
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
        # 在设备端划分任务并执行投影、递推和输出阶段。
        # 仅在整批落入一个窗口且所有边界均为 6 的倍数时启用整序列模式。
        # 在设备上读边界，避免图回放时沿用捕获时的长度。
        six_rows = dtypes.int64(0)
        if const_expr(self.tp4_low_rank and not self.use_fixed_seq_len):
            if (
                x.shape[0] <= self.window_rows
                and x.shape[0] == indices.shape[0] * 6
                and (
                    get_block_num() == 32
                    or (
                        get_block_num() == 28
                        and (x.shape[0] >= 48 and x.shape[0] <= 1200)
                    )
                )
            ):
                six_rows = dtypes.int64(1)
                for seq in range(indices.shape[0] + 1):
                    if dtypes.int64(cu[seq]) != seq * 6:
                        six_rows = dtypes.int64(0)
        first = dtypes.int64(0)
        for start in range(0, x.shape[0], self.window_rows):
            end = start + self.window_rows
            if end > x.shape[0]:
                end = x.shape[0]
            count = end - start
            rows = (count + PROJ_TILE_M - 1) // PROJ_TILE_M * PROJ_TILE_M

            # 先确定窗口覆盖哪些请求，定长路径按长度换算，变长路径保留边界表用于裁剪。
            if const_expr(self.use_fixed_seq_len):
                first = start // uniform_length
                last = (end + uniform_length - 1) // uniform_length
                window_cu = cu
            else:
                while dtypes.int64(cu[first + 1]) <= start:
                    first += 1
                last = first + 1
                while dtypes.int64(cu[last]) < end:
                    last += 1
                window_cu = cu[first : last + 1,]
            window_indices = indices[first:last,]
            window_accepted = accepted[first:last,]

            onchip_rewind(reset_sync_id=True)
            x_tile = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((1, self.hidden_size))
            )
            for row in range(
                get_block_idx() * 2 + get_subblock_id(), rows, get_block_num() * 2
            ):
                src_row = start + row
                # 投影要求行块对齐。超出有效行的部分重复末行，最终写回时会裁掉这些补齐行。
                if src_row >= end:
                    src_row = end - 1
                mem_copy(x_tile, x[src_row : src_row + 1, None])
                mem_copy(padded_x[row : row + 1, None], x_tile)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

            # M256 每窗覆盖 42 个完整 S6 请求，每核同时投影相邻两头，两个 AIV 各消费一个头。
            chip_windows = dtypes.int64(0)
            if (
                const_expr(self.tp4_low_rank)
                and six_rows == 1
                and count >= 144
                and get_block_num() == 32
            ):
                chip_windows = (count + 251) // 252
            x_window = padded_x[0:rows, None]
            copy_count = count
            direct_qkv = dtypes.int64(0)
            if const_expr(self.aux24):
                if (
                    dtypes.int64(cu[0]) == 0
                    and dtypes.int64(cu[1]) == 6
                    and dtypes.int64(cu[2]) == 12
                    and dtypes.int64(cu[3]) == 18
                    and dtypes.int64(cu[4]) == 24
                ):
                    direct_qkv = dtypes.int64(1)
            # Reserve the auxiliary cores only if at least one QKV producer remains.
            if (
                const_expr(self.heads == 64 and self.low_rank_gate)
                and get_block_num() > S6_AUXILIARY_CORES
            ):
                projection_pipeline = S6HeadPipelineStage(self.heads)
                projection_pipeline.execute(
                    x_window,
                    wqkv,
                    wa,
                    wb,
                    wbeta,
                    wga,
                    wgb,
                    raw[0:rows, None],
                    decay[0:rows, None],
                    beta[0:rows, None],
                    gate[0:rows, None],
                    convolved,
                    conv,
                    window_indices,
                    window_accepted,
                    window_cu,
                    wc,
                    conv_stride,
                    start,
                    end,
                    first,
                    uniform_length,
                )
                global_sync_all()
                onchip_rewind(reset_sync_id=True)
            else:
                if const_expr(self.low_rank_gate):
                    # 单窗 24 行，辅助投影仍占用前 3 核，QKV 使用余下 25 核。
                    if const_expr(self.aux24):
                        front_ub = ExperimentalCubeTile(
                            32, 256, 128, 64, 2, 2, 2, 2, 1, True, 0
                        )
                        ub_pair = RingBuffer(
                            MemLoc.UB, dtypes.float32, make_layout((32, 128)), depth=1
                        )
                        ub_conv = ConvOnChipS6Head48()
                        if direct_qkv == 1:
                            if get_block_idx() >= 3 and get_block_idx() < 27:
                                pair = get_block_idx() - 3
                                acc_pair = from_tensor(
                                    front_ub.accumulator_l0c.next_write(),
                                    layout=make_layout((32, 256)),
                                    data_format="nz",
                                )
                                front_ub.accumulate_tile(
                                    acc_pair, x_window, wqkv, 0, pair, 0, 32
                                )
                                mem_copy(
                                    ub_pair.next_write(), acc_pair.partition(dim=1)
                                )
                                ub_conv.convolve_fragment(
                                    convolved,
                                    ub_pair.next_read(),
                                    conv,
                                    window_indices,
                                    window_accepted,
                                    wc,
                                    conv_stride,
                                    self.heads,
                                    (pair * 2 + get_subblock_id()) * HEAD_DIM,
                                    HEAD_DIM,
                                    0,
                                )
                        else:
                            if get_block_idx() >= 3:
                                for plain_col in range(get_block_idx() - 3, 24, 25):
                                    front_ub.project_tile(
                                        raw, x_window, wqkv, 0, plain_col
                                    )
                        cube_sync_all()
                        vec_sync_all()
                    else:
                        projection = SequenceProjectionStage()
                        if const_expr(
                            self.hidden_size == H4096 and self.heads == H4096_TP4_HEADS
                        ) and (
                            get_block_num() == 32
                            or (get_block_num() == 28 and rows == PROJ_TILE_M)
                        ):
                            blocks = rows // PROJ_TILE_M
                            block = get_block_idx()
                            columns = 3 * self.heads
                            if chip_windows == 0:
                                if blocks == 1:
                                    if block >= 3:
                                        for column in range(
                                            block - 3, columns, get_block_num() - 3
                                        ):
                                            projection.project_valid_tile(
                                                raw, x_window, wqkv, 0, column, count
                                            )
                                else:
                                    # Gate、Beta、Decay 各领取 blocks 个任务，大窗口按核数取模。
                                    first_qkv = (
                                        block
                                        + get_block_num()
                                        - (3 * blocks) % get_block_num()
                                    ) % get_block_num()
                                    for task in range(
                                        first_qkv, blocks * columns, get_block_num()
                                    ):
                                        projection.project_valid_tile(
                                            raw,
                                            x_window,
                                            wqkv,
                                            task // columns,
                                            task % columns,
                                            count,
                                        )
                            cube_sync_all()
                            vec_sync_all()
                        elif (
                            const_expr(
                                self.hidden_size == H4096
                                and self.heads == H4096_TP4_HEADS
                            )
                            and get_block_num() == 28
                            and (count >= 144 and count <= 1200 and count != 264)
                        ):
                            nb = rows // PROJ_TILE_M
                            lane_q = get_block_idx()
                            if lane_q >= 3 * nb:
                                for slot_q in range(
                                    self._qkv_prefix(nb, lane_q),
                                    self._qkv_prefix(nb, lane_q + 1),
                                ):
                                    projection.project_valid_tile(
                                        raw,
                                        x_window,
                                        wqkv,
                                        slot_q % nb,
                                        slot_q // nb,
                                        count,
                                    )
                            cube_sync_all()
                            vec_sync_all()
                        elif (
                            const_expr(
                                self.hidden_size == H4096
                                and self.heads == H4096_TP4_HEADS
                            )
                            and get_block_num() == 28
                            and rows > PROJ_TILE_M
                            and rows <= 3 * PROJ_TILE_M
                        ):
                            blocks = rows // PROJ_TILE_M
                            block = get_block_idx()
                            columns = 3 * self.heads
                            # Gate、Beta、Decay 各占 blocks 个核，余下核承担 QKV。
                            reserved = 3 * blocks
                            if block >= reserved:
                                if count == 264 and x.shape[0] == 264:
                                    # B11, 19 QKV cores, six tiles each.
                                    for local_idx in range(block - reserved, 114, 19):
                                        task_id = local_idx
                                        if local_idx >= 76:
                                            task_id = local_idx + 20
                                        projection.project_valid_tile(
                                            raw,
                                            x_window,
                                            wqkv,
                                            task_id // columns,
                                            task_id % columns,
                                            count,
                                        )
                                else:
                                    for task in range(
                                        block - reserved,
                                        blocks * columns,
                                        get_block_num() - reserved,
                                    ):
                                        projection.project_valid_tile(
                                            raw,
                                            x_window,
                                            wqkv,
                                            task // columns,
                                            task % columns,
                                            count,
                                        )
                            cube_sync_all()
                            vec_sync_all()
                        else:
                            projection.project(raw[0:rows, None], x_window, wqkv)
                            global_sync_all()
                    onchip_rewind(reset_sync_id=True)
                    if const_expr(self.aux24):
                        if get_block_idx() == 0:
                            gate_projection_pair = S6PairedLowRankStage(32, self.heads)
                            gate_projection_pair.project_pairs(gate, x_window, wga, wgb)
                    else:
                        gate_projection = LowRankDecayStage(
                            S4ProjectionStage(PROJ_TILE_M), self.heads
                        )
                        for tile in range(
                            get_block_idx(), rows // PROJ_TILE_M, get_block_num()
                        ):
                            gate_projection.project(
                                tile_slice(
                                    gate,
                                    (PROJ_TILE_M, self.heads * HEAD_DIM),
                                    (tile, 0),
                                ),
                                tile_slice(
                                    x_window, (PROJ_TILE_M, self.hidden_size), (tile, 0)
                                ),
                                wga,
                                wgb,
                                self.hidden_size // PROJ_TILE_K,
                                get_subblock_id(),
                            )
                else:
                    projection = SequenceProjectionStage()
                    projection.project(raw[0:rows, None], x_window, wqkv)
                    projection.project(gate[0:rows, None], x_window, wz)
                beta_first_tile = self._next_projection_tile(rows, 1)
                onchip_rewind(reset_sync_id=True)

                beta_stage = (
                    S4ProjectionStage(PROJ_TILE_M, self.beta_width)
                    if self.heads == 64
                    else S4BetaProjectionStage(PROJ_TILE_M, self.beta_width)
                )
                # beta 每头只有一列，按行分块后由各核分摊。
                for tile in range(
                    beta_first_tile, rows // PROJ_TILE_M, get_block_num()
                ):
                    beta_stage.project_to_gm(
                        tile_slice(
                            x_window, (PROJ_TILE_M, self.hidden_size), (tile, 0)
                        ),
                        wbeta,
                        tile_slice(beta, (PROJ_TILE_M, self.beta_width), (tile, 0)),
                        0,
                        self.hidden_size // PROJ_TILE_K,
                    )
                decay_first_tile = self._next_projection_tile(rows, 2)
                onchip_rewind(reset_sync_id=True)

                if (
                    const_expr(self.tp4_low_rank and not self.aux24)
                    and chip_windows > 0
                ):
                    # 同一行块跨越多个请求，按实际序列边界发布 FP32 衰减，供六行递推直接读取。
                    decay_pool = ReplayPool(
                        replay_decay, window_indices, decay_stride, self.heads, record_s
                    )
                    early_decay = S6ReplayDecayStage(
                        S4ProjectionStage(PROJ_TILE_M), self.heads
                    )
                    early_decay.load_alpha(alog)
                    for tile in range(
                        decay_first_tile, rows // PROJ_TILE_M, get_block_num()
                    ):
                        begin_row = tile * PROJ_TILE_M
                        early_decay.project_to_replay(
                            x_window[begin_row : begin_row + PROJ_TILE_M, None],
                            wa,
                            wb,
                            decay_pool,
                            0,
                            begin_row,
                            min(begin_row + PROJ_TILE_M, count),
                            bias,
                            lower,
                        )
                else:
                    onchip_rewind(reset_sync_id=True)
                    if const_expr(self.aux24):
                        if decay_first_tile == 0:
                            low_rank_pair = S6PairedLowRankStage(32, self.heads)
                            low_rank_pair.project_pairs(decay, x_window, wa, wb)
                    else:
                        low_rank = LowRankDecayStage(
                            S4ProjectionStage(PROJ_TILE_M), self.heads
                        )
                        for tile in range(
                            decay_first_tile, rows // PROJ_TILE_M, get_block_num()
                        ):
                            low_rank.project(
                                tile_slice(
                                    decay,
                                    (PROJ_TILE_M, self.heads * HEAD_DIM),
                                    (tile, 0),
                                ),
                                tile_slice(
                                    x_window, (PROJ_TILE_M, self.hidden_size), (tile, 0)
                                ),
                                wa,
                                wb,
                                self.hidden_size // PROJ_TILE_K,
                                get_subblock_id(),
                            )
                if const_expr(self.tp4_low_rank and not self.aux24):
                    if get_block_num() == 28 and count == 264 and x.shape[0] == 264:
                        # The nine auxiliary cores have completed their own projections.
                        cube_sync_all()
                        vec_sync_all()
                        onchip_rewind(reset_sync_id=True)
                        reclaim = SequenceProjectionStage()
                        if get_block_idx() < 9:
                            # Beta cores 3,4,5 take four tiles, the others take three.
                            for j in range((get_block_idx() + 6) % 9, 30, 9):
                                reclaim_id = 76 + j
                                if j >= 20:
                                    reclaim_id = 114 + j
                                reclaim.project_valid_tile(
                                    raw,
                                    x_window,
                                    wqkv,
                                    reclaim_id // 48,
                                    reclaim_id % 48,
                                    count,
                                )
                    if get_block_num() == 28 and (
                        count >= 144 and count <= 1200 and count != 264
                    ):
                        cube_sync_all()
                        vec_sync_all()
                        onchip_rewind(reset_sync_id=True)
                        helper = SequenceProjectionStage()
                        nb2 = rows // PROJ_TILE_M
                        assist = get_block_idx()
                        if assist < 3 * nb2:
                            for seq_q in range(
                                self._qkv_prefix(nb2, assist),
                                self._qkv_prefix(nb2, assist + 1),
                            ):
                                helper.project_valid_tile(
                                    raw,
                                    x_window,
                                    wqkv,
                                    seq_q % nb2,
                                    seq_q // nb2,
                                    count,
                                )
                global_sync_all()
                onchip_rewind(reset_sync_id=True)

                if chip_windows == 0 and direct_qkv == 0:
                    if const_expr(self.tp4_low_rank) and six_rows == 1:
                        if get_block_num() == 28:
                            conv_lane = get_block_idx() * 2 + get_subblock_id()
                            if conv_lane < 48:
                                ConvBlockS6(single_aiv=True).convolve(
                                    convolved,
                                    raw,
                                    conv,
                                    window_indices,
                                    window_accepted,
                                    window_cu,
                                    wc,
                                    conv_stride,
                                    start,
                                    end,
                                    first,
                                    6,
                                    conv_lane,
                                )
                        else:
                            ConvWindowS6().convolve(
                                convolved,
                                raw,
                                conv,
                                window_indices,
                                window_accepted,
                                window_cu,
                                wc,
                                conv_stride,
                                start,
                                end,
                                first,
                                6,
                            )
                    else:
                        onchip_rewind(reset_sync_id=True)
                        convolution = ConvSequence(
                            use_token_window=True,
                            use_aiv_subblocks=True,
                            use_fixed_seq_len=self.use_fixed_seq_len,
                        )
                        convolution.convolve(
                            convolved,
                            raw,
                            conv,
                            window_indices,
                            window_accepted,
                            window_cu,
                            wc,
                            conv_stride,
                            start,
                            end,
                            first,
                            uniform_length,
                        )
                global_sync_all()
                onchip_rewind(reset_sync_id=True)

            # 三个回放池共用当前窗口的槽号索引，各自保留原始物理步长。
            replay_u_pool = ReplayPool(
                replay_u, window_indices, u_stride, self.heads, record_s
            )
            replay_k_pool = ReplayPool(
                replay_k, window_indices, k_stride, self.heads, record_s
            )
            replay_decay_pool = ReplayPool(
                replay_decay, window_indices, decay_stride, self.heads, record_s
            )
            if const_expr(self.tp4_low_rank and not self.aux24) and chip_windows > 0:
                # 前一窗递推使用 UB，本窗 QKV 在 Cube 上独立累加到 L0C。
                # 同步后两个 AIV 分别接手一头做卷积，Cube 同时投影前一窗输出。
                onchip_rewind(reset_sync_id=True)
                # 16 个头的 Q、K、V 各有 8 个双头列块，前 24 核负责投影，32 核共同写输出。
                fused = S6HeadFlowProjection(256)
                lane = get_block_idx()
                bulk = TP4SixRowStage(self.heads)
                for panel in range(chip_windows + 1):
                    begin = panel * 42
                    stop = min(begin + 42, window_indices.shape[0])
                    if panel > 0:
                        previous_end = min(begin, window_indices.shape[0])
                        bulk.replay_bulk(
                            gated,
                            convolved,
                            decay,
                            beta,
                            gate,
                            gamma,
                            alog,
                            bias,
                            checkpoint,
                            window_indices,
                            window_cu,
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
                            (begin - 42) * self.heads,
                            previous_end * self.heads,
                        )
                    acc = from_tensor(
                        fused.accumulator_l0c.next_write(),
                        layout=make_layout((256, 256)),
                        data_format="nz",
                    )
                    if panel < chip_windows and lane < 24:
                        # 末窗不足 256 行时把读取起点前移，卷积只消费本窗的有效请求。
                        origin = min(begin * 6, rows - 256)
                        fused.accumulate_tile(
                            acc,
                            x_window[origin : origin + 256, None],
                            wqkv,
                            0,
                            lane,
                            0,
                            self.hidden_size // 128,
                        )
                    global_sync_all()
                    onchip_rewind(reset_sync_id=True)
                    # 递推结束后复用 UB，交接区和卷积临时区须在同一次 rewind 之后分配。
                    handoff = RingBuffer(
                        MemLoc.UB, dtypes.float32, make_layout((256, HEAD_DIM)), depth=1
                    )
                    # 复用列分片接口，每个 AIV 处理完整的 128 列，不使用 TP1 的 96 列默认值。
                    conv_stage = ConvOnChipS6Head48()
                    if panel < chip_windows and lane < 24:
                        skip_rows = begin * 6 - min(begin * 6, rows - 256)
                        mem_copy(handoff.next_write(), acc.partition(dim=1))
                        conv_stage.convolve_fragment(
                            convolved[begin * 6 : stop * 6, None],
                            handoff.next_read(),
                            conv,
                            window_indices[begin:stop,],
                            window_accepted[begin:stop,],
                            wc,
                            conv_stride,
                            self.heads,
                            (2 * lane + get_subblock_id()) * HEAD_DIM,
                            HEAD_DIM,
                            skip_rows * HEAD_DIM,
                        )
                    cube_sync_all()
                    if panel > 0:
                        # 全部核各投影一列块。相邻窗补齐行仅写入工作区，之后由下一窗覆盖。
                        out_base = min((panel - 1) * 252, rows - 256)
                        fused.project_head128(
                            padded_out[out_base : out_base + 256, None],
                            gated[out_base : out_base + 256, None],
                            wo,
                            0,
                            lane,
                        )
                    global_sync_all()
                onchip_rewind(reset_sync_id=True)
            else:
                onchip_rewind(reset_sync_id=True)
                recurrent = SequenceRecurrentStage(
                    self.heads,
                    use_token_window=True,
                    use_aiv_subblocks=True,
                    use_fixed_seq_len=self.use_fixed_seq_len,
                    use_strict_math=self.heads == 64,
                    pack_six_records=self.tp4_low_rank,
                )
                # 仅对单窗 B4 S6 28 核使用，保持原始 K 累加顺序。
                if (
                    const_expr(self.tp4_low_rank and not self.use_fixed_seq_len)
                    and get_block_num() == 28
                    and x.shape[0] == 24
                    and count == 24
                    and indices.shape[0] == 4
                    and dtypes.int64(cu[0]) == 0
                    and dtypes.int64(cu[1]) == 6
                    and dtypes.int64(cu[2]) == 12
                    and dtypes.int64(cu[3]) == 18
                    and dtypes.int64(cu[4]) == 24
                ):
                    # 本分支仅覆盖四条 S6，最终输出只写有效的 24 行。
                    copy_count = dtypes.int64(0)
                    proj_k = SequenceProjectionStage(160)
                    col_k = get_block_idx()
                    c0 = Buffer(
                        MemLoc.L0C,
                        dtypes.float32,
                        make_layout((32, 128)),
                        data_format="nz",
                    )
                    c1 = Buffer(
                        MemLoc.L0C,
                        dtypes.float32,
                        make_layout((32, 160)),
                        data_format="nz",
                    )
                    # 第二段的 Wo 不依赖 gated，在第一轮递推时搬入独立 L1。
                    wo_tail = Buffer(
                        MemLoc.L1,
                        dtypes.bfloat16,
                        make_layout((160 * 128,)),
                        data_format="nd",
                    )
                    wo160 = from_tensor(
                        wo_tail, layout=make_layout((160, 128)), data_format="nz"
                    )
                    wo128 = from_tensor(
                        wo_tail, layout=make_layout((128, 128)), data_format="nz"
                    )
                    if col_k < 16:
                        mem_copy(wo160, tile_slice(wo, (160, 128), (col_k, 12)))
                    else:
                        mem_copy(wo128, tile_slice(wo, (128, 128), (col_k + 4, 12)))
                    recurrent.replay(
                        gated,
                        convolved,
                        decay,
                        beta,
                        gate,
                        gamma,
                        alog,
                        bias,
                        checkpoint,
                        window_indices,
                        window_cu,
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
                        uniform_length,
                        0,
                        56,
                        True,
                    )
                    global_sync_all()
                    recurrent.replay(
                        gated,
                        convolved,
                        decay,
                        beta,
                        gate,
                        gamma,
                        alog,
                        bias,
                        checkpoint,
                        window_indices,
                        window_cu,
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
                        uniform_length,
                        56,
                        64,
                        True,
                    )
                    # 16 × 160 + 12 × 128，全部核只遍历一次 gated。
                    if col_k < 16:
                        proj_k.project_half160(c1, gated, wo, col_k, 0, 12)
                    else:
                        proj_k.project_half(c0, gated, wo, col_k + 4, 0, 12)
                    global_sync_all()
                    if col_k < 16:
                        proj_k.project_half160(c1, gated, wo160, col_k, 12, 13, True)
                        proj_k.project_half160(c1, gated, wo, col_k, 13, 16)
                        mem_copy(
                            out[0:24, (col_k) * 160 : (col_k + 1) * 160],
                            c1[0:24, None],
                        )
                    else:
                        proj_k.project_half(c0, gated, wo128, col_k + 4, 12, 13, True)
                        proj_k.project_half(c0, gated, wo, col_k + 4, 13, 16)
                        mem_copy(
                            out[0:24, (col_k + 4) * 128 : (col_k + 4 + 1) * 128],
                            c0[0:24, None],
                        )
                    global_sync_all()
                    onchip_rewind(reset_sync_id=True)
                elif (
                    const_expr(self.tp4_low_rank)
                    and six_rows == 1
                    and count > 144
                    and get_block_num() == 32
                ):
                    # 每轮完整处理足以覆盖下一个 M128 块的请求，按 4 个请求对齐 64 个 AIV。
                    # Cube 同时读取上一轮已发布的行。相邻轮写入 gated 的区间互不覆盖。
                    blocks = rows // PROJ_TILE_M
                    sequences_per_round = 4
                    rows_per_round = sequences_per_round * 6
                    previous_output = SequenceProjectionStage()
                    for wave in range(blocks + 1):
                        if wave < blocks:
                            first_seq = (
                                wave * PROJ_TILE_M + rows_per_round - 1
                            ) // rows_per_round
                            last_seq = (
                                (wave + 1) * PROJ_TILE_M + rows_per_round - 1
                            ) // rows_per_round
                            first_seq = first_seq * sequences_per_round
                            last_seq = last_seq * sequences_per_round
                            if last_seq > window_indices.shape[0]:
                                last_seq = window_indices.shape[0]
                            recurrent.replay(
                                gated,
                                convolved,
                                decay,
                                beta,
                                gate,
                                gamma,
                                alog,
                                bias,
                                checkpoint,
                                window_indices,
                                window_cu,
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
                                first_seq * self.heads,
                                last_seq * self.heads,
                            )
                        if wave > 0:
                            previous_output.project_valid_tile(
                                padded_out, gated, wo, wave - 1, get_block_idx(), count
                            )
                        global_sync_all()
                    onchip_rewind(reset_sync_id=True)
                else:
                    # 按窗口奇偶交换状态缓冲区，前一窗口的输出作为这一窗口的输入。
                    if start // self.window_rows % 2 == 0:
                        recurrent.replay(
                            gated,
                            convolved,
                            decay,
                            beta,
                            gate,
                            gamma,
                            alog,
                            bias,
                            checkpoint,
                            window_indices,
                            window_cu,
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
                            uniform_length,
                        )
                    else:
                        recurrent.replay(
                            gated,
                            convolved,
                            decay,
                            beta,
                            gate,
                            gamma,
                            alog,
                            bias,
                            checkpoint,
                            window_indices,
                            window_cu,
                            replay_u_pool,
                            replay_k_pool,
                            replay_decay_pool,
                            checkpoint_stride,
                            scale,
                            lower,
                            eps,
                            start,
                            end,
                            carry1,
                            carry0,
                            first,
                            uniform_length,
                        )
                    global_sync_all()
                    onchip_rewind(reset_sync_id=True)

                    output_projection = SequenceProjectionStage()
                    if (
                        const_expr(self.tp4_low_rank)
                        and get_block_num() == 28
                        and x.shape[0] == count
                        and count >= 48
                        and count <= 1200
                    ):
                        copy_count = dtypes.int64(0)
                        for direct_task in range(
                            get_block_idx(), rows // PROJ_TILE_M * 32, 28
                        ):
                            output_projection.project_direct_valid(
                                out,
                                gated,
                                wo,
                                direct_task // 32,
                                direct_task % 32,
                                count,
                            )
                    elif const_expr(self.tp4_low_rank):
                        output_columns = self.hidden_size // PROJ_TILE_M
                        for item in range(
                            get_block_idx(),
                            rows // PROJ_TILE_M * output_columns,
                            get_block_num(),
                        ):
                            output_projection.project_valid_tile(
                                padded_out,
                                gated,
                                wo,
                                item // output_columns,
                                item % output_columns,
                                count,
                            )
                    else:
                        output_projection.project(
                            padded_out[0:rows, None], gated[0:rows, None], wo
                        )
                    global_sync_all()
                    onchip_rewind(reset_sync_id=True)

            out_tile = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((1, self.hidden_size))
            )
            # 只复制输入实际覆盖的行，避免将补齐数据写入相邻请求。
            for row in range(
                get_block_idx() * 2 + get_subblock_id(), copy_count, get_block_num() * 2
            ):
                mem_copy(out_tile, padded_out[row : row + 1, None])
                mem_copy(out[start + row : start + row + 1, None], out_tile)
            global_sync_all()

    @host
    def run(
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
        # 按核数启动设备内核，保持张量与步长参数的传递顺序。
        self.device[cores](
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


class _WindowTransfer:
    """以有效行数确定全局窗口起点，物理槽容量仅用于输入补齐。"""

    @jit
    def _prepare_input(self, x, padded, window, valid_rows):
        # 将当前窗口的有效输入搬入工作区。
        start = window * valid_rows
        end = start + valid_rows
        if end > x.shape[0]:
            end = x.shape[0]
        row = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, self.hidden_size)))
        for i in range(
            get_block_idx() * 2 + get_subblock_id(),
            padded.shape[0],
            get_block_num() * 2,
        ):
            src = start + i
            if src >= end:
                src = end - 1
            mem_copy(row, x[src : src + 1, None])
            mem_copy(padded[i : i + 1, None], row)

    @jit
    def _copy_output(self, out, padded, window, valid_rows):
        # 将窗口内的有效结果写回输出张量。
        start = window * valid_rows
        count = out.shape[0] - start
        if count > valid_rows:
            count = valid_rows
        row = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, self.hidden_size)))
        for i in range(
            get_block_idx() * 2 + get_subblock_id(), count, get_block_num() * 2
        ):
            mem_copy(row, padded[i : i + 1, None])
            mem_copy(out[start + i : start + i + 1, None], row)


# H7168 全秩 TH 和 S16 使用不同的 Native 编译入口。
class H7168VariableLengthMegaKernel:
    def __init__(self, heads, hidden_size, use_fixed_seq_len, low_rank_gate=False):
        # 按头数和序列布局选择窗口行数及门控路径。
        self.heads = heads
        self.hidden_size = hidden_size
        self.use_fixed_seq_len = use_fixed_seq_len
        self.low_rank_gate = low_rank_gate
        self.window_rows = TH_WINDOW_ROWS
        self.beta_width = (
            (heads + BETA_TILE_WIDTH - 1) // BETA_TILE_WIDTH
        ) * BETA_TILE_WIDTH

    @kernel(
        profile=cannbotdsl.ProfileSpec(
            name="mega_recurrent_kda_variable",
            op_type="MegaRecurrentKDA",
            outputs=("out", "replay_u", "replay_k", "replay_decay"),
            inouts=("conv",),
        )
    )
    def device(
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
        # 在设备端划分任务并执行投影、递推和输出阶段。
        first = dtypes.int64(0)
        for start in range(0, x.shape[0], self.window_rows):
            end = start + self.window_rows
            if end > x.shape[0]:
                end = x.shape[0]
            count = end - start
            # 投影按对齐后的行数计算，请求边界和最终写回仍使用有效行数。
            rows = (count + PROJ_TILE_M - 1) // PROJ_TILE_M * PROJ_TILE_M

            if const_expr(self.use_fixed_seq_len):
                first = start // uniform_length
                last = (end + uniform_length - 1) // uniform_length
                window_cu = cu
            else:
                while dtypes.int64(cu[first + 1]) <= start:
                    first += 1
                last = first + 1
                while dtypes.int64(cu[last]) < end:
                    last += 1
                window_cu = cu[first : last + 1,]
            window_indices = indices[first:last,]
            window_accepted = accepted[first:last,]

            onchip_rewind(reset_sync_id=True)
            x_tile = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((1, self.hidden_size))
            )
            for row in range(
                get_block_idx() * 2 + get_subblock_id(), rows, get_block_num() * 2
            ):
                src_row = start + row
                # 末块不足时读取最后一个有效 token，避免补齐过程中越过输入末尾。
                if src_row >= end:
                    src_row = end - 1
                mem_copy(x_tile, x[src_row : src_row + 1, None])
                mem_copy(padded_x[row : row + 1, None], x_tile)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

            x_window = padded_x[0:rows, None]
            projection = SequenceProjectionStage()
            projection.project(raw[0:rows, None], x_window, wqkv)
            projection.project(gate[0:rows, None], x_window, wz)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

            beta_stage = H7168S4BetaProjectionStage(PROJ_TILE_M, self.beta_width)
            for tile in range(get_block_idx(), rows // PROJ_TILE_M, get_block_num()):
                beta_stage.project_to_gm(
                    tile_slice(x_window, (PROJ_TILE_M, self.hidden_size), (tile, 0)),
                    wbeta,
                    tile_slice(beta, (PROJ_TILE_M, self.beta_width), (tile, 0)),
                    0,
                    self.hidden_size // PROJ_TILE_K,
                )
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

            low_rank = H7168LowRankDecayStage(
                H7168S4ProjectionStage(PROJ_TILE_M), self.heads
            )
            for tile in range(get_block_idx(), rows // PROJ_TILE_M, get_block_num()):
                low_rank.project(
                    tile_slice(decay, (PROJ_TILE_M, self.heads * HEAD_DIM), (tile, 0)),
                    tile_slice(x_window, (PROJ_TILE_M, self.hidden_size), (tile, 0)),
                    wa,
                    wb,
                    self.hidden_size // PROJ_TILE_K,
                    get_subblock_id(),
                )
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

            # H7168 TH 全秩门控路径沿用原有的 SiLU 除法精度。
            convolution = ConvSequence(
                use_token_window=True,
                use_aiv_subblocks=True,
                use_fixed_seq_len=self.use_fixed_seq_len,
                precise_silu_div=True,
            )
            convolution.convolve(
                convolved,
                raw,
                conv,
                window_indices,
                window_accepted,
                window_cu,
                wc,
                conv_stride,
                start,
                end,
                first,
                uniform_length,
            )
            global_sync_all()
            # 投影临时缓冲使用结束后，递推按窗口对应的状态槽重新组织数据。
            onchip_rewind(reset_sync_id=True)

            replay_u_pool = ReplayPool(
                replay_u, window_indices, u_stride, self.heads, record_s
            )
            replay_k_pool = ReplayPool(
                replay_k, window_indices, k_stride, self.heads, record_s
            )
            replay_decay_pool = ReplayPool(
                replay_decay, window_indices, decay_stride, self.heads, record_s
            )
            recurrent = H7168SequenceRecurrentStage(
                self.heads,
                use_token_window=True,
                use_aiv_subblocks=True,
                use_fixed_seq_len=self.use_fixed_seq_len,
                use_strict_math=False,
            )
            # 当前窗口只读取上一轮写好的状态，交替交换输入和输出，防止原地覆盖。
            if start // self.window_rows % 2 == 0:
                recurrent.replay(
                    gated,
                    convolved,
                    decay,
                    beta,
                    gate,
                    gamma,
                    alog,
                    bias,
                    checkpoint,
                    window_indices,
                    window_cu,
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
                    uniform_length,
                )
            else:
                recurrent.replay(
                    gated,
                    convolved,
                    decay,
                    beta,
                    gate,
                    gamma,
                    alog,
                    bias,
                    checkpoint,
                    window_indices,
                    window_cu,
                    replay_u_pool,
                    replay_k_pool,
                    replay_decay_pool,
                    checkpoint_stride,
                    scale,
                    lower,
                    eps,
                    start,
                    end,
                    carry1,
                    carry0,
                    first,
                    uniform_length,
                )
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

            output_projection = SequenceProjectionStage()
            output_projection.project(padded_out[0:rows, None], gated[0:rows, None], wo)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

            out_tile = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((1, self.hidden_size))
            )
            # 用全局行号写回当前窗口的有效部分，跳过补齐行。
            for row in range(
                get_block_idx() * 2 + get_subblock_id(), count, get_block_num() * 2
            ):
                mem_copy(out_tile, padded_out[row : row + 1, None])
                mem_copy(out[start + row : start + row + 1, None], out_tile)
            global_sync_all()

    @host
    def _run_h7168_th(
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
        # 下发H7168的TH布局序列内核。
        self.device[cores](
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


# MXFP8 每组元素数和缩放因子存储步长。
MX_GROUP = 32
_MX_SCALE_PITCH = 32


class _MXQKVWeight(NamedTuple):
    data: Tensor
    scale: Tensor
    fp8_type: object


@jit
def _e8m0_to_f32(
    byte, mask, zero_exponent, minimum_scale_bits, nan_exponent, nan_scale_bits
):
    # 将指数编码还原为FP32缩放因子，单独处理边界编码。
    bits = vshl(byte, 23, mask=mask)
    # E8M0 byte 0 is 2**-127 and byte 255 is NaN.
    bits = vselect(
        minimum_scale_bits, bits, cond_mask=veq(byte, zero_exponent, mask=mask)
    )
    bits = vselect(nan_scale_bits, bits, cond_mask=veq(byte, nan_exponent, mask=mask))
    return vreinterpret_lanes(bits, dtypes.float32)


@jit
def _decode_mxfp8_panel_fp32_packed(
    payload, exponent, nz, fp8_type, panel_rows, scale_offset=None
):
    """Scale native FP8 conversions in FP32 and publish packed BF16 vectors."""
    src = from_tensor(payload, layout=make_layout((panel_rows * INPUT_PROJ_L1_K,)))
    tags = from_tensor(exponent, layout=make_layout((panel_rows * _MX_SCALE_PITCH,)))
    with vf(mode="simd"):
        mask8, _ = update_mask(256, elem_bits=8)
        mask32, _ = update_mask(64, elem_bits=32)
        mask16, _ = update_mask(128, elem_bits=16)
        lanes = varange(0, dtypes.uint16)
        even_lanes = veq(
            vbitwise_and(lanes, vdups(1, dtypes.uint16, mask=mask16), mask=mask16),
            vdups(0, dtypes.uint16, mask=mask16),
            mask=mask16,
        )
        # Each K32 scale serves 16 even lanes and 16 odd lanes.
        groups = vshr(varange(0, dtypes.uint32), 4, mask=mask32)
        if const_expr(scale_offset is not None):
            groups = vadd(
                groups, vdups(scale_offset, dtypes.uint32, mask=mask32), mask=mask32
            )
        indices = (
            groups,
            vadd(groups, vdups(4, dtypes.uint32, mask=mask32), mask=mask32),
        )
        zero_exponent = vdups(0, dtypes.uint32, mask=mask32)
        minimum_scale_bits = vdups(0x00400000, dtypes.uint32, mask=mask32)
        nan_exponent = vdups(255, dtypes.uint32, mask=mask32)
        nan_scale_bits = vdups(0x7FC00000, dtypes.uint32, mask=mask32)
        # 逐行读取缩放信息，当前行的两个 K 半块分别使用前后两组索引。
        for row in range(panel_rows):
            raw_scale = vload_unpack(
                tags, row * _MX_SCALE_PITCH, unpack_mode=UnpackMode.B8_TO_B32
            )
            scales = _e8m0_to_f32(
                vreinterpret_lanes(raw_scale, dtypes.uint32),
                mask32,
                zero_exponent,
                minimum_scale_bits,
                nan_exponent,
                nan_scale_bits,
            )
            # 每次展开 128 个压缩元素，按寄存器布局分离偶数位和奇数位。
            for k_half in range_constexpr(2):
                packed_values = vload_unpack(
                    src,
                    row * INPUT_PROJ_L1_K + 128 * k_half,
                    unpack_mode=UnpackMode.B8_TO_B16,
                )
                encoded = vreinterpret_lanes(packed_values, fp8_type)
                even_fp32 = vcast(
                    encoded, dtypes.float32, mask=mask8, reg_layout=RegLayout.ZERO
                )
                odd_fp32 = vcast(
                    encoded, dtypes.float32, mask=mask8, reg_layout=RegLayout.TWO
                )
                factors = vgather_reg(scales, indices[k_half])
                # 反量化在 FP32 中完成，再将奇偶两路转成 BF16，合并后按 NZ 分块步长写回。
                even_bf16 = vcast(
                    vmul(even_fp32, factors, mask=mask32),
                    dtypes.bfloat16,
                    mask=mask32,
                    reg_layout=RegLayout.ZERO,
                )
                odd_bf16 = vcast(
                    vmul(odd_fp32, factors, mask=mask32),
                    dtypes.bfloat16,
                    mask=mask32,
                    reg_layout=RegLayout.ONE,
                )
                values = vreinterpret_lanes(
                    vselect(
                        vreinterpret_lanes(even_bf16, dtypes.uint16),
                        vreinterpret_lanes(odd_bf16, dtypes.uint16),
                        cond_mask=even_lanes,
                    ),
                    dtypes.bfloat16,
                )
                vstore_strided(
                    nz,
                    k_half * 128 * panel_rows + row * 16,
                    values,
                    mask16,
                    block_stride=panel_rows,
                )


class _MXWeightPanel:
    """Dequantize each K256 panel on paired AIVs and publish its NZ L1 slot."""

    def __init__(self):
        # 按压缩载荷大小分配权重搬运和解码缓冲。
        self.rows = 64
        self.payload_bytes = self.rows * INPUT_PROJ_L1_K
        self.input_bytes = self.payload_bytes + self.rows * _MX_SCALE_PITCH
        self.l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((128, INPUT_PROJ_L1_K)), depth=2
        )
        self.raw = RingBuffer(
            MemLoc.UB,
            dtypes.uint8,
            make_layout((1, self.input_bytes + 3 * _MX_SCALE_PITCH)),
            depth=2,
        )
        self.decoded = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((self.rows, INPUT_PROJ_L1_K)),
            depth=2,
            data_format="nz",
        )

    @jit
    def load(self, weight, column, k_tile_idx):
        # 载入指定列与归约分块的压缩权重。
        slot = self.raw.next_write()
        payload = slot[None, 0 : self.payload_bytes].view(self.rows, INPUT_PROJ_L1_K)
        exponent = slot[None, self.payload_bytes : self.input_bytes].view(
            self.rows, _MX_SCALE_PITCH
        )
        panel = column * 2 + get_subblock_id()
        mem_copy(
            payload,
            tile_slice(weight.data, (self.rows, INPUT_PROJ_L1_K), (panel, k_tile_idx)),
            options=copy_options(l2_cache_ctl=4),
        )
        mem_copy(
            exponent[None, 0 : INPUT_PROJ_L1_K // MX_GROUP],
            tile_slice(
                weight.scale,
                (self.rows, INPUT_PROJ_L1_K // MX_GROUP),
                (panel, k_tile_idx),
            ),
            options=copy_options(l2_cache_ctl=4),
        )

    @jit
    def first(self, weight, column):
        # 启动第一个权重分块的预取。
        self.load(weight, column, 0)

    @jit
    def next(self, weight, column, k_tile_idx, count):
        # 取出当前权重分块，并在未到末块时预取下一块。
        destination = self.l1.next_write()
        # 当前分块解码时提前装入下一块，最后一轮不再申请新的写槽。
        if k_tile_idx + 1 < count:
            self.load(weight, column, k_tile_idx + 1)
        # 一个槽内的前段是 FP8 数据，尾段是分组指数，解码时按字节边界拆分。
        current = self.raw.next_read()
        _decode_mxfp8_panel_fp32_packed(
            current[None, 0 : self.payload_bytes],
            current[None, self.payload_bytes : self.input_bytes],
            self.decoded.next_write(),
            weight.fp8_type,
            self.rows,
        )
        mem_copy(
            destination.partition(dim=0, part_id=get_subblock_id()),
            self.decoded.next_read(),
        )
        return self.l1.next_read()


class _MXProjection:
    """Compute QKV with FP32 accumulation and in-kernel BF16 dequantization."""

    def __init__(self):
        # 为权重解码和矩阵乘准备L1、L0缓冲。
        self.panel = _MXWeightPanel()
        self.a = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((128 * INPUT_PROJ_L1_K,)),
            depth=2,
            data_format="nd",
        )
        # 输入和解码后的权重分别进入 L0A、L0B，矩阵乘沿 K 维分段进行。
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
        # 每块输出保留 128×128 个 FP32 累加值，完成归约后再转换为目标类型。
        self.l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((128 * 128,)),
            depth=1,
            data_format="nd",
        )

    @jit
    def tile(self, out, x, weight, row, column):
        # 沿K维依次解码权重并累加当前输出块。
        c = from_tensor(
            self.l0c.next_write(), layout=make_layout((128, 128)), data_format="nz"
        )
        count = x.shape[1] // INPUT_PROJ_L1_K
        self.panel.first(weight, column)
        # 沿 K 维推进，输入分块与解码后的权重分块必须使用同一个索引。
        for k_tile_idx in range(count):
            b = self.panel.next(weight, column, k_tile_idx, count)
            a = from_tensor(
                self.a.next_write(),
                layout=make_layout((128, INPUT_PROJ_L1_K)),
                data_format="nz",
            )
            mem_copy(a, tile_slice(x, (128, INPUT_PROJ_L1_K), (row, k_tile_idx)))
            # 将 L1 中的一个分块拆成多次矩阵乘，部分和一直保留在 L0C。
            for part in range_constexpr(2):
                input_l0a = from_tensor(
                    self.l0a.next_write(),
                    layout=make_layout((128, 128)),
                    data_format="nz",
                )
                weight_l0b = self.l0b.next_write()
                mem_copy(input_l0a, tile_slice(a, (128, 128), (0, part)))
                mem_copy(weight_l0b, tile_slice(b, (128, 128), (0, part)))
                matmul(c, input_l0a, weight_l0b, init=k_tile_idx == 0 and part == 0)
        mem_copy(tile_slice(out, (128, 128), (row, column)), c)

    @jit
    def project(self, out, x, weight):
        # 分派MXFP8投影的行列分块。
        columns = weight.data.shape[0] // 128
        for task in range(
            get_block_idx(), x.shape[0] // 128 * columns, get_block_num()
        ):
            self.tile(out, x, weight, task // columns, task % columns)


class _MXFP8Kernel(VariableLengthMegaKernel):
    @kernel(
        profile=cannbotdsl.ProfileSpec(
            name="mega_recurrent_kda_mxfp8",
            op_type="MegaRecurrentKDA",
            outputs=("out", "replay_u", "replay_k", "replay_decay"),
            inouts=("conv",),
        )
    )
    def device(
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
        mx_scale,
    ):
        # 在设备端划分任务并执行投影、递推和输出阶段。
        wqkv = _MXQKVWeight(wqkv, mx_scale, dtypes.float8_e4m3fn)
        first = dtypes.int64(0)
        for start in range(0, x.shape[0], self.window_rows):
            end = start + self.window_rows
            if end > x.shape[0]:
                end = x.shape[0]
            count = end - start
            rows = (count + PROJ_TILE_M - 1) // PROJ_TILE_M * PROJ_TILE_M

            # 定长请求直接换算窗口内批次，变长请求通过序列偏移确定覆盖范围。
            if const_expr(self.use_fixed_seq_len):
                first = start // uniform_length
                last = (end + uniform_length - 1) // uniform_length
                window_cu = cu
            else:
                while dtypes.int64(cu[first + 1]) <= start:
                    first += 1
                last = first + 1
                while dtypes.int64(cu[last]) < end:
                    last += 1
                window_cu = cu[first : last + 1,]
            window_indices = indices[first:last,]
            window_accepted = accepted[first:last,]

            onchip_rewind(reset_sync_id=True)
            x_tile = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((1, self.hidden_size))
            )
            for row in range(
                get_block_idx() * 2 + get_subblock_id(), rows, get_block_num() * 2
            ):
                src_row = start + row
                # 对齐所需的额外行复制末个有效 token，写回时只保留真实行。
                if src_row >= end:
                    src_row = end - 1
                mem_copy(x_tile, x[src_row : src_row + 1, None])
                mem_copy(padded_x[row : row + 1, None], x_tile)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

            x_window = padded_x[0:rows, None]
            projection = _MXProjection()
            projection.project(raw[0:rows, None], x_window, wqkv)
            # 低秩门控需要两级投影，先等 QKV 阶段释放片上空间，再建立中间缓冲。
            if const_expr(self.low_rank_gate):
                global_sync_all()
                onchip_rewind(reset_sync_id=True)
                gate_projection = LowRankDecayStage(
                    S4ProjectionStage(PROJ_TILE_M), self.heads
                )
                for tile in range(
                    get_block_idx(), rows // PROJ_TILE_M, get_block_num()
                ):
                    gate_projection.project(
                        tile_slice(
                            gate, (PROJ_TILE_M, self.heads * HEAD_DIM), (tile, 0)
                        ),
                        tile_slice(
                            x_window, (PROJ_TILE_M, self.hidden_size), (tile, 0)
                        ),
                        wga,
                        wgb,
                        self.hidden_size // PROJ_TILE_K,
                        get_subblock_id(),
                    )
            else:
                global_sync_all()
                onchip_rewind(reset_sync_id=True)
                gate_projection = SequenceProjectionStage()
                gate_projection.project(gate[0:rows, None], x_window, wz)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

            # beta 的列数取决于本地头数，64 头与较小头数采用不同的投影分块。
            beta_stage = (
                S4ProjectionStage(PROJ_TILE_M, self.beta_width)
                if self.heads == 64
                else S4BetaProjectionStage(PROJ_TILE_M, self.beta_width)
            )
            for tile in range(get_block_idx(), rows // PROJ_TILE_M, get_block_num()):
                beta_stage.project_to_gm(
                    tile_slice(x_window, (PROJ_TILE_M, self.hidden_size), (tile, 0)),
                    wbeta,
                    tile_slice(beta, (PROJ_TILE_M, self.beta_width), (tile, 0)),
                    0,
                    self.hidden_size // PROJ_TILE_K,
                )
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

            # 衰减分支先降维再投影回各头宽度，工作区与 beta 分开存放。
            low_rank = LowRankDecayStage(S4ProjectionStage(PROJ_TILE_M), self.heads)
            for tile in range(get_block_idx(), rows // PROJ_TILE_M, get_block_num()):
                low_rank.project(
                    tile_slice(decay, (PROJ_TILE_M, self.heads * HEAD_DIM), (tile, 0)),
                    tile_slice(x_window, (PROJ_TILE_M, self.hidden_size), (tile, 0)),
                    wa,
                    wb,
                    self.hidden_size // PROJ_TILE_K,
                    get_subblock_id(),
                )
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

            convolution = ConvSequence(
                use_token_window=True,
                use_aiv_subblocks=True,
                use_fixed_seq_len=self.use_fixed_seq_len,
            )
            # 卷积只更新当前请求窗口覆盖的历史，递推继续使用同一组请求索引。
            convolution.convolve(
                convolved,
                raw,
                conv,
                window_indices,
                window_accepted,
                window_cu,
                wc,
                conv_stride,
                start,
                end,
                first,
                uniform_length,
            )
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

            replay_u_pool = ReplayPool(
                replay_u, window_indices, u_stride, self.heads, record_s
            )
            replay_k_pool = ReplayPool(
                replay_k, window_indices, k_stride, self.heads, record_s
            )
            replay_decay_pool = ReplayPool(
                replay_decay, window_indices, decay_stride, self.heads, record_s
            )
            recurrent = SequenceRecurrentStage(
                self.heads,
                use_token_window=True,
                use_aiv_subblocks=True,
                use_fixed_seq_len=self.use_fixed_seq_len,
                use_strict_math=self.heads == 64,
            )
            # 偶数窗口从 carry0 读、向 carry1 写，奇数窗口交换方向，避免覆盖仍在使用的状态。
            if start // self.window_rows % 2 == 0:
                recurrent.replay(
                    gated,
                    convolved,
                    decay,
                    beta,
                    gate,
                    gamma,
                    alog,
                    bias,
                    checkpoint,
                    window_indices,
                    window_cu,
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
                    uniform_length,
                )
            else:
                recurrent.replay(
                    gated,
                    convolved,
                    decay,
                    beta,
                    gate,
                    gamma,
                    alog,
                    bias,
                    checkpoint,
                    window_indices,
                    window_cu,
                    replay_u_pool,
                    replay_k_pool,
                    replay_decay_pool,
                    checkpoint_stride,
                    scale,
                    lower,
                    eps,
                    start,
                    end,
                    carry1,
                    carry0,
                    first,
                    uniform_length,
                )
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

            # 各头门控结果拼接后投影回隐藏维，临时输出保留对齐行。
            output_projection = SequenceProjectionStage()
            output_projection.project(padded_out[0:rows, None], gated[0:rows, None], wo)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

            out_tile = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((1, self.hidden_size))
            )
            # 写回只遍历窗口内真实行，丢弃前面为满足投影分块而补齐的部分。
            for row in range(
                get_block_idx() * 2 + get_subblock_id(), count, get_block_num() * 2
            ):
                mem_copy(out_tile, padded_out[row : row + 1, None])
                mem_copy(out[start + row : start + row + 1, None], out_tile)
            global_sync_all()

    @host
    def run(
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
        mx_scale,
    ):
        # 按核数启动设备内核，保持张量与步长参数的传递顺序。
        self.device[cores](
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
            mx_scale,
        )


class _S16Launch:
    """保留均衡分块与尾窗口的独立编译入口，设备端由 S16 流水实现。"""

    @host
    def _run_balanced_s16(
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
        # 运行S16均衡分块流水。
        self.pipeline[cores](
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

    @host
    def _run_tail_s16(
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
        # 运行包含尾窗口的S16流水。
        self.pipeline[cores](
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
