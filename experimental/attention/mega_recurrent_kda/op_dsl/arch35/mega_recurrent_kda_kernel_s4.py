# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega KDA S4 专用流水，分组投影、延迟门控和递推输出。"""

from __future__ import annotations

import cannbotdsl
from cannbotdsl import MemLoc, PIPE, Tensor, dtypes, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    update_mask,
    vcast,
    vdups,
    vload,
    vstore,
    vstore_pack,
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
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import ceil_div, from_tensor, idx2crd, make_tiler, tile_slice
from typing import NamedTuple

if __package__:
    from .mega_recurrent_kda_common import (
        BATCH_GROUP_SIZE,
        BETA_TILE_WIDTH,
        CONV_KERNEL_SIZE,
        FP32_VECTOR_SIZE,
        H7168,
        HEAD_DIM,
        OUTPUT_PROJ_L0_K,
        OUTPUT_PROJ_L1_K,
        PROJ_TILE_K,
        PROJ_TILE_M,
        PROJ_TILE_N,
        ReplayPool,
        S4,
        S8,
        Schedule,
        TP16_HEADS,
        TP16_QKV_TASK_COUNT,
        TP4_HEADS,
        TP8_HEADS,
        checkpoint_head,
        conv_slot,
        copy_weight_with_policy,
        replay_head,
    )
    from .mega_recurrent_kda_cube_common import (
        BetaProjectionStage,
        BetaZSharedStage,
        DelayedGateProjection,
        FaResident,
        GateDecayProjectionStage,
        LowRankDecayStage,
        N256ProjectionStage,
        N384ProjectionStage,
        OutputProjectionStage,
        Projection384Ops,
        ProjectionStage,
        S4BetaProjectionStage,
        S4LowRankStage,
        S4OutputProjectionStage,
        S4ProjectionStage,
        S4TP16Output,
        TiledOutputProjectionStage,
        _BaseProjection256,
        _BaseProjection384,
        _ResidentN384ProjectionStage,
    )
    from .mega_recurrent_kda_vector_common import (
        ConvRow,
        KDA_STATE_KEY_UNROLL,
        KDA_STATE_UPDATE_UNROLL,
        OutputGateStage,
        RecurrentKDAStage,
        RecurrentStage,
    )
else:
    from mega_recurrent_kda_common import (
        BATCH_GROUP_SIZE,
        BETA_TILE_WIDTH,
        CONV_KERNEL_SIZE,
        FP32_VECTOR_SIZE,
        H7168,
        HEAD_DIM,
        OUTPUT_PROJ_L0_K,
        OUTPUT_PROJ_L1_K,
        PROJ_TILE_K,
        PROJ_TILE_M,
        PROJ_TILE_N,
        ReplayPool,
        S4,
        S8,
        Schedule,
        TP16_HEADS,
        TP16_QKV_TASK_COUNT,
        TP4_HEADS,
        TP8_HEADS,
        checkpoint_head,
        conv_slot,
        copy_weight_with_policy,
        replay_head,
    )
    from mega_recurrent_kda_cube_common import (
        BetaProjectionStage,
        BetaZSharedStage,
        DelayedGateProjection,
        FaResident,
        GateDecayProjectionStage,
        LowRankDecayStage,
        N256ProjectionStage,
        N384ProjectionStage,
        OutputProjectionStage,
        Projection384Ops,
        ProjectionStage,
        S4BetaProjectionStage,
        S4LowRankStage,
        S4OutputProjectionStage,
        S4ProjectionStage,
        S4TP16Output,
        TiledOutputProjectionStage,
        _BaseProjection256,
        _BaseProjection384,
        _ResidentN384ProjectionStage,
    )
    from mega_recurrent_kda_vector_common import (
        ConvRow,
        KDA_STATE_KEY_UNROLL,
        KDA_STATE_UPDATE_UNROLL,
        OutputGateStage,
        RecurrentKDAStage,
        RecurrentStage,
    )


@jit
def _recurrent_item_index(item, batch_size: int, num_heads: int, nb_group_batch: int):
    """在每个完整的 OProj 发布块内，先按 head、再按 batch 排列任务。

    最后一个块使用实际 batch 数，填充任务不会读取或覆盖其他请求的状态。
    发布计数仍采用任务的顺序编号。
    """
    group_tasks = nb_group_batch * num_heads
    group_start = item // group_tasks * nb_group_batch
    group_batch = batch_size - group_start
    if group_batch > nb_group_batch:
        group_batch = nb_group_batch
    offset = item % group_tasks
    batch = group_start + offset % group_batch
    head = offset // group_batch
    return batch * num_heads + head


@jit
def prefetch_recurrent_item(
    recurrent_stage,
    output_gate_stage,
    q_workspace_gm,
    k_workspace_gm,
    v_workspace_gm,
    decay_workspace_gm,
    output_gate_workspace_gm,
    beta_workspace_gm,
    item,
    batch_size: int,
    seq_len: int,
    num_heads: int,
    row_block: int,
    nb_group_batch: int = 1,
):
    """为一个完整的 batch/head 任务发起 token 0 的输入读取。"""
    batch_index, value_head = idx2crd(
        _recurrent_item_index(item, batch_size, num_heads, nb_group_batch),
        [batch_size, num_heads],
    )
    base = batch_index * seq_len
    recurrent_stage.prefetch_inputs(
        tile_slice(k_workspace_gm, (1, HEAD_DIM), (base, value_head)),
        tile_slice(q_workspace_gm, (1, HEAD_DIM), (base, value_head)),
        tile_slice(decay_workspace_gm, (1, HEAD_DIM), (base, value_head)),
        tile_slice(v_workspace_gm, (1, row_block), (base, value_head)),
        tile_slice(beta_workspace_gm, (1, 1), (base, value_head)),
    )
    output_gate_stage.issue_gate(
        tile_slice(output_gate_workspace_gm, (1, row_block), (base, value_head))
    )


@jit
def prefetch_checkpoint_state(
    recurrent_stage,
    initial_state_gm,
    replay_k_gm,
    replay_decay_gm,
    item,
    batch_size: int,
    seq_len: int,
    num_heads: int,
    row_block: int,
    nb_group_batch: int = 1,
):
    """读取一个 batch/head 任务的只读检查点。"""
    batch_index, value_head = idx2crd(
        _recurrent_item_index(item, batch_size, num_heads, nb_group_batch),
        [batch_size, num_heads],
    )
    recurrent_stage.load_state(
        tile_slice(
            checkpoint_head(initial_state_gm, batch_index, value_head),
            (row_block, HEAD_DIM),
            (0, 0),
        )
    )


@jit
def run_recurrent_wave(
    recurrent_stage,
    output_gate_stage,
    q_workspace_gm,
    k_workspace_gm,
    v_workspace_gm,
    decay_workspace_gm,
    output_gate_workspace_gm,
    beta_workspace_gm,
    initial_state_gm,
    replay_u_gm,
    replay_k_gm,
    replay_decay_gm,
    item_start,
    item_end,
    batch_size: int,
    seq_len: int,
    num_heads: int,
    row_block: int,
    scale_value: float,
    lower_bound: float,
    rms_norm_eps: float,
    defer_final_snapshot: bool = False,
    first_inputs_prefetched: bool = False,
    first_state_prefetched: bool = False,
    next_item_stride: int = 0,
    nb_group_batch: int = 1,
    checkpoint_prefetched: bool = False,
):
    """按 NB 顺序执行任务，并对 token 和状态预取沿用同一顺序。"""
    for item in range(item_start, item_end):
        batch_index, value_head = idx2crd(
            _recurrent_item_index(item, batch_size, num_heads, nb_group_batch),
            [batch_size, num_heads],
        )
        base = batch_index * seq_len
        # 尚未预取时在本轮装入输入；已预取的路径直接消费队列，避免重复搬运。
        if not const_expr(first_inputs_prefetched):
            prefetch_recurrent_item(
                recurrent_stage,
                output_gate_stage,
                q_workspace_gm,
                k_workspace_gm,
                v_workspace_gm,
                decay_workspace_gm,
                output_gate_workspace_gm,
                beta_workspace_gm,
                item,
                batch_size,
                seq_len,
                num_heads,
                row_block,
                nb_group_batch=nb_group_batch,
            )
        if const_expr(checkpoint_prefetched):
            recurrent_stage.state = recurrent_stage.state_ring.next_read()
        elif not const_expr(first_state_prefetched):
            recurrent_stage.load_state(
                tile_slice(
                    checkpoint_head(initial_state_gm, batch_index, value_head),
                    (row_block, HEAD_DIM),
                    (0, 0),
                )
            )
        for token in range(seq_len):
            recurrent_stage.normalize_qk(scale_value)
            recurrent_stage.publish_replay_k(
                tile_slice(
                    replay_head(replay_k_gm, batch_index, value_head),
                    (1, HEAD_DIM),
                    (token, 0),
                )
            )
            recurrent_stage.activate_g_beta(lower_bound, value_head)
            recurrent_stage.publish_replay_decay(
                tile_slice(
                    replay_head(replay_decay_gm, batch_index, value_head),
                    (1, HEAD_DIM),
                    (token, 0),
                )
            )
            # 当前行计算期间提前读取下一行，同一序列的最后一行不再向后取数。
            if token + 1 < seq_len:
                next_row = base + token + 1
                recurrent_stage.prefetch_inputs(
                    tile_slice(k_workspace_gm, (1, HEAD_DIM), (next_row, value_head)),
                    tile_slice(q_workspace_gm, (1, HEAD_DIM), (next_row, value_head)),
                    tile_slice(
                        decay_workspace_gm, (1, HEAD_DIM), (next_row, value_head)
                    ),
                    tile_slice(v_workspace_gm, (1, row_block), (next_row, value_head)),
                    tile_slice(beta_workspace_gm, (1, 1), (next_row, value_head)),
                )
                output_gate_stage.issue_gate(
                    tile_slice(
                        output_gate_workspace_gm, (1, row_block), (next_row, value_head)
                    )
                )
            if const_expr(checkpoint_prefetched):
                # 倒数第二个 token 开始准备下一任务的检查点，先检查任务号是否越界。
                if token == seq_len - 2 and next_item_stride > 0:
                    next_item = item + next_item_stride
                    if next_item < batch_size * num_heads:
                        next_batch, next_head = idx2crd(
                            _recurrent_item_index(
                                next_item, batch_size, num_heads, nb_group_batch
                            ),
                            [batch_size, num_heads],
                        )
                        next_state = recurrent_stage.state_ring.next_write()
                        mem_copy(
                            next_state,
                            tile_slice(
                                checkpoint_head(
                                    initial_state_gm, next_batch, next_head
                                ),
                                (row_block, HEAD_DIM),
                                (0, 0),
                            ),
                            options=copy_options(
                                l2_cache_ctl=recurrent_stage.load_policy
                            ),
                        )
            recurrent_stage.compute_delta()
            # 将本次递推产生的记录写回对应槽，供后续提交状态时按 token 重放。
            recurrent_stage.publish_replay_u(
                tile_slice(
                    replay_head(replay_u_gm, batch_index, value_head),
                    (1, row_block),
                    (token, 0),
                )
            )
            recurrent_stage.update_state()
            output_gate_stage.apply_and_store(
                tile_slice(q_workspace_gm, (1, row_block), (base + token, value_head)),
                rms_norm_eps,
                recurrent_stage.out,
            )
            # 到达序列末尾时才跨任务预取，避免把下一批的输入混入当前序列。
            if next_item_stride > 0:
                if token + 1 == seq_len:
                    next_item = item + next_item_stride
                    if next_item < batch_size * num_heads:
                        prefetch_recurrent_item(
                            recurrent_stage,
                            output_gate_stage,
                            q_workspace_gm,
                            k_workspace_gm,
                            v_workspace_gm,
                            decay_workspace_gm,
                            output_gate_workspace_gm,
                            beta_workspace_gm,
                            next_item,
                            batch_size,
                            seq_len,
                            num_heads,
                            row_block,
                            nb_group_batch=nb_group_batch,
                        )
                        if not const_expr(checkpoint_prefetched):
                            prefetch_checkpoint_state(
                                recurrent_stage,
                                initial_state_gm,
                                replay_k_gm,
                                replay_decay_gm,
                                next_item,
                                batch_size,
                                seq_len,
                                num_heads,
                                row_block,
                                nb_group_batch=nb_group_batch,
                            )


def publish_vector_grid_to_cube(vector_flag: int, cube_flag: int, ack_flag: int):
    """复用 AIV 标志前先确认槽位接收完成，然后并行执行投影。"""
    vec_sync_block_arrive(PIPE.MTE3, vector_flag, mode=2)
    cube_sync_block_wait(PIPE.S, vector_flag, mode=2)
    cube_sync_block_arrive(PIPE.MTE3, ack_flag, mode=2)
    vec_sync_block_wait(PIPE.S, ack_flag, mode=2)
    cube_sync_block_arrive(PIPE.FIXPIPE, cube_flag, mode=0)
    cube_sync_block_wait(PIPE.S, cube_flag, mode=0)


class RawRecurrentContext(NamedTuple):
    q: Tensor
    k: Tensor
    v: Tensor
    decay: Tensor
    beta: Tensor
    initial: Tensor
    replay_u: ReplayPool
    replay_k: ReplayPool
    replay_decay: ReplayPool
    scale: float
    lower: float


class TP4RecurrentOutputOps:
    @jit
    def _configure_recurrent(self, _recurrent_stage):
        """静态调度使用计算阶段构造函数中设置的策略。"""
        return

    @jit
    def recurrent_output(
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
    ):
        # 组织当前分片的递推、门控和输出投影。
        total = replay_decay.indices.shape[0] * self.num_heads
        slots = ceil_div(total, 64)
        recurrent = RecurrentStage(
            128, self.num_heads, self.config, state_buffer_depth=1
        )
        self._configure_recurrent(recurrent)
        output_gate = OutputGateStage()
        resident = False
        kc = self.config.output_kc or (384 if self.publish_rows <= 64 else 256)
        if self.publish_rows == 256 and resident:
            kc = 128
        output = OutputProjectionStage(
            256,
            self.publish_rows,
            kc=kc,
            tiles_per_core=1,
            resident_weight=resident,
            row_capacity=self.publish_rows,
            num_heads=self.num_heads,
            allow_tail=self.config.ragged_output,
        )
        output.prefetch_weight(wo)
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        if first < total:
            # 在进入按槽推进的循环前装入首个有效任务，后续预取由递推过程接续。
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
                replay_decay.indices.shape[0],
                8,
                self.num_heads,
                128,
                nb_group_batch=self.publish_rows // 8,
            )
            prefetch_checkpoint_state(
                recurrent,
                initial,
                replay_k,
                replay_decay,
                first,
                replay_decay.indices.shape[0],
                8,
                self.num_heads,
                128,
                nb_group_batch=self.publish_rows // 8,
            )
        for slot in range(slots):
            item = slot * 64 + first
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
                    replay_decay.indices.shape[0],
                    8,
                    self.num_heads,
                    128,
                    scale,
                    lower,
                    eps,
                    defer_final_snapshot=True,
                    first_inputs_prefetched=True,
                    first_state_prefetched=True,
                    next_item_stride=64,
                    nb_group_batch=self.publish_rows // 8,
                    checkpoint_prefetched=False,
                )
            # 本轮前后的任务计数决定新增了几个完整输出块，未凑齐的部分留到下一轮。
            before = slot * 64
            after = (slot + 1) * 64 if (slot + 1) * 64 < total else total
            jobs = self.publish_rows // 8 * self.num_heads
            ready_before = before // jobs
            ready_after = after // jobs
            if const_expr(self.config.ragged_output):
                if after == total:
                    ready_after = ceil_div(after, jobs)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for chunk in range(ready_before, ready_after):
                output.project(out, q, wo, self.num_heads, chunk)
            onchip_rewind(reset_sync_id=True)


class TP8RecurrentOutputOps:
    @jit
    def _configure_recurrent(self, _recurrent_stage):
        """静态调度使用计算阶段构造函数中设置的策略。"""
        return

    @jit
    def recurrent_output(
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
    ):
        # 组织当前分片的递推、门控和输出投影。
        total = replay_decay.indices.shape[0] * self.num_heads
        slots = ceil_div(total, 64)
        recurrent = RecurrentStage(
            128, self.num_heads, self.config, state_buffer_depth=2
        )
        self._configure_recurrent(recurrent)
        output_gate = OutputGateStage()
        resident = False
        kc = self.config.output_kc or (384 if self.publish_rows <= 64 else 256)
        if self.publish_rows == 256 and resident:
            kc = 128
        output = OutputProjectionStage(
            256,
            self.publish_rows,
            kc=kc,
            tiles_per_core=1,
            resident_weight=resident,
            row_capacity=self.publish_rows,
            num_heads=self.num_heads,
            allow_tail=self.config.ragged_output,
        )
        output.prefetch_weight(wo)
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        if first < total:
            # 预取当前子核的首个头任务，避免从其他子核已经领取的位置开始。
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
                replay_decay.indices.shape[0],
                8,
                self.num_heads,
                128,
                nb_group_batch=self.publish_rows // 8,
            )
            prefetch_checkpoint_state(
                recurrent,
                initial,
                replay_k,
                replay_decay,
                first,
                replay_decay.indices.shape[0],
                8,
                self.num_heads,
                128,
                nb_group_batch=self.publish_rows // 8,
            )
        for slot in range(slots):
            item = slot * 64 + first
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
                    replay_decay.indices.shape[0],
                    8,
                    self.num_heads,
                    128,
                    scale,
                    lower,
                    eps,
                    defer_final_snapshot=True,
                    first_inputs_prefetched=True,
                    first_state_prefetched=True,
                    next_item_stride=64,
                    nb_group_batch=self.publish_rows // 8,
                    checkpoint_prefetched=True,
                )
            # 按本轮起止任务号推导新增的输出区间，最后一轮还要覆盖不完整的块。
            before = slot * 64
            after = (slot + 1) * 64 if (slot + 1) * 64 < total else total
            jobs = self.publish_rows // 8 * self.num_heads
            ready_before = before // jobs
            ready_after = after // jobs
            if const_expr(self.config.ragged_output):
                if after == total:
                    ready_after = ceil_div(after, jobs)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for chunk in range(ready_before, ready_after):
                output.project(out, q, wo, self.num_heads, chunk)
            onchip_rewind(reset_sync_id=True)


def publish_batch_group_vector_grid_to_cube(vector_flag: int, cube_flag: int):
    """将按序完成的 AIV MTE3 写入发布给全部 AIC，无需反向广播。"""
    vec_sync_block_arrive(PIPE.MTE3, vector_flag, mode=2)
    cube_sync_block_wait(PIPE.S, vector_flag, mode=2)
    cube_sync_block_arrive(PIPE.FIXPIPE, cube_flag, mode=0)
    cube_sync_block_wait(PIPE.S, cube_flag, mode=0)


class GridRecurrentOutputOps:
    @jit
    def _run_recurrent_output_stream(
        self,
        out_gm: Tensor,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor,
        fa_workspace_gm: Tensor,
        norm_exchange_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        output_norm_weight_gm: Tensor,
        o_proj_weight_gm: Tensor,
        a_log_gm: Tensor,
        dt_bias_gm: Tensor,
        initial_state_gm: Tensor,
        replay_u_gm: ReplayPool,
        replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        scale_value: float,
        lower_bound: float,
        rms_norm_eps: float,
    ):
        # 按网格分工处理递推与输出阶段任务流。
        batch_size = replay_decay_gm.indices.shape[0]
        total = batch_size * TP16_HEADS
        slot_capacity = 2 * get_block_num()
        slot_count = ceil_div(total, slot_capacity)
        chunk_rows = 8 * self.seq_len
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        recurrent_stage = RecurrentKDAStage(
            HEAD_DIM,
            self.num_heads,
            state_key_unroll=KDA_STATE_KEY_UNROLL,
            state_update_unroll=KDA_STATE_UPDATE_UNROLL,
        )
        output_gate_stage = OutputGateStage()
        # 不同核数对应不同的任务分组，递推和输出阶段必须使用同一套分组边界。
        if const_expr(self.block_num == 8):
            output_projection_stage = TiledOutputProjectionStage(
                self.output_tile_width,
                chunk_rows,
                kc=384,
                tiles_per_core=self.output_tiles_per_core,
                row_capacity=64,
                resident_input=True,
                resident_weight=False,
                tile_stride=1,
                l0c_depth=2,
            )
        elif const_expr(self.block_num == 16 or self.block_num == 24):
            output_projection_stage = TiledOutputProjectionStage(
                self.output_tile_width,
                chunk_rows,
                kc=384,
                tiles_per_core=self.output_tiles_per_core,
                row_capacity=64,
                resident_input=False,
                resident_weight=False,
                tile_stride=self.block_num,
                l0c_depth=2,
            )
        else:
            output_projection_stage = TiledOutputProjectionStage(
                self.output_tile_width,
                chunk_rows,
                kc=384,
                tiles_per_core=self.output_tiles_per_core,
                row_capacity=64,
                resident_input=False,
                resident_weight=True,
                tile_stride=1,
                l0c_depth=1,
            )
        output_projection_stage.prefetch_weight(o_proj_weight_gm)
        recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
        output_gate_stage.load_gamma(output_norm_weight_gm)
        first_item = block_idx * 2 + subblock_idx
        # 先为有效核预取首项，避免在每轮开头等待输入。
        if first_item < total:
            prefetch_recurrent_item(
                recurrent_stage,
                output_gate_stage,
                q_workspace_gm,
                k_workspace_gm,
                v_workspace_gm,
                decay_workspace_gm,
                output_gate_workspace_gm,
                beta_workspace_gm,
                first_item,
                batch_size,
                self.seq_len,
                TP16_HEADS,
                HEAD_DIM,
                nb_group_batch=chunk_rows // self.seq_len,
            )
            prefetch_checkpoint_state(
                recurrent_stage,
                initial_state_gm,
                replay_k_gm,
                replay_decay_gm,
                first_item,
                batch_size,
                self.seq_len,
                TP16_HEADS,
                HEAD_DIM,
                nb_group_batch=chunk_rows // self.seq_len,
            )
        for slot in range(slot_count):
            item = slot * slot_capacity + block_idx * 2 + subblock_idx
            if item < total:
                run_recurrent_wave(
                    recurrent_stage,
                    output_gate_stage,
                    q_workspace_gm,
                    k_workspace_gm,
                    v_workspace_gm,
                    decay_workspace_gm,
                    output_gate_workspace_gm,
                    beta_workspace_gm,
                    initial_state_gm,
                    replay_u_gm,
                    replay_k_gm,
                    replay_decay_gm,
                    item,
                    item + 1,
                    batch_size,
                    self.seq_len,
                    TP16_HEADS,
                    HEAD_DIM,
                    scale_value,
                    lower_bound,
                    rms_norm_eps,
                    defer_final_snapshot=True,
                    first_inputs_prefetched=True,
                    first_state_prefetched=True,
                    next_item_stride=2 * self.block_num,
                    nb_group_batch=chunk_rows // self.seq_len,
                )
            completed_before = (
                slot * slot_capacity if slot * slot_capacity < total else total
            )
            completed_after = (
                (slot + 1) * slot_capacity
                if (slot + 1) * slot_capacity < total
                else total
            )
            ready_before = completed_before // 48
            ready_after = completed_after // 48
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            # 只投影本轮新增的就绪块，已在前一轮消费的块不再重复处理。
            for chunk in range(ready_before, ready_after):
                output_projection_stage.project(
                    out_gm,
                    q_workspace_gm,
                    o_proj_weight_gm,
                    k_tiles=TP16_HEADS,
                    row_tile=chunk,
                )
            onchip_rewind(reset_sync_id=True)


# 卷积搬运同步与 32 AIC 投影。
CONV_RAW_V_TO_MTE3_EVENT = 2
CORE_NUM = 32


class _N384PrefetchOps:
    """按三个头的宽度预取卷积状态和权重。"""

    @jit
    def _prefetch_n384_panel(
        self,
        conv_stage: ConvRow,
        selected_history,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        n_macro,
        batch_base,
        batches_per_subblock,
        panel,
    ):
        """投影进行时，预取一个数据面板对应的 Conv 元数据。"""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(
                tile_slice(
                    conv_stage.conv_weights_ub, (CONV_KERNEL_SIZE, HEAD_DIM), (panel, 0)
                ),
                tile_slice(
                    conv_weight_gm[projection, value_head, None, None],
                    (CONV_KERNEL_SIZE, HEAD_DIM),
                    (0, 0),
                ),
            )
            # 每个请求的状态槽和接受长度可以不同，历史起点需逐请求计算。
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index >= 0:
                    state_view = conv_slot(conv_state_gm, cache_index)
                    mem_copy(
                        tile_slice(
                            selected_history,
                            (CONV_KERNEL_SIZE - 1, HEAD_DIM),
                            (local_batch, 0),
                        ),
                        tile_slice(
                            state_view[
                                history_offset : history_offset + CONV_KERNEL_SIZE - 1,
                                None,
                            ],
                            (CONV_KERNEL_SIZE - 1, HEAD_DIM),
                            (0, logical_n),
                        ),
                    )


class _QKVTaskOps:
    """共享单头投影、卷积与历史写回，历史容量在编译时确定。"""

    @jit
    def _run_qkvg_task(
        self,
        projection_stage: ProjectionStage,
        conv_stage: ConvRow,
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
        fixed_history=False,
    ):
        """执行一个完整的 QKV+Conv 任务或门控投影任务。"""
        # Q、K、V 投影还要进入卷积，输出门控投影则直接交给递推与输出阶段。
        if projection_kind == 0:
            projection_stage.matmul_hidden(
                hidden_gm, qkv_weight_gm, projection_head, k_tiles
            )
            batches_per_subblock = batch_count // 2
            # S4 按 16 个请求预留物理容量，网格路径按子核实际处理的请求数分配。
            if const_expr(fixed_history):
                selected_history = Buffer(
                    MemLoc.UB,
                    dtypes.bfloat16,
                    make_layout((16 * (CONV_KERNEL_SIZE - 1) * HEAD_DIM,)),
                ).view(batches_per_subblock * (CONV_KERNEL_SIZE - 1), HEAD_DIM)
            else:
                selected_history = Buffer(
                    MemLoc.UB,
                    dtypes.bfloat16,
                    make_layout(
                        (batches_per_subblock * (CONV_KERNEL_SIZE - 1), HEAD_DIM)
                    ),
                )
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    projection = candidate_head // self.num_heads
                    value_head = candidate_head - projection * self.num_heads
                    conv_stage.load_weight(
                        tile_slice(
                            conv_weight_gm[projection, value_head, None, None],
                            (CONV_KERNEL_SIZE, HEAD_DIM),
                            (0, 0),
                        )
                    )
                    # 同一子核处理多条请求，先把块内批次号换算为状态索引表中的位置。
                    for local_batch in range(batches_per_subblock):
                        batch_index = (
                            batch_start
                            + subblock_idx * batches_per_subblock
                            + local_batch
                        )
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                        history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                        # 槽号有效时读取卷积所需的前三行，读取起点由已接受的 token 数决定。
                        if cache_index >= 0:
                            state_view = conv_slot(conv_state_gm, cache_index)
                            for history_row in range(CONV_KERNEL_SIZE - 1):
                                mem_copy(
                                    tile_slice(
                                        selected_history,
                                        (1, HEAD_DIM),
                                        (
                                            local_batch * (CONV_KERNEL_SIZE - 1)
                                            + history_row,
                                            0,
                                        ),
                                    ),
                                    tile_slice(
                                        state_view,
                                        (1, HEAD_DIM),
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
                        # 无有效状态槽的请求走清零分支，避免沿用上一个请求的历史。
                        if cache_index < 0:
                            conv_stage.zero_sequence(local_batch)
                        else:
                            history_view = tile_slice(
                                selected_history,
                                (CONV_KERNEL_SIZE - 1, HEAD_DIM),
                                (local_batch, 0),
                            )
                            conv_stage.install_history(history_view)
                            state_view = conv_slot(conv_state_gm, cache_index)
                            for cache_row in range(2):
                                mem_copy(
                                    tile_slice(
                                        state_view,
                                        (1, HEAD_DIM),
                                        (cache_row, candidate_head),
                                    ),
                                    tile_slice(
                                        history_view, (1, HEAD_DIM), (cache_row + 1, 0)
                                    ),
                                )
                            conv_stage.convolve_sequence(
                                local_batch,
                                projection_stage.projection_fp32,
                                tile_slice(
                                    conv_stage.conv_weights_ub,
                                    (CONV_KERNEL_SIZE, HEAD_DIM),
                                    (0, 0),
                                ),
                            )
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    # 卷积后更新状态池，原始投影和激活后的输出用途不同，不能相互替换。
                    for local_batch in range(batches_per_subblock):
                        batch_index = (
                            batch_start
                            + subblock_idx * batches_per_subblock
                            + local_batch
                        )
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index >= 0:
                            state_view = conv_slot(conv_state_gm, cache_index)
                            for cache_token in range(self.seq_len):
                                mem_copy(
                                    tile_slice(
                                        state_view,
                                        (1, HEAD_DIM),
                                        (cache_token + 2, candidate_head),
                                    ),
                                    tile_slice(
                                        conv_stage.conv_input_ub,
                                        (1, HEAD_DIM),
                                        (local_batch * self.seq_len + cache_token, 0),
                                    ),
                                )
            vec_sync_all()
            # 将展平的投影头号还原到 Q、K、V 三个区间，写入对应工作区。
            if projection_head < self.num_heads:
                projection_stage.publish_source(
                    tile_slice(
                        q_workspace_gm,
                        (projection_stage.row_capacity, HEAD_DIM),
                        (0, projection_head),
                    ),
                    conv_stage.conv_output_ub,
                    subblock_idx,
                )
            elif projection_head < 2 * self.num_heads:
                projection_stage.publish_source(
                    tile_slice(
                        k_workspace_gm,
                        (projection_stage.row_capacity, HEAD_DIM),
                        (0, projection_head - self.num_heads),
                    ),
                    conv_stage.conv_output_ub,
                    subblock_idx,
                )
            else:
                projection_stage.publish_source(
                    tile_slice(
                        v_workspace_gm,
                        (projection_stage.row_capacity, HEAD_DIM),
                        (0, projection_head - 2 * self.num_heads),
                    ),
                    conv_stage.conv_output_ub,
                    subblock_idx,
                )
        else:
            projection_stage.project(
                hidden_gm, output_gate_weight_gm, projection_head, k_tiles
            )
            projection_stage.publish(
                tile_slice(
                    output_gate_workspace_gm,
                    (projection_stage.row_capacity, HEAD_DIM),
                    (0, projection_head),
                ),
                subblock_idx,
            )
        vec_sync_all()


class _GridProjectionPipelineOps(_QKVTaskOps, _N384PrefetchOps):
    """TP4 和 TP16 共用的 QKV、门控与卷积任务。"""

    @jit
    def _consume_n384_panel(
        self,
        projection_stage: _ResidentN384ProjectionStage,
        conv_stage: ConvRow,
        selected_history,
        weight_ub,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        m_group,
        n_macro,
        batch_base,
        batches_per_subblock,
        subblock_idx,
        panel,
    ):
        """处理一个驻留的 N128 累加器，同时让 Cube 保留另外两个。"""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            # 同一列块内的请求可能使用不同的状态槽，逐请求确定历史位置。
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                if cache_index < 0:
                    conv_stage.zero_sequence(local_batch)
                else:
                    history_view = tile_slice(
                        selected_history,
                        (CONV_KERNEL_SIZE - 1, HEAD_DIM),
                        (local_batch, 0),
                    )
                    conv_stage.install_history(history_view)
                    state_view = conv_slot(conv_state_gm, cache_index)
                    mem_copy(
                        tile_slice(
                            state_view[0:2, None], (2, HEAD_DIM), (0, logical_n)
                        ),
                        tile_slice(history_view[1:3, None], (2, HEAD_DIM), (0, 0)),
                    )
                    conv_stage.convolve_sequence(
                        local_batch, projection_stage.projection_fp32, weight_ub
                    )
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    mem_copy(
                        tile_slice(
                            state_view[2 : 2 + self.seq_len, None],
                            (self.seq_len, HEAD_DIM),
                            (0, logical_n),
                        ),
                        tile_slice(
                            conv_stage.conv_input_ub,
                            (self.seq_len, HEAD_DIM),
                            (local_batch, 0),
                        ),
                    )
            # 等向量计算完成再按投影类型发布，避免工作区读到旧结果。
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(
                    q_workspace_gm,
                    m_group,
                    value_head,
                    subblock_idx,
                    conv_stage.conv_output_ub,
                )
            elif projection == 1:
                projection_stage.publish(
                    k_workspace_gm,
                    m_group,
                    value_head,
                    subblock_idx,
                    conv_stage.conv_output_ub,
                )
            else:
                projection_stage.publish(
                    v_workspace_gm,
                    m_group,
                    value_head,
                    subblock_idx,
                    conv_stage.conv_output_ub,
                )
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(
                output_gate_workspace_gm,
                m_group,
                gate_head,
                subblock_idx,
                projection_stage.projection_bf16,
            )
        vec_sync_all()

    @jit
    def _consume_n384_triplet(
        self,
        projection_stage: _ResidentN384ProjectionStage,
        conv_stage: ConvRow,
        selected_history,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        m_group,
        n_macro,
        batch_base,
        batches_per_subblock,
        subblock_idx,
    ):
        # 依次消费N384投影的三个头宽分块。
        history0 = tile_slice(
            selected_history,
            (batches_per_subblock * (CONV_KERNEL_SIZE - 1), HEAD_DIM),
            (0, 0),
        )
        history1 = tile_slice(
            selected_history,
            (batches_per_subblock * (CONV_KERNEL_SIZE - 1), HEAD_DIM),
            (1, 0),
        )
        history2 = tile_slice(
            selected_history,
            (batches_per_subblock * (CONV_KERNEL_SIZE - 1), HEAD_DIM),
            (2, 0),
        )
        weight0 = tile_slice(
            conv_stage.conv_weights_ub, (CONV_KERNEL_SIZE, HEAD_DIM), (0, 0)
        )
        weight1 = tile_slice(
            conv_stage.conv_weights_ub, (CONV_KERNEL_SIZE, HEAD_DIM), (1, 0)
        )
        weight2 = tile_slice(
            conv_stage.conv_weights_ub, (CONV_KERNEL_SIZE, HEAD_DIM), (2, 0)
        )
        self._prefetch_n384_panel(
            conv_stage,
            history0,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            0,
        )
        # 第一个头的历史已发起搬运，接着准备第二和第三个头，各自使用独立的历史槽。
        self._prefetch_n384_panel(
            conv_stage,
            history1,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            1,
        )
        self._prefetch_n384_panel(
            conv_stage,
            history2,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            2,
        )
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history0,
            weight0,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            0,
        )
        projection_stage.acquire_result1()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history1,
            weight1,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            1,
        )
        projection_stage.acquire_result2()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history2,
            weight2,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            2,
        )


class TP4GridProjectionPipelineOps(_GridProjectionPipelineOps):
    """TP4 使用公共网格任务，具体核分配由调度层决定。"""


class _N256PrefetchOps:
    """按两个头的宽度预取卷积状态和权重。"""

    @jit
    def _prefetch_n256_panel(
        self,
        conv_stage: ConvRow,
        selected_history,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        n_macro,
        batch_base,
        batches_per_subblock,
        panel,
    ):
        """投影进行时，预取一个数据面板对应的 Conv 元数据。"""
        logical_n = n_macro * 2 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(
                tile_slice(
                    conv_stage.conv_weights_ub, (CONV_KERNEL_SIZE, HEAD_DIM), (panel, 0)
                ),
                tile_slice(
                    conv_weight_gm[projection, value_head, None, None],
                    (CONV_KERNEL_SIZE, HEAD_DIM),
                    (0, 0),
                ),
            )
            for local_batch in range(batches_per_subblock):
                # 先将子核内序号还原为批次号，再通过状态索引表访问卷积槽。
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                    history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                    if cache_index >= 0:
                        state_view = conv_slot(conv_state_gm, cache_index)
                        mem_copy(
                            tile_slice(
                                selected_history,
                                (CONV_KERNEL_SIZE - 1, HEAD_DIM),
                                (local_batch, 0),
                            ),
                            tile_slice(
                                state_view[
                                    history_offset : history_offset
                                    + CONV_KERNEL_SIZE
                                    - 1,
                                    None,
                                ],
                                (CONV_KERNEL_SIZE - 1, HEAD_DIM),
                                (0, logical_n),
                            ),
                        )


class _ProjectionPanelConsumer:
    """按头消费投影结果，保留各调度类独立的历史预取逻辑。"""

    @jit
    def _consume_n384_panel(
        self,
        projection_stage: Projection384Ops,
        conv_stage: ConvRow,
        selected_history,
        weight_ub,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        m_group,
        n_macro,
        batch_base,
        batches_per_subblock,
        subblock_idx,
        panel,
    ):
        """处理一个驻留的 N128 累加器，同时让 Cube 保留另外两个。"""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    # 无有效槽时清零本请求，有效槽则恢复历史并衔接当前投影。
                    if cache_index < 0:
                        conv_stage.zero_sequence(local_batch)
                    else:
                        history_view = tile_slice(
                            selected_history,
                            (CONV_KERNEL_SIZE - 1, HEAD_DIM),
                            (local_batch, 0),
                        )
                        conv_stage.install_history(history_view)
                        state_view = conv_slot(conv_state_gm, cache_index)
                        mem_copy(
                            tile_slice(
                                state_view[0:2, None], (2, HEAD_DIM), (0, logical_n)
                            ),
                            tile_slice(history_view[1:3, None], (2, HEAD_DIM), (0, 0)),
                        )
                        conv_stage.convolve_sequence(
                            local_batch, projection_stage.projection_fp32, weight_ub
                        )
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        mem_copy(
                            tile_slice(
                                state_view[2 : 2 + self.seq_len, None],
                                (self.seq_len, HEAD_DIM),
                                (0, logical_n),
                            ),
                            tile_slice(
                                conv_stage.conv_input_ub,
                                (self.seq_len, HEAD_DIM),
                                (local_batch, 0),
                            ),
                        )
            vec_sync_all()
            # 依据投影分支选择写回目标，门控分支跳过卷积。
            if projection == 0:
                projection_stage.publish(
                    q_workspace_gm,
                    m_group,
                    value_head,
                    subblock_idx,
                    conv_stage.conv_output_ub,
                )
            elif projection == 1:
                projection_stage.publish(
                    k_workspace_gm,
                    m_group,
                    value_head,
                    subblock_idx,
                    conv_stage.conv_output_ub,
                )
            else:
                projection_stage.publish(
                    v_workspace_gm,
                    m_group,
                    value_head,
                    subblock_idx,
                    conv_stage.conv_output_ub,
                )
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(
                output_gate_workspace_gm,
                m_group,
                gate_head,
                subblock_idx,
                projection_stage.projection_bf16,
            )
        vec_sync_all()


class TPProjectionPipelineOps(_ProjectionPanelConsumer, _N256PrefetchOps):
    @jit
    def project_main(
        self,
        q,
        k,
        v,
        gate,
        x,
        wqkv,
        wz,
        conv,
        state_indices,
        conv_accepted,
        conv_weight,
    ):
        # 分配主投影任务并衔接卷积和门控分支。
        groups = (
            ceil_div(x.shape[0], self.main_rows)
            if const_expr(self.config.ragged_main)
            else x.shape[0] // self.main_rows
        )
        subblock = get_subblock_id()
        if const_expr(self.config.main_width == 256):
            task_count = groups * (2 * self.num_heads)
            batches = self.main_rows // 16
            # 任务号同时编码列组与行组，两个子核再平分行组内的请求。
            for task in range(get_block_idx(), task_count, 32):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _BaseProjection256(self.main_rows, self.config.ragged_main)
                projection.weight_l2_cache_ctl = self.config.main_weight_l2_cache_ctl
                convolution = ConvRow(8, self.main_rows // 2, self.main_rows // 2)
                history = Buffer(
                    MemLoc.UB, dtypes.bfloat16, make_layout((2 * batches * 3, 128))
                )
                batch_base = group * (self.main_rows // 8) + subblock * batches
                # 每个 N256 任务覆盖两个头，越过 QKV 的列范围后改用门控权重。
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(
                        x, wz, group, macro - 3 * self.num_heads // 2
                    )
                # 两个头宽分块各取三行历史，与后续权重分块顺序一致。
                first_history_ub = tile_slice(history, (batches * 3, HEAD_DIM), (0, 0))
                second_history_ub = tile_slice(history, (batches * 3, HEAD_DIM), (1, 0))
                self._prefetch_n256_panel(
                    convolution,
                    first_history_ub,
                    conv,
                    state_indices,
                    conv_accepted,
                    conv_weight,
                    macro,
                    batch_base,
                    batches,
                    0,
                )
                self._prefetch_n256_panel(
                    convolution,
                    second_history_ub,
                    conv,
                    state_indices,
                    conv_accepted,
                    conv_weight,
                    macro,
                    batch_base,
                    batches,
                    1,
                )
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(
                    projection,
                    convolution,
                    first_history_ub,
                    tile_slice(
                        convolution.conv_weights_ub,
                        (CONV_KERNEL_SIZE, HEAD_DIM),
                        (0, 0),
                    ),
                    q,
                    k,
                    v,
                    gate,
                    conv,
                    state_indices,
                    group,
                    0,
                    batch_base,
                    batches,
                    subblock,
                    macro * 2,
                )
                # 两份历史就绪后依次消费相邻的两个投影结果，各自匹配对应的卷积权重。
                projection.acquire_result1()
                self._consume_n384_panel(
                    projection,
                    convolution,
                    second_history_ub,
                    tile_slice(
                        convolution.conv_weights_ub,
                        (CONV_KERNEL_SIZE, HEAD_DIM),
                        (1, 0),
                    ),
                    q,
                    k,
                    v,
                    gate,
                    conv,
                    state_indices,
                    group,
                    0,
                    batch_base,
                    batches,
                    subblock,
                    macro * 2 + 1,
                )
        elif const_expr(self.config.main_width == 384):
            task_count = groups * (4 * self.num_heads // 3)
            # N384 一次覆盖三个头，按列组读取权重，行组决定当前输入起点。
            for task in range(get_block_idx(), task_count, CORE_NUM):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _BaseProjection384(
                    self.main_rows, 0, self.config.main_weight_l2_cache_ctl
                )
                convolution = ConvRow(8, self.main_rows // 2, self.main_rows // 2)
                batches = self.main_rows // 16
                history = Buffer(
                    MemLoc.UB, dtypes.bfloat16, make_layout((3 * batches * 3, HEAD_DIM))
                )
                if macro < self.num_heads:
                    projection.matmul_hidden3(
                        x, wqkv, group, macro, x.shape[1] // PROJ_TILE_K
                    )
                else:
                    projection.matmul_hidden3(
                        x, wz, group, macro - self.num_heads, x.shape[1] // PROJ_TILE_K
                    )
                self._consume_n384_triplet(
                    projection,
                    convolution,
                    history,
                    q,
                    k,
                    v,
                    gate,
                    conv,
                    state_indices,
                    conv_accepted,
                    conv_weight,
                    group,
                    macro,
                    group * (self.main_rows // 8) + subblock * batches,
                    batches,
                    subblock,
                )
        else:
            # 单头宽路径逐列分配任务，不需要把多个投影结果拆开消费。
            for task in range(get_block_idx(), groups * 4 * self.num_heads, CORE_NUM):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage(
                    self.main_rows,
                    0,
                    self.config.main_weight_l2_cache_ctl,
                    row_capacity=self.main_rows,
                )
                convolution = ConvRow(8, self.main_rows // 2, self.main_rows // 2)
                self._run_qkvg_task(
                    projection,
                    convolution,
                    tile_slice(x, (self.main_rows, x.shape[1]), (group, 0)),
                    tile_slice(
                        q, (self.main_rows, self.num_heads * HEAD_DIM), (group, 0)
                    ),
                    tile_slice(
                        k, (self.main_rows, self.num_heads * HEAD_DIM), (group, 0)
                    ),
                    tile_slice(
                        v, (self.main_rows, self.num_heads * HEAD_DIM), (group, 0)
                    ),
                    tile_slice(
                        gate, (self.main_rows, self.num_heads * HEAD_DIM), (group, 0)
                    ),
                    wqkv,
                    wz,
                    conv,
                    state_indices,
                    conv_accepted,
                    conv_weight,
                    0 if head < 3 * self.num_heads else 1,
                    head if head < 3 * self.num_heads else head - 3 * self.num_heads,
                    group * (self.main_rows // 8),
                    self.main_rows // 8,
                    subblock,
                    x.shape[1] // PROJ_TILE_K,
                )

    @jit
    def project_auxiliary_partitioned(self, decay, beta, fa, x, wa, wb, wbeta):
        # 按核分区执行辅助投影。
        groups = x.shape[0] // self.auxiliary_rows
        for task in range(
            get_block_idx(), groups * (1 + 128 // self.config.fa_width), 32
        ):
            onchip_rewind(reset_sync_id=True)
            group = task % groups
            part = task // groups
            hidden = tile_slice(x, (self.auxiliary_rows, x.shape[1]), (group, 0))
            # 辅助任务按行组和分支编号拆分，beta 与低秩投影共享输入行范围。
            if part == 0:
                stage = BetaProjectionStage(
                    self.auxiliary_rows,
                    0,
                    0,
                    tile_width=(self.num_heads + 15) // 16 * 16,
                    row_capacity=self.auxiliary_rows,
                )
                stage.project_to_gm(
                    hidden,
                    wbeta,
                    tile_slice(
                        beta,
                        (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16),
                        (group, 0),
                    ),
                    0,
                    x.shape[1] // PROJ_TILE_K,
                )
            else:
                if const_expr(self.config.fa_width <= 32):
                    stage = FaResident(
                        self.auxiliary_rows,
                        0,
                        0,
                        tile_width=self.config.fa_width,
                        row_capacity=self.auxiliary_rows,
                    )
                else:
                    stage = ProjectionStage(
                        self.auxiliary_rows,
                        0,
                        0,
                        tile_width=self.config.fa_width,
                        row_capacity=self.auxiliary_rows,
                    )
                stage.project_to_gm(
                    hidden,
                    tile_slice(wa, (self.config.fa_width, x.shape[1]), (part - 1, 0)),
                    tile_slice(
                        fa,
                        (self.auxiliary_rows, self.config.fa_width),
                        (group, part - 1),
                    ),
                    0,
                    x.shape[1] // PROJ_TILE_K,
                )
            vec_sync_all()

    @jit
    def project_auxiliary(self, decay, beta, fa, x, wa, wb, wbeta):
        # 每核只有一个任务时，保持原有 Beta/Fa 的并行执行。
        # 第二个任务可能改变 L0A 的分块尺寸，因此需要在此处排空整个网格。
        groups = x.shape[0] // self.auxiliary_rows
        # 比较首轮辅助任务数与可用核心数，决定并发分派还是分阶段执行。
        if groups * (1 + 128 // self.config.fa_width) <= CORE_NUM:
            self._project_auxiliary_concurrent(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self._project_auxiliary_separate(decay, beta, fa, x, wa, wb, wbeta)

    @jit
    def _project_auxiliary_concurrent(self, decay, beta, fa, x, wa, wb, wbeta):
        # 将衰减和beta任务并行分配给不同核心。
        if const_expr(self.config.fa_width != 128):
            self.project_auxiliary_partitioned(decay, beta, fa, x, wa, wb, wbeta)
        else:
            groups = x.shape[0] // self.auxiliary_rows
            subblock = get_subblock_id()
            for task in range(get_block_idx(), 2 * groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                group = task % groups
                hidden = tile_slice(x, (self.auxiliary_rows, x.shape[1]), (group, 0))
                # 先给每个行组分配 beta 任务，剩余编号用于低秩投影的列分块。
                if task < groups:
                    stage = BetaProjectionStage(
                        self.auxiliary_rows,
                        0,
                        self.config.auxiliary_weight_l2_cache_ctl,
                        tile_width=(self.num_heads + 15) // 16 * 16,
                        row_capacity=self.auxiliary_rows,
                    )
                    stage.project_to_gm(
                        hidden,
                        wbeta,
                        tile_slice(
                            beta,
                            (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16),
                            (group, 0),
                        ),
                        0,
                        x.shape[1] // PROJ_TILE_K,
                    )
                    vec_sync_all()
                else:
                    stage = ProjectionStage(
                        self.auxiliary_rows,
                        0,
                        self.config.auxiliary_weight_l2_cache_ctl,
                        row_capacity=self.auxiliary_rows,
                    )
                    if const_expr(self.config.split_fb):
                        stage.project_to_gm(
                            hidden,
                            wa,
                            tile_slice(fa, (self.auxiliary_rows, HEAD_DIM), (group, 0)),
                            0,
                            x.shape[1] // PROJ_TILE_K,
                        )
                        vec_sync_all()
                    else:
                        low_rank = LowRankDecayStage(stage, self.num_heads)
                        low_rank.project(
                            tile_slice(
                                decay,
                                (self.auxiliary_rows, self.num_heads * HEAD_DIM),
                                (group, 0),
                            ),
                            hidden,
                            wa,
                            wb,
                            x.shape[1] // PROJ_TILE_K,
                            subblock,
                        )

    @jit
    def _project_auxiliary_separate(self, decay, beta, fa, x, wa, wb, wbeta):
        # 分阶段完成衰减和beta投影。
        if const_expr(self.config.fa_width != 128):
            self.project_auxiliary_partitioned(decay, beta, fa, x, wa, wb, wbeta)
        else:
            groups = x.shape[0] // self.auxiliary_rows
            subblock = get_subblock_id()
            # 先按行组生成 beta，每一组的列宽按头数向上对齐。
            for group in range(get_block_idx(), groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                stage = BetaProjectionStage(
                    self.auxiliary_rows,
                    0,
                    self.config.auxiliary_weight_l2_cache_ctl,
                    tile_width=(self.num_heads + 15) // 16 * 16,
                    row_capacity=self.auxiliary_rows,
                )
                hidden = tile_slice(x, (self.auxiliary_rows, x.shape[1]), (group, 0))
                stage.project_to_gm(
                    hidden,
                    wbeta,
                    tile_slice(
                        beta,
                        (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16),
                        (group, 0),
                    ),
                    0,
                    x.shape[1] // PROJ_TILE_K,
                )
                vec_sync_all()
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            for group in range(get_block_idx(), groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                stage = ProjectionStage(
                    self.auxiliary_rows,
                    0,
                    self.config.auxiliary_weight_l2_cache_ctl,
                    row_capacity=self.auxiliary_rows,
                )
                hidden = tile_slice(x, (self.auxiliary_rows, x.shape[1]), (group, 0))
                # 分离第二级投影时，先把 Fa 发布到工作区，其他核才能按头读取。
                if const_expr(self.config.split_fb):
                    stage.project_to_gm(
                        hidden,
                        wa,
                        tile_slice(fa, (self.auxiliary_rows, HEAD_DIM), (group, 0)),
                        0,
                        x.shape[1] // PROJ_TILE_K,
                    )
                    vec_sync_all()
                else:
                    low_rank = LowRankDecayStage(stage, self.num_heads)
                    low_rank.project(
                        tile_slice(
                            decay,
                            (self.auxiliary_rows, self.num_heads * HEAD_DIM),
                            (group, 0),
                        ),
                        hidden,
                        wa,
                        wb,
                        x.shape[1] // PROJ_TILE_K,
                        subblock,
                    )

    @jit
    def project_fb(self, decay, fa, wb):
        # 将低秩中间结果Fa与第二级权重相乘得到衰减输入。
        groups = fa.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * self.num_heads, CORE_NUM):
            group = task // self.num_heads
            head = task % self.num_heads
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage(
                self.auxiliary_rows, 0, 0, row_capacity=self.auxiliary_rows
            )
            # Fa 和第二级权重分别驻留在 L1，行组决定 Fa 的位置，头号决定权重的位置。
            fa_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.auxiliary_rows, HEAD_DIM)),
                depth=1,
            ).next_write()
            fb_l1 = RingBuffer(
                MemLoc.L1, dtypes.bfloat16, make_layout((HEAD_DIM, HEAD_DIM)), depth=1
            ).next_write()
            mem_copy(fa_l1, tile_slice(fa, (self.auxiliary_rows, HEAD_DIM), (group, 0)))
            mem_copy(fb_l1, tile_slice(wb, (HEAD_DIM, HEAD_DIM), (head, 0)))
            stage.matmul_resident(fa_l1, fb_l1)
            stage.publish_result(
                tile_slice(decay, (self.auxiliary_rows, HEAD_DIM), (group, head))
            )
            vec_sync_all()


class ProjectionPipelineOps(
    _ProjectionPanelConsumer, _N256PrefetchOps, _N384PrefetchOps
):
    @jit
    def _consume_n384_triplet(
        self,
        projection_stage: Projection384Ops,
        conv_stage: ConvRow,
        selected_history,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        m_group,
        n_macro,
        batch_base,
        batches_per_subblock,
        subblock_idx,
    ):
        # 依次消费N384投影的三个头宽分块。
        history0 = selected_history[
            0 * (batches_per_subblock * (CONV_KERNEL_SIZE - 1)) : (0 + 1)
            * (batches_per_subblock * (CONV_KERNEL_SIZE - 1)),
            0 * HEAD_DIM : (0 + 1) * HEAD_DIM,
        ]
        history1 = selected_history[
            1 * (batches_per_subblock * (CONV_KERNEL_SIZE - 1)) : (1 + 1)
            * (batches_per_subblock * (CONV_KERNEL_SIZE - 1)),
            0 * HEAD_DIM : (0 + 1) * HEAD_DIM,
        ]
        history2 = selected_history[
            2 * (batches_per_subblock * (CONV_KERNEL_SIZE - 1)) : (2 + 1)
            * (batches_per_subblock * (CONV_KERNEL_SIZE - 1)),
            0 * HEAD_DIM : (0 + 1) * HEAD_DIM,
        ]
        weight0 = tile_slice(
            conv_stage.conv_weights_ub, (CONV_KERNEL_SIZE, HEAD_DIM), (0, 0)
        )
        weight1 = tile_slice(
            conv_stage.conv_weights_ub, (CONV_KERNEL_SIZE, HEAD_DIM), (1, 0)
        )
        weight2 = tile_slice(
            conv_stage.conv_weights_ub, (CONV_KERNEL_SIZE, HEAD_DIM), (2, 0)
        )
        # 预取与当前列组匹配的历史和权重，三个头共用同一个输入行组。
        self._prefetch_n384_panel(
            conv_stage,
            history0,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            0,
        )
        self._prefetch_n384_panel(
            conv_stage,
            history1,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            1,
        )
        self._prefetch_n384_panel(
            conv_stage,
            history2,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            2,
        )
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history0,
            weight0,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            0,
        )
        projection_stage.acquire_result1()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history1,
            weight1,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            1,
        )
        projection_stage.acquire_result2()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history2,
            weight2,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            2,
        )


# TP16 投影阶段核分配与投影任务数。
PROJECTION_TASK_COUNT = 4 * TP16_HEADS

# 三组调度中半幅投影的核数和四组调度中 Beta 的起始核编号。
THREE_GROUP_HALF_CORES = 12
FOUR_GROUP_BETA_CORE_START = 24

# 完整 FA 投影的 K 分块数和每组投影核数。
FULL_FA_K_TILE_COUNT = 6
PROJECTION_CORES_PER_GROUP = 12


class TP16GridProjectionPipelineOps(_GridProjectionPipelineOps):
    @jit
    def _run_project_main_task(
        self,
        projection_stage: ProjectionStage,
        conv_stage: ConvRow,
        low_rank_stage: LowRankDecayStage,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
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
        # 解码网格任务并运行对应的主投影。
        rows = projection_stage.row_capacity
        row_tile = batch_start // batch_count
        hidden_tile = make_tiler((rows, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((rows, self.num_heads * HEAD_DIM), alignment=(16, 16))
        if projection_kind < 2:
            self._run_qkvg_task(
                projection_stage,
                conv_stage,
                tile_slice(hidden_gm, hidden_tile, (row_tile, 0)),
                tile_slice(q_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(k_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(v_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(output_gate_workspace_gm, qkv_tile, (row_tile, 0)),
                qkv_weight_gm,
                output_gate_weight_gm,
                conv_state_gm,
                conv_state_indices_gm,
                conv_accepted_gm,
                conv_weight_gm,
                projection_kind,
                projection_head,
                batch_start,
                batch_count,
                subblock_idx,
                k_tiles,
            )
        else:
            low_rank_stage.project(
                tile_slice(decay_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(hidden_gm, hidden_tile, (row_tile, 0)),
                fa_weight_gm,
                fb_weight_gm,
                k_tiles,
                subblock_idx,
            )

    @jit
    def _projection_pipeline_adaptive_n384(
        self,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
    ):
        """将每组的八个 M128xN384 任务均衡分配到启动网格。"""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], PROJ_TILE_K)
        task_count = self.batch_groups * self.projection_groups
        batches_per_subblock = BATCH_GROUP_SIZE // 2

        # 按 N 优先排序，保留已经验证的 B64 映射。运行时网格步长
        # 使 28 AIC 和 32 AIC 启动时的任务数都保持均衡。
        for task_idx in range(block_idx, task_count, block_num):
            n_macro = task_idx // self.batch_groups
            m_group = task_idx - n_macro * self.batch_groups
            batch_base = (
                m_group * BATCH_GROUP_SIZE + subblock_idx * batches_per_subblock
            )
            onchip_rewind(reset_sync_id=True)
            # 一轮足以覆盖所有任务时，让最后一个列组同时承担低秩投影的第一级。
            if n_macro == 7 and task_count <= block_num:
                projection_stage = GateDecayProjectionStage(
                    self.projection_input_l2_cache_ctl,
                    self.projection_weight_l2_cache_ctl,
                )
                projection_stage.matmul_hidden3_fa(
                    hidden_gm, output_gate_weight_gm, fa_weight_gm, m_group, k_tiles
                )
                projection_stage.publish_gate(
                    output_gate_workspace_gm, m_group, subblock_idx
                )
                projection_stage.project_fb(
                    decay_workspace_gm, fb_weight_gm, m_group, subblock_idx
                )
            else:
                projection_stage = _ResidentN384ProjectionStage(
                    self.projection_input_l2_cache_ctl,
                    self.projection_weight_l2_cache_ctl,
                )
                conv_stage = ConvRow(self.seq_len, PROJ_TILE_M // 2)
                selected_history = Buffer(
                    MemLoc.UB,
                    dtypes.bfloat16,
                    make_layout(
                        (3 * batches_per_subblock * (CONV_KERNEL_SIZE - 1), HEAD_DIM)
                    ),
                )
                # 前面的列组生成 QKV 并进入卷积，其余列组负责输出门控。
                if n_macro < TP16_QKV_TASK_COUNT:
                    projection_stage.matmul_hidden3(
                        hidden_gm, qkv_weight_gm, m_group, n_macro, k_tiles
                    )
                else:
                    projection_stage.matmul_hidden3(
                        hidden_gm,
                        output_gate_weight_gm,
                        m_group,
                        n_macro - TP16_QKV_TASK_COUNT,
                        k_tiles,
                    )
                self._consume_n384_triplet(
                    projection_stage,
                    conv_stage,
                    selected_history,
                    q_workspace_gm,
                    k_workspace_gm,
                    v_workspace_gm,
                    output_gate_workspace_gm,
                    conv_state_gm,
                    conv_state_indices_gm,
                    conv_accepted_gm,
                    conv_weight_gm,
                    m_group,
                    n_macro,
                    batch_base,
                    batches_per_subblock,
                    subblock_idx,
                )

    @jit
    def _projection_pipeline_adaptive_auxiliary(
        self,
        decay_workspace_gm: Tensor,
        beta_workspace_gm: Tensor,
        hidden_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        beta_weight_gm: Tensor,
    ):
        """将 Beta 和多波次 decay 任务分配给负载最轻的 AIC。"""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        task_count = self.batch_groups * 8
        extra_task_cores = task_count % block_num
        aux_start = block_num - 8 if extra_task_cores == 0 else extra_task_cores
        aux_slot = (block_idx - aux_start + block_num) % block_num
        auxiliary_count = (
            self.batch_groups if task_count <= block_num else 2 * self.batch_groups
        )
        k_tiles = ceil_div(hidden_gm.shape[1], PROJ_TILE_K)
        for auxiliary_idx in range(aux_slot, auxiliary_count, block_num):
            onchip_rewind(reset_sync_id=True)
            # 辅助任务池的首段按批次组计算 beta，后续编号用于衰减投影。
            if auxiliary_idx < self.batch_groups:
                m_group = auxiliary_idx
                beta_stage = ProjectionStage(
                    row_count=PROJ_TILE_M,
                    row_capacity=PROJ_TILE_M,
                    tile_width=BETA_TILE_WIDTH,
                    input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                    weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl,
                )
                beta_stage.project_to_gm(
                    tile_slice(
                        hidden_gm, (PROJ_TILE_M, self.hidden_size), (m_group, 0)
                    ),
                    beta_weight_gm,
                    tile_slice(
                        beta_workspace_gm, (PROJ_TILE_M, BETA_TILE_WIDTH), (m_group, 0)
                    ),
                    0,
                    k_tiles,
                )
                vec_sync_all()
            else:
                m_group = auxiliary_idx - self.batch_groups
                projection_stage = ProjectionStage(
                    row_count=PROJ_TILE_M,
                    row_capacity=PROJ_TILE_M,
                    input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                    weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl,
                )
                low_rank_stage = LowRankDecayStage(projection_stage, self.num_heads)
                low_rank_stage.project(
                    tile_slice(
                        decay_workspace_gm,
                        (PROJ_TILE_M, self.num_heads * HEAD_DIM),
                        (m_group, 0),
                    ),
                    tile_slice(
                        hidden_gm, (PROJ_TILE_M, self.hidden_size), (m_group, 0)
                    ),
                    fa_weight_gm,
                    fb_weight_gm,
                    k_tiles,
                    subblock_idx,
                )

    @jit
    def _projection_pipeline_tail(
        self,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        replay_decay_gm: ReplayPool,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
    ):
        """严格沿用主机模型的任务顺序，各核独立推进，不使用网格屏障。"""
        self.seq_len = S8
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        groups = replay_decay_gm.indices.shape[0] // 16
        k_tiles = ceil_div(hidden_gm.shape[1], PROJ_TILE_K)
        projection_pipeline_weight_l2_cache_ctl = 1
        full_qkv_count = 32 if groups == 2 else groups * 18
        full_gate_count = 0 if groups == 2 else 7 if groups == 3 else 20
        full_stage = ProjectionStage(
            row_count=128,
            row_capacity=128,
            input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
            weight_l2_cache_ctl=projection_pipeline_weight_l2_cache_ctl,
        )
        full_conv = ConvRow(8, 64, row_capacity=64)
        full_decay = LowRankDecayStage(full_stage, self.num_heads)
        # 每轮按 32 核展开任务序号，再扣除前面各类任务的数量，恢复类型内下标。
        for local_round in range(groups - 1):
            ordinal = local_round * 32 + block_idx
            projection_kind = 0
            logical = ordinal
            if ordinal >= full_qkv_count:
                projection_kind = 1
                logical = ordinal - full_qkv_count
                if logical >= full_gate_count:
                    projection_kind = 2
                    logical = logical - full_gate_count
            projection_head = logical // groups
            group = logical % groups
            self._run_project_main_task(
                full_stage,
                full_conv,
                full_decay,
                q_workspace_gm,
                k_workspace_gm,
                v_workspace_gm,
                decay_workspace_gm,
                output_gate_workspace_gm,
                hidden_gm,
                qkv_weight_gm,
                fa_weight_gm,
                fb_weight_gm,
                output_gate_weight_gm,
                conv_state_gm,
                conv_state_indices_gm,
                conv_accepted_gm,
                conv_weight_gm,
                projection_kind,
                projection_head,
                group * 16,
                16,
                subblock_idx,
                k_tiles,
            )

        # M128 占用 L0C 空间。将地址和标识复用于 M64 前，先排空本核流水线；
        # LowerRingBuffer 负责结束配对 AIV 的 CrossCore 资源生命周期。
        # 这些操作都在核内完成，不使用网格屏障。
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        if groups == 2 or (groups == 3 and block_idx < THREE_GROUP_HALF_CORES):
            half_stage = ProjectionStage(
                row_count=64,
                row_capacity=64,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=projection_pipeline_weight_l2_cache_ctl,
            )
            half_conv = ConvRow(8, 32, row_capacity=32)
            half_decay = LowRankDecayStage(half_stage, self.num_heads)
            projection_kind = 1
            logical = block_idx // 2 + 7
            # 两组请求时按核号划分剩余工作，边界与前面已经完成的整轮任务对应。
            if groups == 2:
                if block_idx < 8:
                    projection_kind = 0
                    logical = block_idx // 2 + 32
                elif block_idx < 28:
                    logical = (block_idx - 8) // 2
                else:
                    projection_kind = 2
                    logical = (block_idx - 28) // 2
            projection_head = logical // groups
            group = logical % groups
            batch_start = group * 16 + (block_idx % 2) * 8
            self._run_project_main_task(
                half_stage,
                half_conv,
                half_decay,
                q_workspace_gm,
                k_workspace_gm,
                v_workspace_gm,
                decay_workspace_gm,
                output_gate_workspace_gm,
                hidden_gm,
                qkv_weight_gm,
                fa_weight_gm,
                fb_weight_gm,
                output_gate_weight_gm,
                conv_state_gm,
                conv_state_indices_gm,
                conv_accepted_gm,
                conv_weight_gm,
                projection_kind,
                projection_head,
                batch_start,
                8,
                subblock_idx,
                k_tiles,
            )
            cube_sync_all()
            vec_sync_all()

        onchip_rewind(reset_sync_id=True)
        quarter_core = (
            0 if groups == 2 else THREE_GROUP_HALF_CORES if groups == 3 else 8
        )
        quarter_count = 8 if groups == 2 else 20 if groups == 3 else 16
        # 只有分到剩余四分块的核心继续投影，避免重复计算完整列块。
        if block_idx >= quarter_core and block_idx < quarter_core + quarter_count:
            quarter_stage = ProjectionStage(
                row_count=32,
                row_capacity=32,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=projection_pipeline_weight_l2_cache_ctl,
            )
            piece = block_idx - quarter_core
            first_gate = 10 if groups == 2 else 13 if groups == 3 else 20
            logical = first_gate + piece // 4
            projection_head = logical // groups
            group = logical % groups
            row_tile = group * 4 + piece % 4
            quarter_stage.project(
                tile_slice(hidden_gm, (32, self.hidden_size), (row_tile, 0)),
                output_gate_weight_gm,
                projection_head,
                k_tiles,
            )
            quarter_stage.publish(
                tile_slice(
                    output_gate_workspace_gm,
                    (32, HEAD_DIM),
                    (row_tile, projection_head),
                ),
                subblock_idx,
            )
            cube_sync_all()
            vec_sync_all()

        onchip_rewind(reset_sync_id=True)
        beta_group = -1
        if groups == 2:
            if block_idx >= 8 and block_idx < 10:
                beta_group = block_idx - 8
        elif groups == 3:
            if (
                block_idx >= THREE_GROUP_HALF_CORES
                and block_idx <= 20
                and block_idx % 4 == 0
            ):
                beta_group = (block_idx - THREE_GROUP_HALF_CORES) // 4
        else:
            if block_idx >= FOUR_GROUP_BETA_CORE_START and block_idx < 28:
                beta_group = block_idx - FOUR_GROUP_BETA_CORE_START
        # 未分配 beta 的核保留负组号，跳过写回。
        if beta_group >= 0:
            beta_stage = ProjectionStage(
                row_count=128,
                row_capacity=128,
                tile_width=BETA_TILE_WIDTH,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=projection_pipeline_weight_l2_cache_ctl,
            )
            beta_stage.project_to_gm(
                tile_slice(hidden_gm, (128, self.hidden_size), (beta_group, 0)),
                beta_weight_gm,
                tile_slice(beta_workspace_gm, (128, BETA_TILE_WIDTH), (beta_group, 0)),
                0,
                k_tiles,
            )

    @jit
    def _projection_pipeline_flat_m128(
        self,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        replay_decay_gm: ReplayPool,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
    ):
        # 按128行分块展开投影阶段任务。
        self.seq_len = S8
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        block_num = self.block_num
        k_tiles = ceil_div(hidden_gm.shape[1], PROJ_TILE_K)
        groups = replay_decay_gm.indices.shape[0] // BATCH_GROUP_SIZE
        task_count = groups * PROJECTION_TASK_COUNT
        round_count = ceil_div(task_count, block_num)
        hidden_tile = make_tiler((128, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((128, self.num_heads * HEAD_DIM), alignment=(16, 16))
        beta_tile = make_tiler((128, BETA_TILE_WIDTH), alignment=(16, 16))

        projection_stage = ProjectionStage(
            row_count=128,
            input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
            weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl,
            row_capacity=128,
        )
        conv_stage = ConvRow(self.seq_len, 64, row_capacity=64)
        # 最后一轮可能不足整网格，先检查任务上界再换算行组与投影头号。
        for local_round in range(round_count):
            task = local_round * block_num + block_idx
            if task < task_count:
                group = task // PROJECTION_TASK_COUNT
                projection = task - group * PROJECTION_TASK_COUNT
                batch_start = group * 16
                self._run_qkvg_task(
                    projection_stage,
                    conv_stage,
                    tile_slice(hidden_gm, hidden_tile, (group, 0)),
                    tile_slice(q_workspace_gm, qkv_tile, (group, 0)),
                    tile_slice(k_workspace_gm, qkv_tile, (group, 0)),
                    tile_slice(v_workspace_gm, qkv_tile, (group, 0)),
                    tile_slice(output_gate_workspace_gm, qkv_tile, (group, 0)),
                    qkv_weight_gm,
                    output_gate_weight_gm,
                    conv_state_gm,
                    conv_state_indices_gm,
                    conv_accepted_gm,
                    conv_weight_gm,
                    projection_kind=(0 if projection < 18 else 1),
                    projection_head=(
                        projection if projection < 18 else projection - 18
                    ),
                    batch_start=batch_start,
                    batch_count=16,
                    subblock_idx=subblock_idx,
                    k_tiles=k_tiles,
                )

        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        aux_kind = -1
        # 主投影完成后重新解释核号，分别确定辅助任务类型和所属批次组。
        aux_group = 0
        tail_tasks = task_count % get_block_num()
        aux_start = 2 if tail_tasks == 0 else tail_tasks + 2
        beta_gap = groups if tail_tasks == 0 else 0
        beta_start = aux_start + groups + beta_gap
        if block_idx >= aux_start and block_idx < aux_start + groups:
            aux_kind = 0
            aux_group = block_idx - aux_start
        elif block_idx >= beta_start and block_idx < beta_start + groups:
            aux_kind = 1
            aux_group = block_idx - beta_start

        if aux_kind == 0:
            auxiliary_stage = ProjectionStage(
                row_count=128,
                row_capacity=128,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl,
            )
            low_rank_stage = LowRankDecayStage(auxiliary_stage, self.num_heads)
            low_rank_stage.project(
                tile_slice(decay_workspace_gm, qkv_tile, (aux_group, 0)),
                tile_slice(hidden_gm, hidden_tile, (aux_group, 0)),
                fa_weight_gm,
                fb_weight_gm,
                k_tiles,
                subblock_idx,
            )
        elif aux_kind == 1:
            beta_stage = ProjectionStage(
                row_count=128,
                row_capacity=128,
                tile_width=BETA_TILE_WIDTH,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl,
            )
            beta_stage.project_to_gm(
                tile_slice(hidden_gm, hidden_tile, (aux_group, 0)),
                beta_weight_gm,
                tile_slice(beta_workspace_gm, beta_tile, (aux_group, 0)),
                0,
                k_tiles,
            )

    @jit
    def _projection_pipeline_24_single_group(
        self,
        q_workspace_gm,
        k_workspace_gm,
        v_workspace_gm,
        decay_workspace_gm,
        output_gate_workspace_gm,
        beta_workspace_gm,
        fa_workspace_gm,
        norm_exchange_gm,
        hidden_gm,
        qkv_weight_gm,
        fa_weight_gm,
        fb_weight_gm,
        beta_weight_gm,
        output_gate_weight_gm,
        conv_state_gm,
        conv_state_indices_gm,
        conv_accepted_gm,
        conv_weight_gm,
    ):
        # 为24核单组配置分配投影阶段任务。
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], PROJ_TILE_K)
        # 前 18 个核心各负责一个 QKV 头，其余核心处理门控和辅助投影。
        if block_idx < 18:
            vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
            projection_stage = ProjectionStage(
                self.row_count,
                self.projection_input_l2_cache_ctl,
                self.projection_weight_l2_cache_ctl,
            )
            conv_stage = ConvRow(self.seq_len, self.projection_row_block)
            self._run_qkvg_task(
                projection_stage,
                conv_stage,
                hidden_gm,
                q_workspace_gm,
                k_workspace_gm,
                v_workspace_gm,
                output_gate_workspace_gm,
                qkv_weight_gm,
                output_gate_weight_gm,
                conv_state_gm,
                conv_state_indices_gm,
                conv_accepted_gm,
                conv_weight_gm,
                0,
                block_idx,
                0,
                BATCH_GROUP_SIZE,
                subblock_idx,
                k_tiles,
            )
            vec_sync_block_wait(PIPE.S, 0, mode=0)
            vec_sync_block_wait(PIPE.S, 3, mode=0)
            vec_sync_block_wait(PIPE.S, 4, mode=0)
        else:
            onchip_rewind(reset_sync_id=True)
            if block_idx < 23:
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 1, mode=2)
                cube_sync_block_wait(PIPE.S, 1, mode=2)
                projection_stage = ProjectionStage(
                    self.row_count,
                    self.projection_input_l2_cache_ctl,
                    self.projection_weight_l2_cache_ctl,
                )
                first_kc = (
                    (block_idx - 18) * FULL_FA_K_TILE_COUNT
                    if block_idx < 21
                    else 18 + (block_idx - 21) * 5
                )
                kc_count = FULL_FA_K_TILE_COUNT if block_idx < 21 else 5
                accumulator = from_tensor(
                    projection_stage.l0c.next_write(),
                    layout=make_layout(projection_stage.l0c_shape),
                    data_format="nz",
                )
                # 不同核心负责不同的 K 区间，局部循环下标加上区间起点才是权重块号。
                for local_kc in range(kc_count):
                    kc = first_kc + local_kc
                    a_slot = from_tensor(
                        projection_stage.a_l1.next_write(),
                        layout=make_layout(projection_stage.a_l1_shape),
                        data_format="nz",
                    )
                    b_slot = projection_stage.b_l1.next_write()
                    mem_copy(
                        a_slot,
                        tile_slice(hidden_gm, (128, 256), (0, kc)),
                        options=copy_options(
                            l2_cache_ctl=self.projection_input_l2_cache_ctl
                        ),
                    )
                    mem_copy(
                        b_slot,
                        tile_slice(fa_weight_gm, (128, 256), (0, kc)),
                        options=copy_options(
                            l2_cache_ctl=self.projection_weight_l2_cache_ctl
                        ),
                    )
                    for ks in range(2):
                        a_input = from_tensor(
                            projection_stage.l0a.next_write(),
                            layout=make_layout(projection_stage.l0a_shape),
                            data_format="nz",
                        )
                        b_input = projection_stage.l0b.next_write()
                        mem_copy(a_input, tile_slice(a_slot, (128, 128), (0, ks)))
                        mem_copy(b_input, tile_slice(b_slot, (128, 128), (0, ks)))
                        matmul(
                            accumulator,
                            a_input,
                            b_input,
                            init=local_kc == 0 and ks == 0,
                        )
                mem_copy(
                    norm_exchange_gm,
                    from_tensor(
                        projection_stage.l0c.next_read(),
                        layout=make_layout(projection_stage.l0c_shape),
                        data_format="nz",
                    ),
                    options=copy_options(atomic_add=True),
                )
                cube_sync_block_arrive(PIPE.FIXPIPE, 2, mode=2)
                vec_sync_block_wait(PIPE.S, 2, mode=2)
                # 发布本组的局部计算进度，后续阶段读取共享结果前先等待对应信号。
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                projection_stage.project(
                    hidden_gm, output_gate_weight_gm, block_idx - 18, k_tiles
                )
                projection_stage.publish(
                    tile_slice(
                        output_gate_workspace_gm, (128, 128), (0, block_idx - 18)
                    ),
                    subblock_idx,
                )
                vec_sync_all()
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                f_l1 = from_tensor(
                    RingBuffer(
                        MemLoc.L1,
                        dtypes.bfloat16,
                        make_layout((128 * 128,)),
                        depth=1,
                        data_format="nd",
                    ).next_write(),
                    layout=make_layout((self.row_count, 128)),
                    data_format="nz",
                )
                fb_l1 = RingBuffer(
                    MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1
                ).next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(
                    fb_l1, tile_slice(fb_weight_gm, (128, 128), (block_idx - 18, 0))
                )
                projection_stage.matmul_resident(f_l1, fb_l1)
                mem_copy(
                    tile_slice(decay_workspace_gm, (128, 128), (0, block_idx - 18)),
                    from_tensor(
                        projection_stage.l0c.next_read(),
                        layout=make_layout(projection_stage.l0c_shape),
                        data_format="nz",
                    ),
                )
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 3, mode=0)
            else:
                acc_half = Buffer(
                    MemLoc.UB, dtypes.float32, make_layout((64 * 128,))
                ).view(self.projection_row_block, 128)
                f_half = Buffer(
                    MemLoc.UB, dtypes.bfloat16, make_layout((64 * 128,))
                ).view(self.projection_row_block, 128)
                # 分段清零用于交换部分和的缓冲，两侧子核只初始化各自负责的行。
                with vf(mode="simd"):
                    full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                    zero = vdups(0.0, dtypes.float32, mask=full)
                    for segment in range(
                        self.projection_row_block * 128 // FP32_VECTOR_SIZE
                    ):
                        vstore(acc_half, segment * FP32_VECTOR_SIZE, zero, full)
                vec_sync_all()
                mem_copy(
                    tile_slice(
                        norm_exchange_gm,
                        make_tiler((self.projection_row_block, 128), alignment=(1, 1)),
                        (subblock_idx, 0),
                    ),
                    acc_half,
                )
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 3, mode=0)
                mem_copy(
                    acc_half,
                    tile_slice(
                        norm_exchange_gm,
                        make_tiler((self.projection_row_block, 128), alignment=(1, 1)),
                        (subblock_idx, 0),
                    ),
                )
                vec_sync_all()
                with vf(mode="simd"):
                    full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                    # 将交换区的 FP32 部分和转成 BF16 后紧凑写入，供下一级低秩投影读取。
                    for segment in range(
                        self.projection_row_block * 128 // FP32_VECTOR_SIZE
                    ):
                        offset = segment * FP32_VECTOR_SIZE
                        value = vcast(
                            vload(acc_half, offset), dtypes.bfloat16, mask=full
                        )
                        vstore_pack(
                            f_half, offset, value, full, pack_mode=PackMode.B32_TO_B16
                        )
                vec_sync_all()
                mem_copy(
                    tile_slice(
                        fa_workspace_gm,
                        make_tiler((self.projection_row_block, 128), alignment=(1, 1)),
                        (subblock_idx, 0),
                    ),
                    f_half,
                )
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                fused = BetaZSharedStage(
                    self.row_count,
                    self.projection_input_l2_cache_ctl,
                    self.projection_weight_l2_cache_ctl,
                )
                fused.project(
                    hidden_gm,
                    output_gate_weight_gm,
                    beta_weight_gm,
                    tile_slice(output_gate_workspace_gm, (128, 128), (0, 5)),
                    beta_workspace_gm,
                    subblock_idx,
                )
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                onchip_rewind(reset_sync_id=True)
                projection_stage = ProjectionStage(
                    self.row_count,
                    self.projection_input_l2_cache_ctl,
                    self.projection_weight_l2_cache_ctl,
                )
                f_l1 = from_tensor(
                    RingBuffer(
                        MemLoc.L1,
                        dtypes.bfloat16,
                        make_layout((128 * 128,)),
                        depth=1,
                        data_format="nd",
                    ).next_write(),
                    layout=make_layout((self.row_count, 128)),
                    data_format="nz",
                )
                fb_l1 = RingBuffer(
                    MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1
                ).next_write()
                # 低秩中间结果与第六个头的权重配对，在 L1 中完成第二级投影的准备。
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(fb_l1, tile_slice(fb_weight_gm, (128, 128), (5, 0)))
                projection_stage.matmul_resident(f_l1, fb_l1)
                mem_copy(
                    tile_slice(decay_workspace_gm, (128, 128), (0, 5)),
                    from_tensor(
                        projection_stage.l0c.next_read(),
                        layout=make_layout(projection_stage.l0c_shape),
                        data_format="nz",
                    ),
                )
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 0, mode=0)

    @jit
    def _projection_pipeline_large(
        self,
        out_gm: Tensor,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor,
        fa_workspace_gm: Tensor,
        norm_exchange_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        output_norm_weight_gm: Tensor,
        o_proj_weight_gm: Tensor,
        a_log_gm: Tensor,
        dt_bias_gm: Tensor,
        initial_state_gm: Tensor,
        replay_u_gm: ReplayPool,
        replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        scale_value: float,
        lower_bound: float,
        rms_norm_eps: float,
    ):
        # 将大批次的投影阶段任务拆分到多个计算组。
        self.row_count = hidden_gm.shape[0]
        self.projection_row_block = self.row_count // 2
        self.recurrent_wave_rows = self.row_count // self.recurrent_wave_count
        batches_per_subblock = self.batch_tile // 2
        block_idx = get_block_idx()
        block_num = get_block_num()
        subblock_idx = get_subblock_id()
        n_tiles = self.qkv_block_count
        k_tiles = ceil_div(hidden_gm.shape[1], PROJ_TILE_K)
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = (
                group_idx * 9 + local_idx
                if local_idx < 9
                else (
                    18 + group_idx * 3 + local_idx - 9
                    if local_idx < PROJECTION_CORES_PER_GROUP
                    else PROJECTION_TASK_COUNT + group_idx
                    if local_idx == PROJECTION_CORES_PER_GROUP
                    else 26 + group_idx * 3 + local_idx - 13
                )
            )
        # 单独分配 beta 投影核心，避免与逐头的 QKV 工作重复。
        if block_idx == self.beta_block:
            beta_stage = ProjectionStage(
                self.row_count,
                self.projection_input_l2_cache_ctl,
                self.projection_weight_l2_cache_ctl,
                tile_width=BETA_TILE_WIDTH,
            )
            beta_stage.project_to_gm(
                hidden_gm, beta_weight_gm, beta_workspace_gm, 0, k_tiles
            )
        else:
            onchip_rewind(reset_sync_id=True)
            projection_stage = ProjectionStage(
                self.row_count,
                self.projection_input_l2_cache_ctl,
                self.projection_weight_l2_cache_ctl,
            )
            low_rank_stage = LowRankDecayStage(projection_stage, self.num_heads)
            conv_stage = ConvRow(self.seq_len, self.projection_row_block)
            selected_history = Buffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((batches_per_subblock * (CONV_KERNEL_SIZE - 1), HEAD_DIM)),
            )
            # 将所有 QKV 列按核跨步分配，当前列号决定投影分支与本地头号。
            for n_idx in range(block_idx, n_tiles, block_num):
                projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, n_idx, k_tiles)
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        value_head = projection_head - projection * self.num_heads
                        channel_tile = projection * self.num_heads + value_head
                        conv_stage.load_weight(
                            tile_slice(
                                conv_weight_gm[projection, value_head, None, None],
                                (CONV_KERNEL_SIZE, HEAD_DIM),
                                (0, 0),
                            )
                        )
                        for local_batch in range(batches_per_subblock):
                            batch_index = (
                                subblock_idx * batches_per_subblock + local_batch
                            )
                            cache_index = dtypes.int64(
                                conv_state_indices_gm[batch_index]
                            )
                            conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                            history_offset = (
                                conv_accepted - 1 if conv_accepted > 0 else 0
                            )
                            # 只从有效槽读取历史，槽号和头内列偏移分别决定行、列起点。
                            if cache_index >= 0:
                                state_view = conv_slot(conv_state_gm, cache_index)
                                mem_copy(
                                    tile_slice(
                                        selected_history,
                                        (CONV_KERNEL_SIZE - 1, HEAD_DIM),
                                        (local_batch, 0),
                                    ),
                                    tile_slice(
                                        state_view[
                                            history_offset : history_offset
                                            + CONV_KERNEL_SIZE
                                            - 1,
                                            None,
                                        ],
                                        (CONV_KERNEL_SIZE - 1, HEAD_DIM),
                                        (0, channel_tile),
                                    ),
                                )
                projection_stage.acquire_result()
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        for local_batch in range(batches_per_subblock):
                            batch_index = (
                                subblock_idx * batches_per_subblock + local_batch
                            )
                            cache_index = dtypes.int64(
                                conv_state_indices_gm[batch_index]
                            )
                            # 无有效槽时走清零路径，其他请求在同一分块内继续正常卷积。
                            if cache_index < 0:
                                conv_stage.zero_sequence(local_batch)
                            else:
                                history_view = tile_slice(
                                    selected_history,
                                    (CONV_KERNEL_SIZE - 1, HEAD_DIM),
                                    (local_batch, 0),
                                )
                                conv_stage.install_history(history_view)
                                state_view = conv_slot(conv_state_gm, cache_index)
                                mem_copy(
                                    tile_slice(
                                        state_view[0:2, None],
                                        (2, HEAD_DIM),
                                        (0, projection_head),
                                    ),
                                    tile_slice(
                                        history_view[1:3, None], (2, HEAD_DIM), (0, 0)
                                    ),
                                )
                                conv_stage.convolve_sequence(
                                    local_batch,
                                    projection_stage.projection_fp32,
                                    tile_slice(
                                        conv_stage.conv_weights_ub,
                                        (CONV_KERNEL_SIZE, HEAD_DIM),
                                        (0, 0),
                                    ),
                                )
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        # 逐请求更新状态，写回所用的槽号与预取历史时一致。
                        for local_batch in range(batches_per_subblock):
                            batch_index = (
                                subblock_idx * batches_per_subblock + local_batch
                            )
                            cache_index = dtypes.int64(
                                conv_state_indices_gm[batch_index]
                            )
                            if cache_index >= 0:
                                state_view = conv_slot(conv_state_gm, cache_index)
                                mem_copy(
                                    tile_slice(
                                        state_view[2 : 2 + self.seq_len, None],
                                        (self.seq_len, HEAD_DIM),
                                        (0, projection_head),
                                    ),
                                    tile_slice(
                                        conv_stage.conv_input_ub,
                                        (self.seq_len, HEAD_DIM),
                                        (local_batch, 0),
                                    ),
                                )
                vec_sync_all()
                # 将 Q、K、V 的连续列号拆回三个工作区中的本地头号。
                if n_idx < self.num_heads:
                    projection_stage.publish_source(
                        tile_slice(q_workspace_gm, (128, PROJ_TILE_N), (0, n_idx)),
                        conv_stage.conv_output_ub,
                        subblock_idx,
                    )
                elif n_idx < 2 * self.num_heads:
                    projection_stage.publish_source(
                        tile_slice(
                            k_workspace_gm,
                            (128, PROJ_TILE_N),
                            (0, n_idx - self.num_heads),
                        ),
                        conv_stage.conv_output_ub,
                        subblock_idx,
                    )
                else:
                    projection_stage.publish_source(
                        tile_slice(
                            v_workspace_gm,
                            (128, PROJ_TILE_N),
                            (0, n_idx - 2 * self.num_heads),
                        ),
                        conv_stage.conv_output_ub,
                        subblock_idx,
                    )
            # 扣除 QKV 占用的核数，余下的门控任务按本地头号写入对应列。
            if block_idx >= self.qkv_block_count and block_idx < self.beta_block:
                output_head = block_idx - self.qkv_block_count
                projection_stage.project(
                    hidden_gm, output_gate_weight_gm, output_head, k_tiles
                )
                projection_stage.publish(
                    tile_slice(
                        output_gate_workspace_gm, (128, PROJ_TILE_N), (0, output_head)
                    ),
                    subblock_idx,
                )
            if block_idx == self.low_rank_block:
                low_rank_stage.project(
                    decay_workspace_gm,
                    hidden_gm,
                    fa_weight_gm,
                    fb_weight_gm,
                    k_tiles,
                    subblock_idx,
                )


# 每组递推核数和紧凑调度的两组递推核总数。
RECURRENT_CORES_PER_GROUP = 12
COMPACT_RECURRENT_CORES = 2 * RECURRENT_CORES_PER_GROUP


class _GridConfig:
    """按核数配置网格分工、输出驻留与缓存策略。"""

    def __init__(self, block_num: int, hidden_size: int, num_heads: int):
        # 记录网格核数、隐藏维和状态写回策略。
        self.state_store_l2_cache_ctl = 0
        self.block_num = block_num
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.projection_groups = 8
        self.batch_tile = BATCH_GROUP_SIZE
        self.qkv_block_count = 3 * num_heads
        self.output_gate_block_count = num_heads
        self.beta_block = self.qkv_block_count + num_heads
        self.low_rank_block = self.beta_block + 1
        # 每轮处理固定数量的行，波次数决定递推与输出阶段循环需要发布多少次结果。
        self.recurrent_wave_count = 2
        self.output_tiles_per_core = {8: 7, 16: 2, 24: 2, 28: 1, 32: 1}[block_num]
        self.output_tile_width = {8: 128, 16: 256, 24: 256, 28: 256, 32: 256}[block_num]
        activation_channel_bytes = 2 * 64 * OUTPUT_PROJ_L1_K * 2
        self.output_weight_resident = (
            self.output_tile_width
            * self.output_tiles_per_core
            * num_heads
            * HEAD_DIM
            * 2
            + activation_channel_bytes
            <= cannbotdsl.get_mem_size("l1")
        )
        self.projection_input_l2_cache_ctl = 0
        self.projection_weight_l2_cache_ctl = 4
        self.batch_groups: object
        self.seq_len: object
        self.row_count: object
        self.projection_row_block: object
        self.recurrent_wave_rows: object


class TP4GridSchedule(_GridConfig, TP4GridProjectionPipelineOps):
    """使用编译期分支配置，并共用一套 KDA 波次调度。"""


class _TPConfig:
    """通过各自的网格基类初始化资源，再设置各阶段的行块。"""

    def __init__(self, num_heads, rows, auxiliary_rows, publish_rows, config):
        # 绑定当前TP分片的计算阶段与调度参数。
        super().__init__(32, H7168, num_heads)
        self.main_rows = rows
        self.auxiliary_rows = auxiliary_rows
        self.publish_rows = publish_rows
        self.config = config
        self.seq_len = S8


class TP4Schedule(
    _TPConfig, TPProjectionPipelineOps, TP4RecurrentOutputOps, TP4GridSchedule
):
    """沿用公共执行流程，具体资源由子类配置。"""


class TP8Schedule(
    _TPConfig, TPProjectionPipelineOps, TP8RecurrentOutputOps, TP4GridSchedule
):
    """沿用公共执行流程，具体资源由子类配置。"""


class TP16GridSchedule(
    _GridConfig, TP16GridProjectionPipelineOps, GridRecurrentOutputOps
):
    """使用编译期分支配置，并共用一套 KDA 波次调度。"""

    @jit
    def _execute_compact_s8(
        self,
        out_gm: Tensor,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor,
        fa_workspace_gm: Tensor,
        norm_exchange_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        output_norm_weight_gm: Tensor,
        o_proj_weight_gm: Tensor,
        a_log_gm: Tensor,
        dt_bias_gm: Tensor,
        initial_state_gm: Tensor,
        replay_u_gm: ReplayPool,
        replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        scale_value: float,
        lower_bound: float,
        rms_norm_eps: float,
    ):
        # 按紧凑核分组执行S8任务。
        self.batch_groups = replay_decay_gm.indices.shape[0] // BATCH_GROUP_SIZE
        self.seq_len = S8
        self.row_count = replay_decay_gm.indices.shape[0] * self.seq_len
        self.projection_row_block = self.row_count // 2
        recurrent_items = replay_decay_gm.indices.shape[0] * self.num_heads
        recurrent_lanes = min(48, 2 * self.block_num)
        recurrent_wave_count = ceil_div(recurrent_items, recurrent_lanes)
        self.recurrent_wave_rows = self.row_count // recurrent_wave_count
        # 紧凑调度先按核数选投影阶段，24 核单组和多组使用不同的任务分配。
        if const_expr(self.block_num == 24):
            self._projection_pipeline_24_single_group(
                q_workspace_gm,
                k_workspace_gm,
                v_workspace_gm,
                decay_workspace_gm,
                output_gate_workspace_gm,
                beta_workspace_gm,
                fa_workspace_gm,
                norm_exchange_gm,
                hidden_gm,
                qkv_weight_gm,
                fa_weight_gm,
                fb_weight_gm,
                beta_weight_gm,
                output_gate_weight_gm,
                conv_state_gm,
                conv_state_indices_gm,
                conv_accepted_gm,
                conv_weight_gm,
            )
        else:
            self._projection_pipeline_large(
                out_gm,
                q_workspace_gm,
                k_workspace_gm,
                v_workspace_gm,
                decay_workspace_gm,
                output_gate_workspace_gm,
                beta_workspace_gm,
                fa_workspace_gm,
                norm_exchange_gm,
                hidden_gm,
                qkv_weight_gm,
                fa_weight_gm,
                fb_weight_gm,
                beta_weight_gm,
                output_gate_weight_gm,
                output_norm_weight_gm,
                o_proj_weight_gm,
                a_log_gm,
                dt_bias_gm,
                initial_state_gm,
                replay_u_gm,
                replay_k_gm,
                replay_decay_gm,
                conv_state_gm,
                conv_state_indices_gm,
                conv_accepted_gm,
                conv_weight_gm,
                scale_value,
                lower_bound,
                rms_norm_eps,
            )
        # 投影阶段结果跨组共享，所有组完成发布后才切换到递推和输出阶段。
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        state_row_block = HEAD_DIM
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        # 核组内只给部分核心分配递推任务，输出投影仍按自己的核分工执行。
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = (
                group_idx * RECURRENT_CORES_PER_GROUP + local_idx
                if local_idx < RECURRENT_CORES_PER_GROUP
                else COMPACT_RECURRENT_CORES
                + group_idx * 4
                + local_idx
                - RECURRENT_CORES_PER_GROUP
            )
        recurrent_active = block_idx < recurrent_lanes // 2
        recurrent_stage = RecurrentKDAStage(
            state_row_block,
            self.num_heads,
            state_key_unroll=KDA_STATE_KEY_UNROLL,
            state_update_unroll=KDA_STATE_UPDATE_UNROLL,
        )
        output_gate_stage = OutputGateStage()
        output_projection_stage = TiledOutputProjectionStage(
            self.output_tile_width,
            self.recurrent_wave_rows,
            kc=OUTPUT_PROJ_L0_K * 2
            if self.output_weight_resident
            else OUTPUT_PROJ_L1_K,
            tiles_per_core=self.output_tiles_per_core,
            resident_input=False,
            resident_weight=self.output_weight_resident,
            tile_stride=24 if self.block_num == 24 else 1,
            l0c_depth=2 if self.block_num == 24 else 1,
        )
        if const_expr(self.output_weight_resident):
            output_projection_stage.prefetch_weight(o_proj_weight_gm)
        if recurrent_active:
            recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
            output_gate_stage.load_gamma(output_norm_weight_gm)
        # 按波次推进递推，波次内先发布向量结果，再由 Cube 读取。
        for wave in range(recurrent_wave_count):
            item_start = wave * recurrent_lanes + block_idx * 2 + subblock_idx
            item_count = 1
            if recurrent_active:
                run_recurrent_wave(
                    recurrent_stage,
                    output_gate_stage,
                    q_workspace_gm,
                    k_workspace_gm,
                    v_workspace_gm,
                    decay_workspace_gm,
                    output_gate_workspace_gm,
                    beta_workspace_gm,
                    initial_state_gm,
                    replay_u_gm,
                    replay_k_gm,
                    replay_decay_gm,
                    item_start,
                    item_start + item_count,
                    replay_decay_gm.indices.shape[0],
                    self.seq_len,
                    self.num_heads,
                    state_row_block,
                    scale_value,
                    lower_bound,
                    rms_norm_eps,
                    nb_group_batch=self.recurrent_wave_rows // self.seq_len,
                )
            publish_batch_group_vector_grid_to_cube(3 + wave * 2, 4 + wave * 2)
            output_projection_stage.project(
                out_gm, q_workspace_gm, o_proj_weight_gm, self.num_heads, wave
            )

    @jit
    def _execute_task_pool_s8(
        self,
        out_gm: Tensor,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor,
        fa_workspace_gm: Tensor,
        norm_exchange_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        output_norm_weight_gm: Tensor,
        o_proj_weight_gm: Tensor,
        a_log_gm: Tensor,
        dt_bias_gm: Tensor,
        state_gm: Tensor,
        replay_u_gm: ReplayPool,
        replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        scale_value: float,
        lower_bound: float,
        rms_norm_eps: float,
    ):
        # 从任务池分配S8投影和递推工作。
        self.batch_groups = replay_decay_gm.indices.shape[0] // BATCH_GROUP_SIZE
        self.seq_len = S8
        self.row_count = 128
        self.projection_row_block = 64
        self.recurrent_wave_rows = 64
        # 一个 N384 任务包含三个 N128 数据面板；当每个 batch 组的八个任务
        # 至少能占满启动网格的四分之三时，选择此任务布局。
        n384_task_count = self.batch_groups * 8
        use_n384 = n384_task_count * 4 >= self.block_num * 3
        use_32core_g2_tail = self.batch_groups == 2 and self.block_num == 32

        if use_n384:
            onchip_rewind(reset_sync_id=True)
            self._projection_pipeline_adaptive_n384(
                q_workspace_gm,
                k_workspace_gm,
                v_workspace_gm,
                decay_workspace_gm,
                output_gate_workspace_gm,
                hidden_gm,
                qkv_weight_gm,
                fa_weight_gm,
                fb_weight_gm,
                output_gate_weight_gm,
                conv_state_gm,
                conv_state_indices_gm,
                conv_accepted_gm,
                conv_weight_gm,
            )
            # 在重置通道标识并转入辅助任务前，必须排空 Cube 流水线。
            # 此时 Vector 侧已没有尚未结束的生产者或消费者。
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)
            self._projection_pipeline_adaptive_auxiliary(
                decay_workspace_gm,
                beta_workspace_gm,
                hidden_gm,
                fa_weight_gm,
                fb_weight_gm,
                beta_weight_gm,
            )
        # 两组请求落在 32 核且未选中 N384 时，单独处理尾部任务。
        elif use_32core_g2_tail:
            onchip_rewind(reset_sync_id=True)
            self._projection_pipeline_tail(
                q_workspace_gm,
                k_workspace_gm,
                v_workspace_gm,
                decay_workspace_gm,
                output_gate_workspace_gm,
                beta_workspace_gm,
                hidden_gm,
                qkv_weight_gm,
                fa_weight_gm,
                fb_weight_gm,
                beta_weight_gm,
                output_gate_weight_gm,
                replay_decay_gm,
                conv_state_gm,
                conv_state_indices_gm,
                conv_accepted_gm,
                conv_weight_gm,
            )
        else:
            onchip_rewind(reset_sync_id=True)
            self._projection_pipeline_flat_m128(
                q_workspace_gm,
                k_workspace_gm,
                v_workspace_gm,
                decay_workspace_gm,
                output_gate_workspace_gm,
                beta_workspace_gm,
                hidden_gm,
                qkv_weight_gm,
                fa_weight_gm,
                fb_weight_gm,
                beta_weight_gm,
                output_gate_weight_gm,
                replay_decay_gm,
                conv_state_gm,
                conv_state_indices_gm,
                conv_accepted_gm,
                conv_weight_gm,
            )
        # 任务池投影阶段完成写回后，递推与输出阶段才能按另一种分工读取工作区。
        global_sync_all()
        onchip_rewind(reset_sync_id=True)

        self._run_recurrent_output_stream(
            out_gm,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            decay_workspace_gm,
            output_gate_workspace_gm,
            beta_workspace_gm,
            fa_workspace_gm,
            norm_exchange_gm,
            hidden_gm,
            qkv_weight_gm,
            fa_weight_gm,
            fb_weight_gm,
            beta_weight_gm,
            output_gate_weight_gm,
            output_norm_weight_gm,
            o_proj_weight_gm,
            a_log_gm,
            dt_bias_gm,
            state_gm,
            replay_u_gm,
            replay_k_gm,
            replay_decay_gm,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            scale_value,
            lower_bound,
            rms_norm_eps,
        )

    @jit
    def execute(
        self,
        out_gm: Tensor,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor,
        fa_workspace_gm: Tensor,
        norm_exchange_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        output_norm_weight_gm: Tensor,
        o_proj_weight_gm: Tensor,
        a_log_gm: Tensor,
        dt_bias_gm: Tensor,
        initial_state_gm: Tensor,
        replay_u_gm: ReplayPool,
        replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        scale_value: float,
        lower_bound: float,
        rms_norm_eps: float,
    ):
        # 按当前TP模板衔接投影阶段、递推和输出投影。
        execution_args = (
            out_gm,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            decay_workspace_gm,
            output_gate_workspace_gm,
            beta_workspace_gm,
            fa_workspace_gm,
            norm_exchange_gm,
            hidden_gm,
            qkv_weight_gm,
            fa_weight_gm,
            fb_weight_gm,
            beta_weight_gm,
            output_gate_weight_gm,
            output_norm_weight_gm,
            o_proj_weight_gm,
            a_log_gm,
            dt_bias_gm,
            initial_state_gm,
            replay_u_gm,
            replay_k_gm,
            replay_decay_gm,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            scale_value,
            lower_bound,
            rms_norm_eps,
        )
        # 每组的 QKV 与门控任务都能在一轮内排下且核数足够时，才走紧凑调度。
        batch_groups = replay_decay_gm.indices.shape[0] // BATCH_GROUP_SIZE
        projection_pipeline_panel_tasks = batch_groups * (
            self.qkv_block_count + self.output_gate_block_count
        )
        if (
            const_expr(self.block_num >= 24)
            and projection_pipeline_panel_tasks <= self.block_num
        ):
            self._execute_compact_s8(*execution_args)
        else:
            self._execute_task_pool_s8(*execution_args)


class _S4RecurrentSchedule:
    """共享四行递推与结果发布，由各分片实现输出投影。"""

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
        # 按核分工处理递推结果并完成输出投影。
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


class TP4S4RecurrentOutputSchedule(_S4RecurrentSchedule):
    """在一次内核启动中融合 FP32 U 递推与仅处理有效行的输出投影。"""

    def __init__(self, heads):
        # 为当前分片配置递推或输出阶段的资源。
        self.heads = heads

    @jit
    def project_output(self, out, gated, weight, rows, policy):
        # 将门控后的各头结果投影到隐藏维。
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
    recurrent.load_state(checkpoint_head(initial, batch, head))
    base = batch * 4
    recurrent.prefetch_inputs(
        tile_slice(k, (1, 128), (base, head)),
        tile_slice(q, (1, 128), (base, head)),
        tile_slice(decay, (1, 128), (base, head)),
        tile_slice(v, (1, 128), (base, head)),
        tile_slice(beta, (1, 1), (base, head)),
    )
    # 四个 token 共用同一头的状态，后一行使用前一行更新后的结果。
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


class S4PipelinedRecurrentOutputSchedule(TP4S4RecurrentOutputSchedule):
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
        # 按核分工处理递推结果并完成输出投影。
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
            # 在执行首轮递推前定位该请求的初始检查点，后续 token 复用更新后的状态。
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
        chunk_items = rows // S4 * self.heads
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
            # 先扣除前几轮已发布的块，再对本轮新就绪的块执行输出投影。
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


class TP16S4RecurrentOutputSchedule(_S4RecurrentSchedule):
    """在一次内核启动中融合 FP32 U 递推与仅处理有效行的输出投影。"""

    def __init__(self, heads):
        # 为当前分片配置递推或输出阶段的资源。
        self.heads = heads
        self.tp16_output = S4TP16Output()

    @jit
    def project_output(self, out, gated, weight, rows, policy):
        # 将门控后的各头结果投影到隐藏维。
        self.tp16_output.execute(out, gated, weight, rows, policy)


class _S4AuxiliaryOps:
    """各 TP 共用 Beta 和衰减投影，TP8 单独实现流水调度。"""

    @jit
    def beta_panel(self, beta, x, weight, group, rows, policy):
        # 计算当前行块的beta投影。
        onchip_rewind(reset_sync_id=True)
        stage = S4BetaProjectionStage(rows, self.beta_width)
        stage.weight_l2_cache_ctl = policy
        hidden = tile_slice(
            x, make_tiler((rows, x.shape[1]), alignment=(16, 16)), (group, 0)
        )
        target = tile_slice(
            beta, make_tiler((rows, self.beta_width), alignment=(16, 16)), (group, 0)
        )
        stage.project_to_gm(hidden, weight, target, 0, x.shape[1] // PROJ_TILE_K)
        vec_sync_all()

    @jit
    def decay_panel(self, decay, x, wa, wb, group, rows, policy):
        # 计算当前行块的衰减投影。
        onchip_rewind(reset_sync_id=True)
        stage = S4ProjectionStage(rows)
        stage.weight_l2_cache_ctl = policy
        low_rank = S4LowRankStage(stage, self.heads)
        low_rank.project(
            tile_slice(
                decay,
                make_tiler((rows, self.heads * HEAD_DIM), alignment=(16, 16)),
                (group, 0),
            ),
            tile_slice(
                x, make_tiler((rows, x.shape[1]), alignment=(16, 16)), (group, 0)
            ),
            wa,
            wb,
            x.shape[1] // PROJ_TILE_K,
            get_subblock_id(),
        )
        vec_sync_all()

    @jit
    def execute(self, decay, beta, fa, x, wa, wb, wbeta, rows, policy):
        # 分配beta和衰减分支的辅助投影任务。
        for group in range(get_block_idx(), x.shape[0] // rows, get_block_num()):
            self.beta_panel(beta, x, wbeta, group, rows, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        for group in range(get_block_idx(), x.shape[0] // rows, get_block_num()):
            self.decay_panel(decay, x, wa, wb, group, rows, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)


class TP4S4AuxiliarySchedule(_S4AuxiliaryOps):
    """计算 Beta 并融合 Fa/Fb，避免 beta 重排和 Fa 经 GM 中转。"""

    def __init__(self, heads):
        # 按分片头数配置辅助投影。
        self.heads = heads
        self.beta_width = 32


class S4ProjectionPipelineOps(_QKVTaskOps):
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
        conv_weight,
        rows,
        width,
        policy,
        qkv_only=False,
    ):
        # 按行块和列块分配主投影工作。
        self.main_rows = rows
        self.num_heads = self.heads
        groups = x.shape[0] // rows
        subblock = get_subblock_id()
        # 列宽决定一个任务负责几个头，行组数在三种路径中保持不变。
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
                    conv_weight,
                    group,
                    head,
                    rows,
                    policy,
                )
        # N256 将相邻两头配对，每一半都要独立预取三行历史。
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
                convolution = ConvRow(4, rows // 2, 128)
                batches = rows // 8
                history = Buffer(
                    MemLoc.UB, dtypes.bfloat16, make_layout((32 * 3 * HEAD_DIM,))
                ).view(batches * 3, HEAD_DIM)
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
                    conv_weight,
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
                    tile_slice(
                        convolution.conv_weights_ub,
                        (CONV_KERNEL_SIZE, HEAD_DIM),
                        (0, 0),
                    ),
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
                    conv_weight,
                    macro,
                    first,
                    batches,
                    1,
                )
                # 等待历史和权重搬入完成，再把两路累加结果分别送入卷积。
                vec_sync_all()
                projection.acquire_result1()
                self._consume_n384_panel(
                    projection,
                    convolution,
                    history,
                    tile_slice(
                        convolution.conv_weights_ub,
                        (CONV_KERNEL_SIZE, HEAD_DIM),
                        (1, 0),
                    ),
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
            # N384 每次生成三个头宽，按列组在 QKV 和门控权重间切换。
            for task in range(get_block_idx(), count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = N384ProjectionStage(rows, 0, 0)
                projection.weight_l2_cache_ctl = policy
                convolution = ConvRow(4, rows // 2, 64)
                batches = rows // 8
                history = Buffer(
                    MemLoc.UB, dtypes.bfloat16, make_layout((16 * 3 * HEAD_DIM,))
                ).view(batches * 3, HEAD_DIM)
                if macro < self.heads:
                    projection.matmul_hidden3(
                        x, wqkv, group, macro, x.shape[1] // PROJ_TILE_K
                    )
                else:
                    projection.matmul_hidden3(
                        x, wz, group, macro - self.heads, x.shape[1] // PROJ_TILE_K
                    )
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
                    conv_weight,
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
        conv_weight,
        group,
        macro,
        first,
        batches,
        subblock,
    ):
        # 复用一个元数据槽位，避免 S4 的 M 维容纳两倍 batch 时，
        # 将 S8 三个数据面板对应的历史缓存分配扩大一倍。
        self._prefetch_n384_panel(
            convolution,
            history,
            conv,
            indices,
            accepted,
            conv_weight,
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
            tile_slice(
                convolution.conv_weights_ub, (CONV_KERNEL_SIZE, HEAD_DIM), (0, 0)
            ),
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
            convolution,
            history,
            conv,
            indices,
            accepted,
            conv_weight,
            macro,
            first,
            batches,
            1,
        )
        # 等当前子核准备好历史和权重，再消费对应的投影结果。
        vec_sync_all()
        projection.acquire_result1()
        self._consume_n384_panel(
            projection,
            convolution,
            history,
            tile_slice(
                convolution.conv_weights_ub, (CONV_KERNEL_SIZE, HEAD_DIM), (1, 0)
            ),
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
            convolution,
            history,
            conv,
            indices,
            accepted,
            conv_weight,
            macro,
            first,
            batches,
            2,
        )
        vec_sync_all()
        projection.acquire_result2()
        self._consume_n384_panel(
            projection,
            convolution,
            history,
            tile_slice(
                convolution.conv_weights_ub, (CONV_KERNEL_SIZE, HEAD_DIM), (2, 0)
            ),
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
        conv_weight,
        group,
        head,
        rows,
        policy,
    ):
        # 处理当前头宽分块及其对应的卷积历史。
        onchip_rewind(reset_sync_id=True)
        projection = S4ProjectionStage(rows)
        projection.weight_l2_cache_ctl = policy
        convolution = ConvRow(4, rows // 2, 64)
        hidden = tile_slice(
            x, make_tiler((rows, x.shape[1]), alignment=(16, 16)), (group, 0)
        )
        tile = make_tiler((rows, self.heads * HEAD_DIM), alignment=(16, 16))
        # 将列位置映射到投影类型和头号，卷积只处理 Q、K、V 三个区间。
        self._run_qkvg_task(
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
            conv_weight,
            0 if head < 3 * self.heads else 1,
            head if head < 3 * self.heads else head - 3 * self.heads,
            group * (rows // 4),
            rows // 4,
            get_subblock_id(),
            x.shape[1] // PROJ_TILE_K,
            fixed_history=True,
        )


class TP8S4AuxiliarySchedule(_S4AuxiliaryOps):
    """计算 Beta 并融合 Fa/Fb，避免 beta 重排和 Fa 经 GM 中转。"""

    def __init__(self, heads, pipelined=False):
        # 按分片头数配置辅助投影。
        self.heads = heads
        self.beta_width = 16
        self.pipelined = pipelined

    @jit
    def split_decay(self, decay, beta, fa, x, wa, wb, wbeta, rows, policy):
        """让 Beta 与 Fa 共用任务池，再按行组与 head 分散 Fb。"""
        groups = x.shape[0] // rows
        rank = get_block_idx()
        if const_expr(self.pipelined):
            qkv_groups = x.shape[0] // PROJ_TILE_M
            offset = (qkv_groups * self.heads) % get_block_num()
            rank = (rank - offset + get_block_num()) % get_block_num()
        for task in range(rank, 2 * groups, get_block_num()):
            # 每个行组先分配一个 beta 任务，之后的任务用于低秩中间结果。
            if task < groups:
                self.beta_panel(beta, x, wbeta, task, rows, policy)
            else:
                group = task - groups
                onchip_rewind(reset_sync_id=True)
                stage = S4ProjectionStage(rows)
                stage.weight_l2_cache_ctl = policy
                hidden = tile_slice(
                    x, make_tiler((rows, x.shape[1]), alignment=(16, 16)), (group, 0)
                )
                stage.project_to_gm(
                    hidden,
                    wa,
                    tile_slice(
                        fa, make_tiler((rows, HEAD_DIM), alignment=(16, 16)), (group, 0)
                    ),
                    0,
                    x.shape[1] // PROJ_TILE_K,
                )
                cube_sync_all()
                vec_sync_all()
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        # 第二级低秩投影按行组和头号展开，多个头可共用同一行组的 Fa。
        for task in range(get_block_idx(), groups * self.heads, get_block_num()):
            group = task // self.heads
            head = task % self.heads
            onchip_rewind(reset_sync_id=True)
            stage = S4ProjectionStage(rows)
            panels = LowRankDecayStage(stage, self.heads)
            fa_l1, fb_l1 = panels.fa_l1, panels.fb_l1
            mem_copy(
                fa_l1,
                tile_slice(
                    fa, make_tiler((rows, HEAD_DIM), alignment=(16, 16)), (group, 0)
                ),
            )
            copy_weight_with_policy(
                fb_l1, tile_slice(wb, (HEAD_DIM, HEAD_DIM), (head, 0)), policy
            )
            stage.matmul_resident(fa_l1, fb_l1)
            stage.publish_result(
                tile_slice(
                    decay,
                    make_tiler((rows, HEAD_DIM), alignment=(16, 16)),
                    (group, head),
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
        elif (
            get_block_num() == 32
            and rows == PROJ_TILE_M
            and x.shape[0] >= 2 * PROJ_TILE_M
        ):
            self.split_decay(decay, beta, fa, x, wa, wb, wbeta, rows, policy)
        else:
            self.execute_fused(decay, beta, x, wa, wb, wbeta, rows, policy)

    @jit
    def execute_fused(self, decay, beta, x, wa, wb, wbeta, rows, policy):
        # 在同一阶段完成辅助投影并交付结果。
        for group in range(get_block_idx(), x.shape[0] // rows, get_block_num()):
            self.beta_panel(beta, x, wbeta, group, rows, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        for group in range(get_block_idx(), x.shape[0] // rows, get_block_num()):
            self.decay_panel(decay, x, wa, wb, group, rows, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)


class TP16S4AuxiliarySchedule(_S4AuxiliaryOps):
    """计算 Beta 并融合 Fa/Fb，避免 beta 重排和 Fa 经 GM 中转。"""

    def __init__(self, heads):
        # 按分片头数配置辅助投影。
        self.heads = heads
        self.beta_width = 16


# S4 延迟门控每条通道缓存的任务数、对应原始行数及投影就绪标志。
S4_ITEMS_PER_LANE = 6
S4_RAW_ROWS = S4_ITEMS_PER_LANE * S4
S4_GATE_READY_FLAG = 6


class _S4StagedPipeline:
    """三个阶段对象由各 TP 创建，统一维护阶段间的同步边界。"""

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
        replay_u,
        replay_k,
        replay_decay,
        conv,
        indices,
        accepted,
        wc,
        scale,
        lower,
        eps,
        rows,
        width,
        policy,
        output_rows,
    ):
        # 按当前TP模板衔接投影阶段、递推和输出投影。
        self.main.main(
            q, k, v, gate, x, wqkv, wz, conv, indices, accepted, wc, rows, width, policy
        )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.auxiliary.execute(decay, beta, fa, x, wa, wb, wbeta, output_rows, policy)
        self.recurrent_output.execute(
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
            output_rows,
            policy,
        )


class _TPProjectionConfig:
    """由分片头数、行数和列宽构造主投影配置。"""

    def __init__(self, heads, rows, width):
        # 根据分片头数和调度配置确定投影分组及行容量。
        config = Schedule(
            main_rows=rows,
            main_width=width,
            ragged_main=width == 256,
            split_fb=True,
            ragged_output=True,
        )
        super().__init__(heads, rows, 32, 64, config)
        self.heads = heads
        self.projection_groups = 4 * heads // 3
        self.row_capacity = rows


class TP4ProjectionScheduleOps(_TPProjectionConfig, ProjectionPipelineOps, TP4Schedule):
    """为两种投影调度共用构造逻辑和 Conv 预取操作。"""


class TP4S4ProjectionSchedule(S4ProjectionPipelineOps, TP4ProjectionScheduleOps):
    """仅处理有效行的 S4 QKV/Conv 融合，复用当前 PA 数据面板消费逻辑。"""

    def __init__(self, heads):
        # 为主投影设置S4序列长度。
        super().__init__(heads, 128, 384)
        self.seq_len = S4


class TP4S4MultiCoreSchedule(_S4StagedPipeline):
    """通用 S4 融合，支持 TP4/8/16 和 8/16/24/28/32 AIC。"""

    def __init__(self, heads):
        # 绑定主投影、辅助投影及递推输出三个阶段。
        self.main = TP4S4ProjectionSchedule(heads)
        self.auxiliary = TP4S4AuxiliarySchedule(heads)
        self.recurrent_output = TP4S4RecurrentOutputSchedule(heads)


class S4GateProjection(DelayedGateProjection):
    """仅计算逻辑有效 M48/M64 行的 Z 投影，不分配仅用于类型转换的 Vector 缓冲区。"""

    matmul_hidden = S4ProjectionStage.matmul_hidden
    accumulate_panel = S4ProjectionStage.accumulate_panel


class S4DelayedGateSchedule:
    """TP4 模型 batch 为 3/4、使用 32 AIC 时，在 UB 中重叠执行 Z 投影与递推。"""

    def __init__(self):
        # 配置延后执行的门控投影及其窗口资源。
        self.main = TP4S4ProjectionSchedule(TP4_HEADS)
        self.auxiliary = TP4S4AuxiliarySchedule(TP4_HEADS)
        self.recurrent_output = TP4S4RecurrentOutputSchedule(TP4_HEADS)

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
        replay_u,
        replay_k,
        replay_decay,
        conv,
        indices,
        accepted,
        wc,
        scale,
        lower,
        eps,
        rows,
        width,
        policy,
        output_rows,
    ):
        # 将门控投影延后，与主投影和递推分阶段执行。
        self.main.main(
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
            qkv_only=True,
        )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.auxiliary.execute(decay, beta, fa, x, wa, wb, wbeta, output_rows, policy)
        # Cube 生成 Z 时，配对 Vector 引擎保留 KDA 的 FP32 原始输出。
        # B12/B16、N24 时，每个 AIV 最多处理六个任务，即 24 行。
        projection = S4GateProjection(x.shape[0], 0, 4, row_capacity=64)
        # 将 Z 投影按头分给 Cube，向量侧在同一阶段准备递推结果。
        for head in range(get_block_idx(), TP4_HEADS, get_block_num()):
            projection.project_to_gm(
                x,
                wz,
                gate[None, head * 128 : (head + 1) * 128],
                head,
                x.shape[1] // PROJ_TILE_K,
            )
        raw = Buffer(MemLoc.UB, dtypes.float32, make_layout((S4_RAW_ROWS, 128)))
        recurrent = RecurrentStage(128, TP4_HEADS, Schedule(state_load_l2_cache_ctl=4))
        output_gate = OutputGateStage()
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        context = RawRecurrentContext(
            q,
            k,
            v,
            decay,
            beta,
            initial,
            replay_u,
            replay_k,
            replay_decay,
            scale,
            lower,
        )
        first = get_block_idx() * 2 + get_subblock_id()
        for item in range(first, replay_u.indices.shape[0] * TP4_HEADS, 64):
            run_s4_raw_item(
                recurrent, context, item // TP4_HEADS, item % TP4_HEADS, raw, item
            )
        # 配对 Vector 加载门控数据前，先完成全部 Cube Z 写入。
        # 这些标志仅用于 S4 分支，不改变 S8 的同步协议。
        cube_sync_block_arrive(PIPE.FIXPIPE, S4_GATE_READY_FLAG, mode=0)
        # 用块间信号衔接投影和门控阶段，避免读取尚未写完的 Z。
        cube_sync_block_wait(PIPE.S, S4_GATE_READY_FLAG, mode=0)
        cube_sync_block_arrive(PIPE.FIXPIPE, 7, mode=2)
        vec_sync_block_wait(PIPE.S, 7, mode=2)
        for item in range(first, replay_u.indices.shape[0] * TP4_HEADS, 64):
            batch = item // TP4_HEADS
            head = item % TP4_HEADS
            output_gate.issue_gate(tile_slice(gate, (1, 128), (batch * 4, head)))
            # 每个任务连续处理四个 token，最后一个 token 无需再预取下一行。
            for token in range(4):
                if token + 1 < 4:
                    output_gate.issue_gate(
                        tile_slice(gate, (1, 128), (batch * 4 + token + 1, head))
                    )
                output_gate.apply_and_store(
                    tile_slice(q, (1, 128), (batch * 4 + token, head)),
                    eps,
                    tile_slice(raw, (1, 128), (item // 64 * 4 + token, 0)),
                )
        publish_vector_grid_to_cube(3, 4, ack_flag=5)
        onchip_rewind(reset_sync_id=True)
        self.recurrent_output.project_output(out, q, wo, output_rows, policy)
        global_sync_all()


class TP8ProjectionScheduleOps(_TPProjectionConfig, ProjectionPipelineOps, TP8Schedule):
    """为两种投影调度共用构造逻辑和 Conv 预取操作。"""


class TP8S4ProjectionSchedule(S4ProjectionPipelineOps, TP8ProjectionScheduleOps):
    """仅处理有效行的 S4 QKV/Conv 融合，复用当前 PA 数据面板消费逻辑。"""

    def __init__(self, heads):
        # 为主投影设置S4序列长度。
        super().__init__(heads, 128, 384)
        self.seq_len = S4


class TP8S4MultiCoreSchedule(_S4StagedPipeline):
    """通用 S4 融合，支持 TP4/8/16 和 8/16/24/28/32 AIC。"""

    def __init__(self, heads, pipelined=False):
        # 绑定主投影、辅助投影及递推输出三个阶段。
        self.main = TP8S4ProjectionSchedule(heads)
        self.auxiliary = TP8S4AuxiliarySchedule(heads, pipelined=pipelined)
        self.recurrent_output = (
            S4PipelinedRecurrentOutputSchedule(heads)
            if pipelined
            else TP4S4RecurrentOutputSchedule(heads)
        )


class S4ParallelSchedule:
    """TP8、B8/B16、32 AIC：30 个 QKV/Z 执行核，另两个核分别计算 beta 和融合的 Fa/Fb。"""

    def __init__(self):
        # 绑定当前TP分片的计算阶段与调度参数。
        self.main = TP8S4ProjectionSchedule(TP8_HEADS)
        self.auxiliary = TP8S4AuxiliarySchedule(TP8_HEADS)
        self.recurrent_output = TP4S4RecurrentOutputSchedule(TP8_HEADS)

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
        replay_u,
        replay_k,
        replay_decay,
        conv,
        indices,
        accepted,
        wc,
        scale,
        lower,
        eps,
        rows,
        width,
        policy,
        output_rows,
    ):
        # 按当前TP模板衔接投影阶段、递推和输出投影。
        if get_block_idx() < 30:
            for head in range(get_block_idx(), 48, 30):
                self.main.panel(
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
                    0,
                    head,
                    rows,
                    policy,
                )
        cube_sync_all()
        vec_sync_all()
        if get_block_idx() == 30:
            self.auxiliary.beta_panel(beta, x, wbeta, 0, rows, policy)
        if get_block_idx() == 31:
            self.auxiliary.decay_panel(decay, x, wa, wb, 0, rows, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.recurrent_output.execute(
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
            output_rows,
            policy,
        )


class TP16Schedule(_TPConfig, TP16GridSchedule):
    """沿用公共执行流程，具体资源由子类配置。"""


class TP16ProjectionScheduleOps(
    _TPProjectionConfig, ProjectionPipelineOps, TP16Schedule
):
    """为两种投影调度共用构造逻辑和 Conv 预取操作。"""


class TP16S4ProjectionSchedule(S4ProjectionPipelineOps, TP16ProjectionScheduleOps):
    """仅处理有效行的 S4 QKV/Conv 融合，复用当前 PA 数据面板消费逻辑。"""

    def __init__(self, heads):
        # 为主投影设置S4序列长度。
        super().__init__(heads, 128, 384)
        self.seq_len = S4


class TP16S4MultiCoreSchedule(_S4StagedPipeline):
    """通用 S4 融合，支持 TP4/8/16 和 8/16/24/28/32 AIC。"""

    def __init__(self, heads):
        # 绑定主投影、辅助投影及递推输出三个阶段。
        self.main = TP16S4ProjectionSchedule(heads)
        self.auxiliary = TP16S4AuxiliarySchedule(heads)
        self.recurrent_output = TP16S4RecurrentOutputSchedule(heads)
