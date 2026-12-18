# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""检查点状态的分行回放和写回。"""

# 显式传递 Tensor 操作数，保持内核 ABI 和 DSL 的词法顺序。
# 硬件阶段以及同步、搬运顺序采用固定展开；
# 提取辅助函数会改变 DSL 降级过程或已测得的内核性能。

from __future__ import annotations

from typing import NamedTuple

from cannbotdsl import MemLoc, Tensor, dtypes, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import (
    UnpackMode,
    update_mask,
    vcast,
    vload,
    vload_broadcast,
    vload_unpack,
    vmadd,
    vmul,
    vstore,
)
from cannbotdsl.ops.sync import onchip_rewind
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import from_tensor, idx2crd, tile_slice

# 模型与向量计算维度
TILE = 128
VL = 64

# 状态更新与批次调度
KDA_STATE_UPDATE_UNROLL = 4
SMALL_BATCH_HEAD_LIMIT = 16
MEDIUM_BATCH_HEAD_LIMIT = 32
SMALL_BATCH_ROW_BLOCK = 32


class _CheckpointPool(NamedTuple):
    data: Tensor
    indices: Tensor
    stride0: int


@jit
def _checkpoint_head(pool, batch, head):
    slot = dtypes.int64(pool.indices[batch])
    begin = slot * pool.stride0 + head * TILE * TILE
    return pool.data[begin : begin + TILE * TILE,].view(TILE, TILE)


class ReplayPool(NamedTuple):
    """将 PA 存储展平，并保留独立的元素步长和逻辑 batch 映射。"""

    data: Tensor
    indices: Tensor
    stride0: int
    heads: int
    capacity: int


@jit
def replay_head(pool, batch, head):
    slot = dtypes.int64(pool.indices[batch])
    begin = slot * pool.stride0 + head * pool.capacity * TILE
    return pool.data[begin : begin + pool.capacity * TILE,].view(pool.capacity, TILE)


class CommitRecurrentKDAStage:
    """为每个 batch/head 检查点回放已接受的 token 序列。"""

    def __init__(self):
        self.state_current = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((TILE, TILE))
        )
        # 当前 head 回放已接受 token 序列时，配对调度将下一个状态块保留在 UB 中。
        # 状态块形状与 B、N、S 无关；
        # 只有调度器依据运行时形状分配任务。
        self.state_next = Buffer(MemLoc.UB, dtypes.float32, make_layout((TILE, TILE)))
        self.replay_u = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, TILE)), depth=2
        )
        self.replay_k = RingBuffer(
            MemLoc.UB, dtypes.float16, make_layout((1, TILE)), depth=2
        )
        self.replay_decay = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, TILE)), depth=2
        )
        self.u_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))

    @jit
    def prefetch_record(
        self,
        replay_u_gm: ReplayPool,
        replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool,
        batch_index,
        token,
        value_head,
        row_index,
        active_rows: int,
    ):
        replay_u = self.replay_u.next_write()
        if active_rows < TILE:
            replay_u = from_tensor(
                replay_u, offset=0, layout=make_layout((1, active_rows))
            )
        mem_copy(
            replay_u,
            tile_slice(
                replay_head(replay_u_gm, batch_index, value_head),
                (1, active_rows),
                (token, row_index),
            ),
        )
        mem_copy(
            self.replay_k.next_write(),
            tile_slice(
                replay_head(replay_k_gm, batch_index, value_head), (1, TILE), (token, 0)
            ),
        )
        mem_copy(
            self.replay_decay.next_write(),
            tile_slice(
                replay_head(replay_decay_gm, batch_index, value_head),
                (1, TILE),
                (token, 0),
            ),
        )

    @jit
    def apply_current_record(self, state, active_rows: int):
        replay_u = self.replay_u.next_read()
        replay_k = self.replay_k.next_read()
        replay_decay = self.replay_decay.next_read()
        # 保留独立的 U 暂存阶段和深度为 2 的记录流水线。
        # PA 状态接口中的 U 已经是 FP32，本阶段直接复制，不做量化。
        with vf(mode="simd"):
            for segment in range((active_rows + VL - 1) // VL):
                offset = segment * VL
                segment_rows = active_rows - offset
                segment_mask, _ = update_mask(segment_rows, elem_bits=32)
                update = vload(replay_u, offset)
                vstore(self.u_fp32, offset, update, segment_mask)

        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            key_pre_packed = vload_unpack(
                replay_k, 0, unpack_mode=UnpackMode.B16_TO_B32
            )
            key_post_packed = vload_unpack(
                replay_k, VL, unpack_mode=UnpackMode.B16_TO_B32
            )
            key_pre = vcast(key_pre_packed, dtypes.float32, mask=full)
            key_post = vcast(key_post_packed, dtypes.float32, mask=full)
            decay_pre = vload(replay_decay, 0)
            decay_post = vload(replay_decay, VL)
            for row in dsl_range(0, active_rows, 1, unroll=KDA_STATE_UPDATE_UNROLL):
                offset = row * TILE
                u_row = vload_broadcast(self.u_fp32, row)
                state_pre = vload(state, offset)
                state_post = vload(state, offset + VL)
                state_pre = vmul(state_pre, decay_pre, mask=full)
                state_post = vmul(state_post, decay_post, mask=full)
                state_pre = vmadd(u_row, key_pre, state_pre, mask=full)
                state_post = vmadd(u_row, key_post, state_post, mask=full)
                vstore(state, offset, state_pre, full)
                vstore(state, offset + VL, state_post, full)

    @jit
    def execute_item(
        self,
        state_gm,
        replay_u_gm: ReplayPool,
        replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool,
        accepted_gm: Tensor,
        item,
        batch_size,
        num_heads,
        sequence_length,
        row_index,
        active_rows: int,
    ):
        batch_index, value_head = idx2crd(item, [batch_size, num_heads])
        accepted = dtypes.int64(accepted_gm[batch_index])
        if accepted > 0:
            state = self.state_current
            if active_rows < TILE:
                state = from_tensor(
                    self.state_current,
                    offset=0,
                    layout=make_layout((active_rows, TILE)),
                )
            state_tile = tile_slice(
                _checkpoint_head(state_gm, batch_index, value_head),
                (active_rows, TILE),
                (row_index, 0),
            )
            mem_copy(state, state_tile)
            self.prefetch_record(
                replay_u_gm,
                replay_k_gm,
                replay_decay_gm,
                batch_index,
                0,
                value_head,
                row_index,
                active_rows,
            )
            for token in range(sequence_length):
                if token < accepted:
                    if token + 1 < accepted:
                        self.prefetch_record(
                            replay_u_gm,
                            replay_k_gm,
                            replay_decay_gm,
                            batch_index,
                            token + 1,
                            value_head,
                            row_index,
                            active_rows,
                        )
                    self.apply_current_record(state, active_rows)
            mem_copy(state_tile, state)

    @jit
    def execute_pair(
        self,
        state_gm,
        replay_u_gm: ReplayPool,
        replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool,
        accepted_gm: Tensor,
        current_item,
        next_item,
        batch_size,
        num_heads,
        sequence_length,
        next_row_index,
        next_active_rows: int,
    ):
        """通过同一个 UB 双缓冲依次处理两个互不重叠的状态块。"""
        current_batch, current_head = idx2crd(current_item, [batch_size, num_heads])
        next_batch, next_head = idx2crd(next_item, [batch_size, num_heads])
        current_accepted = dtypes.int64(accepted_gm[current_batch])
        next_accepted = dtypes.int64(accepted_gm[next_batch])
        current_state_tile = tile_slice(
            _checkpoint_head(state_gm, current_batch, current_head),
            (TILE, TILE),
            (0, 0),
        )
        next_state_tile = tile_slice(
            _checkpoint_head(state_gm, next_batch, next_head),
            (next_active_rows, TILE),
            (next_row_index, 0),
        )
        next_state = self.state_next
        if next_active_rows < TILE:
            next_state = from_tensor(
                self.state_next, offset=0, layout=make_layout((next_active_rows, TILE))
            )

        if current_accepted > 0:
            mem_copy(self.state_current, current_state_tile)
            self.prefetch_record(
                replay_u_gm,
                replay_k_gm,
                replay_decay_gm,
                current_batch,
                0,
                current_head,
                0,
                TILE,
            )
            for token in range(sequence_length):
                if token < current_accepted:
                    if token + 1 < current_accepted:
                        self.prefetch_record(
                            replay_u_gm,
                            replay_k_gm,
                            replay_decay_gm,
                            current_batch,
                            token + 1,
                            current_head,
                            0,
                            TILE,
                        )
                    elif next_accepted > 0:
                        mem_copy(next_state, next_state_tile)
                        self.prefetch_record(
                            replay_u_gm,
                            replay_k_gm,
                            replay_decay_gm,
                            next_batch,
                            0,
                            next_head,
                            next_row_index,
                            next_active_rows,
                        )
                    self.apply_current_record(self.state_current, TILE)
            mem_copy(current_state_tile, self.state_current)

        if next_accepted > 0:
            if current_accepted == 0:
                mem_copy(next_state, next_state_tile)
                self.prefetch_record(
                    replay_u_gm,
                    replay_k_gm,
                    replay_decay_gm,
                    next_batch,
                    0,
                    next_head,
                    next_row_index,
                    next_active_rows,
                )
            for token in range(sequence_length):
                if token < next_accepted:
                    if token + 1 < next_accepted:
                        self.prefetch_record(
                            replay_u_gm,
                            replay_k_gm,
                            replay_decay_gm,
                            next_batch,
                            token + 1,
                            next_head,
                            next_row_index,
                            next_active_rows,
                        )
                    self.apply_current_record(next_state, next_active_rows)
            mem_copy(next_state_tile, next_state)

    @jit
    def execute_row_blocks(
        self,
        state_gm,
        replay_u_gm: ReplayPool,
        replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool,
        accepted_gm: Tensor,
        row_block: int,
    ):
        batch_size = accepted_gm.shape[0]
        num_heads = replay_u_gm.heads
        sequence_length = replay_u_gm.capacity
        row_blocks = TILE // row_block
        total_items = batch_size * num_heads * row_blocks
        block_idx = get_block_idx()
        aiv_block_count = get_block_num()
        for work_item in range(block_idx, total_items, aiv_block_count):
            item = work_item // row_blocks
            row_index = work_item - item * row_blocks
            self.execute_item(
                state_gm,
                replay_u_gm,
                replay_k_gm,
                replay_decay_gm,
                accepted_gm,
                item,
                batch_size,
                num_heads,
                sequence_length,
                row_index,
                row_block,
            )

    @jit
    def execute_minimal_split(
        self,
        state_gm,
        replay_u_gm: ReplayPool,
        replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool,
        accepted_gm: Tensor,
    ):
        batch_size = accepted_gm.shape[0]
        num_heads = replay_u_gm.heads
        sequence_length = replay_u_gm.capacity
        block_idx = get_block_idx()
        aiv_block_count = get_block_num()
        batch_heads = batch_size * num_heads
        total_half_rows = 2 * batch_heads
        base_half_rows = total_half_rows // aiv_block_count
        extra_cores = total_half_rows - base_half_rows * aiv_block_count
        base_full_heads = base_half_rows // 2
        extra_full_heads = (base_half_rows + 1) // 2
        extra_full_delta = extra_full_heads - base_full_heads
        full_head_count = base_full_heads
        if block_idx < extra_cores:
            full_head_count = extra_full_heads
        prefix_extra = block_idx if block_idx < extra_cores else extra_cores
        full_head_start = block_idx * base_full_heads + prefix_extra * extra_full_delta

        for full_offset in range(full_head_count):
            self.execute_item(
                state_gm,
                replay_u_gm,
                replay_k_gm,
                replay_decay_gm,
                accepted_gm,
                full_head_start + full_offset,
                batch_size,
                num_heads,
                sequence_length,
                0,
                TILE,
            )

        full_heads = aiv_block_count * base_full_heads + extra_cores * extra_full_delta
        if base_half_rows % 2 == 0 and block_idx < extra_cores:
            self.execute_item(
                state_gm,
                replay_u_gm,
                replay_k_gm,
                replay_decay_gm,
                accepted_gm,
                full_heads + block_idx // 2,
                batch_size,
                num_heads,
                sequence_length,
                block_idx % 2,
                VL,
            )
        if base_half_rows % 2 == 1 and block_idx >= extra_cores:
            half_rank = block_idx - extra_cores
            self.execute_item(
                state_gm,
                replay_u_gm,
                replay_k_gm,
                replay_decay_gm,
                accepted_gm,
                full_heads + half_rank // 2,
                batch_size,
                num_heads,
                sequence_length,
                half_rank % 2,
                VL,
            )

    @jit
    def execute_paired(
        self,
        state_gm,
        replay_u_gm: ReplayPool,
        replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool,
        accepted_gm: Tensor,
    ):
        """head 数较大且为偶数时，组合完整 head 与半个 head 的任务。

        此映射推广自原有的 B16/N6 调度：AIV 并行度较低时，每个执行单元
        处理多对完整 head；并行度较高时，每个执行单元处理一个完整 head，
        再处理第二个 head 的一半。
        """
        batch_size = accepted_gm.shape[0]
        num_heads = replay_u_gm.heads
        sequence_length = replay_u_gm.capacity
        batch_heads = batch_size * num_heads
        block_idx = get_block_idx()
        aiv_block_count = get_block_num()

        # 当启动网格为每个 head 分配一个执行单元时，不再额外构造第二个任务。
        # 这是动态 B*N 较小时的尾部处理路径。
        if aiv_block_count >= batch_heads:
            if block_idx < batch_heads:
                self.execute_item(
                    state_gm,
                    replay_u_gm,
                    replay_k_gm,
                    replay_decay_gm,
                    accepted_gm,
                    block_idx,
                    batch_size,
                    num_heads,
                    sequence_length,
                    0,
                    TILE,
                )
        elif aiv_block_count <= batch_heads // 2:
            # 每个执行单元依次处理一对或多对完整 head。
            for pair_index in range(block_idx, batch_heads // 2, aiv_block_count):
                self.execute_pair(
                    state_gm,
                    replay_u_gm,
                    replay_k_gm,
                    replay_decay_gm,
                    accepted_gm,
                    2 * pair_index,
                    2 * pair_index + 1,
                    batch_size,
                    num_heads,
                    sequence_length,
                    0,
                    TILE,
                )
        elif 3 * aiv_block_count <= 2 * batch_heads:
            # 此处采用互不重叠的整行/半行拆分调度。前 pair_lanes 个执行单元
            # 各处理两个完整 head；其余执行单元各处理一个完整 head，
            # 再通过 state_next 处理剩余 head 的一半。
            pair_lanes = 2 * batch_heads - 3 * aiv_block_count
            if block_idx < pair_lanes:
                self.execute_pair(
                    state_gm,
                    replay_u_gm,
                    replay_k_gm,
                    replay_decay_gm,
                    accepted_gm,
                    2 * block_idx,
                    2 * block_idx + 1,
                    batch_size,
                    num_heads,
                    sequence_length,
                    0,
                    TILE,
                )
            else:
                split_rank = block_idx - pair_lanes
                remaining_lanes = aiv_block_count - pair_lanes
                current_start = 2 * pair_lanes
                self.execute_pair(
                    state_gm,
                    replay_u_gm,
                    replay_k_gm,
                    replay_decay_gm,
                    accepted_gm,
                    current_start + split_rank,
                    current_start + remaining_lanes + split_rank // 2,
                    batch_size,
                    num_heads,
                    sequence_length,
                    split_rank % 2,
                    VL,
                )
        else:
            # 只剩少量尾部任务时，配对处理完整 head，避免拆分状态块。
            # 这样既能保证任务不会越界，
            # 也能在 B=7、N=6 等形状下继续使用 UB 双缓冲。
            pair_lanes = batch_heads - aiv_block_count
            if block_idx < pair_lanes:
                self.execute_pair(
                    state_gm,
                    replay_u_gm,
                    replay_k_gm,
                    replay_decay_gm,
                    accepted_gm,
                    2 * block_idx,
                    2 * block_idx + 1,
                    batch_size,
                    num_heads,
                    sequence_length,
                    0,
                    TILE,
                )
            else:
                self.execute_item(
                    state_gm,
                    replay_u_gm,
                    replay_k_gm,
                    replay_decay_gm,
                    accepted_gm,
                    2 * pair_lanes + block_idx - pair_lanes,
                    batch_size,
                    num_heads,
                    sequence_length,
                    0,
                    TILE,
                )

    @jit
    def execute(
        self,
        state_gm,
        replay_u_gm: ReplayPool,
        replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool,
        accepted_gm: Tensor,
    ):
        batch_heads = accepted_gm.shape[0] * replay_u_gm.heads
        onchip_rewind(reset_sync_id=True)
        if batch_heads <= SMALL_BATCH_HEAD_LIMIT:
            self.execute_row_blocks(
                state_gm,
                replay_u_gm,
                replay_k_gm,
                replay_decay_gm,
                accepted_gm,
                SMALL_BATCH_ROW_BLOCK,
            )
        elif batch_heads <= MEDIUM_BATCH_HEAD_LIMIT:
            self.execute_row_blocks(
                state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, accepted_gm, VL
            )
        else:
            if batch_heads % 2 == 0:
                self.execute_paired(
                    state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, accepted_gm
                )
            else:
                self.execute_minimal_split(
                    state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, accepted_gm
                )


class CommitRecurrentKDAKernel:
    @kernel
    def kernel(
        self,
        checkpoint,
        replay_u,
        replay_k,
        replay_decay,
        accepted,
        indices,
        checkpoint_stride0,
        u_stride0,
        k_stride0,
        decay_stride0,
        heads,
        record_s,
    ):
        state = _CheckpointPool(checkpoint, indices, checkpoint_stride0)
        u = ReplayPool(replay_u, indices, u_stride0, heads, record_s)
        rk = ReplayPool(replay_k, indices, k_stride0, heads, record_s)
        rd = ReplayPool(replay_decay, indices, decay_stride0, heads, record_s)
        stage = CommitRecurrentKDAStage()
        stage.execute(state, u, rk, rd, accepted)

    @host
    def run(
        self,
        checkpoint,
        replay_u,
        replay_k,
        replay_decay,
        accepted,
        indices,
        checkpoint_stride0,
        u_stride0,
        k_stride0,
        decay_stride0,
        heads,
        record_s,
        launch_blocks,
    ):
        self.kernel[launch_blocks](
            checkpoint,
            replay_u,
            replay_k,
            replay_decay,
            accepted,
            indices,
            checkpoint_stride0,
            u_stride0,
            k_stride0,
            decay_stride0,
            heads,
            record_s,
        )
