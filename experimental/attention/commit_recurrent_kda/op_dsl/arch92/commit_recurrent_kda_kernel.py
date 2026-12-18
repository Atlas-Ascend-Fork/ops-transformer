# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""检查点状态的分行回放和写回。"""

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

TILE = 128
VL = 64
STATE_ROWS = 32
ROW_BLOCKS = TILE // STATE_ROWS
KDA_STATE_UPDATE_UNROLL = 4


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
            MemLoc.UB, dtypes.float32, make_layout((STATE_ROWS, TILE))
        )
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
    def execute_row_blocks(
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
        total_items = batch_size * num_heads * ROW_BLOCKS
        block_idx = get_block_idx()
        aiv_block_count = get_block_num()
        for work_item in range(block_idx, total_items, aiv_block_count):
            item = work_item // ROW_BLOCKS
            row_index = work_item % ROW_BLOCKS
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
                STATE_ROWS,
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
        u_pool = ReplayPool(replay_u, indices, u_stride0, heads, record_s)
        k_pool = ReplayPool(replay_k, indices, k_stride0, heads, record_s)
        decay_pool = ReplayPool(replay_decay, indices, decay_stride0, heads, record_s)
        stage = CommitRecurrentKDAStage()
        onchip_rewind(reset_sync_id=True)
        stage.execute_row_blocks(state, u_pool, k_pool, decay_pool, accepted)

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
