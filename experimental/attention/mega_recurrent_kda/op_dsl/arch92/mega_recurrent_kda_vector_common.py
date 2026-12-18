# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Vector 的卷积、状态回放、KDA 递推和输出门控计算。"""

from __future__ import annotations

from cannbotdsl import dtypes, make_layout, MemLoc, Tensor
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    update_mask,
    vadd,
    vadds,
    vcast,
    vdiv,
    vdup,
    vdups,
    vexp,
    vload,
    vload_broadcast,
    vload_unpack,
    vmadd,
    vmem_bar,
    vmul,
    vmuls,
    vneg,
    vreduce_sum,
    vsqrt,
    vstore,
    vstore_first,
    vstore_pack,
    vsub,
)
from cannbotdsl.ops.sync import vec_sync_all
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import idx2crd, tile_slice

if __package__:
    from .mega_recurrent_kda_common import (
        CONV_KERNEL,
        replay_head,
        Schedule,
        TILE,
        TP4_HEADS,
        VL,
        _checkpoint_head,
        _sequence_bounds,
    )
else:
    from mega_recurrent_kda_common import (
        CONV_KERNEL,
        replay_head,
        Schedule,
        TILE,
        TP4_HEADS,
        VL,
        _checkpoint_head,
        _sequence_bounds,
    )


# 递推展开、容量及预取。
D_SEGMENTS = TILE // VL
KDA_STATE_KEY_UNROLL = 4
KDA_STATE_UPDATE_UNROLL = 2
RECURRENT_HEAD_CAPACITY = 24


# 通用序列卷积，包括变长序列与多请求打包。
class SequenceConvStage:
    """使用调用方提供的 PA 状态步长执行变长 Conv/SiLU。"""

    def __init__(
        self,
        vector_lanes=0,
        *,
        direct=False,
        weight_heads=None,
        panel_rows=None,
        variable_panels=False,
        blocked=False,
        history_slots=1,
    ):
        self.vector_lanes = vector_lanes
        self.weight_heads = weight_heads
        self.panel_rows = panel_rows
        self.variable_panels = variable_panels
        self.blocked = blocked
        rows = panel_rows if panel_rows is not None else 1
        if blocked:
            self.state = Buffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((rows + history_slots * (CONV_KERNEL - 1), TILE)),
            )
            self.history = self.state[: CONV_KERNEL - 1, None]
        else:
            self.history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3, 128)))
        self.weight = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((4, 128)))
        if not direct:
            self.raw = Buffer(MemLoc.UB, dtypes.float32, make_layout((rows, 128)))
        if not blocked:
            self.rounded = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((rows, 128)))
        self.out = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((rows, 128)))

    @jit
    def convolve(
        self, out, raw, conv, indices, accepted, cu, weight_gm, conv_stride0, sequence=0
    ):
        width = raw.shape[1]
        channels = width // 128
        worker = get_block_idx()
        workers = get_block_num()
        if const_expr(self.vector_lanes > 0):
            worker = worker * self.vector_lanes + get_subblock_id()
            workers = workers * self.vector_lanes
        for item in range(worker, indices.shape[0] * channels, workers):
            batch = item // channels
            channel = item % channels
            start, end = _sequence_bounds(cu, batch, sequence)
            base = self.load_history(
                conv, indices, accepted, batch, channel, width, conv_stride0
            )
            self.load_weight(weight_gm, channel)
            if const_expr(not self.blocked):
                self.store_initial_history(conv, base, width, channel)
            if const_expr(self.blocked):
                self.block_sequence(
                    out, raw, conv, base, width, start, end - start, channel, None
                )
            elif const_expr(self.variable_panels):
                self.convolve_sequence_panels(
                    out, raw, conv, base, width, start, end, channel
                )
            elif const_expr(self.panel_rows is not None):
                self.convolve_panel(out, raw, conv, base, width, start, channel)
            else:
                for token in range(start, end):
                    mem_copy(self.raw, tile_slice(raw, (1, 128), (token, channel)))
                    self.convolve_token(self.raw, 0)
                    self.store_token(
                        out, conv, base, width, token, channel, token - start
                    )

    @jit
    def block_sequence(
        self, out, raw, conv, base, width, start, length, channel, tile_start
    ):
        column = channel * TILE
        for pos in range(0, length, self.panel_rows):
            count = self.panel_rows
            if pos + count > length:
                count = length - pos
            if const_expr(tile_start is None):
                mem_copy(
                    self.raw[:count, None],
                    raw[start + pos : start + pos + count, column : column + TILE],
                )
                self.compute_block(self.raw, 0, count)
            else:
                self.compute_block(raw, (tile_start + pos) * TILE, count)
            mem_copy(
                out[start + pos : start + pos + count, column : column + TILE],
                self.out[:count, None],
            )
            # The first panel also publishes the two retained history rows.
            first = 3
            if pos == 0:
                first = 1
            nrows = count + 3 - first
            offset = base + (pos + first - 1) * width
            dest = conv[offset : offset + nrows * width,].view(nrows, width)
            mem_copy(
                dest[None, column : column + TILE], self.state[first : 3 + count, None]
            )
            if pos + count < length:
                with vf(mode="simd"):
                    mask, _ = update_mask(TILE, elem_bits=16)
                    for row in range(CONV_KERNEL - 1):
                        vstore(
                            self.state,
                            row * TILE,
                            vload(self.state, (count + row) * TILE),
                            mask,
                        )

    @jit
    def load_history_value(self, buf, offset, mask):
        return vcast(
            vload_unpack(buf, offset, unpack_mode=UnpackMode.B16_TO_B32),
            dtypes.float32,
            mask=mask,
        )

    @jit
    def compute_block(self, raw, raw_offset, count):
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            for i in range(count * (TILE // VL)):
                offset = i * VL
                value = vcast(
                    vload(raw, raw_offset + offset), dtypes.bfloat16, mask=mask
                )
                vstore_pack(
                    self.state,
                    (CONV_KERNEL - 1) * TILE + offset,
                    value,
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            for segment in range(TILE // VL):
                lane = segment * VL
                w0 = self.load_history_value(self.weight, lane, mask)
                w1 = self.load_history_value(self.weight, TILE + lane, mask)
                w2 = self.load_history_value(self.weight, 2 * TILE + lane, mask)
                w3 = self.load_history_value(self.weight, 3 * TILE + lane, mask)
                for token in range(count):
                    offset = token * TILE + lane
                    value = self.filter_value(
                        raw, raw_offset + offset, offset, w0, w1, w2, w3, mask
                    )
                    vstore_pack(
                        self.out, offset, value, mask, pack_mode=PackMode.B32_TO_B16
                    )

    @jit
    def compute_packed_blocks(self, raw, raw_offset, length, requests):
        history_rows = CONV_KERNEL - 1
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            for request in range(requests):
                source = raw_offset + request * length * TILE
                target = (request * (length + history_rows) + history_rows) * TILE
                for part in range(length * (TILE // VL)):
                    offset = part * VL
                    value = vcast(
                        vload(raw, source + offset), dtypes.bfloat16, mask=mask
                    )
                    vstore_pack(
                        self.state,
                        target + offset,
                        value,
                        mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            for segment in range(TILE // VL):
                lane = segment * VL
                w0 = self.load_history_value(self.weight, lane, mask)
                w1 = self.load_history_value(self.weight, TILE + lane, mask)
                w2 = self.load_history_value(self.weight, 2 * TILE + lane, mask)
                w3 = self.load_history_value(self.weight, 3 * TILE + lane, mask)
                for request in range(requests):
                    output_start = request * length * TILE + lane
                    state_start = request * (length + history_rows) * TILE + lane
                    for token in range(length):
                        offset = token * TILE
                        value = self.filter_value(
                            raw,
                            raw_offset + output_start + offset,
                            state_start + offset,
                            w0,
                            w1,
                            w2,
                            w3,
                            mask,
                        )
                        vstore_pack(
                            self.out,
                            output_start + offset,
                            value,
                            mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )

    @jit
    def filter_value(self, raw, raw_offset, state_offset, w0, w1, w2, w3, mask):
        h0 = self.load_history_value(self.state, state_offset, mask)
        h1 = self.load_history_value(self.state, state_offset + TILE, mask)
        h2 = self.load_history_value(self.state, state_offset + 2 * TILE, mask)
        x = vload(raw, raw_offset)
        acc = vadd(
            vmadd(h0, w0, vmul(h1, w1, mask=mask), mask=mask),
            vmadd(h2, w2, vmul(x, w3, mask=mask), mask=mask),
            mask=mask,
        )
        silu = vdiv(
            acc,
            vadds(vexp(vneg(acc, mask=mask), mask=mask), 1.0, mask=mask),
            mask=mask,
            precision_mode=True,
        )
        return vcast(silu, dtypes.bfloat16, mask=mask)

    @jit
    def convolve_sequence_panels(
        self, out, raw, conv, base, width, start, end, channel
    ):
        channel_start = channel * TILE
        channel_end = channel_start + TILE
        for panel_start in range(start, end, self.panel_rows):
            panel_end = panel_start + self.panel_rows
            if panel_end > end:
                panel_end = end
            count = panel_end - panel_start
            mem_copy(
                self.raw[:count, None],
                raw[panel_start:panel_end, channel_start:channel_end],
            )
            for position in range(count):
                offset = position * TILE
                self.convolve_token(self.raw, offset, offset)
            mem_copy(
                out[panel_start:panel_end, channel_start:channel_end],
                self.out[:count, None],
            )
            state_start = base + (2 + panel_start - start) * width
            rows = conv[state_start : state_start + count * width,].view(count, width)
            mem_copy(rows[None, channel_start:channel_end], self.rounded[:count, None])

    @jit
    def convolve_panel(self, out, raw, conv, base, width, start, channel):
        channel_start = channel * TILE
        channel_end = channel_start + TILE
        end = start + self.panel_rows
        mem_copy(self.raw, raw[start:end, channel_start:channel_end])
        for position in range(self.panel_rows):
            row_offset = position * TILE
            self.convolve_token(self.raw, row_offset, row_offset)
        mem_copy(out[start:end, channel_start:channel_end], self.out)
        state_start = base + 2 * width
        state_rows = conv[state_start : state_start + self.panel_rows * width,].view(
            self.panel_rows, width
        )
        mem_copy(state_rows[None, channel_start:channel_end], self.rounded)

    @jit
    def load_history(
        self,
        conv,
        indices,
        accepted,
        batch,
        channel,
        width,
        conv_stride0,
        state_row=None,
    ):
        slot = dtypes.int64(indices[batch])
        count = dtypes.int64(accepted[batch])
        history_offset = count - 1 if count > 0 else 0
        base = slot * conv_stride0
        history_begin = base + history_offset * width
        history_gm = conv[history_begin : history_begin + 3 * width,].view(3, width)[
            None, channel * 128 : (channel + 1) * 128
        ]
        if const_expr(state_row is None):
            mem_copy(self.history, history_gm)
        else:
            mem_copy(
                self.state[state_row : state_row + CONV_KERNEL - 1, None], history_gm
            )
        return base

    @jit
    def store_initial_history(self, conv, base, width, channel):
        mem_copy(
            conv[base : base + 2 * width,].view(2, width)[
                None, channel * 128 : (channel + 1) * 128
            ],
            self.history[1:3, None],
        )

    @jit
    def load_weight(self, weight_gm, channel):
        if const_expr(self.weight_heads is not None):
            qkv = channel // self.weight_heads
            head = channel % self.weight_heads
            mem_copy(self.weight, weight_gm[qkv, head, None, None].view(4, TILE))
        else:
            mem_copy(self.weight, tile_slice(weight_gm, (4, 128), (0, channel)))

    @jit
    def convolve_token(self, raw, raw_offset, out_offset=0):
        with vf(mode="simd"):
            mask, _ = update_mask(64, elem_bits=32)
            for segment in range(2):
                off = segment * 64
                h0 = vcast(
                    vload_unpack(self.history, off, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=mask,
                )
                h1 = vcast(
                    vload_unpack(
                        self.history, 128 + off, unpack_mode=UnpackMode.B16_TO_B32
                    ),
                    dtypes.float32,
                    mask=mask,
                )
                h2 = vcast(
                    vload_unpack(
                        self.history, 256 + off, unpack_mode=UnpackMode.B16_TO_B32
                    ),
                    dtypes.float32,
                    mask=mask,
                )
                x = vload(raw, raw_offset + off)
                w0 = vcast(
                    vload_unpack(self.weight, off, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=mask,
                )
                w1 = vcast(
                    vload_unpack(
                        self.weight, 128 + off, unpack_mode=UnpackMode.B16_TO_B32
                    ),
                    dtypes.float32,
                    mask=mask,
                )
                w2 = vcast(
                    vload_unpack(
                        self.weight, 256 + off, unpack_mode=UnpackMode.B16_TO_B32
                    ),
                    dtypes.float32,
                    mask=mask,
                )
                w3 = vcast(
                    vload_unpack(
                        self.weight, 384 + off, unpack_mode=UnpackMode.B16_TO_B32
                    ),
                    dtypes.float32,
                    mask=mask,
                )
                acc = vadd(
                    vmadd(h0, w0, vmul(h1, w1, mask=mask), mask=mask),
                    vmadd(h2, w2, vmul(x, w3, mask=mask), mask=mask),
                    mask=mask,
                )
                silu = vdiv(
                    acc,
                    vadds(vexp(vneg(acc, mask=mask), mask=mask), 1.0, mask=mask),
                    mask=mask,
                    precision_mode=True,
                )
                xb = vcast(x, dtypes.bfloat16, mask=mask)
                vstore_pack(
                    self.out,
                    out_offset + off,
                    vcast(silu, dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    self.rounded,
                    out_offset + off,
                    xb,
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    self.history,
                    off,
                    vcast(h1, dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    self.history,
                    128 + off,
                    vcast(h2, dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    self.history, 256 + off, xb, mask, pack_mode=PackMode.B32_TO_B16
                )
            vmem_bar("vst_vld")

    @jit
    def store_token(self, out, conv, base, width, token, channel, position):
        mem_copy(tile_slice(out, (1, 128), (token, channel)), self.out)
        target_begin = base + (position + 2) * width + channel * 128
        mem_copy(conv[target_begin : target_begin + 128,].view(1, 128), self.rounded)


class ConvSiluStage:
    """在同一 AIV 流水线中融合 K=4 的逐通道因果 Conv1D 与 SiLU。"""

    def __init__(self, seq_len: int, row_block: int, row_capacity: int = 64):
        self.seq_len = seq_len
        self.row_block = row_block
        self.window = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL, TILE))
        )
        self.weight = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((3 * CONV_KERNEL, TILE))
        )
        self.output_bf16 = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((row_capacity * TILE,))
        ).view(self.row_block, TILE)
        self.raw_bf16 = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((row_capacity * TILE,))
        ).view(self.row_block, TILE)
        self.weight_ch = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL, TILE)), depth=1
        ).next_write()

    @jit
    def install_history(self, history_ub):
        mem_copy(tile_slice(self.window, (3, TILE), (0, 0)), history_ub)
        vec_sync_all()

    @jit
    def load_weight(self, weight_gm):
        mem_copy(self.weight_ch, weight_gm)
        mem_copy(tile_slice(self.weight, (CONV_KERNEL, TILE), (0, 0)), self.weight_ch)
        vec_sync_all()

    @jit
    def convolve_sequence(self, local_batch: int, raw_projection, weight_ub):
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(TILE // VL):
                off = segment * VL
                x0_bf16 = vload_unpack(
                    self.window, off, unpack_mode=UnpackMode.B16_TO_B32
                )
                x0 = vcast(x0_bf16, dtypes.float32, mask=full)
                x1_bf16 = vload_unpack(
                    self.window, TILE + off, unpack_mode=UnpackMode.B16_TO_B32
                )
                x1 = vcast(x1_bf16, dtypes.float32, mask=full)
                x2_bf16 = vload_unpack(
                    self.window, 2 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32
                )
                x2 = vcast(x2_bf16, dtypes.float32, mask=full)
                w0_bf16 = vload_unpack(
                    weight_ub, off, unpack_mode=UnpackMode.B16_TO_B32
                )
                w0 = vcast(w0_bf16, dtypes.float32, mask=full)
                w1_bf16 = vload_unpack(
                    weight_ub, TILE + off, unpack_mode=UnpackMode.B16_TO_B32
                )
                w1 = vcast(w1_bf16, dtypes.float32, mask=full)
                w2_bf16 = vload_unpack(
                    weight_ub, 2 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32
                )
                w2 = vcast(w2_bf16, dtypes.float32, mask=full)
                w3_bf16 = vload_unpack(
                    weight_ub, 3 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32
                )
                w3 = vcast(w3_bf16, dtypes.float32, mask=full)
                for token in range(self.seq_len):
                    local_row = local_batch * self.seq_len + token
                    raw_offset = local_row * TILE
                    x3 = vload(raw_projection, raw_offset + off)

                    x3_bf16 = vcast(x3, dtypes.bfloat16, mask=full)
                    product1 = vmul(x1, w1, mask=full)
                    product01 = vmadd(x0, w0, product1, mask=full)
                    product3 = vmul(x3, w3, mask=full)
                    product23 = vmadd(x2, w2, product3, mask=full)
                    acc = vadd(product01, product23, mask=full)
                    negative_acc = vneg(acc, mask=full)
                    exp_value = vexp(negative_acc, mask=full)
                    denominator = vadds(exp_value, 1.0, mask=full)
                    activated = vdiv(acc, denominator, mask=full, precision_mode=True)
                    activated_bf16 = vcast(activated, dtypes.bfloat16, mask=full)
                    output_offset = raw_offset + off
                    vstore_pack(
                        self.output_bf16,
                        output_offset,
                        activated_bf16,
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        self.raw_bf16,
                        output_offset,
                        x3_bf16,
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    x0 = x1
                    x1 = x2
                    x2 = vcast(x3_bf16, dtypes.float32, mask=full)
                final_x0 = vcast(x0, dtypes.bfloat16, mask=full)
                final_x1 = vcast(x1, dtypes.bfloat16, mask=full)
                final_x2 = vcast(x2, dtypes.bfloat16, mask=full)
                vstore_pack(
                    self.window, off, final_x0, full, pack_mode=PackMode.B32_TO_B16
                )
                vstore_pack(
                    self.window,
                    TILE + off,
                    final_x1,
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    self.window,
                    2 * TILE + off,
                    final_x2,
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )
            vmem_bar("vst_vld")

    @jit
    def zero_sequence(self, local_batch: int):
        with vf(mode="simd"):
            full_bf16, _ = update_mask(TILE, elem_bits=16)
            zero = vdups(0.0, dtypes.bfloat16, mask=full_bf16)
            for token in range(self.seq_len):
                local_row = local_batch * self.seq_len + token
                vstore(self.output_bf16, local_row * TILE, zero, full_bf16)
            vmem_bar("vst_vld")


# 按序列和头预取检查点，递推后发布回放数据。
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
        tile_slice(k_workspace_gm, (1, TILE), (base, value_head)),
        tile_slice(q_workspace_gm, (1, TILE), (base, value_head)),
        tile_slice(decay_workspace_gm, (1, TILE), (base, value_head)),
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
            _checkpoint_head(initial_state_gm, batch_index, value_head),
            (row_block, TILE),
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
                    _checkpoint_head(initial_state_gm, batch_index, value_head),
                    (row_block, TILE),
                    (0, 0),
                )
            )
        for token in range(seq_len):
            recurrent_stage.normalize_qk(scale_value)
            recurrent_stage.publish_replay_k(
                tile_slice(
                    replay_head(replay_k_gm, batch_index, value_head),
                    (1, TILE),
                    (token, 0),
                )
            )
            recurrent_stage.activate_g_beta(lower_bound, value_head)
            recurrent_stage.publish_replay_decay(
                tile_slice(
                    replay_head(replay_decay_gm, batch_index, value_head),
                    (1, TILE),
                    (token, 0),
                )
            )
            if token + 1 < seq_len:
                next_row = base + token + 1
                recurrent_stage.prefetch_inputs(
                    tile_slice(k_workspace_gm, (1, TILE), (next_row, value_head)),
                    tile_slice(q_workspace_gm, (1, TILE), (next_row, value_head)),
                    tile_slice(decay_workspace_gm, (1, TILE), (next_row, value_head)),
                    tile_slice(v_workspace_gm, (1, row_block), (next_row, value_head)),
                    tile_slice(beta_workspace_gm, (1, 1), (next_row, value_head)),
                )
                output_gate_stage.issue_gate(
                    tile_slice(
                        output_gate_workspace_gm, (1, row_block), (next_row, value_head)
                    )
                )
            if const_expr(checkpoint_prefetched):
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
                                _checkpoint_head(
                                    initial_state_gm, next_batch, next_head
                                ),
                                (row_block, TILE),
                                (0, 0),
                            ),
                            options=copy_options(
                                l2_cache_ctl=recurrent_stage.load_policy
                            ),
                        )
            recurrent_stage.compute_delta()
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


class _RecurrentMath:
    """使用调度提供的状态、向量和记录缓冲区执行递推算术。"""

    @jit
    def normalize_qk(self, scale_value: float):
        raw_query = self.raw_query.next_read()
        raw_key = self.raw_key.next_read()
        replay_k = self.replay_k.next_write()
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            query_pre_bf16 = vload_unpack(
                raw_query, 0, unpack_mode=UnpackMode.B16_TO_B32
            )
            query_pre = vcast(query_pre_bf16, dtypes.float32, mask=full)
            query_post_bf16 = vload_unpack(
                raw_query, VL, unpack_mode=UnpackMode.B16_TO_B32
            )
            query_post = vcast(query_post_bf16, dtypes.float32, mask=full)
            key_pre_bf16 = vload_unpack(raw_key, 0, unpack_mode=UnpackMode.B16_TO_B32)
            key_pre = vcast(key_pre_bf16, dtypes.float32, mask=full)
            key_post_bf16 = vload_unpack(raw_key, VL, unpack_mode=UnpackMode.B16_TO_B32)
            key_post = vcast(key_post_bf16, dtypes.float32, mask=full)
            query_pre_square = vmul(query_pre, query_pre, mask=full)
            query_pre_sum = vreduce_sum(query_pre_square, mask=full)
            query_post_square = vmul(query_post, query_post, mask=full)
            query_post_sum = vreduce_sum(query_post_square, mask=full)
            key_pre_square = vmul(key_pre, key_pre, mask=full)
            key_pre_sum = vreduce_sum(key_pre_square, mask=full)
            key_post_square = vmul(key_post, key_post, mask=full)
            key_post_sum = vreduce_sum(key_post_square, mask=full)
            lane0, _ = update_mask(1, elem_bits=32)
            query_sum = vadd(query_pre_sum, query_post_sum, mask=lane0)
            key_sum = vadd(key_pre_sum, key_post_sum, mask=lane0)
            query_sum_eps = vadds(query_sum, 1e-6, mask=lane0)
            query_norm = vsqrt(query_sum_eps, mask=lane0)
            key_sum_eps = vadds(key_sum, 1e-6, mask=lane0)
            key_norm = vsqrt(key_sum_eps, mask=lane0)
            full, _ = update_mask(VL, elem_bits=32)
            query_denom = vdup(query_norm, mask=full)
            key_denom = vdup(key_norm, mask=full)
            query_pre = vdiv(query_pre, query_denom, mask=full)
            query_pre = vmuls(query_pre, scale_value, mask=full)
            vstore(self.query, 0, query_pre, full)
            query_post = vdiv(query_post, query_denom, mask=full)
            query_post = vmuls(query_post, scale_value, mask=full)
            vstore(self.query, VL, query_post, full)
            key_pre = vdiv(key_pre, key_denom, mask=full)
            vstore(self.key, 0, key_pre, full)
            key_pre_fp16 = vcast(key_pre, dtypes.float16, mask=full)
            vstore_pack(replay_k, 0, key_pre_fp16, full, pack_mode=PackMode.B32_TO_B16)
            key_post = vdiv(key_post, key_denom, mask=full)
            vstore(self.key, VL, key_post, full)
            key_post_fp16 = vcast(key_post, dtypes.float16, mask=full)
            vstore_pack(
                replay_k, VL, key_post_fp16, full, pack_mode=PackMode.B32_TO_B16
            )

    @jit
    def activate_g_beta(self, lower_bound: float, value_head):
        raw_g = self.raw_g.next_read()
        raw_beta = self.raw_beta.next_read()
        value_slot = self.value.next_read()
        replay_decay = self.replay_decay.next_write()
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            one = vdups(1.0, dtypes.float32)
            alpha = vload_broadcast(self.a_log, value_head)
            negative_alpha = vneg(vexp(alpha, mask=full), mask=full)
            gate_offset = value_head * TILE
            raw_gate_pre_bf16 = vload_unpack(
                raw_g, 0, unpack_mode=UnpackMode.B16_TO_B32
            )
            raw_gate_pre = vcast(raw_gate_pre_bf16, dtypes.float32, mask=full)
            raw_gate_post_bf16 = vload_unpack(
                raw_g, VL, unpack_mode=UnpackMode.B16_TO_B32
            )
            raw_gate_post = vcast(raw_gate_post_bf16, dtypes.float32, mask=full)
            gate_bias_pre = vload(self.dt_bias, gate_offset)
            gate_pre = vadd(raw_gate_pre, gate_bias_pre, mask=full)
            gate_pre = vmul(negative_alpha, gate_pre, mask=full)
            gate_bias_post = vload(self.dt_bias, gate_offset + VL)
            gate_post = vadd(raw_gate_post, gate_bias_post, mask=full)
            gate_post = vmul(negative_alpha, gate_post, mask=full)
            activated_pre = vexp(gate_pre, mask=full)
            activated_pre = vadds(activated_pre, 1.0, mask=full)
            activated_pre = vdiv(one, activated_pre, mask=full)
            activated_pre = vmuls(activated_pre, lower_bound, mask=full)
            activated_post = vexp(gate_post, mask=full)
            activated_post = vadds(activated_post, 1.0, mask=full)
            activated_post = vdiv(one, activated_post, mask=full)
            activated_post = vmuls(activated_post, lower_bound, mask=full)
            decay_exp_pre = vexp(activated_pre, mask=full)
            vstore(self.decay_exp, 0, decay_exp_pre, full)
            vstore(replay_decay, 0, decay_exp_pre, full)
            decay_exp_post = vexp(activated_post, mask=full)
            vstore(self.decay_exp, VL, decay_exp_post, full)
            vstore(replay_decay, VL, decay_exp_post, full)

            beta_logit_bf16 = vload_unpack(
                raw_beta, 0, unpack_mode=UnpackMode.B16_TO_B32
            )
            beta_logit = vcast(beta_logit_bf16, dtypes.float32, mask=full)
            beta = vneg(beta_logit, mask=full)
            beta = vexp(beta, mask=full)
            beta = vadds(beta, 1.0, mask=full)
            beta = vdiv(one, beta, mask=full)
            vstore(self.ub_beta, 0, beta, full)
            value_bf16 = vload_unpack(value_slot, 0, unpack_mode=UnpackMode.B16_TO_B32)
            value = vcast(value_bf16, dtypes.float32, mask=full)
            vstore(self.ub_value, 0, value, full)
            value_post_bf16 = vload_unpack(
                value_slot, VL, unpack_mode=UnpackMode.B16_TO_B32
            )
            value_post = vcast(value_post_bf16, dtypes.float32, mask=full)
            vstore(self.ub_value, VL, value_post, full)

    @jit
    def compute_delta(self):
        replay_u = self.replay_u.next_write()
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            decay_pre = vload(self.decay_exp, 0)
            decay_post = vload(self.decay_exp, VL)
            key_pre = vload(self.key, 0)
            key_post = vload(self.key, VL)
            decay_key_pre = vmul(decay_pre, key_pre, mask=mask)
            decay_key_post = vmul(decay_post, key_post, mask=mask)
            for dv in dsl_range(0, self.row_block, 1, unroll=self.state_key_unroll):
                offset = dv * TILE
                state_key_pre = vload(self.state, offset)
                state_key_post = vload(self.state, offset + VL)
                state_key_post = vmul(state_key_post, decay_key_post, mask=mask)
                state_key = vmadd(
                    state_key_pre, decay_key_pre, state_key_post, mask=mask
                )
                state_key_sum = vreduce_sum(state_key, mask=mask)
                vstore_first(self.state_key_sums, dv, state_key_sum)
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            beta = vload_broadcast(self.ub_beta, 0)
            value_pre = vload(self.ub_value, 0)
            state_key_sum_pre = vload(self.state_key_sums, 0)
            residual_pre = vsub(value_pre, state_key_sum_pre, mask=mask)
            delta_pre = vmul(residual_pre, beta, mask=mask)
            vstore(self.delta_row, 0, delta_pre, mask)
            vstore(replay_u, 0, delta_pre, mask)
            value_post = vload(self.ub_value, VL)
            state_key_sum_post = vload(self.state_key_sums, VL)
            residual_post = vsub(value_post, state_key_sum_post, mask=mask)
            delta_post = vmul(residual_post, beta, mask=mask)
            vstore(self.delta_row, VL, delta_post, mask)
            vstore(replay_u, VL, delta_post, mask)

    @jit
    def update_state(self):
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            decay_pre = vload(self.decay_exp, 0)
            decay_post = vload(self.decay_exp, VL)
            key_pre = vload(self.key, 0)
            key_post = vload(self.key, VL)
            query_pre = vload(self.query, 0)
            query_post = vload(self.query, VL)
            for dv in dsl_range(0, self.row_block, 1, unroll=self.state_update_unroll):
                offset = dv * TILE
                delta = vload_broadcast(self.delta_row, dv)
                state_pre = vload(self.state, offset)
                update_pre = vmul(delta, key_pre, mask=mask)
                state_pre = vmadd(state_pre, decay_pre, update_pre, mask=mask)
                state_post = vload(self.state, offset + VL)
                update_post = vmul(delta, key_post, mask=mask)
                state_post = vmadd(state_post, decay_post, update_post, mask=mask)
                vstore(self.state, offset, state_pre, mask)
                vstore(self.state, offset + VL, state_post, mask)
                output_post = vmul(state_post, query_post, mask=mask)
                output = vmadd(state_pre, query_pre, output_post, mask=mask)
                output = vreduce_sum(output, mask=mask)
                vstore_first(self.out, dv, output)


class RecurrentKDAStage(_RecurrentMath):
    """为一个完整的 value head 执行带回放记录的 delta 规则递推。"""

    def __init__(
        self,
        row_block: int,
        num_heads: int,
        state_key_unroll: int = KDA_STATE_KEY_UNROLL,
        state_update_unroll: int = KDA_STATE_UPDATE_UNROLL,
        state_buffer_depth: int = 1,
    ):
        self.row_block = row_block
        self.num_heads = int(num_heads)
        self.state_key_unroll = int(state_key_unroll)
        self.state_update_unroll = int(state_update_unroll)
        self.state_ring = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.row_block, TILE)),
            depth=state_buffer_depth,
        )
        self.state = self.state_ring.next_write()
        self.key = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
        self.query = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
        self.decay_exp = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
        self.ub_value = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, self.row_block))
        )
        self.ub_beta = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, VL)))
        self.out = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)))
        self.value = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, self.row_block)), depth=2
        )
        self.state_key_sums = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, self.row_block))
        )
        self.delta_row = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, self.row_block))
        )
        # PA 状态接口以 FP32 输出修正量 U，以 FP16 输出归一化 K。
        # 本阶段的递推计算和寄存器中保留的中间状态仍使用 FP32。
        self.replay_u = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)), depth=1
        )
        self.replay_k = RingBuffer(
            MemLoc.UB, dtypes.float16, make_layout((1, TILE)), depth=1
        )
        self.replay_decay = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, TILE)), depth=1
        )
        self.raw_query = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2
        )
        self.raw_key = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2
        )
        self.raw_g = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2
        )
        self.raw_beta = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, VL)), depth=2
        )
        self.dt_bias = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((self.num_heads, TILE))
        )
        self.a_log = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.num_heads,)))

    def load_gate_params(self, a_log_gm, dt_bias_gm):
        mem_copy(self.a_log, a_log_gm)
        mem_copy(self.dt_bias, dt_bias_gm)

    def load_state(self, state_gm):
        mem_copy(self.state, state_gm, options=copy_options(l2_cache_ctl=2))

    def prefetch_inputs(
        self, raw_key_gm, raw_query_gm, raw_g_gm, value_gm, raw_beta_gm
    ):
        mem_copy(self.raw_query.next_write(), raw_query_gm)
        mem_copy(self.raw_key.next_write(), raw_key_gm)
        mem_copy(self.raw_g.next_write(), raw_g_gm)
        mem_copy(tile_slice(self.raw_beta.next_write(), (1, 1), (0, 0)), raw_beta_gm)
        mem_copy(self.value.next_write(), value_gm)

    @jit
    def publish_replay_k(self, replay_k_gm):
        """发布归一化生成的 FP16 K 记录。"""
        mem_copy(replay_k_gm, self.replay_k.next_read())

    @jit
    def publish_replay_decay(self, replay_decay_gm):
        """发布门控激活生成的 FP32 decay 记录。"""
        mem_copy(replay_decay_gm, self.replay_decay.next_read())

    @jit
    def publish_replay_u(self, replay_u_gm):
        """发布 delta 计算生成的 FP32 修正量。"""
        mem_copy(replay_u_gm, self.replay_u.next_read())


class OutputGateStage:
    """为一个完整的 value head 执行 RMSNorm 和 sigmoid 输出门控。"""

    def __init__(self):
        self.gamma_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((TILE,)))
        self.gate_input = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2
        )
        self.output = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2
        )

    @jit
    def load_gamma(self, output_norm_weight_gm: Tensor):
        mem_copy(self.gamma_fp32, output_norm_weight_gm)

    def issue_gate(self, gate_gm):
        mem_copy(self.gate_input.next_write(), gate_gm)

    @jit
    def apply_and_store(self, output_gm, rms_norm_eps: float, recurrent_output):
        """执行 FP32 RMSNorm 和 sigmoid，并发布门控后的 BF16 结果。"""
        gate_input_slot = self.gate_input.next_read()
        output_slot = self.output.next_write()
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            one = vdups(1.0, dtypes.float32)
            raw_pre = vload(recurrent_output, 0)
            raw_post = vload(recurrent_output, VL)
            sum_pre = vreduce_sum(vmul(raw_pre, raw_pre, mask=full), mask=full)
            sum_post = vreduce_sum(vmul(raw_post, raw_post, mask=full), mask=full)
            total_sum = vadd(
                vdup(sum_pre, mask=full), vdup(sum_post, mask=full), mask=full
            )
            mean_square = vmuls(total_sum, 1.0 / TILE, mask=full)
            mean_square = vadds(mean_square, rms_norm_eps, mask=full)
            root_mean_square = vsqrt(mean_square, mask=full)
            inverse_rms = vdiv(one, root_mean_square, mask=full)
            for segment in range(D_SEGMENTS):
                offset = segment * VL
                raw = vload(recurrent_output, offset)
                gamma = vload(self.gamma_fp32, offset)
                normalized = vmul(raw, inverse_rms, mask=full)
                normalized = vmul(normalized, gamma, mask=full)
                gate_bf16 = vload_unpack(
                    gate_input_slot, offset, unpack_mode=UnpackMode.B16_TO_B32
                )
                gate = vcast(gate_bf16, dtypes.float32, mask=full)
                activated_gate = vneg(gate, mask=full)
                activated_gate = vexp(activated_gate, mask=full)
                activated_gate = vadds(activated_gate, 1.0, mask=full)
                activated_gate = vdiv(one, activated_gate, mask=full)
                final_output = vmul(normalized, activated_gate, mask=full)
                final_bf16 = vcast(final_output, dtypes.bfloat16, mask=full)
                vstore_pack(
                    output_slot, offset, final_bf16, full, pack_mode=PackMode.B32_TO_B16
                )
        mem_copy(output_gm, output_slot)


class RecurrentStage(RecurrentKDAStage):
    """保持运行中的状态为 FP32，并沿用对应调度的检查点加载策略。"""

    def __init__(self, row_block, num_heads, config, state_buffer_depth: int = 1):
        super().__init__(
            row_block,
            num_heads,
            state_key_unroll=4,
            state_update_unroll=config.state_update_unroll,
            state_buffer_depth=state_buffer_depth,
        )
        self.store_policy = config.state_store_l2_cache_ctl
        self.load_policy = config.state_load_l2_cache_ctl

    def load_state(self, state_gm):
        mem_copy(
            self.state, state_gm, options=copy_options(l2_cache_ctl=self.load_policy)
        )


class TP4DynamicRecurrentStage(RecurrentStage):
    def __init__(self):
        super().__init__(128, TP4_HEADS, Schedule())

    @jit
    def load_gate_params(self, a_log_gm, dt_bias_gm):
        n = a_log_gm.shape[0]
        mem_copy(self.a_log[0:n,], a_log_gm)
        mem_copy(self.dt_bias[0:n, None], dt_bias_gm)


# 通用序列的回放与递推。
class SequenceRecurrentStage:
    """从只读检查点回放任意正长度的序列。"""

    def __init__(self, heads, vector_lanes=0):
        self.vector_lanes = vector_lanes
        self.heads = int(heads)
        self.recurrent = RecurrentKDAStage(128, self.heads)
        self.output_gate = OutputGateStage()

    @jit
    def replay(
        self,
        out,
        convout,
        decay,
        beta,
        z,
        gamma,
        alog,
        bias,
        checkpoint,
        indices,
        cu,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride0,
        scale,
        lower,
        eps,
        sequence=0,
        first_batch=0,
        last_batch=None,
        load_params=True,
    ):
        if const_expr(load_params):
            self.recurrent.load_gate_params(alog, bias)
            self.output_gate.load_gamma(gamma)
        worker = get_block_idx()
        workers = get_block_num()
        if const_expr(self.vector_lanes > 0):
            worker = worker * self.vector_lanes + get_subblock_id()
            workers = workers * self.vector_lanes
        end_batch = indices.shape[0]
        if const_expr(last_batch is not None):
            end_batch = last_batch
        for item in range(
            first_batch * self.heads + worker, end_batch * self.heads, workers
        ):
            batch = item // self.heads
            head = item % self.heads
            slot = dtypes.int64(indices[batch])
            start, end = _sequence_bounds(cu, batch, sequence)
            state_begin = slot * checkpoint_stride0 + head * 128 * 128
            self.recurrent.load_state(
                checkpoint[state_begin : state_begin + 128 * 128,].view(128, 128)
            )
            for token in range(start, end):
                self.recurrent.prefetch_inputs(
                    tile_slice(convout, (1, 128), (token, self.heads + head)),
                    tile_slice(convout, (1, 128), (token, head)),
                    tile_slice(decay, (1, 128), (token, head)),
                    tile_slice(convout, (1, 128), (token, 2 * self.heads + head)),
                    tile_slice(beta, (1, 1), (token, head)),
                )
                self.output_gate.issue_gate(tile_slice(z, (1, 128), (token, head)))
                self.recurrent.normalize_qk(scale)
                self.recurrent.publish_replay_k(
                    tile_slice(
                        replay_head(replay_k, batch, head),
                        (1, TILE),
                        (token - start, 0),
                    )
                )
                self.recurrent.activate_g_beta(lower, head)
                self.recurrent.publish_replay_decay(
                    tile_slice(
                        replay_head(replay_decay, batch, head),
                        (1, TILE),
                        (token - start, 0),
                    )
                )
                self.recurrent.compute_delta()
                self.recurrent.publish_replay_u(
                    tile_slice(
                        replay_head(replay_u, batch, head),
                        (1, TILE),
                        (token - start, 0),
                    )
                )
                self.recurrent.update_state()
                self.output_gate.apply_and_store(
                    tile_slice(out, (1, 128), (token, head)), eps, self.recurrent.out
                )


class TP8DynamicRecurrentStage(RecurrentStage):
    def __init__(self):
        super().__init__(128, RECURRENT_HEAD_CAPACITY, Schedule())

    @jit
    def load_gate_params(self, a_log_gm, dt_bias_gm):
        n = a_log_gm.shape[0]
        mem_copy(self.a_log[0:n,], a_log_gm)
        mem_copy(self.dt_bias[0:n, None], dt_bias_gm)
