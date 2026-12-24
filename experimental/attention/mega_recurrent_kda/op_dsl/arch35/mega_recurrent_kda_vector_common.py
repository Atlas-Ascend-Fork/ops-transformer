# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega KDA Vector 公共计算，包含卷积、投影结果转换、状态递推、归一化与门控。"""

from __future__ import annotations

from cannbotdsl import MemLoc, PIPE, Tensor, dtypes, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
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
    varange,
    vcast,
    vdiv,
    vdup,
    vdups,
    vexp,
    vgather,
    vload,
    vload_broadcast,
    vload_unpack,
    vmadd,
    vmem_bar,
    vmul,
    vmula,
    vmuls,
    vneg,
    vreduce_sum,
    vshr,
    vsqrt,
    vstore,
    vstore_first,
    vstore_pack,
    vsub,
)
from cannbotdsl.ops.sync import vec_sync_all, vec_sync_block_wait
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import from_tensor, tile_slice

if __package__:
    from .mega_recurrent_kda_common import (
        CONV_KERNEL_SIZE,
        FP32_VECTOR_SIZE,
        HEAD_DIM,
        PROJ_TILE_M,
        PROJ_TILE_N,
        S6_HALF_HEAD_WIDTH,
        replay_head,
    )
else:
    from mega_recurrent_kda_common import (
        CONV_KERNEL_SIZE,
        FP32_VECTOR_SIZE,
        HEAD_DIM,
        PROJ_TILE_M,
        PROJ_TILE_N,
        S6_HALF_HEAD_WIDTH,
        replay_head,
    )


class ConvRow:
    """在同一 AIV 流水线中融合 K=4 的逐通道因果 Conv1D 与 SiLU。"""

    def __init__(self, seq_len: int, row_block: int, row_capacity: int = 64):
        """按行分配卷积缓冲区，row_block 是有效行数，row_capacity 是预留行数。"""
        self.seq_len = seq_len
        self.row_block = row_block
        # 滑窗保留前三个 token 的历史输入，BF16 [3, 128]。当前 token 直接读取 FP32 投影结果。
        self.history_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL_SIZE - 1, HEAD_DIM))
        )
        # 卷积权重，BF16 [12, 128]。N384 路径缓存三组 [4, 128] 权重，单组路径只用第一组。
        self.conv_weights_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((3 * CONV_KERNEL_SIZE, HEAD_DIM))
        )
        # SiLU 输出，BF16 [row_block, 128]，按 row_capacity 行分配。
        self.conv_output_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((row_capacity * HEAD_DIM,))
        ).view(self.row_block, HEAD_DIM)
        # 用于回写卷积状态的投影输入，BF16 [row_block, 128]，按 row_capacity 行分配。
        self.conv_input_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((row_capacity * HEAD_DIM,))
        ).view(self.row_block, HEAD_DIM)

    @jit
    def install_history(self, source_history_ub):
        """将三个历史 token 装入滑窗，供当前请求的首个卷积使用。"""
        mem_copy(
            tile_slice(self.history_ub, (CONV_KERNEL_SIZE - 1, HEAD_DIM), (0, 0)),
            source_history_ub,
        )
        vec_sync_all()

    @jit
    def load_weight(self, conv_weight_gm):
        """按权重行步长将单头的四行权重直接写入第一组 UB 槽位。"""
        # 单头路径只写第一组 [4, 128]，其余两组留给 N384 路径。
        conv_weight_ub = tile_slice(
            self.conv_weights_ub, (CONV_KERNEL_SIZE, HEAD_DIM), (0, 0)
        )
        # 连续权重整块搬运。展平权重的行步长跨越全部 QKV 通道，按卷积核位置逐行读取。
        if const_expr(conv_weight_gm.stride[0] == HEAD_DIM):
            mem_copy(conv_weight_ub, conv_weight_gm)
        else:
            for tap in range(CONV_KERNEL_SIZE):
                mem_copy(
                    conv_weight_ub[tap : tap + 1, None],
                    conv_weight_gm[tap : tap + 1, None],
                )
        vec_sync_all()

    @jit
    def convolve_sequence(self, batch_idx: int, projection_ub, conv_weight_ub):
        """处理块内第 batch_idx 个请求，输入为 FP32 投影，输出和历史以 BF16 保存。"""
        # 每次处理一个请求的一个头，沿通道分段，每段按时间顺序计算全部 token。
        with vf(mode="simd"):
            fp32_mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            for segment in range(HEAD_DIM // FP32_VECTOR_SIZE):
                segment_offset = segment * FP32_VECTOR_SIZE
                # t3、t2、t1 分别表示当前 token 之前第 3、2、1 个输入，按从旧到新的顺序加载。
                input_t3_bf16 = vload_unpack(
                    self.history_ub, segment_offset, unpack_mode=UnpackMode.B16_TO_B32
                )
                input_t3 = vcast(input_t3_bf16, dtypes.float32, mask=fp32_mask)
                input_t2_bf16 = vload_unpack(
                    self.history_ub,
                    HEAD_DIM + segment_offset,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
                input_t2 = vcast(input_t2_bf16, dtypes.float32, mask=fp32_mask)
                input_t1_bf16 = vload_unpack(
                    self.history_ub,
                    2 * HEAD_DIM + segment_offset,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
                input_t1 = vcast(input_t1_bf16, dtypes.float32, mask=fp32_mask)

                # 四个卷积核位置依次对应三行历史和当前输入，权重在整个序列内复用。
                weight_t3_bf16 = vload_unpack(
                    conv_weight_ub, segment_offset, unpack_mode=UnpackMode.B16_TO_B32
                )
                weight_t3 = vcast(weight_t3_bf16, dtypes.float32, mask=fp32_mask)
                weight_t2_bf16 = vload_unpack(
                    conv_weight_ub,
                    HEAD_DIM + segment_offset,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
                weight_t2 = vcast(weight_t2_bf16, dtypes.float32, mask=fp32_mask)
                weight_t1_bf16 = vload_unpack(
                    conv_weight_ub,
                    2 * HEAD_DIM + segment_offset,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
                weight_t1 = vcast(weight_t1_bf16, dtypes.float32, mask=fp32_mask)
                weight_current_bf16 = vload_unpack(
                    conv_weight_ub,
                    3 * HEAD_DIM + segment_offset,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
                weight_current = vcast(
                    weight_current_bf16, dtypes.float32, mask=fp32_mask
                )

                for seq_idx in range(self.seq_len):
                    token_idx = batch_idx * self.seq_len + seq_idx
                    token_offset = token_idx * HEAD_DIM
                    # 将块内请求编号和序列位置映射到投影行，输入和输出使用相同的元素偏移。
                    element_offset = token_offset + segment_offset
                    current_input = vload(projection_ub, element_offset)

                    # 当前乘加使用 FP32 原值，状态回写和后续滑窗使用舍入后的 BF16 值。
                    current_bf16 = vcast(current_input, dtypes.bfloat16, mask=fp32_mask)
                    # 按原有两组乘加顺序计算四点卷积，避免改变 FP32 舍入顺序。
                    product_t2 = vmul(input_t2, weight_t2, mask=fp32_mask)
                    sum_t3_t2 = vmadd(input_t3, weight_t3, product_t2, mask=fp32_mask)
                    product_current = vmul(
                        current_input, weight_current, mask=fp32_mask
                    )
                    sum_t1_current = vmadd(
                        input_t1, weight_t1, product_current, mask=fp32_mask
                    )
                    conv_sum = vadd(sum_t3_t2, sum_t1_current, mask=fp32_mask)

                    # SiLU(x) = x / (1 + exp(-x))，沿用普通精度除法。
                    neg_conv_sum = vneg(conv_sum, mask=fp32_mask)
                    exp_neg_sum = vexp(neg_conv_sum, mask=fp32_mask)
                    silu_denom = vadds(exp_neg_sum, 1.0, mask=fp32_mask)
                    silu_output = vdiv(
                        conv_sum, silu_denom, mask=fp32_mask, precision_mode=False
                    )
                    silu_bf16 = vcast(silu_output, dtypes.bfloat16, mask=fp32_mask)

                    # 激活结果和用于状态回写的输入分别写入两个 UB 缓冲区。
                    vstore_pack(
                        self.conv_output_ub,
                        element_offset,
                        silu_bf16,
                        fp32_mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        self.conv_input_ub,
                        element_offset,
                        current_bf16,
                        fp32_mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )

                    # 向前滑动一行，将当前输入作为下一步最近的历史值。
                    input_t3 = input_t2
                    input_t2 = input_t1
                    input_t1 = vcast(current_bf16, dtypes.float32, mask=fp32_mask)

                # 将序列末尾的三行历史按原顺序写回当前通道段。
                history_t3_bf16 = vcast(input_t3, dtypes.bfloat16, mask=fp32_mask)
                history_t2_bf16 = vcast(input_t2, dtypes.bfloat16, mask=fp32_mask)
                history_t1_bf16 = vcast(input_t1, dtypes.bfloat16, mask=fp32_mask)
                vstore_pack(
                    self.history_ub,
                    segment_offset,
                    history_t3_bf16,
                    fp32_mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    self.history_ub,
                    HEAD_DIM + segment_offset,
                    history_t2_bf16,
                    fp32_mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    self.history_ub,
                    2 * HEAD_DIM + segment_offset,
                    history_t1_bf16,
                    fp32_mask,
                    pack_mode=PackMode.B32_TO_B16,
                )

    @jit
    def zero_sequence(self, batch_idx: int):
        """对无有效状态槽的请求，将对应序列的输出清零。"""
        with vf(mode="simd"):
            bf16_mask, _ = update_mask(HEAD_DIM, elem_bits=16)
            zero = vdups(0.0, dtypes.bfloat16, mask=bf16_mask)
            for seq_idx in range(self.seq_len):
                token_idx = batch_idx * self.seq_len + seq_idx
                vstore(self.conv_output_ub, token_idx * HEAD_DIM, zero, bf16_mask)
            vmem_bar("vst_vld")


class _ConvWeightLoader:
    """按 Q/K/V 分组和头索引加载一组卷积权重。"""

    @jit
    def load_conv_weight(
        self, conv_weight_ub, conv_weight_gm, channel_idx, channel_count
    ):
        """从展平、分头或共享权重布局中加载指定通道的四行卷积权重。"""
        # 二维权重按通道切片，四维权重按头选取，三维权重在同一投影的各头间共享。
        if const_expr(len(conv_weight_gm.shape) == 2):
            mem_copy(
                conv_weight_ub,
                tile_slice(
                    conv_weight_gm, (CONV_KERNEL_SIZE, HEAD_DIM), (0, channel_idx)
                ),
            )
        elif const_expr(len(conv_weight_gm.shape) == 4):
            qkv_idx = channel_idx // (channel_count // 3)
            head_idx = channel_idx % (channel_count // 3)
            mem_copy(
                conv_weight_ub,
                conv_weight_gm[qkv_idx, head_idx, None, None].view(
                    CONV_KERNEL_SIZE, HEAD_DIM
                ),
            )
        else:
            qkv_idx = channel_idx // (channel_count // 3)
            mem_copy(
                conv_weight_ub,
                conv_weight_gm[qkv_idx, None, None].view(CONV_KERNEL_SIZE, HEAD_DIM),
            )


class ConvSequence(_ConvWeightLoader):
    """使用调用方提供的 PA 状态步长执行变长 Conv/SiLU。"""

    def __init__(
        self,
        use_token_window=False,
        use_aiv_subblocks=False,
        use_fixed_seq_len=False,
        *,
        precise_silu_div=False,
    ):
        """按需截取 token 窗口、启用 AIV 子块分工，并选择定长或累积长度寻址。"""
        # 窗口只处理当前 token 区间；定长寻址与窗口截取可以同时启用。
        self.use_token_window = use_token_window
        # 混合执行时，每个核的两个 AIV 子块分别领取任务。
        self.use_aiv_subblocks = use_aiv_subblocks
        # 定长请求由序列长度推导边界，变长请求从 cu_seqlens 读取。
        self.use_fixed_seq_len = use_fixed_seq_len
        # 仅控制 SiLU 的除法精度，保持原有卷积乘加和历史状态舍入顺序。
        self.precise_silu_div = bool(precise_silu_div)
        # 卷积前的三个历史 token，BF16 [3, 128]。
        self.history_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3, HEAD_DIM)))
        # 四个卷积核位置的权重，BF16 [4, 128]。
        self.conv_weights_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL_SIZE, HEAD_DIM))
        )
        # 卷积前的投影结果，FP32 [1, 128]。
        self.projection_ub = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, HEAD_DIM))
        )
        # 用于回写状态的舍入后输入，BF16 [1, 128]。
        self.conv_input_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, HEAD_DIM))
        )
        # 卷积和 SiLU 的输出，BF16 [1, 128]。
        self.conv_output_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, HEAD_DIM))
        )

    @jit
    def convolve(
        self,
        conv_output,
        projection,
        conv_state,
        state_indices,
        accepted_tokens,
        cu_seqlens,
        conv_weight_gm,
        state_stride,
        window_start=0,
        window_end=0,
        first_batch=0,
        fixed_seq_len=0,
        fixed_channel=-1,
    ):
        """按请求和通道执行卷积。定长路径按序列长度定位，变长路径用 cu_seqlens 定位。

        窗口范围为 [window_start, window_end)，fixed_channel 为负时遍历全部通道。
        state_indices 指定状态槽，accepted_tokens 决定从哪一行读取历史。
        """
        state_width = projection.shape[1]
        channel_count = state_width // HEAD_DIM
        first_task, task_stride = get_block_idx(), get_block_num()
        if const_expr(self.use_aiv_subblocks):
            first_task, task_stride = (
                first_task * 2 + get_subblock_id(),
                task_stride * 2,
            )
        task_count = state_indices.shape[0] * channel_count
        if fixed_channel >= 0:
            first_task, task_stride = get_subblock_id(), 2
            task_count = state_indices.shape[0]
        for task_idx in range(first_task, task_count, task_stride):
            batch_idx = task_idx if fixed_channel >= 0 else task_idx // channel_count
            channel_idx = (
                fixed_channel if fixed_channel >= 0 else task_idx % channel_count
            )
            state_slot = dtypes.int64(state_indices[batch_idx])
            accepted_count = dtypes.int64(accepted_tokens[batch_idx])
            if const_expr(self.use_fixed_seq_len):
                sequence_start = (first_batch + batch_idx) * fixed_seq_len
                sequence_end = sequence_start + fixed_seq_len
            else:
                sequence_start = dtypes.int64(cu_seqlens[batch_idx])
                sequence_end = dtypes.int64(cu_seqlens[batch_idx + 1])
            start_row = sequence_start
            end_row = sequence_end
            record_offset = dtypes.int64(0)
            if const_expr(self.use_token_window):
                start_row = (
                    0
                    if sequence_start < window_start
                    else sequence_start - window_start
                )
                end_row = (
                    sequence_end - window_start
                    if sequence_end < window_end
                    else window_end - window_start
                )
                record_offset = start_row + window_start - sequence_start
            history_offset = accepted_count - 1 if accepted_count > 0 else 0
            if const_expr(self.use_token_window):
                # 跨窗口续算时，前一窗口已在状态池保存最近三行投影。
                if record_offset > 0:
                    history_offset = record_offset - 1
            channel_base = state_slot * state_stride + channel_idx * HEAD_DIM
            history_begin = state_slot * state_stride + history_offset * state_width
            history_gm = conv_state[
                history_begin : history_begin + 3 * state_width,
            ].view(3, state_width)[
                None, channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM
            ]
            mem_copy(self.history_ub, history_gm)
            self.load_conv_weight(
                self.conv_weights_ub, conv_weight_gm, channel_idx, channel_count
            )
            if record_offset == 0:
                mem_copy(
                    conv_state[
                        state_slot * state_stride : state_slot * state_stride
                        + 2 * state_width,
                    ].view(2, state_width)[
                        None, channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM
                    ],
                    self.history_ub[1:3, None],
                )
            for token_idx in range(start_row, end_row):
                mem_copy(
                    self.projection_ub,
                    tile_slice(projection, (1, HEAD_DIM), (token_idx, channel_idx)),
                )
                with vf(mode="simd"):
                    fp32_mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                    for segment in range(HEAD_DIM // FP32_VECTOR_SIZE):
                        segment_offset = segment * FP32_VECTOR_SIZE
                        # 按时间从旧到新读取前三个输入，t3、t2、t1 表示距当前 token 的步数。
                        input_t3_bf16 = vload_unpack(
                            self.history_ub,
                            segment_offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        )
                        input_t3 = vcast(input_t3_bf16, dtypes.float32, mask=fp32_mask)
                        input_t2_bf16 = vload_unpack(
                            self.history_ub,
                            HEAD_DIM + segment_offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        )
                        input_t2 = vcast(input_t2_bf16, dtypes.float32, mask=fp32_mask)
                        input_t1_bf16 = vload_unpack(
                            self.history_ub,
                            2 * HEAD_DIM + segment_offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        )
                        input_t1 = vcast(input_t1_bf16, dtypes.float32, mask=fp32_mask)
                        current_input = vload(self.projection_ub, segment_offset)
                        # 四个权重依次对应前三个输入和当前输入。
                        weight_t3_bf16 = vload_unpack(
                            self.conv_weights_ub,
                            segment_offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        )
                        weight_t3 = vcast(
                            weight_t3_bf16, dtypes.float32, mask=fp32_mask
                        )
                        weight_t2_bf16 = vload_unpack(
                            self.conv_weights_ub,
                            HEAD_DIM + segment_offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        )
                        weight_t2 = vcast(
                            weight_t2_bf16, dtypes.float32, mask=fp32_mask
                        )
                        weight_t1_bf16 = vload_unpack(
                            self.conv_weights_ub,
                            2 * HEAD_DIM + segment_offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        )
                        weight_t1 = vcast(
                            weight_t1_bf16, dtypes.float32, mask=fp32_mask
                        )
                        weight_current_bf16 = vload_unpack(
                            self.conv_weights_ub,
                            3 * HEAD_DIM + segment_offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        )
                        weight_current = vcast(
                            weight_current_bf16, dtypes.float32, mask=fp32_mask
                        )
                        # 四点卷积分两组累加，当前输入使用 FP32 原值。
                        product_t2 = vmul(input_t2, weight_t2, mask=fp32_mask)
                        sum_t3_t2 = vmadd(
                            input_t3, weight_t3, product_t2, mask=fp32_mask
                        )
                        product_current = vmul(
                            current_input, weight_current, mask=fp32_mask
                        )
                        sum_t1_current = vmadd(
                            input_t1, weight_t1, product_current, mask=fp32_mask
                        )
                        conv_sum = vadd(sum_t3_t2, sum_t1_current, mask=fp32_mask)
                        # SiLU 除法沿用该路径的精度模式。
                        silu_output = vdiv(
                            conv_sum,
                            vadds(
                                vexp(vneg(conv_sum, mask=fp32_mask), mask=fp32_mask),
                                1.0,
                                mask=fp32_mask,
                            ),
                            mask=fp32_mask,
                            precision_mode=self.precise_silu_div,
                        )
                        # 输入先舍入到 BF16，供状态回写和下一步滑窗使用。
                        current_bf16 = vcast(
                            current_input, dtypes.bfloat16, mask=fp32_mask
                        )
                        vstore_pack(
                            self.conv_output_ub,
                            segment_offset,
                            vcast(silu_output, dtypes.bfloat16, mask=fp32_mask),
                            fp32_mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                        vstore_pack(
                            self.conv_input_ub,
                            segment_offset,
                            current_bf16,
                            fp32_mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                        vstore_pack(
                            self.history_ub,
                            segment_offset,
                            vcast(input_t2, dtypes.bfloat16, mask=fp32_mask),
                            fp32_mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                        vstore_pack(
                            self.history_ub,
                            HEAD_DIM + segment_offset,
                            vcast(input_t1, dtypes.bfloat16, mask=fp32_mask),
                            fp32_mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                        vstore_pack(
                            self.history_ub,
                            2 * HEAD_DIM + segment_offset,
                            current_bf16,
                            fp32_mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    vmem_bar("vst_vld")
                mem_copy(
                    tile_slice(conv_output, (1, HEAD_DIM), (token_idx, channel_idx)),
                    self.conv_output_ub,
                )
                target_begin = (
                    channel_base
                    + (token_idx - start_row + record_offset + 2) * state_width
                )
                mem_copy(
                    conv_state[target_begin : target_begin + HEAD_DIM,].view(
                        1, HEAD_DIM
                    ),
                    self.conv_input_ub,
                )


class ConvWindowBase(_ConvWeightLoader):
    """共用窗口卷积缓冲区、四点卷积、SiLU 和状态回写。"""

    def __init__(self, seq_len, precise_silu_div):
        """按序列长度分配双缓冲区，precise_silu_div 只控制 SiLU 除法精度。"""
        self.seq_len = seq_len
        # 状态保留两行历史值，再追加本窗口舍入后的输入。
        self.state_rows = seq_len + 2
        self.precise_silu_div = bool(precise_silu_div)
        # 卷积前的三个历史 token，双缓冲，每槽 BF16 [3, 128]。
        self.history_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((3, HEAD_DIM)), depth=2
        )
        self.history_ub = None
        # 四个卷积核位置的权重，双缓冲，每槽 BF16 [4, 128]。
        self.conv_weights_ub_ring = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((CONV_KERNEL_SIZE, HEAD_DIM)),
            depth=2,
        )
        self.conv_weights_ub = None
        # 卷积前的投影结果，双缓冲，每槽 FP32 [seq_len, 128]。
        self.projection_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((seq_len, HEAD_DIM)), depth=2
        )
        self.projection_ub = None
        # 用于回写状态的舍入后输入，BF16 [seq_len, 128]。
        self.conv_input_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((seq_len, HEAD_DIM))
        )
        # 卷积和 SiLU 的输出，BF16 [seq_len, 128]。
        self.conv_output_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((seq_len, HEAD_DIM))
        )

    @jit
    def compute_window(
        self,
        conv_output,
        conv_state,
        state_slot,
        state_stride,
        state_width,
        start_row,
        channel_idx,
    ):
        """按时间顺序计算整个窗口，保留两行历史并追加本窗口的投影输入。"""
        state = conv_state[
            state_slot * state_stride : state_slot * state_stride
            + self.state_rows * state_width,
        ].view(self.state_rows, state_width)
        mem_copy(
            state[0:2, channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM],
            self.history_ub[1:3, None],
        )
        with vf(mode="simd"):
            fp32_mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            for segment in range(HEAD_DIM // FP32_VECTOR_SIZE):
                segment_offset = segment * FP32_VECTOR_SIZE
                # 按时间从旧到新读取前三个输入，t3、t2、t1 表示距当前 token 的步数。
                input_t3_bf16 = vload_unpack(
                    self.history_ub, segment_offset, unpack_mode=UnpackMode.B16_TO_B32
                )
                input_t3 = vcast(input_t3_bf16, dtypes.float32, mask=fp32_mask)
                input_t2_bf16 = vload_unpack(
                    self.history_ub,
                    HEAD_DIM + segment_offset,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
                input_t2 = vcast(input_t2_bf16, dtypes.float32, mask=fp32_mask)
                input_t1_bf16 = vload_unpack(
                    self.history_ub,
                    2 * HEAD_DIM + segment_offset,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
                input_t1 = vcast(input_t1_bf16, dtypes.float32, mask=fp32_mask)
                # 四个权重依次对应前三个输入和当前输入。
                weight_t3_bf16 = vload_unpack(
                    self.conv_weights_ub,
                    segment_offset,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
                weight_t3 = vcast(weight_t3_bf16, dtypes.float32, mask=fp32_mask)
                weight_t2_bf16 = vload_unpack(
                    self.conv_weights_ub,
                    HEAD_DIM + segment_offset,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
                weight_t2 = vcast(weight_t2_bf16, dtypes.float32, mask=fp32_mask)
                weight_t1_bf16 = vload_unpack(
                    self.conv_weights_ub,
                    2 * HEAD_DIM + segment_offset,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
                weight_t1 = vcast(weight_t1_bf16, dtypes.float32, mask=fp32_mask)
                weight_current_bf16 = vload_unpack(
                    self.conv_weights_ub,
                    3 * HEAD_DIM + segment_offset,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
                weight_current = vcast(
                    weight_current_bf16, dtypes.float32, mask=fp32_mask
                )
                for seq_idx in range(self.seq_len):
                    token_offset = seq_idx * HEAD_DIM + segment_offset
                    current_input = vload(self.projection_ub, token_offset)
                    # 四点卷积分两组累加，当前输入使用 FP32 原值。
                    product_t2 = vmul(input_t2, weight_t2, mask=fp32_mask)
                    sum_t3_t2 = vmadd(input_t3, weight_t3, product_t2, mask=fp32_mask)
                    product_current = vmul(
                        current_input, weight_current, mask=fp32_mask
                    )
                    sum_t1_current = vmadd(
                        input_t1, weight_t1, product_current, mask=fp32_mask
                    )
                    conv_sum = vadd(sum_t3_t2, sum_t1_current, mask=fp32_mask)
                    # SiLU 除法沿用该路径的精度模式。
                    silu_output = vdiv(
                        conv_sum,
                        vadds(
                            vexp(vneg(conv_sum, mask=fp32_mask), mask=fp32_mask),
                            1.0,
                            mask=fp32_mask,
                        ),
                        mask=fp32_mask,
                        precision_mode=self.precise_silu_div,
                    )
                    # 输入先舍入到 BF16，供状态回写和下一步滑窗使用。
                    current_bf16 = vcast(current_input, dtypes.bfloat16, mask=fp32_mask)
                    vstore_pack(
                        self.conv_output_ub,
                        token_offset,
                        vcast(silu_output, dtypes.bfloat16, mask=fp32_mask),
                        fp32_mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        self.conv_input_ub,
                        token_offset,
                        current_bf16,
                        fp32_mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    input_t3 = input_t2
                    input_t2 = input_t1
                    input_t1 = vcast(current_bf16, dtypes.float32, mask=fp32_mask)
        mem_copy(
            conv_output[
                start_row : start_row + self.seq_len,
                channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM,
            ],
            self.conv_output_ub,
        )
        mem_copy(
            state[
                2 : self.state_rows,
                channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM,
            ],
            self.conv_input_ub,
        )


class ConvWindowS6(ConvWindowBase):
    """按通道或展平任务分配 S6 窗口，支持权重复用和预取同步。"""

    def __init__(
        self,
        precise_silu_div=False,
        single_aiv=False,
        reuse_channel_weight=False,
        return_state_slot=True,
    ):
        """配置单 AIV 分工、固定通道权重复用及预取时是否返回状态槽号。"""
        self.single_aiv = bool(single_aiv)
        self.reuse_channel_weight = bool(reuse_channel_weight)
        # 复用权重时，回写依赖预取返回的槽号。
        self.return_state_slot = self.reuse_channel_weight or bool(return_state_slot)
        super().__init__(6, precise_silu_div)

    @jit
    def prefetch(
        self,
        history_ub,
        conv_weight_ub,
        projection_ub,
        projection,
        conv_state,
        state_indices,
        accepted_tokens,
        conv_weight_gm,
        state_stride,
        window_start,
        first_batch,
        fixed_channel,
        task_idx,
        projection_ready_flag=None,
        prefetch_history_first=False,
    ):
        """预取历史和可选权重，按投影就绪标志控制六行输入的搬运时机。"""
        channel_count = projection.shape[1] // HEAD_DIM
        batch_idx = task_idx if fixed_channel >= 0 else task_idx // channel_count
        channel_idx = fixed_channel if fixed_channel >= 0 else task_idx % channel_count
        state_slot = dtypes.int64(state_indices[batch_idx])
        accepted_count = dtypes.int64(accepted_tokens[batch_idx])
        start_row = (first_batch + batch_idx) * 6 - window_start
        history_row = accepted_count - 1 if accepted_count > 0 else 0
        history = conv_state[
            state_slot * state_stride + history_row * projection.shape[1] : state_slot
            * state_stride
            + (history_row + 3) * projection.shape[1],
        ].view(3, projection.shape[1])
        mem_copy(
            history_ub,
            history[None, channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM],
        )
        if const_expr(conv_weight_ub is not None):
            self.load_conv_weight(
                conv_weight_ub, conv_weight_gm, channel_idx, channel_count
            )
        if const_expr(projection_ready_flag is not None):
            if prefetch_history_first:
                vec_sync_block_wait(PIPE.S, projection_ready_flag, mode=2)
        mem_copy(
            projection_ub,
            projection[
                start_row : start_row + 6,
                channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM,
            ],
        )
        if const_expr(self.return_state_slot):
            return state_slot

    @jit
    def convolve(
        self,
        conv_output,
        projection,
        conv_state,
        state_indices,
        accepted_tokens,
        cu_seqlens,
        conv_weight_gm,
        state_stride,
        window_start=0,
        window_end=0,
        first_batch=0,
        fixed_seq_len=6,
        fixed_channel=-1,
        projection_ready_flag=None,
        prefetch_history_first=False,
    ):
        """按固定通道或展平任务调度 S6，交叠下一请求预取与当前窗口计算。"""
        if const_expr(projection_ready_flag is not None):
            if not prefetch_history_first:
                vec_sync_block_wait(PIPE.S, projection_ready_flag, mode=2)
        state_width = projection.shape[1]
        channel_count = state_width // HEAD_DIM
        first_task = get_block_idx() * 2 + get_subblock_id()
        task_stride = get_block_num() * 2
        task_count = state_indices.shape[0] * channel_count
        if fixed_channel >= 0:
            first_task = get_subblock_id()
            task_stride = 2
            task_count = state_indices.shape[0]
            if const_expr(self.single_aiv):
                first_task = 0
                task_stride = 1
        # 固定通道在一次调用内只加载一组权重。
        if const_expr(self.reuse_channel_weight):
            self.load_conv_weight(
                self.conv_weights_ub_ring.next_write(),
                conv_weight_gm,
                fixed_channel,
                channel_count,
            )
            self.conv_weights_ub = self.conv_weights_ub_ring.next_read()
        prefetched_state_slot = dtypes.int64(0)
        if first_task < task_count:
            self.history_ub = self.history_ub_ring.next_write()
            weight_slot_ub = None
            if const_expr(not self.reuse_channel_weight):
                self.conv_weights_ub = self.conv_weights_ub_ring.next_write()
                weight_slot_ub = self.conv_weights_ub
            self.projection_ub = self.projection_ub_ring.next_write()
            next_state_slot = self.prefetch(
                self.history_ub,
                weight_slot_ub,
                self.projection_ub,
                projection,
                conv_state,
                state_indices,
                accepted_tokens,
                conv_weight_gm,
                state_stride,
                window_start,
                first_batch,
                fixed_channel,
                first_task,
                projection_ready_flag,
                prefetch_history_first,
            )
            if const_expr(self.return_state_slot):
                prefetched_state_slot = next_state_slot
        for task_idx in range(first_task, task_count, task_stride):
            state_slot = prefetched_state_slot
            self.history_ub = self.history_ub_ring.next_read()
            if const_expr(not self.reuse_channel_weight):
                self.conv_weights_ub = self.conv_weights_ub_ring.next_read()
            self.projection_ub = self.projection_ub_ring.next_read()
            # 计算当前请求时预取下一请求。
            if task_idx + task_stride < task_count:
                history_slot_ub = None
                # 保持 B1 路径选取缓冲槽的顺序，避免改变标量指令顺序。
                if const_expr(not self.return_state_slot):
                    history_slot_ub = self.history_ub_ring.next_write()
                weight_slot_ub = None
                if const_expr(not self.reuse_channel_weight):
                    weight_slot_ub = self.conv_weights_ub_ring.next_write()
                if const_expr(self.return_state_slot):
                    history_slot_ub = self.history_ub_ring.next_write()
                next_state_slot = self.prefetch(
                    history_slot_ub,
                    weight_slot_ub,
                    self.projection_ub_ring.next_write(),
                    projection,
                    conv_state,
                    state_indices,
                    accepted_tokens,
                    conv_weight_gm,
                    state_stride,
                    window_start,
                    first_batch,
                    fixed_channel,
                    task_idx + task_stride,
                )
                if const_expr(self.return_state_slot):
                    prefetched_state_slot = next_state_slot
            batch_idx = task_idx if fixed_channel >= 0 else task_idx // channel_count
            channel_idx = (
                fixed_channel if fixed_channel >= 0 else task_idx % channel_count
            )
            if const_expr(not self.reuse_channel_weight):
                state_slot = dtypes.int64(state_indices[batch_idx])
            start_row = (first_batch + batch_idx) * 6 - window_start
            self.compute_window(
                conv_output,
                conv_state,
                state_slot,
                state_stride,
                state_width,
                start_row,
                channel_idx,
            )


class ConvBlockS6(_ConvWeightLoader):
    """按请求分块预取、计算并回写 S6 卷积结果。"""

    def __init__(self, precise_silu_div=False, single_aiv=False):
        """每块最多处理 8 个请求，固定通道可由单个 AIV 处理或两个 AIV 交错处理。"""
        self.precise_silu_div = bool(precise_silu_div)
        self.single_aiv = bool(single_aiv)
        self.block_size = 8
        # 卷积前的三个历史 token，双缓冲，每槽 BF16 [8, 3, 128]。
        self.history_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((8, 3, HEAD_DIM)), depth=2
        )
        # 卷积前的投影结果，双缓冲，每槽 FP32 [8, 6, 128]。
        self.projection_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((8, 6, HEAD_DIM)), depth=2
        )
        # 卷积和 SiLU 的输出，双缓冲，每槽 BF16 [8, 6, 128]。
        self.conv_output_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((8, 6, HEAD_DIM)), depth=2
        )
        # 回写状态，每个请求保留两行历史并追加六行输入，双缓冲，每槽 BF16 [8, 8, 128]。
        self.state_output_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((8, 8, HEAD_DIM)), depth=2
        )
        # 四个卷积核位置的权重，BF16 [4, 128]。
        self.conv_weights_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL_SIZE, HEAD_DIM))
        )
        self.history_ub = None
        self.projection_ub = None
        self.conv_output_ub = None
        self.state_output_ub = None

    @jit
    def active_batches(self, total_batches, batch_start, batch_stride):
        """按起始请求和分配步长计算当前块的有效请求数，尾块不超过剩余请求数。"""
        batch_count = (total_batches - batch_start + batch_stride - 1) // batch_stride
        if batch_count > self.block_size:
            batch_count = self.block_size
        return batch_count

    @jit
    def prefetch_block(
        self,
        history_ub,
        projection_ub,
        projection,
        conv_state,
        state_indices,
        accepted_tokens,
        state_stride,
        window_start,
        first_batch,
        channel_idx,
        batch_start,
        batch_stride,
    ):
        """按步长搬入投影和历史，返回块内各请求在状态池中的槽号。"""
        state_width = projection.shape[1]
        batch_count = self.active_batches(
            state_indices.shape[0], batch_start, batch_stride
        )
        start_row = (first_batch + batch_start) * 6 - window_start
        if const_expr(self.single_aiv) and batch_count == self.block_size:
            source = from_tensor(
                projection.flatten()[
                    start_row * state_width + channel_idx * HEAD_DIM :
                ],
                layout=make_layout(
                    (self.block_size, 6, HEAD_DIM),
                    stride=(batch_stride * 6 * state_width, state_width, 1),
                ),
            )
            mem_copy(projection_ub, source, options=copy_options(engine="nddma"))
        else:
            source = from_tensor(
                projection.flatten()[
                    start_row * state_width + channel_idx * HEAD_DIM :
                ],
                layout=make_layout(
                    (batch_count, 6, HEAD_DIM),
                    stride=(batch_stride * 6 * state_width, state_width, 1),
                ),
            )
            mem_copy(
                projection_ub[0:batch_count, None, None],
                source,
                options=copy_options(engine="nddma"),
            )
        # 编译期展开每个块内位置，尾块只有有效请求才读取状态池。
        # slots[request_idx] 保存该请求的状态池槽号，无效位置不参与回写。
        slots = ()
        for request_idx in range_constexpr(self.block_size):
            state_slot = dtypes.int64(0)
            if batch_count > request_idx:
                batch_idx = batch_start + request_idx * batch_stride
                state_slot = dtypes.int64(state_indices[batch_idx])
                accepted_count = dtypes.int64(accepted_tokens[batch_idx])
                history_row = accepted_count - 1 if accepted_count > 0 else 0
                history = conv_state[
                    state_slot * state_stride + history_row * state_width : state_slot
                    * state_stride
                    + (history_row + 3) * state_width
                ].view(3, state_width)
                mem_copy(
                    history_ub[request_idx, None, None].view(3, HEAD_DIM),
                    history[
                        None, channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM
                    ],
                )
            slots = slots + (state_slot,)
        return slots

    @jit
    def store_block(
        self,
        conv_output,
        conv_state,
        state_stride,
        state_width,
        channel_idx,
        start_row,
        batch_stride,
        batch_count,
        current_slots,
        output_ub,
        state_ub,
    ):
        """按当前块的槽号回写状态，按请求分配方式写出卷积结果。"""
        # 连续分配时一次写出整块；交错分配时由下方循环分别写出各请求。
        if const_expr(self.single_aiv):
            target = from_tensor(
                conv_output.flatten()[
                    start_row * state_width + channel_idx * HEAD_DIM :
                ],
                layout=make_layout(
                    (batch_count * 6, HEAD_DIM), stride=(state_width, 1)
                ),
            )
            source = from_tensor(
                output_ub, layout=make_layout((batch_count * 6, HEAD_DIM))
            )
            mem_copy(target, source)
        for request_idx in range_constexpr(self.block_size):
            if batch_count > request_idx:
                state_slot = current_slots[request_idx]
                state = conv_state[
                    state_slot * state_stride : state_slot * state_stride
                    + 8 * state_width
                ].view(8, state_width)
                mem_copy(
                    state[None, channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM],
                    state_ub[request_idx, None, None].view(8, HEAD_DIM),
                )
                if const_expr(not self.single_aiv):
                    output_row = start_row + request_idx * batch_stride * 6
                    mem_copy(
                        conv_output[
                            output_row : output_row + 6,
                            channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM,
                        ],
                        output_ub[request_idx, None, None].view(6, HEAD_DIM),
                    )

    @jit
    def convolve(
        self,
        conv_output,
        projection,
        conv_state,
        state_indices,
        accepted_tokens,
        cu_seqlens,
        conv_weight_gm,
        state_stride,
        window_start=0,
        window_end=0,
        first_batch=0,
        fixed_seq_len=6,
        fixed_channel=-1,
    ):
        """按块处理固定通道的 S6 请求，预取下一块时保留当前块的状态槽号。"""
        state_width = projection.shape[1]
        channel_count = state_width // HEAD_DIM
        channel_idx = fixed_channel
        first_batch_idx = get_subblock_id()
        batch_stride = 2
        if const_expr(self.single_aiv):
            first_batch_idx = 0
            batch_stride = 1
        self.load_conv_weight(
            self.conv_weights_ub, conv_weight_gm, channel_idx, channel_count
        )
        prefetched_slots = self.prefetch_block(
            self.history_ub_ring.next_write(),
            self.projection_ub_ring.next_write(),
            projection,
            conv_state,
            state_indices,
            accepted_tokens,
            state_stride,
            window_start,
            first_batch,
            channel_idx,
            first_batch_idx,
            batch_stride,
        )
        for batch_start in range(
            first_batch_idx, state_indices.shape[0], self.block_size * batch_stride
        ):
            self.history_ub = self.history_ub_ring.next_read()
            self.projection_ub = self.projection_ub_ring.next_read()
            batch_count = self.active_batches(
                state_indices.shape[0], batch_start, batch_stride
            )
            # 先保存当前块的状态池槽号，下一块预取只更新 prefetched_slots。
            current_slots = prefetched_slots
            if batch_start + self.block_size * batch_stride < state_indices.shape[0]:
                prefetched_slots = self.prefetch_block(
                    self.history_ub_ring.next_write(),
                    self.projection_ub_ring.next_write(),
                    projection,
                    conv_state,
                    state_indices,
                    accepted_tokens,
                    state_stride,
                    window_start,
                    first_batch,
                    channel_idx,
                    batch_start + self.block_size * batch_stride,
                    batch_stride,
                )
            self.conv_output_ub = self.conv_output_ub_ring.next_write()
            self.state_output_ub = self.state_output_ub_ring.next_write()
            self.compute_block(batch_count)
            output_ub = self.conv_output_ub_ring.next_read()
            state_ub = self.state_output_ub_ring.next_read()
            start_row = (first_batch + batch_start) * 6 - window_start
            self.store_block(
                conv_output,
                conv_state,
                state_stride,
                state_width,
                channel_idx,
                start_row,
                batch_stride,
                batch_count,
                current_slots,
                output_ub,
                state_ub,
            )

    @jit
    def compute_block(
        self,
        batch_count,
        projection_offset=0,
        valid_columns=HEAD_DIM,
        preserve_history=False,
    ):
        """对有效请求做六步卷积，分片路径用掩码限制尾段有效列。"""
        with vf(mode="simd"):
            fp32_mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            for request_idx in dsl_range(0, batch_count, 1, unroll=1):
                for segment in range(
                    (valid_columns + FP32_VECTOR_SIZE - 1) // FP32_VECTOR_SIZE
                ):
                    segment_offset = segment * FP32_VECTOR_SIZE
                    if const_expr(valid_columns < HEAD_DIM):
                        # 尾段只处理有效列，避免访问填充区。
                        valid_cols = valid_columns - segment_offset
                        if valid_cols > FP32_VECTOR_SIZE:
                            valid_cols = FP32_VECTOR_SIZE
                        fp32_mask, _ = update_mask(valid_cols, elem_bits=32)
                    # 按时间从旧到新读取前三个输入，t3、t2、t1 表示距当前 token 的步数。
                    input_t3_bf16 = vload_unpack(
                        self.history_ub,
                        request_idx * 3 * HEAD_DIM + segment_offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    input_t3 = vcast(input_t3_bf16, dtypes.float32, mask=fp32_mask)
                    input_t2_bf16 = vload_unpack(
                        self.history_ub,
                        request_idx * 3 * HEAD_DIM + (HEAD_DIM + segment_offset),
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    input_t2 = vcast(input_t2_bf16, dtypes.float32, mask=fp32_mask)
                    input_t1_bf16 = vload_unpack(
                        self.history_ub,
                        request_idx * 3 * HEAD_DIM + (2 * HEAD_DIM + segment_offset),
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    input_t1 = vcast(input_t1_bf16, dtypes.float32, mask=fp32_mask)
                    if const_expr(not preserve_history):
                        vstore_pack(
                            self.state_output_ub,
                            request_idx * 8 * HEAD_DIM + segment_offset,
                            vcast(input_t2, dtypes.bfloat16, mask=fp32_mask),
                            fp32_mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                        vstore_pack(
                            self.state_output_ub,
                            request_idx * 8 * HEAD_DIM + HEAD_DIM + segment_offset,
                            vcast(input_t1, dtypes.bfloat16, mask=fp32_mask),
                            fp32_mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    # 四个权重依次对应前三个输入和当前输入。
                    weight_t3_bf16 = vload_unpack(
                        self.conv_weights_ub,
                        segment_offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    weight_t3 = vcast(weight_t3_bf16, dtypes.float32, mask=fp32_mask)
                    weight_t2_bf16 = vload_unpack(
                        self.conv_weights_ub,
                        HEAD_DIM + segment_offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    weight_t2 = vcast(weight_t2_bf16, dtypes.float32, mask=fp32_mask)
                    weight_t1_bf16 = vload_unpack(
                        self.conv_weights_ub,
                        2 * HEAD_DIM + segment_offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    weight_t1 = vcast(weight_t1_bf16, dtypes.float32, mask=fp32_mask)
                    weight_current_bf16 = vload_unpack(
                        self.conv_weights_ub,
                        3 * HEAD_DIM + segment_offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    weight_current = vcast(
                        weight_current_bf16, dtypes.float32, mask=fp32_mask
                    )
                    for seq_idx in range(6):
                        token_offset = seq_idx * HEAD_DIM + segment_offset
                        current_input = vload(
                            self.projection_ub,
                            projection_offset
                            + request_idx * 6 * HEAD_DIM
                            + token_offset,
                        )
                        # 四点卷积分两组累加，当前输入使用 FP32 原值。
                        product_t2 = vmul(input_t2, weight_t2, mask=fp32_mask)
                        sum_t3_t2 = vmadd(
                            input_t3, weight_t3, product_t2, mask=fp32_mask
                        )
                        product_current = vmul(
                            current_input, weight_current, mask=fp32_mask
                        )
                        sum_t1_current = vmadd(
                            input_t1, weight_t1, product_current, mask=fp32_mask
                        )
                        conv_sum = vadd(sum_t3_t2, sum_t1_current, mask=fp32_mask)
                        # SiLU 除法沿用该路径的精度模式。
                        silu_output = vdiv(
                            conv_sum,
                            vadds(
                                vexp(vneg(conv_sum, mask=fp32_mask), mask=fp32_mask),
                                1.0,
                                mask=fp32_mask,
                            ),
                            mask=fp32_mask,
                            precision_mode=self.precise_silu_div,
                        )
                        # 输入先舍入到 BF16，供状态回写和下一步滑窗使用。
                        current_bf16 = vcast(
                            current_input, dtypes.bfloat16, mask=fp32_mask
                        )
                        vstore_pack(
                            self.conv_output_ub,
                            request_idx * 6 * HEAD_DIM + token_offset,
                            vcast(silu_output, dtypes.bfloat16, mask=fp32_mask),
                            fp32_mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                        vstore_pack(
                            self.state_output_ub,
                            request_idx * 8 * HEAD_DIM + 2 * HEAD_DIM + token_offset,
                            current_bf16,
                            fp32_mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                        input_t3 = input_t2
                        input_t2 = input_t1
                        input_t1 = vcast(current_bf16, dtypes.float32, mask=fp32_mask)


class ConvOnChipS6(_ConvWeightLoader):
    """每次向量计算处理一个 S6 请求，使用片上投影输入。"""

    def __init__(
        self, precise_silu_div=False, single_aiv=False, reuse_channel_weight=False
    ):
        """配置 S6 片上投影的 SiLU 精度、AIV 分工和通道权重复用。"""
        self.single_aiv = bool(single_aiv)
        self.reuse_channel_weight = bool(reuse_channel_weight)
        self.precise_silu_div = bool(precise_silu_div)
        # 卷积前的三个历史 token，双缓冲，每槽 BF16 [3, 128]。
        self.history_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((3, HEAD_DIM)), depth=2
        )
        self.history_ub = None
        # 四个卷积核位置的权重，双缓冲，每槽 BF16 [4, 128]。
        self.conv_weights_ub_ring = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((CONV_KERNEL_SIZE, HEAD_DIM)),
            depth=2,
        )
        self.conv_weights_ub = None
        # 卷积前的投影结果，双缓冲，每槽 FP32 [6, 128]。
        self.projection_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((6, HEAD_DIM)), depth=2
        )
        self.projection_ub = None
        # 用于回写状态的舍入后输入，BF16 [6, 128]。
        self.conv_input_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((6, HEAD_DIM))
        )
        # 卷积和 SiLU 的输出，BF16 [6, 128]。
        self.conv_output_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((6, HEAD_DIM))
        )

    @jit
    def prefetch(
        self,
        history_ub,
        conv_weight_ub,
        projection_ub,
        projection,
        conv_state,
        state_indices,
        accepted_tokens,
        conv_weight_gm,
        state_stride,
        window_start,
        first_batch,
        fixed_channel,
        task_idx,
    ):
        """按全局通道读取历史及权重，从当前片上分片读取六行投影。"""
        channel_count = (3 * 64 * HEAD_DIM) // HEAD_DIM
        batch_idx = task_idx if fixed_channel >= 0 else task_idx // channel_count
        channel_idx = fixed_channel if fixed_channel >= 0 else task_idx % channel_count
        state_slot = dtypes.int64(state_indices[batch_idx])
        accepted_count = dtypes.int64(accepted_tokens[batch_idx])
        start_row = (first_batch + batch_idx) * 6 - window_start
        history_row = accepted_count - 1 if accepted_count > 0 else 0
        history = conv_state[
            state_slot * state_stride + history_row * (3 * 64 * HEAD_DIM) : state_slot
            * state_stride
            + (history_row + 3) * (3 * 64 * HEAD_DIM),
        ].view(3, (3 * 64 * HEAD_DIM))
        mem_copy(
            history_ub,
            history[None, channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM],
        )
        if const_expr(conv_weight_ub is not None):
            self.load_conv_weight(
                conv_weight_ub, conv_weight_gm, channel_idx, channel_count
            )
        mem_copy(projection_ub, projection[start_row : start_row + 6, None])
        return state_slot

    @jit
    def convolve(
        self,
        conv_output,
        projection,
        conv_state,
        state_indices,
        accepted_tokens,
        cu_seqlens,
        conv_weight_gm,
        state_stride,
        window_start=0,
        window_end=0,
        first_batch=0,
        fixed_seq_len=6,
        fixed_channel=-1,
    ):
        """从片上投影分片读取六行输入，按全局通道位置写回输出和卷积状态。"""
        state_width = 3 * 64 * HEAD_DIM
        channel_count = state_width // HEAD_DIM
        first_task = get_block_idx() * 2 + get_subblock_id()
        task_stride = get_block_num() * 2
        task_count = state_indices.shape[0] * channel_count
        if fixed_channel >= 0:
            first_task = get_subblock_id()
            task_stride = 2
            task_count = state_indices.shape[0]
            if const_expr(self.single_aiv):
                first_task = 0
                task_stride = 1
        if const_expr(self.reuse_channel_weight):
            self.load_conv_weight(
                self.conv_weights_ub_ring.next_write(),
                conv_weight_gm,
                fixed_channel,
                channel_count,
            )
            self.conv_weights_ub = self.conv_weights_ub_ring.next_read()
        prefetched_state_slot = dtypes.int64(0)
        if first_task < task_count:
            self.history_ub = self.history_ub_ring.next_write()
            weight_slot_ub = None
            if const_expr(not self.reuse_channel_weight):
                self.conv_weights_ub = self.conv_weights_ub_ring.next_write()
                weight_slot_ub = self.conv_weights_ub
            self.projection_ub = self.projection_ub_ring.next_write()
            prefetched_state_slot = self.prefetch(
                self.history_ub,
                weight_slot_ub,
                self.projection_ub,
                projection,
                conv_state,
                state_indices,
                accepted_tokens,
                conv_weight_gm,
                state_stride,
                window_start,
                first_batch,
                fixed_channel,
                first_task,
            )
        for task_idx in range(first_task, task_count, task_stride):
            state_slot = prefetched_state_slot
            self.history_ub = self.history_ub_ring.next_read()
            if const_expr(not self.reuse_channel_weight):
                self.conv_weights_ub = self.conv_weights_ub_ring.next_read()
            self.projection_ub = self.projection_ub_ring.next_read()
            if task_idx + task_stride < task_count:
                weight_slot_ub = None
                if const_expr(not self.reuse_channel_weight):
                    weight_slot_ub = self.conv_weights_ub_ring.next_write()
                prefetched_state_slot = self.prefetch(
                    self.history_ub_ring.next_write(),
                    weight_slot_ub,
                    self.projection_ub_ring.next_write(),
                    projection,
                    conv_state,
                    state_indices,
                    accepted_tokens,
                    conv_weight_gm,
                    state_stride,
                    window_start,
                    first_batch,
                    fixed_channel,
                    task_idx + task_stride,
                )
            batch_idx = task_idx if fixed_channel >= 0 else task_idx // channel_count
            channel_idx = (
                fixed_channel if fixed_channel >= 0 else task_idx % channel_count
            )
            if const_expr(not self.reuse_channel_weight):
                state_slot = dtypes.int64(state_indices[batch_idx])
            start_row = (first_batch + batch_idx) * 6 - window_start
            state = conv_state[
                state_slot * state_stride : state_slot * state_stride + 8 * state_width,
            ].view(8, state_width)
            mem_copy(
                state[0:2, channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM],
                self.history_ub[1:3, None],
            )
            with vf(mode="simd"):
                fp32_mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                for segment in range(HEAD_DIM // FP32_VECTOR_SIZE):
                    segment_offset = segment * FP32_VECTOR_SIZE
                    # 按时间从旧到新读取前三个输入，t3、t2、t1 表示距当前 token 的步数。
                    input_t3_bf16 = vload_unpack(
                        self.history_ub,
                        segment_offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    input_t3 = vcast(input_t3_bf16, dtypes.float32, mask=fp32_mask)
                    input_t2_bf16 = vload_unpack(
                        self.history_ub,
                        HEAD_DIM + segment_offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    input_t2 = vcast(input_t2_bf16, dtypes.float32, mask=fp32_mask)
                    input_t1_bf16 = vload_unpack(
                        self.history_ub,
                        2 * HEAD_DIM + segment_offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    input_t1 = vcast(input_t1_bf16, dtypes.float32, mask=fp32_mask)
                    # 四个权重依次对应前三个输入和当前输入。
                    weight_t3_bf16 = vload_unpack(
                        self.conv_weights_ub,
                        segment_offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    weight_t3 = vcast(weight_t3_bf16, dtypes.float32, mask=fp32_mask)
                    weight_t2_bf16 = vload_unpack(
                        self.conv_weights_ub,
                        HEAD_DIM + segment_offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    weight_t2 = vcast(weight_t2_bf16, dtypes.float32, mask=fp32_mask)
                    weight_t1_bf16 = vload_unpack(
                        self.conv_weights_ub,
                        2 * HEAD_DIM + segment_offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    weight_t1 = vcast(weight_t1_bf16, dtypes.float32, mask=fp32_mask)
                    weight_current_bf16 = vload_unpack(
                        self.conv_weights_ub,
                        3 * HEAD_DIM + segment_offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    weight_current = vcast(
                        weight_current_bf16, dtypes.float32, mask=fp32_mask
                    )
                    for seq_idx in range(6):
                        token_offset = seq_idx * HEAD_DIM + segment_offset
                        current_input = vload(self.projection_ub, token_offset)
                        # 四点卷积分两组累加，当前输入使用 FP32 原值。
                        product_t2 = vmul(input_t2, weight_t2, mask=fp32_mask)
                        sum_t3_t2 = vmadd(
                            input_t3, weight_t3, product_t2, mask=fp32_mask
                        )
                        product_current = vmul(
                            current_input, weight_current, mask=fp32_mask
                        )
                        sum_t1_current = vmadd(
                            input_t1, weight_t1, product_current, mask=fp32_mask
                        )
                        conv_sum = vadd(sum_t3_t2, sum_t1_current, mask=fp32_mask)
                        # SiLU 除法沿用该路径的精度模式。
                        silu_output = vdiv(
                            conv_sum,
                            vadds(
                                vexp(vneg(conv_sum, mask=fp32_mask), mask=fp32_mask),
                                1.0,
                                mask=fp32_mask,
                            ),
                            mask=fp32_mask,
                            precision_mode=self.precise_silu_div,
                        )
                        # 输入先舍入到 BF16，供状态回写和下一步滑窗使用。
                        current_bf16 = vcast(
                            current_input, dtypes.bfloat16, mask=fp32_mask
                        )
                        vstore_pack(
                            self.conv_output_ub,
                            token_offset,
                            vcast(silu_output, dtypes.bfloat16, mask=fp32_mask),
                            fp32_mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                        vstore_pack(
                            self.conv_input_ub,
                            token_offset,
                            current_bf16,
                            fp32_mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                        input_t3 = input_t2
                        input_t2 = input_t1
                        input_t1 = vcast(current_bf16, dtypes.float32, mask=fp32_mask)
            mem_copy(
                conv_output[
                    start_row : start_row + 6,
                    channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM,
                ],
                self.conv_output_ub,
            )
            mem_copy(
                state[2:8, channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM],
                self.conv_input_ub,
            )


class ConvOnChipS6Head48(ConvBlockS6):
    """处理 48 头分片路径中带填充的片上投影，每次卷积最多覆盖 96 列。"""

    def __init__(self):
        """按 128 列分配缓冲区，每个 AIV 最多处理 96 个有效列。"""
        self.precise_silu_div = False
        self.block_size = 8
        self.columns = 96
        # 三个历史 token，按有效列加载，双缓冲，每槽 BF16 [8, 3, 128]。
        self.history_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((8, 3, HEAD_DIM)), depth=2
        )
        # SiLU 输出，仅回写有效列，双缓冲，每槽 BF16 [8, 6, 128]。
        self.conv_output_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((8, 6, HEAD_DIM)), depth=2
        )
        # 仅写入后六行，前两行从历史缓冲区直接回写，双缓冲，每槽 BF16 [8, 8, 128]。
        self.state_output_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((8, 8, HEAD_DIM)), depth=2
        )
        # 按有效列拼接的卷积权重，BF16 [4, 128]。
        self.conv_weights_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL_SIZE, HEAD_DIM))
        )

    @jit
    def load_weight_fragment(
        self, conv_weight_gm, column_start, head_count, dest_begin, dest_end
    ):
        """从单个头内截取所需权重列，填入目标列区间。"""
        channel_idx = column_start // HEAD_DIM
        head_offset = column_start % HEAD_DIM
        # 四维权重按头索引，三维权重只需选择 Q、K 或 V。
        if const_expr(len(conv_weight_gm.shape) == 4):
            source = conv_weight_gm[
                channel_idx // head_count, channel_idx % head_count, None, None
            ].view(CONV_KERNEL_SIZE, HEAD_DIM)
        else:
            source = conv_weight_gm[channel_idx // head_count, None, None].view(
                CONV_KERNEL_SIZE, HEAD_DIM
            )
        mem_copy(
            self.conv_weights_ub[None, dest_begin:dest_end],
            source[None, head_offset : head_offset + dest_end - dest_begin],
        )

    @jit
    def load_weights(self, conv_weight_gm, column_start, head_count, columns):
        """加载连续列的卷积权重，跨头的分片分两段拼接。"""
        # 展平权重可直接切列，其他布局跨头时需分两段加载。
        if const_expr(len(conv_weight_gm.shape) == 2):
            mem_copy(
                self.conv_weights_ub[None, 0:columns],
                conv_weight_gm[None, column_start : column_start + columns],
            )
        else:
            first_columns = HEAD_DIM - column_start % HEAD_DIM
            if first_columns > columns:
                first_columns = columns
            self.load_weight_fragment(
                conv_weight_gm, column_start, head_count, 0, first_columns
            )
            if first_columns < columns:
                self.load_weight_fragment(
                    conv_weight_gm,
                    column_start + first_columns,
                    head_count,
                    first_columns,
                    columns,
                )

    @jit
    def load_history_block(
        self,
        history_ub,
        conv_state,
        state_indices,
        accepted_tokens,
        state_stride,
        state_width,
        column_start,
        batch_start,
        batch_count,
        columns,
    ):
        """按状态索引和已接受 token 数读取每个请求的三行历史。"""
        for block_idx in range(batch_count):
            state_slot = dtypes.int64(state_indices[batch_start + block_idx])
            accepted_count = dtypes.int64(accepted_tokens[batch_start + block_idx])
            history_row = accepted_count - 1 if accepted_count > 0 else 0
            history_start = state_slot * state_stride + history_row * state_width
            source = conv_state[history_start : history_start + 3 * state_width,].view(
                3, state_width
            )
            history = history_ub[block_idx, None, None].view(3, HEAD_DIM)
            mem_copy(
                history[None, 0:columns],
                source[None, column_start : column_start + columns],
            )

    @jit
    def convolve_fragment(
        self,
        conv_output,
        projection_ub,
        conv_state,
        state_indices,
        accepted_tokens,
        conv_weight_gm,
        state_stride,
        head_count,
        column_start,
        columns,
        projection_column,
    ):
        """计算指定列区间，片上输入列与全局输出列分别寻址。"""
        state_width = 3 * head_count * HEAD_DIM
        self.load_weights(conv_weight_gm, column_start, head_count, columns)
        # 直接使用调用方的 FP32 片上投影结果，按 projection_column 定位，无需另分配输入槽。
        self.projection_ub = projection_ub
        batches = state_indices.shape[0]
        if batches > 0:
            first_history_ub = self.history_ub_ring.next_write()
            self.load_history_block(
                first_history_ub,
                conv_state,
                state_indices,
                accepted_tokens,
                state_stride,
                state_width,
                column_start,
                0,
                min(self.block_size, batches),
                columns,
            )
        for batch_start in range(0, batches, self.block_size):
            batch_count = min(self.block_size, batches - batch_start)
            self.history_ub = self.history_ub_ring.next_read()
            next_base = batch_start + self.block_size
            if next_base < batches:
                next_history_ub = self.history_ub_ring.next_write()
                self.load_history_block(
                    next_history_ub,
                    conv_state,
                    state_indices,
                    accepted_tokens,
                    state_stride,
                    state_width,
                    column_start,
                    next_base,
                    min(self.block_size, batches - next_base),
                    columns,
                )
            self.conv_output_ub = self.conv_output_ub_ring.next_write()
            self.state_output_ub = self.state_output_ub_ring.next_write()
            self.compute_block(
                batch_count,
                batch_start * 6 * HEAD_DIM + projection_column,
                columns,
                preserve_history=True,
            )
            output = self.conv_output_ub_ring.next_read()
            state = self.state_output_ub_ring.next_read()
            output_rows = from_tensor(
                output, layout=make_layout((batch_count * 6, HEAD_DIM))
            )
            mem_copy(
                conv_output[
                    batch_start * 6 : (batch_start + batch_count) * 6,
                    column_start : column_start + columns,
                ],
                output_rows[None, 0:columns],
            )
            for block_idx in range(batch_count):
                state_slot = dtypes.int64(state_indices[batch_start + block_idx])
                state_base = state_slot * state_stride
                state_view = conv_state[
                    state_base : state_base + 8 * state_width,
                ].view(8, state_width)
                state_rows = state[block_idx, None, None].view(8, HEAD_DIM)
                history_rows = self.history_ub[block_idx, None, None].view(3, HEAD_DIM)
                mem_copy(
                    state_view[0:2, column_start : column_start + columns],
                    history_rows[1:3, 0:columns],
                )
                mem_copy(
                    state_view[2:8, column_start : column_start + columns],
                    state_rows[2:8, 0:columns],
                )

    @jit
    def convolve_tile(
        self,
        conv_output,
        projection_ub,
        conv_state,
        state_indices,
        accepted_tokens,
        conv_weight_gm,
        state_stride,
        head_count,
        column_start,
    ):
        """处理一个 AIV 的连续列分片，从片上投影的第零列开始。"""
        self.convolve_fragment(
            conv_output,
            projection_ub,
            conv_state,
            state_indices,
            accepted_tokens,
            conv_weight_gm,
            state_stride,
            head_count,
            column_start,
            self.columns,
            0,
        )

    @jit
    def convolve_balanced_tail(
        self,
        conv_output,
        projection_ub,
        conv_state,
        state_indices,
        accepted_tokens,
        conv_weight_gm,
        state_stride,
        head_count,
    ):
        """将尾部头映射回 Q、K、V 原始列区间，跨边界时拆成两段。"""
        # 尾部各段在逻辑上连续，访问 GM 时需跳过每段的前缀。
        subblock_idx = get_subblock_id()
        tail_heads = head_count // 4
        plane_width = tail_heads * HEAD_DIM
        gap = (head_count - tail_heads) * HEAD_DIM
        element = (get_block_idx() * 2 + subblock_idx) * self.columns
        plane_column = element % plane_width
        column_start = (
            element // plane_width * head_count * HEAD_DIM + gap + plane_column
        )
        fragment = S6_HALF_HEAD_WIDTH // 2
        if plane_column == plane_width - fragment:
            self.convolve_fragment(
                conv_output,
                projection_ub,
                conv_state,
                state_indices,
                accepted_tokens,
                conv_weight_gm,
                state_stride,
                head_count,
                column_start,
                fragment,
                0,
            )
            self.convolve_fragment(
                conv_output,
                projection_ub,
                conv_state,
                state_indices,
                accepted_tokens,
                conv_weight_gm,
                state_stride,
                head_count,
                column_start + fragment + gap,
                S6_HALF_HEAD_WIDTH,
                fragment,
            )
        elif plane_column == plane_width - S6_HALF_HEAD_WIDTH:
            self.convolve_fragment(
                conv_output,
                projection_ub,
                conv_state,
                state_indices,
                accepted_tokens,
                conv_weight_gm,
                state_stride,
                head_count,
                column_start,
                S6_HALF_HEAD_WIDTH,
                0,
            )
            self.convolve_fragment(
                conv_output,
                projection_ub,
                conv_state,
                state_indices,
                accepted_tokens,
                conv_weight_gm,
                state_stride,
                head_count,
                column_start + S6_HALF_HEAD_WIDTH + gap,
                fragment,
                S6_HALF_HEAD_WIDTH,
            )
        else:
            self.convolve_tile(
                conv_output,
                projection_ub,
                conv_state,
                state_indices,
                accepted_tokens,
                conv_weight_gm,
                state_stride,
                head_count,
                column_start,
            )


class ConvSmallBlockS6(ConvBlockS6):
    """使用三个请求的缓冲容量处理 S6 尾块。"""

    def __init__(self, precise_silu_div=False, single_aiv=False):
        """为尾块分配最多 3 个请求的空间，共用 S6 分块预取、计算和回写。"""
        self.precise_silu_div = bool(precise_silu_div)
        self.single_aiv = bool(single_aiv)
        self.block_size = 3
        # 卷积前的三个历史 token，双缓冲，每槽 BF16 [3, 3, 128]。
        self.history_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((3, 3, HEAD_DIM)), depth=2
        )
        # 卷积前的投影结果，双缓冲，每槽 FP32 [3, 6, 128]。
        self.projection_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((3, 6, HEAD_DIM)), depth=2
        )
        # 卷积和 SiLU 的输出，双缓冲，每槽 BF16 [3, 6, 128]。
        self.conv_output_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((3, 6, HEAD_DIM)), depth=2
        )
        # 回写状态，每个请求保留两行历史并追加六行输入，双缓冲，每槽 BF16 [3, 8, 128]。
        self.state_output_ub_ring = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((3, 8, HEAD_DIM)), depth=2
        )
        # 四个卷积核位置的权重，BF16 [4, 128]。
        self.conv_weights_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL_SIZE, HEAD_DIM))
        )
        self.history_ub = None
        self.projection_ub = None
        self.conv_output_ub = None
        self.state_output_ub = None


class ConvWindowS16(ConvWindowBase):
    """按注意力头分配 S16 窗口，依次处理同一头的 Q、K、V。"""

    def __init__(self, precise_silu_div=True):
        """为 16 个 token 分配窗口，默认沿用高精度 SiLU 除法。"""
        super().__init__(16, precise_silu_div)

    @jit
    def prefetch(
        self,
        history_ub,
        conv_weight_ub,
        projection_ub,
        projection,
        conv_state,
        state_indices,
        accepted_tokens,
        conv_weight_gm,
        state_stride,
        window_start,
        first_batch,
        fixed_channel,
        task_idx,
    ):
        """按所属头和 Q/K/V 顺序定位请求，预取历史、权重和十六行输入。"""
        channel_count = projection.shape[1] // HEAD_DIM
        aiv_idx = get_block_idx() * 2 + get_subblock_id()
        aiv_count = get_block_num() * 2
        local_task_idx = (task_idx - aiv_idx) // aiv_count
        head_task = aiv_idx + (local_task_idx // 3) * aiv_count
        batch_idx = (
            task_idx if fixed_channel >= 0 else head_task // (channel_count // 3)
        )
        channel_idx = (
            fixed_channel
            if fixed_channel >= 0
            else local_task_idx % 3 * (channel_count // 3)
            + head_task % (channel_count // 3)
        )
        state_slot = dtypes.int64(state_indices[batch_idx])
        accepted_count = dtypes.int64(accepted_tokens[batch_idx])
        start_row = (first_batch + batch_idx) * 16 - window_start
        history_row = accepted_count - 1 if accepted_count > 0 else 0
        history = conv_state[
            state_slot * state_stride + history_row * projection.shape[1] : state_slot
            * state_stride
            + (history_row + 3) * projection.shape[1],
        ].view(3, projection.shape[1])
        mem_copy(
            history_ub,
            history[None, channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM],
        )
        self.load_conv_weight(
            conv_weight_ub, conv_weight_gm, channel_idx, channel_count
        )
        mem_copy(
            projection_ub,
            projection[
                start_row : start_row + 16,
                channel_idx * HEAD_DIM : (channel_idx + 1) * HEAD_DIM,
            ],
        )

    @jit
    def convolve(
        self,
        conv_output,
        projection,
        conv_state,
        state_indices,
        accepted_tokens,
        cu_seqlens,
        conv_weight_gm,
        state_stride,
        window_start=0,
        window_end=0,
        first_batch=0,
        fixed_seq_len=16,
        fixed_channel=-1,
    ):
        """按头分配 S16 任务，同一 AIV 依次处理对应的 Q、K、V 通道。"""
        state_width = projection.shape[1]
        channel_count = state_width // HEAD_DIM
        first_task = get_block_idx() * 2 + get_subblock_id()
        task_stride = get_block_num() * 2
        # 沿用递归阶段的头分配次序，每个头依次处理 Q、K、V。
        head_tasks = state_indices.shape[0] * (channel_count // 3)
        task_count = (
            first_task
            + 3
            * ((head_tasks + task_stride - 1 - first_task) // task_stride)
            * task_stride
        )
        if fixed_channel >= 0:
            first_task = get_subblock_id()
            task_stride = 2
            task_count = state_indices.shape[0]
        # 每次调用先申请新的预取槽。
        if first_task < task_count:
            self.history_ub = self.history_ub_ring.next_write()
            self.conv_weights_ub = self.conv_weights_ub_ring.next_write()
            self.projection_ub = self.projection_ub_ring.next_write()
            self.prefetch(
                self.history_ub,
                self.conv_weights_ub,
                self.projection_ub,
                projection,
                conv_state,
                state_indices,
                accepted_tokens,
                conv_weight_gm,
                state_stride,
                window_start,
                first_batch,
                fixed_channel,
                first_task,
            )
        for task_idx in range(first_task, task_count, task_stride):
            self.history_ub = self.history_ub_ring.next_read()
            self.conv_weights_ub = self.conv_weights_ub_ring.next_read()
            self.projection_ub = self.projection_ub_ring.next_read()
            # 计算当前请求时预取下一请求。
            if task_idx + task_stride < task_count:
                self.prefetch(
                    self.history_ub_ring.next_write(),
                    self.conv_weights_ub_ring.next_write(),
                    self.projection_ub_ring.next_write(),
                    projection,
                    conv_state,
                    state_indices,
                    accepted_tokens,
                    conv_weight_gm,
                    state_stride,
                    window_start,
                    first_batch,
                    fixed_channel,
                    task_idx + task_stride,
                )
            aiv_idx = get_block_idx() * 2 + get_subblock_id()
            aiv_count = get_block_num() * 2
            local_task_idx = (task_idx - aiv_idx) // aiv_count
            head_task = aiv_idx + (local_task_idx // 3) * aiv_count
            batch_idx = (
                task_idx if fixed_channel >= 0 else head_task // (channel_count // 3)
            )
            channel_idx = (
                fixed_channel
                if fixed_channel >= 0
                else local_task_idx % 3 * (channel_count // 3)
                + head_task % (channel_count // 3)
            )
            state_slot = dtypes.int64(state_indices[batch_idx])
            start_row = (first_batch + batch_idx) * 16 - window_start
            self.compute_window(
                conv_output,
                conv_state,
                state_slot,
                state_stride,
                state_width,
                start_row,
                channel_idx,
            )


# 每个分块的向量段数。
D_SEGMENTS = HEAD_DIM // FP32_VECTOR_SIZE
BETA_DMA_HEADS = 16  # 一个 32 字节 DMA 块可搬运的 BF16 头数。

# 状态计算中键遍历和状态更新的循环展开次数。
KDA_STATE_KEY_UNROLL = 4
KDA_STATE_UPDATE_UNROLL = 2


class _RecurrentMathBase:
    """共享 QK 归一化、增量和状态更新，门控参数仍由各路径独立读取。"""

    @jit
    def normalize_qk(self, scale_value: float):
        # 对Q和K逐头归一化，并应用查询缩放。
        raw_query = self.raw_query.next_read()
        raw_key = self.raw_key.next_read()
        replay_k = self.replay_k.next_write()
        with vf(mode="simd"):
            full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            query_pre_bf16 = vload_unpack(
                raw_query, 0, unpack_mode=UnpackMode.B16_TO_B32
            )
            query_pre = vcast(query_pre_bf16, dtypes.float32, mask=full)
            query_post_bf16 = vload_unpack(
                raw_query, FP32_VECTOR_SIZE, unpack_mode=UnpackMode.B16_TO_B32
            )
            query_post = vcast(query_post_bf16, dtypes.float32, mask=full)
            key_pre_bf16 = vload_unpack(raw_key, 0, unpack_mode=UnpackMode.B16_TO_B32)
            key_pre = vcast(key_pre_bf16, dtypes.float32, mask=full)
            key_post_bf16 = vload_unpack(
                raw_key, FP32_VECTOR_SIZE, unpack_mode=UnpackMode.B16_TO_B32
            )
            key_post = vcast(key_post_bf16, dtypes.float32, mask=full)
            query_pre_square = vmul(query_pre, query_pre, mask=full)
            # 头维拆成两个向量段，分别规约平方和后合并，两个半段共用同一归一化因子。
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
            query_sum_eps = vadds(query_sum, 1e-06, mask=lane0)
            query_norm = vsqrt(query_sum_eps, mask=lane0)
            key_sum_eps = vadds(key_sum, 1e-06, mask=lane0)
            key_norm = vsqrt(key_sum_eps, mask=lane0)
            full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            query_denom = vdup(query_norm, mask=full)
            key_denom = vdup(key_norm, mask=full)
            # 严格精度路径显式保留中间运算步骤，后续归一化沿用同一模式。
            if const_expr(self.use_strict_math):
                one = vdups(1.0, dtypes.float32)
                query_inverse = vdiv(
                    one, query_denom, mask=full, precision_mode=self.precise_div
                )
                key_inverse = vdiv(
                    one, key_denom, mask=full, precision_mode=self.precise_div
                )
                query_pre = vmul(query_pre, query_inverse, mask=full)
            else:
                query_pre = vdiv(query_pre, query_denom, mask=full)
                query_pre = vmuls(query_pre, scale_value, mask=full)
            vstore(self.query, 0, query_pre, full)
            if const_expr(self.use_strict_math):
                query_post = vmul(query_post, query_inverse, mask=full)
            else:
                query_post = vdiv(query_post, query_denom, mask=full)
                query_post = vmuls(query_post, scale_value, mask=full)
            vstore(self.query, FP32_VECTOR_SIZE, query_post, full)
            if const_expr(self.use_strict_math):
                key_pre = vmul(key_pre, key_inverse, mask=full)
            else:
                key_pre = vdiv(key_pre, key_denom, mask=full)
            vstore(self.key, 0, key_pre, full)
            key_pre_fp16 = vcast(key_pre, dtypes.float16, mask=full)
            vstore_pack(replay_k, 0, key_pre_fp16, full, pack_mode=PackMode.B32_TO_B16)
            if const_expr(self.use_strict_math):
                key_post = vmul(key_post, key_inverse, mask=full)
            else:
                key_post = vdiv(key_post, key_denom, mask=full)
            vstore(self.key, FP32_VECTOR_SIZE, key_post, full)
            key_post_fp16 = vcast(key_post, dtypes.float16, mask=full)
            vstore_pack(
                replay_k,
                FP32_VECTOR_SIZE,
                key_post_fp16,
                full,
                pack_mode=PackMode.B32_TO_B16,
            )

    @jit
    def compute_delta(self):
        # 根据状态预测和当前值计算递推增量。
        replay_u = self.replay_u.next_write()
        with vf(mode="simd"):
            mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            decay_pre = vload(self.decay_exp, 0)
            decay_post = vload(self.decay_exp, FP32_VECTOR_SIZE)
            key_pre = vload(self.key, 0)
            key_post = vload(self.key, FP32_VECTOR_SIZE)
            decay_key_pre = vmul(decay_pre, key_pre, mask=mask)
            decay_key_post = vmul(decay_post, key_post, mask=mask)
            # 遍历状态矩阵的值维行，用衰减后的键与每行状态求点积，得到该行预测。
            for dv in dsl_range(0, self.row_block, 1, unroll=self.state_key_unroll):
                offset = dv * HEAD_DIM
                state_key_pre = vload(self.state, offset)
                state_key_post = vload(self.state, offset + FP32_VECTOR_SIZE)
                if const_expr(self.use_strict_math and (not self.fused_state)):
                    state_key_pre = vmul(state_key_pre, decay_pre, mask=mask)
                    state_key_post = vmul(state_key_post, decay_post, mask=mask)
                    state_key_pre = vmul(state_key_pre, key_pre, mask=mask)
                    state_key_post = vmul(state_key_post, key_post, mask=mask)
                    state_key = vadd(state_key_pre, state_key_post, mask=mask)
                else:
                    state_key_post = vmul(state_key_post, decay_key_post, mask=mask)
                    state_key = vmadd(
                        state_key_pre, decay_key_pre, state_key_post, mask=mask
                    )
                state_key_sum = vreduce_sum(state_key, mask=mask)
                vstore_first(self.state_key_sums, dv, state_key_sum)
        with vf(mode="simd"):
            mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            beta = vload_broadcast(self.ub_beta, 0)
            # 预测值完整写入后，再按值维并行计算实际值与预测值之差。
            value_pre = vload(self.ub_value, 0)
            state_key_sum_pre = vload(self.state_key_sums, 0)
            residual_pre = vsub(value_pre, state_key_sum_pre, mask=mask)
            delta_pre = vmul(residual_pre, beta, mask=mask)
            vstore(self.delta_row, 0, delta_pre, mask)
            vstore(replay_u, 0, delta_pre, mask)
            value_post = vload(self.ub_value, FP32_VECTOR_SIZE)
            state_key_sum_post = vload(self.state_key_sums, FP32_VECTOR_SIZE)
            residual_post = vsub(value_post, state_key_sum_post, mask=mask)
            delta_post = vmul(residual_post, beta, mask=mask)
            vstore(self.delta_row, FP32_VECTOR_SIZE, delta_post, mask)
            vstore(replay_u, FP32_VECTOR_SIZE, delta_post, mask)

    @jit
    def update_state(self):
        # 应用衰减与增量，更新当前头的状态。
        with vf(mode="simd"):
            mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            decay_pre = vload(self.decay_exp, 0)
            decay_post = vload(self.decay_exp, FP32_VECTOR_SIZE)
            key_pre = vload(self.key, 0)
            key_post = vload(self.key, FP32_VECTOR_SIZE)
            query_pre = vload(self.query, 0)
            query_post = vload(self.query, FP32_VECTOR_SIZE)
            # 用当前行的增量修正衰减后的状态，同时计算该行对查询的响应。
            for dv in dsl_range(0, self.row_block, 1, unroll=self.state_update_unroll):
                offset = dv * HEAD_DIM
                delta = vload_broadcast(self.delta_row, dv)
                state_pre = vload(self.state, offset)
                update_pre = vmul(delta, key_pre, mask=mask)
                if const_expr(self.use_strict_math and (not self.fused_state)):
                    state_pre = vmul(state_pre, decay_pre, mask=mask)
                    state_pre = vadd(state_pre, update_pre, mask=mask)
                else:
                    state_pre = vmadd(state_pre, decay_pre, update_pre, mask=mask)
                state_post = vload(self.state, offset + FP32_VECTOR_SIZE)
                update_post = vmul(delta, key_post, mask=mask)
                if const_expr(self.use_strict_math and (not self.fused_state)):
                    state_post = vmul(state_post, decay_post, mask=mask)
                    state_post = vadd(state_post, update_post, mask=mask)
                else:
                    state_post = vmadd(state_post, decay_post, update_post, mask=mask)
                vstore(self.state, offset, state_pre, mask)
                vstore(self.state, offset + FP32_VECTOR_SIZE, state_post, mask)
                output_post = vmul(state_post, query_post, mask=mask)
                if const_expr(self.use_strict_math and (not self.fused_state)):
                    output_pre = vmul(state_pre, query_pre, mask=mask)
                    output = vadd(output_pre, output_post, mask=mask)
                else:
                    output = vmadd(state_pre, query_pre, output_post, mask=mask)
                output = vreduce_sum(output, mask=mask)
                vstore_first(self.out, dv, output)

    def load_gate_params(self, a_log_gm, dt_bias_gm):
        # 读入衰减门需要的对数参数和偏置。
        mem_copy(self.a_log, a_log_gm)
        mem_copy(self.dt_bias, dt_bias_gm)

    def prefetch_inputs(
        self, raw_key_gm, raw_query_gm, raw_g_gm, value_gm, raw_beta_gm
    ):
        # 预取递推所需的K、Q、衰减、V和beta。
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


class _RecurrentMath(_RecurrentMathBase):
    """使用调度提供的状态、向量和记录缓冲区执行递推算术。"""

    @jit
    def activate_g_beta(self, lower_bound: float, value_head):
        # 计算衰减门和更新系数beta。
        raw_g = self.raw_g.next_read()
        value_slot = self.value.next_read()
        raw_beta = None
        if not const_expr(self.use_s6_bulk_replay):
            raw_beta = self.raw_beta.next_read()
        replay_decay = self.replay_decay.next_write()
        with vf(mode="simd"):
            full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            one = vdups(1.0, dtypes.float32)
            if const_expr(self.use_s6_bulk_replay):
                negative_alpha = vload_broadcast(self.bulk_alpha, value_head)
            else:
                alpha = vload_broadcast(self.a_log, value_head)
                alpha = vexp(alpha, mask=full)
                negative_alpha = vneg(alpha, mask=full)
            gate_offset = value_head * HEAD_DIM
            raw_gate_pre_bf16 = vload_unpack(
                raw_g, 0, unpack_mode=UnpackMode.B16_TO_B32
            )
            raw_gate_pre = vcast(raw_gate_pre_bf16, dtypes.float32, mask=full)
            raw_gate_post_bf16 = vload_unpack(
                raw_g, FP32_VECTOR_SIZE, unpack_mode=UnpackMode.B16_TO_B32
            )
            raw_gate_post = vcast(raw_gate_post_bf16, dtypes.float32, mask=full)
            gate_bias_pre = vload(self.dt_bias, gate_offset)
            gate_pre = vadd(raw_gate_pre, gate_bias_pre, mask=full)
            gate_pre = vmul(negative_alpha, gate_pre, mask=full)
            # 门控输入按头加偏置，前后两个向量段的偏置列与输入列一一对应。
            gate_bias_post = vload(self.dt_bias, gate_offset + FP32_VECTOR_SIZE)
            gate_post = vadd(raw_gate_post, gate_bias_post, mask=full)
            gate_post = vmul(negative_alpha, gate_post, mask=full)
            activated_pre = vexp(gate_pre, mask=full)
            activated_pre = vadds(activated_pre, 1.0, mask=full)
            activated_pre = vdiv(
                one, activated_pre, mask=full, precision_mode=self.precise_div
            )
            activated_pre = vmuls(activated_pre, lower_bound, mask=full)
            activated_post = vexp(gate_post, mask=full)
            activated_post = vadds(activated_post, 1.0, mask=full)
            activated_post = vdiv(
                one, activated_post, mask=full, precision_mode=self.precise_div
            )
            activated_post = vmuls(activated_post, lower_bound, mask=full)
            decay_exp_pre = vexp(activated_pre, mask=full)
            vstore(self.decay_exp, 0, decay_exp_pre, full)
            vstore(replay_decay, 0, decay_exp_pre, full)
            decay_exp_post = vexp(activated_post, mask=full)
            vstore(self.decay_exp, FP32_VECTOR_SIZE, decay_exp_post, full)
            vstore(replay_decay, FP32_VECTOR_SIZE, decay_exp_post, full)
            if const_expr(self.use_s6_bulk_replay):
                beta = vload_broadcast(
                    self.bulk_beta,
                    self.bulk_beta_token * self.num_heads + self.bulk_beta_head,
                )
            else:
                beta_logit_bf16 = vload_unpack(
                    raw_beta, 0, unpack_mode=UnpackMode.B16_TO_B32
                )
                beta_logit = vcast(beta_logit_bf16, dtypes.float32, mask=full)
                beta = vneg(beta_logit, mask=full)
                beta = vexp(beta, mask=full)
                beta = vadds(beta, 1.0, mask=full)
                beta = vdiv(one, beta, mask=full, precision_mode=self.precise_div)
            vstore(self.ub_beta, 0, beta, full)
            value_bf16 = vload_unpack(value_slot, 0, unpack_mode=UnpackMode.B16_TO_B32)
            value = vcast(value_bf16, dtypes.float32, mask=full)
            vstore(self.ub_value, 0, value, full)
            value_post_bf16 = vload_unpack(
                value_slot, FP32_VECTOR_SIZE, unpack_mode=UnpackMode.B16_TO_B32
            )
            value_post = vcast(value_post_bf16, dtypes.float32, mask=full)
            vstore(self.ub_value, FP32_VECTOR_SIZE, value_post, full)


class RecurrentKDAStage(_RecurrentMath):
    """为一个完整的 value head 执行带回放记录的 delta 规则递推。"""

    def __init__(
        self,
        row_block: int,
        num_heads: int,
        state_key_unroll: int = KDA_STATE_KEY_UNROLL,
        state_update_unroll: int = KDA_STATE_UPDATE_UNROLL,
        state_buffer_depth: int = 1,
        use_strict_math: bool = False,
        defer_state=False,
        compact_scratch=False,
    ):
        # 配置递推精度和状态缓冲，逐头处理键维与值维。
        self.use_strict_math = bool(use_strict_math)
        self.fused_state = True
        self.use_s6_bulk_replay = False
        self.precise_div = self.use_strict_math
        self.row_block = row_block
        self.num_heads = int(num_heads)
        self.state_key_unroll = int(state_key_unroll)
        self.state_update_unroll = int(state_update_unroll)
        self.state_ring = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.row_block, HEAD_DIM)),
            depth=state_buffer_depth,
        )
        self.state = None
        # 延后分配状态时跳过这里的常驻缓冲，避免在前一阶段就占用片上空间。
        if not defer_state:
            self.state = self.state_ring.next_write()
        self.value = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((1, self.row_block)),
            depth=1 if compact_scratch else 2,
        )
        if compact_scratch:
            # TP4 逐行回退时八个向量共同分配，减少片上缓冲区标识占用。
            scratch = Buffer(MemLoc.UB, dtypes.float32, make_layout((8, HEAD_DIM)))
            self.key = scratch[0:1, None]
            self.query = scratch[1:2, None]
            self.decay_exp = scratch[2:3, None]
            self.ub_value = scratch[3:4, None]
            self.ub_beta = scratch[4:5, 0:FP32_VECTOR_SIZE]
            self.out = scratch[5:6, None]
            self.state_key_sums = scratch[6:7, None]
            self.delta_row = scratch[7:8, None]
        else:
            self.key = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, HEAD_DIM)))
            self.query = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, HEAD_DIM)))
            self.decay_exp = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((1, HEAD_DIM))
            )
            self.ub_value = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((1, self.row_block))
            )
            self.ub_beta = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((1, FP32_VECTOR_SIZE))
            )
            self.out = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((1, self.row_block))
            )
            self.state_key_sums = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((1, self.row_block))
            )
            # 每个值维行对应一个预测增量，状态更新时再将它广播到键维。
            self.delta_row = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((1, self.row_block))
            )
        self.replay_u = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)), depth=1
        )
        self.replay_k = RingBuffer(
            MemLoc.UB, dtypes.float16, make_layout((1, HEAD_DIM)), depth=1
        )
        self.replay_decay = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, HEAD_DIM)), depth=1
        )
        self.raw_query = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((1, HEAD_DIM)),
            depth=1 if compact_scratch else 2,
        )
        self.raw_key = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((1, HEAD_DIM)),
            depth=1 if compact_scratch else 2,
        )
        self.raw_g = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((1, HEAD_DIM)),
            depth=1 if compact_scratch else 2,
        )
        self.raw_beta = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((1, FP32_VECTOR_SIZE)),
            depth=1 if compact_scratch else 2,
        )
        if compact_scratch:
            params = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((self.num_heads + 1, HEAD_DIM))
            )
            self.dt_bias = params[0 : self.num_heads, None]
            self.a_log = params[self.num_heads, 0 : self.num_heads].flatten()
        else:
            self.dt_bias = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((self.num_heads, HEAD_DIM))
            )
            self.a_log = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((self.num_heads,))
            )

    def load_state(self, state_gm):
        # 从状态池载入当前头的递推状态。
        mem_copy(self.state, state_gm, options=copy_options(l2_cache_ctl=4))


class _OutputGateInputs:
    """加载归一化权重，并预取当前头的输出门控数据。"""

    @jit
    def load_gamma(self, output_norm_weight_gm: Tensor):
        # 载入输出归一化的缩放权重。
        mem_copy(self.gamma_fp32, output_norm_weight_gm)

    def issue_gate(self, gate_gm):
        # 对递推结果执行归一化和输出门控。
        mem_copy(self.gate_input.next_write(), gate_gm)


class OutputGateStage(_OutputGateInputs):
    """为一个完整的 value head 执行 RMSNorm 和 sigmoid 输出门控。"""

    def __init__(self, use_strict_math=False, depth=2):
        # 准备归一化权重与门控计算使用的向量缓冲。
        self.use_strict_math = bool(use_strict_math)
        self.defer_store = False
        self.precise_div = self.use_strict_math
        self.gamma_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((HEAD_DIM,)))
        self.gate_input = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, HEAD_DIM)), depth=depth
        )
        self.output = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, HEAD_DIM)), depth=depth
        )

    @jit
    def apply_and_store(
        self,
        output_gm,
        rms_norm_eps: float,
        recurrent_output,
        output_scale: float = 1.0,
    ):
        """执行 FP32 RMSNorm 和 sigmoid，并发布门控后的 BF16 结果。"""
        gate_input_slot = self.gate_input.next_read()
        output_slot = self.output.next_write()
        with vf(mode="simd"):
            full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            one = vdups(1.0, dtypes.float32)
            raw_pre = vload(recurrent_output, 0)
            raw_post = vload(recurrent_output, FP32_VECTOR_SIZE)
            if const_expr(self.use_strict_math):
                raw_pre = vmuls(raw_pre, output_scale, mask=full)
                raw_post = vmuls(raw_post, output_scale, mask=full)
            sum_pre = vreduce_sum(vmul(raw_pre, raw_pre, mask=full), mask=full)
            sum_post = vreduce_sum(vmul(raw_post, raw_post, mask=full), mask=full)
            total_sum = vadd(
                vdup(sum_pre, mask=full), vdup(sum_post, mask=full), mask=full
            )
            mean_square = vmuls(total_sum, 1.0 / HEAD_DIM, mask=full)
            mean_square = vadds(mean_square, rms_norm_eps, mask=full)
            root_mean_square = vsqrt(mean_square, mask=full)
            inverse_rms = vdiv(
                one, root_mean_square, mask=full, precision_mode=self.precise_div
            )
            # 归一化系数在整个头上共享，缩放权重与门控值则按向量段读取。
            for segment in range(D_SEGMENTS):
                offset = segment * FP32_VECTOR_SIZE
                raw = vload(recurrent_output, offset)
                if const_expr(self.use_strict_math):
                    raw = vmuls(raw, output_scale, mask=full)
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
                activated_gate = vdiv(
                    one, activated_gate, mask=full, precision_mode=self.precise_div
                )
                final_output = vmul(normalized, activated_gate, mask=full)
                final_bf16 = vcast(final_output, dtypes.bfloat16, mask=full)
                vstore_pack(
                    output_slot, offset, final_bf16, full, pack_mode=PackMode.B32_TO_B16
                )
        if not const_expr(self.defer_store):
            mem_copy(output_gm, output_slot)


class RecurrentStage(RecurrentKDAStage):
    """保持运行中的状态为 FP32，并沿用对应调度的检查点加载策略。"""

    def __init__(self, row_block, num_heads, config, state_buffer_depth: int = 1):
        # 绑定递推状态读写的缓存策略。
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
        # 从状态池载入当前头的递推状态。
        mem_copy(
            self.state, state_gm, options=copy_options(l2_cache_ctl=self.load_policy)
        )


class TokenTile:
    """A per-token view of an already acquired six-token UB tile."""

    def __init__(self, tensor):
        # 保存用于按token分块读写的底层张量。
        self.tensor = tensor

    @jit
    def next_read(self):
        # 取得下一个待读的token分块。
        return self.tensor

    @jit
    def next_write(self):
        # 取得下一个可写的token分块。
        return self.tensor


class SequenceRecurrentStage:
    """从只读检查点回放任意正长度的序列。"""

    def __init__(
        self,
        heads,
        use_token_window=False,
        use_aiv_subblocks=False,
        use_fixed_seq_len=False,
        use_strict_math=False,
        prefetch_state=False,
        use_native_div=False,
        use_s6_bulk_replay=False,
        defer_state=False,
        precomputed_decay=False,
        pack_six_records=False,
    ):
        # 窗口限定有效行，双AIV子核分摊头任务，定长模式按序列号推导边界。
        self.pack_six_records = pack_six_records
        if pack_six_records:
            # 逐行回退时仍可把完整请求的六行回放记录合并写出。
            self.key_records = Buffer(
                MemLoc.UB, dtypes.float16, make_layout((6, HEAD_DIM))
            )
            records = Buffer(MemLoc.UB, dtypes.float32, make_layout((12, HEAD_DIM)))
            self.decay_records = records[0:6, None]
            self.delta_records = records[6:12, None]
        self.checkpoint_accumulator_fma = False
        self.precomputed_decay = bool(precomputed_decay)
        self.narrow_beta = False
        self.rolling_six_coefficients = False
        self.use_s6_bulk_replay = bool(use_s6_bulk_replay)
        self.prefetch_state = bool(prefetch_state)
        self.use_token_window = use_token_window
        self.use_aiv_subblocks = use_aiv_subblocks
        self.use_fixed_seq_len = use_fixed_seq_len
        self.heads = int(heads)
        self.recurrent = RecurrentKDAStage(
            128,
            self.heads,
            state_buffer_depth=2 if prefetch_state else 1,
            use_strict_math=use_strict_math,
            defer_state=defer_state or pack_six_records,
            compact_scratch=pack_six_records,
        )
        self.output_gate = OutputGateStage(
            use_strict_math=use_strict_math, depth=1 if pack_six_records else 2
        )
        if use_native_div:
            self.recurrent.precise_div = False
            self.output_gate.precise_div = False
        if self.use_s6_bulk_replay:
            # Q、K、V、衰减和门控每槽保存[6, HEAD_DIM]，beta按[6, heads]跨头存放。
            self.query_s6_ub = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((6, HEAD_DIM)), depth=2
            )
            self.key_s6_ub = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((6, HEAD_DIM)), depth=2
            )
            self.value_s6_ub = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((6, HEAD_DIM)), depth=2
            )
            decay_dtype = dtypes.float32 if self.precomputed_decay else dtypes.bfloat16
            self.decay_s6_ub = RingBuffer(
                MemLoc.UB, decay_dtype, make_layout((6, HEAD_DIM)), depth=2
            )
            self.gate_s6_ub = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((6, HEAD_DIM)), depth=2
            )
            self.beta_s6_ub = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((6, self.heads)), depth=2
            )
            # 每行对应一个token，点积暂存区随后复用为递推增量与输出。
            self.delta_s6_ub = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((6, HEAD_DIM))
            )
            self.replay_key_s6_ub = Buffer(
                MemLoc.UB, dtypes.float16, make_layout((6, HEAD_DIM))
            )
            self.decay_fp32_s6_ub = (
                None
                if self.precomputed_decay
                else Buffer(MemLoc.UB, dtypes.float32, make_layout((6, HEAD_DIM)))
            )
            self.output_bf16_s6_ub = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((6, HEAD_DIM))
            )
            self.query_fp32_s6_ub = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((6, HEAD_DIM))
            )
            self.key_fp32_s6_ub = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((6, HEAD_DIM))
            )
            self.value_fp32_s6_ub = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((6, HEAD_DIM))
            )
            self.output_fp32_s6_ub = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((6, HEAD_DIM))
            )
            self.recurrent.use_s6_bulk_replay = True
            self.recurrent.bulk_beta = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((6, self.heads))
            )
            self.recurrent.bulk_alpha = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((self.heads,))
            )
            self.output_gate.defer_store = True
        # 两个6×6矩阵按目标行、源行排列，分别保存键和查询的点积系数。
        if not pack_six_records:
            self.coeff_a = Buffer(MemLoc.UB, dtypes.float32, make_layout((36,)))
            self.coeff_b = Buffer(MemLoc.UB, dtypes.float32, make_layout((36,)))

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
        seq_offsets,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride0,
        scale,
        lower,
        eps,
        window_start=0,
        window_end=0,
        carry_in=None,
        carry_out=None,
        first_sequence=0,
        uniform_length=0,
        head_begin=0,
        head_end=0,
        interleave_b4=False,
    ):
        # 按序列边界和状态槽逐头执行递推。
        if const_expr(self.use_s6_bulk_replay):
            self.replay_bulk(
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
                seq_offsets,
                replay_u,
                replay_k,
                replay_decay,
                checkpoint_stride0,
                scale,
                lower,
                eps,
                window_start,
                window_end,
                carry_in,
                carry_out,
                first_sequence,
                uniform_length,
                head_begin,
                head_end,
            )
        else:
            self.recurrent.load_gate_params(alog, bias)
            self.output_gate.load_gamma(gamma)
            first, step = (get_block_idx(), get_block_num())
            # 双子核模式把一个核拆成两个任务起点，任务步长也随之翻倍。
            if const_expr(self.use_aiv_subblocks):
                first, step = (first * 2 + get_subblock_id(), step * 2)
            limit = indices.shape[0] * self.heads
            if head_end > 0:
                limit = head_end
            first = first + head_begin
            if const_expr(self.pack_six_records):
                self.recurrent.state = self.recurrent.state_ring.next_write()
            if const_expr(self.prefetch_state):
                if first < limit:
                    initial_slot = dtypes.int64(indices[first // self.heads])
                    initial_begin = (
                        initial_slot * checkpoint_stride0
                        + first % self.heads * 128 * 128
                    )
                    self.recurrent.load_state(
                        checkpoint[initial_begin : initial_begin + 128 * 128,].view(
                            128, 128
                        )
                    )
            for item in range(first, limit, step):
                # B4 S6 专用路径按头交错四条序列，首轮 56 个任务完整发布头 0..13。
                if const_expr(interleave_b4):
                    batch = item % 4
                    head = item // 4
                else:
                    batch = item // self.heads
                    head = item % self.heads
                slot = dtypes.int64(indices[batch])
                # 定长请求可直接由序号推导起止行，变长请求需要查相邻两个偏移。
                if const_expr(self.use_fixed_seq_len):
                    sequence_start = (first_sequence + batch) * uniform_length
                    sequence_end = sequence_start + uniform_length
                else:
                    sequence_start = dtypes.int64(seq_offsets[batch])
                    sequence_end = dtypes.int64(seq_offsets[batch + 1])
                start = sequence_start
                end = sequence_end
                record_offset = dtypes.int64(0)
                if const_expr(self.use_token_window):
                    start = (
                        0
                        if sequence_start < window_start
                        else sequence_start - window_start
                    )
                    end = (
                        sequence_end - window_start
                        if sequence_end < window_end
                        else window_end - window_start
                    )
                    record_offset = start + window_start - sequence_start
                if const_expr(self.prefetch_state):
                    self.recurrent.state = self.recurrent.state_ring.next_read()
                    # 只预取当前子核的下一项，跨步后的任务编号必须仍落在指定头范围内。
                    if item + step < limit:
                        next_batch = (item + step) // self.heads
                        next_head = (item + step) % self.heads
                        next_slot = dtypes.int64(indices[next_batch])
                        next_begin = (
                            next_slot * checkpoint_stride0 + next_head * 128 * 128
                        )
                        mem_copy(
                            self.recurrent.state_ring.next_write(),
                            checkpoint[next_begin : next_begin + 128 * 128,].view(
                                128, 128
                            ),
                            options=copy_options(l2_cache_ctl=4),
                        )
                else:
                    state_begin = slot * checkpoint_stride0 + head * 128 * 128
                    if const_expr(self.use_token_window):
                        # 序列跨窗口时从上一窗口的末状态继续，序列首段才读取检查点。
                        if record_offset > 0:
                            self.recurrent.load_state(
                                tile_slice(carry_in, (128, 128), (head, 0))
                            )
                        else:
                            self.recurrent.load_state(
                                checkpoint[state_begin : state_begin + 128 * 128,].view(
                                    128, 128
                                )
                            )
                    else:
                        self.recurrent.load_state(
                            checkpoint[state_begin : state_begin + 128 * 128,].view(
                                128, 128
                            )
                        )
                # token 是当前窗口的行号，record_index 是原请求内的位置，跨窗口时需补回偏移。
                for token in range(start, end):
                    record_index = token - start + record_offset
                    self.recurrent.prefetch_inputs(
                        tile_slice(convout, (1, 128), (token, self.heads + head)),
                        tile_slice(convout, (1, 128), (token, head)),
                        tile_slice(decay, (1, 128), (token, head)),
                        tile_slice(convout, (1, 128), (token, 2 * self.heads + head)),
                        tile_slice(beta, (1, 1), (token, head)),
                    )
                    self.output_gate.issue_gate(tile_slice(z, (1, 128), (token, head)))
                    self.recurrent.normalize_qk(scale)
                    if (
                        const_expr(self.pack_six_records)
                        and end - start == 6
                        and record_offset == 0
                    ):
                        self.recurrent.publish_replay_k(
                            tile_slice(
                                self.key_records, (1, HEAD_DIM), (record_index, 0)
                            )
                        )
                    else:
                        self.recurrent.publish_replay_k(
                            tile_slice(
                                replay_head(replay_k, batch, head),
                                (1, 128),
                                (record_index, 0),
                            )
                        )
                    self.recurrent.activate_g_beta(lower, head)
                    if (
                        const_expr(self.pack_six_records)
                        and end - start == 6
                        and record_offset == 0
                    ):
                        self.recurrent.publish_replay_decay(
                            tile_slice(
                                self.decay_records, (1, HEAD_DIM), (record_index, 0)
                            )
                        )
                    else:
                        self.recurrent.publish_replay_decay(
                            tile_slice(
                                replay_head(replay_decay, batch, head),
                                (1, 128),
                                (record_index, 0),
                            )
                        )
                    self.recurrent.compute_delta()
                    if (
                        const_expr(self.pack_six_records)
                        and end - start == 6
                        and record_offset == 0
                    ):
                        self.recurrent.publish_replay_u(
                            tile_slice(
                                self.delta_records, (1, HEAD_DIM), (record_index, 0)
                            )
                        )
                    else:
                        self.recurrent.publish_replay_u(
                            tile_slice(
                                replay_head(replay_u, batch, head),
                                (1, 128),
                                (record_index, 0),
                            )
                        )
                    self.recurrent.update_state()
                    self.output_gate.apply_and_store(
                        tile_slice(out, (1, 128), (token, head)),
                        eps,
                        self.recurrent.out,
                        scale,
                    )
                if (
                    const_expr(self.pack_six_records)
                    and end - start == 6
                    and record_offset == 0
                ):
                    mem_copy(
                        replay_head(replay_k, batch, head)[0:6, 0:HEAD_DIM],
                        self.key_records,
                    )
                    mem_copy(
                        replay_head(replay_decay, batch, head)[0:6, 0:HEAD_DIM],
                        self.decay_records,
                    )
                    mem_copy(
                        replay_head(replay_u, batch, head)[0:6, 0:HEAD_DIM],
                        self.delta_records,
                    )
                # 仅未结束的序列需要把状态传到下一窗口。
                if const_expr(self.use_token_window):
                    if sequence_end > window_end:
                        mem_copy(
                            tile_slice(carry_out, (128, 128), (head, 0)),
                            self.recurrent.state,
                        )

    @jit
    def prefetch_six(
        self,
        convout,
        decay,
        beta,
        z,
        first_sequence,
        window_start,
        batch,
        head,
        replay_decay=None,
    ):
        # 预取S6窗口内六个token的递推输入。
        start = (first_sequence + batch) * 6 - window_start
        mem_copy(
            self.query_s6_ub.next_write(),
            convout[start : start + 6, head * 128 : (head + 1) * 128],
        )
        mem_copy(
            self.key_s6_ub.next_write(),
            convout[
                start : start + 6,
                (self.heads + head) * 128 : (self.heads + head + 1) * 128,
            ],
        )
        mem_copy(
            self.value_s6_ub.next_write(),
            convout[
                start : start + 6,
                (2 * self.heads + head) * 128 : (2 * self.heads + head + 1) * 128,
            ],
        )
        if const_expr(self.precomputed_decay):
            mem_copy(
                self.decay_s6_ub.next_write(),
                replay_head(replay_decay, batch, head)[0:6, 0:HEAD_DIM],
            )
        else:
            mem_copy(
                self.decay_s6_ub.next_write(),
                decay[start : start + 6, head * 128 : (head + 1) * 128],
            )
        mem_copy(
            self.gate_s6_ub.next_write(),
            z[start : start + 6, head * 128 : (head + 1) * 128],
        )
        if const_expr(self.narrow_beta):
            begin = head // BETA_DMA_HEADS * BETA_DMA_HEADS
            target = self.beta_s6_ub.next_write()
            mem_copy(
                target[0:6, 0:BETA_DMA_HEADS],
                beta[start : start + 6, begin : begin + BETA_DMA_HEADS],
            )
        else:
            mem_copy(
                self.beta_s6_ub.next_write(), beta[start : start + 6, 0 : self.heads]
            )

    @jit
    def acquire_six(self, head):
        # 取得已预取的六行数据供向量计算使用。
        self.qslot = self.query_s6_ub.next_read()
        self.kslot = self.key_s6_ub.next_read()
        self.vslot = self.value_s6_ub.next_read()
        self.gslot = self.decay_s6_ub.next_read()
        if const_expr(self.precomputed_decay):
            self.decay_fp32_s6_ub = self.gslot
        self.zslot = self.gate_s6_ub.next_read()
        bslot = self.beta_s6_ub.next_read()
        self.activate_six_beta(bslot, head)

    @jit
    def activate_six_beta(self, bslot, head):
        # 每行读取同一组头的 beta，转为 FP32 后按 token 顺序存放。
        with vf(mode="simd"):
            if const_expr(self.narrow_beta):
                mask, _ = update_mask(BETA_DMA_HEADS, elem_bits=32)
                gather_mask, _ = update_mask(2 * BETA_DMA_HEADS, elem_bits=16)
                # Widening selects even lanes; duplicate each valid BF16 index.
                columns = vshr(varange(0, dtypes.uint16), 1, mask=gather_mask)
            else:
                mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            one = vdups(1.0, dtypes.float32)
            for token in range(6):
                token_offset = token * self.heads
                output_offset = token_offset
                if const_expr(self.narrow_beta):
                    row_offset = vdups(token_offset, dtypes.uint16)
                    indices = vadd(columns, row_offset, mask=gather_mask)
                    raw = vgather(bslot, indices, mask=gather_mask)
                    output_offset = (
                        token_offset + head // BETA_DMA_HEADS * BETA_DMA_HEADS
                    )
                else:
                    raw = vload_unpack(
                        bslot, token_offset, unpack_mode=UnpackMode.B16_TO_B32
                    )
                value = vcast(raw, dtypes.float32, mask=mask)
                value = vneg(value, mask=mask)
                value = vexp(value, mask=mask)
                value = vadds(value, 1.0, mask=mask)
                value = vdiv(
                    one, value, mask=mask, precision_mode=self.recurrent.precise_div
                )
                vstore(self.recurrent.bulk_beta, output_offset, value, mask)

    @jit
    def replay_bulk(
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
        seq_offsets,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride0,
        scale,
        lower,
        eps,
        window_start=0,
        window_end=0,
        carry_in=None,
        carry_out=None,
        first_sequence=0,
        uniform_length=0,
        head_begin=0,
        head_end=0,
    ):
        # 批量处理S6序列并写回递推结果。
        self.recurrent.load_gate_params(alog, bias)
        self.output_gate.load_gamma(gamma)
        with vf(mode="simd"):
            mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            vstore(
                self.recurrent.bulk_alpha,
                0,
                vneg(vexp(vload(self.recurrent.a_log, 0), mask=mask), mask=mask),
                mask,
            )
        first, step = (get_block_idx(), get_block_num())
        if const_expr(self.use_aiv_subblocks):
            first, step = (first * 2 + get_subblock_id(), step * 2)
        limit = indices.shape[0] * self.heads
        if head_end > 0:
            limit = head_end
        first = first + head_begin
        if const_expr(self.prefetch_state):
            if first < limit:
                initial_slot = dtypes.int64(indices[first // self.heads])
                initial_begin = (
                    initial_slot * checkpoint_stride0 + first % self.heads * 128 * 128
                )
                self.recurrent.load_state(
                    checkpoint[initial_begin : initial_begin + 128 * 128,].view(
                        128, 128
                    )
                )
        # 循环外发起第一组数据搬运，循环内再接续下一组。
        if first < limit:
            self.prefetch_six(
                convout,
                decay,
                beta,
                z,
                first_sequence,
                window_start,
                first // self.heads,
                first % self.heads,
            )
        for item in range(first, limit, step):
            batch = item // self.heads
            head = item % self.heads
            slot = dtypes.int64(indices[batch])
            if const_expr(self.use_fixed_seq_len):
                sequence_start = (first_sequence + batch) * uniform_length
                sequence_end = sequence_start + uniform_length
            else:
                sequence_start = dtypes.int64(seq_offsets[batch])
                sequence_end = dtypes.int64(seq_offsets[batch + 1])
            start = sequence_start
            end = sequence_end
            record_offset = dtypes.int64(0)
            # 窗口与请求取交集，保留请求内偏移用于定位回放记录。
            if const_expr(self.use_token_window):
                start = (
                    0
                    if sequence_start < window_start
                    else sequence_start - window_start
                )
                end = (
                    sequence_end - window_start
                    if sequence_end < window_end
                    else window_end - window_start
                )
                record_offset = start + window_start - sequence_start
            if const_expr(self.prefetch_state):
                self.recurrent.state = self.recurrent.state_ring.next_read()
                if item + step < limit:
                    next_batch = (item + step) // self.heads
                    next_head = (item + step) % self.heads
                    next_slot = dtypes.int64(indices[next_batch])
                    next_begin = next_slot * checkpoint_stride0 + next_head * 128 * 128
                    mem_copy(
                        self.recurrent.state_ring.next_write(),
                        checkpoint[next_begin : next_begin + 128 * 128,].view(128, 128),
                        options=copy_options(l2_cache_ctl=4),
                    )
            else:
                state_begin = slot * checkpoint_stride0 + head * 128 * 128
                if const_expr(self.use_token_window):
                    # 非零偏移表示请求起点在前一窗口，必须接续携带状态。
                    if record_offset > 0:
                        self.recurrent.load_state(
                            tile_slice(carry_in, (128, 128), (head, 0))
                        )
                    else:
                        self.recurrent.load_state(
                            checkpoint[state_begin : state_begin + 128 * 128,].view(
                                128, 128
                            )
                        )
                else:
                    self.recurrent.load_state(
                        checkpoint[state_begin : state_begin + 128 * 128,].view(
                            128, 128
                        )
                    )
            self.acquire_six(head)
            # 当前组数据就绪后预取下一组，末组只消费已有数据。
            if item + step < limit:
                self.prefetch_six(
                    convout,
                    decay,
                    beta,
                    z,
                    first_sequence,
                    window_start,
                    (item + step) // self.heads,
                    (item + step) % self.heads,
                )
            self.compute_six_rows(out, start, head, scale, lower, eps)
            mem_copy(
                replay_head(replay_u, batch, head)[
                    record_offset : record_offset + 6, 0:128
                ],
                self.delta_s6_ub,
            )
            mem_copy(
                replay_head(replay_k, batch, head)[
                    record_offset : record_offset + 6, 0:128
                ],
                self.replay_key_s6_ub,
            )
            mem_copy(
                replay_head(replay_decay, batch, head)[
                    record_offset : record_offset + 6, 0:128
                ],
                self.decay_fp32_s6_ub,
            )
            mem_copy(
                out[start : start + 6, head * 128 : (head + 1) * 128],
                self.output_bf16_s6_ub,
            )
            if const_expr(self.use_token_window):
                if sequence_end > window_end:
                    mem_copy(
                        tile_slice(carry_out, (128, 128), (head, 0)),
                        self.recurrent.state,
                    )

    @jit
    def checkpoint_dot(self, state_low, state_high, weight_low, weight_high, mask):
        # 合并状态和权重在头维两个半区的点积。
        high_product = vmul(state_high, weight_high, mask=mask)
        if const_expr(self.checkpoint_accumulator_fma):
            dot_lanes = vmula(high_product, state_low, weight_low, mask=mask)
        else:
            dot_lanes = vmadd(state_low, weight_low, high_product, mask=mask)
        return vreduce_sum(dot_lanes, mask=mask)

    @jit
    def compute_rolling_six_coefficients(self):
        # 按源token逐步累乘衰减，生成六行间的递推系数。
        for source in range_constexpr(6):
            with vf(mode="simd"):
                mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                key_low = vload(self.key_fp32_s6_ub, source * HEAD_DIM)
                key_high = vload(
                    self.key_fp32_s6_ub, source * HEAD_DIM + FP32_VECTOR_SIZE
                )
                for target in range_constexpr(source, 6):
                    offset = target * HEAD_DIM
                    coeff_index = target * 6 + source
                    if const_expr(target > source):
                        # Extend this key's prefix using the original FP32 multiplication order.
                        key_low = vmul(
                            key_low, vload(self.decay_fp32_s6_ub, offset), mask=mask
                        )
                        key_high = vmul(
                            key_high,
                            vload(self.decay_fp32_s6_ub, offset + FP32_VECTOR_SIZE),
                            mask=mask,
                        )
                        k_low = vload(self.key_fp32_s6_ub, offset)
                        k_high = vload(self.key_fp32_s6_ub, offset + FP32_VECTOR_SIZE)
                        k_product = vmul(key_high, k_high, mask=mask)
                        key_dot = vreduce_sum(
                            vmula(k_product, key_low, k_low, mask=mask), mask=mask
                        )
                        vstore_first(self.coeff_a, coeff_index, key_dot)
                    q_low = vload(self.query_fp32_s6_ub, offset)
                    q_high = vload(self.query_fp32_s6_ub, offset + FP32_VECTOR_SIZE)
                    q_product = vmul(key_high, q_high, mask=mask)
                    query_dot = vreduce_sum(
                        vmula(q_product, key_low, q_low, mask=mask), mask=mask
                    )
                    vstore_first(self.coeff_b, coeff_index, query_dot)

    @jit
    def compute_six_rows(self, out, start, head, scale, lower, eps):
        # 先计算六行之间的依赖，再按token顺序更新预测值和输出。
        self.prepare_parameters_six(scale, lower, head)
        # 滚动路径逐步更新同一个源键，展开路径按目标行分别计算。两者都按目标行优先存放系数。
        if const_expr(self.rolling_six_coefficients):
            self.compute_rolling_six_coefficients()
        else:
            with vf(mode="simd"):
                mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                # 每个头分两段计算，按源行到目标行的顺序累乘衰减。
                target_k_first = vload(self.key_fp32_s6_ub, 0)
                target_k_second = vload(self.key_fp32_s6_ub, 64)
                target_q_first = vload(self.query_fp32_s6_ub, 0)
                target_q_second = vload(self.query_fp32_s6_ub, 64)
                source_k_first = vload(self.key_fp32_s6_ub, 0)
                source_k_second = vload(self.key_fp32_s6_ub, 64)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 0, query_dot)
            with vf(mode="simd"):
                mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                # 第二行开始有历史依赖，先对第一个源键施加当前步衰减，再计算它对预测和输出的贡献。
                target_k_first = vload(self.key_fp32_s6_ub, 128)
                target_k_second = vload(self.key_fp32_s6_ub, 192)
                target_q_first = vload(self.query_fp32_s6_ub, 128)
                target_q_second = vload(self.query_fp32_s6_ub, 192)
                source_k_first = vload(self.key_fp32_s6_ub, 0)
                source_k_second = vload(self.key_fp32_s6_ub, 64)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 128), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 192), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 6, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 6, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 128)
                source_k_second = vload(self.key_fp32_s6_ub, 192)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 7, query_dot)
            with vf(mode="simd"):
                mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                # 目标行 2 依次使用源行 0、1 的增量，当前行只参与输出，不能参与自身预测。
                target_k_first = vload(self.key_fp32_s6_ub, 256)
                target_k_second = vload(self.key_fp32_s6_ub, 320)
                target_q_first = vload(self.query_fp32_s6_ub, 256)
                target_q_second = vload(self.query_fp32_s6_ub, 320)
                source_k_first = vload(self.key_fp32_s6_ub, 0)
                source_k_second = vload(self.key_fp32_s6_ub, 64)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 128), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 192), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 256), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 320), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 12, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 12, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 128)
                source_k_second = vload(self.key_fp32_s6_ub, 192)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 256), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 320), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 13, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 13, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 256)
                source_k_second = vload(self.key_fp32_s6_ub, 320)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 14, query_dot)
            with vf(mode="simd"):
                mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                # 系数按六列存储，目标行 3 从下标 18 开始。每个源键只乘它之后的衰减。
                target_k_first = vload(self.key_fp32_s6_ub, 384)
                target_k_second = vload(self.key_fp32_s6_ub, 448)
                target_q_first = vload(self.query_fp32_s6_ub, 384)
                target_q_second = vload(self.query_fp32_s6_ub, 448)
                source_k_first = vload(self.key_fp32_s6_ub, 0)
                source_k_second = vload(self.key_fp32_s6_ub, 64)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 128), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 192), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 256), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 320), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 384), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 448), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 18, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 18, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 128)
                source_k_second = vload(self.key_fp32_s6_ub, 192)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 256), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 320), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 384), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 448), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 19, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 19, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 256)
                source_k_second = vload(self.key_fp32_s6_ub, 320)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 384), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 448), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 20, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 20, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 384)
                source_k_second = vload(self.key_fp32_s6_ub, 448)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 21, query_dot)
            with vf(mode="simd"):
                mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                # 目标行 4 的系数从下标 24 开始，源行越靠近目标行，需要累乘的衰减项越少。
                target_k_first = vload(self.key_fp32_s6_ub, 512)
                target_k_second = vload(self.key_fp32_s6_ub, 576)
                target_q_first = vload(self.query_fp32_s6_ub, 512)
                target_q_second = vload(self.query_fp32_s6_ub, 576)
                source_k_first = vload(self.key_fp32_s6_ub, 0)
                source_k_second = vload(self.key_fp32_s6_ub, 64)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 128), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 192), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 256), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 320), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 384), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 448), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 512), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 576), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 24, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 24, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 128)
                source_k_second = vload(self.key_fp32_s6_ub, 192)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 256), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 320), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 384), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 448), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 512), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 576), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 25, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 25, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 256)
                source_k_second = vload(self.key_fp32_s6_ub, 320)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 384), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 448), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 512), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 576), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 26, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 26, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 384)
                source_k_second = vload(self.key_fp32_s6_ub, 448)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 512), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 576), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 27, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 27, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 512)
                source_k_second = vload(self.key_fp32_s6_ub, 576)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 28, query_dot)
            with vf(mode="simd"):
                mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                # 最后一行使用此前全部五个增量，输出还要加上当前行的贡献，最后一个系数下标为 35。
                target_k_first = vload(self.key_fp32_s6_ub, 640)
                target_k_second = vload(self.key_fp32_s6_ub, 704)
                target_q_first = vload(self.query_fp32_s6_ub, 640)
                target_q_second = vload(self.query_fp32_s6_ub, 704)
                source_k_first = vload(self.key_fp32_s6_ub, 0)
                source_k_second = vload(self.key_fp32_s6_ub, 64)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 128), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 192), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 256), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 320), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 384), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 448), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 512), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 576), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 640), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 704), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 30, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 30, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 128)
                source_k_second = vload(self.key_fp32_s6_ub, 192)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 256), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 320), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 384), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 448), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 512), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 576), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 640), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 704), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 31, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 31, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 256)
                source_k_second = vload(self.key_fp32_s6_ub, 320)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 384), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 448), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 512), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 576), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 640), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 704), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 32, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 32, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 384)
                source_k_second = vload(self.key_fp32_s6_ub, 448)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 512), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 576), mask=mask
                )
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 640), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 704), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 33, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 33, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 512)
                source_k_second = vload(self.key_fp32_s6_ub, 576)
                source_k_first = vmul(
                    source_k_first, vload(self.decay_fp32_s6_ub, 640), mask=mask
                )
                source_k_second = vmul(
                    source_k_second, vload(self.decay_fp32_s6_ub, 704), mask=mask
                )
                key_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_k_first,
                        vmul(source_k_second, target_k_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_a, 34, key_dot)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 34, query_dot)
                source_k_first = vload(self.key_fp32_s6_ub, 640)
                source_k_second = vload(self.key_fp32_s6_ub, 704)
                query_dot = vreduce_sum(
                    vmadd(
                        source_k_first,
                        target_q_first,
                        vmul(source_k_second, target_q_second, mask=mask),
                        mask=mask,
                    ),
                    mask=mask,
                )
                vstore_first(self.coeff_b, 35, query_dot)
        # 六行之间的耦合系数已算完，现在可原地乘入从窗口起点到当前行的累计衰减。
        with vf(mode="simd"):
            mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            decay_first = vdups(1.0, dtypes.float32)
            decay_second = vdups(1.0, dtypes.float32)
            decay_first = vmul(decay_first, vload(self.decay_fp32_s6_ub, 0), mask=mask)
            decay_second = vmul(
                decay_second, vload(self.decay_fp32_s6_ub, 64), mask=mask
            )
            scaled_first = vmul(vload(self.key_fp32_s6_ub, 0), decay_first, mask=mask)
            scaled_second = vmul(
                vload(self.key_fp32_s6_ub, 64), decay_second, mask=mask
            )
            vstore(self.key_fp32_s6_ub, 0, scaled_first, mask)
            vstore(self.key_fp32_s6_ub, 64, scaled_second, mask)
            scaled_first = vmul(vload(self.query_fp32_s6_ub, 0), decay_first, mask=mask)
            scaled_second = vmul(
                vload(self.query_fp32_s6_ub, 64), decay_second, mask=mask
            )
            vstore(self.query_fp32_s6_ub, 0, scaled_first, mask)
            vstore(self.query_fp32_s6_ub, 64, scaled_second, mask)
            decay_first = vmul(
                decay_first, vload(self.decay_fp32_s6_ub, 128), mask=mask
            )
            decay_second = vmul(
                decay_second, vload(self.decay_fp32_s6_ub, 192), mask=mask
            )
            scaled_first = vmul(vload(self.key_fp32_s6_ub, 128), decay_first, mask=mask)
            scaled_second = vmul(
                vload(self.key_fp32_s6_ub, 192), decay_second, mask=mask
            )
            vstore(self.key_fp32_s6_ub, 128, scaled_first, mask)
            vstore(self.key_fp32_s6_ub, 192, scaled_second, mask)
            scaled_first = vmul(
                vload(self.query_fp32_s6_ub, 128), decay_first, mask=mask
            )
            scaled_second = vmul(
                vload(self.query_fp32_s6_ub, 192), decay_second, mask=mask
            )
            vstore(self.query_fp32_s6_ub, 128, scaled_first, mask)
            vstore(self.query_fp32_s6_ub, 192, scaled_second, mask)
            decay_first = vmul(
                decay_first, vload(self.decay_fp32_s6_ub, 256), mask=mask
            )
            decay_second = vmul(
                decay_second, vload(self.decay_fp32_s6_ub, 320), mask=mask
            )
            scaled_first = vmul(vload(self.key_fp32_s6_ub, 256), decay_first, mask=mask)
            scaled_second = vmul(
                vload(self.key_fp32_s6_ub, 320), decay_second, mask=mask
            )
            vstore(self.key_fp32_s6_ub, 256, scaled_first, mask)
            vstore(self.key_fp32_s6_ub, 320, scaled_second, mask)
            scaled_first = vmul(
                vload(self.query_fp32_s6_ub, 256), decay_first, mask=mask
            )
            scaled_second = vmul(
                vload(self.query_fp32_s6_ub, 320), decay_second, mask=mask
            )
            vstore(self.query_fp32_s6_ub, 256, scaled_first, mask)
            vstore(self.query_fp32_s6_ub, 320, scaled_second, mask)
            # 继续累乘前半段已经形成的衰减前缀，不能在第 4 个 token 重新从 1 开始。
            decay_first = vmul(
                decay_first, vload(self.decay_fp32_s6_ub, 384), mask=mask
            )
            decay_second = vmul(
                decay_second, vload(self.decay_fp32_s6_ub, 448), mask=mask
            )
            scaled_first = vmul(vload(self.key_fp32_s6_ub, 384), decay_first, mask=mask)
            scaled_second = vmul(
                vload(self.key_fp32_s6_ub, 448), decay_second, mask=mask
            )
            vstore(self.key_fp32_s6_ub, 384, scaled_first, mask)
            vstore(self.key_fp32_s6_ub, 448, scaled_second, mask)
            scaled_first = vmul(
                vload(self.query_fp32_s6_ub, 384), decay_first, mask=mask
            )
            scaled_second = vmul(
                vload(self.query_fp32_s6_ub, 448), decay_second, mask=mask
            )
            vstore(self.query_fp32_s6_ub, 384, scaled_first, mask)
            vstore(self.query_fp32_s6_ub, 448, scaled_second, mask)
            decay_first = vmul(
                decay_first, vload(self.decay_fp32_s6_ub, 512), mask=mask
            )
            decay_second = vmul(
                decay_second, vload(self.decay_fp32_s6_ub, 576), mask=mask
            )
            scaled_first = vmul(vload(self.key_fp32_s6_ub, 512), decay_first, mask=mask)
            scaled_second = vmul(
                vload(self.key_fp32_s6_ub, 576), decay_second, mask=mask
            )
            vstore(self.key_fp32_s6_ub, 512, scaled_first, mask)
            vstore(self.key_fp32_s6_ub, 576, scaled_second, mask)
            scaled_first = vmul(
                vload(self.query_fp32_s6_ub, 512), decay_first, mask=mask
            )
            scaled_second = vmul(
                vload(self.query_fp32_s6_ub, 576), decay_second, mask=mask
            )
            vstore(self.query_fp32_s6_ub, 512, scaled_first, mask)
            vstore(self.query_fp32_s6_ub, 576, scaled_second, mask)
            decay_first = vmul(
                decay_first, vload(self.decay_fp32_s6_ub, 640), mask=mask
            )
            decay_second = vmul(
                decay_second, vload(self.decay_fp32_s6_ub, 704), mask=mask
            )
            scaled_first = vmul(vload(self.key_fp32_s6_ub, 640), decay_first, mask=mask)
            scaled_second = vmul(
                vload(self.key_fp32_s6_ub, 704), decay_second, mask=mask
            )
            vstore(self.key_fp32_s6_ub, 640, scaled_first, mask)
            vstore(self.key_fp32_s6_ub, 704, scaled_second, mask)
            scaled_first = vmul(
                vload(self.query_fp32_s6_ub, 640), decay_first, mask=mask
            )
            scaled_second = vmul(
                vload(self.query_fp32_s6_ub, 704), decay_second, mask=mask
            )
            vstore(self.query_fp32_s6_ub, 640, scaled_first, mask)
            vstore(self.query_fp32_s6_ub, 704, scaled_second, mask)
        # 每两行共享一次状态读取。分别与 K、Q 点乘，暂存预测基值和输出基值。
        with vf(mode="simd"):
            mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            key_first_0 = vload(self.key_fp32_s6_ub, 0)
            key_second_0 = vload(self.key_fp32_s6_ub, 64)
            query_first_0 = vload(self.query_fp32_s6_ub, 0)
            query_second_0 = vload(self.query_fp32_s6_ub, 64)
            key_first_1 = vload(self.key_fp32_s6_ub, 128)
            key_second_1 = vload(self.key_fp32_s6_ub, 192)
            query_first_1 = vload(self.query_fp32_s6_ub, 128)
            query_second_1 = vload(self.query_fp32_s6_ub, 192)
            for value_row in dsl_range(0, HEAD_DIM, 1, unroll=2):
                state_first = vload(self.recurrent.state, value_row * HEAD_DIM)
                state_second = vload(
                    self.recurrent.state, value_row * HEAD_DIM + FP32_VECTOR_SIZE
                )
                kdot = self.checkpoint_dot(
                    state_first, state_second, key_first_0, key_second_0, mask
                )
                qdot = self.checkpoint_dot(
                    state_first, state_second, query_first_0, query_second_0, mask
                )
                vstore_first(self.delta_s6_ub, 0 + value_row, kdot)
                vstore_first(self.output_fp32_s6_ub, 0 + value_row, qdot)
                kdot = self.checkpoint_dot(
                    state_first, state_second, key_first_1, key_second_1, mask
                )
                qdot = self.checkpoint_dot(
                    state_first, state_second, query_first_1, query_second_1, mask
                )
                vstore_first(self.delta_s6_ub, 128 + value_row, kdot)
                vstore_first(self.output_fp32_s6_ub, 128 + value_row, qdot)
        with vf(mode="simd"):
            mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            key_first_2 = vload(self.key_fp32_s6_ub, 256)
            key_second_2 = vload(self.key_fp32_s6_ub, 320)
            query_first_2 = vload(self.query_fp32_s6_ub, 256)
            query_second_2 = vload(self.query_fp32_s6_ub, 320)
            key_first_3 = vload(self.key_fp32_s6_ub, 384)
            key_second_3 = vload(self.key_fp32_s6_ub, 448)
            query_first_3 = vload(self.query_fp32_s6_ub, 384)
            query_second_3 = vload(self.query_fp32_s6_ub, 448)
            # 复用同一状态行计算第 3、4 个 token 的键点积和查询点积。
            for value_row in dsl_range(0, HEAD_DIM, 1, unroll=2):
                state_first = vload(self.recurrent.state, value_row * HEAD_DIM)
                state_second = vload(
                    self.recurrent.state, value_row * HEAD_DIM + FP32_VECTOR_SIZE
                )
                kdot = self.checkpoint_dot(
                    state_first, state_second, key_first_2, key_second_2, mask
                )
                qdot = self.checkpoint_dot(
                    state_first, state_second, query_first_2, query_second_2, mask
                )
                vstore_first(self.delta_s6_ub, 256 + value_row, kdot)
                vstore_first(self.output_fp32_s6_ub, 256 + value_row, qdot)
                kdot = self.checkpoint_dot(
                    state_first, state_second, key_first_3, key_second_3, mask
                )
                qdot = self.checkpoint_dot(
                    state_first, state_second, query_first_3, query_second_3, mask
                )
                vstore_first(self.delta_s6_ub, 384 + value_row, kdot)
                vstore_first(self.output_fp32_s6_ub, 384 + value_row, qdot)
        with vf(mode="simd"):
            mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            key_first_4 = vload(self.key_fp32_s6_ub, 512)
            key_second_4 = vload(self.key_fp32_s6_ub, 576)
            query_first_4 = vload(self.query_fp32_s6_ub, 512)
            query_second_4 = vload(self.query_fp32_s6_ub, 576)
            key_first_5 = vload(self.key_fp32_s6_ub, 640)
            key_second_5 = vload(self.key_fp32_s6_ub, 704)
            query_first_5 = vload(self.query_fp32_s6_ub, 640)
            query_second_5 = vload(self.query_fp32_s6_ub, 704)
            for value_row in dsl_range(0, HEAD_DIM, 1, unroll=2):
                state_first = vload(self.recurrent.state, value_row * HEAD_DIM)
                state_second = vload(
                    self.recurrent.state, value_row * HEAD_DIM + FP32_VECTOR_SIZE
                )
                kdot = self.checkpoint_dot(
                    state_first, state_second, key_first_4, key_second_4, mask
                )
                qdot = self.checkpoint_dot(
                    state_first, state_second, query_first_4, query_second_4, mask
                )
                vstore_first(self.delta_s6_ub, 512 + value_row, kdot)
                vstore_first(self.output_fp32_s6_ub, 512 + value_row, qdot)
                kdot = self.checkpoint_dot(
                    state_first, state_second, key_first_5, key_second_5, mask
                )
                qdot = self.checkpoint_dot(
                    state_first, state_second, query_first_5, query_second_5, mask
                )
                vstore_first(self.delta_s6_ub, 640 + value_row, kdot)
                vstore_first(self.output_fp32_s6_ub, 640 + value_row, qdot)
        # 先处理值维前 64 列。每一行先修正预测，再计算增量，最后累加到输出。
        with vf(mode="simd"):
            mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            key_dot_0 = vload(self.delta_s6_ub, 0)
            query_dot_0 = vload(self.output_fp32_s6_ub, 0)
            key_dot_1 = vload(self.delta_s6_ub, 128)
            query_dot_1 = vload(self.output_fp32_s6_ub, 128)
            key_dot_2 = vload(self.delta_s6_ub, 256)
            query_dot_2 = vload(self.output_fp32_s6_ub, 256)
            key_dot_3 = vload(self.delta_s6_ub, 384)
            query_dot_3 = vload(self.output_fp32_s6_ub, 384)
            key_dot_4 = vload(self.delta_s6_ub, 512)
            query_dot_4 = vload(self.output_fp32_s6_ub, 512)
            key_dot_5 = vload(self.delta_s6_ub, 640)
            query_dot_5 = vload(self.output_fp32_s6_ub, 640)
            # 每行预测只使用此前各行的增量，输出还包含当前行的增量。
            prediction = key_dot_0
            value = vload(self.value_fp32_s6_ub, 0)
            beta = vload_broadcast(self.recurrent.bulk_beta, 0 * self.heads + head)
            delta_0 = vmul(vsub(value, prediction, mask=mask), beta, mask=mask)
            output_0 = query_dot_0
            output_0 = vmadd(
                delta_0, vload_broadcast(self.coeff_b, 0), output_0, mask=mask
            )
            prediction = key_dot_1
            prediction = vmadd(
                delta_0, vload_broadcast(self.coeff_a, 6), prediction, mask=mask
            )
            value = vload(self.value_fp32_s6_ub, 128)
            beta = vload_broadcast(self.recurrent.bulk_beta, 1 * self.heads + head)
            delta_1 = vmul(vsub(value, prediction, mask=mask), beta, mask=mask)
            output_1 = query_dot_1
            output_1 = vmadd(
                delta_0, vload_broadcast(self.coeff_b, 6), output_1, mask=mask
            )
            output_1 = vmadd(
                delta_1, vload_broadcast(self.coeff_b, 7), output_1, mask=mask
            )
            prediction = key_dot_2
            prediction = vmadd(
                delta_0, vload_broadcast(self.coeff_a, 12), prediction, mask=mask
            )
            prediction = vmadd(
                delta_1, vload_broadcast(self.coeff_a, 13), prediction, mask=mask
            )
            value = vload(self.value_fp32_s6_ub, 256)
            beta = vload_broadcast(self.recurrent.bulk_beta, 2 * self.heads + head)
            delta_2 = vmul(vsub(value, prediction, mask=mask), beta, mask=mask)
            output_2 = query_dot_2
            output_2 = vmadd(
                delta_0, vload_broadcast(self.coeff_b, 12), output_2, mask=mask
            )
            output_2 = vmadd(
                delta_1, vload_broadcast(self.coeff_b, 13), output_2, mask=mask
            )
            output_2 = vmadd(
                delta_2, vload_broadcast(self.coeff_b, 14), output_2, mask=mask
            )
            # 第 4 行的预测只累加前三行增量，得到本行增量后才将它加入查询输出。
            prediction = key_dot_3
            prediction = vmadd(
                delta_0, vload_broadcast(self.coeff_a, 18), prediction, mask=mask
            )
            prediction = vmadd(
                delta_1, vload_broadcast(self.coeff_a, 19), prediction, mask=mask
            )
            prediction = vmadd(
                delta_2, vload_broadcast(self.coeff_a, 20), prediction, mask=mask
            )
            value = vload(self.value_fp32_s6_ub, 384)
            beta = vload_broadcast(self.recurrent.bulk_beta, 3 * self.heads + head)
            delta_3 = vmul(vsub(value, prediction, mask=mask), beta, mask=mask)
            output_3 = query_dot_3
            output_3 = vmadd(
                delta_0, vload_broadcast(self.coeff_b, 18), output_3, mask=mask
            )
            output_3 = vmadd(
                delta_1, vload_broadcast(self.coeff_b, 19), output_3, mask=mask
            )
            output_3 = vmadd(
                delta_2, vload_broadcast(self.coeff_b, 20), output_3, mask=mask
            )
            output_3 = vmadd(
                delta_3, vload_broadcast(self.coeff_b, 21), output_3, mask=mask
            )
            prediction = key_dot_4
            prediction = vmadd(
                delta_0, vload_broadcast(self.coeff_a, 24), prediction, mask=mask
            )
            prediction = vmadd(
                delta_1, vload_broadcast(self.coeff_a, 25), prediction, mask=mask
            )
            prediction = vmadd(
                delta_2, vload_broadcast(self.coeff_a, 26), prediction, mask=mask
            )
            prediction = vmadd(
                delta_3, vload_broadcast(self.coeff_a, 27), prediction, mask=mask
            )
            value = vload(self.value_fp32_s6_ub, 512)
            beta = vload_broadcast(self.recurrent.bulk_beta, 4 * self.heads + head)
            delta_4 = vmul(vsub(value, prediction, mask=mask), beta, mask=mask)
            output_4 = query_dot_4
            output_4 = vmadd(
                delta_0, vload_broadcast(self.coeff_b, 24), output_4, mask=mask
            )
            output_4 = vmadd(
                delta_1, vload_broadcast(self.coeff_b, 25), output_4, mask=mask
            )
            output_4 = vmadd(
                delta_2, vload_broadcast(self.coeff_b, 26), output_4, mask=mask
            )
            output_4 = vmadd(
                delta_3, vload_broadcast(self.coeff_b, 27), output_4, mask=mask
            )
            output_4 = vmadd(
                delta_4, vload_broadcast(self.coeff_b, 28), output_4, mask=mask
            )
            prediction = key_dot_5
            prediction = vmadd(
                delta_0, vload_broadcast(self.coeff_a, 30), prediction, mask=mask
            )
            prediction = vmadd(
                delta_1, vload_broadcast(self.coeff_a, 31), prediction, mask=mask
            )
            prediction = vmadd(
                delta_2, vload_broadcast(self.coeff_a, 32), prediction, mask=mask
            )
            prediction = vmadd(
                delta_3, vload_broadcast(self.coeff_a, 33), prediction, mask=mask
            )
            prediction = vmadd(
                delta_4, vload_broadcast(self.coeff_a, 34), prediction, mask=mask
            )
            value = vload(self.value_fp32_s6_ub, 640)
            beta = vload_broadcast(self.recurrent.bulk_beta, 5 * self.heads + head)
            delta_5 = vmul(vsub(value, prediction, mask=mask), beta, mask=mask)
            output_5 = query_dot_5
            output_5 = vmadd(
                delta_0, vload_broadcast(self.coeff_b, 30), output_5, mask=mask
            )
            output_5 = vmadd(
                delta_1, vload_broadcast(self.coeff_b, 31), output_5, mask=mask
            )
            output_5 = vmadd(
                delta_2, vload_broadcast(self.coeff_b, 32), output_5, mask=mask
            )
            output_5 = vmadd(
                delta_3, vload_broadcast(self.coeff_b, 33), output_5, mask=mask
            )
            output_5 = vmadd(
                delta_4, vload_broadcast(self.coeff_b, 34), output_5, mask=mask
            )
            output_5 = vmadd(
                delta_5, vload_broadcast(self.coeff_b, 35), output_5, mask=mask
            )
            # 点积基值已全部读入寄存器，原来的位置可以安全复用为最终增量和输出。
            vstore(self.delta_s6_ub, 0, delta_0, mask)
            vstore(self.output_fp32_s6_ub, 0, output_0, mask)
            vstore(self.delta_s6_ub, 128, delta_1, mask)
            vstore(self.output_fp32_s6_ub, 128, output_1, mask)
            vstore(self.delta_s6_ub, 256, delta_2, mask)
            vstore(self.output_fp32_s6_ub, 256, output_2, mask)
            vstore(self.delta_s6_ub, 384, delta_3, mask)
            vstore(self.output_fp32_s6_ub, 384, output_3, mask)
            vstore(self.delta_s6_ub, 512, delta_4, mask)
            vstore(self.output_fp32_s6_ub, 512, output_4, mask)
            vstore(self.delta_s6_ub, 640, delta_5, mask)
            vstore(self.output_fp32_s6_ub, 640, output_5, mask)
        # 后 64 列使用相同的行间系数，列偏移加 64，六行的先后依赖保持不变。
        with vf(mode="simd"):
            mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            key_dot_0 = vload(self.delta_s6_ub, 64)
            query_dot_0 = vload(self.output_fp32_s6_ub, 64)
            key_dot_1 = vload(self.delta_s6_ub, 192)
            query_dot_1 = vload(self.output_fp32_s6_ub, 192)
            key_dot_2 = vload(self.delta_s6_ub, 320)
            query_dot_2 = vload(self.output_fp32_s6_ub, 320)
            key_dot_3 = vload(self.delta_s6_ub, 448)
            query_dot_3 = vload(self.output_fp32_s6_ub, 448)
            key_dot_4 = vload(self.delta_s6_ub, 576)
            query_dot_4 = vload(self.output_fp32_s6_ub, 576)
            key_dot_5 = vload(self.delta_s6_ub, 704)
            query_dot_5 = vload(self.output_fp32_s6_ub, 704)
            # 每行预测只使用此前各行的增量，输出还包含当前行的增量。
            prediction = key_dot_0
            value = vload(self.value_fp32_s6_ub, 64)
            beta = vload_broadcast(self.recurrent.bulk_beta, 0 * self.heads + head)
            delta_0 = vmul(vsub(value, prediction, mask=mask), beta, mask=mask)
            output_0 = query_dot_0
            output_0 = vmadd(
                delta_0, vload_broadcast(self.coeff_b, 0), output_0, mask=mask
            )
            prediction = key_dot_1
            prediction = vmadd(
                delta_0, vload_broadcast(self.coeff_a, 6), prediction, mask=mask
            )
            value = vload(self.value_fp32_s6_ub, 192)
            beta = vload_broadcast(self.recurrent.bulk_beta, 1 * self.heads + head)
            delta_1 = vmul(vsub(value, prediction, mask=mask), beta, mask=mask)
            output_1 = query_dot_1
            output_1 = vmadd(
                delta_0, vload_broadcast(self.coeff_b, 6), output_1, mask=mask
            )
            output_1 = vmadd(
                delta_1, vload_broadcast(self.coeff_b, 7), output_1, mask=mask
            )
            prediction = key_dot_2
            prediction = vmadd(
                delta_0, vload_broadcast(self.coeff_a, 12), prediction, mask=mask
            )
            prediction = vmadd(
                delta_1, vload_broadcast(self.coeff_a, 13), prediction, mask=mask
            )
            value = vload(self.value_fp32_s6_ub, 320)
            beta = vload_broadcast(self.recurrent.bulk_beta, 2 * self.heads + head)
            delta_2 = vmul(vsub(value, prediction, mask=mask), beta, mask=mask)
            output_2 = query_dot_2
            output_2 = vmadd(
                delta_0, vload_broadcast(self.coeff_b, 12), output_2, mask=mask
            )
            output_2 = vmadd(
                delta_1, vload_broadcast(self.coeff_b, 13), output_2, mask=mask
            )
            output_2 = vmadd(
                delta_2, vload_broadcast(self.coeff_b, 14), output_2, mask=mask
            )
            # 后半区复用与前半区一致的标量系数，只改变向量加载和存储的列位置。
            prediction = key_dot_3
            prediction = vmadd(
                delta_0, vload_broadcast(self.coeff_a, 18), prediction, mask=mask
            )
            prediction = vmadd(
                delta_1, vload_broadcast(self.coeff_a, 19), prediction, mask=mask
            )
            prediction = vmadd(
                delta_2, vload_broadcast(self.coeff_a, 20), prediction, mask=mask
            )
            value = vload(self.value_fp32_s6_ub, 448)
            beta = vload_broadcast(self.recurrent.bulk_beta, 3 * self.heads + head)
            delta_3 = vmul(vsub(value, prediction, mask=mask), beta, mask=mask)
            output_3 = query_dot_3
            output_3 = vmadd(
                delta_0, vload_broadcast(self.coeff_b, 18), output_3, mask=mask
            )
            output_3 = vmadd(
                delta_1, vload_broadcast(self.coeff_b, 19), output_3, mask=mask
            )
            output_3 = vmadd(
                delta_2, vload_broadcast(self.coeff_b, 20), output_3, mask=mask
            )
            output_3 = vmadd(
                delta_3, vload_broadcast(self.coeff_b, 21), output_3, mask=mask
            )
            prediction = key_dot_4
            prediction = vmadd(
                delta_0, vload_broadcast(self.coeff_a, 24), prediction, mask=mask
            )
            prediction = vmadd(
                delta_1, vload_broadcast(self.coeff_a, 25), prediction, mask=mask
            )
            prediction = vmadd(
                delta_2, vload_broadcast(self.coeff_a, 26), prediction, mask=mask
            )
            prediction = vmadd(
                delta_3, vload_broadcast(self.coeff_a, 27), prediction, mask=mask
            )
            value = vload(self.value_fp32_s6_ub, 576)
            beta = vload_broadcast(self.recurrent.bulk_beta, 4 * self.heads + head)
            delta_4 = vmul(vsub(value, prediction, mask=mask), beta, mask=mask)
            output_4 = query_dot_4
            output_4 = vmadd(
                delta_0, vload_broadcast(self.coeff_b, 24), output_4, mask=mask
            )
            output_4 = vmadd(
                delta_1, vload_broadcast(self.coeff_b, 25), output_4, mask=mask
            )
            output_4 = vmadd(
                delta_2, vload_broadcast(self.coeff_b, 26), output_4, mask=mask
            )
            output_4 = vmadd(
                delta_3, vload_broadcast(self.coeff_b, 27), output_4, mask=mask
            )
            output_4 = vmadd(
                delta_4, vload_broadcast(self.coeff_b, 28), output_4, mask=mask
            )
            prediction = key_dot_5
            prediction = vmadd(
                delta_0, vload_broadcast(self.coeff_a, 30), prediction, mask=mask
            )
            prediction = vmadd(
                delta_1, vload_broadcast(self.coeff_a, 31), prediction, mask=mask
            )
            prediction = vmadd(
                delta_2, vload_broadcast(self.coeff_a, 32), prediction, mask=mask
            )
            prediction = vmadd(
                delta_3, vload_broadcast(self.coeff_a, 33), prediction, mask=mask
            )
            prediction = vmadd(
                delta_4, vload_broadcast(self.coeff_a, 34), prediction, mask=mask
            )
            value = vload(self.value_fp32_s6_ub, 704)
            beta = vload_broadcast(self.recurrent.bulk_beta, 5 * self.heads + head)
            delta_5 = vmul(vsub(value, prediction, mask=mask), beta, mask=mask)
            output_5 = query_dot_5
            output_5 = vmadd(
                delta_0, vload_broadcast(self.coeff_b, 30), output_5, mask=mask
            )
            output_5 = vmadd(
                delta_1, vload_broadcast(self.coeff_b, 31), output_5, mask=mask
            )
            output_5 = vmadd(
                delta_2, vload_broadcast(self.coeff_b, 32), output_5, mask=mask
            )
            output_5 = vmadd(
                delta_3, vload_broadcast(self.coeff_b, 33), output_5, mask=mask
            )
            output_5 = vmadd(
                delta_4, vload_broadcast(self.coeff_b, 34), output_5, mask=mask
            )
            output_5 = vmadd(
                delta_5, vload_broadcast(self.coeff_b, 35), output_5, mask=mask
            )
            vstore(self.delta_s6_ub, 64, delta_0, mask)
            vstore(self.output_fp32_s6_ub, 64, output_0, mask)
            vstore(self.delta_s6_ub, 192, delta_1, mask)
            vstore(self.output_fp32_s6_ub, 192, output_1, mask)
            vstore(self.delta_s6_ub, 320, delta_2, mask)
            vstore(self.output_fp32_s6_ub, 320, output_2, mask)
            vstore(self.delta_s6_ub, 448, delta_3, mask)
            vstore(self.output_fp32_s6_ub, 448, output_3, mask)
            vstore(self.delta_s6_ub, 576, delta_4, mask)
            vstore(self.output_fp32_s6_ub, 576, output_4, mask)
            vstore(self.delta_s6_ub, 704, delta_5, mask)
            vstore(self.output_fp32_s6_ub, 704, output_5, mask)
        # 两个半区都已写完，按完整头宽计算输出归一化和门控。
        self.finish_outputs_six(scale, eps)

    @jit
    def prepare_parameters_six(self, scale, lower, head):
        # 准备六行的归一化向量、衰减和门控参数。
        with vf(mode="simd"):
            for token in dsl_range(0, 6, 1, unroll=1):
                query_inverse = vdups(0.0, dtypes.float32)
                key_inverse = vdups(0.0, dtypes.float32)
                full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                query_pre_bf16 = vload_unpack(
                    self.qslot, token * 128 + 0, unpack_mode=UnpackMode.B16_TO_B32
                )
                query_pre = vcast(query_pre_bf16, dtypes.float32, mask=full)
                query_post_bf16 = vload_unpack(
                    self.qslot,
                    token * 128 + FP32_VECTOR_SIZE,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
                query_post = vcast(query_post_bf16, dtypes.float32, mask=full)
                key_pre_bf16 = vload_unpack(
                    self.kslot, token * 128 + 0, unpack_mode=UnpackMode.B16_TO_B32
                )
                key_pre = vcast(key_pre_bf16, dtypes.float32, mask=full)
                key_post_bf16 = vload_unpack(
                    self.kslot,
                    token * 128 + FP32_VECTOR_SIZE,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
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
                query_sum_eps = vadds(query_sum, 1e-06, mask=lane0)
                query_norm = vsqrt(query_sum_eps, mask=lane0)
                # 两段平方和合并后再加稳定项，避免每段各自归一化。
                key_sum_eps = vadds(key_sum, 1e-06, mask=lane0)
                key_norm = vsqrt(key_sum_eps, mask=lane0)
                full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                query_denom = vdup(query_norm, mask=full)
                key_denom = vdup(key_norm, mask=full)
                if const_expr(self.recurrent.use_strict_math):
                    one = vdups(1.0, dtypes.float32)
                    query_inverse = vdiv(
                        one,
                        query_denom,
                        mask=full,
                        precision_mode=self.recurrent.precise_div,
                    )
                    key_inverse = vdiv(
                        one,
                        key_denom,
                        mask=full,
                        precision_mode=self.recurrent.precise_div,
                    )
                    query_pre = vmul(query_pre, query_inverse, mask=full)
                else:
                    query_pre = vdiv(query_pre, query_denom, mask=full)
                    query_pre = vmuls(query_pre, scale, mask=full)
                vstore(self.query_fp32_s6_ub, token * 128 + 0, query_pre, full)
                if const_expr(self.recurrent.use_strict_math):
                    query_post = vmul(query_post, query_inverse, mask=full)
                else:
                    query_post = vdiv(query_post, query_denom, mask=full)
                    query_post = vmuls(query_post, scale, mask=full)
                vstore(
                    self.query_fp32_s6_ub,
                    token * 128 + FP32_VECTOR_SIZE,
                    query_post,
                    full,
                )
                if const_expr(self.recurrent.use_strict_math):
                    key_pre = vmul(key_pre, key_inverse, mask=full)
                else:
                    key_pre = vdiv(key_pre, key_denom, mask=full)
                vstore(self.key_fp32_s6_ub, token * 128 + 0, key_pre, full)
                key_pre_fp16 = vcast(key_pre, dtypes.float16, mask=full)
                vstore_pack(
                    self.replay_key_s6_ub,
                    token * 128 + 0,
                    key_pre_fp16,
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )
                if const_expr(self.recurrent.use_strict_math):
                    key_post = vmul(key_post, key_inverse, mask=full)
                else:
                    key_post = vdiv(key_post, key_denom, mask=full)
                vstore(
                    self.key_fp32_s6_ub, token * 128 + FP32_VECTOR_SIZE, key_post, full
                )
                key_post_fp16 = vcast(key_post, dtypes.float16, mask=full)
                vstore_pack(
                    self.replay_key_s6_ub,
                    token * 128 + FP32_VECTOR_SIZE,
                    key_post_fp16,
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )
                full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                # 已提供衰减值时跳过门控变换，否则由原始投影、偏置和衰减参数现场计算。
                if const_expr(not self.precomputed_decay):
                    one = vdups(1.0, dtypes.float32)
                    negative_alpha = vload_broadcast(self.recurrent.bulk_alpha, head)
                    gate_offset = head * HEAD_DIM
                    raw_gate_pre_bf16 = vload_unpack(
                        self.gslot, token * 128 + 0, unpack_mode=UnpackMode.B16_TO_B32
                    )
                    raw_gate_pre = vcast(raw_gate_pre_bf16, dtypes.float32, mask=full)
                    raw_gate_post_bf16 = vload_unpack(
                        self.gslot,
                        token * 128 + FP32_VECTOR_SIZE,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    raw_gate_post = vcast(raw_gate_post_bf16, dtypes.float32, mask=full)
                    gate_bias_pre = vload(self.recurrent.dt_bias, gate_offset)
                    gate_pre = vadd(raw_gate_pre, gate_bias_pre, mask=full)
                    gate_pre = vmul(negative_alpha, gate_pre, mask=full)
                    gate_bias_post = vload(
                        self.recurrent.dt_bias, gate_offset + FP32_VECTOR_SIZE
                    )
                    gate_post = vadd(raw_gate_post, gate_bias_post, mask=full)
                    gate_post = vmul(negative_alpha, gate_post, mask=full)
                    activated_pre = vexp(gate_pre, mask=full)
                    activated_pre = vadds(activated_pre, 1.0, mask=full)
                    activated_pre = vdiv(
                        one,
                        activated_pre,
                        mask=full,
                        precision_mode=self.recurrent.precise_div,
                    )
                    activated_pre = vmuls(activated_pre, lower, mask=full)
                    activated_post = vexp(gate_post, mask=full)
                    activated_post = vadds(activated_post, 1.0, mask=full)
                    activated_post = vdiv(
                        one,
                        activated_post,
                        mask=full,
                        precision_mode=self.recurrent.precise_div,
                    )
                    activated_post = vmuls(activated_post, lower, mask=full)
                    decay_exp_pre = vexp(activated_pre, mask=full)
                    vstore(self.decay_fp32_s6_ub, token * 128 + 0, decay_exp_pre, full)
                    decay_exp_post = vexp(activated_post, mask=full)
                    vstore(
                        self.decay_fp32_s6_ub,
                        token * 128 + FP32_VECTOR_SIZE,
                        decay_exp_post,
                        full,
                    )
                # 值向量转为 FP32 后供六行预测使用，位置与同一 token 的 Q、K 对齐。
                value_bf16 = vload_unpack(
                    self.vslot, token * 128 + 0, unpack_mode=UnpackMode.B16_TO_B32
                )
                value = vcast(value_bf16, dtypes.float32, mask=full)
                vstore(self.value_fp32_s6_ub, token * 128 + 0, value, full)
                value_post_bf16 = vload_unpack(
                    self.vslot,
                    token * 128 + FP32_VECTOR_SIZE,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
                value_post = vcast(value_post_bf16, dtypes.float32, mask=full)
                vstore(
                    self.value_fp32_s6_ub,
                    token * 128 + FP32_VECTOR_SIZE,
                    value_post,
                    full,
                )
            vmem_bar("vst_vld")

    @jit
    def finish_outputs_six(self, scale, eps):
        # 对六行递推结果完成归一化和输出门控。
        with vf(mode="simd"):
            # 每行单独统计整个头的平方和，随后分段应用同一个归一化因子。
            for token in dsl_range(0, 6, 1, unroll=1):
                full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                one = vdups(1.0, dtypes.float32)
                raw_pre = vload(self.output_fp32_s6_ub, token * 128 + 0)
                raw_post = vload(self.output_fp32_s6_ub, token * 128 + FP32_VECTOR_SIZE)
                if const_expr(self.output_gate.use_strict_math):
                    raw_pre = vmuls(raw_pre, scale, mask=full)
                    raw_post = vmuls(raw_post, scale, mask=full)
                sum_pre = vreduce_sum(vmul(raw_pre, raw_pre, mask=full), mask=full)
                sum_post = vreduce_sum(vmul(raw_post, raw_post, mask=full), mask=full)
                total_sum = vadd(
                    vdup(sum_pre, mask=full), vdup(sum_post, mask=full), mask=full
                )
                mean_square = vmuls(total_sum, 1.0 / HEAD_DIM, mask=full)
                mean_square = vadds(mean_square, eps, mask=full)
                root_mean_square = vsqrt(mean_square, mask=full)
                inverse_rms = vdiv(
                    one,
                    root_mean_square,
                    mask=full,
                    precision_mode=self.output_gate.precise_div,
                )
                # 分段读取门控和权重，最终结果按原行号写回。
                for segment in range(D_SEGMENTS):
                    offset = segment * FP32_VECTOR_SIZE
                    raw = vload(self.output_fp32_s6_ub, token * 128 + offset)
                    if const_expr(self.output_gate.use_strict_math):
                        raw = vmuls(raw, scale, mask=full)
                    gamma = vload(self.output_gate.gamma_fp32, offset)
                    normalized = vmul(raw, inverse_rms, mask=full)
                    normalized = vmul(normalized, gamma, mask=full)
                    gate_bf16 = vload_unpack(
                        self.zslot,
                        token * 128 + offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    )
                    gate = vcast(gate_bf16, dtypes.float32, mask=full)
                    activated_gate = vneg(gate, mask=full)
                    activated_gate = vexp(activated_gate, mask=full)
                    activated_gate = vadds(activated_gate, 1.0, mask=full)
                    activated_gate = vdiv(
                        one,
                        activated_gate,
                        mask=full,
                        precision_mode=self.output_gate.precise_div,
                    )
                    final_output = vmul(normalized, activated_gate, mask=full)
                    final_bf16 = vcast(final_output, dtypes.bfloat16, mask=full)
                    vstore_pack(
                        self.output_bf16_s6_ub,
                        token * 128 + offset,
                        final_bf16,
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
            vmem_bar("vst_vld")


class CompactHeadStage(SequenceRecurrentStage):
    def __init__(self, heads, precomputed_decay=False):
        # 限定当前核组负责回放的头范围。
        super().__init__(
            heads,
            use_token_window=True,
            use_aiv_subblocks=True,
            use_fixed_seq_len=True,
            use_strict_math=True,
            prefetch_state=True,
            use_native_div=True,
            use_s6_bulk_replay=True,
            defer_state=True,
            precomputed_decay=precomputed_decay,
        )
        self.group_begin = 0
        self.group_count = 48
        self.replay_owned_heads = False
        self.wave_parameters_resident = False
        self.rotate_wave_lanes = False

    @jit
    def load_wave_parameters(self, gamma, alog, bias):
        # 为本轮并行处理的头加载参数。
        self.recurrent.load_gate_params(alog, bias)
        self.output_gate.load_gamma(gamma)
        with vf(mode="simd"):
            mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            vstore(
                self.recurrent.bulk_alpha,
                0,
                vneg(vexp(vload(self.recurrent.a_log, 0), mask=mask), mask=mask),
                mask,
            )

    @jit
    def replay_bulk(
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
        seq_offsets,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride0,
        scale,
        lower,
        eps,
        window_start=0,
        window_end=0,
        carry_in=None,
        carry_out=None,
        first_sequence=0,
        uniform_length=0,
        head_begin=0,
        head_end=0,
    ):
        # 批量处理S6序列并写回递推结果。
        if const_expr(not self.wave_parameters_resident):
            if const_expr(not self.precomputed_decay):
                self.recurrent.load_gate_params(alog, bias)
            self.output_gate.load_gamma(gamma)
            if const_expr(not self.precomputed_decay):
                with vf(mode="simd"):
                    mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                    vstore(
                        self.recurrent.bulk_alpha,
                        0,
                        vneg(
                            vexp(vload(self.recurrent.a_log, 0), mask=mask), mask=mask
                        ),
                        mask,
                    )
        first, step = (get_block_idx(), get_block_num())
        if const_expr(self.use_aiv_subblocks):
            first, step = (first * 2 + get_subblock_id(), step * 2)
        item_width = step if const_expr(self.replay_owned_heads) else self.group_count
        limit = indices.shape[0] * item_width
        # 限制本轮负责的头范围，分组回放时避免不同组重复更新同一状态。
        if const_expr(self.replay_owned_heads):
            first = first if first < self.group_count else limit
        if head_end > 0:
            limit = head_end
        # 轮转只改变任务分配顺序，状态寻址仍按实际头号计算。
        if const_expr(self.rotate_wave_lanes):
            remainder = limit % step
            wave = self.group_begin // self.group_count
            rotation = (wave * remainder) % step
            first = (first + step - rotation) % step
        first = first + head_begin
        if const_expr(self.prefetch_state):
            if first < limit:
                initial_slot = dtypes.int64(indices[first // item_width])
                initial_begin = (
                    initial_slot * checkpoint_stride0
                    + (self.group_begin + first % item_width) * 128 * 128
                )
                mem_copy(
                    self.recurrent.state_ring.next_write(),
                    checkpoint[initial_begin : initial_begin + 128 * 128,].view(
                        128, 128
                    ),
                    options=copy_options(l2_cache_ctl=4),
                )
        if first < limit:
            self.prefetch_six(
                convout,
                decay,
                beta,
                z,
                first_sequence,
                window_start,
                first // item_width,
                self.group_begin + first % item_width,
                replay_decay,
            )
        for item in range(first, limit, step):
            batch = item // item_width
            head = self.group_begin + item % item_width
            slot = dtypes.int64(indices[batch])
            if const_expr(self.use_fixed_seq_len):
                sequence_start = (first_sequence + batch) * uniform_length
                sequence_end = sequence_start + uniform_length
            else:
                sequence_start = dtypes.int64(seq_offsets[batch])
                sequence_end = dtypes.int64(seq_offsets[batch + 1])
            start = sequence_start
            end = sequence_end
            record_offset = dtypes.int64(0)
            if const_expr(self.use_token_window):
                start = (
                    0
                    if sequence_start < window_start
                    else sequence_start - window_start
                )
                end = (
                    sequence_end - window_start
                    if sequence_end < window_end
                    else window_end - window_start
                )
                record_offset = start + window_start - sequence_start
            if const_expr(self.prefetch_state):
                self.recurrent.state = self.recurrent.state_ring.next_read()
                # 用下一项的槽号和头号预取状态，不沿用当前请求的槽偏移。
                if item + step < limit:
                    next_batch = (item + step) // item_width
                    next_head = self.group_begin + (item + step) % item_width
                    next_slot = dtypes.int64(indices[next_batch])
                    next_begin = next_slot * checkpoint_stride0 + next_head * 128 * 128
                    mem_copy(
                        self.recurrent.state_ring.next_write(),
                        checkpoint[next_begin : next_begin + 128 * 128,].view(128, 128),
                        options=copy_options(l2_cache_ctl=4),
                    )
            else:
                state_begin = slot * checkpoint_stride0 + head * 128 * 128
                if const_expr(self.use_token_window):
                    if record_offset > 0:
                        mem_copy(
                            self.recurrent.state_ring.next_write(),
                            tile_slice(carry_in, (128, 128), (head, 0)),
                            options=copy_options(l2_cache_ctl=4),
                        )
                    else:
                        mem_copy(
                            self.recurrent.state_ring.next_write(),
                            checkpoint[state_begin : state_begin + 128 * 128,].view(
                                128, 128
                            ),
                            options=copy_options(l2_cache_ctl=4),
                        )
                else:
                    mem_copy(
                        self.recurrent.state_ring.next_write(),
                        checkpoint[state_begin : state_begin + 128 * 128,].view(
                            128, 128
                        ),
                        options=copy_options(l2_cache_ctl=4),
                    )
            # 取得当前六行的缓冲槽后再启动下一项预取，使搬运和计算重叠。
            self.acquire_six(head)
            if item + step < limit:
                self.prefetch_six(
                    convout,
                    decay,
                    beta,
                    z,
                    first_sequence,
                    window_start,
                    (item + step) // item_width,
                    self.group_begin + (item + step) % item_width,
                    replay_decay,
                )
            self.compute_six_rows(out, start, head, scale, lower, eps)
            mem_copy(
                replay_head(replay_u, batch, head)[
                    record_offset : record_offset + 6, 0:128
                ],
                self.delta_s6_ub,
            )
            mem_copy(
                replay_head(replay_k, batch, head)[
                    record_offset : record_offset + 6, 0:128
                ],
                self.replay_key_s6_ub,
            )
            if const_expr(not self.precomputed_decay):
                mem_copy(
                    replay_head(replay_decay, batch, head)[
                        record_offset : record_offset + 6, 0:128
                    ],
                    self.decay_fp32_s6_ub,
                )
            mem_copy(
                out[start : start + 6, head * 128 : (head + 1) * 128],
                self.output_bf16_s6_ub,
            )
            # 请求跨过窗口右边界时保存末状态，供下个窗口接续。
            if const_expr(self.use_token_window):
                if sequence_end > window_end:
                    mem_copy(
                        tile_slice(carry_out, (128, 128), (head, 0)),
                        self.recurrent.state,
                    )


class RotatedCompactHeadStage(CompactHeadStage):
    def __init__(self, heads, precomputed_decay=False):
        # 配置头组轮转起点和状态更新模式。
        super().__init__(heads, precomputed_decay=precomputed_decay)
        self.rotation = 0
        self.recurrent.fused_state = True

    @jit
    def replay_bulk(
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
        seq_offsets,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride0,
        scale,
        lower,
        eps,
        window_start=0,
        window_end=0,
        carry_in=None,
        carry_out=None,
        first_sequence=0,
        uniform_length=0,
        head_begin=0,
        head_end=0,
    ):
        # 批量处理S6序列并写回递推结果。
        if const_expr(not self.precomputed_decay):
            self.recurrent.load_gate_params(alog, bias)
        self.output_gate.load_gamma(gamma)
        if const_expr(not self.precomputed_decay):
            with vf(mode="simd"):
                mask, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
                vstore(
                    self.recurrent.bulk_alpha,
                    0,
                    vneg(vexp(vload(self.recurrent.a_log, 0), mask=mask), mask=mask),
                    mask,
                )
        first, step = (get_block_idx(), get_block_num())
        if const_expr(self.use_aiv_subblocks):
            first, step = (first * 2 + get_subblock_id(), step * 2)
        limit = indices.shape[0] * self.group_count
        if head_end > 0:
            limit = head_end
        first = (first + self.rotation) % step + head_begin
        # 先为组内首个有效任务定位检查点，头号要加回当前组的起点。
        if const_expr(self.prefetch_state):
            if first < limit:
                initial_slot = dtypes.int64(indices[first // self.group_count])
                initial_begin = (
                    initial_slot * checkpoint_stride0
                    + (self.group_begin + first % self.group_count) * 128 * 128
                )
                mem_copy(
                    self.recurrent.state_ring.next_write(),
                    checkpoint[initial_begin : initial_begin + 128 * 128,].view(
                        128, 128
                    ),
                    options=copy_options(l2_cache_ctl=4),
                )
        if first < limit:
            self.prefetch_six(
                convout,
                decay,
                beta,
                z,
                first_sequence,
                window_start,
                first // self.group_count,
                self.group_begin + first % self.group_count,
                replay_decay,
            )
        for item in range(first, limit, step):
            batch = item // self.group_count
            head = self.group_begin + item % self.group_count
            slot = dtypes.int64(indices[batch])
            if const_expr(self.use_fixed_seq_len):
                sequence_start = (first_sequence + batch) * uniform_length
                sequence_end = sequence_start + uniform_length
            else:
                sequence_start = dtypes.int64(seq_offsets[batch])
                sequence_end = dtypes.int64(seq_offsets[batch + 1])
            start = sequence_start
            end = sequence_end
            record_offset = dtypes.int64(0)
            if const_expr(self.use_token_window):
                start = (
                    0
                    if sequence_start < window_start
                    else sequence_start - window_start
                )
                end = (
                    sequence_end - window_start
                    if sequence_end < window_end
                    else window_end - window_start
                )
                record_offset = start + window_start - sequence_start
            if const_expr(self.prefetch_state):
                self.recurrent.state = self.recurrent.state_ring.next_read()
                # 下一项由当前任务号加子核步长得到，不能简单取相邻请求。
                if item + step < limit:
                    next_batch = (item + step) // self.group_count
                    next_head = self.group_begin + (item + step) % self.group_count
                    next_slot = dtypes.int64(indices[next_batch])
                    next_begin = next_slot * checkpoint_stride0 + next_head * 128 * 128
                    mem_copy(
                        self.recurrent.state_ring.next_write(),
                        checkpoint[next_begin : next_begin + 128 * 128,].view(128, 128),
                        options=copy_options(l2_cache_ctl=4),
                    )
            else:
                state_begin = slot * checkpoint_stride0 + head * 128 * 128
                if const_expr(self.use_token_window):
                    # 跨窗口的请求读携带状态，其余请求按槽号和组内头号读取检查点。
                    if record_offset > 0:
                        mem_copy(
                            self.recurrent.state_ring.next_write(),
                            tile_slice(carry_in, (128, 128), (head, 0)),
                            options=copy_options(l2_cache_ctl=4),
                        )
                    else:
                        mem_copy(
                            self.recurrent.state_ring.next_write(),
                            checkpoint[state_begin : state_begin + 128 * 128,].view(
                                128, 128
                            ),
                            options=copy_options(l2_cache_ctl=4),
                        )
                else:
                    mem_copy(
                        self.recurrent.state_ring.next_write(),
                        checkpoint[state_begin : state_begin + 128 * 128,].view(
                            128, 128
                        ),
                        options=copy_options(l2_cache_ctl=4),
                    )
            # 当前输入已交给计算阶段，下一组六行可进入另一个缓冲槽。
            self.acquire_six(head)
            if item + step < limit:
                self.prefetch_six(
                    convout,
                    decay,
                    beta,
                    z,
                    first_sequence,
                    window_start,
                    (item + step) // self.group_count,
                    self.group_begin + (item + step) % self.group_count,
                    replay_decay,
                )
            self.compute_six_rows(out, start, head, scale, lower, eps)
            mem_copy(
                replay_head(replay_u, batch, head)[
                    record_offset : record_offset + 6, 0:128
                ],
                self.delta_s6_ub,
            )
            mem_copy(
                replay_head(replay_k, batch, head)[
                    record_offset : record_offset + 6, 0:128
                ],
                self.replay_key_s6_ub,
            )
            if const_expr(not self.precomputed_decay):
                mem_copy(
                    replay_head(replay_decay, batch, head)[
                        record_offset : record_offset + 6, 0:128
                    ],
                    self.decay_fp32_s6_ub,
                )
            mem_copy(
                out[start : start + 6, head * 128 : (head + 1) * 128],
                self.output_bf16_s6_ub,
            )
            # 只有尚未结束的请求才需要跨窗口传递状态。
            if const_expr(self.use_token_window):
                if sequence_end > window_end:
                    mem_copy(
                        tile_slice(carry_out, (128, 128), (head, 0)),
                        self.recurrent.state,
                    )


class _TP4State:
    """双缓冲检查点和按 16 头排列的六行 beta。"""

    def __init__(self, beta):
        self.use_strict_math = True
        self.precise_div = False
        self.bulk_beta = beta
        self.state_ring = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((HEAD_DIM, HEAD_DIM)), depth=2
        )


class _TP4OutputGate(_OutputGateInputs):
    def __init__(self, gamma):
        self.use_strict_math = True
        self.precise_div = False
        self.gamma_fp32 = gamma


class TP4SixRowStage(RotatedCompactHeadStage):
    """沿用 TP1 的六行递推，把同周期的暂存区合并分配以节省同步标识。"""

    def __init__(self, heads):
        self.heads = heads
        self.group_begin = 0
        self.group_count = heads
        self.rotation = 0
        self.use_fixed_seq_len = True
        self.use_token_window = False
        self.use_aiv_subblocks = True
        self.prefetch_state = True
        self.precomputed_decay = True
        self.checkpoint_accumulator_fma = True
        self.rolling_six_coefficients = True
        self.narrow_beta = True
        # 前四组各六行，最后一行容纳 6 x 16 个 beta。
        self.inputs = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((25, HEAD_DIM)), depth=2
        )
        self.decay_s6_ub = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((6, HEAD_DIM)), depth=2
        )
        self.replay_key_s6_ub = Buffer(
            MemLoc.UB, dtypes.float16, make_layout((6, HEAD_DIM))
        )
        self.output_bf16_s6_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((6, HEAD_DIM))
        )
        tmp = Buffer(MemLoc.UB, dtypes.float32, make_layout((34, HEAD_DIM)))
        self.query_fp32_s6_ub = tmp[0:6, None]
        self.key_fp32_s6_ub = tmp[6:12, None]
        self.value_fp32_s6_ub = tmp[12:18, None]
        self.output_fp32_s6_ub = tmp[18:24, None]
        self.delta_s6_ub = tmp[24:30, None]
        self.coeff_a = tmp[30, None].flatten()
        self.coeff_b = tmp[31, None].flatten()
        self.recurrent = _TP4State(tmp[32, None].flatten())
        self.output_gate = _TP4OutputGate(tmp[33, None].flatten())

    @jit
    def prefetch_six(
        self,
        convout,
        decay,
        beta,
        z,
        first_sequence,
        window_start,
        batch,
        head,
        replay_decay=None,
    ):
        """将相同请求和头的 QKV、门控、beta 放入同一槽，衰减直接来自回放池。"""
        slot = self.inputs.next_write()
        mem_copy(slot[0:6, None], tile_slice(convout, (6, HEAD_DIM), (batch, head)))
        mem_copy(
            slot[6:12, None],
            tile_slice(convout, (6, HEAD_DIM), (batch, self.heads + head)),
        )
        mem_copy(
            slot[12:18, None],
            tile_slice(convout, (6, HEAD_DIM), (batch, 2 * self.heads + head)),
        )
        mem_copy(slot[18:24, None], tile_slice(z, (6, HEAD_DIM), (batch, head)))
        mem_copy(
            slot[24, 0 : 6 * self.heads].view(6, self.heads),
            beta[batch * 6 : batch * 6 + 6, 0 : self.heads],
        )
        mem_copy(
            self.decay_s6_ub.next_write(),
            replay_head(replay_decay, batch, head)[0:6, 0:HEAD_DIM],
        )

    @jit
    def acquire_six(self, head):
        """按请求取回预取槽，beta 使用与 TP1 相同的 sigmoid。"""
        slot = self.inputs.next_read()
        self.qslot = slot[0:6, None]
        self.kslot = slot[6:12, None]
        self.vslot = slot[12:18, None]
        self.zslot = slot[18:24, None]
        self.decay_fp32_s6_ub = self.decay_s6_ub.next_read()
        bslot = slot[24, 0 : 6 * self.heads].view(6, self.heads)
        self.activate_six_beta(bslot, head)


# H7168 TH and S16 retain their original arithmetic and state updates.
class _H7168RecurrentMath(_RecurrentMathBase):
    """使用调度提供的状态、向量和记录缓冲区执行递推算术。"""

    @jit
    def activate_g_beta(self, lower_bound: float, value_head):
        # 计算衰减门和更新系数beta。
        raw_g = self.raw_g.next_read()
        raw_beta = self.raw_beta.next_read()
        value_slot = self.value.next_read()
        replay_decay = self.replay_decay.next_write()
        with vf(mode="simd"):
            full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            one = vdups(1.0, dtypes.float32)
            alpha = vload_broadcast(self.a_log, value_head)
            alpha = vexp(alpha, mask=full)
            negative_alpha = vneg(alpha, mask=full)
            gate_offset = value_head * HEAD_DIM
            raw_gate_pre_bf16 = vload_unpack(
                raw_g, 0, unpack_mode=UnpackMode.B16_TO_B32
            )
            raw_gate_pre = vcast(raw_gate_pre_bf16, dtypes.float32, mask=full)
            # 门控向量的两个半区分别读取，与对应位置的偏置配对。
            raw_gate_post_bf16 = vload_unpack(
                raw_g, FP32_VECTOR_SIZE, unpack_mode=UnpackMode.B16_TO_B32
            )
            raw_gate_post = vcast(raw_gate_post_bf16, dtypes.float32, mask=full)
            gate_bias_pre = vload(self.dt_bias, gate_offset)
            gate_pre = vadd(raw_gate_pre, gate_bias_pre, mask=full)
            gate_pre = vmul(negative_alpha, gate_pre, mask=full)
            gate_bias_post = vload(self.dt_bias, gate_offset + FP32_VECTOR_SIZE)
            gate_post = vadd(raw_gate_post, gate_bias_post, mask=full)
            gate_post = vmul(negative_alpha, gate_post, mask=full)
            activated_pre = vexp(gate_pre, mask=full)
            activated_pre = vadds(activated_pre, 1.0, mask=full)
            activated_pre = vdiv(
                one, activated_pre, mask=full, precision_mode=self.precise_div
            )
            activated_pre = vmuls(activated_pre, lower_bound, mask=full)
            activated_post = vexp(gate_post, mask=full)
            activated_post = vadds(activated_post, 1.0, mask=full)
            activated_post = vdiv(
                one, activated_post, mask=full, precision_mode=self.precise_div
            )
            activated_post = vmuls(activated_post, lower_bound, mask=full)
            decay_exp_pre = vexp(activated_pre, mask=full)
            vstore(self.decay_exp, 0, decay_exp_pre, full)
            vstore(replay_decay, 0, decay_exp_pre, full)
            decay_exp_post = vexp(activated_post, mask=full)
            vstore(self.decay_exp, FP32_VECTOR_SIZE, decay_exp_post, full)
            vstore(replay_decay, FP32_VECTOR_SIZE, decay_exp_post, full)

            # beta 是每头一个标量，激活后用于该头全部值维的增量计算。
            beta_logit_bf16 = vload_unpack(
                raw_beta, 0, unpack_mode=UnpackMode.B16_TO_B32
            )
            beta_logit = vcast(beta_logit_bf16, dtypes.float32, mask=full)
            beta = vneg(beta_logit, mask=full)
            beta = vexp(beta, mask=full)
            beta = vadds(beta, 1.0, mask=full)
            beta = vdiv(one, beta, mask=full, precision_mode=self.precise_div)
            vstore(self.ub_beta, 0, beta, full)
            value_bf16 = vload_unpack(value_slot, 0, unpack_mode=UnpackMode.B16_TO_B32)
            value = vcast(value_bf16, dtypes.float32, mask=full)
            vstore(self.ub_value, 0, value, full)
            value_post_bf16 = vload_unpack(
                value_slot, FP32_VECTOR_SIZE, unpack_mode=UnpackMode.B16_TO_B32
            )
            value_post = vcast(value_post_bf16, dtypes.float32, mask=full)
            vstore(self.ub_value, FP32_VECTOR_SIZE, value_post, full)


class H7168RecurrentKDAStage(_H7168RecurrentMath):
    """为一个完整的 value head 执行带回放记录的 delta 规则递推。"""

    def __init__(
        self,
        row_block: int,
        num_heads: int,
        state_key_unroll: int = KDA_STATE_KEY_UNROLL,
        state_update_unroll: int = KDA_STATE_UPDATE_UNROLL,
        state_buffer_depth: int = 1,
        use_strict_math: bool = False,
    ):
        # 配置递推精度和状态缓冲，逐头处理键维与值维。
        self.use_strict_math = bool(use_strict_math)
        self.fused_state = False
        self.precise_div = self.use_strict_math
        self.row_block = row_block
        self.num_heads = int(num_heads)
        self.state_key_unroll = int(state_key_unroll)
        self.state_update_unroll = int(state_update_unroll)
        self.state_ring = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.row_block, HEAD_DIM)),
            depth=state_buffer_depth,
        )
        self.state = self.state_ring.next_write()
        self.key = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, HEAD_DIM)))
        self.query = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, HEAD_DIM)))
        self.decay_exp = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, HEAD_DIM)))
        self.ub_value = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, self.row_block))
        )
        self.ub_beta = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, FP32_VECTOR_SIZE))
        )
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
            MemLoc.UB, dtypes.float16, make_layout((1, HEAD_DIM)), depth=1
        )
        self.replay_decay = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, HEAD_DIM)), depth=1
        )
        self.raw_query = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, HEAD_DIM)), depth=2
        )
        self.raw_key = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, HEAD_DIM)), depth=2
        )
        self.raw_g = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, HEAD_DIM)), depth=2
        )
        self.raw_beta = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, FP32_VECTOR_SIZE)), depth=2
        )
        self.dt_bias = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((self.num_heads, HEAD_DIM))
        )
        self.a_log = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.num_heads,)))

    def load_state(self, state_gm):
        # 从状态池载入当前头的递推状态。
        mem_copy(self.state, state_gm, options=copy_options(l2_cache_ctl=2))


class H7168OutputGateStage(_OutputGateInputs):
    """为一个完整的 value head 执行 RMSNorm 和 sigmoid 输出门控。"""

    def __init__(self, use_strict_math=False):
        # 准备归一化权重与门控计算使用的向量缓冲。
        self.use_strict_math = bool(use_strict_math)
        self.precise_div = self.use_strict_math
        self.gamma_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((HEAD_DIM,)))
        self.gate_input = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, HEAD_DIM)), depth=2
        )
        self.output = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, HEAD_DIM)), depth=2
        )

    @jit
    def apply_and_store(
        self,
        output_gm,
        rms_norm_eps: float,
        recurrent_output,
        output_scale: float = 1.0,
    ):
        """执行 FP32 RMSNorm 和 sigmoid，并发布门控后的 BF16 结果。"""
        gate_input_slot = self.gate_input.next_read()
        output_slot = self.output.next_write()
        with vf(mode="simd"):
            full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            one = vdups(1.0, dtypes.float32)
            raw_pre = vload(recurrent_output, 0)
            raw_post = vload(recurrent_output, FP32_VECTOR_SIZE)
            if const_expr(self.use_strict_math):
                # Apply scale after the recurrent dot, before RMSNorm.
                raw_pre = vmuls(raw_pre, output_scale, mask=full)
                raw_post = vmuls(raw_post, output_scale, mask=full)
            sum_pre = vreduce_sum(vmul(raw_pre, raw_pre, mask=full), mask=full)
            sum_post = vreduce_sum(vmul(raw_post, raw_post, mask=full), mask=full)
            total_sum = vadd(
                vdup(sum_pre, mask=full), vdup(sum_post, mask=full), mask=full
            )
            mean_square = vmuls(total_sum, 1.0 / HEAD_DIM, mask=full)
            mean_square = vadds(mean_square, rms_norm_eps, mask=full)
            root_mean_square = vsqrt(mean_square, mask=full)
            inverse_rms = vdiv(
                one, root_mean_square, mask=full, precision_mode=self.precise_div
            )
            for segment in range(D_SEGMENTS):
                offset = segment * FP32_VECTOR_SIZE
                raw = vload(recurrent_output, offset)
                if const_expr(self.use_strict_math):
                    raw = vmuls(raw, output_scale, mask=full)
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
                activated_gate = vdiv(
                    one, activated_gate, mask=full, precision_mode=self.precise_div
                )
                final_output = vmul(normalized, activated_gate, mask=full)
                final_bf16 = vcast(final_output, dtypes.bfloat16, mask=full)
                vstore_pack(
                    output_slot, offset, final_bf16, full, pack_mode=PackMode.B32_TO_B16
                )
        mem_copy(output_gm, output_slot)


class H7168SequenceRecurrentStage:
    """从只读检查点回放任意正长度的序列。"""

    def __init__(
        self,
        heads,
        use_token_window=False,
        use_aiv_subblocks=False,
        use_fixed_seq_len=False,
        use_strict_math=False,
        prefetch_state=False,
        use_native_div=False,
    ):
        # 窗口限定有效行，双AIV子核分摊头任务，定长模式按序列号推导边界。
        self.prefetch_state = bool(prefetch_state)
        self.use_token_window = use_token_window
        self.use_aiv_subblocks = use_aiv_subblocks
        self.use_fixed_seq_len = use_fixed_seq_len
        self.heads = int(heads)
        self.recurrent = H7168RecurrentKDAStage(
            128,
            self.heads,
            state_buffer_depth=2 if prefetch_state else 1,
            use_strict_math=use_strict_math,
        )
        self.output_gate = H7168OutputGateStage(use_strict_math=use_strict_math)
        if use_native_div:
            self.recurrent.precise_div = False
            self.output_gate.precise_div = False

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
        seq_offsets,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride0,
        scale,
        lower,
        eps,
        window_start=0,
        window_end=0,
        carry_in=None,
        carry_out=None,
        first_sequence=0,
        uniform_length=0,
    ):
        # 按序列边界和状态槽逐头执行递推。
        self.recurrent.load_gate_params(alog, bias)
        self.output_gate.load_gamma(gamma)
        first, step = get_block_idx(), get_block_num()
        if const_expr(self.use_aiv_subblocks):
            first, step = first * 2 + get_subblock_id(), step * 2
        if const_expr(self.prefetch_state):
            if first < indices.shape[0] * self.heads:
                initial_slot = dtypes.int64(indices[first // self.heads])
                initial_begin = (
                    initial_slot * checkpoint_stride0 + (first % self.heads) * 128 * 128
                )
                self.recurrent.load_state(
                    checkpoint[initial_begin : initial_begin + 128 * 128,].view(
                        128, 128
                    )
                )
        for item in range(first, indices.shape[0] * self.heads, step):
            batch = item // self.heads
            head = item % self.heads
            slot = dtypes.int64(indices[batch])
            # 定长输入直接推导边界，变长输入从累积偏移表取得当前请求区间。
            if const_expr(self.use_fixed_seq_len):
                sequence_start = (first_sequence + batch) * uniform_length
                sequence_end = sequence_start + uniform_length
            else:
                sequence_start = dtypes.int64(seq_offsets[batch])
                sequence_end = dtypes.int64(seq_offsets[batch + 1])
            start = sequence_start
            end = sequence_end
            record_offset = dtypes.int64(0)
            # 计算请求和当前窗口的交集，将全局行坐标换为窗口内坐标。
            if const_expr(self.use_token_window):
                start = (
                    0
                    if sequence_start < window_start
                    else sequence_start - window_start
                )
                end = (
                    sequence_end - window_start
                    if sequence_end < window_end
                    else window_end - window_start
                )
                record_offset = start + window_start - sequence_start
            if const_expr(self.prefetch_state):
                self.recurrent.state = self.recurrent.state_ring.next_read()
                # 根据下一项的请求号预取对应状态，越过最后一项时不再搬运。
                if item + step < indices.shape[0] * self.heads:
                    next_batch = (item + step) // self.heads
                    next_head = (item + step) % self.heads
                    next_slot = dtypes.int64(indices[next_batch])
                    next_begin = next_slot * checkpoint_stride0 + next_head * 128 * 128
                    mem_copy(
                        self.recurrent.state_ring.next_write(),
                        checkpoint[next_begin : next_begin + 128 * 128,].view(128, 128),
                        options=copy_options(l2_cache_ctl=2),
                    )
            else:
                state_begin = slot * checkpoint_stride0 + head * 128 * 128
                if const_expr(self.use_token_window):
                    # 请求起点在上一窗口时使用传入状态，不能重新从检查点启动。
                    if record_offset > 0:
                        self.recurrent.load_state(
                            tile_slice(carry_in, (128, 128), (head, 0))
                        )
                    else:
                        self.recurrent.load_state(
                            checkpoint[state_begin : state_begin + 128 * 128,].view(
                                128, 128
                            )
                        )
                else:
                    self.recurrent.load_state(
                        checkpoint[state_begin : state_begin + 128 * 128,].view(
                            128, 128
                        )
                    )
            # 按时间顺序推进同一请求，回放下标要包含此前窗口已处理的 token 数。
            for token in range(start, end):
                record_index = token - start + record_offset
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
                        replay_head(replay_k, batch, head), (1, 128), (record_index, 0)
                    )
                )
                self.recurrent.activate_g_beta(lower, head)
                self.recurrent.publish_replay_decay(
                    tile_slice(
                        replay_head(replay_decay, batch, head),
                        (1, 128),
                        (record_index, 0),
                    )
                )
                self.recurrent.compute_delta()
                self.recurrent.publish_replay_u(
                    tile_slice(
                        replay_head(replay_u, batch, head), (1, 128), (record_index, 0)
                    )
                )
                self.recurrent.update_state()
                self.output_gate.apply_and_store(
                    tile_slice(out, (1, 128), (token, head)),
                    eps,
                    self.recurrent.out,
                    scale,
                )
            # 只有窗口中途截断的请求才需要保留末状态。
            if const_expr(self.use_token_window):
                if sequence_end > window_end:
                    mem_copy(
                        tile_slice(carry_out, (128, 128), (head, 0)),
                        self.recurrent.state,
                    )


class ProjectionCast:
    """在配对 AIV 上将当前分块的 FP32 投影结果转换为 BF16。"""

    @jit
    def cast_result(self):
        """将 L0C 发送给两个配对 AIV，再分别转换各 AIV 负责的半块。"""
        self.acquire_result()
        with vf(mode="simd"):
            full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            for segment in range(self.row_block * self.tile_width // FP32_VECTOR_SIZE):
                offset = segment * FP32_VECTOR_SIZE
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


class Projection384Cast:
    """在配对 AIV 上将当前分块的 FP32 投影结果转换为 BF16。"""

    @jit
    def cast_result(self):
        # 将累加结果转换为下游需要的数据类型。
        with vf(mode="simd"):
            full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            for segment in range(self.rows // 2 * PROJ_TILE_N // FP32_VECTOR_SIZE):
                offset = segment * FP32_VECTOR_SIZE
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


class ResidentProjectionCast:
    """在配对 AIV 上将当前分块的 FP32 投影结果转换为 BF16。"""

    @jit
    def cast_result(self):
        # 将累加结果转换为下游需要的数据类型。
        with vf(mode="simd"):
            full, _ = update_mask(FP32_VECTOR_SIZE, elem_bits=32)
            for segment in range(PROJ_TILE_M // 2 * PROJ_TILE_N // FP32_VECTOR_SIZE):
                offset = segment * FP32_VECTOR_SIZE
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
