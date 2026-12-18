# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega KDA 的模型常量、状态池视图、调度配置及存储搬运。"""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import torch
from cannbotdsl import Tensor, dtypes
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops.memcpy import copy_options, mem_copy

# 模型规格。TH 支持两种隐藏维度，BSH 使用 H7168。
MODEL_HEAD_COUNT = 96
HEAD_DIM = 128
H7168 = 7168
H4096 = 4096

# 张量并行度及每个分片的注意力头数
TP4 = 4
TP8 = 8
TP16 = 16
TP4_HEADS = MODEL_HEAD_COUNT // TP4
TP8_HEADS = MODEL_HEAD_COUNT // TP8
TP16_HEADS = MODEL_HEAD_COUNT // TP16

# 序列长度和卷积核大小
S4 = 4
S8 = 8
CONV_KERNEL_SIZE = 4

# 单次向量计算处理的 FP32 元素数
FP32_VECTOR_SIZE = 64

# 投影矩阵的行、列和归约维分块。K 分块用于计数，L1、L0 搬运粒度单独设置。
PROJ_TILE_M = 128
PROJ_TILE_N = 128
PROJ_TILE_K = 128

# Beta 投影的列对齐宽度和 S6 辅助投影的列分块
BETA_TILE_WIDTH = 16
S6_BETA_TILE_WIDTH = 64

# S6 跨注意力头拼接时的半头列宽
S6_HALF_HEAD_WIDTH = HEAD_DIM // 2

# 输入投影和输出投影在 L1、L0 的 K 维分块
INPUT_PROJ_L1_K = 256
INPUT_PROJ_L0_K = 128
OUTPUT_PROJ_L1_K = 256
OUTPUT_PROJ_L0_K = 64

# 使用批次分组调度时，每组处理的请求数
BATCH_GROUP_SIZE = 16

# TP16 下每个 N384 任务处理 384 列，Q、K、V 共分为 6 个任务。
QKV_COUNT = 3
N384 = 384
TP16_QKV_TASK_COUNT = QKV_COUNT * TP16_HEADS * HEAD_DIM // N384


# S6 专用路径的请求长度和本地头数。
_S6_TOKENS = 6
_S6_HEADS = 64
# H4096 的 64 个头按 TP4 切分，与 H7168 的 24 个本地头区分。
H4096_TP4_HEADS = _S6_HEADS // TP4


def conv_weight_shape(heads, rank):
    """Recover the validated convolution layout from a scalar OpKit key."""
    if rank == 2:
        return (CONV_KERNEL_SIZE, 3 * heads * HEAD_DIM)
    if rank == 3:
        return (3, CONV_KERNEL_SIZE, HEAD_DIM)
    if rank == 4:
        return (3, heads, CONV_KERNEL_SIZE, HEAD_DIM)
    raise ValueError(f"Unsupported convolution weight rank {rank}")


class ReplayPool(NamedTuple):
    """将 PA 存储展平，并保留独立的元素步长和逻辑 batch 映射。"""

    data: Tensor
    indices: Tensor
    stride0: int
    heads: int
    capacity: int


class CheckpointPool(NamedTuple):
    data: Tensor
    indices: Tensor
    stride0: int


class ConvPool(NamedTuple):
    data: Tensor
    stride0: int
    length: int
    width: int


@jit
def replay_head(pool, batch, head):
    # 通过批次索引定位状态槽，返回单头的回放记录视图。
    slot = dtypes.int64(pool.indices[batch])
    begin = slot * pool.stride0 + head * pool.capacity * HEAD_DIM
    return pool.data[begin : begin + pool.capacity * HEAD_DIM,].view(
        pool.capacity, HEAD_DIM
    )


@jit
def replay_batches(pool, begin, end):
    # 仅切分批次索引，底层回放记录仍由原池持有。
    return ReplayPool(
        pool.data, pool.indices[begin:end,], pool.stride0, pool.heads, pool.capacity
    )


@jit
def checkpoint_head(pool, batch, head):
    # 按槽号和头号定位单头的方形检查点矩阵。
    slot = dtypes.int64(pool.indices[batch])
    begin = slot * pool.stride0 + head * HEAD_DIM * HEAD_DIM
    return pool.data[begin : begin + HEAD_DIM * HEAD_DIM,].view(HEAD_DIM, HEAD_DIM)


@jit
def checkpoint_batches(pool, begin, end):
    """Slice logical batches while retaining the physical checkpoint pool."""
    return CheckpointPool(pool.data, pool.indices[begin:end,], pool.stride0)


@jit
def conv_slot(pool, slot):
    # 按物理步长定位卷积槽，恢复历史行和通道维。
    begin = slot * pool.stride0
    return pool.data[begin : begin + pool.length * pool.width,].view(
        pool.length, pool.width
    )


def physical_span(tensor):
    # 创建覆盖首行到末行的平坦视图，保留行间填充。
    span = (tensor.shape[0] - 1) * tensor.stride(0) + tensor[0].numel()
    return tensor.as_strided((span,), (1,))


@dataclasses.dataclass(frozen=True)
class Schedule:
    """保存当前 TP 的编译期分块与缓存策略。"""

    ragged_output: bool = False
    ragged_main: bool = False
    main_rows: int = 128
    auxiliary_rows: int = 0
    main_width: int = 384
    split_fb: bool = True
    publish_rows: int = 64
    resident_output_weight: bool = True
    state_update_unroll: int = 2
    main_weight_l2_cache_ctl: int = 4
    state_store_l2_cache_ctl: int = 4
    state_load_l2_cache_ctl: int = 2
    fa_width: int = 128
    auxiliary_weight_l2_cache_ctl: int = 4
    output_kc: int = 0

    def __post_init__(self):
        # 检查调度参数和投影分块是否满足模板约束。
        if self.fa_width not in (32, 64, 128):
            raise ValueError("unsupported Fa partition width")
        # Fa 只生成部分列时，第二级投影必须等各分块拼好后才能读取。
        if self.fa_width != 128 and (not self.split_fb):
            raise ValueError("partitioned Fa requires split_fb")
        if self.main_weight_l2_cache_ctl not in (0, 4):
            raise ValueError("main_weight_l2_cache_ctl must be 0 or 4")
        if self.auxiliary_weight_l2_cache_ctl not in (0, 4):
            raise ValueError("auxiliary_weight_l2_cache_ctl must be 0 or 4")
        if self.output_kc not in (0, 128, 256, 384):
            raise ValueError("output_kc must be 0,128,256 or384")
        if self.state_store_l2_cache_ctl not in (0, 4):
            raise ValueError("state_store_l2_cache_ctl must be 0 or 4")
        if self.state_load_l2_cache_ctl not in (0, 2, 4):
            raise ValueError("state_load_l2_cache_ctl must be 0, 2 or 4")
        # 尾行支持与列宽绑定，行块和列块各自合法也不代表组合可用。
        if self.ragged_main and self.main_width != 256:
            raise ValueError("ragged_main requires N256")
        if self.main_width not in (128, 256, 384):
            raise ValueError("main_width must be 128,256,384")
        if self.main_rows not in (32, 64, 128, 256):
            raise ValueError("main_rows must be 32,64,128,256")
        if self.main_rows == 256 and self.main_width != 256:
            raise ValueError("M256 requires the N256 projection stage")
        if self.auxiliary_rows not in (0, 16, 32, 64, 128):
            raise ValueError("auxiliary_rows must be 0,16,32,64,128")
        if self.publish_rows not in (16, 32, 64, 128, 256):
            raise ValueError("publish_rows must be 16,32,64,128,256")
        if self.state_update_unroll not in (1, 2, 4):
            raise ValueError("state_update_unroll must be 1,2,4")


def pack_conv_weights(conv1d_weight: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Expose QKV/head/tap/channel as a view of each supported weight layout."""
    if tuple(conv1d_weight.shape) == (3, num_heads, CONV_KERNEL_SIZE, HEAD_DIM):
        return conv1d_weight
    if tuple(conv1d_weight.shape) == (3, CONV_KERNEL_SIZE, HEAD_DIM):
        return conv1d_weight[:, None, :, :].expand(
            3, num_heads, CONV_KERNEL_SIZE, HEAD_DIM
        )
    if tuple(conv1d_weight.shape) == (CONV_KERNEL_SIZE, 3 * num_heads * HEAD_DIM):
        return conv1d_weight.view(CONV_KERNEL_SIZE, 3, num_heads, HEAD_DIM).permute(
            1, 2, 0, 3
        )
    raise ValueError("conv1d_weight must be [3,N,4,D], [3,4,D], or [4,3*N*D]")


def mega_workspace_views(workspace, row_count, widths):
    # 将工作区按各阶段的列宽拆成二维视图。
    regions = torch.split(workspace, [row_count * width for width in widths])
    views = []
    for region, width in zip(regions, widths):
        views.append(region.view(row_count, width))
    return tuple(views)


@jit
def copy_weight_with_policy(weight_dst, weight_src, policy):
    # 按指定的L2缓存策略搬运权重。
    if policy == 0:
        mem_copy(weight_dst, weight_src, options=copy_options(l2_cache_ctl=0))
    else:
        mem_copy(weight_dst, weight_src, options=copy_options(l2_cache_ctl=4))
