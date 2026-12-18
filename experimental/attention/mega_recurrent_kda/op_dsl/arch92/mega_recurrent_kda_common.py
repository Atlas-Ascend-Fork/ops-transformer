# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""模型常量、架构配额、调度描述、状态池与张量视图。"""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import cannbotdsl
import torch
from cannbotdsl import dtypes, PIPE, Tensor
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops.sync import (
    cube_sync_block_arrive,
    cube_sync_block_wait,
    vec_sync_block_arrive,
    vec_sync_block_wait,
)

try:
    from cannbotdsl.tensor import from_tensor
except ImportError:
    from cannbotdsl.tensor import reinterpret as from_tensor


# 模型形状
MODEL_HEAD_COUNT = 96
HIDDEN_SIZE = 7168
D = 128

# TP 度数和每分片 head 数
TP4_TP_DEGREE = 4
TP8_TP_DEGREE = 8
TP16_TP_DEGREE = 16
TP4_HEADS = MODEL_HEAD_COUNT // TP4_TP_DEGREE
TP8_HEADS = MODEL_HEAD_COUNT // TP8_TP_DEGREE
TP16_HEADS = MODEL_HEAD_COUNT // TP16_TP_DEGREE

# 序列及卷积形状
S4_SEQUENCE_LENGTH = 4
S8_SEQUENCE_LENGTH = 8
CONV_KERNEL = 4

# 共享 tile 与向量宽度
TILE = 128
VL = 64
BETA_TILE = 16
BATCH_TILE = 16

# 矩阵乘 K 分块
PROJECTION_KC = 256
PROJECTION_KS = 128
OPROJ_KC = 256
OPROJ_KS = 64

# TP16 N384 投影面板
QKV_PROJECTION_COUNT = 3
PROJECTION_PANELS_PER_N384_TASK = 3
QKV_PANEL_COUNT = QKV_PROJECTION_COUNT * TP16_HEADS // PROJECTION_PANELS_PER_N384_TASK


class ReplayPool(NamedTuple):
    """将 PA 存储展平，并保留独立的元素步长和逻辑 batch 映射。"""

    data: Tensor
    indices: Tensor
    stride0: int
    heads: int
    capacity: int


class _CheckpointPool(NamedTuple):
    data: Tensor
    indices: Tensor
    stride0: int


class _ConvPool(NamedTuple):
    data: Tensor
    stride0: int
    length: int
    width: int


@jit
def _sequence_bounds(cu, batch, sequence):
    start = batch * sequence
    end = start + sequence
    if sequence == 0:
        start = dtypes.int64(cu[batch])
        end = dtypes.int64(cu[batch + 1])
    return start, end


@jit
def replay_head(pool, batch, head):
    slot = dtypes.int64(pool.indices[batch])
    begin = slot * pool.stride0 + head * pool.capacity * TILE
    return pool.data[begin : begin + pool.capacity * TILE,].view(pool.capacity, TILE)


@jit
def replay_batches(pool, begin, end):
    return ReplayPool(
        pool.data, pool.indices[begin:end,], pool.stride0, pool.heads, pool.capacity
    )


@jit
def _checkpoint_head(pool, batch, head):
    slot = dtypes.int64(pool.indices[batch])
    begin = slot * pool.stride0 + head * TILE * TILE
    return pool.data[begin : begin + TILE * TILE,].view(TILE, TILE)


@jit
def _checkpoint_batches(pool, begin, end):
    """Slice logical batches while retaining the physical checkpoint pool."""
    return _CheckpointPool(pool.data, pool.indices[begin:end,], pool.stride0)


@jit
def _conv_slot(pool, slot):
    begin = slot * pool.stride0
    return pool.data[begin : begin + pool.length * pool.width,].view(
        pool.length, pool.width
    )


def _physical_span(tensor):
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
        if self.fa_width not in (32, 64, 128):
            raise ValueError("unsupported Fa partition width")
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


def _pack_conv_weights(conv1d_weight: torch.Tensor, num_heads: int) -> torch.Tensor:
    if tuple(conv1d_weight.shape) == (3, num_heads, CONV_KERNEL, TILE):
        return conv1d_weight
    if tuple(conv1d_weight.shape) == (3, CONV_KERNEL, TILE):
        return (
            conv1d_weight[:, None, :, :]
            .expand(3, num_heads, CONV_KERNEL, TILE)
            .contiguous()
        )
    if tuple(conv1d_weight.shape) == (CONV_KERNEL, 3 * num_heads * TILE):
        return (
            conv1d_weight.view(CONV_KERNEL, 3, num_heads, TILE)
            .permute(1, 2, 0, 3)
            .contiguous()
        )
    raise ValueError("conv1d_weight must be [3,N,4,D], [3,4,D], or [4,3*N*D]")


def _mega_workspace_views(workspace, row_count, widths):
    regions = torch.split(workspace, [row_count * width for width in widths])
    views = []
    for region, width in zip(regions, widths):
        views.append(region.view(row_count, width))
    return tuple(views)


@dataclasses.dataclass(frozen=True)
class Architecture:
    name: str = "dav-9201"
    directory: str = "arch92"
    aiv_per_aic: int = 1
    # Optimized schedules only. Other positive quotas use the generic kernel.
    mega_quotas: tuple[int, ...] = (8, 16, 24, 32, 64)


_TARGET = Architecture()


def architecture():
    return _TARGET


def available_aic(ref):
    info = cannbotdsl.get_platform_info(stream=torch.npu.current_stream(ref.device))
    if info.npu_arch != _TARGET.name:
        raise ValueError("Mega KDA arch92 requires a dav-9201 device")
    hardware = torch.npu.get_device_properties(ref.device)
    cube = min(int(hardware.cube_core_num), int(info.cube_core_num))
    vector = min(int(hardware.vector_core_num), int(info.vector_core_num))
    cores = min(cube, vector // _TARGET.aiv_per_aic)
    if cores < 1:
        raise ValueError("Mega KDA requires at least one AIC and its paired AIV cores")
    return cores


# 输入投影的行分组与 K 方向分块。
PROJECTION_ROW_GROUP = 8
INPUT_PROJECTION_K_PANEL = 512


class _TiledSchedule(NamedTuple):
    projection: str
    blocked_conv: bool
    fa_slot: object
    output_slot: object


# Two unused scalar workspace slots give each schedule its own Native ABI.
_TILED_SCHEDULES = {
    "sequence_block_conv": _TiledSchedule("linear", True, dtypes.int32, dtypes.int32),
    "sequence_group_conv": _TiledSchedule(
        "grouped", True, dtypes.int64, dtypes.float32
    ),
    "sequence_pair_conv": _TiledSchedule("paired", True, dtypes.int32, dtypes.float32),
}
_INPUT_PANEL_BLOCK_SCHEDULE = "sequence_block_conv"


# 卷积权重视图及 Native 状态池的物理跨度。
def conv_view(weight, heads):
    """Expose all supported Conv layouts without a framework copy kernel."""
    if weight.ndim == 2:
        return weight.view(4, 3, heads, D).permute(1, 2, 0, 3)
    if weight.ndim == 3:
        return weight[:, None, :, :].expand(3, heads, 4, D)
    return weight


def conv_strides(heads):
    return (
        (heads * D, D, 3 * heads * D, 1),
        (heads * 4 * D, 4 * D, D, 1),
        (4 * D, 0, D, 1),
    )


def physical_span(tensor):
    size = 1 + sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
    return tensor.as_strided((size,), (1,))


# 卷积搬运同步与 32 AIC 投影。
CONV_RAW_V_TO_MTE3_EVENT = 2
CORE_NUM = 32


def publish_vector_grid_to_cube(vector_flag: int, cube_flag: int, ack_flag: int):
    """复用 AIV 标志前先确认槽位接收完成，然后并行执行投影。"""
    vec_sync_block_arrive(PIPE.MTE3, vector_flag, mode=2)
    cube_sync_block_wait(PIPE.S, vector_flag, mode=2)
    cube_sync_block_arrive(PIPE.MTE3, ack_flag, mode=2)
    vec_sync_block_wait(PIPE.S, ack_flag, mode=2)
    cube_sync_block_arrive(PIPE.FIXPIPE, cube_flag, mode=0)
    cube_sync_block_wait(PIPE.S, cube_flag, mode=0)


def publish_batch_group_vector_grid_to_cube(vector_flag: int, cube_flag: int):
    """将按序完成的 AIV MTE3 写入发布给全部 AIC，无需反向广播。"""
    vec_sync_block_arrive(PIPE.MTE3, vector_flag, mode=2)
    cube_sync_block_wait(PIPE.S, vector_flag, mode=2)
    cube_sync_block_arrive(PIPE.FIXPIPE, cube_flag, mode=0)
    cube_sync_block_wait(PIPE.S, cube_flag, mode=0)
