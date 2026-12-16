# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""跨 rank flag 的 epoch 序号与双槽管理。

所有 flag 均通过 ``spin_u32_ge`` 按 v >= epoch 等待；
基于 int32 差值的比较支持 u32 回绕，旧 epoch 不会放行，
因此 flag 槽无需逐轮清零。

host 侧 ``next_barrier_epoch`` / ``next_barrier_epoch_fold``
分配本轮 epoch 并切换当前槽；kernel 中仅 block 0 预推进配偶槽，
其余 block 只读当前槽。
折入形态每轮消费 e 和 e+1，步长为 2，保证相邻轮次区间非空。

用于 per-sender 到达槽、屏障、prefetch 分片及 reduce 块完成标志。
"""

from __future__ import annotations

import cannbotdsl as cbd
import torch
from cannbotdsl import dtypes
from cannbotdsl._mlir.dialects import cannbotir
from cannbotdsl.buffer import Buffer
from cannbotdsl.core.ir_transport import unwrap_operand
from cannbotdsl.lang.jit import jit
from cannbotdsl.tensor import MemLoc, make_layout, make_pointer, make_tensor, tile_slice
from cannbotdsl.types._numeric import UInt64
from moonep_layout import EPOCH_OFF
from _moonep_errors import _moonep_error

# flag 按单个 4B 元素搬运，避免 MTE 对小于 32B 拷贝的 padding 约束。
_EPOCH_FLAG_BYTES = 4
# 尾屏障折入形态每轮消费 e 和 e+1；步长 2 维持
# head_n < tail_n < head_{n+1}，避免陈旧 flag 提前放行。
_FOLD_STEP = 2


def _gm_view(address, count, dtype):
    """将 u64 绝对地址映射为 GM Tensor，不分配或拷贝内存。"""
    return make_tensor(
        make_pointer(dtype, dtypes.int64(address), MemLoc.GM), make_layout((count,))
    )


def tensor_address(tensor):
    """提取 Tensor 的 GM 地址，并显式转换为 u64。"""
    return UInt64(
        cannbotir.extract_address(cannbotir.extract_pointer(unwrap_operand(tensor)))
    )


@jit
def spin_u32_ge(ctx, offset, epoch):
    """自旋等待，直至本 rank workspace[offset] 的 u32 值到达 epoch。"""
    view = _gm_view(
        dtypes.uint64(ctx.localWsAddr) + dtypes.uint64(offset), 1, dtypes.uint32
    )
    v = dtypes.uint32(cbd.scalar.load_bypass(view.ptr(0)))
    while dtypes.int32(v - epoch) < 0:
        cbd.vec_busy_wait(view[0], v, cmp=cbd.CmpOp.EQ)
        v = dtypes.uint32(cbd.scalar.load_bypass(view.ptr(0)))
    return v


@jit
def spin_u32_ge_ws(ws_addr, offset, epoch):
    """使用显式 workspace 基址等待指定 epoch。"""
    view = _gm_view(dtypes.uint64(ws_addr) + dtypes.uint64(offset), 1, dtypes.uint32)
    v = dtypes.uint32(cbd.scalar.load_bypass(view.ptr(0)))
    while dtypes.int32(v - epoch) < 0:
        cbd.vec_busy_wait(view[0], v, cmp=cbd.CmpOp.EQ)
        v = dtypes.uint32(cbd.scalar.load_bypass(view.ptr(0)))
    return v


@jit
def epoch_slot_advance_addr(ws_addr, gm_epoch, step=1):
    """读取当前槽，并将 epoch + step 预推进到配偶槽。"""
    epoch_addr = tensor_address(gm_epoch)
    base = dtypes.uint64(ws_addr) + dtypes.uint64(EPOCH_OFF)
    slot = (epoch_addr - base) // dtypes.uint64(8)
    target = base + dtypes.uint64(8) - slot * dtypes.uint64(8)
    ub_cur = Buffer(MemLoc.UB, dtypes.uint32, make_layout((1,)))
    cbd.mem_copy(ub_cur, _gm_view(epoch_addr, 1, dtypes.uint32))
    cbd.vec_pipe_barrier(cbd.PIPE.ALL)
    v_next = dtypes.uint32(ub_cur[dtypes.int64(0)]) + dtypes.uint32(step)
    cbd.scalar.vec_store_bypass(
        _gm_view(target, 1, dtypes.uint32).ptr(0),
        v_next,
    )
    ub_next = Buffer(MemLoc.UB, dtypes.uint32, make_layout((1,)))
    ub_next[dtypes.int64(0)] = v_next
    cbd.vec_pipe_barrier(cbd.PIPE.ALL)
    cbd.mem_copy(_gm_view(target, 1, dtypes.uint32), tile_slice(ub_next, (1,), (0,)))


@jit
def epoch_slot_advance(ctx, gm_epoch):
    """使用 ctx.localWsAddr 预推进 epoch 配偶槽。"""
    epoch_slot_advance_addr(dtypes.uint64(ctx.localWsAddr), gm_epoch, 1)


@jit
def epoch_slot_advance_fold(ws_addr, gm_epoch):
    """按 _FOLD_STEP 预推进尾屏障折入形态的 epoch 配偶槽。"""
    epoch_slot_advance_addr(ws_addr, gm_epoch, _FOLD_STEP)


def init_epoch_state(context):
    """在上下文构造期初始化 epoch 双槽、host 视图和槽位奇偶状态。"""
    context.workspace[EPOCH_OFF : EPOCH_OFF + 8].view(torch.int64).fill_(1)
    context.epoch_views = (
        context.workspace[EPOCH_OFF : EPOCH_OFF + 4].view(torch.int32),
        context.workspace[EPOCH_OFF + 8 : EPOCH_OFF + 12].view(torch.int32),
    )
    context.epoch_parity = 0


_BAR_EPOCH_MAX = (1 << 31) - 1  # 每个 context 的 epoch 限制在 int32 正值域


def _next_barrier_epoch(context, step):
    """分配本轮 epoch 视图，并按 step 更新计数与当前槽。"""
    epoch = context.barrier_epoch + 1
    if epoch + (step - 1) > _BAR_EPOCH_MAX:
        raise RuntimeError(
            _moonep_error(
                "barrier epoch has reached the int32 limit, please rebuild the MoonEP context",
                "Recreate the MoonEP context/Buffer (the epoch counter restarts) and re-run the workload",
            ),
        )
    context.barrier_epoch = epoch + (step - 1)
    parity = context.epoch_parity
    context.epoch_parity = 1 - parity
    return context.epoch_views[parity]


def next_barrier_epoch(context):
    """分配步长为 1 的本轮 epoch 视图。"""
    return _next_barrier_epoch(context, 1)


def next_barrier_epoch_fold(context):
    """分配尾屏障折入形态的本轮 epoch 视图，步长为 _FOLD_STEP。"""
    return _next_barrier_epoch(context, _FOLD_STEP)
