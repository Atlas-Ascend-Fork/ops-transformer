# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""moonep_epoch：跨 rank flag 的轮次序号（防陈旧判据的唯一真源）。

所有 flag 槽比较都用 ``spin_u32_ge``（v ≥ epoch）：u32 单调比较天然
回绕安全，旧轮次的值不会满足判据，因此 flag 槽无需逐轮清零。

host 侧 ``next_barrier_epoch`` / ``_fold`` 分配本轮值并切换双槽；kernel
头由 block 0 把下一轮值预推进到配偶槽，其余 block 只读当前槽。折入
形态一次消耗 e 与 e+1，故步长为 2，保证相邻轮次区间非空。

承载的 flag 族：per-sender 到达槽、屏障 flag、prefetch 分片完成标志、
reduce 块完成会合槽。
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

# flag 写按 4B 单元素搬运：MTE 对 <32B 拷贝有 padding 约束，4B 是能直接落地的定值。
_EPOCH_FLAG_BYTES = 4
# 尾屏障折入形态每轮推进 2：单次调用消耗 e 与 e+1，若只推进 1 会让下一轮
# head 等于本轮 tail，提前放行陈旧行（区间律 head_n < tail_n < head_{n+1}）。
_FOLD_STEP = 2


def _gm_view(address, count, dtype):
    """Absolute address (u64 runtime value) -> GM Tensor (no allocation, no copy)."""
    return make_tensor(
        make_pointer(dtype, dtypes.int64(address), MemLoc.GM), make_layout((count,))
    )


def tensor_address(tensor):
    """Tensor -> u64 GM address (extract the signless IR then explicitly add unsigned semantics)."""
    return UInt64(
        cannbotir.extract_address(cannbotir.extract_pointer(unwrap_operand(tensor)))
    )


@jit
def spin_u32_ge(ctx, offset, epoch):
    """Spin-wait until the local workspace[offset] catches up with epoch (scalar bypass polling)."""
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
    """spin_u32_ge 的显式 workspace 基址形态（u8 ctx 视图配套）。"""
    view = _gm_view(dtypes.uint64(ws_addr) + dtypes.uint64(offset), 1, dtypes.uint32)
    v = dtypes.uint32(cbd.scalar.load_bypass(view.ptr(0)))
    while dtypes.int32(v - epoch) < 0:
        cbd.vec_busy_wait(view[0], v, cmp=cbd.CmpOp.EQ)
        v = dtypes.uint32(cbd.scalar.load_bypass(view.ptr(0)))
    return v


@jit
def epoch_slot_advance_addr(ws_addr, gm_epoch, step=1):
    """epoch 双槽预推进：读本调值，写 ``+step`` 到配偶槽。"""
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
    """epoch_slot_advance_addr 的 ctx 形态薄转发（StructRef 字段取基址）。"""
    epoch_slot_advance_addr(dtypes.uint64(ctx.localWsAddr), gm_epoch, 1)


@jit
def epoch_slot_advance_fold(ws_addr, gm_epoch):
    """epoch_slot_advance_addr 的尾屏障折入形态薄转发（推进 ``_FOLD_STEP``）。"""
    epoch_slot_advance_addr(ws_addr, gm_epoch, _FOLD_STEP)


def init_epoch_state(context):
    """构造期 epoch 状态初始化：双槽 bootstrap + host 视图/parity。"""
    context.workspace[EPOCH_OFF : EPOCH_OFF + 8].view(torch.int64).fill_(1)
    context.epoch_views = (
        context.workspace[EPOCH_OFF : EPOCH_OFF + 4].view(torch.int32),
        context.workspace[EPOCH_OFF + 8 : EPOCH_OFF + 12].view(torch.int32),
    )
    context.epoch_parity = 0


_BAR_EPOCH_MAX = (1 << 31) - 1  # per-context epoch 上限（int32 正值域）


def _next_barrier_epoch(context, step):
    """取本调 epoch 视图（1 元素 int32）并轮转槽位（统一步长实现）。"""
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
    """取本调 epoch 视图（计数 +1）——薄公开名（形态文档入口）。"""
    return _next_barrier_epoch(context, 1)


def next_barrier_epoch_fold(context):
    """尾屏障折入形态的本轮 epoch 视图（计数跨轮推进 ``_FOLD_STEP``）。"""
    return _next_barrier_epoch(context, _FOLD_STEP)
