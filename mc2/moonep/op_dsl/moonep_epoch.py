# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""moonep_epoch: epoch 轮次序号机制（全部跨 rank flag 族的防陈旧判据单一真源）。

epoch 是**轮次新鲜度序号**：MoonEP 全部跨 rank 同步原语的防陈旧判据。
本模块持有机制本体——设备原语（双槽预推进）、判据族（防陈旧自旋）、
host 记账（取号/初始化）；布局常量（``EPOCH_OFF`` 等）真源在
moonep_layout，本模块从 layout import；消费协议（到达槽/分片 flag/
块完成会合槽的读写）留各算子文件；屏障 kernel 三形态（flag 推送协议
实现）留 moonep_context。

协议语义
========

- **消费判据**：所有 flag 槽比较用 ``spin_u32_ge`` 族（load_bypass 读 +
  while 轮询 ``v ≥ epoch``）。u32 无符号单调比较使**回绕安全**、
  **陈旧轮值天然不满足判据**——免逐轮清零（zero-init flag 槽无需复位）。
- **承载的 flag 族**（值全部取自同一条 epoch 流的快照）：per-sender 到达
  槽（NOTIFY 区）、``BAR_FLAGS_OFF`` 自旋屏障 flag（头/尾屏障共用）、
  prefetch 行分片完成标志、reduce 块完成会合槽（epoch+1 单调值）。
- **推进与放行原理**：写侧 flag 值 = 本轮 epoch（u32）；读侧等到
  ≥ 本轮 epoch 才放行——跨 rank 保序由 kernel 自身自旋协议保证（返回
  即全组本轮此前流上工作完成，强于 host 侧集合通信 + 无 host 往返）。

计数与取号
==========

单字段 ``context.barrier_epoch`` + ``epoch_parity``。取号函数：
``next_barrier_epoch``（+1：prefetch / reduce 非折入回退 / ``sym_barrier``
内部缺省）与 ``next_barrier_epoch_fold``（+2：reduce 折入形态——一次
调用消耗头屏障值 e 与尾屏障值 e+1，头/尾 flag 共用 ``BAR_FLAGS_OFF``
槽区，须满足 head_n < tail_n < head_{n+1} 非空区间，每轮推进 1 会使
head_{n+1} = tail_n 而提前放行陈旧行）。计数归属 **context（通信组）**：
多个通信组互不消费彼此次数（全局计数会被先建组的消费量污染）。

双槽乒乓与预推进
================

epoch 双槽位于 ``EPOCH_OFF`` / ``EPOCH_OFF+8``（int64 间距，地址差恒
8）。本调全部 block 只读**本槽**（整个 kernel 期间无人写本槽——分波
调度下晚波 block 同样读到本调值）；block 0 在 kernel 头把下一调值
（+1 / +2）预推进到**配偶槽**，同流 kernel 边界流序保证下一调读到该
值；同调多 launch（plan 分段态）各自 block 0 写同值——幂等。host 每调
零设备写零分配（纯 Python 翻 parity 返回预置视图）。

预推进值落配偶槽走**双通道**（同值双写，各读族对到生产先例通道）：
bypass 直写覆盖 LSU 直接下标 / load_bypass 读族（SQ head 回写同款）；
MTE3 数据通道（UB 单 u32 ``mem_copy``）覆盖 MTE2 快照与 URMA WQE SGE
源读族——引擎间视图分叉防御。配偶地址由传入视图地址对槽基派生
（只用 ``+ - * //``）。

dtype 三层
==========

Host API 视图 ``(1,)`` int32（与消费 program 的 epoch TensorSpec 逐字
节一致——kernel 零改动）；kernel 载流 uint32（MTE 载波对 <32B 单元素
拷贝有 padding 约束；u32 单调比较回绕安全）；GM 槽 int64 间距（8B，
低 4B 承载——bootstrap 一笔 int64 fill 覆盖）。上限守卫
``_BAR_EPOCH_MAX``（int32 正值域）——触顶显式报「请重建 MoonEP 上下
文」。epoch 从 1 起（槽区随 workspace 清零，epoch 0 在零初值 flag 槽
下会假通过 ≥ 判据）。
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

# u32 epoch flag 笔宽（urma_fill_write 的 nbytes 实参口径——MTE 载波
# 对 <32B 单元素拷贝的 padding 约束下与 flag 笔同形态）
_EPOCH_FLAG_BYTES = 4
# 尾屏障折入形态的预推进/计数步长：折入 kernel 单次调用消耗头屏障值 e
# 与尾屏障值 e+1（区间律 head_n < tail_n < head_{n+1}——见模块 docstring）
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


# ---------------------------------------------------------------------------
# 判据族（@jit；防陈旧判据即 epoch 语义的消费端原语）
# ---------------------------------------------------------------------------
@jit
def spin_u32_ge(ctx, offset, epoch):
    """Spin-wait until the local workspace[offset] catches up with epoch (scalar bypass polling).

    offset is a workspace-relative offset (arrival slot/flags slot, a runtime
    value); epoch is a runtime uint32 scalar. load_bypass (DCache bypass) read +
    while polling; vec_busy_wait is a spin frequency-throttling instruction (to
    avoid a pure busy loop using 100% of the core), not a functional duplicate
    -- removing it may let the compiler eliminate the polling side effect.
    A signed difference is used to judge arrival, which still holds when epoch
    wraps across 2^32.
    """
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


# ---------------------------------------------------------------------------
# 设备原语：epoch 双槽预推进（固定角色块调用）
# ---------------------------------------------------------------------------
@jit
def epoch_slot_advance_addr(ws_addr, gm_epoch, step=1):
    """epoch 双槽预推进：读本调值，写 ``+step`` 到配偶槽。

    双槽位于 ``EPOCH_OFF`` / ``EPOCH_OFF+8``（int64，地址差恒 8；载流走
    低 32 位 u32）：本调全部 block 只读本槽（整个 kernel 期间无人写本槽
    ——读写分离，分波调度下晚波 block 同样读到本调值）；本函数由 block 0
    在 kernel 头调用一次，把下一调值（本调值 + step）预推进到配偶槽，
    同流 kernel 边界流序保证下一调读到该值。同调多 launch（plan 分段
    态）各自 block 0 写同值——幂等。

    ``step`` 为编译期常量（Python int，trace 期特化——编译产物按 step
    值各特化一份 IR）：``step=1`` 为通用形态；``step=2``（``_FOLD_STEP``）
    为尾屏障折入形态——折入 kernel 单次调用消耗头屏障值 e 与尾屏障值
    e+1（头/尾 flag 共用 ``BAR_FLAGS_OFF`` 槽区，跨轮间隙载荷要求
    head_n < tail_n < head_{n+1}——每轮推进 2）。

    推进值落配偶槽走**双通道**（同值双写，各读族对到生产先例通道）：
    bypass 直写覆盖 LSU 直接下标 / load_bypass 读族（SQ head 回写同款）；
    MTE3 数据通道（UB 单 u32 元素 ``mem_copy`` 落地）覆盖 MTE2 快照与
    URMA WQE SGE 源读族——引擎间视图分叉防御。配偶地址由传入视图地址
    对槽基派生（只用 + - * //）。
    """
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
    """epoch_slot_advance_addr 的尾屏障折入形态薄转发（推进 ``_FOLD_STEP``）。

    折入 kernel 单次调用消耗头屏障值 e 与尾屏障值 e+1——下一调值
    e+2 由本函数预推进到配偶槽；读写通道与通用形态同款（同一实现，
    仅步长特化）。
    """
    epoch_slot_advance_addr(ws_addr, gm_epoch, _FOLD_STEP)


# ---------------------------------------------------------------------------
# Host 记账：构造期初始化 + 取号（纯 Python，零设备写零分配）
# ---------------------------------------------------------------------------
def init_epoch_state(context):
    """构造期 epoch 状态初始化：双槽 bootstrap + host 视图/parity。

    cell 0 置 1（槽区随 workspace 清零——epoch 0 在零初值 flag 槽下会
    假通过 ≥ 判据；一笔 int64 fill 同时覆盖双槽低 32 位），置于建连
    barrier 之前——barrier 完成即证明落地。视图为双槽各自的 (1,) int32
    （与消费 program 的 epoch TensorSpec 逐字节一致——kernel 零改动）；
    parity 从 0 起步（首调读 cell 0）。
    """
    context.workspace[EPOCH_OFF : EPOCH_OFF + 8].view(torch.int64).fill_(1)
    context.epoch_views = (
        context.workspace[EPOCH_OFF : EPOCH_OFF + 4].view(torch.int32),
        context.workspace[EPOCH_OFF + 8 : EPOCH_OFF + 12].view(torch.int32),
    )
    context.epoch_parity = 0


_BAR_EPOCH_MAX = (1 << 31) - 1  # per-context epoch upper bound (int32 positive range)


def _next_barrier_epoch(context, step):
    """取本调 epoch 视图（1 元素 int32）并轮转槽位（统一步长实现）。

    epoch 计数归属 context（per-context）：多个通信组互不消费彼此的
    次数——新组首轮各 rank 一致从 1 起。载体为 workspace 固定双槽的
    (1,) int32 低 32 位视图：本调全部消费 kernel 读当前槽（值 = 本调
    epoch，由上一调 kernel 的 block 0 预推进写入配偶槽）；本函数翻
    parity 供下一调。值序列按步长推进（step=1 为 1, 2, 3, …；step=2
    为 1, 3, 5, … 与折入形态的 e/e+1 双消耗逐位一致）；同调多 launch
    （plan 分段态）传同一视图——各 launch 的 block 0 写同值幂等。
    host 每调零设备写零分配（int 镜像仅作上限守卫）。同 context 并发
    调用出契约（握手序要求严格按发起序——parity 轮转依赖该序，跨流
    由 ``sync_transport_stream`` 护栏封口）。
    """
    epoch = context.barrier_epoch + 1
    if epoch + (step - 1) > _BAR_EPOCH_MAX:
        raise RuntimeError(
            "barrier epoch has reached the int32 limit, please rebuild the MoonEP context"
        )
    context.barrier_epoch = epoch + (step - 1)
    parity = context.epoch_parity
    context.epoch_parity = 1 - parity
    return context.epoch_views[parity]


def next_barrier_epoch(context):
    """取本调 epoch 视图（计数 +1）——薄公开名（形态文档入口）。

    消费者：prefetch / reduce 非折入回退 / ``sym_barrier`` 内部缺省。
    """
    return _next_barrier_epoch(context, 1)


def next_barrier_epoch_fold(context):
    """尾屏障折入形态的本轮 epoch 视图（计数跨轮推进 ``_FOLD_STEP``）。

    返回当前槽的 (1,) int32 视图（值 e = 计数+1）；计数推进 2——下一
    轮头屏障值 e+2 与本轮尾屏障值 e+1 恒异（区间律论证见
    ``_next_barrier_epoch`` 与 ``epoch_slot_advance_addr`` 的 step=2 段落）。
    值 e+1 由 kernel 内部计算（epoch+1），不经设备填充。
    """
    return _next_barrier_epoch(context, _FOLD_STEP)
