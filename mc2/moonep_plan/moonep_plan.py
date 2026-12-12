# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""moonep_plan：MoonEP 均衡规划算子。

输入本 rank 的 tokens_per_expert[E] 与 topk[S,K]，输出 MoonepPlan 五件套：

    dst_n[N] / src_n[N]         零占位（vtopk-only 快路径不计算）
    cu_seqlens[2*epn]           本 rank 接收区各槽位累计行数
    experts_to_copy[R, epn]     各 rank 的副本清单（-1 填充，单源）
    vtopk[S,K]                  虚拟专家 ID（扩展空间 2E）

约束：E <= 1024、R <= MAX_R（128）、E % R == 0；各 rank 的 N=S*K
相同，且全局 token 数 R*N 不得超过 int32 上限。

通信形态：``CLOS_ONLY`` 走共享单连接批路径；``FULLMESH_ONLY`` 走逐 peer
连接路径（`_exchange_put_pair`），用于无共享全覆盖层的机型。

plan 严格使用单个 launch，内部顺序为 Exchange → Planner+Count → RouteBuild →
Assign，并以两次跨块会合发布中间结果。
"""

import threading
import weakref
from typing import NamedTuple

import cannbotdsl
import torch
from cannbotdsl import TensorSpec, dtypes
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import simt
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import (
    full_mask,
    vadd,
    varange,
    vbitwise_or,
    vdups,
    veqs,
    vgather,
    vmaxs,
    vmins,
    vhistogram_frequency,
    vload,
    vload_deinterleave,
    vlts,
    vreinterpret,
    vsqueeze_and_storeunalign,
    vsqueeze_and_storeunalign_finalize,
    vsqueeze_and_storeunalign_init,
    vstore,
    vstorealign_squeeze_status,
    vunpack,
)
from cannbotdsl.ops.sync import BlockSync, PIPE, vec_pipe_barrier
from cannbotdsl.tensor import MemLoc, make_layout, make_pointer, make_tensor, tile_slice
from cannbotdsl.types.datastruct import StructRef
from moonep_context import (
    DEM_ALL_OFF,
    HEAP_BASE,
    MAX_E,
    MAX_R,
    arm_pending_overflow_probe,
    check_pending_overflow,
    next_barrier_epoch,
    record_transport_event,
    resident_blocks,
    sync_transport_stream,
)
from moonep_layout import NOTIFY_STRIDE, _URMA_PACK_WORDS
from moonep_epoch import _gm_view, epoch_slot_advance, spin_u32_ge
from _moonep_errors import _moonep_error
from moonep_comm import (
    MoonepCommCtx,
    URMA_FLAG_FINAL,
    URMA_FLAG_INNER,
    check_urma_block_limit,
    make_urma_pack_table,
    make_wqe_rb,
    tensor_address,
    urma_ctx_open,
    urma_drain_cover,
    urma_fill_write,
    urma_flush,
    urma_mesh_open,
    launch_urma_pack_tables,
    load_urma_pack_table_ub,
    urma_submit,
)

try:
    from cannbotdsl.ops.reg import vstore_unalign_begin
except ImportError:
    vstore_unalign_begin = None


_HAS_LEGACY_SQUEEZE_STORE = vstore_unalign_begin is not None

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
_MAX_PLAN_BLOCKS = 64  # 单次启动 block 上限，实际取 min(AIV 核数, cap)
# 编译期烘焙的块数上限（_get_plan_program 锁内按实际机型核数覆写）
_PLAN_BLOCK_LIMIT = _MAX_PLAN_BLOCKS
# 编译期烘焙的通信模型（_get_plan_program 锁内覆写；CLOS_ONLY = 批路径形态位）
_TRANSPORT = "CLOS_ONLY"
URMA_TRANSPORTS = (
    "CLOS_ONLY",
    "FULLMESH_ONLY",
    "CLOS_FULLMESH_DUALPLANE",
)
_CHUNK_MIN = 128  # chunk 下限（token/块），再小则每块 O(E) 重建占比过高
_VF_SAFE_CHUNK = 2048
_PLAN_UB_BUDGET = 256 * 1024  # 单 launch 全部 UB 声明的保守容量上限

# 向量粒度（2048-bit 向量）
_I32_LANES = 64  # int32 SIMD lanes（Count/RouteBuild/Assign 共用）
_HISTOGRAM_U8_LANES = 256  # uint8 lanes（Count 向量路径步长）
_HISTOGRAM_BINS_PER_VL = 128  # uint16 直方图 bins/向量
_HISTOGRAM_MAX_CHUNK = 1 << 16
_HISTOGRAM_SENTINEL = -(1 << 24)  # b3=0xFF 的 int32 表示
_WARP_SIZE = 32
_PLAN_INIT_THREADS = _WARP_SIZE
_PFX_THREADS = _WARP_SIZE  # RouteBuild 每 block 的固定 SIMT 线程数
_ASSIGN_INIT_THREADS = _WARP_SIZE  # Assign 热路由前导的固定 SIMT 线程数
_PLAN_STAGE_SYNC_FLAG = 0
_PLAN_ASSIGN_SYNC_FLAG = 1

# 贪心的极值哨兵
_GREEDY_NEG_INF = -(1 << 30)
_GREEDY_POS_INF = 1 << 30

# 段序 order：0=非服务 rank，1=home，>=2=副本（按创建顺序）
_ORDER_UNSERVED = 0
_ORDER_HOME = 1
_ORDER_FIRST_REPLICA = 2
_VID_HOT = -1  # 基础 vid 表中的热专家哨兵；实际热专家由 hot_ids 枚举

_INT32_BYTES = 4  # int32 字节宽（计数换算与字节偏移共用）
_SLOTS_PER_RANK = 2  # 每 rank 两组槽位：本地专家 + 预取副本
_WS_ALIGN = 16  # workspace 每段按 16 元素（64B）对齐
_PLAN_WS_SLOTS = 8  # per-plan workspace 槽位上限（覆盖多层交错）


# ---------------------------------------------------------------------------
# 纯整数原语
# ---------------------------------------------------------------------------
def ceil_div(x, y):
    """向上取整除法。"""
    return (x + y - 1) // y


def align_up(x, alignment):
    """向上对齐到 alignment 的整数倍。"""
    return ceil_div(x, alignment) * alignment


def ceil_pow2(x):
    """不小于 x 的最小 2 的幂。"""
    return 1 << max(x - 1, 0).bit_length()


# 到达槽内 64 位 notify 的字节偏移：避开 +0 的 plan flag 与 +4 的 mesh flag
_NOTIFY_WORD_OFF = 8


@jit
def _submit_pair(jq, wqe, head, pad):
    """提交暂存区里的双 BB WQE。

    双 BB WQE 必须在 SQ 里连续：环尾只剩一个 BB 时（pad=1）先在末槽补一笔
    INNER NOP，WQE 再从环首连续写入两个 BB。
    """
    sq_base, sq_depth, bb_bytes, _head_t, _jetty = jq
    first = head % sq_depth
    slot = sq_base + first * bb_bytes
    if pad > dtypes.uint64(0):
        nop = Buffer(MemLoc.UB, dtypes.uint64, make_layout((8,)))
        owner = dtypes.uint64(1) - ((head // sq_depth) & dtypes.uint64(1))
        for word in range_constexpr(8):
            nop[word] = dtypes.uint64(0)
        nop[0] = dtypes.uint64(
            (URMA_FLAG_INNER << 16) | (0x11 << 40)
        ) + owner * dtypes.uint64(1 << 31)
        cannbotdsl.mem_copy(
            _gm_view(slot, 8, dtypes.uint64),
            tile_slice(nop, (8,), (0,)),
            options=cannbotdsl.copy_options(l2_cache_ctl=4),
        )
        slot = sq_base
    cannbotdsl.mem_copy(
        _gm_view(slot, 16, dtypes.uint64),
        tile_slice(wqe, (16,), (0,)),
        options=cannbotdsl.copy_options(l2_cache_ctl=4),
    )


@jit
def _fill_write_notify(
    wqe,
    pack_table,
    peer,
    remote_off,
    notify_off,
    notify_value,
    src_addr,
    nbytes,
    head,
    jq,
):
    """构造双 BB WriteWithNotify：payload 落地后向对端写入 64 位 notify。"""
    _sq_base, sq_depth, _bb_bytes, _head_t, _jetty = jq
    row = dtypes.int64(peer)
    owner = dtypes.uint64(1) - ((head // sq_depth) & dtypes.uint64(1))
    for word in range_constexpr(16):
        wqe[word] = dtypes.uint64(0)
    wqe[0] = dtypes.uint64(
        (URMA_FLAG_FINAL << 16) | (3 << 28) | (5 << 40)
    ) + owner * dtypes.uint64(1 << 31)
    wqe[1] = pack_table[row, 0]
    wqe[2] = pack_table[row, 1]
    wqe[3] = pack_table[row, 2]
    wqe[4] = pack_table[row, 3]
    wqe[5] = pack_table[row, 4] + dtypes.uint64(remote_off)
    notify_token = (
        (pack_table[row, 0] >> dtypes.uint64(32)) & dtypes.uint64(0xFFFFF)
    ) | ((pack_table[row, 3] & dtypes.uint64(0xFFFFFFFF)) << dtypes.uint64(32))
    wqe[6] = notify_token
    wqe[7] = pack_table[row, 4] + dtypes.uint64(notify_off)
    wqe[8] = dtypes.uint64(notify_value)
    wqe[10] = dtypes.uint64(nbytes)
    wqe[11] = dtypes.uint64(src_addr)
    return head + dtypes.uint64(2)


# ---------------------------------------------------------------------------
# 运行期状态
# ---------------------------------------------------------------------------
_RANK_SIZE = 1  # 组内 R（编译锁内写入，参与编译缓存键）
_TAIL_ROWS = 0  # 末块的有效行数（编译锁内写入）


# ---------------------------------------------------------------------------
# plan 单 launch：跨卡交换、规划、路由构建与 token 落位
# ---------------------------------------------------------------------------
@kernel
class _PlanKernel:
    """严格单 launch：Exchange → Planner+Count → RouteBuild → Assign。

    两次跨块 BlockSync 负责中间结果发布。
    """

    def __init__(
        self,
        rank_size,
        num_experts,
        num_rows,
        num_chunks,
        token_blocks,
        tail,
        transport,
    ):
        """绑定编译期形状参数（transport 为通信模型形态位，进编译键）。"""
        self._rank_size = int(rank_size)
        self._num_experts = int(num_experts)
        self._epn = self._num_experts // self._rank_size
        self._chunk = int(num_rows) // int(num_chunks)
        self._tail = int(tail)
        self._num_chunks = int(num_chunks)
        self._token_blocks = int(token_blocks)
        # 通信模型为编译期常量，参与编译键。
        normalized_transport = str(transport).strip().upper()
        self._urma = normalized_transport in URMA_TRANSPORTS
        self._urma_pair = normalized_transport == "FULLMESH_ONLY"

    def __call__(
        self,
        gm_tpe,
        gm_flag,
        gm_ws,
        gm_topk,
        gm_io,
        ctx: StructRef[MoonepCommCtx],
    ):
        """kernel 执行体，阶段间以两次 BlockSync 发布中间结果。"""
        rank_size, num_experts = self._rank_size, self._num_experts
        epn = self._epn
        views = _bind_plan_views(gm_ws, rank_size, num_experts, self._num_chunks)
        # 三份输出共用一块 io：cu [2epn] | copy_list [R,epn] | vtopk [补齐后的 N]
        cu_elems = _SLOTS_PER_RANK * epn
        etc_end = cu_elems + rank_size * epn
        gm_cu = gm_io[0:cu_elems,]
        gm_copy_list = gm_io[cu_elems:etc_end,].view(rank_size, epn)
        vtopk_end = etc_end + self._chunk * self._num_chunks
        gm_vtopk = gm_io[etc_end:vtopk_end,]
        block_id = get_block_idx()
        # epoch 双槽：block 0 预推进下一轮的 epoch，本轮所有 block 只读当前槽。
        if block_id == dtypes.int64(0):
            epoch_slot_advance(ctx, gm_flag)
        ub_demand = Buffer(
            MemLoc.UB, dtypes.int32, make_layout((rank_size, num_experts))
        )

        ub_sq_state = Buffer(MemLoc.UB, dtypes.uint64, make_layout((4,)))
        # 单 rank 无对端，不保证已建连，跳过发送路径。
        if const_expr(rank_size > 1):
            if block_id < dtypes.int64(rank_size):
                self._exchange_put_peer(ctx, gm_tpe, gm_flag, block_id, ub_sq_state)
        if const_expr(self._token_blocks == 1):
            if block_id == dtypes.int64(0):
                self._count(dtypes.int64(0), 1, gm_topk, views.counts)
        if block_id == (dtypes.int64(0)):
            self._exchange(ctx, gm_tpe, gm_flag, views.dem, ub_demand)
            if const_expr(self._urma and not self._urma_pair and rank_size > 1):
                self._exchange_put_finish(ctx, ub_sq_state)
        if const_expr(self._token_blocks > 1):
            if block_id > dtypes.int64(0) and block_id < dtypes.int64(
                self._token_blocks
            ):
                self._count(
                    block_id - dtypes.int64(1),
                    self._token_blocks - 1,
                    gm_topk,
                    views.counts,
                )

        if block_id == (dtypes.int64(0)):
            self._greedy_all(ctx, ub_demand, views, gm_cu, gm_copy_list)

        # 第一次发布：RouteBuild 同时消费 Count 与 Planner 的输出。
        vec_pipe_barrier(PIPE.ALL)
        sync = BlockSync("all_vec_to_vec", flag_id=_PLAN_STAGE_SYNC_FLAG)
        sync.arrive(PIPE.V)
        sync.wait(PIPE.V)
        vec_pipe_barrier(PIPE.ALL)

        # RouteBuild 消费 Planner 的 rem/order/rep_slot 与 Count 直方图，
        # 生成 ord_rank/ord_end 及 chunk 路由。
        self._pfx(ctx, block_id, views)
        ub_vid = Buffer(MemLoc.UB, dtypes.int32, make_layout((num_experts,)))
        ub_hot = Buffer(MemLoc.UB, dtypes.int32, make_layout((num_experts,)))
        ub_hot_count = Buffer(MemLoc.UB, dtypes.int32, make_layout((1,)))
        if block_id < dtypes.int64(self._token_blocks):
            self._assign_prefetch(views, ub_vid, ub_hot, ub_hot_count)

        # 第二次发布：RouteBuild → Assign。
        vec_pipe_barrier(PIPE.ALL)
        sync = BlockSync("all_vec_to_vec", flag_id=_PLAN_ASSIGN_SYNC_FLAG)
        sync.arrive(PIPE.V)
        sync.wait(PIPE.V)
        vec_pipe_barrier(PIPE.ALL)

        # token 落位
        if block_id < dtypes.int64(self._token_blocks):
            self._assign(
                block_id, gm_topk, gm_vtopk, views, ub_vid, ub_hot, ub_hot_count
            )

    # ---- 逻辑段：Exchange（多 block 发送，block 0 接收汇总） ----
    @jit
    def _exchange(self, ctx, gm_tpe, gm_flag, gm_dem, ub_demand):
        """块 0：本地 tpe 行落位 + 自旋收齐全部 peer，汇总为 dem 矩阵。"""
        world_size, num_experts = self._rank_size, self._num_experts
        my_rank_u64 = dtypes.uint64(ctx.rankId)  # 运行时取，rank 不进编译键
        my_rank = dtypes.int32(ctx.rankId)
        epoch = dtypes.uint32(gm_flag[dtypes.int64(0)])

        ws_base = dtypes.uint64(ctx.localWsAddr)
        # 本端 dem_all 视图（[MAX_R, MAX_E] int32，本地读路径）
        dem_all = make_tensor(
            make_pointer(
                dtypes.int32,
                dtypes.int64(ws_base + dtypes.uint64(HEAP_BASE + DEM_ALL_OFF)),
                MemLoc.GM,
            ),
            make_layout((MAX_R, MAX_E)),
        )

        ub_tpe = Buffer(MemLoc.UB, dtypes.int32, make_layout((1, num_experts)))
        mem_copy(ub_tpe, gm_tpe.view(1, num_experts))
        mem_copy(tile_slice(dem_all, (1, num_experts), (my_rank, 0)), ub_tpe)
        # 本地行写（MTE 写管）落地后才能进入标量自旋：自旋只观测对端旗标，
        # 不等待写管完成，后续 dem 全矩阵读可能越过未落地的本地行写，使
        # Greedy 读到本 rank 行的陈旧零值。全管栅栏保证写读跨管序。
        vec_pipe_barrier(PIPE.ALL)
        # 收齐：全部对端到达槽 ≥ epoch（notify 到达即该 peer 的 tpe 行已全局可见）
        for p in range_constexpr(world_size):
            if dtypes.uint64(p) != my_rank_u64:
                if const_expr(self._urma_pair):
                    notify_off = dtypes.uint64(0)
                else:
                    notify_off = dtypes.uint64(_NOTIFY_WORD_OFF)
                spin_u32_ge(
                    ctx,
                    dtypes.uint64(p) * dtypes.uint64(NOTIFY_STRIDE) + notify_off,
                    epoch,
                )
        mem_copy(ub_demand, tile_slice(dem_all, (world_size, num_experts), (0, 0)))
        mem_copy(gm_dem, ub_demand)

    @jit
    def _exchange_put_peer(self, ctx, gm_tpe, gm_flag, block_id, ub_sq_state):
        """按块跨步发射 tpe 行与到达通知，覆盖全部 peer（块数小于 R 亦可）。"""
        world_size, num_experts = self._rank_size, self._num_experts
        if const_expr(self._urma and not self._urma_pair):
            self._exchange_put_batch(ctx, gm_tpe, gm_flag, block_id, ub_sq_state)
        else:
            self._exchange_put_pair(ctx, gm_tpe, gm_flag, block_id)

    @jit
    def _exchange_put_finish(self, ctx, ub_sq_state):
        """block 0：接收等待结束后回收本 block 发送批的 CQE，并写回 SQ head。"""
        vec_pipe_barrier(PIPE.ALL)
        if ub_sq_state[dtypes.int64(3)] > dtypes.uint64(0):
            jq = urma_ctx_open(ctx)[0]
            head = ub_sq_state[dtypes.int64(0)]
            urma_drain_cover(
                jq, head, ub_sq_state[dtypes.int64(1)], ub_sq_state[dtypes.int64(2)]
            )
            cannbotdsl.scalar.vec_store_bypass(jq[3].ptr(0), head)

    @jit
    def _exchange_put_pair(self, ctx, gm_tpe, gm_flag, block_id):
        """FULLMESH_ONLY 逐 peer 发射：每个分管 peer 连发两笔 Write WQE，
        tpe 行在前（INNER）、4B epoch 哨兵在后（FINAL）。

        FINAL 的 Strong+compOrder+fence 保证同 SQ 内保序，哨兵落地即 tpe
        行落地。每次 flush 后批覆盖回收 CQE，并写回 SQ head。
        """
        world_size, num_experts = self._rank_size, self._num_experts
        my_rank_u64 = dtypes.uint64(ctx.rankId)
        tpe_addr = tensor_address(gm_tpe)
        epoch_addr = tensor_address(gm_flag)
        tpe_off = dtypes.uint64(HEAP_BASE + DEM_ALL_OFF) + my_rank_u64 * (
            dtypes.uint64(MAX_E * _INT32_BYTES)
        )
        flag_off = my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE)
        tpe_bytes = num_experts * _INT32_BYTES
        num_blocks = get_block_num()
        mesh_pack_table = make_urma_pack_table()
        load_urma_pack_table_ub(mesh_pack_table, ctx.localWsAddr, world_size, True)
        vec_pipe_barrier(PIPE.ALL)
        wqe_rb = make_wqe_rb()
        for peer in cannbotdsl.range(
            dtypes.int64(block_id), dtypes.int64(world_size), num_blocks
        ):
            if dtypes.uint64(peer) != my_rank_u64:
                jq_p, head, cq_tail, sq_tail = urma_mesh_open(ctx, peer)
                wqe = wqe_rb.next_write()
                slot_head = head
                head = urma_fill_write(
                    wqe,
                    mesh_pack_table,
                    peer,
                    tpe_off,
                    tpe_addr,
                    tpe_bytes,
                    head,
                    jq_p,
                    URMA_FLAG_INNER,
                )
                urma_submit(jq_p, wqe, slot_head)
                wqe = wqe_rb.next_write()
                slot_head = head
                head = urma_fill_write(
                    wqe,
                    mesh_pack_table,
                    peer,
                    flag_off,
                    epoch_addr,
                    4,
                    head,
                    jq_p,
                    URMA_FLAG_FINAL,
                )
                urma_submit(jq_p, wqe, slot_head)
                urma_flush(jq_p[4], head)
                cq_tail, sq_tail = urma_drain_cover(jq_p, head, cq_tail, sq_tail)
                cannbotdsl.scalar.vec_store_bypass(jq_p[3].ptr(0), head)

    @jit
    def _exchange_put_batch(self, ctx, gm_tpe, gm_flag, block_id, ub_sq_state):
        """共享单连接批发射：每 peer 一笔双 BB WriteWithNotify，payload 为
        tpe 行，notify 为写入对端到达槽 +8 的 64 位 epoch。

        FINAL（Strong+compOrder+fence+CQE）保证接收侧观测到 notify 时 tpe
        行已全局可见。block 0 可延迟到接收完成后统一回收 CQE（见
        _exchange_put_finish），其余情形逐 peer 即时回收。
        """
        world_size, num_experts = self._rank_size, self._num_experts
        my_rank_u64 = dtypes.uint64(ctx.rankId)
        jq, head, cq_tail, sq_tail = urma_ctx_open(ctx)
        pack_table = make_urma_pack_table()
        load_urma_pack_table_ub(pack_table, ctx.localWsAddr, world_size, False)
        vec_pipe_barrier(PIPE.ALL)
        tpe_addr = tensor_address(gm_tpe)
        tpe_off = dtypes.uint64(HEAP_BASE + DEM_ALL_OFF) + my_rank_u64 * dtypes.uint64(
            MAX_E * _INT32_BYTES
        )
        flag_off = my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE)
        notify_off = flag_off + dtypes.uint64(_NOTIFY_WORD_OFF)
        notify_value = dtypes.uint64(gm_flag[dtypes.int64(0)])
        tpe_bytes = num_experts * _INT32_BYTES
        num_blocks = get_block_num()
        head_start = head
        for peer in cannbotdsl.range(
            dtypes.int64(block_id), dtypes.int64(world_size), num_blocks
        ):
            if dtypes.uint64(peer) != my_rank_u64:
                wqe = Buffer(MemLoc.UB, dtypes.uint64, make_layout((16,)))
                slot_head = head
                pad = dtypes.uint64(0)
                if (head % jq[1]) + dtypes.uint64(1) >= jq[1]:
                    pad = dtypes.uint64(1)
                head = _fill_write_notify(
                    wqe,
                    pack_table,
                    peer,
                    tpe_off,
                    notify_off,
                    notify_value,
                    tpe_addr,
                    tpe_bytes,
                    head + pad,
                    jq,
                )
                _submit_pair(jq, wqe, slot_head, pad)
                # 非延迟回收情形：每个 peer 提交后立即回收 CQE。
                urma_flush(jq[4], head)
                if block_id != dtypes.int64(0) or num_blocks < dtypes.int64(world_size):
                    cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        ub_sq_state[dtypes.int64(3)] = dtypes.uint64(0)
        if head != head_start:
            if block_id == dtypes.int64(0) and num_blocks >= dtypes.int64(world_size):
                ub_sq_state[dtypes.int64(0)] = head
                ub_sq_state[dtypes.int64(1)] = cq_tail
                ub_sq_state[dtypes.int64(2)] = sq_tail
                ub_sq_state[dtypes.int64(3)] = dtypes.uint64(1)
            else:
                cannbotdsl.scalar.vec_store_bypass(jq[3].ptr(0), head)

    # ---- 逻辑段：Count（多 worker 时与 Planner 重叠） ----
    @jit
    def _count(self, worker_id, worker_count, gm_topk, gm_counts):
        """Count worker 跨步覆盖 chunk；token_blocks=1 时由 planner 自行统计。"""
        num_experts, chunk, num_chunks = (
            self._num_experts,
            self._chunk,
            self._num_chunks,
        )
        num_hist_groups = ceil_div(num_experts, _HISTOGRAM_U8_LANES)
        use_vec = chunk % _HISTOGRAM_U8_LANES == 0 and chunk < _HISTOGRAM_MAX_CHUNK
        last = dtypes.int64(num_chunks - 1)
        if const_expr(use_vec and self._tail == chunk):
            for chunk_id in cannbotdsl.range(worker_id, num_chunks, worker_count):
                self._count_vec(chunk_id, num_hist_groups, gm_topk, gm_counts)
        else:
            ub_topk = Buffer(MemLoc.UB, dtypes.int32, make_layout((chunk,)))
            ub_cnt = Buffer(MemLoc.UB, dtypes.int32, make_layout((num_experts,)))
            for chunk_id in cannbotdsl.range(worker_id, num_chunks, worker_count):
                if const_expr(self._tail != chunk):
                    if chunk_id == last:
                        # 末块不足一个 chunk：补齐的元素不计数。
                        self._count_scalar(
                            chunk_id, self._tail, gm_topk, gm_counts, ub_topk, ub_cnt
                        )
                    else:
                        if const_expr(use_vec):
                            self._count_vec(
                                chunk_id, num_hist_groups, gm_topk, gm_counts
                            )
                        else:
                            self._count_scalar(
                                chunk_id, chunk, gm_topk, gm_counts, ub_topk, ub_cnt
                            )
                else:
                    self._count_scalar(
                        chunk_id, chunk, gm_topk, gm_counts, ub_topk, ub_cnt
                    )

    @jit
    def _count_vec(self, chunk_id, num_hist_groups, gm_topk, gm_counts):
        """向量直方图路径（uint8 打包 + 双 bin）。"""
        num_experts, chunk = self._num_experts, self._chunk
        ub_topk = Buffer(MemLoc.UB, dtypes.int32, make_layout((chunk,)))
        ub_hist = Buffer(
            MemLoc.UB,
            dtypes.int32,
            make_layout((num_hist_groups * _HISTOGRAM_U8_LANES,)),
        )
        mem_copy(ub_topk, tile_slice(gm_topk, (chunk,), (chunk_id,)))
        with vf(mode="simd"):
            bmask = full_mask(32)
            sentinel = vdups(
                dtypes.int32(_HISTOGRAM_SENTINEL), dtypes.int32, mask=bmask
            )
            for boff in range_constexpr(0, chunk, _I32_LANES):
                topk_vec = vload(ub_topk, boff)
                topk_vec = vmaxs(topk_vec, dtypes.int32(0), mask=bmask)
                topk_vec = vmins(topk_vec, dtypes.int32(num_experts - 1), mask=bmask)
                vstore(
                    ub_topk,
                    boff,
                    vbitwise_or(topk_vec, sentinel, mask=bmask),
                    mask=bmask,
                )
        with vf(mode="simd"):
            # full_mask 参数为元素位宽（8=uint8, 16=uint16, 32=int32）
            mask8 = full_mask(8)
            mask16 = full_mask(16)
            mask32 = full_mask(32)
            for group in cannbotdsl.range(num_hist_groups):
                acc0 = vdups(0, dtypes.uint16, mask=mask16)
                acc1 = vdups(0, dtypes.uint16, mask=mask16)
                for off in cannbotdsl.range(0, chunk, _HISTOGRAM_U8_LANES):
                    low0, group0 = vload_deinterleave(ub_topk, off, width="b8")
                    low1, group1 = vload_deinterleave(
                        ub_topk, off + _HISTOGRAM_BINS_PER_VL, width="b8"
                    )
                    mask0 = veqs(group0, group, mask=mask8)
                    mask1 = veqs(group1, group, mask=mask8)
                    acc0 = vadd(
                        acc0,
                        vhistogram_frequency(low0, mask=mask0, bin=0),
                        mask=mask16,
                    )
                    acc0 = vadd(
                        acc0,
                        vhistogram_frequency(low1, mask=mask1, bin=0),
                        mask=mask16,
                    )
                    acc1 = vadd(
                        acc1,
                        vhistogram_frequency(low0, mask=mask0, bin=1),
                        mask=mask16,
                    )
                    acc1 = vadd(
                        acc1,
                        vhistogram_frequency(low1, mask=mask1, bin=1),
                        mask=mask16,
                    )
                base = group * _HISTOGRAM_U8_LANES
                low_part = vreinterpret(
                    vunpack(acc0, dtypes.uint32, part="lower"), dtypes.int32
                )
                vstore(ub_hist, base, low_part, mask32)
                high_part = vreinterpret(
                    vunpack(acc0, dtypes.uint32, part="upper"), dtypes.int32
                )
                vstore(ub_hist, base + _I32_LANES, high_part, mask32)
                low_part1 = vreinterpret(
                    vunpack(acc1, dtypes.uint32, part="lower"), dtypes.int32
                )
                vstore(ub_hist, base + _HISTOGRAM_BINS_PER_VL, low_part1, mask32)
                high_part1 = vreinterpret(
                    vunpack(acc1, dtypes.uint32, part="upper"), dtypes.int32
                )
                vstore(
                    ub_hist,
                    base + _HISTOGRAM_BINS_PER_VL + _I32_LANES,
                    high_part1,
                    mask32,
                )
        mem_copy(
            tile_slice(gm_counts, (1, num_experts), (chunk_id, 0)),
            ub_hist.view(1, num_experts),
        )

    @jit
    def _count_scalar(self, chunk_id, count, gm_topk, gm_counts, ub_topk, ub_cnt):
        """标量回退路径（chunk 非 256 倍数、过大，或末块不足一个 chunk 时）；
        只统计前 count 个元素。"""
        num_experts, chunk = self._num_experts, self._chunk
        with vf(mode="simt", thread=1):
            for e in cannbotdsl.range(num_experts):
                ub_cnt[dtypes.int64(e)] = dtypes.int32(0)
        mem_copy(ub_topk, tile_slice(gm_topk, (chunk,), (chunk_id,)))
        with vf(mode="simt", thread=1):
            for i in cannbotdsl.range(count):
                e = ub_topk[dtypes.int64(i)]
                if e < dtypes.int32(0):
                    e = dtypes.int32(0)
                if e >= dtypes.int32(num_experts):
                    e = dtypes.int32(num_experts - 1)
                ub_cnt[e] = ub_cnt[e] + dtypes.int32(1)
        mem_copy(
            tile_slice(gm_counts, (1, num_experts), (chunk_id, 0)),
            ub_cnt.view(1, num_experts),
        )

    @jit
    def _home_local(self, e):
        """非负专家 ID 的 unsigned home/local 拆分，避免 signed div/mod 修正。"""
        home = dtypes.int32(dtypes.uint32(e) // dtypes.uint32(self._epn))
        local = e - home * dtypes.int32(self._epn)
        return home, local

    @jit
    def _greedy_all(self, ctx, ub_demand, views, gm_cu, gm_copy_list):
        """Greedy 分配并统一生成 Tables/cu/vid/有序热专家列表。"""
        world_size, num_experts = self._rank_size, self._num_experts
        epn = self._epn
        # ub_demand 读出后复用为 rem（控制 UB 峰值）
        ub_rem = ub_demand.view(num_experts, world_size)
        ub_order = Buffer(
            MemLoc.UB, dtypes.int32, make_layout((num_experts, world_size))
        )
        ub_served = Buffer(MemLoc.UB, dtypes.int32, make_layout((num_experts,)))
        ub_loads = Buffer(MemLoc.UB, dtypes.int32, make_layout((world_size,)))
        ub_rhome = Buffer(MemLoc.UB, dtypes.int32, make_layout((world_size,)))
        ub_aux = Buffer(MemLoc.UB, dtypes.int32, make_layout((num_experts,)))
        ub_hot_ids = Buffer(MemLoc.UB, dtypes.int32, make_layout((num_experts,)))
        # cu 与 vid 生命周期重叠，不能别名。
        ub_cu = Buffer(MemLoc.UB, dtypes.int32, make_layout((_SLOTS_PER_RANK * epn,)))
        # Tables 每 lane 写独立 UB 行，最终连续写回；总量仅 2*E 个 int32。
        ub_rep = Buffer(MemLoc.UB, dtypes.int32, make_layout((world_size, epn)))
        ub_copy = Buffer(MemLoc.UB, dtypes.int32, make_layout((world_size, epn)))
        # ctx.rankId 须在 vf scope 外读取（datastruct_ref_load 不支持 vf 内）
        my_rank = dtypes.int32(ctx.rankId)

        with vf(mode="simt", thread=_PLAN_INIT_THREADS):
            thread_id = simt.thread_idx()[0]
            num_threads = simt.thread_dim()[0]
            for e in cannbotdsl.range(thread_id, num_experts, num_threads):
                expert_total = dtypes.int32(0)
                for r in cannbotdsl.range(world_size):
                    expert_total = (
                        expert_total + ub_demand[dtypes.int64(r), dtypes.int64(e)]
                    )
                ub_aux[dtypes.int64(e)] = expert_total
            # ub_rem 与 ub_demand 别名；所有跨 warp 读取完成后才能覆写。
            simt.syncthreads()
            for e in cannbotdsl.range(thread_id, num_experts, num_threads):
                home_rank, _ = self._home_local(e)
                for r in cannbotdsl.range(world_size):
                    ub_order[dtypes.int64(e), dtypes.int64(r)] = _ORDER_UNSERVED
                # rem 非 home 项允许未初始化：只有 home 或 order 标记的副本会被读取。
                ub_rem[dtypes.int64(e), home_rank] = ub_aux[dtypes.int64(e)]
                ub_order[dtypes.int64(e), home_rank] = _ORDER_HOME
                ub_served[dtypes.int64(e)] = dtypes.int32(1)
            simt.syncthreads()
            if const_expr(epn == 1):
                for r in cannbotdsl.range(thread_id, world_size, num_threads):
                    # epn=1 保留直写，规避编译器控制路径归一化问题。
                    ub_loads[dtypes.int64(r)] = ub_aux[dtypes.int64(r)]
                    ub_rhome[dtypes.int64(r)] = dtypes.int32(-1)
            else:
                # 每个 rank 用全 warp 汇总其连续专家区间，避免仅 R 个 lane 串行扫描。
                for r in range_constexpr(world_size):
                    rank_load = dtypes.int32(0)
                    for j in range_constexpr(ceil_div(epn, _WARP_SIZE)):
                        k = thread_id + j * _WARP_SIZE
                        value = dtypes.int32(0)
                        if k < epn:
                            value = ub_aux[dtypes.int64(r * epn + k)]
                        rank_load = rank_load + simt.reduce_add(value)
                    if thread_id == 0:
                        ub_loads[dtypes.int64(r)] = rank_load
                        ub_rhome[dtypes.int64(r)] = dtypes.int32(-1)
            simt.syncthreads()

            if thread_id < _WARP_SIZE:
                lane = simt.lane_idx()
                cap = dtypes.int32(self._chunk * (self._num_chunks - 1) + self._tail)
                src_r, max_load = self._warp_extreme_idx(
                    ub_loads, world_size, lane, True
                )
                if max_load > cap:
                    for round_index in cannbotdsl.range(world_size):
                        if max_load > cap:
                            if round_index > 0:
                                src_r, max_load = self._warp_extreme_idx(
                                    ub_loads, world_size, lane, True
                                )
                            if max_load > cap:
                                dst_r, min_load = self._warp_extreme_idx(
                                    ub_loads, world_size, lane, False
                                )
                                moved = self._greedy_round_warp(
                                    ub_rem,
                                    ub_order,
                                    ub_served,
                                    ub_rhome,
                                    src_r,
                                    dst_r,
                                    min_load,
                                    cap,
                                    lane,
                                )
                                if lane == 0:
                                    ub_loads[dtypes.int64(src_r)] = (
                                        ub_loads[dtypes.int64(src_r)] - moved
                                    )
                                    ub_loads[dtypes.int64(dst_r)] = min_load + moved
                                simt.syncthreads()
            if thread_id < _WARP_SIZE:
                lane = simt.lane_idx()
                # 有序热列表供 RouteBuild/Assign 使用；Tables 按最终 order 压实副本。
                hot_count = dtypes.int32(0)
                lower_mask = simt.bitcast(simt.lanemask_lt(), dtype=dtypes.uint32)
                for base in range_constexpr(0, num_experts, _WARP_SIZE):
                    e = base + thread_id
                    is_hot = dtypes.int32(0)
                    if e < dtypes.int32(num_experts):
                        home_rank, local_e = self._home_local(e)
                        if ub_served[dtypes.int64(e)] > dtypes.int32(1):
                            ub_aux[dtypes.int64(e)] = _VID_HOT
                            is_hot = dtypes.int32(1)
                        else:
                            ub_aux[dtypes.int64(e)] = dtypes.int32(
                                home_rank * (_SLOTS_PER_RANK * epn) + local_e
                            )
                    hot_mask = simt.bitcast(simt.ballot(is_hot), dtype=dtypes.uint32)
                    hot_prefix = simt.popc(hot_mask & lower_mask)
                    if is_hot > dtypes.int32(0):
                        hot_index = hot_count + hot_prefix
                        ub_hot_ids[dtypes.int64(hot_index)] = e
                    hot_count = hot_count + simt.popc(hot_mask)
                if thread_id == 0:
                    simt.l2cache_store(views.hot_count.ptr(0), hot_count)
                for c in cannbotdsl.range(thread_id, self._num_chunks, _WARP_SIZE):
                    simt.l2cache_store(
                        views.cross_flags.ptr(dtypes.int64(c)), dtypes.int32(0)
                    )
                # home 原始长度全 warp 并行；replica 长度在下面的压实循环生成。
                for i in cannbotdsl.range(lane, epn, _WARP_SIZE):
                    e = my_rank * epn + i
                    ub_cu[dtypes.int64(i)] = ub_rem[
                        dtypes.int64(e), dtypes.int64(my_rank)
                    ]
                # Tables 与 Greedy 共用最终 UB 状态；每个 lane 独占目的 rank 行。
                for r in cannbotdsl.range(lane, world_size, _WARP_SIZE):
                    for i in cannbotdsl.range(epn, unroll=4):
                        ub_rep[dtypes.int64(r), dtypes.int64(i)] = dtypes.int32(0)
                        ub_copy[dtypes.int64(r), dtypes.int64(i)] = dtypes.int32(-1)
                        if r == my_rank:
                            ub_cu[dtypes.int64(epn + i)] = dtypes.int32(0)
                    home = ub_rhome[dtypes.int64(r)]
                    if home >= dtypes.int32(0):
                        copy_idx = dtypes.int32(0)
                        for i in cannbotdsl.range(epn, unroll=4):
                            e = home * epn + i
                            if (
                                ub_order[dtypes.int64(e), dtypes.int64(r)]
                                >= _ORDER_FIRST_REPLICA
                            ):
                                ub_rep[dtypes.int64(r), dtypes.int64(i)] = copy_idx
                                ub_copy[dtypes.int64(r), dtypes.int64(copy_idx)] = e
                                if r == my_rank:
                                    ub_cu[dtypes.int64(epn + copy_idx)] = ub_rem[
                                        dtypes.int64(e), dtypes.int64(r)
                                    ]
                                copy_idx = copy_idx + dtypes.int32(1)
            simt.syncthreads()
            if thread_id < _WARP_SIZE:
                self._cu_prefix_warp(ub_cu, simt.lane_idx())
            simt.syncthreads()
        mem_copy(views.rem, ub_rem)
        mem_copy(views.order, ub_order)
        mem_copy(views.vid, ub_aux)
        mem_copy(views.hot_ids, ub_hot_ids)
        mem_copy(views.rep_slot, ub_rep)
        mem_copy(gm_copy_list, ub_copy)
        mem_copy(gm_cu, tile_slice(ub_cu, (_SLOTS_PER_RANK * epn,), (0,)))

    @jit
    def _warp_extreme_idx(self, ub_values, num_values, lane, maximize):
        """打包归约取得极值和最小并列下标；大 shape 回退两次归约，支持多 tile。"""
        value_max = self._rank_size * self._chunk * self._num_chunks
        tag_max = num_values if maximize else num_values - 1
        idx_bits = max(1, tag_max.bit_length())
        idx_mask = (1 << idx_bits) - 1
        pack_ok = ((value_max << idx_bits) + tag_max) < 0x7FFFFFFF
        if const_expr(pack_ok):
            best_key = dtypes.int32(0 if maximize else 0x7FFFFFFF)
            for j in range_constexpr((num_values + _WARP_SIZE - 1) // _WARP_SIZE):
                k = lane + j * _WARP_SIZE
                key = dtypes.int32(0 if maximize else 0x7FFFFFFF)
                if k < num_values:
                    v = ub_values[dtypes.int64(k)]
                    if const_expr(maximize):
                        key = (v << idx_bits) | (num_values - k)
                    else:
                        key = (v << idx_bits) | k
                if const_expr(maximize):
                    round_key = simt.reduce_max(key)
                    if round_key > best_key:
                        best_key = round_key
                else:
                    round_key = simt.reduce_min(key)
                    if round_key < best_key:
                        best_key = round_key
            best = best_key >> idx_bits
            if const_expr(maximize):
                idx = dtypes.int32(num_values) - (best_key & dtypes.int32(idx_mask))
            else:
                idx = best_key & dtypes.int32(idx_mask)
            return idx, best

        # 打包可能溢出时改用两次归约（先极值、后最小并列下标）。
        best = dtypes.int32(_GREEDY_NEG_INF if maximize else _GREEDY_POS_INF)
        idx = dtypes.int32(0)
        pad = dtypes.int32(_GREEDY_NEG_INF if maximize else _GREEDY_POS_INF)
        for j in range_constexpr((num_values + _WARP_SIZE - 1) // _WARP_SIZE):
            k = lane + j * _WARP_SIZE
            v = pad
            if k < num_values:
                v = ub_values[dtypes.int64(k)]
            if const_expr(maximize):
                round_best = simt.reduce_max(v)
            else:
                round_best = simt.reduce_min(v)
            candidate = dtypes.int32(num_values)
            if (k < num_values) and (v == round_best):
                candidate = k
            round_idx = simt.reduce_min(candidate)
            if const_expr(maximize):
                better = round_best > best
            else:
                better = round_best < best
            if better:
                best = round_best
                idx = round_idx
        return idx, best

    @jit
    def _greedy_round_warp(
        self, ub_rem, ub_order, ub_served, ub_rhome, src_r, dst_r, min_load, cap, lane
    ):
        """一轮 src→dst 搬移。专家 e 的 rem/order/served 由 e%32 号 lane 独占，
        跨 lane 仅通过 warp 归约交互，内层无需栅栏。

        每 lane 至多 4 个源专家的剩余量缓存在寄存器中，超出时逐个读 UB。
        """
        epn = self._epn
        value_max = self._rank_size * self._chunk * self._num_chunks
        expert_bits = max(1, epn.bit_length())
        expert_mask = (1 << expert_bits) - 1
        expert_pack_ok = ((value_max << expert_bits) + epn) < 0x7FFFFFFF
        move = cap - min_load
        moved = dtypes.int32(0)
        own_max = (epn + _WARP_SIZE - 1) // _WARP_SIZE
        # 属主对齐起点：本 lane 持有的本地专家 i 满足 i ≡ lane - src_r*epn (mod 32)
        i_start = (
            lane + dtypes.int32(32) - ((src_r * epn) & dtypes.int32(31))
        ) & dtypes.int32(31)
        i0 = i_start
        v0 = dtypes.int32(0)
        if i0 < dtypes.int32(epn):
            v0 = ub_rem[dtypes.int64(src_r * epn + i0), dtypes.int64(src_r)]
        i1 = i_start + dtypes.int32(_WARP_SIZE)
        v1 = dtypes.int32(0)
        if const_expr(own_max >= 2) and i1 < dtypes.int32(epn):
            v1 = ub_rem[dtypes.int64(src_r * epn + i1), dtypes.int64(src_r)]
        i2 = i_start + dtypes.int32(2 * _WARP_SIZE)
        v2 = dtypes.int32(0)
        if const_expr(own_max >= 3) and i2 < dtypes.int32(epn):
            v2 = ub_rem[dtypes.int64(src_r * epn + i2), dtypes.int64(src_r)]
        i3 = i_start + dtypes.int32(3 * _WARP_SIZE)
        v3 = dtypes.int32(0)
        if const_expr(own_max >= 4) and i3 < dtypes.int32(epn):
            v3 = ub_rem[dtypes.int64(src_r * epn + i3), dtypes.int64(src_r)]
        for _ in cannbotdsl.range((epn + 3) // 4):
            if move > dtypes.int32(0):
                for _step in cannbotdsl.range(4, unroll=4):
                    if move > dtypes.int32(0):
                        best = dtypes.int32(0)
                        idx = dtypes.int32(-1)
                        if const_expr(own_max <= 4):
                            best = v0
                            idx = i0
                            if const_expr(own_max >= 2) and v1 > best:
                                best = v1
                                idx = i1
                            if const_expr(own_max >= 3) and v2 > best:
                                best = v2
                                idx = i2
                            if const_expr(own_max >= 4) and v3 > best:
                                best = v3
                                idx = i3
                        else:
                            for i in cannbotdsl.range(i_start, epn, dtypes.int32(32)):
                                v = ub_rem[
                                    dtypes.int64(src_r * epn + i), dtypes.int64(src_r)
                                ]
                                if v > best:
                                    best = v
                                    idx = i
                        if const_expr(expert_pack_ok):
                            key = dtypes.int32(0)
                            if best > dtypes.int32(0):
                                key = (best << expert_bits) | (dtypes.int32(epn) - idx)
                            round_key = simt.reduce_max(key)
                            round_best = round_key >> expert_bits
                            round_idx = dtypes.int32(epn)
                            if round_key > dtypes.int32(0):
                                round_idx = dtypes.int32(epn) - (
                                    round_key & dtypes.int32(expert_mask)
                                )
                        else:
                            round_best = simt.reduce_max(best)
                            candidate = dtypes.int32(epn)
                            if (best == round_best) and (round_best > dtypes.int32(0)):
                                candidate = idx
                            round_idx = simt.reduce_min(candidate)
                        take = round_best
                        if move < take:
                            take = move
                        if round_best > dtypes.int32(0):
                            e_best = src_r * epn + round_idx
                            if lane == (e_best & dtypes.int32(31)):
                                # 每个 (expert,dst) 至多一次正搬移，直接登记副本。
                                ub_served[dtypes.int64(e_best)] = ub_served[
                                    dtypes.int64(e_best)
                                ] + dtypes.int32(1)
                                ub_order[dtypes.int64(e_best), dtypes.int64(dst_r)] = (
                                    ub_served[dtypes.int64(e_best)]
                                )
                                ub_rem[dtypes.int64(e_best), dtypes.int64(src_r)] = (
                                    ub_rem[dtypes.int64(e_best), dtypes.int64(src_r)]
                                    - take
                                )
                                ub_rem[dtypes.int64(e_best), dtypes.int64(dst_r)] = take
                                if const_expr(own_max <= 4):
                                    if round_idx == i0:
                                        v0 = v0 - take
                                    if const_expr(own_max >= 2) and round_idx == i1:
                                        v1 = v1 - take
                                    if const_expr(own_max >= 3) and round_idx == i2:
                                        v2 = v2 - take
                                    if const_expr(own_max >= 4) and round_idx == i3:
                                        v3 = v3 - take
                            move = move - take
                            moved = moved + take
        # 仅在确有搬移时登记源 rank：零搬移轮写 rhome 会让清单漏掉实际副本。
        if lane == dtypes.int32(0) and moved > dtypes.int32(0):
            ub_rhome[dtypes.int64(dst_r)] = src_r
        return moved

    @jit
    def _cu_prefix_warp(self, ub_cu, lane):
        """全 warp 对 2*epn 个槽位做 inclusive prefix。"""
        total = _SLOTS_PER_RANK * self._epn
        carry = dtypes.int32(0)
        for base in range_constexpr(0, total, _WARP_SIZE):
            index = base + lane
            value = dtypes.int32(0)
            if index < total:
                value = ub_cu[dtypes.int64(index)]
            inclusive = value
            for scan_round in range_constexpr(5):
                delta = 1 << scan_round
                prior = simt.shfl_up(inclusive, delta, width=_WARP_SIZE)
                if lane >= delta:
                    inclusive = inclusive + prior
            if index < total:
                ub_cu[dtypes.int64(index)] = carry + inclusive
            if const_expr(base + _WARP_SIZE < total):
                tile_total = simt.shfl(inclusive, _WARP_SIZE - 1, width=_WARP_SIZE)
                carry = carry + tile_total

    # ---- 逻辑段：RouteBuild ----
    @jit
    def _pfx(self, ctx, block_id, views):
        """每个 warp 协同处理一个热专家。"""
        # 段表 scratch 按段槽位由不同 lane 写入；所有 lane 共同完成 chunk 前缀。
        ub_segment_rank = Buffer(
            MemLoc.UB, dtypes.int32, make_layout((1, self._rank_size))
        )
        ub_segment_end = Buffer(
            MemLoc.UB, dtypes.int32, make_layout((1, self._rank_size))
        )
        ub_segment_vid = Buffer(
            MemLoc.UB, dtypes.int32, make_layout((1, self._rank_size))
        )
        hot_count = views.hot_count[dtypes.int64(0)]
        if hot_count > dtypes.int32(0):
            my_rank = dtypes.int32(ctx.rankId)  # 须在 vf 外读取
            block = dtypes.int32(block_id)
            num_blocks = dtypes.int32(get_block_num())
            hot_per_block = (hot_count + num_blocks - dtypes.int32(1)) // num_blocks
            hot_start = block * hot_per_block
            if hot_start < hot_count:
                with vf(mode="simt", thread=_PFX_THREADS):
                    lane = simt.lane_idx()
                    # local_hot 必须 warp 一致，collective 不能放在分化循环内。
                    for local_hot in cannbotdsl.range(hot_per_block):
                        hot_index = hot_start + local_hot
                        if hot_index < hot_count:
                            e = simt.l2cache_load(
                                views.hot_ids.ptr(dtypes.int64(hot_index))
                            )
                            self._build_pfx_row(
                                e,
                                views,
                                my_rank,
                                lane,
                                ub_segment_rank,
                                ub_segment_end,
                                ub_segment_vid,
                            )

    @jit
    def _build_pfx_row(
        self,
        e,
        views,
        my_rank,
        lane,
        ub_segment_rank,
        ub_segment_end,
        ub_segment_vid,
    ):
        """全 warp 并行构建段表，再用 shuffle scan 生成 chunk 路由。"""
        world_size = self._rank_size
        num_chunks = self._num_chunks
        gm_dem, gm_counts = views.dem, views.counts
        gm_rem, gm_order = views.rem, views.order
        _, local_e = self._home_local(e)

        own_order = dtypes.int32(0)
        if lane == dtypes.int32(0):
            own_order = simt.l2cache_load(
                gm_order.ptr((dtypes.int64(e), dtypes.int64(my_rank)))
            )
        own_order = simt.shfl(own_order, 0, width=_WARP_SIZE)
        prefix_base = dtypes.int32(0)
        served_count = dtypes.int32(0)
        for rank_base in range_constexpr(0, world_size, _WARP_SIZE):
            rank = rank_base + lane
            order_seg = dtypes.int32(0)
            if rank < world_size:
                order_seg = simt.l2cache_load(
                    gm_order.ptr((dtypes.int64(e), dtypes.int64(rank)))
                )
            is_served = dtypes.int32(0)
            if order_seg >= _ORDER_HOME:
                is_served = dtypes.int32(1)
                ub_segment_rank[dtypes.int64(0), dtypes.int64(order_seg - 1)] = rank

            prefix_value = dtypes.int32(0)
            include = dtypes.int32(0)
            if own_order < _ORDER_HOME:
                if is_served > dtypes.int32(0) or (
                    rank < my_rank and order_seg == _ORDER_UNSERVED
                ):
                    include = dtypes.int32(1)
            elif is_served > dtypes.int32(0) and order_seg < own_order:
                include = dtypes.int32(1)
            if include > dtypes.int32(0):
                prefix_value = simt.l2cache_load(
                    gm_dem.ptr((dtypes.int64(rank), dtypes.int64(e)))
                )
            prefix_base = prefix_base + simt.reduce_add(prefix_value)
            served_mask = simt.bitcast(simt.ballot(is_served), dtype=dtypes.uint32)
            served_count = served_count + simt.popc(served_mask)

        # 逆映射写完后，按段号读取并做 inclusive scan。
        simt.syncthreads()
        seg_carry = dtypes.int32(0)
        for seg_base in range_constexpr(0, world_size, _WARP_SIZE):
            segment_index = seg_base + lane
            seg_rank = dtypes.int32(-1)
            seg_len = dtypes.int32(0)
            seg_vid = dtypes.int32(-1)
            if segment_index < served_count:
                seg_rank = ub_segment_rank[dtypes.int64(0), dtypes.int64(segment_index)]
                seg_len = simt.l2cache_load(
                    gm_rem.ptr((dtypes.int64(e), dtypes.int64(seg_rank)))
                )
                seg_vid = seg_rank * dtypes.int32(_SLOTS_PER_RANK * self._epn) + local_e
                if segment_index >= dtypes.int32(1):
                    seg_vid = (
                        seg_rank * dtypes.int32(_SLOTS_PER_RANK * self._epn)
                        + dtypes.int32(self._epn)
                        + simt.l2cache_load(
                            views.rep_slot.ptr(
                                (
                                    dtypes.int64(seg_rank),
                                    dtypes.int64(local_e),
                                )
                            )
                        )
                    )
            inclusive_seg = seg_len
            for scan_round in range_constexpr(5):
                delta = 1 << scan_round
                prior = simt.shfl_up(inclusive_seg, delta, width=_WARP_SIZE)
                if lane >= delta:
                    inclusive_seg = inclusive_seg + prior
            seg_acc = seg_carry + inclusive_seg
            if segment_index < world_size:
                ub_segment_end[dtypes.int64(0), dtypes.int64(segment_index)] = seg_acc
                ub_segment_vid[dtypes.int64(0), dtypes.int64(segment_index)] = seg_vid
                simt.l2cache_store(
                    views.ord_rank.ptr((dtypes.int64(e), dtypes.int64(segment_index))),
                    seg_rank,
                )
                simt.l2cache_store(
                    views.ord_end.ptr((dtypes.int64(e), dtypes.int64(segment_index))),
                    seg_acc,
                )
            if const_expr(seg_base + _WARP_SIZE < world_size):
                tile_total = simt.shfl(inclusive_seg, _WARP_SIZE - 1, width=_WARP_SIZE)
                seg_carry = seg_carry + tile_total

        # 段表对全 warp 可见后，各 lane 独立生成 chunk 路由。
        simt.syncthreads()
        chunk_carry = dtypes.int32(0)
        for chunk_base in cannbotdsl.range(0, num_chunks, _WARP_SIZE):
            c = chunk_base + lane
            count = dtypes.int32(0)
            if c < num_chunks:
                count = simt.l2cache_load(
                    gm_counts.ptr((dtypes.int64(c), dtypes.int64(e)))
                )
            inclusive = count
            for scan_round in range_constexpr(5):
                delta = 1 << scan_round
                prior = simt.shfl_up(inclusive, delta, width=_WARP_SIZE)
                if lane >= delta:
                    inclusive = inclusive + prior
            if c < num_chunks:
                pos0 = prefix_base + chunk_carry + inclusive - count
                route = dtypes.int32(-1)
                route_end = dtypes.int32(0)
                if count > dtypes.int32(0):
                    low_index = dtypes.int32(0)
                    span = dtypes.int32(world_size)
                    for _ in range_constexpr(world_size.bit_length()):
                        half = span // dtypes.int32(2)
                        mid_index = low_index + half
                        end_mid = ub_segment_end[
                            dtypes.int64(0), dtypes.int64(mid_index)
                        ]
                        if pos0 < end_mid:
                            span = half
                        else:
                            low_index = mid_index + dtypes.int32(1)
                            span = span - half - dtypes.int32(1)
                    segment_index = low_index
                    route_end = ub_segment_end[
                        dtypes.int64(0), dtypes.int64(segment_index)
                    ]
                    vid0 = ub_segment_vid[dtypes.int64(0), dtypes.int64(segment_index)]
                    route = vid0
                    if pos0 + count > route_end:
                        # 跨段：负数编码初始 VID（-vid-2）；-1 保留给空 chunk。
                        route = -vid0 - dtypes.int32(2)
                if route < dtypes.int32(-1):
                    simt.l2cache_store(
                        views.cross_flags.ptr(dtypes.int64(c)), dtypes.int32(1)
                    )
                simt.l2cache_store(
                    views.pcnt.ptr((dtypes.int64(c), dtypes.int64(e))), pos0
                )
                simt.l2cache_store(
                    views.route_vid.ptr((dtypes.int64(c), dtypes.int64(e))), route
                )
                simt.l2cache_store(
                    views.route_end.ptr((dtypes.int64(c), dtypes.int64(e))), route_end
                )
            if chunk_base + _WARP_SIZE < num_chunks:
                tile_total = simt.shfl(inclusive, _WARP_SIZE - 1, width=_WARP_SIZE)
                chunk_carry = chunk_carry + tile_total

    # ---- 逻辑段：Assign ----
    @jit
    def _assign_prefetch(self, views, ub_vid, ub_hot, ub_hot_count):
        """第二次同步前把 vid/hot_ids/hot_count 预取到 UB。"""
        mem_copy(ub_vid, views.vid)
        mem_copy(ub_hot, views.hot_ids)
        ub_hot_count[dtypes.int64(0)] = views.hot_count[dtypes.int64(0)]
        vec_pipe_barrier(PIPE.ALL)

    @jit
    def _assign(self, block_id, gm_topk, gm_vtopk, views, ub_vid, ub_hot, ub_hot_count):
        """token 落位：按 chunk 并行处理冷/热专家路径。"""
        num_experts = self._num_experts
        num_chunks, token_blocks = self._num_chunks, self._token_blocks
        self._ub_vid = ub_vid
        self._ub_hot = ub_hot
        hot_count = ub_hot_count[dtypes.int64(0)]

        for chunk_id in cannbotdsl.range(
            block_id, dtypes.int64(num_chunks), dtypes.int64(token_blocks)
        ):
            self._assign_chunk(chunk_id, gm_topk, gm_vtopk, views, hot_count)

    @jit
    def _assign_chunk(self, chunk_id, gm_topk, gm_vtopk, views, hot_count):
        """单 chunk 落位：消费 RouteBuild 的预计算路由，仅跨段 token 走标量兜底。"""
        num_experts = self._num_experts
        chunk = self._chunk
        has_cross = dtypes.int32(0)
        if hot_count > dtypes.int32(0):
            has_cross = views.cross_flags[dtypes.int64(chunk_id)]
        gm_pcnt = views.pcnt
        ub_topk = Buffer(MemLoc.UB, dtypes.int32, make_layout((chunk,)))
        ub_vtopk = Buffer(MemLoc.UB, dtypes.int32, make_layout((chunk,)))
        ub_cross_idx = Buffer(MemLoc.UB, dtypes.int32, make_layout((chunk,)))
        ub_num_cross_bytes = Buffer(MemLoc.UB, dtypes.int32, make_layout((1,)))
        ub_pos = Buffer(MemLoc.UB, dtypes.int32, make_layout((num_experts,)))
        ub_seg_end = Buffer(MemLoc.UB, dtypes.int32, make_layout((num_experts,)))
        ub_cur_vid = Buffer(MemLoc.UB, dtypes.int32, make_layout((num_experts,)))

        # 每 block 的 _ub_vid 私有，逐 chunk 只覆盖热专家项，冷专家保持不变。
        vec_pipe_barrier(PIPE.ALL)
        if hot_count > dtypes.int32(0):
            with vf(mode="simt", thread=_ASSIGN_INIT_THREADS):
                thread_id = simt.thread_idx()[0]
                num_threads = simt.thread_dim()[0]
                for hot_index in cannbotdsl.range(thread_id, hot_count, num_threads):
                    e = self._ub_hot[dtypes.int64(hot_index)]
                    route = simt.l2cache_load(
                        views.route_vid.ptr((dtypes.int64(chunk_id), dtypes.int64(e)))
                    )
                    self._ub_vid[dtypes.int64(e)] = route
                    if route < dtypes.int32(-1):
                        # 跨段 chunk：直接恢复 RouteBuild 已计算的初始状态。
                        ub_pos[dtypes.int64(e)] = simt.l2cache_load(
                            gm_pcnt.ptr((dtypes.int64(chunk_id), dtypes.int64(e)))
                        )
                        ub_seg_end[dtypes.int64(e)] = simt.l2cache_load(
                            views.route_end.ptr(
                                (dtypes.int64(chunk_id), dtypes.int64(e))
                            )
                        )
                        ub_cur_vid[dtypes.int64(e)] = -route - dtypes.int32(2)
                simt.syncthreads()
            vec_pipe_barrier(PIPE.ALL)
        mem_copy(ub_topk, tile_slice(gm_topk, (chunk,), (chunk_id,)))
        vec_end = chunk - chunk % _I32_LANES
        if const_expr(vec_end > 0):
            if has_cross > dtypes.int32(0):
                with vf(mode="simd"):
                    mask = full_mask(32)
                    if const_expr(_HAS_LEGACY_SQUEEZE_STORE):
                        cursor = vstore_unalign_begin(ub_cross_idx)
                        for off in range_constexpr(0, vec_end, _I32_LANES):
                            idx_i = vload(ub_topk, off)
                            idx_i = vmaxs(idx_i, dtypes.int32(0), mask=mask)
                            idx_i = vmins(
                                idx_i, dtypes.int32(num_experts - 1), mask=mask
                            )
                            vstore(ub_topk, off, idx_i, mask)
                            indices = vreinterpret(idx_i, dtypes.uint32)
                            values = vgather(self._ub_vid, indices, mask=mask)
                            vstore(ub_vtopk, off, values, mask)
                            cross = vlts(values, 0, mask=mask)
                            positions = varange(off, dtypes.int32)
                            squeezed = vsqueeze_and_storeunalign_init(
                                positions, mask=cross
                            )
                            vsqueeze_and_storeunalign(ub_cross_idx, 0, squeezed, cursor)
                    else:
                        cursor = vsqueeze_and_storeunalign_init(ub_cross_idx)
                        for off in range_constexpr(0, vec_end, _I32_LANES):
                            idx_i = vload(ub_topk, off)
                            idx_i = vmaxs(idx_i, dtypes.int32(0), mask=mask)
                            idx_i = vmins(
                                idx_i, dtypes.int32(num_experts - 1), mask=mask
                            )
                            vstore(ub_topk, off, idx_i, mask)
                            indices = vreinterpret(idx_i, dtypes.uint32)
                            values = vgather(self._ub_vid, indices, mask=mask)
                            vstore(ub_vtopk, off, values, mask)
                            cross = vlts(values, 0, mask=mask)
                            positions = varange(off, dtypes.int32)
                            vsqueeze_and_storeunalign(
                                ub_cross_idx, 0, positions, cursor, mask=cross
                            )
                    vsqueeze_and_storeunalign_finalize(ub_cross_idx, 0, cursor)
                    # squeeze 返回状态字节数，后续右移 2 得到跨段 token 数。
                    vstorealign_squeeze_status(ub_num_cross_bytes, 0)
            else:
                # 无跨段：所有有效 token 均可直接 gather，无需跨段工作列表。
                with vf(mode="simd"):
                    mask = full_mask(32)
                    for off in range_constexpr(0, vec_end, _I32_LANES):
                        idx_i = vload(ub_topk, off)
                        idx_i = vmaxs(idx_i, dtypes.int32(0), mask=mask)
                        idx_i = vmins(idx_i, dtypes.int32(num_experts - 1), mask=mask)
                        indices = vreinterpret(idx_i, dtypes.uint32)
                        values = vgather(self._ub_vid, indices, mask=mask)
                        vstore(ub_vtopk, off, values, mask)
            vec_pipe_barrier(PIPE.ALL)
        if const_expr(vec_end < chunk):
            with vf(mode="simt", thread=1):
                num_cross_tail = dtypes.int32(0)
                if const_expr(vec_end > 0) and has_cross > dtypes.int32(0):
                    num_cross_tail = ub_num_cross_bytes[dtypes.int64(0)] >> 2
                # 标量 tail 使用动态循环：该场景下 range_constexpr 会触发编译器段错误。
                for i in cannbotdsl.range(vec_end, chunk):
                    e = ub_topk[dtypes.int64(i)]
                    if e < dtypes.int32(0):
                        e = dtypes.int32(0)
                    if e >= dtypes.int32(num_experts):
                        e = dtypes.int32(num_experts - 1)
                    ub_topk[dtypes.int64(i)] = e
                    cur_vid = self._ub_vid[dtypes.int64(e)]
                    ub_vtopk[dtypes.int64(i)] = cur_vid
                    if has_cross > dtypes.int32(0) and cur_vid < dtypes.int32(0):
                        ub_cross_idx[dtypes.int64(num_cross_tail)] = dtypes.int32(i)
                        num_cross_tail = num_cross_tail + dtypes.int32(1)
                # vec_end 不覆盖整 chunk 时，tail 继续追加到同一跨段工作列表。
                for j in cannbotdsl.range(num_cross_tail, unroll=8):
                    i = ub_cross_idx[dtypes.int64(j)]
                    e = ub_topk[dtypes.int64(i)]
                    pos = ub_pos[dtypes.int64(e)]
                    if pos >= ub_seg_end[dtypes.int64(e)]:
                        vid, segment_index = self._relocate(e, pos, views)
                        ub_seg_end[dtypes.int64(e)] = simt.l2cache_load(
                            views.ord_end.ptr(
                                (dtypes.int64(e), dtypes.int64(segment_index))
                            )
                        )
                        ub_cur_vid[dtypes.int64(e)] = vid
                    ub_vtopk[dtypes.int64(i)] = ub_cur_vid[dtypes.int64(e)]
                    ub_pos[dtypes.int64(e)] = pos + dtypes.int32(1)
        if const_expr(vec_end == chunk) and has_cross > dtypes.int32(0):
            # chunk 完全由向量循环覆盖时，跨段 token 按原顺序串行处理，
            # 保持同一专家内的 pos/segment 推进顺序。
            with vf(mode="simt", thread=1):
                num_cross_all = ub_num_cross_bytes[dtypes.int64(0)] >> 2
                for j in cannbotdsl.range(num_cross_all, unroll=8):
                    i = ub_cross_idx[dtypes.int64(j)]
                    e = ub_topk[dtypes.int64(i)]
                    pos = ub_pos[dtypes.int64(e)]
                    if pos >= ub_seg_end[dtypes.int64(e)]:
                        vid, segment_index = self._relocate(e, pos, views)
                        ub_seg_end[dtypes.int64(e)] = simt.l2cache_load(
                            views.ord_end.ptr(
                                (dtypes.int64(e), dtypes.int64(segment_index))
                            )
                        )
                        ub_cur_vid[dtypes.int64(e)] = vid
                    ub_vtopk[dtypes.int64(i)] = ub_cur_vid[dtypes.int64(e)]
                    ub_pos[dtypes.int64(e)] = pos + dtypes.int32(1)
        mem_copy(tile_slice(gm_vtopk, (chunk,), (chunk_id,)), ub_vtopk)

    @jit
    def _relocate(self, e, pos, views):
        """跨段重定位：在 GM 段表上二分定位 pos。"""
        world_size, epn = self._rank_size, self._epn
        _, local_e = self._home_local(e)
        low_index = dtypes.int32(0)
        span = dtypes.int32(world_size)
        for _ in range_constexpr(world_size.bit_length()):
            half = span // dtypes.int32(2)
            mid_index = low_index + half
            end_mid_value = simt.l2cache_load(
                views.ord_end.ptr((dtypes.int64(e), dtypes.int64(mid_index)))
            )
            if pos < end_mid_value:
                span = half
            else:
                low_index = mid_index + dtypes.int32(1)
                span = span - half - dtypes.int32(1)
        segment_index = low_index
        seg_rank = simt.l2cache_load(
            views.ord_rank.ptr((dtypes.int64(e), dtypes.int64(segment_index)))
        )
        vid = seg_rank * dtypes.int32(_SLOTS_PER_RANK * epn) + local_e
        if segment_index >= dtypes.int32(1):
            vid = (
                seg_rank * dtypes.int32(_SLOTS_PER_RANK * epn)
                + dtypes.int32(epn)
                + simt.l2cache_load(
                    views.rep_slot.ptr((dtypes.int64(seg_rank), dtypes.int64(local_e)))
                )
            )
        return vid, segment_index


# ---------------------------------------------------------------------------
# host 入口
# ---------------------------------------------------------------------------


def _plan_chunking(num_rows, block_limit=None):
    """chunk 取 2 的幂且不超过 _VF_SAFE_CHUNK；N 不是 chunk 整数倍时末块较短。"""
    cap = resident_blocks(_MAX_PLAN_BLOCKS) if block_limit is None else int(block_limit)
    target_chunk = max(_CHUNK_MIN, ceil_div(num_rows, cap) * 2)
    chunk = ceil_pow2(target_chunk)
    if chunk > _VF_SAFE_CHUNK:
        chunk = _VF_SAFE_CHUNK
    # chunk 不因需整除 N 而减小；末块可不足一个 chunk，host 将输入补齐到整块。
    num_chunks = max(1, ceil_div(num_rows, chunk))
    # 各 block 按跨步分担 chunk，不要求 num_chunks 能被 block 数整除。
    return chunk, num_chunks, min(num_chunks, cap)


def _route_build_min_blocks(num_experts, block_limit=None):
    """单 launch 为 RouteBuild 预留的最小块数；实际按 hot_count 动态划分。"""
    cap = resident_blocks(_MAX_PLAN_BLOCKS) if block_limit is None else int(block_limit)
    target = max(1, ceil_div(num_experts, _I32_LANES))
    block_count = min(target, cap, num_experts)
    return block_count


class _PlanBlocks(NamedTuple):
    """plan 分块：chunk 数、token block 数及 RouteBuild 最小块数。"""

    num_chunks: int
    token_blocks: int
    route_build_min_blocks: int


def _plan_blocks(num_rows, num_experts, block_limit=None):
    """分块参数一次算全；块数依赖运行期核数，不做 lru_cache。"""
    _, num_chunks, token_blocks = _plan_chunking(num_rows, block_limit)
    return _PlanBlocks(
        num_chunks, token_blocks, _route_build_min_blocks(num_experts, block_limit)
    )


def _plan_ub_bytes(rank_size, num_experts, num_rows, block_limit, transport):
    """按全部 UB 声明计算单 launch 的保守需求（每项按 32B 对齐）。"""
    epn = num_experts // rank_size
    chunk, _, _ = _plan_chunking(num_rows, block_limit)
    use_vec_count = chunk % _HISTOGRAM_U8_LANES == 0 and chunk < _HISTOGRAM_MAX_CHUNK
    hist_elems = (
        _HISTOGRAM_U8_LANES * ceil_div(num_experts, _HISTOGRAM_U8_LANES)
        if use_vec_count
        else num_experts
    )

    def alloc(elems):
        return align_up(elems * _INT32_BYTES, 32)

    exchange = alloc(num_experts)  # ub_tpe
    greedy = (
        2 * alloc(rank_size * num_experts)  # ub_demand/rem + ub_order
        + 5 * alloc(num_experts)  # served + aux + hot_ids + rep + copy
        + 2 * alloc(rank_size)  # loads + rhome
        + alloc(2 * epn)  # cu
    )
    count = alloc(chunk) + alloc(hist_elems)
    route_build = 3 * alloc(rank_size)  # segment_rank/end/vid
    assign = (
        5 * alloc(num_experts)  # vid + hot + pos + seg_end + cur_vid
        + 3 * alloc(chunk)  # topk + vtopk + cross_idx
        + alloc(1)  # squeeze 状态
    )
    common = exchange + greedy + count + route_build + assign
    transport = str(transport).strip().upper()
    if transport not in URMA_TRANSPORTS:
        raise ValueError(f"single-launch plan does not support transport {transport}")
    # URMA/PAIR：pack table + 四个 WQE ring slot；R=1 时也保守计入。
    return (
        common
        + align_up(MAX_R * _URMA_PACK_WORDS * 8, 32)
        + 4 * (12 * 8)
        + 4 * 8
        + 16 * 8
    )


@host
def _moonep_plan_host(
    gm_tpe,
    gm_flag,
    gm_ws,
    gm_topk,
    gm_io,
    ctx: StructRef[MoonepCommCtx],
):
    """host 侧入口：计算分块参数并启动 _PlanKernel。"""
    num_experts = gm_tpe.shape[0]
    world_size = _RANK_SIZE  # trace 期烘焙；rank 运行时由 ctx.rankId 取
    num_rows = gm_topk.shape[0]  # 本 rank topk 扁平视图，直接作 Count/Assign 输入
    blocks = _plan_blocks(num_rows, num_experts, _PLAN_BLOCK_LIMIT)
    _PlanKernel(
        world_size,
        num_experts,
        num_rows,
        blocks.num_chunks,
        blocks.token_blocks,
        _TAIL_ROWS,
        _TRANSPORT,
    )[
        min(
            max(blocks.token_blocks, blocks.route_build_min_blocks),
            _PLAN_BLOCK_LIMIT,
        )
    ](
        gm_tpe,
        gm_flag,
        gm_ws,
        gm_topk,
        gm_io,
        ctx,
    )


_PLAN_PROGRAMS = {}
_PLAN_LOCK = threading.Lock()

# dst_n/src_n 零占位：只读、kernel 不写，进程级缓存省 alloc+H2D。
_PLACEHOLDER_CACHE = {}


class _PlanDims(NamedTuple):
    """plan 形状键：单 rank token 数 / top-k / 专家总数 / EP rank 数。"""

    num_tokens: int
    top_k: int
    num_experts: int
    world_size: int


# workspace 布局：(表名, 维度名)；元素数为各维之积。
_WS_SPECS = (
    ("dem", ("rank_size", "num_experts")),
    ("rem", ("num_experts", "rank_size")),
    ("order", ("num_experts", "rank_size")),
    ("counts", ("num_chunks", "num_experts")),
    ("pcnt", ("num_chunks", "num_experts")),
    ("route_vid", ("num_chunks", "num_experts")),
    ("route_end", ("num_chunks", "num_experts")),
    ("vid", ("num_experts",)),
    ("ord_rank", ("num_experts", "rank_size")),
    ("ord_end", ("num_experts", "rank_size")),
    ("rep_slot", ("rank_size", "epn")),
    ("hot_count", ()),
    ("hot_ids", ("num_experts",)),
    ("cross_flags", ("num_chunks",)),
)


def _ws_tables(rank_size, num_experts, num_chunks):
    """(name, offset, count, shape) 序列 + 总元素数（布局的唯一来源）。"""
    dims = {
        "rank_size": rank_size,
        "num_experts": num_experts,
        "num_chunks": num_chunks,
        "epn": num_experts // rank_size,
    }
    out = []
    cur = 0
    for name, dim_names in _WS_SPECS:
        shape = tuple(dims[d] for d in dim_names)
        count = 1
        for dim in shape:
            count *= dim
        cur = align_up(cur, _WS_ALIGN)
        out.append((name, cur, count, shape))
        cur += count
    return tuple(out), align_up(cur, _WS_ALIGN)


def _ws_layout(rank_size, num_experts, num_chunks):
    """workspace 布局：{表名: 元素偏移} + total（host 分配与测试使用）。"""
    tables, total = _ws_tables(rank_size, num_experts, num_chunks)
    offs = {name: off for name, off, _, _ in tables}
    offs["total"] = total
    return offs


class _PlanViews(NamedTuple):
    """plan 中间表在 workspace 上的具名视图（kernel 一次绑定、按需传参）。"""

    dem: object
    rem: object
    order: object
    counts: object
    pcnt: object
    route_vid: object
    route_end: object
    vid: object
    ord_rank: object
    ord_end: object
    rep_slot: object
    hot_count: object
    hot_ids: object
    cross_flags: object


def _bind_plan_views(gm_ws, rank_size, num_experts, num_chunks):
    """按 _WS_SPECS 把扁平 workspace 绑成具名视图（布局与切片同一来源）。"""
    tables, _ = _ws_tables(rank_size, num_experts, num_chunks)
    bound = {}
    for name, off, count, shape in tables:
        seg_end = off + count
        seg = gm_ws[off:seg_end,]
        bound[name] = seg.view(*shape) if len(shape) > 1 else seg
    return _PlanViews(
        dem=bound["dem"],
        rem=bound["rem"],
        order=bound["order"],
        counts=bound["counts"],
        pcnt=bound["pcnt"],
        route_vid=bound["route_vid"],
        route_end=bound["route_end"],
        vid=bound["vid"],
        ord_rank=bound["ord_rank"],
        ord_end=bound["ord_end"],
        rep_slot=bound["rep_slot"],
        hot_count=bound["hot_count"],
        hot_ids=bound["hot_ids"],
        cross_flags=bound["cross_flags"],
    )


def _zero_placeholder(num_rows):
    """进程级缓存的零占位张量（只读）。"""
    t = _PLACEHOLDER_CACHE.get(num_rows)
    if t is None:
        t = torch.zeros(num_rows, dtype=torch.int32, device="npu")
        _PLACEHOLDER_CACHE[num_rows] = t
    return t


def _get_plan_program(
    num_tokens,
    top_k,
    num_experts,
    world_size,
    block_limit=None,
    *,
    transport,
):
    """按 (S,K,E,R,块数上限,transport) 键控的编译产物缓存。"""
    limit = (
        resident_blocks(_MAX_PLAN_BLOCKS) if block_limit is None else int(block_limit)
    )
    # 块数也是编译期常量（角色分派），核数不同的机器不能复用同一 program
    transport = str(transport).strip().upper()
    key = (
        num_tokens,
        top_k,
        num_experts,
        world_size,
        limit,
        transport,
    )
    with _PLAN_LOCK:
        program = _PLAN_PROGRAMS.get(key)
        if program is not None:
            return program
        global _PLAN_BLOCK_LIMIT, _TRANSPORT
        _PLAN_BLOCK_LIMIT = limit
        _TRANSPORT = transport
        num_rows = num_tokens * top_k
        blocks = _plan_blocks(num_rows, num_experts, limit)
        chunk, _, _ = _plan_chunking(num_rows, limit)
        global _TAIL_ROWS
        _TAIL_ROWS = num_rows - chunk * (blocks.num_chunks - 1)
        padded_rows = chunk * blocks.num_chunks
        if transport in URMA_TRANSPORTS:
            # jetty 上限检查：block i 独占 jetty i。
            check_urma_block_limit(
                min(max(blocks.token_blocks, blocks.route_build_min_blocks), limit),
                "plan launch blocks",
            )
        ws_total = _ws_layout(world_size, num_experts, blocks.num_chunks)["total"]
        global _RANK_SIZE
        _RANK_SIZE = world_size
        epn = num_experts // world_size
        i32 = dtypes.int32
        program = cannbotdsl.compile(
            _moonep_plan_host,
            TensorSpec((num_experts,), i32),  # tokens_per_expert
            TensorSpec((1,), i32),  # epoch flag
            TensorSpec((ws_total,), i32),  # dem + 打包 workspace
            TensorSpec((padded_rows,), i32),  # topk 扁平视图（补齐到整块）
            TensorSpec(
                (_SLOTS_PER_RANK * epn + world_size * epn + padded_rows,), i32
            ),  # 合并输出
            StructRef[MoonepCommCtx],
        )
        _PLAN_PROGRAMS[key] = program
        return program


class MoonepPlan(NamedTuple):
    """moonep_plan 的输出，五件套的纯数据包装。

    NamedTuple 同时支持元组解包与属性访问；不包含任何同步方法，保持
    plan 返回路径零同步（溢出检查延迟到后续算子尾部）。

    Fields:
        dst_n: [N] int32 零占位（vtopk-only 快路径不计算）。
        cu_seqlens: [2*epn] int32 分组偏移（GMM 分段边界）。
        experts_to_copy: [R, epn] int32 副本清单（-1 填充；每行至多一个
            远程 home rank），prefetch/reduce 共用。
        src_n: [N] int32 零占位（vtopk-only 快路径不计算）。
        vtopk: [S, K] int32 虚拟专家 ID（扩展空间 2E，供 moe_ep dispatch 路由）。
    """

    dst_n: torch.Tensor
    cu_seqlens: torch.Tensor
    experts_to_copy: torch.Tensor
    src_n: torch.Tensor
    vtopk: torch.Tensor


def moonep_plan(context, tokens_per_expert, topk_experts_sk):
    """规划入口。

    Args:
        context: MoonEP 通信上下文（见 moonep_context.py）。
        tokens_per_expert: [E] int32，本 rank 各专家的 token 计数。
        topk_experts_sk: [S, K] int32，本 rank 的 top-k 专家索引。

    Returns:
        MoonepPlan（NamedTuple，可按 5-tuple 解包）：
        dst_n[N] / src_n[N] 为零占位；cu_seqlens[2*epn]、experts_to_copy[R,epn]
        与 vtopk[S,K] 由 kernel 全量产出。

    Notes:
        - 返回路径零同步：溢出与布局不变量延迟到下一个 moonep 算子尾部校验。
        - 形状约束：E <= 1024、R <= MAX_R、E % R == 0；各 rank 的 N=S*K 相同，
          tokens_per_expert 与 clamp 后的 topk 一致，且 R*N 不超过 int32 上限。
        - UB 约束：单 launch 全部声明按 32B 对齐后的保守总量不超过 256KiB；
          超限在入口报错，避免进入 kernel 编译后才发生资源失败。
        - 规划结果可跨调用、跨前反向复用。
    """

    if tokens_per_expert.dtype != torch.int32:
        raise TypeError(
            _moonep_error(
                f"tokens_per_expert must be int32 (bincount defaults to int64, need .to(torch.int32)): got {tokens_per_expert.dtype}",
                "bincount returns int64 by default; call .to(torch.int32) on tokens_per_expert before dispatch()/moonep_plan()",
            ),
        )
    if topk_experts_sk.dtype != torch.int32:
        raise TypeError(
            _moonep_error(
                f"topk_experts_sk must be int32 (topk defaults to int64, need .to(torch.int32)): got {topk_experts_sk.dtype}",
                "topk returns int64 by default; call .to(torch.int32) on topk_experts_sk before dispatch()/moonep_plan()",
            ),
        )
    transport = str(context.effective_comm_model).strip().upper()
    if transport not in URMA_TRANSPORTS:
        raise ValueError(f"single-launch plan does not support transport {transport}")
    if transport in ("CLOS_ONLY", "CLOS_FULLMESH_DUALPLANE") and context.rank_size > 1:
        # 批路径的 urma_ctx_open 仅支持共享单连接（ctx.urmaConnection），与
        # 逐 peer 表 / 分组兜底形态（connectionTable）不兼容；FULLMESH_ONLY
        # 走 _exchange_put_pair，不受此限制。
        shared_form = (
            context.connection_table is None
            and len(context.urma_connections or ()) == 1
        )
        if not shared_form:
            raise RuntimeError(
                "URMA 形态仅支持共享单连接建连（ctx.urmaConnection "
                "承载全部 peers）；当前建连为分组兜底形态——请确认共享建连成功"
            )
    cur_stream = sync_transport_stream(context)  # 跨流护栏（握手状态机要求调用按序）
    world_size = context.rank_size
    # 硬约束：dem_all 固定为 [MAX_R,MAX_E]，MAX_R=128 时交换区为 512KB。
    if world_size > MAX_R:
        raise RuntimeError(
            f"EP 组规模 {world_size} 超过 MAX_R={MAX_R}（固定 dem_all 交换区上限）"
        )
    num_tokens, top_k = topk_experts_sk.shape
    num_experts = tokens_per_expert.shape[0]
    if num_experts % world_size != 0:
        raise ValueError(f"E={num_experts} 不能被 R={world_size} 整除")
    if num_experts > MAX_E:
        raise ValueError(f"E={num_experts} 超过 v1 上限 MAX_E={MAX_E}")
    epn = num_experts // world_size
    num_rows = num_tokens * top_k  # 末块可不足一个 chunk，由下方补齐
    if num_experts < 1 or num_rows < 1:
        raise ValueError(
            f"plan requires E>0 and N=S*K>0, got E={num_experts}, S={num_tokens}, K={top_k}"
        )
    global_rows = world_size * num_rows
    if global_rows > 0x7FFFFFFF:
        raise ValueError(
            f"全局 token 数 R*N={global_rows} 超过 int32 上限；"
            "planner 的全局计数/前缀使用 int32，请减小单 rank N 或 EP 规模"
        )
    # 打包表标记与 Buffer、prefetch、reduce 共用：Buffer 已在构造期建表时不再重建。
    with _PLAN_LOCK:
        if world_size > 1 and not getattr(context, "pack_tables_valid", False):
            launch_urma_pack_tables(context.ctx_tensor, world_size)
            context.pack_tables_valid = True
    block_limit = resident_blocks(_MAX_PLAN_BLOCKS)
    ub_need = _plan_ub_bytes(
        world_size,
        num_experts,
        num_rows,
        block_limit,
        transport,
    )
    if ub_need > _PLAN_UB_BUDGET:
        raise ValueError(
            f"plan 单 launch 的保守 UB 需求 {ub_need}B 超过 {_PLAN_UB_BUDGET}B："
            f"R={world_size}, E={num_experts}, N={num_rows}, "
            f"transport={context.effective_comm_model}"
        )
    topk_flat = topk_experts_sk.reshape(-1)
    topk_safe = topk_flat.clamp(0, num_experts - 1)
    bad_topk = (topk_safe != topk_flat).any()
    # kernel 按整块读写 topk：N 不是 chunk 整数倍时，把输入补齐到整块。
    chunk, padded_chunks, _ = _plan_chunking(num_rows, block_limit)
    padded_rows = chunk * padded_chunks
    if padded_rows != num_rows:
        topk_padded = torch.zeros(padded_rows, dtype=torch.int32, device="npu")
        topk_padded[:num_rows].copy_(topk_safe)
        topk_safe = topk_padded
    dims = _PlanDims(num_tokens, top_k, num_experts, world_size)

    dst_n = _zero_placeholder(num_rows)
    # 三份输出共享一次分配；kernel 全量覆写，empty 即可
    cu_elems = _SLOTS_PER_RANK * epn
    etc_elems = world_size * epn
    gm_io = torch.empty(
        cu_elems + etc_elems + padded_rows, dtype=torch.int32, device="npu"
    )
    cu_seqlens = gm_io[:cu_elems]
    etc_end = cu_elems + etc_elems
    experts_to_copy = gm_io[cu_elems:etc_end].view(world_size, epn)
    src_n = _zero_placeholder(num_rows)
    vtopk = gm_io[etc_end : etc_end + num_rows].view(num_tokens, top_k)
    # epoch 为全算子共用的单调计数器，避免不同算子的通知相互混淆
    gm_flag = next_barrier_epoch(context)
    # workspace 按 experts_to_copy 身份多槽缓存：多层交错执行时各次 plan 持有
    # 独立的 gm_ws，reduce_grad 依此定位对应槽并直读 order/rep_slot。
    # 槽持弱引用，仅回收 experts_to_copy 已释放的槽。
    etc_key = (id(experts_to_copy), experts_to_copy._version)
    ws_slots = getattr(context, "plan_ws_slots", None)
    if ws_slots is None:
        ws_slots = {}
        context.plan_ws_slots = ws_slots
    ws_entry = ws_slots.get(etc_key)
    if ws_entry is not None and ws_entry[4]() is not experts_to_copy:
        ws_slots.pop(etc_key, None)
        ws_entry = None
    if ws_entry is None:
        ws_layout = _ws_layout(
            dims.world_size,
            dims.num_experts,
            _plan_blocks(num_rows, dims.num_experts, block_limit).num_chunks,
        )
        # 所有被读取的元素均在读取前写入，无效区域不初始化，省去清零。
        gm_ws = torch.empty(ws_layout["total"], dtype=torch.int32, device="npu")
        ws_entry = (
            dims,
            gm_ws,
            ws_layout["order"],
            ws_layout["rep_slot"],
            weakref.ref(experts_to_copy),
        )
        ws_slots[etc_key] = ws_entry
        if len(ws_slots) > _PLAN_WS_SLOTS:
            for stale_key in list(ws_slots):
                if len(ws_slots) <= _PLAN_WS_SLOTS:
                    break
                if ws_slots[stale_key][4]() is None:
                    ws_slots.pop(stale_key)
    gm_ws = ws_entry[1]
    # Count/Assign 只消费本 rank 的行，直接传 [S,K] 展平视图
    _get_plan_program(
        dims.num_tokens,
        dims.top_k,
        dims.num_experts,
        dims.world_size,
        block_limit,
        transport=context.effective_comm_model,
    )(
        tokens_per_expert,
        gm_flag,
        gm_ws,
        topk_safe,
        gm_io,
        context.ctx_tensor,
    )
    # 跨流护栏 fork 点：只等我方算子，不等主流尾部
    record_transport_event(context, stream=cur_stream)
    # 先结算上一轮的延迟溢出检查；本轮结果延迟到下一个算子校验，
    # 返回路径零同步。
    check_pending_overflow(context)
    context.pending_overflow = (cu_seqlens, num_rows, bad_topk)
    arm_pending_overflow_probe(context, cu_seqlens, bad_topk, cur_stream)
    context.last_plan_shape = (num_tokens, top_k)  # 供 prefetch/reduce 的调用顺序守卫
    context.reduce_copy_plan_token += 1
    return MoonepPlan(dst_n, cu_seqlens, experts_to_copy, src_n, vtopk)
