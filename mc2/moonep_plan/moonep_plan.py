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
    vtopk[S,K]                  虚拟专家 id（扩展空间 2E）

约束：E <= 1024、R <= MAX_R（128）、E % R == 0；N = S*K 任意规模。

通信形态：``CLOS_ONLY`` 走共享单连接批路径；``FULLMESH_ONLY`` 走
fullmesh-only 逐 peer 连接路径（`_exchange_put_pair`），用于无共享
全覆盖层的机型。

plan 固定分两个 launch（块角色由 block_idx 决定）：

    阶段 0  交换计数 + 贪心均衡 + 副本清单/段查找表
    阶段 1  token 落位
"""

import os
import threading
import weakref
from typing import NamedTuple

import cannbotdsl
import torch

try:
    from cannbotdsl import aot
except ImportError:
    aot = None

from cannbotdsl import Constexpr, TensorSpec, dtypes
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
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
from cannbotdsl.tensor import (
    MemLoc,
    from_tensor,
    make_layout,
    make_pointer,
    make_tensor,
    tile_slice,
)
from cannbotdsl.types.datastruct import StructRef
from moonep_context import (
    DEM_ALL_OFF,
    HEAP_BASE,
    MAX_E,
    MAX_R,
    arm_pending_overflow_probe,
    check_pending_overflow,
    record_transport_event,
    resident_blocks,
    sync_transport_stream,
)
from moonep_layout import NOTIFY_STRIDE
from moonep_epoch import (
    epoch_slot_advance,
    next_barrier_epoch,
    spin_u32_ge,
    tensor_address,
)
from moonep_comm import (
    MoonepCommCtx,
    URMA_FLAG_FINAL,
    URMA_FLAG_INNER,
    check_urma_block_limit,
    make_urma_pack_table,
    make_wqe_rb,
    urma_ctx_open,
    urma_drain_cover,
    urma_fill_write,
    urma_flush,
    urma_mesh_open,
    urma_pack_mesh_peers,
    urma_pack_peers,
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
_CHUNK_MIN = 128  # chunk 下限（token/块），再小则每块 O(E) 重建占比过高
_VF_SAFE_CHUNK = 1024
_MAX_PLAN_CHUNK = 1024
# plan 只在 R/transport 上特化；E/N/chunk 由运行期 spec 决定。
# AOT 只烘焙 2 的幂 R；其余 R 仍走 JIT/静态编译。
PLAN_RANKS = (2, 4, 8, 16, 32, 64, 128)
URMA_TRANSPORTS = ("CLOS_ONLY", "FULLMESH_ONLY")
_PLAN_UB_BUDGET = 192 * 1024
_MAX_PLAN_UB_ELEMENTS = _PLAN_UB_BUDGET // 8


def _plan_matrix_expert_capacity(rank_size):
    # 逻辑 R*E 仍受 192 KiB 约束；物理行跨度对齐到 16 元素以满足 DMA。
    rank_size = int(rank_size)
    unaligned = _MAX_PLAN_UB_ELEMENTS // rank_size
    return min(MAX_E, ((unaligned + 15) // 16) * 16)


def _plan_matrix_buffer(rows, cols):
    # 物理形状与跨度均为编译期常量；运行期 E 只限定有效 tile。
    return Buffer(MemLoc.UB, dtypes.int32, make_layout((int(rows), int(cols))))


# 向量粒度（2048-bit 向量）
_I32_LANES = 64  # int32 lanes（Assign 冷专家路径步长）
_HISTOGRAM_U8_LANES = 256  # uint8 lanes（Count 向量路径步长）
_HISTOGRAM_BINS_PER_VL = 128  # uint16 直方图 bins/向量
_HISTOGRAM_MAX_CHUNK = 1 << 16
_HISTOGRAM_SENTINEL = -(1 << 24)  # b3=0xFF 的 int32 表示
_WARP_SIZE = 32
_PLAN_INIT_THREADS = _WARP_SIZE
_PFX_THREADS = _WARP_SIZE  # Pfx 每 block 最大 SIMT 线程数
_ASSIGN_INIT_THREADS = _WARP_SIZE  # Assign 前导最大 SIMT 线程数
_PLAN_STAGE_SYNC_FLAG = 0  # phase 0 全局会合使用的 BlockSync flag ID

# 贪心的极值哨兵
_GREEDY_NEG_INF = -(1 << 30)
_GREEDY_POS_INF = 1 << 30

# 段序 order：0=非服务 rank，1=home，>=2=副本（按创建顺序）
_ORDER_UNSERVED = 0
_ORDER_HOME = 1
_ORDER_FIRST_REPLICA = 2
_VID_HOT = -1  # 热专家标记（需走 pcnt/ord 段查找）

_INT32_BYTES = 4  # int32 字节宽（计数换算与字节偏移共用）
_SLOTS_PER_RANK = 2  # 每 rank 两组槽位：本地专家 + 预取副本
_WS_ALIGN = 16  # workspace 每段按 16 元素（64B）对齐
_PLAN_WS_SLOTS = 8  # per-plan workspace 多槽 LRU 上限（覆盖多层交错）


# ---------------------------------------------------------------------------
# 纯整数原语
# ---------------------------------------------------------------------------
def ceil_div(x, y):
    """向上取整除法。"""
    return (x + y - 1) // y


def _flat_i32_tensor(tensor):
    # 在 vf 外建立零拷贝扁平视图，避免 vf 内做 layout/地址操作。
    numel = 1
    for dim in tensor.shape:
        numel = numel * dim
    return from_tensor(
        tensor,
        layout=make_layout((numel,)),
    )


def _flatten_plan_views(views):
    return _PlanViews(
        dem=_flat_i32_tensor(views.dem),
        rem=_flat_i32_tensor(views.rem),
        order=_flat_i32_tensor(views.order),
        counts=_flat_i32_tensor(views.counts),
        pcnt=_flat_i32_tensor(views.pcnt),
        vid=_flat_i32_tensor(views.vid),
        ord_rank=_flat_i32_tensor(views.ord_rank),
        ord_end=_flat_i32_tensor(views.ord_end),
        rep_slot=_flat_i32_tensor(views.rep_slot),
        rhome=_flat_i32_tensor(views.rhome),
    )


def _i32_ptr(tensor, index):
    # 用扁平 GM 地址替代 ptr((x, y))，后者依赖动态 2D 跨度。
    return tensor.ptr((dtypes.int64(index),))


def _dynamic_tile(*shape):
    # 为动态 tile 提供对齐声明，规避静态 leaf 限制。
    return cannbotdsl.make_tiler(shape, alignment=tuple(1 for _ in shape))


def align_up(x, alignment):
    """向上对齐到 alignment 的整数倍。"""
    return ceil_div(x, alignment) * alignment


def ceil_pow2(x):
    """不小于 x 的最小 2 的幂。"""
    return 1 << max(x - 1, 0).bit_length()


# ---------------------------------------------------------------------------
# 运行期状态
# ---------------------------------------------------------------------------
_RANK_SIZE = 1  # 组内 R（编译锁内写入，参与编译缓存键）


# ---------------------------------------------------------------------------
# plan 单 kernel：跨卡交换、规划与 token 落位
# ---------------------------------------------------------------------------
@kernel
class _PlanKernel:
    """plan kernel：跨卡交换 → 贪心均衡 → 表生成 → token 落位.

    每 launch 处理一个阶段；需要全阶段会合时使用跨核 BlockSync。
    """

    def __init__(
        self,
        rank_size,
        num_experts,
        num_rows,
        num_chunks,
        token_blocks,
        pfx_blocks,
        phase,
        transport,
        *,
        chunk=None,
    ):
        """绑定静态形状参数；动态 plan 的 chunk 数经运行期参数传入。"""
        self._phase = int(phase)
        self._rank_size = int(rank_size)
        self._num_experts = int(num_experts)
        self._epn = self._num_experts // self._rank_size
        if chunk is None:
            self._chunk = int(num_rows) // int(num_chunks)
            self._num_chunks = int(num_chunks)
            self._token_blocks = int(token_blocks)
        else:
            self._chunk = int(chunk)
            self._num_chunks = num_chunks
            self._token_blocks = token_blocks
        self._pfx_blocks = int(pfx_blocks)
        # 通信模型（编译期常量——"CLOS_ONLY" = 共享单连接批路径形态位；
        # "FULLMESH_ONLY" = fullmesh-only 逐 peer 连接形态位）。
        # CLOS_FULLMESH_DUALPLANE 同走共享批路径主平面（mesh 第二平面
        # 为增强面，跨机 peer 恒走共享平面）——与 CLOS_ONLY 同分支。
        normalized_transport = str(transport).strip().upper()
        self._urma = normalized_transport in (
            "CLOS_ONLY",
            "FULLMESH_ONLY",
            "CLOS_FULLMESH_DUALPLANE",
        )
        self._urma_pair = normalized_transport == "FULLMESH_ONLY"

    def __call__(
        self,
        gm_tpe,
        gm_flag,
        gm_ws,
        gm_topk,
        gm_io,
        ctx: StructRef[MoonepCommCtx],
        runtime_chunk,
        runtime_num_chunks,
        runtime_token_blocks,
        runtime_pfx_blocks,
    ):
        """按 launch phase 分派交换、规划、表生成与落位。"""
        self._chunk = runtime_chunk
        self._num_chunks = runtime_num_chunks
        self._token_blocks = runtime_token_blocks
        self._num_experts = gm_tpe.shape[0]
        self._epn = self._num_experts // self._rank_size
        self._pfx_blocks = runtime_pfx_blocks
        rank_size, num_experts = self._rank_size, self._num_experts
        epn = self._epn
        views = _bind_plan_views(gm_ws, rank_size, num_experts, self._num_chunks)
        flat_views = _flatten_plan_views(views)
        # 三份输出共用一块 io：cu [2epn] | copy_list [R,epn] | vtopk [N]
        cu_elems = _SLOTS_PER_RANK * epn
        etc_end = cu_elems + rank_size * epn
        gm_cu = gm_io[0:cu_elems,]
        gm_copy_list = gm_io[cu_elems:etc_end,].view(rank_size, epn)
        vtopk_end = etc_end + self._chunk * self._num_chunks
        gm_vtopk = gm_io[etc_end:vtopk_end,]
        block_id = get_block_idx()
        # epoch 双槽预推进：block 0 把下一调值（本调值 +1）写配偶槽，
        # 下一调取号读该值（本调值 host 侧零设备写）；同调两 launch 各自
        # block 0 幂等写同值，本槽本调无人写。
        if block_id == (dtypes.int64(0)):
            epoch_slot_advance(ctx, gm_flag)
        ub_demand = _plan_matrix_buffer(
            rank_size, _plan_matrix_expert_capacity(rank_size)
        )

        if const_expr(self._phase == 0) and block_id < dtypes.int64(rank_size):
            self._exchange_put_peer(ctx, gm_tpe, gm_flag, block_id)
        if const_expr(self._phase == 0) and block_id == (dtypes.int64(0)):
            self._exchange(ctx, gm_tpe, gm_flag, views.dem, ub_demand)
        if const_expr(self._phase == 0) and block_id < dtypes.int64(self._token_blocks):
            self._count(block_id, gm_topk, views.counts)

        if const_expr(self._phase == 0) and block_id == (dtypes.int64(0)):
            self._greedy_all(ctx, ub_demand, views, gm_cu)

        if const_expr(self._phase == 0):
            # Greedy 通过 mem_copy 写 rem/order/rhome，Tables 依赖这些写入；
            # 先 flush 本 block 的 MTE/V 写，再做跨 block 会合。
            vec_pipe_barrier(PIPE.ALL)
            sync = BlockSync("all_vec_to_vec", flag_id=_PLAN_STAGE_SYNC_FLAG)
            sync.arrive(PIPE.V)
            sync.wait(PIPE.V)
            # 消费者侧同样拦住 MTE2/SIMT 读取，确保 wait 后先看到 producer 的写入。
            vec_pipe_barrier(PIPE.ALL)

        # ---- 阶段 0：Tables / Pfx（依赖本阶段贪心结果） ----
        num_blocks = get_block_num()
        if const_expr(self._phase == 0):
            self._tables_loop(block_id, num_blocks, views, gm_copy_list)
        if const_expr(self._phase == 0) and block_id < dtypes.int64(self._pfx_blocks):
            self._pfx(ctx, block_id, flat_views)

        # ---- 阶段 1：token 落位 ----
        if const_expr(self._phase == 1) and block_id < dtypes.int64(self._token_blocks):
            self._assign(block_id, gm_topk, gm_vtopk, views)

    # ---- 阶段 0：Exchange（单 block 通信） ----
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

        ub_tpe = Buffer(MemLoc.UB, dtypes.int32, make_layout((1, MAX_E)))
        mem_copy(
            tile_slice(ub_tpe, _dynamic_tile(1, num_experts), (0, 0)),
            gm_tpe.view(1, num_experts),
        )
        mem_copy(
            tile_slice(dem_all, _dynamic_tile(1, num_experts), (my_rank, 0)),
            tile_slice(ub_tpe, _dynamic_tile(1, num_experts), (0, 0)),
        )
        # 本地行写（MTE 写管）落定后再进标量自旋——自旋只观测对端旗标，
        # 不等 MTE 管完成；跨管序下后续 dem 全矩阵读（MTE2）可越过未
        # 落地的本地行写，greedy 读到本 rank 行的陈旧零值（dem 总量缺
        # 一行 → 平衡负载 N×(R-1)/R，副本槽溢出守卫触发）。全管栅栏
        # 封住写读跨管序。
        vec_pipe_barrier(PIPE.ALL)
        # 收齐：全部对端到达槽 ≥ epoch（tpe 行落地证明）
        for p in cannbotdsl.range(world_size):
            if dtypes.uint64(p) != my_rank_u64:
                spin_u32_ge(
                    ctx,
                    dtypes.uint64(p) * dtypes.uint64(NOTIFY_STRIDE),
                    epoch,
                )
        ub_demand_valid = tile_slice(
            ub_demand, _dynamic_tile(world_size, num_experts), (0, 0)
        )
        mem_copy(
            ub_demand_valid,
            tile_slice(dem_all, _dynamic_tile(world_size, num_experts), (0, 0)),
        )
        mem_copy(gm_dem, ub_demand_valid)

    @jit
    def _exchange_put_peer(self, ctx, gm_tpe, gm_flag, block_id):
        """块并行发射 tpe 行 + 哨兵：按实际块数跨步覆盖全部 peer（B<R 安全）。"""
        if const_expr(self._urma and not self._urma_pair):
            self._exchange_put_batch(ctx, gm_tpe, gm_flag, block_id)
        else:
            self._exchange_put_pair(ctx, gm_tpe, gm_flag, block_id)

    @jit
    def _exchange_put_pair(self, ctx, gm_tpe, gm_flag, block_id):
        """per-pair 连接形态发射（FULLMESH_ONLY）：每分管 peer 经其单 peer
        连接连发两笔 Write WQE——tpe 行在前（INNER）、4B epoch 哨兵在后
        （FINAL——Strong+compOrder+fence+CQE：同 SQ 引擎内保序，哨兵落地
        即 tpe 行落地），单次 flush + 批覆盖 drain 收口 + head 写回 GM。"""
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
        urma_pack_mesh_peers(ctx, mesh_pack_table, world_size)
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
    def _exchange_put_batch(self, ctx, gm_tpe, gm_flag, block_id):
        """共享单连接批发射（urmaConnection 形态）：tpe 行 + 4B epoch flag。

        每 peer 两笔 WQE（tpe 表笔 INNER + flag 笔 FINAL）+ 逐 peer
        flush + 单 CQE 批覆盖 drain（sq_tail 跳到该 peer 批末 head）。
        flag 笔一律 FINAL（Strong+compOrder+fence+CQE）：接收侧 spin 见
        flag 即该 peer 同 SQ 前序的 tpe 行写已全局可见——Relax 旗标无
        fence，接收侧可见 flag 而行写仍在途（dem 缺行 → 贪心/落位连锁
        丢行）。head GM 由本函数写回——fill/submit 不落 head，跨
        launch 的 urma_ctx_open 续读 head 依赖该写回。
        """
        world_size, num_experts = self._rank_size, self._num_experts
        my_rank_u64 = dtypes.uint64(ctx.rankId)
        if world_size > 1:
            jq, head, cq_tail, sq_tail = urma_ctx_open(ctx)
            pack_table = make_urma_pack_table()
            urma_pack_peers(ctx, pack_table, world_size)
            wqe_rb = make_wqe_rb()
            tpe_addr = tensor_address(gm_tpe)
            epoch_addr = tensor_address(gm_flag)
            tpe_off = dtypes.uint64(
                HEAP_BASE + DEM_ALL_OFF
            ) + my_rank_u64 * dtypes.uint64(MAX_E * _INT32_BYTES)
            flag_off = my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE)
            tpe_bytes = num_experts * _INT32_BYTES
            num_blocks = get_block_num()
            head_start = head
            for peer in cannbotdsl.range(
                dtypes.int64(block_id), dtypes.int64(world_size), num_blocks
            ):
                if dtypes.uint64(peer) != my_rank_u64:
                    wqe = wqe_rb.next_write()
                    slot_head = head
                    head = urma_fill_write(
                        wqe,
                        pack_table,
                        peer,
                        tpe_off,
                        tpe_addr,
                        tpe_bytes,
                        head,
                        jq,
                        URMA_FLAG_INNER,
                    )
                    urma_submit(jq, wqe, slot_head)
                    wqe = wqe_rb.next_write()
                    slot_head = head
                    head = urma_fill_write(
                        wqe,
                        pack_table,
                        peer,
                        flag_off,
                        epoch_addr,
                        4,
                        head,
                        jq,
                        URMA_FLAG_FINAL,
                    )
                    urma_submit(jq, wqe, slot_head)
                    # 逐 peer 收口：flag 的 Strong+fence 保证接收侧见 flag
                    # 时该 peer 的 tpe 行已全局可见；单 CQE 批覆盖回收
                    urma_flush(jq[4], head)
                    cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
            if head != head_start:
                cannbotdsl.scalar.vec_store_bypass(jq[3].ptr(0), head)

    # ---- 阶段 0：Count ----
    @jit
    def _count(self, block_id, gm_topk, gm_counts):
        """按 chunk 并行统计 per-expert token 数。"""
        num_experts, chunk, num_chunks, token_blocks = (
            self._num_experts,
            self._chunk,
            self._num_chunks,
            self._token_blocks,
        )
        num_hist_groups = ceil_div(num_experts, _HISTOGRAM_U8_LANES)
        use_vec = chunk % _HISTOGRAM_U8_LANES == 0 and chunk < _HISTOGRAM_MAX_CHUNK

        for k in cannbotdsl.range(num_chunks // token_blocks):
            chunk_id = block_id + k * token_blocks
            if use_vec:
                self._count_vec(chunk_id, num_hist_groups, gm_topk, gm_counts)
            else:
                self._count_scalar(chunk_id, gm_topk, gm_counts)

    @jit
    def _count_vec(self, chunk_id, num_hist_groups, gm_topk, gm_counts):
        """向量直方图路径（uint8 打包 + 双 bin）。"""
        num_experts, chunk = self._num_experts, self._chunk
        ub_topk = Buffer(MemLoc.UB, dtypes.int32, make_layout((_MAX_PLAN_CHUNK,)))
        ub_hist = Buffer(MemLoc.UB, dtypes.int32, make_layout((MAX_E,)))
        mem_copy(
            tile_slice(ub_topk, _dynamic_tile(chunk), (0,)),
            tile_slice(gm_topk, _dynamic_tile(chunk), (chunk_id,)),
        )
        with vf(mode="simd"):
            bmask = full_mask(32)
            sentinel = vdups(
                dtypes.int32(_HISTOGRAM_SENTINEL), dtypes.int32, mask=bmask
            )
            for boff in cannbotdsl.range(0, chunk, _I32_LANES):
                topk_vec = vload(ub_topk, boff)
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
            tile_slice(gm_counts, _dynamic_tile(1, num_experts), (chunk_id, 0)),
            tile_slice(ub_hist.view(1, MAX_E), _dynamic_tile(1, num_experts), (0, 0)),
        )

    @jit
    def _count_scalar(self, chunk_id, gm_topk, gm_counts):
        """标量回退路径（chunk 非 256 倍数或过大时）。"""
        num_experts, chunk = self._num_experts, self._chunk
        ub_topk = Buffer(MemLoc.UB, dtypes.int32, make_layout((_MAX_PLAN_CHUNK,)))
        ub_cnt = Buffer(MemLoc.UB, dtypes.int32, make_layout((MAX_E,)))
        with vf(mode="simt", thread=1):
            for e in cannbotdsl.range(num_experts):
                ub_cnt[dtypes.int64(e)] = dtypes.int32(0)
        mem_copy(
            tile_slice(ub_topk, _dynamic_tile(chunk), (0,)),
            tile_slice(gm_topk, _dynamic_tile(chunk), (chunk_id,)),
        )
        with vf(mode="simt", thread=1):
            for i in cannbotdsl.range(chunk):
                e = ub_topk[dtypes.int64(i)]
                ub_cnt[e] = ub_cnt[e] + dtypes.int32(1)
        mem_copy(
            tile_slice(gm_counts, _dynamic_tile(1, num_experts), (chunk_id, 0)),
            tile_slice(ub_cnt.view(1, MAX_E), _dynamic_tile(1, num_experts), (0, 0)),
        )

    @jit
    def _greedy_all(self, ctx, ub_demand, views, gm_cu):
        """demand 矩阵 → rem/order 分配 + cu + 冷专家 vid。"""
        world_size, num_experts = self._rank_size, self._num_experts
        epn = self._epn
        # ub_demand 读出后复用为 rem（控制 UB 峰值）
        expert_capacity = _plan_matrix_expert_capacity(world_size)
        ub_rem = ub_demand.view(expert_capacity, world_size)
        ub_order = _plan_matrix_buffer(expert_capacity, world_size)
        ub_served = Buffer(MemLoc.UB, dtypes.int32, make_layout((MAX_E,)))
        ub_loads = Buffer(MemLoc.UB, dtypes.int32, make_layout((MAX_R,)))
        ub_rhome = Buffer(MemLoc.UB, dtypes.int32, make_layout((MAX_R,)))
        ub_aux = Buffer(MemLoc.UB, dtypes.int32, make_layout((MAX_E,)))
        # cu 与 vid 生命周期重叠，不能别名复用（否则 vid 写进 cu）
        ub_cu = Buffer(MemLoc.UB, dtypes.int32, make_layout((2 * MAX_E,)))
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
            for e in cannbotdsl.range(thread_id, num_experts, num_threads):
                home_rank = e // epn
                for r in cannbotdsl.range(world_size):
                    ub_rem[dtypes.int64(e), dtypes.int64(r)] = dtypes.int32(0)
                    ub_order[dtypes.int64(e), dtypes.int64(r)] = _ORDER_UNSERVED
                ub_rem[dtypes.int64(e), home_rank] = ub_aux[dtypes.int64(e)]
                ub_order[dtypes.int64(e), home_rank] = _ORDER_HOME
                ub_served[dtypes.int64(e)] = dtypes.int32(1)
            simt.syncthreads()
            for r in cannbotdsl.range(thread_id, world_size, num_threads):
                if epn == 1:
                    # epn=1 时内层 range 恰为单次迭代，会被 canonicalize
                    # 折叠成直写；事件从内层循环移到外层后
                    # verify-target-buffer-sync 会误报控制路径变更
                    # （R=E 形态）。trace 期直接发射直写形态。
                    ub_loads[dtypes.int64(r)] = ub_aux[dtypes.int64(r)]
                else:
                    load = dtypes.int32(0)
                    for e in cannbotdsl.range(r * epn, (r + 1) * epn):
                        load = load + ub_aux[dtypes.int64(e)]
                    ub_loads[dtypes.int64(r)] = load
                ub_rhome[dtypes.int64(r)] = dtypes.int32(-1)
            simt.syncthreads()
            if thread_id < _WARP_SIZE:
                lane = simt.lane_idx()
                cap = dtypes.int32(0)
                for j in cannbotdsl.range((world_size + _WARP_SIZE - 1) // _WARP_SIZE):
                    k = lane + j * _WARP_SIZE
                    v = dtypes.int32(0)
                    if k < world_size:
                        v = ub_loads[dtypes.int64(k)]
                    cap = cap + simt.reduce_add(v)
                cap = cap // world_size
                for _ in cannbotdsl.range(world_size):
                    src_r, max_load = self._warp_extreme_idx(
                        ub_loads, world_size, lane, True
                    )
                    if max_load > cap:
                        dst_r, min_load = self._warp_min_source_idx(
                            ub_loads, ub_rhome, src_r, world_size, lane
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
                            ub_loads[dtypes.int64(dst_r)] = cap
                        simt.syncthreads()
                if lane == 0:
                    self._fill_cu_seqlens(my_rank, ub_rem, ub_order, ub_rhome, ub_cu)
            simt.syncthreads()
            # ub_aux 复用为 vid 表：热专家 -1，冷专家直接给出虚拟 id
            for e in cannbotdsl.range(thread_id, num_experts, num_threads):
                home_rank = e // epn
                if ub_served[dtypes.int64(e)] > dtypes.int32(1):
                    ub_aux[dtypes.int64(e)] = _VID_HOT
                else:
                    ub_aux[dtypes.int64(e)] = dtypes.int32(
                        home_rank * (_SLOTS_PER_RANK * epn) + (e % epn)
                    )
            simt.syncthreads()
        mem_copy(
            views.rem,
            tile_slice(ub_rem, _dynamic_tile(num_experts, world_size), (0, 0)),
        )
        mem_copy(
            views.order,
            tile_slice(ub_order, _dynamic_tile(num_experts, world_size), (0, 0)),
        )
        mem_copy(views.rhome, tile_slice(ub_rhome, _dynamic_tile(world_size), (0,)))
        mem_copy(views.vid, tile_slice(ub_aux, _dynamic_tile(num_experts), (0,)))
        mem_copy(gm_cu, tile_slice(ub_cu, _dynamic_tile(_SLOTS_PER_RANK * epn), (0,)))

    @jit
    def _warp_extreme_idx(self, ub_values, num_values, lane, maximize):
        """warp 归约极值，并列取最小下标（maximize 选 True/False 对应 max/min）。"""
        best = dtypes.int32(_GREEDY_NEG_INF if maximize else _GREEDY_POS_INF)
        idx = dtypes.int32(0)
        pad = dtypes.int32(_GREEDY_NEG_INF if maximize else _GREEDY_POS_INF)
        for j in cannbotdsl.range((num_values + _WARP_SIZE - 1) // _WARP_SIZE):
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
    def _warp_min_source_idx(self, ub_loads, ub_rhome, src_r, world_size, lane):
        """选择与源 rank 兼容的最轻目标 rank。"""
        best = dtypes.int32(_GREEDY_POS_INF)
        idx = dtypes.int32(-1)
        for j in cannbotdsl.range((world_size + _WARP_SIZE - 1) // _WARP_SIZE):
            k = lane + j * _WARP_SIZE
            value = dtypes.int32(_GREEDY_POS_INF)
            if k < world_size:
                source = ub_rhome[dtypes.int64(k)]
                if source < dtypes.int32(0) or source == src_r:
                    value = ub_loads[dtypes.int64(k)]
            round_best = simt.reduce_min(value)
            candidate = dtypes.int32(world_size)
            if k < world_size and value == round_best:
                candidate = k
            round_idx = simt.reduce_min(candidate)
            if round_best < best:
                best = round_best
                idx = round_idx
        if best == dtypes.int32(_GREEDY_POS_INF):
            idx = src_r
            best = ub_loads[dtypes.int64(src_r)]
        return idx, best

    @jit
    def _greedy_round_warp(
        self, ub_rem, ub_order, ub_served, ub_rhome, src_r, dst_r, min_load, cap, lane
    ):
        """一轮 src→dst 搬移；专家 e 的 rem/order/served 由 e%32 号 lane 独占，
        跨 lane 只经 warp 归约，内层无需栅栏。"""
        epn = self._epn
        move = cap - min_load
        moved = dtypes.int32(0)
        # 属主对齐起点：本 lane 持有的本地专家 i 满足 i ≡ lane - src*epn (mod 32)
        i_start = (lane + dtypes.int32(32) - (src_r * epn) % dtypes.int32(32)) % (
            dtypes.int32(32)
        )
        for _ in cannbotdsl.range(epn):
            if move > dtypes.int32(0):
                best = dtypes.int32(0)
                idx = dtypes.int32(-1)
                for i in cannbotdsl.range(i_start, epn, dtypes.int32(32)):
                    v = ub_rem[dtypes.int64(src_r * epn + i), dtypes.int64(src_r)]
                    if v > best:
                        best = v
                        idx = i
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
                    if lane == e_best % dtypes.int32(32):
                        if ub_order[dtypes.int64(e_best), dtypes.int64(dst_r)] == (
                            _ORDER_UNSERVED
                        ):
                            ub_served[dtypes.int64(e_best)] = ub_served[
                                dtypes.int64(e_best)
                            ] + dtypes.int32(1)
                            ub_order[dtypes.int64(e_best), dtypes.int64(dst_r)] = (
                                ub_served[dtypes.int64(e_best)]
                            )
                        ub_rem[dtypes.int64(e_best), dtypes.int64(src_r)] = (
                            ub_rem[dtypes.int64(e_best), dtypes.int64(src_r)] - take
                        )
                        ub_rem[dtypes.int64(e_best), dtypes.int64(dst_r)] = (
                            ub_rem[dtypes.int64(e_best), dtypes.int64(dst_r)] + take
                        )
                    move = move - take
                    moved = moved + take
        # 仅在确有搬移时登记源 rank：零搬移轮写 rhome 会让清单漏掉实际副本。
        if lane == dtypes.int32(0) and moved > dtypes.int32(0):
            ub_rhome[dtypes.int64(dst_r)] = src_r
        return moved

    @jit
    def _fill_cu_seqlens(self, my_rank, ub_rem, ub_order, ub_rhome, ub_cu):
        """[2*epn] 槽位行数前缀和 → cu_seqlens；副本槽按源专家升序压缩。"""
        epn = self._epn
        src_rank = ub_rhome[dtypes.int64(my_rank)]
        for i in cannbotdsl.range(epn):
            ub_cu[dtypes.int64(i)] = ub_rem[
                dtypes.int64(my_rank * epn + i), dtypes.int64(my_rank)
            ]
        for i in cannbotdsl.range(epn):
            ub_cu[dtypes.int64(epn + i)] = dtypes.int32(0)
        if src_rank >= dtypes.int32(0):
            copy_cnt = dtypes.int32(0)
            for i in cannbotdsl.range(epn):
                e = src_rank * epn + i
                if (
                    ub_order[dtypes.int64(e), dtypes.int64(my_rank)]
                    >= _ORDER_FIRST_REPLICA
                ):
                    ub_cu[dtypes.int64(epn) + copy_cnt] = ub_rem[
                        dtypes.int64(e), dtypes.int64(my_rank)
                    ]
                    copy_cnt = copy_cnt + dtypes.int32(1)
        acc = dtypes.int32(0)
        for i in cannbotdsl.range(_SLOTS_PER_RANK * epn):
            acc = acc + ub_cu[dtypes.int64(i)]
            ub_cu[dtypes.int64(i)] = acc

    # ---- 阶段 0：Tables ----
    @jit
    def _tables_loop(self, block_id, num_blocks, views, gm_copy_list):
        """按块步进轮询处理 rank 行（R 可大于块数）。"""
        for r in cannbotdsl.range(block_id, self._rank_size, num_blocks):
            self._tables(r, views, gm_copy_list)

    def _tables(self, r, views, gm_copy_list):
        """生成 rank r 的副本槽映射与副本清单行。"""
        epn = self._epn
        flat_views = _flatten_plan_views(views)
        ub_rep_row = Buffer(MemLoc.UB, dtypes.int32, make_layout((1, MAX_E)))
        ub_copy_row = Buffer(MemLoc.UB, dtypes.int32, make_layout((1, MAX_E)))

        with vf(mode="simt", thread=1):
            self._fill_rep_copy(
                flat_views.order, flat_views.rhome, ub_rep_row, ub_copy_row, r, epn
            )
        mem_copy(
            tile_slice(views.rep_slot, _dynamic_tile(1, epn), (r, 0)),
            tile_slice(ub_rep_row, _dynamic_tile(1, epn), (0, 0)),
        )
        mem_copy(
            tile_slice(gm_copy_list, _dynamic_tile(1, epn), (r, 0)),
            tile_slice(ub_copy_row, _dynamic_tile(1, epn), (0, 0)),
        )

    @jit
    def _fill_rep_copy(self, gm_order, gm_rhome, ub_rep_row, ub_copy_row, r, epn):
        """压缩副本映射：rep_slot 行与 copy_list 行。"""
        for j in cannbotdsl.range(epn):
            ub_rep_row[dtypes.int64(0), dtypes.int64(j)] = dtypes.int32(0)
            ub_copy_row[dtypes.int64(0), dtypes.int64(j)] = dtypes.int32(-1)
        home = simt.l2cache_load(_i32_ptr(gm_rhome, r))
        if home >= dtypes.int32(0):
            copy_idx = dtypes.int32(0)
            for i in cannbotdsl.range(epn):
                e = home * epn + i
                order_seg = simt.l2cache_load(
                    _i32_ptr(gm_order, e * self._rank_size + r)
                )
                if order_seg >= _ORDER_FIRST_REPLICA:
                    ub_rep_row[dtypes.int64(0), dtypes.int64(i)] = copy_idx
                    ub_copy_row[dtypes.int64(0), copy_idx] = dtypes.int32(e)
                    copy_idx = copy_idx + dtypes.int32(1)

    # ---- 阶段 0：Pfx ----
    @jit
    def _pfx(self, ctx, block_id, views):
        """热专家的 chunk 前缀位置表与段查找表。"""
        num_experts = self._num_experts
        experts_per_block = num_experts // self._pfx_blocks
        expert_start = block_id * experts_per_block
        my_rank = dtypes.int32(ctx.rankId)  # 须在 vf 外读取

        # 每块最多 _PFX_THREADS 个线程；专家较少时按专家数截断。
        with vf(mode="simt", thread=_PFX_THREADS):
            thread_id = simt.thread_idx()[0]
            num_threads = simt.thread_dim()[0]
            for k in cannbotdsl.range(thread_id, experts_per_block, num_threads):
                self._build_pfx_row(expert_start + k, views, my_rank)

    @jit
    def _build_pfx_row(self, e, views, my_rank):
        """生成单个专家的 pcnt/ord_rank/ord_end 行。

        并行调用时直接写 GM，避免多个线程共享同一行 UB 缓冲。
        """
        world_size = self._rank_size
        num_chunks = self._num_chunks
        gm_order = views.order
        vid = simt.l2cache_load(_i32_ptr(views.vid, e))
        if vid < dtypes.int32(0):
            # 先建段序表（偏好序依赖 home/副本段排列）
            for segment_index in cannbotdsl.range(world_size):
                simt.l2cache_store(
                    _i32_ptr(views.ord_rank, e * self._rank_size + segment_index),
                    dtypes.int32(-1),
                )
            for r in cannbotdsl.range(world_size):
                order_seg = simt.l2cache_load(
                    _i32_ptr(gm_order, e * self._rank_size + r)
                )
                if order_seg >= _ORDER_HOME:
                    simt.l2cache_store(
                        _i32_ptr(views.ord_rank, e * self._rank_size + order_seg - 1),
                        dtypes.int32(r),
                    )
            # 偏好序 [home, 副本按段序, 非服务 rank]，pcnt 取其前序需求之和
            prefix_base = dtypes.int32(0)
            seen_self = dtypes.int32(0)
            for segment_index in cannbotdsl.range(world_size):
                r = simt.l2cache_load(
                    _i32_ptr(views.ord_rank, e * self._rank_size + segment_index)
                )
                if r >= dtypes.int32(0) and seen_self == dtypes.int32(0):
                    if r == my_rank:
                        seen_self = dtypes.int32(1)
                    else:
                        prefix_base = prefix_base + simt.l2cache_load(
                            _i32_ptr(views.dem, r * self._num_experts + e)
                        )
            for r in cannbotdsl.range(world_size):
                if seen_self == dtypes.int32(0):
                    if r == my_rank:
                        seen_self = dtypes.int32(1)
                    else:
                        order_seg = simt.l2cache_load(
                            _i32_ptr(gm_order, e * self._rank_size + r)
                        )
                        if order_seg == _ORDER_UNSERVED:
                            prefix_base = prefix_base + simt.l2cache_load(
                                _i32_ptr(views.dem, r * self._num_experts + e)
                            )
            chunk_prefix = dtypes.int32(0)
            for c in cannbotdsl.range(num_chunks):
                simt.l2cache_store(
                    _i32_ptr(views.pcnt, c * self._num_experts + e),
                    prefix_base + chunk_prefix,
                )
                chunk_prefix = chunk_prefix + simt.l2cache_load(
                    _i32_ptr(views.counts, c * self._num_experts + e)
                )
            seg_acc = dtypes.int32(0)
            for segment_index in cannbotdsl.range(world_size):
                seg_rank = simt.l2cache_load(
                    _i32_ptr(views.ord_rank, e * self._rank_size + segment_index)
                )
                if seg_rank >= dtypes.int32(0):
                    seg_acc = seg_acc + simt.l2cache_load(
                        _i32_ptr(views.rem, e * self._rank_size + seg_rank)
                    )
                simt.l2cache_store(
                    _i32_ptr(views.ord_end, e * self._rank_size + segment_index),
                    seg_acc,
                )

    # ---- 阶段 1：Assign ----
    @jit
    def _assign(self, block_id, gm_topk, gm_vtopk, views):
        """token 落位：按 chunk 并行处理冷/热专家路径。"""
        world_size, num_experts = self._rank_size, self._num_experts
        num_chunks, token_blocks = self._num_chunks, self._token_blocks
        flat_views = _flatten_plan_views(views)

        # ord_end 参与二分，驻 UB；ord_rank / rep_slot 每轮直读 L2，省 buf_id。
        self._ub_ord_end = _plan_matrix_buffer(
            _plan_matrix_expert_capacity(world_size), world_size
        )
        mem_copy(
            tile_slice(
                self._ub_ord_end, _dynamic_tile(num_experts, world_size), (0, 0)
            ),
            views.ord_end,
        )
        self._ub_vid = Buffer(MemLoc.UB, dtypes.int32, make_layout((MAX_E,)))
        mem_copy(tile_slice(self._ub_vid, _dynamic_tile(num_experts), (0,)), views.vid)

        for k in cannbotdsl.range(num_chunks // token_blocks):
            self._assign_chunk(
                block_id + k * token_blocks, gm_topk, gm_vtopk, flat_views
            )

    @jit
    def _assign_chunk(self, chunk_id, gm_topk, gm_vtopk, views):
        """单 chunk 落位：冷专家直读 vid，热专家每 (专家, chunk) 定位一次，
        跨段 token 走逐 token 标量兜底。"""
        num_experts = self._num_experts
        chunk = self._chunk
        gm_ord_rank, gm_rep_slot = views.ord_rank, views.rep_slot
        ub_topk = Buffer(MemLoc.UB, dtypes.int32, make_layout((_MAX_PLAN_CHUNK,)))
        ub_vtopk = Buffer(MemLoc.UB, dtypes.int32, make_layout((_MAX_PLAN_CHUNK,)))
        ub_hot_idx = Buffer(MemLoc.UB, dtypes.int32, make_layout((_MAX_PLAN_CHUNK,)))
        ub_num_hot = Buffer(MemLoc.UB, dtypes.int32, make_layout((1,)))
        ub_vid_chunk = Buffer(MemLoc.UB, dtypes.int32, make_layout((MAX_E,)))
        ub_pos = Buffer(MemLoc.UB, dtypes.int32, make_layout((MAX_E,)))
        ub_seg_end = Buffer(MemLoc.UB, dtypes.int32, make_layout((MAX_E,)))
        ub_cur_vid = Buffer(MemLoc.UB, dtypes.int32, make_layout((MAX_E,)))

        with vf(mode="simt", thread=_ASSIGN_INIT_THREADS):
            thread_id = simt.thread_idx()[0]
            num_threads = simt.thread_dim()[0]
            for e in cannbotdsl.range(thread_id, num_experts, num_threads):
                vid_e = self._ub_vid[dtypes.int64(e)]
                if vid_e < dtypes.int32(0):
                    pos0 = simt.l2cache_load(
                        _i32_ptr(views.pcnt, chunk_id * self._num_experts + e)
                    )
                    cnt = simt.l2cache_load(
                        _i32_ptr(views.counts, chunk_id * self._num_experts + e)
                    )
                    if cnt > dtypes.int32(0):
                        pos1 = pos0 + cnt
                        vid0, segment_index = self._relocate(
                            e, pos0, gm_ord_rank, gm_rep_slot
                        )
                        seg_end = self._ub_ord_end[
                            dtypes.int64(e), dtypes.int64(segment_index)
                        ]
                        if pos1 <= seg_end:
                            ub_vid_chunk[dtypes.int64(e)] = vid0
                        else:
                            # 本 chunk 内跨段：交给标量路径逐 token 定位
                            ub_vid_chunk[dtypes.int64(e)] = dtypes.int32(-1)
                            ub_pos[dtypes.int64(e)] = pos0
                            ub_seg_end[dtypes.int64(e)] = dtypes.int32(0)
                    else:
                        # 本 chunk 无该专家 token，值不会被读到
                        ub_vid_chunk[dtypes.int64(e)] = dtypes.int32(-1)
                else:
                    ub_vid_chunk[dtypes.int64(e)] = vid_e
            simt.syncthreads()
        vec_pipe_barrier(PIPE.ALL)
        mem_copy(
            tile_slice(ub_topk, _dynamic_tile(chunk), (0,)),
            tile_slice(gm_topk, _dynamic_tile(chunk), (chunk_id,)),
        )
        vec_end = chunk - chunk % _I32_LANES
        if vec_end > 0:
            with vf(mode="simd"):
                mask = full_mask(32)  # int32 全 lane
                if const_expr(_HAS_LEGACY_SQUEEZE_STORE):
                    cursor = vstore_unalign_begin(ub_hot_idx)
                    for off in cannbotdsl.range(0, vec_end, _I32_LANES):
                        indices = vreinterpret(vload(ub_topk, off), dtypes.uint32)
                        values = vgather(ub_vid_chunk, indices, mask=mask)
                        vstore(ub_vtopk, off, values, mask)
                        hot = vlts(values, 0, mask=mask)
                        positions = varange(off, dtypes.int32)
                        squeezed = vsqueeze_and_storeunalign_init(positions, mask=hot)
                        vsqueeze_and_storeunalign(ub_hot_idx, 0, squeezed, cursor)
                else:
                    cursor = vsqueeze_and_storeunalign_init(ub_hot_idx)
                    for off in cannbotdsl.range(0, vec_end, _I32_LANES):
                        indices = vreinterpret(vload(ub_topk, off), dtypes.uint32)
                        values = vgather(ub_vid_chunk, indices, mask=mask)
                        vstore(ub_vtopk, off, values, mask)
                        hot = vlts(values, 0, mask=mask)
                        positions = varange(off, dtypes.int32)
                        vsqueeze_and_storeunalign(
                            ub_hot_idx, 0, positions, cursor, mask=hot
                        )
                vsqueeze_and_storeunalign_finalize(ub_hot_idx, 0, cursor)
                vstorealign_squeeze_status(ub_num_hot, 0)
            vec_pipe_barrier(PIPE.ALL)
        with vf(mode="simt", thread=1):
            # squeeze 状态字节数 → int32 计数
            num_hot = dtypes.int32(0)
            if vec_end > 0:
                num_hot = ub_num_hot[dtypes.int64(0)] // _INT32_BYTES
            for i in cannbotdsl.range(vec_end, chunk):
                e = ub_topk[dtypes.int64(i)]
                cur_vid = ub_vid_chunk[dtypes.int64(e)]
                ub_vtopk[dtypes.int64(i)] = cur_vid
                if cur_vid < dtypes.int32(0):
                    ub_hot_idx[dtypes.int64(num_hot)] = dtypes.int32(i)
                    num_hot = num_hot + dtypes.int32(1)
            for j in cannbotdsl.range(num_hot):
                i = ub_hot_idx[dtypes.int64(j)]
                e = ub_topk[dtypes.int64(i)]
                pos = ub_pos[dtypes.int64(e)]
                if pos >= ub_seg_end[dtypes.int64(e)]:
                    vid, segment_index = self._relocate(
                        e, pos, gm_ord_rank, gm_rep_slot
                    )
                    ub_seg_end[dtypes.int64(e)] = self._ub_ord_end[
                        dtypes.int64(e), segment_index
                    ]
                    ub_cur_vid[dtypes.int64(e)] = vid
                ub_vtopk[dtypes.int64(i)] = ub_cur_vid[dtypes.int64(e)]
                ub_pos[dtypes.int64(e)] = pos + dtypes.int32(1)
        mem_copy(
            tile_slice(gm_vtopk, _dynamic_tile(chunk), (chunk_id,)),
            tile_slice(ub_vtopk, _dynamic_tile(chunk), (0,)),
        )

    @jit
    def _relocate(self, e, pos, gm_ord_rank, gm_rep_slot):
        """二分定位 pos 所在段，返回 (vid, segment_index)。"""
        world_size, epn = self._rank_size, self._epn
        # ord_end[e,:] 非降累计——二分找首个 pos < end 的段
        low_index = dtypes.int32(0)
        span = dtypes.int32(world_size)
        for _ in cannbotdsl.range(world_size.bit_length()):
            half = span // dtypes.int32(2)
            mid_index = low_index + half
            end_mid_value = self._ub_ord_end[dtypes.int64(e), dtypes.int64(mid_index)]
            if pos < end_mid_value:
                span = half
            else:
                low_index = mid_index + dtypes.int32(1)
                span = span - half - dtypes.int32(1)
        segment_index = low_index
        seg_rank = simt.l2cache_load(
            _i32_ptr(gm_ord_rank, e * self._rank_size + segment_index)
        )
        vid = seg_rank * dtypes.int32(_SLOTS_PER_RANK * epn) + (e % dtypes.int32(epn))
        if segment_index >= dtypes.int32(1):
            vid = (
                seg_rank * dtypes.int32(_SLOTS_PER_RANK * epn)
                + dtypes.int32(epn)
                + simt.l2cache_load(_i32_ptr(gm_rep_slot, seg_rank * epn + (e % epn)))
            )
        return vid, segment_index


# ---------------------------------------------------------------------------
# host 入口
# ---------------------------------------------------------------------------


def _plan_chunking(num_rows, block_limit=None):
    """chunk 取整除 N 的 2 的幂，范围 [_CHUNK_MIN, _VF_SAFE_CHUNK]。"""
    cap = resident_blocks(_MAX_PLAN_BLOCKS) if block_limit is None else int(block_limit)
    target_chunk = max(_CHUNK_MIN, ceil_div(num_rows, cap))
    chunk = ceil_pow2(target_chunk)
    if chunk > _VF_SAFE_CHUNK:
        chunk = _VF_SAFE_CHUNK
    while chunk > 1 and num_rows % chunk != 0:
        chunk //= 2
    num_chunks = num_rows // chunk
    token_blocks = min(num_chunks, cap)
    while token_blocks > 1 and num_chunks % token_blocks != 0:
        token_blocks -= 1
    return chunk, num_chunks, token_blocks


def _plan_profile_for_shape(num_rows, num_experts, world_size, block_limit, transport):
    """URMA plan 仅在 AOT 声明域内复用 dynamic program；E 不参与 profile。"""
    del num_experts
    transport = str(transport).strip().upper()
    if (
        transport not in URMA_TRANSPORTS
        or num_rows <= 0
        or world_size not in PLAN_RANKS
    ):
        return None
    return _plan_chunking(num_rows, block_limit)


def _pfx_block_count(num_experts, block_limit=None):
    """Pfx 的 block 数：取 min(E, cap) 的最大可整除值。

    每块专家数为 E / block_count；实际 SIMT 线程数在 _pfx 内按
    min(_PFX_THREADS, experts_per_block) 截断。
    """
    cap = resident_blocks(_MAX_PLAN_BLOCKS) if block_limit is None else int(block_limit)
    target = max(1, ceil_div(num_experts, _I32_LANES))
    block_count = min(target, cap, num_experts)
    while block_count > 1 and num_experts % block_count != 0:
        block_count -= 1
    return block_count


class _PlanBlocks(NamedTuple):
    """plan 分块：chunk 总数、token block 数与 Pfx block 数。"""

    num_chunks: int
    token_blocks: int
    pfx_blocks: int


def _plan_blocks(num_rows, num_experts, block_limit=None):
    """分块与专家块一次算全；不做 lru_cache（块数依赖运行期核数）。"""
    _, num_chunks, token_blocks = _plan_chunking(num_rows, block_limit)
    return _PlanBlocks(
        num_chunks, token_blocks, _pfx_block_count(num_experts, block_limit)
    )


@host
def _moonep_plan_host(
    gm_tpe,
    gm_flag,
    gm_ws,
    gm_topk,
    gm_io,
    ctx: StructRef[MoonepCommCtx],
    runtime_chunk,
    runtime_num_chunks,
    runtime_token_blocks,
    runtime_pfx_blocks,
    runtime_phase0_blocks,
):
    """固定两个 launch：阶段 0 规划，阶段 1 token 落位。"""
    num_experts = gm_tpe.shape[0]
    # world_size 取 _RANK_SIZE（trace 期烘焙；rank 运行时由 ctx.rankId 取）
    num_rows = gm_topk.shape[0]  # 本 rank topk 扁平视图，直接作 Cnt/Asg 输入
    blocks = _plan_blocks(num_rows, num_experts, _PLAN_BLOCK_LIMIT)
    _PlanKernel(
        _RANK_SIZE,
        num_experts,
        num_rows,
        blocks.num_chunks,
        blocks.token_blocks,
        blocks.pfx_blocks,
        0,
        _TRANSPORT,
    )[
        min(
            max(blocks.token_blocks, blocks.pfx_blocks),
            _PLAN_BLOCK_LIMIT,
        )
    ](
        gm_tpe,
        gm_flag,
        gm_ws,
        gm_topk,
        gm_io,
        ctx,
        runtime_chunk,
        runtime_num_chunks,
        runtime_token_blocks,
        runtime_pfx_blocks,
    )
    _PlanKernel(
        _RANK_SIZE,
        num_experts,
        num_rows,
        blocks.num_chunks,
        blocks.token_blocks,
        blocks.pfx_blocks,
        1,
        _TRANSPORT,
    )[blocks.token_blocks](
        gm_tpe,
        gm_flag,
        gm_ws,
        gm_topk,
        gm_io,
        ctx,
        runtime_chunk,
        runtime_num_chunks,
        runtime_token_blocks,
        runtime_pfx_blocks,
    )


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
    ("vid", ("num_experts",)),
    ("ord_rank", ("num_experts", "rank_size")),
    ("ord_end", ("num_experts", "rank_size")),
    ("rep_slot", ("rank_size", "epn")),
    ("rhome", ("rank_size",)),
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
    vid: object
    ord_rank: object
    ord_end: object
    rep_slot: object
    rhome: object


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
        vid=bound["vid"],
        ord_rank=bound["ord_rank"],
        ord_end=bound["ord_end"],
        rep_slot=bound["rep_slot"],
        rhome=bound["rhome"],
    )


def _zero_placeholder(num_rows):
    """进程级缓存的零占位张量（只读）。"""
    t = _PLACEHOLDER_CACHE.get(num_rows)
    if t is None:
        t = torch.zeros(num_rows, dtype=torch.int32, device="npu")
        _PLACEHOLDER_CACHE[num_rows] = t
    return t


@host
def _moonep_plan_dynamic_host(
    gm_tpe,
    gm_flag,
    gm_ws,
    gm_topk,
    gm_io,
    ctx: StructRef[MoonepCommCtx],
    runtime_chunk,
    runtime_num_chunks,
    runtime_token_blocks,
    runtime_pfx_blocks,
    runtime_phase0_blocks,
    specialization: Constexpr[str],
):
    # E/N/chunk 均由运行期输入决定；仅 R 与 transport 静态特化。
    _PlanKernel(
        _RANK_SIZE,
        1,
        0,
        1,
        1,
        1,
        0,
        _TRANSPORT,
        chunk=1,
    )[runtime_phase0_blocks](
        gm_tpe,
        gm_flag,
        gm_ws,
        gm_topk,
        gm_io,
        ctx,
        runtime_chunk,
        runtime_num_chunks,
        runtime_token_blocks,
        runtime_pfx_blocks,
    )
    _PlanKernel(
        _RANK_SIZE,
        1,
        0,
        1,
        1,
        1,
        1,
        _TRANSPORT,
        chunk=1,
    )[runtime_token_blocks](
        gm_tpe,
        gm_flag,
        gm_ws,
        gm_topk,
        gm_io,
        ctx,
        runtime_chunk,
        runtime_num_chunks,
        runtime_token_blocks,
        runtime_pfx_blocks,
    )


def _plan_compile_cache(fn):
    if aot is not None and hasattr(aot, "compile_cache"):
        return aot.compile_cache(fn)
    return fn


@_plan_compile_cache
def _compile_dynamic_plan_program(world_size, limit, transport):
    # 编译一份 URMA plan，覆盖所有 E/R 及对应 chunk 行数范围。
    with _PLAN_LOCK:
        global _PLAN_BLOCK_LIMIT, _TRANSPORT, _RANK_SIZE
        _PLAN_BLOCK_LIMIT = limit
        _TRANSPORT = transport
        _RANK_SIZE = world_size
        experts = cannbotdsl.Dim("MOONEP_EXPERTS", min=1, max=1024)
        rows = cannbotdsl.Dim("MOONEP_PLAN_ROWS", min=1)
        workspace = cannbotdsl.Dim("MOONEP_WORKSPACE_NUMEL", min=1)
        io_numel = cannbotdsl.Dim("MOONEP_IO_NUMEL", min=1)
        i32 = dtypes.int32
        return cannbotdsl.compile(
            _moonep_plan_dynamic_host,
            TensorSpec((experts,), i32),
            TensorSpec((1,), i32),
            TensorSpec((workspace,), i32),
            TensorSpec((rows,), i32),
            TensorSpec((io_numel,), i32),
            StructRef[MoonepCommCtx],
            dtypes.int64,
            dtypes.int64,
            dtypes.int64,
            dtypes.int64,
            dtypes.int64,
            repr((transport, world_size)),
        )


@_plan_compile_cache
def _compile_static_plan_program(
    num_tokens, top_k, num_experts, world_size, limit, transport
):
    with _PLAN_LOCK:
        global _PLAN_BLOCK_LIMIT, _TRANSPORT, _RANK_SIZE
        _PLAN_BLOCK_LIMIT = limit
        _TRANSPORT = transport
        _RANK_SIZE = world_size
        num_rows = num_tokens * top_k
        blocks = _plan_blocks(num_rows, num_experts, limit)
        ws_total = _ws_layout(world_size, num_experts, blocks.num_chunks)["total"]
        epn = num_experts // world_size
        i32 = dtypes.int32
        return cannbotdsl.compile(
            _moonep_plan_host,
            TensorSpec((num_experts,), i32),
            TensorSpec((1,), i32),
            TensorSpec((ws_total,), i32),
            TensorSpec((num_rows,), i32),
            TensorSpec((_SLOTS_PER_RANK * epn + world_size * epn + num_rows,), i32),
            StructRef[MoonepCommCtx],
            dtypes.int64,
            dtypes.int64,
            dtypes.int64,
            dtypes.int64,
            dtypes.int64,
        )


def _plan_launch_blocks(num_rows, num_experts, limit, transport, profile):
    """AOT 域内用 manifest 固定 chunk；域外保留原自适应分块。"""
    if profile is not None:
        _, num_chunks, token_blocks = profile
        return _PlanBlocks(
            num_chunks,
            token_blocks,
            _pfx_block_count(num_experts, limit),
        )
    return _plan_blocks(num_rows, num_experts, limit)


def _get_plan_program(
    num_tokens,
    top_k,
    num_experts,
    world_size,
    block_limit=None,
    *,
    transport,
):
    """URMA 声明域复用 dynamic program；其余情形保留原静态特化。"""
    limit = (
        resident_blocks(_MAX_PLAN_BLOCKS) if block_limit is None else int(block_limit)
    )
    transport = str(transport).strip().upper()
    num_rows = num_tokens * top_k
    profile = _plan_profile_for_shape(
        num_rows, num_experts, world_size, limit, transport
    )
    dynamic = profile is not None
    if not dynamic and os.environ.get("CANNBOTDSL_NATIVE_BINARY_MODE") == "require":
        raise ValueError(
            "MoonEP plan is not in the current URMA AOT manifest: "
            f"N={num_rows}, E={num_experts}, R={world_size}, "
            f"block_limit={limit}, transport={transport}"
        )
    if transport in URMA_TRANSPORTS:
        blocks = _plan_launch_blocks(num_rows, num_experts, limit, transport, profile)
        launch_blocks = (
            limit
            if dynamic
            else min(max(blocks.token_blocks, blocks.pfx_blocks), limit)
        )
        check_urma_block_limit(launch_blocks, "plan launch blocks")
    if dynamic:
        return _compile_dynamic_plan_program(world_size, limit, transport)
    return _compile_static_plan_program(
        num_tokens, top_k, num_experts, world_size, limit, transport
    )


class MoonepPlan(NamedTuple):
    """plan 五件套句柄（moonep_plan 输出的纯数据包装，零同步契约保持）。

    NamedTuple 选型：元组解包兼容（``dst_n, cu_seqlens, experts_to_copy,
    src_n, vtopk = plan`` 仍成立，迁移面最小）+ 属性访问 + 零运行时开销；
    不添加任何同步类方法（plan 返回路径零同步，溢出检查延迟到
    prefetch/reduce 尾部——既有模块行为透传）。语义对标 GPU MoonEPCommPlan。

    Fields:
        dst_n: [N] int32 零占位（vtopk-only 快路径不计算）。
        cu_seqlens: [2*epn] int32 分组偏移（GMM 分段边界）。
        experts_to_copy: [R, epn] int32 副本清单（-1 填充；每行至多一个
            远程 home rank），prefetch/reduce 共用。
        src_n: [N] int32 零占位（vtopk-only 快路径不计算）。
        vtopk: [S, K] int32 虚拟专家 id（扩展空间 2E，供 moe_ep dispatch 路由）。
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
        - 形状约束：E <= 1024、R <= MAX_R（128）、E % R == 0；S*K 任意 N 原生整除。
        - UB 约束：2*R*E*4 <= 192KiB；超出时在入口报错，避免 kernel 资源失败。
        - 规划结果可跨调用、跨前反向复用。
    """

    if tokens_per_expert.dtype != torch.int32 or topk_experts_sk.dtype != torch.int32:
        raise TypeError(
            "tpe/topk must be int32 (bincount/topk default to int64, need .to(torch.int32)): "
            f"got {tokens_per_expert.dtype} / {topk_experts_sk.dtype}"
        )
    if context.effective_comm_model in ("CLOS_ONLY", "CLOS_FULLMESH_DUALPLANE") and (
        context.rank_size > 1
    ):
        # 批路径 kernel 侧 urma_ctx_open 只认共享单连接（ctx.urmaConnection）；
        # 逐 peer 表 / 分组兜底形态（connectionTable 承载）与其不兼容。
        # FULLMESH_ONLY（含拓扑自适应降级）不触发本守卫——其 plan 交换走
        # per-pair 连接分支（_exchange_put_pair），不经
        # ctx.urmaConnection 批路径；会触发 raise 的唯一形态为
        # 「effective=CLOS_ONLY 且建连为分组兜底」
        shared_form = (
            context.connection_table is None
            and len(context.urma_connections or ()) == 1
        )
        if not shared_form:
            raise RuntimeError(
                "URMA only supports the shared single-connection form "
                "(ctx.urmaConnection carries all peers); the current setup is the "
                "grouped fallback form — please confirm shared connection setup succeeded"
            )
    cur_stream = sync_transport_stream(context)  # 跨流护栏（握手状态机要求调用按序）
    world_size = context.rank_size
    # 硬约束：R ≤ MAX_R（dem/rhome 表维度；MAX_R=128 时 dem_all 区 512KB）
    if world_size > MAX_R:
        raise RuntimeError(
            f"EP group size {world_size} exceeds MAX_R={MAX_R} (dem/rhome table dimension limit)"
        )
    num_tokens, top_k = topk_experts_sk.shape
    num_experts = tokens_per_expert.shape[0]
    if num_experts % world_size != 0:
        raise ValueError(
            f"E={num_experts} is not divisible by R={world_size} "
            "(choose E as a multiple of the EP rank count)"
        )
    if num_experts > MAX_E:
        raise ValueError(f"E={num_experts} exceeds the v1 limit MAX_E={MAX_E}")
    ub_need = 2 * world_size * num_experts * _INT32_BYTES
    if ub_need > _PLAN_UB_BUDGET:
        raise ValueError(
            f"plan's dem/order UB requirement {ub_need}B exceeds the budget {_PLAN_UB_BUDGET}B: "
            f"R={world_size}, E={num_experts}; "
            f"currently supports 2*R*E*4 <= {_PLAN_UB_BUDGET}"
        )
    epn = num_experts // world_size
    num_rows = num_tokens * top_k  # 任意 N 原生整除（分块降档，无尾补机制）
    topk_flat = topk_experts_sk.reshape(-1)
    topk_safe = topk_flat.clamp(0, num_experts - 1)
    bad_topk = (topk_safe != topk_flat).any()
    dims = _PlanDims(num_tokens, top_k, num_experts, world_size)
    block_limit = resident_blocks(_MAX_PLAN_BLOCKS)
    profile = _plan_profile_for_shape(
        num_rows,
        dims.num_experts,
        dims.world_size,
        block_limit,
        context.effective_comm_model,
    )
    blocks = _plan_launch_blocks(
        num_rows, dims.num_experts, block_limit, context.effective_comm_model, profile
    )

    dst_n = _zero_placeholder(num_rows)
    # 三份输出共享一次分配；kernel 全量覆写，empty 即可
    cu_elems = _SLOTS_PER_RANK * epn
    etc_elems = world_size * epn
    gm_io = torch.empty(
        cu_elems + etc_elems + num_rows, dtype=torch.int32, device="npu"
    )
    cu_seqlens = gm_io[:cu_elems]
    etc_end = cu_elems + etc_elems
    experts_to_copy = gm_io[cu_elems:etc_end].view(world_size, epn)
    src_n = _zero_placeholder(num_rows)
    vtopk = gm_io[etc_end:].view(num_tokens, top_k)
    # epoch 全算子共用一个单调计数器（跨算子单调，哨兵不串轮）
    gm_flag = next_barrier_epoch(context)
    # workspace per-plan 多槽注册表（键 = (id(etc), etc._version)）：
    # 同形交替 plan（多层训练）各持独立 gm_ws——单槽时代的交替覆写错配
    # 由此消除。kernel 每调用全量覆写其读取的表（单槽复用时代即如此）
    # ——新槽分配用 empty 即可。槽体仅存裸表与偏移，消费侧视图由使用
    # 者按 ws 张量身份缓存构建。
    # 槽尾持 etc 弱引用（非强 pin）：plan 视图仍被调用方持有时（多层前
    # 反向跨调用回用）槽不逐出——逐出只回收 etc 已亡的槽（无人能再以
    # 该键查表，槽无用）；id 复用误撞由查表侧弱引用同一性校验拦截。
    # 全槽活跃时允许超上限（表内存 KB 级，随存活 plan 数有界）。
    etc_key = (id(experts_to_copy), experts_to_copy._version)
    ws_slots = getattr(context, "plan_ws_slots", None)
    if ws_slots is None:
        ws_slots = {}
        context.plan_ws_slots = ws_slots
    ws_entry = ws_slots.get(etc_key)
    if ws_entry is not None and ws_entry[4]() is not experts_to_copy:
        # id 复用撞键（旧 etc 已亡、新张量复用同 id 与 _version）——清槽
        # 重建
        ws_slots.pop(etc_key, None)
        ws_entry = None
    if ws_entry is None:
        ws_layout = _ws_layout(dims.world_size, dims.num_experts, blocks.num_chunks)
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
            # 超限时回收 etc 已亡的槽（弱引用返回 None）——存活 plan 的
            # 表不回收（reduce 直读绑定按 etc 键查表，逐出即断裂）
            for stale_key in list(ws_slots):
                if len(ws_slots) <= _PLAN_WS_SLOTS:
                    break
                if ws_slots[stale_key][4]() is None:
                    ws_slots.pop(stale_key)
    gm_ws = ws_entry[1]
    # Cnt/Asg 只消费本 rank 的行，直接传 [S,K] 展平视图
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
        num_rows // blocks.num_chunks,
        blocks.num_chunks,
        blocks.token_blocks,
        blocks.pfx_blocks,
        min(max(blocks.token_blocks, blocks.pfx_blocks), block_limit),
    )
    # 跨流护栏 fork 点：只等我方算子，不等主流尾部
    record_transport_event(context, stream=cur_stream)
    # 先冲洗上一轮延迟检查（异步链曾在此静默丢弃溢出信号）；
    # 本轮结果延迟到下一个算子校验，返回路径零同步。
    check_pending_overflow(context)
    context.pending_overflow = (cu_seqlens, num_rows, bad_topk)
    # 判据随发异步读回（pinned + 完成事件）——尾部校验免同步直读
    arm_pending_overflow_probe(context, cu_seqlens, bad_topk, cur_stream)
    context.last_plan_shape = (
        num_tokens,
        top_k,
    )  # 供 prefetch/reduce 的调用顺序守卫
    context.reduce_copy_plan_token += 1
    return MoonepPlan(dst_n, cu_seqlens, experts_to_copy, src_n, vtopk)


if aot is not None and hasattr(aot, "export"):

    @aot.export("moonep_plan")
    def export_moonep_plan():
        """导出常见的 2 的幂 URMA plan profile。"""
        limit = resident_blocks(_MAX_PLAN_BLOCKS)
        for transport in URMA_TRANSPORTS:
            for world_size in PLAN_RANKS:
                _compile_dynamic_plan_program(world_size, limit, transport)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from build_cannbotdsl import publication

    source = Path(__file__).resolve()
    with publication(Path(sys.argv[1])) as staging:
        aot.build(
            collectors=source.parent,
            target="dav-3510",
            output=staging,
            pattern=source.name,
        )
