# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

"""prefetch_weight 的 URMA 推送 kernel（comm_model="URMA" / "URMA_PAIR"）。

单一 ``_MoonepPrefetchPushKernel`` 以 ``pair_form`` 编译期形态位分流
（``@kernel`` 元类不支持子类化——各传输形态各持独立 kernel 副本）：

- ``URMA``（共享单连接多 jetty 批路径，pair_form=False）：block i 独占
  共享连接 jetty i，head/游标跨 peer 累积、kernel 尾写回；加权分区
  （块领 ``gm_assign`` 连续有效行段）或等数布局（per_block 逐 peer）；
- ``URMA_PAIR``（per-pair 连接批路径，pair_form=True——fullmesh-only 拓
  扑，共享建连被端点一致性结构性拒绝时建连层自动降级）：每 peer 一条
  单 peer 连接（``urma_mesh_open``），块内逐 peer「开-推-写回」，
  行 WQE 批协议（fill/submit/doorbell 档 + 行内切片 + ensure_space 流
  控）与共享形态同款。

行 WQE 全部 INNER + DOORBELL_EVERY 档 doorbell + ``urma_ensure_space``
流控；批收尾为 FINAL WQE（Strong+compOrder+fence+CQE——单 CQE 蕴含本批
全部前序 Relax WQE 已完成，payload→flag 保序由 Strong 盖帽语义承担），
接收侧 ``spin_u32_ge`` 口径两形态一致。程序缓存 ``get_urma_program``
（``_PushConfig`` 键控——契约/派发见 ``prefetch_weight.py``）。
"""

import threading

import cannbotdsl
from cannbotdsl import TensorSpec, dtypes
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_vf_len
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import (
    mask_and,
    mask_counter,
    update_mask,
    vadds,
    vdups,
    vges,
    vload,
    vlts,
    vselect,
    vstore,
)
from cannbotdsl.ops.sync import PIPE, vec_sync_notify, vec_sync_wait
from cannbotdsl.tensor import make_tiler, tile_slice
from cannbotdsl.types.datastruct import StructRef
from moonep_context import (
    HEAP_BASE,
    ROWS_PER_EXPERT,
    prefetch_weight_off,
)
from moonep_layout import NOTIFY_STRIDE, PREFETCH_BLOCK_FLAGS_OFF
from moonep_comm import (
    URMA_FLAG_FINAL,
    URMA_MAX_WRITE_BYTES,
    MoonepCommCtx,
    _gm_view,
    make_urma_pack_table,
    make_wqe_rb,
    spin_u32_ge,
    tensor_address,
    urma_cover_nop,
    urma_ctx_open,
    urma_drain_cover,
    urma_fill_write,
    urma_fill_write_row,
    urma_flush,
    urma_mesh_open,
    urma_pack_mesh_peers,
    urma_pack_peers,
    urma_submit,
)
from moonep_prefetch_weight import (
    _ASSIGN_COLS,
    _MAX_GROUPS,
    _MAX_EPN,
    _dsl_dtype,
    make_ub_epoch,
    make_ub_scan,
)

_URMA_PROGRAMS = {}
_URMA_LOCK = threading.Lock()
_MAX_URMA_PROGRAMS = 64

_PUSH_EVENT_ID = 4
_SCAN_EVENT_ID = 5
_SNAP_EVENT_ID = 6  # epoch 快照 MTE2→S（旗语会合单读）
_BITS_PER_BYTE = 8


@kernel
class _MoonepPrefetchPushKernel:
    """按组推送：窗口是一维 uint8 workspace 视图，每组以“本组一行”为瓦片。

    控制面在算子内：rank 取自 ``MoonepCommCtx``，``epn`` 是运行期 Dim
    （``gm_etc.shape[1]``，即 experts_to_copy 的专家行数），组起始行号由
    ``epn`` 与编译期 ``sizes`` 在运行期计算，收尾（对端回执自旋）内联在
    推送 kernel 里。单一入口固定 6 个张量槽（3 权重 + 3 scale），
    ``ngroups``（权重组数 + scale 组数，2..6）在 trace 阶段裁剪实际推送
    组数；缺组槽由 host 填入重复值、不读取。

    组宽 ``sizes``（元素数）与逐组要素字节宽 ``elem_bytes``（权重 bf16
    2B / fp8 1B；scale 恒 1B）均为编译期常量（hidden dim 运行期不变）；
    组基址用“本组一行字节宽”为单位的行号表示。各槽区按
    (sizes × elem_bytes) 字节前缀和紧密排布，组宽可以不同（交织型
    W13=2W、down=W；scale 组 Sg 与权重组 Wg 独立）。

    加权分区模式（``weighted``）：块领 ``gm_assign`` 五元组（按 etc 每紧
    凑 peer 数据量比例分配的连续行段），多块共伺一个 peer 的到达证明为
    本地块完成标志 + 首块聚合（对端 per-sender flag 口径不变）。激活条
    件（host 侧）= 共享批形态且 R>1——kernel 侧不再重复形态守卫。
    """

    def __init__(
        self,
        rank_size,
        epn,
        sizes,
        elem_bytes,
        ngroups,
        nblk,
        per_block,
        weighted,
        pair_form,
    ):
        self._r = int(rank_size)
        self._epn = int(epn)  # 占位；运行期从 gm_etc.shape[1] 重绑
        # 固定 6 槽，缺省槽用末组占位、不推送
        self._sizes = tuple(int(s) for s in sizes)
        self._elem_bytes = tuple(int(b) for b in elem_bytes)
        self._ngroups = int(ngroups)
        # 逐组一行字节数
        self._row_bytes = tuple(s * b for s, b in zip(self._sizes, self._elem_bytes))
        # 运行期组起始行：grp_base[g] = (grp_num[g] * epn) // row_bytes[g]
        # （grp_num[g] 为编译期）；host 在发射前校验整除性。
        nums = []
        base = 0
        for g in range(_MAX_GROUPS):
            nums.append(base)
            base += self._row_bytes[g] * ROWS_PER_EXPERT
        self._grp_num = tuple(nums)
        self._nblk = int(nblk)
        self._per_block = int(per_block)
        self._weighted = bool(weighted)
        # 连接形态编译期位（进编译键）：False = 共享单连接多 jetty 批路径；
        # True = per-pair 连接批路径（fullmesh-only 拓扑自动降级形态）
        self._pair_form = bool(pair_form)

    def __call__(
        self,
        k0,
        k1,
        k2,
        k3,
        k4,
        k5,
        gm_etc,
        gm_assign,
        gm_epoch,
        ctx: StructRef[MoonepCommCtx],
    ):
        world_size = self._r
        # epn 是运行期 Dim（gm_etc 为 [rank_size, epn]）；在 push/scan 辅助
        # 读取 self._epn 前重绑。
        epn = gm_etc.shape[1]
        self._epn = epn
        epn64 = dtypes.int64(epn)
        # 真实组在前、pad 槽在后
        reals = (k0, k1, k2, k3, k4, k5)
        # rank 从 ctx 读，不进编译键。三态类型分流（值同、类型按用途）：
        # int64 用于行号/块号等索引算术（与循环变量同型）；int32 用于
        # UB 表槽写与 int32 比较（ub_etc/ub_row 等窄型存储）；uint64
        # 用于地址/位打包算术（基址 + rank×stride、SQE word 位域）
        my_rank = dtypes.int64(ctx.rankId)
        my_rank_i32 = dtypes.int32(ctx.rankId)
        my_rank_u64 = dtypes.uint64(ctx.rankId)
        epoch_addr = tensor_address(gm_epoch)
        push_base = dtypes.uint64(HEAP_BASE + prefetch_weight_off())

        blk = dtypes.int64(get_block_idx())
        n_rem = dtypes.int64(world_size - 1)
        # 按最坏容量分配；_scan_peer 内经动态瓦片视图到运行期 epn。
        ub_etc = make_ub_scan(_MAX_EPN)
        ub_row = make_ub_scan(_MAX_EPN)
        if const_expr(self._weighted):
            # 加权分区（共享单连接批形态——host 侧激活条件即共享形态且
            # R>1）：kernel 级一次 open + pack（block i 独占 jetty i），
            # head/游标 kernel 级携带并写回。分派与消费保持在同一
            # const_expr 分支（赋值不跨分支逃逸）。
            base5 = blk * dtypes.int64(_ASSIGN_COLS)
            peer_id = dtypes.int64(gm_assign[base5])
            seg_begin = dtypes.int64(gm_assign[base5 + 1])
            seg_end = dtypes.int64(gm_assign[base5 + 2])
            first_blk = dtypes.int64(gm_assign[base5 + 3])
            peer_blks = dtypes.int64(gm_assign[base5 + 4])
            jq, head, cq_tail, sq_tail = urma_ctx_open(ctx)
            pack_table = make_urma_pack_table()
            urma_pack_peers(ctx, pack_table, world_size)
            wqe_rb = make_wqe_rb()
            head, cq_tail, sq_tail = self._push_one_urma_weighted(
                ctx,
                gm_etc,
                ub_etc,
                ub_row,
                my_rank,
                my_rank_i32,
                my_rank_u64,
                epoch_addr,
                push_base,
                reals,
                peer_id,
                seg_begin,
                seg_end,
                first_blk,
                peer_blks,
                blk,
                jq,
                pack_table,
                wqe_rb,
                head,
                cq_tail,
                sq_tail,
            )
            # 批形态 head GM 写回——跨 kernel 的 urma_ctx_open 续读依赖
            cannbotdsl.scalar.vec_store_bypass(jq[3].ptr(0), head)
        elif const_expr(world_size > 1):
            if const_expr(not self._pair_form):
                # 共享单连接批形态：kernel 级一次 open + pack，head/游标
                # 跨 peer 累积（urma_ctx_open 的 block i 独占 jetty i）。
                # 赋值与消费保持在同一 const_expr 分支（前端不接受跨分支
                # 变量逃逸——FE201：jq/pack_table 在本分支解包，消费循环
                # 必须同分支展开）。
                jq, head, cq_tail, sq_tail = urma_ctx_open(ctx)
                pack_table = make_urma_pack_table()
                urma_pack_peers(ctx, pack_table, world_size)
                wqe_rb = make_wqe_rb()
                for peer_slot in range_constexpr(self._per_block):
                    peer_id = blk + dtypes.int64(peer_slot * self._nblk)
                    if peer_id < n_rem:
                        head, cq_tail, sq_tail = self._push_one_urma_batch(
                            ctx,
                            gm_etc,
                            ub_etc,
                            ub_row,
                            my_rank,
                            my_rank_i32,
                            my_rank_u64,
                            epoch_addr,
                            push_base,
                            reals,
                            peer_id,
                            blk,
                            jq,
                            pack_table,
                            wqe_rb,
                            head,
                            cq_tail,
                            sq_tail,
                        )
                # 批形态 head GM 写回——fill/submit 不落 head，跨 kernel
                # 的 urma_ctx_open 续读 head 依赖该写回（head 为 uint64，
                # 直传——head 指针存储型 u32 强转会被前端类型拒绝）
                cannbotdsl.scalar.vec_store_bypass(jq[3].ptr(0), head)
            else:
                # per-pair 连接形态：mesh pack 表一次装载，块内逐 peer
                # 「开-推-写回」（urma_mesh_open——每 peer 一条单 peer 连
                # 接，本 block 独占其 jetty）
                mesh_pack_table = make_urma_pack_table()
                urma_pack_mesh_peers(ctx, mesh_pack_table, world_size)
                wqe_rb = make_wqe_rb()
                for peer_slot in range_constexpr(self._per_block):
                    peer_id = blk + dtypes.int64(peer_slot * self._nblk)
                    if peer_id < n_rem:
                        self._push_one_urma_pair(
                            ctx,
                            gm_etc,
                            ub_etc,
                            ub_row,
                            my_rank,
                            my_rank_i32,
                            my_rank_u64,
                            epoch_addr,
                            push_base,
                            reals,
                            peer_id,
                            mesh_pack_table,
                            wqe_rb,
                        )
        # world_size == 1：无 peer 可推（宿主侧单 rank 早退路径不发射）

    @jit
    def _push_one_urma_batch(
        self,
        ctx,
        gm_etc,
        ub_etc,
        ub_row,
        my_rank,
        my_rank_i32,
        my_rank_u64,
        epoch_addr,
        push_base,
        reals,
        peer_id,
        blk,
        jq,
        pack_table,
        wqe_rb,
        head,
        cq_tail,
        sq_tail,
    ):
        """向单个 peer 批量推送本 block 分管的行（共享单连接批形态）。

        jetty/游标由调用方 kernel 级 ``urma_ctx_open`` 传入（head 跨 peer
        累积）；行/组 WQE 全部 INNER，每 ``DOORBELL_EVERY`` 笔只敲
        doorbell 不 drain（SQ 将满时 ``urma_ensure_space`` 提前封批
        回收）；末尾 epoch flag 笔取 FINAL（Strong+compOrder+fence+CQE
        ——其 CQE 蕴含本批全部前序 Relax WQE 已完成，payload→flag 保序
        由 Strong 盖帽语义承担），单次 flush + 批口径 drain；接收侧
        ``spin_u32_ge`` 口径不变。返回推进后的 (head, cq_tail,
        sq_tail) 供调用方跨 peer 续用。
        """
        epn, ngroups = self._epn, self._ngroups
        row_bytes = self._row_bytes
        epn64 = dtypes.int64(epn)
        peer = peer_id if peer_id < my_rank else peer_id + dtypes.int64(1)
        ub_epoch = make_ub_epoch()
        mem_copy(ub_epoch, _gm_view(epoch_addr, 1, dtypes.uint32))
        vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        epoch = dtypes.uint32(ub_epoch[dtypes.int64(0)])
        self._scan_peer(gm_etc, peer, ub_etc, ub_row, my_rank_i32)

        batched = dtypes.int64(0)
        for i in cannbotdsl.range(dtypes.int64(0), epn64, dtypes.int64(1)):
            row = dtypes.int64(ub_row[dtypes.int64(0), i])
            if row >= dtypes.int64(0):
                slot_row = epn64 + i
                for g in range_constexpr(_MAX_GROUPS):
                    if g < ngroups:
                        grp_base = (
                            dtypes.int64(self._grp_num[g]) * epn64
                        ) // dtypes.int64(row_bytes[g])
                        dst = grp_base + slot_row
                        remote_off = push_base + dtypes.uint64(dst) * dtypes.uint64(
                            row_bytes[g]
                        )
                        src_addr = tensor_address(reals[g]) + dtypes.uint64(
                            row
                        ) * dtypes.uint64(row_bytes[g])
                        head, cq_tail, sq_tail, batched = urma_fill_write_row(
                            wqe_rb,
                            pack_table,
                            peer,
                            remote_off,
                            src_addr,
                            row_bytes[g],
                            head,
                            jq,
                            batched,
                            cq_tail,
                            sq_tail,
                            URMA_MAX_WRITE_BYTES,
                        )
        # 末尾 epoch flag：天然批覆盖笔（FINAL，含 CQE）——单次 flush +
        # 批覆盖 drain 的强序口径
        wqe = wqe_rb.next_write()
        slot_head = head
        head = urma_fill_write(
            wqe,
            pack_table,
            peer,
            my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
            epoch_addr,
            4,
            head,
            jq,
            URMA_FLAG_FINAL,
        )
        urma_submit(jq, wqe, slot_head)
        urma_flush(jq[4], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        spin_u32_ge(
            ctx,
            dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
            epoch,
        )
        return head, cq_tail, sq_tail

    @jit
    def _push_one_urma_weighted(
        self,
        ctx,
        gm_etc,
        ub_etc,
        ub_row,
        my_rank,
        my_rank_i32,
        my_rank_u64,
        epoch_addr,
        push_base,
        reals,
        peer_id,
        seg_begin,
        seg_end,
        first_blk,
        peer_blks,
        blk,
        jq,
        pack_table,
        wqe_rb,
        head,
        cq_tail,
        sq_tail,
    ):
        """向单个 peer 推送本块领得的连续有效行段（加权分区批形态）。

        与 ``_push_one_urma_batch`` 的差异：本块只推 ``gm_assign`` 分派的
        行段（段边界是 etc 的纯函数，段并集恰覆盖该 peer 全部有效槽一次，
        行单写者）；行/组 WQE 全 INNER + DOORBELL_EVERY 档 doorbell +
        ``urma_ensure_space`` 流控同款。多块共伺一个 peer 时每块以 NOP
        盖帽（FINAL 头，单 CQE 覆盖本块全部前序 Relax WQE——CQE 即数据
        到达）+ 批口径 drain 证明本块行落地，再写本地块完成标志（block
        号槽）；peer 块区间首块等齐本 peer 全部块标志后写对端 per-sender
        flag（FINAL WQE + 盖帽 drain）并等对端回执。单块独伺 peer 时该链
        自写标志自旋即过，与批形态原口径一致。返回推进后的 (head,
        cq_tail, sq_tail) 供调用方写回。
        """
        epn, ngroups = self._epn, self._ngroups
        row_bytes = self._row_bytes
        epn64 = dtypes.int64(epn)
        peer = peer_id if peer_id < my_rank else peer_id + dtypes.int64(1)
        ub_epoch = make_ub_epoch()
        mem_copy(ub_epoch, _gm_view(epoch_addr, 1, dtypes.uint32))
        vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        epoch = dtypes.uint32(ub_epoch[dtypes.int64(0)])
        self._scan_peer(gm_etc, peer, ub_etc, ub_row, my_rank_i32)

        batched = dtypes.int64(0)
        for i in cannbotdsl.range(seg_begin, seg_end, dtypes.int64(1)):
            row = dtypes.int64(ub_row[dtypes.int64(0), i])
            if row >= dtypes.int64(0):
                slot_row = epn64 + i
                for g in range_constexpr(_MAX_GROUPS):
                    if g < ngroups:
                        grp_base = (
                            dtypes.int64(self._grp_num[g]) * epn64
                        ) // dtypes.int64(row_bytes[g])
                        dst = grp_base + slot_row
                        remote_off = push_base + dtypes.uint64(dst) * dtypes.uint64(
                            row_bytes[g]
                        )
                        src_addr = tensor_address(reals[g]) + dtypes.uint64(
                            row
                        ) * dtypes.uint64(row_bytes[g])
                        head, cq_tail, sq_tail, batched = urma_fill_write_row(
                            wqe_rb,
                            pack_table,
                            peer,
                            remote_off,
                            src_addr,
                            row_bytes[g],
                            head,
                            jq,
                            batched,
                            cq_tail,
                            sq_tail,
                            URMA_MAX_WRITE_BYTES,
                        )
        # 本块批收尾：NOP 盖帽（FINAL 头单 CQE 覆盖本块前序）+ flush + 批
        # 口径 drain——drain 返回即本块全部行已落地对端
        head = urma_cover_nop(jq, wqe_rb.next_write(), head)
        urma_flush(jq[4], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        # 本地块完成标志（drain 已证数据落地；标志值为 epoch 快照）
        flag_addr = dtypes.uint64(ctx.localWsAddr) + (
            dtypes.uint64(PREFETCH_BLOCK_FLAGS_OFF)
            + dtypes.uint64(blk) * dtypes.uint64(4)
        )
        mem_copy(_gm_view(flag_addr, 1, dtypes.uint32), ub_epoch)
        if blk == first_blk:
            for b in cannbotdsl.range(
                first_blk, first_blk + peer_blks, dtypes.int64(1)
            ):
                spin_u32_ge(
                    ctx,
                    PREFETCH_BLOCK_FLAGS_OFF + dtypes.uint64(b) * dtypes.uint64(4),
                    epoch,
                )
            # 对端 per-sender flag（FINAL WQE）+ 盖帽 drain + 等对端回执
            wqe = wqe_rb.next_write()
            slot_head = head
            head = urma_fill_write(
                wqe,
                pack_table,
                peer,
                my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
                epoch_addr,
                4,
                head,
                jq,
                URMA_FLAG_FINAL,
            )
            urma_submit(jq, wqe, slot_head)
            urma_flush(jq[4], head)
            cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
            # 对端回执验证：本轮 epoch（kernel 返回即本轮数据到达证明）
            spin_u32_ge(
                ctx,
                dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
                epoch,
            )
        return head, cq_tail, sq_tail

    @jit
    def _push_one_urma_pair(
        self,
        ctx,
        gm_etc,
        ub_etc,
        ub_row,
        my_rank,
        my_rank_i32,
        my_rank_u64,
        epoch_addr,
        push_base,
        reals,
        peer_id,
        mesh_pack_table,
        wqe_rb,
    ):
        """向单个 peer 批量推送本 block 分管的行（per-pair 连接形态）。

        与 ``_push_one_urma_batch`` 的差异：连接按 peer 解析（``urma_mesh_
        open``——每 peer 一条单 peer 连接，本 block 独占其 jetty），head/
        游标按连接独立、本函数内开-推-写回；行 WQE 批协议（fill/submit/
        doorbell 档 + 行内切片 + ensure_space 流控）与共享形态同款；末尾
        epoch flag 笔取 FINAL（批覆盖收尾），单次 flush + 批口径 drain +
        head 写回 GM（跨 kernel 的 urma_mesh_open 续读依赖）。接收侧
        ``spin_u32_ge`` 口径不变。
        """
        epn, ngroups = self._epn, self._ngroups
        row_bytes = self._row_bytes
        epn64 = dtypes.int64(epn)
        peer = peer_id if peer_id < my_rank else peer_id + dtypes.int64(1)
        ub_epoch = make_ub_epoch()
        mem_copy(ub_epoch, _gm_view(epoch_addr, 1, dtypes.uint32))
        vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        epoch = dtypes.uint32(ub_epoch[dtypes.int64(0)])
        self._scan_peer(gm_etc, peer, ub_etc, ub_row, my_rank_i32)

        jq, head, cq_tail, sq_tail = urma_mesh_open(ctx, peer)
        batched = dtypes.int64(0)
        for i in cannbotdsl.range(dtypes.int64(0), epn64, dtypes.int64(1)):
            row = dtypes.int64(ub_row[dtypes.int64(0), i])
            if row >= dtypes.int64(0):
                slot_row = epn64 + i
                for g in range_constexpr(_MAX_GROUPS):
                    if g < ngroups:
                        grp_base = (
                            dtypes.int64(self._grp_num[g]) * epn64
                        ) // dtypes.int64(row_bytes[g])
                        dst = grp_base + slot_row
                        remote_off = push_base + dtypes.uint64(dst) * dtypes.uint64(
                            row_bytes[g]
                        )
                        src_addr = tensor_address(reals[g]) + dtypes.uint64(
                            row
                        ) * dtypes.uint64(row_bytes[g])
                        head, cq_tail, sq_tail, batched = urma_fill_write_row(
                            wqe_rb,
                            mesh_pack_table,
                            peer,
                            remote_off,
                            src_addr,
                            row_bytes[g],
                            head,
                            jq,
                            batched,
                            cq_tail,
                            sq_tail,
                            URMA_MAX_WRITE_BYTES,
                        )
        # 末尾 epoch flag（FINAL 批覆盖笔）+ flush + 批口径 drain + head
        # 写回 GM
        wqe = wqe_rb.next_write()
        slot_head = head
        head = urma_fill_write(
            wqe,
            mesh_pack_table,
            peer,
            my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
            epoch_addr,
            4,
            head,
            jq,
            URMA_FLAG_FINAL,
        )
        urma_submit(jq, wqe, slot_head)
        urma_flush(jq[4], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        cannbotdsl.scalar.vec_store_bypass(jq[3].ptr(0), head)
        spin_u32_ge(
            ctx,
            dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
            epoch,
        )

    @jit
    def _scan_peer(self, gm_etc, peer, ub_etc, ub_row, my_rank_i32):
        epn = self._epn
        # VL 按 int32 lane 数换算
        vl = (
            get_vf_len()
            * dtypes.int64(_BITS_PER_BYTE)
            // dtypes.int64(dtypes.int32.bits)
        )
        # 按 VL 分块，保持硬件循环
        n_chunks = (dtypes.int64(epn) + vl - 1) // vl
        lo_e = my_rank_i32 * dtypes.int32(epn)  # 本 rank 负责的专家区间 [lo, hi)
        hi_e = lo_e + dtypes.int32(epn)
        # 对齐使 (1, epn) 瓦片在按容量分配的 UB 缓冲与 GM etc 行上都合法
        scan_tiler = make_tiler((1, epn), alignment=(1, 1))
        mem_copy(
            tile_slice(ub_etc, scan_tiler, (0, 0)),
            tile_slice(gm_etc, scan_tiler, (peer, 0)),
        )
        vec_sync_notify(PIPE.MTE2, PIPE.V, _SCAN_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.V, _SCAN_EVENT_ID)
        with vf(mode="simd"):
            minus_one = vdups(dtypes.int32(-1), dtypes.int32)
            remaining = mask_counter(epn)
            for chunk in cannbotdsl.range(n_chunks):
                off = chunk * vl
                lanes, remaining = update_mask(remaining, elem_bits=32)
                expert = vload(ub_etc, off)
                in_range = mask_and(
                    vges(expert, lo_e, mask=lanes),
                    vlts(expert, hi_e, mask=lanes),
                    exec_mask=lanes,
                )
                row = vadds(expert, -lo_e, mask=lanes)
                vstore(
                    ub_row,
                    off,
                    vselect(row, minus_one, cond_mask=in_range),
                    mask=lanes,
                )
        vec_sync_notify(PIPE.V, PIPE.S, _PUSH_EVENT_ID)
        vec_sync_wait(PIPE.V, PIPE.S, _PUSH_EVENT_ID)


def _make_urma_push_host(cfg):
    pair_form = str(cfg.transport).strip().upper() == "URMA_PAIR"

    @host
    def _push_host(
        k0,
        k1,
        k2,
        k3,
        k4,
        k5,
        gm_etc,
        gm_assign,
        gm_epoch,
        ctx: StructRef[MoonepCommCtx],
    ):
        _MoonepPrefetchPushKernel(
            cfg.rank_size,
            1,  # epn 占位；运行期从 gm_etc.shape[1] 重绑
            cfg.sizes,
            cfg.elem_bytes,
            cfg.ngroups,
            cfg.nblk,
            cfg.per_block,
            cfg.weighted,
            pair_form,
        )[cfg.nblk](
            k0,
            k1,
            k2,
            k3,
            k4,
            k5,
            gm_etc,
            gm_assign,
            gm_epoch,
            ctx,
        )

    return _push_host


def get_urma_program(cfg):
    """URMA / URMA_PAIR 推送 program 缓存（``_PushConfig`` 键控——锁内
    原子烘焙；cfg.transport 已含形态键，缓存天然分形态）。

    epn 是运行期 Dim，仅 epn 不同的配置共享同一 program。
    """
    with _URMA_LOCK:
        prog = _URMA_PROGRAMS.get(cfg)
        if prog is not None:
            return prog
        epn = cannbotdsl.Dim("MOONEP_PUSH_EPN", min=1, max=_MAX_EPN)
        specs = [
            TensorSpec((epn, s), _dsl_dtype(b))
            for s, b in zip(cfg.sizes, cfg.elem_bytes)
        ]
        specs.append(TensorSpec((cfg.rank_size, epn), dtypes.int32))
        specs.append(TensorSpec((_ASSIGN_COLS * cfg.nblk,), dtypes.int32))
        specs.append(TensorSpec((1,), dtypes.int32))  # barrier epoch
        specs.append(StructRef[MoonepCommCtx])
        prog = cannbotdsl.compile(_make_urma_push_host(cfg), *specs)
        if len(_URMA_PROGRAMS) >= _MAX_URMA_PROGRAMS:
            _URMA_PROGRAMS.pop(next(iter(_URMA_PROGRAMS)))
        _URMA_PROGRAMS[cfg] = prog
    return prog
