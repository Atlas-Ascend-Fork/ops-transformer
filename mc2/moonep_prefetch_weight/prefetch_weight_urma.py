# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

"""prefetch_weight 的 URMA 推送 kernel。

单一 kernel 以 ``pair_form`` 编译期形态位分流（@kernel 不支持子类化，
故 kernel 单独成文件）：

- ``CLOS_ONLY``：共享单连接多 jetty，block 独占 jetty，head/游标跨
  peer 累积并在 kernel 尾写回；
- ``FULLMESH_ONLY``：per-pair 连接，每 peer 一条连接，块内逐 peer
  推送并写回头；
- ``CLOS_FULLMESH_DUALPLANE``：共享 Clos 主平面 + per-pair mesh 第二
  平面，按等完成时间预算对行内字节段分流。

行 WQE 走 INNER 批 + ``DOORBELL_EVERY`` doorbell + ``urma_ensure_space``
流控；每 peer 末笔 FINAL（Strong+fence+CQE）同时证明本批数据已落地。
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
from cannbotdsl.tensor import (
    make_tiler,
    tile_slice,
)
from moonep_context import (
    HEAP_BASE,
    ROWS_PER_EXPERT,
    prefetch_weight_off,
)
from moonep_layout import (
    NOTIFY_STRIDE,
    PREFETCH_BLOCK_FLAGS_OFF,
)
from moonep_comm import (
    CTX_BYTES,
    _JQ_HEAD_T,
    _JQ_JETTY,
    DOORBELL_EVERY,
    URMA_FLAG_FINAL,
    URMA_FLAG_INNER,
    URMA_MESH_FLAG_OFF,
    URMA_MAX_WRITE_BYTES,
    _gm_view,
    ctx_load_view,
    load_urma_pack_table_ub as _load_pack_table_ub,
    make_urma_pack_table,
    make_wqe_rb,
    tensor_address,
    urma_cover_nop,
    urma_ctx_open_addr,
    urma_drain_cover,
    urma_ensure_space,
    urma_fill_write,
    urma_fill_write_row,
    urma_flush,
    urma_mesh_open_addr,
    urma_submit,
)
from _moonep_errors import _moonep_error
from moonep_epoch import (
    _EPOCH_FLAG_BYTES,
    epoch_slot_advance_addr,
    spin_u32_ge_ws,
)
from moonep_prefetch_weight import (
    _MAX_EPN,
    _MAX_GROUPS,
    _dsl_dtype,
    _etc_row_capacity,
    make_ub_assign,
    make_ub_epoch,
    make_ub_scan,
    make_ub_scan_rows,
)

_URMA_PROGRAMS = {}
_URMA_LOCK = threading.Lock()

# 双平面链路速率比（mesh 53 GB/s : Clos 296 GB/s，E1 实测），供等完成时间预算模型使用。
_DUALPLANE_SHARE = (53, 296)


_PUSH_EVENT_ID = 4
_SCAN_EVENT_ID = 5
_SNAP_EVENT_ID = 6  # epoch 快照的 MTE2→S 会合事件，保证自旋阈值与 flag 写值同代。
_BITS_PER_BYTE = 8
# 双平面行内分流点按 32B 向下对齐；残余不足 32B 时整行走共享面，避免零碎 WQE。
_SPLIT_ALIGN = 32


@kernel
class _MoonepPrefetchPushKernel:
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
        dualplane,
        mesh_link_rate,
        clos_link_rate,
    ):
        self._r = int(rank_size)
        self._epn = int(epn)
        self._sizes = tuple(int(s) for s in sizes)
        self._elem_bytes = tuple(int(b) for b in elem_bytes)
        self._ngroups = int(ngroups)
        self._row_bytes = tuple(s * b for s, b in zip(self._sizes, self._elem_bytes))
        # grp_num 为各组前缀字节；运行期 epn 重绑后再折算组起始行号（与 host group_row_offsets 同式）。
        grp_num = []
        base = 0
        for g in range(_MAX_GROUPS):
            grp_num.append(base)
            base += self._row_bytes[g] * ROWS_PER_EXPERT
        self._grp_num = tuple(grp_num)
        self._row_total_bytes = int(sum(self._row_bytes[: self._ngroups]))
        self._nblk = int(nblk)
        self._per_block = int(per_block)
        self._weighted = bool(weighted)
        # pair_form=True 走 per-pair 连接批路径；False 为共享单连接多 jetty 批路径（进编译键）。
        self._pair_form = bool(pair_form)
        # dualplane=True 时共享 Clos 主平面与 per-pair mesh 第二平面并存，预算由 etc 纯函数给出（进编译键）。
        self._dualplane = bool(dualplane)
        self._mesh_link_rate = int(mesh_link_rate)
        self._clos_link_rate = int(clos_link_rate)

    def __call__(
        self,
        k0,
        k1,
        k2,
        k3,
        k4,
        k5,
        gm_etc,
        gm_epoch,
        ctx,
    ):
        """推送 kernel 入口（ctx 为 u8 上下文视图张量）。"""
        world_size = self._r
        reals = (k0, k1, k2, k3, k4, k5)
        # epn 取 gm_etc.shape[1]（运行期值）；重绑后所有 @jit 辅助方法按实际 epn trace。
        self._epn = gm_etc.shape[1]
        epn64 = dtypes.int64(self._epn)
        self._group_rows = tuple(
            (dtypes.int64(self._grp_num[g]) * epn64) // dtypes.int64(self._row_bytes[g])
            for g in range(_MAX_GROUPS)
        )
        # rank 从 ctx 运行期读取，不进编译键；int64 用于索引算术，int32 用于窄型 UB 存储，uint64 用于地址与位域运算。
        my_rank_u64, ws_addr, urma_conn, mesh_table = ctx_load_view(ctx)
        my_rank = dtypes.int64(my_rank_u64)
        my_rank_i32 = dtypes.int32(my_rank_u64)
        epoch_addr = tensor_address(gm_epoch)
        push_base = dtypes.uint64(HEAP_BASE + prefetch_weight_off())

        blk = dtypes.int64(get_block_idx())
        if blk == (dtypes.int64(0)):
            epoch_slot_advance_addr(ws_addr, gm_epoch)
        n_rem = dtypes.int64(world_size - 1)
        ub_etc = make_ub_scan(_MAX_EPN)
        ub_row = make_ub_scan(_MAX_EPN)
        if const_expr(self._dualplane):
            jq, head, cq_tail, sq_tail = urma_ctx_open_addr(urma_conn)
            pack_table = make_urma_pack_table()
            mesh_pack_table = make_urma_pack_table()
            # 打包表整表 MTE2 装载，完成管同步后再发 WQE；与逐 peer 指针追逐形态逐位同源。
            _load_pack_table_ub(pack_table, ws_addr, world_size, 0)
            _load_pack_table_ub(mesh_pack_table, ws_addr, world_size, 1)
            vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
            vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
            wqe_rb = make_wqe_rb()
            v_total, h_active = self._dualplane_stats(
                gm_etc, my_rank, my_rank_i32, mesh_pack_table
            )
            for peer_slot in range_constexpr(self._per_block):
                peer_id = blk + dtypes.int64(peer_slot * self._nblk)
                if peer_id < n_rem:
                    # 无 mesh 连接的 peer 退化为单平面批形态，不发 mesh WQE。
                    peer_chk = (
                        peer_id if peer_id < my_rank else peer_id + dtypes.int64(1)
                    )
                    if dtypes.uint64(mesh_pack_table[peer_chk, 0]) != dtypes.uint64(0):
                        head, cq_tail, sq_tail = self._push_one_urma_batch_dual(
                            ws_addr,
                            mesh_table,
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
                            mesh_pack_table,
                            wqe_rb,
                            head,
                            cq_tail,
                            sq_tail,
                            v_total,
                            h_active,
                        )
                    else:
                        head, cq_tail, sq_tail = self._push_one_urma_batch(
                            ws_addr,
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
            cannbotdsl.scalar.vec_store_bypass(jq[_JQ_HEAD_T].ptr(0), head)
        elif const_expr(self._weighted):
            # 加权模式下 block 归属由 kernel 内 _derive_assign 直接算出，避免 host 侧 assignment 的 D2H 同步。
            peer_id, seg_begin, seg_end, first_blk, peer_blks = self._derive_assign(
                gm_etc, blk, my_rank, my_rank_i32, n_rem
            )
            jq, head, cq_tail, sq_tail = urma_ctx_open_addr(urma_conn)
            pack_table = make_urma_pack_table()
            _load_pack_table_ub(pack_table, ws_addr, world_size, 0)
            vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
            vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
            wqe_rb = make_wqe_rb()
            head, cq_tail, sq_tail = self._push_one_urma_weighted(
                ws_addr,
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
            cannbotdsl.scalar.vec_store_bypass(jq[_JQ_HEAD_T].ptr(0), head)
        elif const_expr(world_size > 1):
            if const_expr(not self._pair_form):
                # 共享连接形态：head/游标跨 peer 累积、kernel 尾写回；jq/pack_table 的解包与消费必须在同一 const_expr 分支（FE201）。
                jq, head, cq_tail, sq_tail = urma_ctx_open_addr(urma_conn)
                pack_table = make_urma_pack_table()
                _load_pack_table_ub(pack_table, ws_addr, world_size, 0)
                vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
                vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
                wqe_rb = make_wqe_rb()
                for peer_slot in range_constexpr(self._per_block):
                    peer_id = blk + dtypes.int64(peer_slot * self._nblk)
                    if peer_id < n_rem:
                        head, cq_tail, sq_tail = self._push_one_urma_batch(
                            ws_addr,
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
                cannbotdsl.scalar.vec_store_bypass(jq[_JQ_HEAD_T].ptr(0), head)
            else:
                mesh_pack_table = make_urma_pack_table()
                _load_pack_table_ub(mesh_pack_table, ws_addr, world_size, 1)
                vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
                vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
                wqe_rb = make_wqe_rb()
                for peer_slot in range_constexpr(self._per_block):
                    peer_id = blk + dtypes.int64(peer_slot * self._nblk)
                    if peer_id < n_rem:
                        self._push_one_urma_pair(
                            ws_addr,
                            mesh_table,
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

    @jit
    def _push_one_urma_batch(
        self,
        ws_addr,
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
        """向单个 peer 批量推送本 block 分管的行（共享单连接批形态）。"""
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
                        dst = self._group_rows[g] + slot_row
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
        # 末尾 epoch flag 用 FINAL（含 CQE），一次 flush + 批口径 drain 覆盖本批。
        wqe = wqe_rb.next_write()
        slot_head = head
        head = urma_fill_write(
            wqe,
            pack_table,
            peer,
            my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
            epoch_addr,
            _EPOCH_FLAG_BYTES,
            head,
            jq,
            URMA_FLAG_FINAL,
        )
        urma_submit(jq, wqe, slot_head)
        urma_flush(jq[_JQ_JETTY], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        spin_u32_ge_ws(
            ws_addr,
            dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
            epoch,
        )
        return head, cq_tail, sq_tail

    @jit
    def _push_one_urma_batch_dual(
        self,
        ws_addr,
        mesh_table,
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
        mesh_pack_table,
        wqe_rb,
        head,
        cq_tail,
        sq_tail,
        v_total,
        h_active,
    ):
        """向单个 peer 双平面推送本 block 分管的行（共享 Clos 主平面 +"""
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

        # 第二平面为 per-peer 连接，本 block 独占其 jetty；head 在函数尾写回。
        jq_mesh, head_mesh, cq_mesh, sq_mesh = urma_mesh_open_addr(mesh_table, peer)
        head_mesh_open = head_mesh

        # mesh 预算 = min(本 peer 有效字节, 等完成时间模型上限)；无 mesh 连接时为 0。
        n_p = dtypes.int64(0)
        for i in cannbotdsl.range(dtypes.int64(0), epn64, dtypes.int64(1)):
            if dtypes.int64(ub_row[dtypes.int64(0), i]) >= dtypes.int64(0):
                n_p = n_p + dtypes.int64(1)
        v_pair = dtypes.uint64(n_p) * dtypes.uint64(self._row_total_bytes)
        mesh_budget = dtypes.uint64(0)
        if v_total > dtypes.int64(0) and h_active > dtypes.int64(0):
            cap = (
                dtypes.uint64(self._mesh_link_rate)
                * dtypes.uint64(v_total)
                // (
                    dtypes.uint64(
                        h_active * self._mesh_link_rate + self._clos_link_rate
                    )
                )
            )
            if v_pair < cap:
                mesh_budget = v_pair
            else:
                mesh_budget = cap
        if dtypes.uint64(mesh_pack_table[peer, 0]) == dtypes.uint64(0):
            mesh_budget = dtypes.uint64(0)

        batched = dtypes.int64(0)
        batched_mesh = dtypes.int64(0)
        mesh_bytes = dtypes.uint64(0)
        for g in range_constexpr(_MAX_GROUPS):
            if g < ngroups:
                for i in cannbotdsl.range(dtypes.int64(0), epn64, dtypes.int64(1)):
                    row = dtypes.int64(ub_row[dtypes.int64(0), i])
                    if row >= dtypes.int64(0):
                        slot_row = epn64 + i
                        dst = self._group_rows[g] + slot_row
                        remote_off = push_base + dtypes.uint64(dst) * dtypes.uint64(
                            row_bytes[g]
                        )
                        src_addr = tensor_address(reals[g]) + dtypes.uint64(
                            row
                        ) * dtypes.uint64(row_bytes[g])
                        row_b = dtypes.uint64(row_bytes[g])
                        # 行内 mesh 前缀取预算剩余与行宽的较小值并向下 32B 对齐；剩余字节走共享面。
                        mesh_part = dtypes.uint64(0)
                        if mesh_bytes < mesh_budget:
                            mesh_part = mesh_budget - mesh_bytes
                            if mesh_part > row_b:
                                mesh_part = row_b
                            mesh_part = (
                                mesh_part
                                // dtypes.uint64(_SPLIT_ALIGN)
                                * dtypes.uint64(_SPLIT_ALIGN)
                            )
                        mesh_bytes = mesh_bytes + mesh_part
                        if mesh_part > dtypes.uint64(0):
                            (
                                head_mesh,
                                cq_mesh,
                                sq_mesh,
                                batched_mesh,
                            ) = self._fill_write_range(
                                wqe_rb,
                                mesh_pack_table,
                                peer,
                                remote_off,
                                src_addr,
                                mesh_part,
                                head_mesh,
                                jq_mesh,
                                batched_mesh,
                                cq_mesh,
                                sq_mesh,
                            )
                        if row_b > mesh_part:
                            head, cq_tail, sq_tail, batched = self._fill_write_range(
                                wqe_rb,
                                pack_table,
                                peer,
                                remote_off + mesh_part,
                                src_addr + mesh_part,
                                row_b - mesh_part,
                                head,
                                jq,
                                batched,
                                cq_tail,
                                sq_tail,
                            )
        # mesh 面数据 WQE 必须提前 doorbell，否则引擎要等到收尾段 FINAL 才看到，双平面退化为串行。
        if head_mesh != head_mesh_open:
            urma_flush(jq_mesh[_JQ_JETTY], head_mesh)
        # 主平面收尾 flag 写 +0 槽（FINAL 盖帽含 CQE），一次 flush + drain。
        wqe = wqe_rb.next_write()
        slot_head = head
        head = urma_fill_write(
            wqe,
            pack_table,
            peer,
            my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
            epoch_addr,
            _EPOCH_FLAG_BYTES,
            head,
            jq,
            URMA_FLAG_FINAL,
        )
        urma_submit(jq, wqe, slot_head)
        urma_flush(jq[_JQ_JETTY], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        # 第二平面收尾 flag 写 +4 槽，用本平面 SQ 的 FINAL 盖帽并批口径 drain。
        wqe = wqe_rb.next_write()
        slot_head = head_mesh
        head_mesh = urma_fill_write(
            wqe,
            mesh_pack_table,
            peer,
            my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE)
            + dtypes.uint64(URMA_MESH_FLAG_OFF),
            epoch_addr,
            _EPOCH_FLAG_BYTES,
            head_mesh,
            jq_mesh,
            URMA_FLAG_FINAL,
        )
        urma_submit(jq_mesh, wqe, slot_head)
        urma_flush(jq_mesh[_JQ_JETTY], head_mesh)
        cq_mesh, sq_mesh = urma_drain_cover(jq_mesh, head_mesh, cq_mesh, sq_mesh)
        cannbotdsl.scalar.vec_store_bypass(jq_mesh[_JQ_HEAD_T].ptr(0), head_mesh)
        # 接收侧必须等 +0 与 +4 两槽都达标，才证明两平面 payload 均已落地。
        spin_u32_ge_ws(
            ws_addr,
            dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
            epoch,
        )
        spin_u32_ge_ws(
            ws_addr,
            dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE)
            + dtypes.uint64(URMA_MESH_FLAG_OFF),
            epoch,
        )
        return head, cq_tail, sq_tail

    @jit
    def _dualplane_stats(self, gm_etc, my_rank, my_rank_i32, mesh_pack_table):
        """双平面配比全局统计：``(v_total, h_active)``（每 block 冗余同算）。"""
        epn = self._epn
        lo_e = my_rank_i32 * dtypes.int32(epn)
        hi_e = lo_e + dtypes.int32(epn)
        row_total = dtypes.int64(self._row_total_bytes)
        # etc 行表按 ceil(MAX_E/R) 容量静态分配、行距 32B 对齐，运行期用动态 tile 收窄。
        ub_etc_rows = make_ub_scan_rows(self._r, _etc_row_capacity(self._r))
        stats_tiler = make_tiler((1, epn), alignment=(1, 1))
        for p in range_constexpr(self._r):
            mem_copy(
                tile_slice(ub_etc_rows, stats_tiler, (p, 0)),
                tile_slice(gm_etc, stats_tiler, (p, 0)),
            )
        vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        v_total = dtypes.int64(0)
        h_active = dtypes.int64(0)
        for p in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(self._r), dtypes.int64(1)
        ):
            if p != my_rank:
                cnt = dtypes.int64(0)
                for e in cannbotdsl.range(
                    dtypes.int64(0), dtypes.int64(epn), dtypes.int64(1)
                ):
                    expert = dtypes.int32(ub_etc_rows[dtypes.int64(p), dtypes.int64(e)])
                    if expert >= lo_e and expert < hi_e:
                        cnt = cnt + dtypes.int64(1)
                if cnt > dtypes.int64(0):
                    v_total = v_total + cnt * row_total
                    if dtypes.uint64(mesh_pack_table[p, 0]) != dtypes.uint64(0):
                        h_active = h_active + dtypes.int64(1)
        return v_total, h_active

    @jit
    def _fill_write_range(
        self,
        wqe_rb,
        pack_table,
        peer,
        remote_off,
        src_addr,
        nbytes,
        head,
        jq,
        batched,
        cq_tail,
        sq_tail,
    ):
        """发射行内一段字节区间（``nbytes`` 运行期值——动态切片）。"""
        pos = dtypes.uint64(0)
        remaining = dtypes.uint64(nbytes)
        limit = dtypes.uint64(URMA_MAX_WRITE_BYTES)
        while remaining > dtypes.uint64(0):
            chunk = remaining
            if chunk > limit:
                chunk = limit
            wqe = wqe_rb.next_write()
            slot_head = head
            head = urma_fill_write(
                wqe,
                pack_table,
                peer,
                remote_off + pos,
                src_addr + pos,
                chunk,
                head,
                jq,
                URMA_FLAG_INNER,
            )
            urma_submit(jq, wqe, slot_head)
            batched = batched + dtypes.int64(1)
            if batched == dtypes.int64(DOORBELL_EVERY):
                urma_flush(jq[_JQ_JETTY], head)
                batched = dtypes.int64(0)
            head, cq_tail, sq_tail = urma_ensure_space(
                jq, wqe_rb, head, cq_tail, sq_tail
            )
            pos = pos + chunk
            remaining = remaining - chunk
        return head, cq_tail, sq_tail, batched

    @jit
    def _push_one_urma_weighted(
        self,
        ws_addr,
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
        """向单个 peer 推送本块领得的连续有效行段（加权分区批形态）。"""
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
                        dst = self._group_rows[g] + slot_row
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
        # 本块批收尾：NOP 盖帽覆盖本块前序 WQE，再 flush、批口径 drain。
        head = urma_cover_nop(jq, wqe_rb.next_write(), head)
        urma_flush(jq[_JQ_JETTY], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        # 本地块完成标志在 drain 证明数据落地后写入，值为本轮 epoch 快照。
        flag_addr = dtypes.uint64(ws_addr) + (
            dtypes.uint64(PREFETCH_BLOCK_FLAGS_OFF)
            + dtypes.uint64(blk) * dtypes.uint64(4)
        )
        mem_copy(_gm_view(flag_addr, 1, dtypes.uint32), ub_epoch)
        if blk == first_blk:
            for b in cannbotdsl.range(
                first_blk, first_blk + peer_blks, dtypes.int64(1)
            ):
                spin_u32_ge_ws(
                    ws_addr,
                    PREFETCH_BLOCK_FLAGS_OFF + dtypes.uint64(b) * dtypes.uint64(4),
                    epoch,
                )
            # 首块聚合完本地分片后，写对端 per-sender flag 并等回执。
            wqe = wqe_rb.next_write()
            slot_head = head
            head = urma_fill_write(
                wqe,
                pack_table,
                peer,
                my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
                epoch_addr,
                _EPOCH_FLAG_BYTES,
                head,
                jq,
                URMA_FLAG_FINAL,
            )
            urma_submit(jq, wqe, slot_head)
            urma_flush(jq[_JQ_JETTY], head)
            cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
            # 等对端回写本轮 epoch；flag 到达即此前推送数据已全部落地。
            spin_u32_ge_ws(
                ws_addr,
                dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
                epoch,
            )
        return head, cq_tail, sq_tail

    @jit
    def _push_one_urma_pair(
        self,
        ws_addr,
        mesh_table,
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
        """向单个 peer 批量推送本 block 分管的行（per-pair 连接形态）。"""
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

        jq, head, cq_tail, sq_tail = urma_mesh_open_addr(mesh_table, peer)
        batched = dtypes.int64(0)
        for i in cannbotdsl.range(dtypes.int64(0), epn64, dtypes.int64(1)):
            row = dtypes.int64(ub_row[dtypes.int64(0), i])
            if row >= dtypes.int64(0):
                slot_row = epn64 + i
                for g in range_constexpr(_MAX_GROUPS):
                    if g < ngroups:
                        dst = self._group_rows[g] + slot_row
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
        wqe = wqe_rb.next_write()
        slot_head = head
        head = urma_fill_write(
            wqe,
            mesh_pack_table,
            peer,
            my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
            epoch_addr,
            _EPOCH_FLAG_BYTES,
            head,
            jq,
            URMA_FLAG_FINAL,
        )
        urma_submit(jq, wqe, slot_head)
        urma_flush(jq[_JQ_JETTY], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        cannbotdsl.scalar.vec_store_bypass(jq[_JQ_HEAD_T].ptr(0), head)
        spin_u32_ge_ws(
            ws_addr,
            dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
            epoch,
        )

    @jit
    def _derive_assign(self, gm_etc, blk, my_rank, my_rank_i32, n_rem):
        """本块加权分派五元组（紧凑 peer / 段界 / 块区间首块 / 块数）。"""
        epn = self._epn
        lo_e = my_rank_i32 * dtypes.int32(epn)
        hi_e = lo_e + dtypes.int32(epn)
        ub_etc_rows = make_ub_scan_rows(self._r, _etc_row_capacity(self._r))
        etc_tiler = make_tiler((1, epn), alignment=(1, 1))
        for p in range_constexpr(self._r):
            mem_copy(
                tile_slice(ub_etc_rows, etc_tiler, (p, 0)),
                tile_slice(gm_etc, etc_tiler, (p, 0)),
            )
        vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        n_ub = self._r - 1
        ub_cnt = make_ub_assign(n_ub)
        ub_rem = make_ub_assign(n_ub)
        ub_quota = make_ub_assign(n_ub)
        for p in cannbotdsl.range(n_rem):
            peer = p if p < my_rank else p + dtypes.int64(1)
            cnt = dtypes.int64(0)
            for e in cannbotdsl.range(epn):
                expert = dtypes.int32(ub_etc_rows[dtypes.int64(peer), dtypes.int64(e)])
                if expert >= lo_e and expert < hi_e:
                    cnt = cnt + dtypes.int64(1)
            ub_cnt[p] = cnt
        blocks = dtypes.int64(self._nblk)
        spare = blocks - n_rem
        total = dtypes.int64(0)
        for p in cannbotdsl.range(n_rem):
            total = total + ub_cnt[p]
        per_rot = spare // n_rem
        rem_rot = spare % n_rem
        total_safe = total if total > dtypes.int64(0) else dtypes.int64(1)
        left = spare
        for p in cannbotdsl.range(n_rem):
            c_p = ub_cnt[p]
            ub_rem[p] = spare * c_p % total_safe
            q_rot = (
                dtypes.int64(1)
                + per_rot
                + (dtypes.int64(1) if p < rem_rot else dtypes.int64(0))
            )
            if total > dtypes.int64(0):
                ub_quota[p] = dtypes.int64(1) + spare * c_p // total_safe
                left = left - spare * c_p // total_safe
            else:
                ub_quota[p] = q_rot
        for p in cannbotdsl.range(n_rem):
            rank = dtypes.int64(0)
            for q in cannbotdsl.range(n_rem):
                if ub_rem[q] > ub_rem[p] or (ub_rem[q] == ub_rem[p] and q < p):
                    rank = rank + dtypes.int64(1)
            if total > dtypes.int64(0) and rank < left:
                ub_quota[p] = ub_quota[p] + dtypes.int64(1)
        first = dtypes.int64(0)
        p_mine = dtypes.int64(0)
        j_mine = dtypes.int64(0)
        k_mine = dtypes.int64(1)
        first_mine = dtypes.int64(0)
        for q in cannbotdsl.range(n_rem):
            k_q = ub_quota[q]
            hit = blk >= first and blk < first + k_q
            p_mine = q if hit else p_mine
            j_mine = (blk - first) if hit else j_mine
            k_mine = k_q if hit else k_mine
            first_mine = first if hit else first_mine
            first = first + k_q
        c_mine = ub_cnt[p_mine]
        v0 = j_mine * c_mine // k_mine
        v1 = (j_mine + dtypes.int64(1)) * c_mine // k_mine
        peer_row = p_mine if p_mine < my_rank else p_mine + dtypes.int64(1)
        seg_begin = dtypes.int64(epn)
        seg_end = dtypes.int64(epn)
        cnt = dtypes.int64(0)
        for e in cannbotdsl.range(epn):
            expert = dtypes.int32(ub_etc_rows[dtypes.int64(peer_row), dtypes.int64(e)])
            if expert >= lo_e and expert < hi_e:
                if cnt == v0:
                    seg_begin = e
                if v1 > v0 and cnt == v1 - dtypes.int64(1):
                    seg_end = e + dtypes.int64(1)
                cnt = cnt + dtypes.int64(1)
        if v1 == v0:
            seg_end = seg_begin
        return p_mine, seg_begin, seg_end, first_mine, k_mine

    @jit
    def _scan_peer(self, gm_etc, peer, ub_etc, ub_row, my_rank_i32):
        epn = self._epn
        vl = (
            get_vf_len()
            * dtypes.int64(_BITS_PER_BYTE)
            // dtypes.int64(dtypes.int32.bits)
        )
        # 按 int32 lane 数换算 VL 并分块扫描，保持硬件循环。
        n_chunks = (dtypes.int64(epn) + vl - 1) // vl
        lo_e = my_rank_i32 * dtypes.int32(epn)
        hi_e = lo_e + dtypes.int32(epn)
        # 只拷贝实际 [R, epn] 行；alignment=1 允许任意 epn（含非 32B 倍数行宽）。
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
    transport = str(cfg.transport).strip().upper()
    pair_form = transport == "FULLMESH_ONLY"
    dualplane = transport == "CLOS_FULLMESH_DUALPLANE"
    if dualplane and cfg.weighted:
        raise ValueError(
            _moonep_error(
                "the dual-plane push cannot be combined with the weighted "
                "partition setting",
                "Unset MOONEP_REDUCE_WEIGHTED_PARTITION, or use a single-plane "
                "comm_alg",
            ),
        )
    mesh_link_rate, clos_link_rate = _DUALPLANE_SHARE if dualplane else (1, 1)

    @host
    def _push_host(
        k0,
        k1,
        k2,
        k3,
        k4,
        k5,
        gm_etc,
        gm_epoch,
        ctx,
    ):
        # 编译期 epn 占位 1；运行期由 gm_etc.shape[1] 重绑，同 rank/sizes 不同 epn 共享 program。
        _MoonepPrefetchPushKernel(
            cfg.rank_size,
            1,
            cfg.sizes,
            cfg.elem_bytes,
            cfg.ngroups,
            cfg.nblk,
            cfg.per_block,
            cfg.weighted,
            pair_form,
            dualplane,
            mesh_link_rate,
            clos_link_rate,
        )[cfg.nblk](
            k0,
            k1,
            k2,
            k3,
            k4,
            k5,
            gm_etc,
            gm_epoch,
            ctx,
        )

    return _push_host


def get_urma_program(cfg):
    """URMA / FULLMESH_ONLY / CLOS_FULLMESH_DUALPLANE 推送 program 缓存（``_PushConfig``"""
    with _URMA_LOCK:
        prog = _URMA_PROGRAMS.get(cfg)
        if prog is not None:
            return prog
        epn = int(cfg.epn)
        specs = [
            TensorSpec((epn, s), _dsl_dtype(b))
            for s, b in zip(cfg.sizes, cfg.elem_bytes)
        ]
        specs.append(TensorSpec((cfg.rank_size, epn), dtypes.int32))
        specs.append(TensorSpec((1,), dtypes.int32))
        specs.append(TensorSpec((CTX_BYTES,), dtypes.uint8))
        prog = cannbotdsl.compile(_make_urma_push_host(cfg), *specs)
        _URMA_PROGRAMS[cfg] = prog
    return prog
