# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

"""prefetch_weight 的 URMA push kernel。

- ``CLOS_ONLY``：共享单连接多 jetty，block 独占 jetty，head/游标跨
  peer 累积并在 kernel 尾写回；
- ``FULLMESH_ONLY``：使用 per-pair 连接，逐 peer push 并写回 head；
- ``CLOS_FULLMESH_DUALPLANE``：共享 Clos 主平面与 per-pair mesh 第二
  平面按等完成时间预算分流。

数据 WQE 使用 INNER 批、周期 doorbell 和 ``urma_ensure_space`` 流控。
每 peer 的收尾 FINAL（Strong+fence+CQE）覆盖本批 push；flush/drain 与
对端 per-sender flag 共同保证通信完成和数据可见性。双平面须分别完成
两个平面的收尾与到达确认。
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

# 双平面等完成时间预算的链路速率比（mesh 53 GB/s : Clos 296 GB/s，E1 实测）。
_DUALPLANE_SHARE = (53, 296)


_PUSH_EVENT_ID = 4
_SCAN_EVENT_ID = 5
_SNAP_EVENT_ID = 6  # MTE2→S 同步 epoch 快照，确保自旋阈值与 flag 写值同代。
_BITS_PER_BYTE = 8
# 行内分流点按 32B 向下对齐；不足 32B 的部分由 Clos 主平面传输。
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
        """初始化 prefetch push kernel 的权重布局与传输配置。"""
        self._r = int(rank_size)
        self._epn = int(epn)
        self._sizes = tuple(int(s) for s in sizes)
        self._elem_bytes = tuple(int(b) for b in elem_bytes)
        self._ngroups = int(ngroups)
        self._row_bytes = tuple(s * b for s, b in zip(self._sizes, self._elem_bytes))
        # 各组的前缀字节在绑定实际 epn 后折算为组起始行，与 host 布局一致。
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
        # 连接形态进入编译键。
        self._pair_form = bool(pair_form)
        # 双平面分流预算由 experts_to_copy 派生，形态进入编译键。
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
        """prefetch push kernel 入口（ctx 为 u8 上下文视图张量）。"""
        world_size = self._r
        reals = (k0, k1, k2, k3, k4, k5)
        # 绑定 gm_etc.shape[1] 中的实际 epn，供 @jit 辅助方法 trace。
        self._epn = gm_etc.shape[1]
        epn64 = dtypes.int64(self._epn)
        self._group_rows = tuple(
            (dtypes.int64(self._grp_num[g]) * epn64) // dtypes.int64(self._row_bytes[g])
            for g in range(_MAX_GROUPS)
        )
        # 本 rank ID 在运行期从 ctx 读取。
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
            # pack 表须完整装载并完成 MTE2→S 同步后才能组装 WQE。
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
            # 加权分区在 kernel 内派生，避免 host 侧 D2H 同步。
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
                # head/游标跨 peer 累积并在 kernel 尾写回；jq/pack_table 的解包与使用须位于同一 const_expr 分支（FE201）。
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
        """共享单连接形态：向一个 peer 批量 push 本 block 的行。"""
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
        # 末笔 FINAL（Strong+fence+CQE）覆盖本批 push；flush/drain 后数据完成并对端可见。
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
        """双平面形态：按预算向一个 peer push 本 block 的行。"""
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

        # mesh 第二平面使用 per-pair 连接，本 block 独占其 jetty；head 在函数尾写回。
        jq_mesh, head_mesh, cq_mesh, sq_mesh = urma_mesh_open_addr(mesh_table, peer)
        head_mesh_open = head_mesh

        # mesh 预算取本 peer 有效字节与等完成时间模型上限的较小值；无连接时为零。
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
                        # mesh 行内前缀受剩余预算约束并按 32B 对齐，其余字节由 Clos 主平面 push。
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
        # mesh 数据 WQE 须提前 doorbell，避免等到收尾 FINAL 才发射而与 Clos 主平面串行。
        if head_mesh != head_mesh_open:
            urma_flush(jq_mesh[_JQ_JETTY], head_mesh)
        # Clos 主平面 +0 flag 以 FINAL 收尾；flush/drain 覆盖本平面 push。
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
        # mesh 第二平面 +4 flag 同样以 FINAL 收尾并 drain。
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
        # +0 与 +4 flag 均到达后，双平面数据才完整可见。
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
        """返回双平面分流所需的全局统计 ``(v_total, h_active)``。"""
        epn = self._epn
        lo_e = my_rank_i32 * dtypes.int32(epn)
        hi_e = lo_e + dtypes.int32(epn)
        row_total = dtypes.int64(self._row_total_bytes)
        # etc 行表按 ceil(MAX_E/R) 静态分配并对齐行距，tile 仅覆盖实际 epn。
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
        """将一个字节区间拆分为 URMA INNER WQE。"""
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
        """加权分区形态：向一个 peer push 本 block 的连续有效行段。"""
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
        # 本块以 NOP cover 收尾；flush/drain 的 CQE 覆盖本块全部 push WQE。
        head = urma_cover_nop(jq, wqe_rb.next_write(), head)
        urma_flush(jq[_JQ_JETTY], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        # CQE 确认本块数据可见后，发布本轮 epoch 的块完成标志。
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
            # 首块等待本 peer 的全部分片完成，再发送 per-sender flag。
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
            # 等待对端回写本轮 epoch；flag 到达即此前 push 数据已完成且可见。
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
        """per-pair 形态：向一个 peer 批量 push 本 block 的行。"""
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
        """返回本 block 的加权分配：peer、有效行段及 block 区间。"""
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
        """扫描 peer 的 etc 行，生成本地专家行号映射，未命中项置为 -1。"""
        epn = self._epn
        vl = (
            get_vf_len()
            * dtypes.int64(_BITS_PER_BYTE)
            // dtypes.int64(dtypes.int32.bits)
        )
        n_chunks = (dtypes.int64(epn) + vl - 1) // vl
        lo_e = my_rank_i32 * dtypes.int32(epn)
        hi_e = lo_e + dtypes.int32(epn)
        # tile 仅覆盖实际 [R, epn] 行；alignment=1 支持非 32B 倍数的行宽。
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
    """按传输配置构造并返回 prefetch push host 入口。"""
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
        """按配置实例化并启动 prefetch push kernel。"""
        # epn 的编译期占位为 1，kernel 入口按 gm_etc.shape[1] 重绑。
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
    """按 ``_PushConfig`` 缓存并返回 prefetch push program。"""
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
