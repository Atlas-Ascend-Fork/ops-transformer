# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

"""reduce_grad 的 URMA 直累 kernel（CLOS_ONLY / FULLMESH_ONLY）。

确定性归并：行（或 tile）单写者 + peer 升序贡献 + UB fp32 累加 + 单次
RN 写回，跨 run 逐位可重复。两种连接形态只差发射/回收队列面，归并序
完全一致：

- ``CLOS_ONLY``：共享单连接多 jetty，block 独占 jetty；
- ``FULLMESH_ONLY``：per-pair 连接，连接状态经 UB 表携带并按 peer 批化。

数据面要点：贡献段原位零拷贝 + 基址表发布；落点环按发射领先窗 W
分配、槽随消费回收；tile 边界 NOP 盖帽 + 单 CQE 证明本 tile 全部到达；
消费段折叠累加。仅支持 compact 归并（R ≤ MAX_R）。
"""

import threading

import cannbotdsl
import cannbotdsl as cbd
from cannbotdsl import TensorSpec, dtypes
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    RoundingMode,
    UnpackMode,
    full_mask,
    vadd,
    vcast,
    vload,
    vload_unpack,
    vstore,
    vstore_pack,
)
from cannbotdsl.tensor import (
    MemLoc,
    from_tensor,
    make_layout,
    make_pointer,
    make_tensor,
    make_tiler,
    tile_slice,
)
from moonep_context import (
    BAR_FLAGS_OFF,
    HEAP_BASE,
)
from moonep_layout import (
    MAX_E,
    MAX_R,
    REDUCE_BLK_DONE_OFF,
    URMA_WQE_MERGE_K,
    _TABLE_RING,
    _TABLE_STRIDE,
)
from moonep_plan import _ORDER_FIRST_REPLICA
from moonep_epoch import (
    _EPOCH_FLAG_BYTES,
    epoch_slot_advance_addr,
    epoch_slot_advance_fold,
    spin_u32_ge_ws,
)
from moonep_comm import (
    CTX_BYTES,
    _JQ_HEAD_T,
    _JQ_JETTY,
    DOORBELL_EVERY,
    URMA_FLAG_FINAL,
    URMA_FLAG_INNER,
    _CTX_LOCAL_WS,
    _CTX_MESH_TABLE,
    _CTX_RANK_ID,
    _CTX_URMA_CONN,
    check_urma_block_limit,
    ctx_field_u64,
    load_urma_pack_table_ub as _load_pack_table_ub,
    make_urma_pack_table,
    make_wqe_rb,
    tensor_address,
    urma_cover_nop,
    urma_ctx_open_addr,
    urma_drain,
    urma_drain_cover,
    urma_ensure_space,
    urma_fill_write,
    urma_flush,
    urma_mesh_open_addr,
    urma_pair_cover_nop,
    urma_pair_doorbell,
    urma_pair_drain_one,
    urma_pair_head_writeback_addr,
    urma_pair_pack_state_addr,
    urma_pair_read_fill,
    urma_pair_submit,
    urma_read_fill,
    urma_submit,
)
from moonep_reduce_grad import _MAX_GRAD_GROUPS, _VL
from _moonep_errors import _moonep_error

# epn 上限由双平面配比表 UB 镜像容量决定（按 epn×6×_MAX_EPN 静态分配）。
_MAX_EPN = MAX_E // 2

# 副本区头部是对称直读控制区：本 rank 基址表 + 各 peer landing 槽 + 落点环，偏移全 rank 一致。
_FOLD_UNROLL = 4


@kernel
class _UrmaReduceAccKernel:
    def __init__(
        self,
        rank_size,
        epn,
        sizes,
        elem_bytes,
        ngroups,
        copy_off,
        chunks,
        blocks,
        grad_bf16,
        grad_fp16=False,
        depth=2,
        ring_off=0,
        cqe_window=0,
        fold_staging_slots=0,
        pair_form=False,
        dualplane_split=False,
    ):
        self._rank_size = int(rank_size)
        self._epn = int(epn)
        self._sizes = tuple(int(s) for s in sizes)
        self._elem_bytes = tuple(int(b) for b in elem_bytes)
        self._ngroups = int(ngroups)
        self._copy_off = int(copy_off)
        self._row_bytes = tuple(s * b for s, b in zip(self._sizes, self._elem_bytes))
        self._chunks = tuple(int(c) for c in chunks)
        self._blocks = int(blocks)
        self._tiles_per_row = sum(
            (int(self._sizes[g]) + int(self._chunks[g]) - 1) // int(self._chunks[g])
            for g in range(int(self._ngroups))
        )
        self._depth = int(depth)
        # 连接形态是编译键位：False=共享单连接批路径，True=per-pair；两形态归并序逐位同构，仅队列面不同。
        self._pair_form = bool(pair_form)
        self._dualplane = bool(dualplane_split)
        self._ring_off = int(ring_off)
        self._cqe_window = int(cqe_window)
        fold_slots = int(fold_staging_slots)
        if fold_slots >= 1:
            fold_slots = min(fold_slots, max(self._rank_size - 1, 1))
        else:
            fold_slots = max(self._rank_size - 1, 1)
        self._fold_staging_slots = fold_slots
        # K 由形状派生（各 chunk 数须整除 K，否则降 1），WQE 数按 RTT 计费。
        wqe_merge_k = URMA_WQE_MERGE_K
        for g in range(self._ngroups):
            if (self._sizes[g] // self._chunks[g]) % wqe_merge_k:
                wqe_merge_k = 1
                break
        self._wqe_merge_k = wqe_merge_k
        # 消费侧 mesh 分流门必须与发射侧同门（wqe_merge_k>=2）；K=1 时发射侧无 mesh WQE，消费侧等 mesh 盖帽 CQE 会永久挂死。
        self._dualplane_merge = bool(dualplane_split) and wqe_merge_k >= 2
        self._slot_pitch = tuple(
            self._chunks[g] * self._elem_bytes[g] for g in range(_MAX_GRAD_GROUPS)
        )
        # 落点环槽数 = (W+2K)×(R−1)，与 host ring_need 同式；等宽组单一区、变宽组按组子区。
        if self._wqe_merge_k >= 2:
            window_slots = self._cqe_window + 2 * self._wqe_merge_k
        else:
            window_slots = self._cqe_window
        self._s_ring = window_slots * max(self._rank_size - 1, 0)
        self._var_ring = len({self._slot_pitch[g] for g in range(self._ngroups)}) > 1
        if self._var_ring:
            grp_ring_off = []
            grp_off = 0
            for g in range(_MAX_GRAD_GROUPS):
                grp_ring_off.append(grp_off)
                grp_off += self._s_ring * self._slot_pitch[g]
            self._grp_ring_off = tuple(grp_ring_off)
            self._ring_stride = self._s_ring * sum(
                self._slot_pitch[g] for g in range(self._ngroups)
            )
        else:
            self._grp_ring_off = (0,) * _MAX_GRAD_GROUPS
            self._ring_stride = self._s_ring * max(self._slot_pitch)
        chunks_per_group = tuple(
            (self._sizes[g] + self._chunks[g] - 1) // self._chunks[g]
            if g < self._ngroups
            else 0
            for g in range(_MAX_GRAD_GROUPS)
        )
        self._tiles_per_row = sum(chunks_per_group)
        group_tile_starts = []
        tile_start = 0
        for chunks_in_group in chunks_per_group:
            group_tile_starts.append(tile_start)
            tile_start += chunks_in_group
        self._group_tile_starts = tuple(group_tile_starts)
        # 确定性归并采用行单写者分区：块 b 负责行 {b, b+blocks, ...}，同行恰一块。
        n_rem = max(self._rank_size - 1, 0)
        self._n_writer = min(n_rem, self._blocks)
        self._per_writer = (
            (n_rem + self._n_writer - 1) // self._n_writer if self._n_writer else 0
        )
        self._n_read = self._blocks
        self._grad_bf16 = bool(grad_bf16)
        self._grad_fp16 = bool(grad_fp16)

    def __call__(
        self,
        k0,
        k1,
        k2,
        gm_order,
        gm_rep_slot,
        gm_epoch,
        gm_params,
        ctx,
        gm_plane,
        gm_bounds,
    ):
        rank_size = self._rank_size
        reals = (k0, k1, k2)
        self._epn = gm_rep_slot.shape[1]
        self._copy_off = dtypes.int64(gm_params[dtypes.int64(0)])
        self._ring_off = dtypes.int64(gm_params[dtypes.int64(1)])
        my_rank_u64 = ctx_field_u64(ctx, _CTX_RANK_ID)
        my_rank = dtypes.int64(my_rank_u64)
        urma_conn = ctx_field_u64(ctx, _CTX_URMA_CONN)
        mesh_table = ctx_field_u64(ctx, _CTX_MESH_TABLE)
        ws_addr = ctx_field_u64(ctx, _CTX_LOCAL_WS)
        if get_block_idx() == (dtypes.int64(0)):
            # epoch 预推进步长按尾屏障形态分流：折入形态 +2，per-pair 独立 barrier +1。
            if const_expr(not self._pair_form):
                epoch_slot_advance_fold(ws_addr, gm_epoch)
            else:
                epoch_slot_advance_addr(ws_addr, gm_epoch)
        epoch = dtypes.uint32(gm_epoch[dtypes.int64(0)])
        grad_dt = (
            dtypes.float16
            if self._grad_fp16
            else (dtypes.bfloat16 if self._grad_bf16 else dtypes.float32)
        )
        max_chunk = max(self._chunks)
        # UB 预算：16 位 chunk 16K 时 acc/seed/out/暂存约 224K < 248K；fp32 下 seed/out 与 acc 别名。
        ub_acc = Buffer(MemLoc.UB, dtypes.float32, make_layout((max_chunk,)))
        if const_expr(self._grad_bf16 or self._grad_fp16):
            ub_seed = Buffer(MemLoc.UB, grad_dt, make_layout((max_chunk,)))
            ub_out = Buffer(MemLoc.UB, grad_dt, make_layout((max_chunk,)))
        else:
            ub_seed = ub_acc
            ub_out = ub_acc
        ub_peer_compact = Buffer(
            MemLoc.UB, dtypes.int32, make_layout((self._rank_size,))
        )
        ub_peer_j = Buffer(MemLoc.UB, dtypes.int32, make_layout((self._rank_size,)))
        # 盖帽账本 W+1 项：第 k 笔的写恒晚于第 k−(W+1) 笔的 drain，写读不重叠。
        ub_covered = Buffer(
            MemLoc.UB, dtypes.uint64, make_layout((self._cqe_window + 1,))
        )
        # 折叠暂存区按块内贡献数使用连续槽；贡献数超过 S 槽时走批次接力，加法序不变。
        ub_s0 = Buffer(
            MemLoc.UB,
            grad_dt,
            make_layout((int(self._fold_staging_slots) * max_chunk,)),
        )
        blk = dtypes.int64(get_block_idx())
        if blk < dtypes.int64(self._n_read):
            # 本 rank 贡献段基址表必须先于头部屏障 flag 发布，flag 前的 data_barrier 保证表全局可见。
            self._publish_base_table(ctx, reals, epoch)
            order_base = tensor_address(gm_order)
            rep_base = tensor_address(gm_rep_slot)
            bounds_base = tensor_address(gm_bounds)
            if const_expr(self._pair_form):
                mesh_pack_table = make_urma_pack_table()
                # 构造期 pack 表整表装载必须先于头部屏障 flag 写（flag WQE 组装要读表）。
                _load_pack_table_ub(mesh_pack_table, ws_addr, rank_size, 1)
                cbd.vec_sync_pipe(cbd.PIPE.MTE2)
                ub_pair_q = Buffer(
                    MemLoc.UB, dtypes.uint64, make_layout((int(rank_size), 10))
                )
                ub_pair_head = Buffer(
                    MemLoc.UB, dtypes.uint64, make_layout((int(rank_size),))
                )
                ub_pair_cq_tail = Buffer(
                    MemLoc.UB, dtypes.uint64, make_layout((int(rank_size),))
                )
                ub_pair_sq_tail = Buffer(
                    MemLoc.UB, dtypes.uint64, make_layout((int(rank_size),))
                )
                urma_pair_pack_state_addr(
                    mesh_table,
                    my_rank,
                    ub_pair_q,
                    ub_pair_head,
                    ub_pair_cq_tail,
                    ub_pair_sq_tail,
                    rank_size,
                )
                wqe_rb = make_wqe_rb()
                self._barrier_flags_put_pair(
                    ctx,
                    blk,
                    my_rank,
                    my_rank_u64,
                    rank_size - 1,
                    self._n_writer,
                    self._per_writer,
                    mesh_pack_table,
                    wqe_rb,
                    ub_pair_head,
                    ub_pair_cq_tail,
                    ub_pair_sq_tail,
                    gm_epoch,
                )
                tile_begin, tile_end = self._det_bounds_read(bounds_base, blk)
                # pair 面盖帽账本按 (tile 序 mod (W+1))×R + peer 记账，消费侧同键对齐 drain；不同 peer 互不等待，避免互等死锁。
                ub_mesh_covered = Buffer(
                    MemLoc.UB,
                    dtypes.uint64,
                    make_layout(((int(self._cqe_window) + 1) * int(self._rank_size),)),
                )
                ub_mesh_batch = Buffer(
                    MemLoc.UB,
                    dtypes.int64,
                    make_layout((int(self._rank_size) * 4,)),
                )
                for pi in cannbotdsl.range(
                    dtypes.int64(0),
                    dtypes.int64(int(self._rank_size) * 4),
                    dtypes.int64(1),
                ):
                    ub_mesh_batch[pi] = dtypes.int64(0)
                self._det_merge_tiles_pair(
                    reals,
                    ctx,
                    my_rank,
                    epoch,
                    order_base,
                    rep_base,
                    tile_begin,
                    tile_end,
                    ub_acc,
                    ub_s0,
                    ub_seed,
                    ub_out,
                    ub_peer_compact,
                    ub_peer_j,
                    mesh_pack_table,
                    wqe_rb,
                    ub_pair_q,
                    ub_pair_head,
                    ub_pair_cq_tail,
                    ub_pair_sq_tail,
                    ub_mesh_covered,
                    ub_mesh_batch,
                )
            else:
                # 共享形态：pack 表 + WQE 暂存环 + 每 block 独占 jetty；block 数超限由 check_urma_block_limit 拦截。
                pack_table = make_urma_pack_table()
                _load_pack_table_ub(pack_table, ws_addr, rank_size, 0)
                cbd.vec_sync_pipe(cbd.PIPE.MTE2)
                wqe_rb = make_wqe_rb()
                jq, head, cq_tail, sq_tail = urma_ctx_open_addr(urma_conn)
                head, cq_tail, sq_tail = self._barrier_flags_put_urma(
                    ctx,
                    blk,
                    my_rank,
                    my_rank_u64,
                    rank_size - 1,
                    self._n_writer,
                    self._per_writer,
                    pack_table,
                    wqe_rb,
                    jq,
                    head,
                    cq_tail,
                    sq_tail,
                    gm_epoch,
                )
                tile_begin, tile_end = self._det_bounds_read(bounds_base, blk)
                if const_expr(self._dualplane):
                    mesh_pack_table = make_urma_pack_table()
                    _load_pack_table_ub(mesh_pack_table, ws_addr, rank_size, 1)
                    ub_pair_q = Buffer(
                        MemLoc.UB, dtypes.uint64, make_layout((int(rank_size), 10))
                    )
                    ub_pair_head = Buffer(
                        MemLoc.UB, dtypes.uint64, make_layout((int(rank_size),))
                    )
                    ub_pair_cq_tail = Buffer(
                        MemLoc.UB, dtypes.uint64, make_layout((int(rank_size),))
                    )
                    ub_pair_sq_tail = Buffer(
                        MemLoc.UB, dtypes.uint64, make_layout((int(rank_size),))
                    )
                    urma_pair_pack_state_addr(
                        mesh_table,
                        my_rank,
                        ub_pair_q,
                        ub_pair_head,
                        ub_pair_cq_tail,
                        ub_pair_sq_tail,
                        rank_size,
                    )
                    ub_plane = Buffer(
                        MemLoc.UB,
                        dtypes.int32,
                        make_layout((_MAX_EPN * _MAX_GRAD_GROUPS * 2,)),
                    )
                    # 盖帽账本消费同键逐 peer 对齐；多贡献不跨 peer 等待，避免互等死锁。
                    ub_mesh_covered = Buffer(
                        MemLoc.UB,
                        dtypes.uint64,
                        make_layout(
                            ((int(self._cqe_window) + 1) * int(self._rank_size),)
                        ),
                    )
                    # 批化发射状态表用一维下标计算：2-D 下标首轴用 range 归纳变量无编译先例。
                    ub_mesh_batch = Buffer(
                        MemLoc.UB,
                        dtypes.int64,
                        make_layout((int(self._rank_size) * 4,)),
                    )
                    for pi in cannbotdsl.range(
                        dtypes.int64(0),
                        dtypes.int64(int(self._rank_size) * 4),
                        dtypes.int64(1),
                    ):
                        ub_mesh_batch[pi] = dtypes.int64(0)
                    plane_src = from_tensor(
                        gm_plane,
                        layout=make_layout((self._epn * _MAX_GRAD_GROUPS * 2,)),
                    )
                    plane_tiler = make_tiler(
                        (self._epn * _MAX_GRAD_GROUPS * 2,), alignment=(1,)
                    )
                    cbd.mem_copy(tile_slice(ub_plane, plane_tiler, (0,)), plane_src)
                    cbd.vec_sync_pipe(cbd.PIPE.MTE2)
                else:
                    mesh_pack_table = pack_table
                    ub_pair_q = ub_covered
                    ub_pair_head = ub_covered
                    ub_pair_cq_tail = ub_covered
                    ub_pair_sq_tail = ub_covered
                    ub_plane = ub_peer_j
                    ub_mesh_covered = ub_covered
                    ub_mesh_batch = ub_covered
                self._det_merge_tiles_wdp(
                    reals,
                    ctx,
                    my_rank,
                    epoch,
                    order_base,
                    rep_base,
                    tile_begin,
                    tile_end,
                    ub_acc,
                    ub_s0,
                    ub_seed,
                    ub_out,
                    ub_peer_compact,
                    ub_peer_j,
                    ub_covered,
                    pack_table,
                    wqe_rb,
                    jq,
                    head,
                    cq_tail,
                    sq_tail,
                    mesh_pack_table,
                    ub_pair_q,
                    ub_pair_head,
                    ub_pair_cq_tail,
                    ub_pair_sq_tail,
                    ub_plane,
                    ub_mesh_covered,
                    ub_mesh_batch,
                )

    @jit
    def _publish_base_table(self, ctx, reals, epoch):
        """把 per-group 贡献段基址发布进 workspace 副本区头部（每轮环槽）。"""
        ring_slot = epoch - (epoch // dtypes.uint32(_TABLE_RING)) * dtypes.uint32(
            _TABLE_RING
        )
        table = make_tensor(
            make_pointer(
                dtypes.uint64,
                dtypes.int64(
                    ctx_field_u64(ctx, _CTX_LOCAL_WS)
                    + dtypes.uint64(HEAP_BASE)
                    + dtypes.uint64(self._copy_off)
                    + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(ring_slot)
                ),
                MemLoc.GM,
            ),
            make_layout((4,)),
        )
        for g in range_constexpr(_MAX_GRAD_GROUPS):
            if g < int(self._ngroups):
                base = tensor_address(reals[g]) + dtypes.uint64(
                    dtypes.int64(self._epn) * dtypes.int64(self._row_bytes[g])
                )
                cbd.scalar.vec_store_bypass(table.ptr(dtypes.int64(g + 1)), base)
        cbd.scalar.vec_store_bypass(table.ptr(0), dtypes.uint64(epoch))

    @jit
    def _barrier_flags_put_urma(
        self,
        ctx,
        blk,
        my_rank,
        my_rank_u64,
        n_peer,
        n_writer,
        per_writer,
        pack_table,
        wqe_rb,
        jq,
        head,
        cq_tail,
        sq_tail,
        gm_epoch,
    ):
        """头部屏障写者（共享单连接批形态）：my flag 以批协议写分管 peer。"""
        epoch_addr = tensor_address(gm_epoch)
        flag_off = dtypes.uint64(HEAP_BASE + BAR_FLAGS_OFF) + my_rank_u64 * (
            dtypes.uint64(4)
        )
        head_start = head
        for slot in range_constexpr(int(per_writer)):
            p_slot = blk + dtypes.int64(slot * int(n_writer))
            if p_slot < dtypes.int64(n_peer):
                peer = p_slot if p_slot < my_rank else p_slot + dtypes.int64(1)
                wqe = wqe_rb.next_write()
                slot_head = head
                head = urma_fill_write(
                    wqe,
                    pack_table,
                    peer,
                    flag_off,
                    epoch_addr,
                    _EPOCH_FLAG_BYTES,
                    head,
                    jq,
                    URMA_FLAG_INNER,
                )
                urma_submit(jq, wqe, slot_head)
                head, cq_tail, sq_tail = urma_ensure_space(
                    jq, wqe_rb, head, cq_tail, sq_tail
                )
        if head != head_start:
            head = urma_cover_nop(jq, wqe_rb.next_write(), head)
            urma_flush(jq[_JQ_JETTY], head)
            cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        return head, cq_tail, sq_tail

    @jit
    def _barrier_flags_put_pair(
        self,
        ctx,
        blk,
        my_rank,
        my_rank_u64,
        n_peer,
        n_writer,
        per_writer,
        mesh_pack_table,
        wqe_rb,
        ub_pair_head,
        ub_pair_cq_tail,
        ub_pair_sq_tail,
        gm_epoch,
    ):
        """头部屏障写者（per-pair 连接形态）：my flag 经各分管 peer 的单"""
        epoch_addr = tensor_address(gm_epoch)
        flag_off = dtypes.uint64(HEAP_BASE + BAR_FLAGS_OFF) + my_rank_u64 * (
            dtypes.uint64(4)
        )
        for slot in range_constexpr(int(per_writer)):
            p_slot = blk + dtypes.int64(slot * int(n_writer))
            if p_slot < dtypes.int64(n_peer):
                peer = p_slot if p_slot < my_rank else p_slot + dtypes.int64(1)
                jq_p, head_p, cq_p, sq_p = urma_mesh_open_addr(
                    ctx_field_u64(ctx, _CTX_MESH_TABLE), peer
                )
                wqe = wqe_rb.next_write()
                slot_head = head_p
                head_p = urma_fill_write(
                    wqe,
                    mesh_pack_table,
                    peer,
                    flag_off,
                    epoch_addr,
                    _EPOCH_FLAG_BYTES,
                    head_p,
                    jq_p,
                    URMA_FLAG_FINAL,
                )
                urma_submit(jq_p, wqe, slot_head)
                urma_flush(jq_p[_JQ_JETTY], head_p)
                cq_p, sq_p = urma_drain(jq_p[_JQ_JETTY], 1, cq_p, sq_p)
                cannbotdsl.scalar.vec_store_bypass(jq_p[_JQ_HEAD_T].ptr(0), head_p)
                ub_pair_head[peer] = head_p
                ub_pair_cq_tail[peer] = cq_p
                ub_pair_sq_tail[peer] = sq_p

    @jit
    def _fetch_peer_bases_batch(
        self, ctx, my_rank, epoch, pack_table, wqe_rb, jq, head, cq_tail, sq_tail
    ):
        """批路径表拉取：全部 peer「先发后等」（单 flush + 批覆盖 drain）。"""
        n_peer = int(self._rank_size - 1)
        ring_slot = epoch - (epoch // dtypes.uint32(_TABLE_RING)) * dtypes.uint32(
            _TABLE_RING
        )
        ws_base = (
            ctx_field_u64(ctx, _CTX_LOCAL_WS)
            + dtypes.uint64(HEAP_BASE)
            + dtypes.uint64(self._copy_off)
        )
        table_off = (
            dtypes.uint64(HEAP_BASE)
            + dtypes.uint64(self._copy_off)
            + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(ring_slot)
        )
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_peer - 1), dtypes.int64(1)
        ):
            peer_rank = t
            if peer_rank >= my_rank:
                peer_rank = peer_rank + dtypes.int64(1)
            landing = ws_base + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(
                t + dtypes.int64(1 + _TABLE_RING)
            )
            slot = wqe_rb.next_write()
            next_head = urma_read_fill(
                slot,
                pack_table,
                peer_rank,
                table_off,
                landing,
                _TABLE_STRIDE,
                head,
                jq,
                URMA_FLAG_INNER,
                False,
            )
            urma_submit(jq, slot, head)
            head = next_head
        if n_peer >= 1:
            # 批内只有末笔 FINAL 盖帽产生 CQE，单 CQE 回收整批。
            last = dtypes.int64(n_peer - 1)
            peer_rank = last
            if peer_rank >= my_rank:
                peer_rank = peer_rank + dtypes.int64(1)
            landing = ws_base + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(
                last + dtypes.int64(1 + _TABLE_RING)
            )
            slot = wqe_rb.next_write()
            next_head = urma_read_fill(
                slot,
                pack_table,
                peer_rank,
                table_off,
                landing,
                _TABLE_STRIDE,
                head,
                jq,
                URMA_FLAG_FINAL,
                False,
            )
            urma_submit(jq, slot, head)
            head = next_head
        urma_flush(jq[_JQ_JETTY], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_peer), dtypes.int64(1)
        ):
            landing = ws_base + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(
                t + dtypes.int64(1 + _TABLE_RING)
            )
            marker = make_tensor(
                make_pointer(dtypes.uint32, dtypes.int64(landing), MemLoc.GM),
                make_layout((1,)),
            )
            word = dtypes.uint32(cbd.scalar.load_bypass(marker.ptr(0)))
            while word != epoch:
                cbd.vec_busy_wait(marker[0], word, cmp=cbd.CmpOp.EQ)
                word = dtypes.uint32(cbd.scalar.load_bypass(marker.ptr(0)))
        return head, cq_tail, sq_tail

    @jit
    def _peer_base(self, ctx, peer_compact, g):
        """landing 槽内对端 peer 的第 g 组贡献段基址（u64 GM 读）。"""
        landing = (
            ctx_field_u64(ctx, _CTX_LOCAL_WS)
            + dtypes.uint64(HEAP_BASE)
            + dtypes.uint64(self._copy_off)
            + dtypes.uint64(_TABLE_STRIDE)
            * dtypes.uint64(peer_compact + 1 + _TABLE_RING)
        )
        slot = make_tensor(
            make_pointer(dtypes.uint64, dtypes.int64(landing), MemLoc.GM),
            make_layout((4,)),
        )
        return dtypes.uint64(slot[dtypes.int64(g) + dtypes.int64(1)])

    @jit
    def _ws_read_i64(self, base, elem_off):
        """plan workspace 表 i64 元素的 GM 标量读（load_bypass）。"""
        t = make_tensor(
            make_pointer(
                dtypes.int64,
                base + dtypes.uint64(elem_off) * dtypes.uint64(8),
                MemLoc.GM,
            ),
            make_layout((1,)),
        )
        return dtypes.int64(cbd.scalar.load_bypass(t.ptr(0)))

    @jit
    def _det_bounds_read(self, bounds_base, blk):
        """本块的等负载 tile 区间 [begin, end)。"""
        begin = self._ws_read_i64(bounds_base, blk)
        end = self._ws_read_i64(bounds_base, blk + dtypes.int64(1))
        return begin, end

    @jit
    def _det_read_j(self, order_base, rep_base, i, p_actual, my_rank, rank_size):
        """etc_inv[i, p_actual] 的 plan workspace 双表直读（load_bypass）。"""
        epn = dtypes.int64(self._epn)
        e = my_rank * epn + i
        o_t = make_tensor(
            make_pointer(
                dtypes.int32,
                order_base + dtypes.uint64(e * rank_size + p_actual) * dtypes.uint64(4),
                MemLoc.GM,
            ),
            make_layout((1,)),
        )
        ord_val = dtypes.int32(cbd.scalar.load_bypass(o_t.ptr(0)))
        j = dtypes.int64(-1)
        if ord_val >= dtypes.int32(_ORDER_FIRST_REPLICA):
            r_t = make_tensor(
                make_pointer(
                    dtypes.int32,
                    rep_base + dtypes.uint64(p_actual * epn + i) * dtypes.uint64(4),
                    MemLoc.GM,
                ),
                make_layout((1,)),
            )
            j = dtypes.int64(cbd.scalar.load_bypass(r_t.ptr(0)))
        return j

    @jit
    def _det_build_peer_row(
        self,
        order_base,
        rep_base,
        i,
        my_rank,
        rank_size,
        ub_peer_compact,
        ub_peer_j,
    ):
        """压缩本行的贡献 peer 集合（保持 rank 升序）。"""
        count = dtypes.int32(0)
        for p_actual in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(rank_size), dtypes.int64(1)
        ):
            if p_actual != my_rank:
                j = self._det_read_j(
                    order_base, rep_base, i, p_actual, my_rank, rank_size
                )
                if j >= dtypes.int64(0):
                    if p_actual < my_rank:
                        ub_peer_compact[dtypes.int64(count)] = dtypes.int32(p_actual)
                    else:
                        ub_peer_compact[dtypes.int64(count)] = dtypes.int32(
                            p_actual - dtypes.int64(1)
                        )
                    ub_peer_j[dtypes.int64(count)] = dtypes.int32(j)
                    count = count + dtypes.int32(1)
        return count

    @jit
    def _det_wait_peer_flags(self, ctx, my_rank, epoch):
        """等全部 peer 的入槽 flag（本块逐 peer 远读：对端 kernel 启动即"""
        rank_size = int(self._rank_size)
        for p in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(rank_size), dtypes.int64(1)
        ):
            if p != my_rank:
                spin_u32_ge_ws(
                    ctx_field_u64(ctx, _CTX_LOCAL_WS),
                    dtypes.uint64(HEAP_BASE + BAR_FLAGS_OFF)
                    + dtypes.uint64(p) * dtypes.uint64(4),
                    epoch,
                )

    @jit
    def _det_ring_slot_addr_w(self, ctx, g, s):
        """落点环槽的 GM 绝对地址（u64）——贡献计数取模。"""
        ring_base = (
            ctx_field_u64(ctx, _CTX_LOCAL_WS)
            + dtypes.uint64(HEAP_BASE)
            + dtypes.uint64(self._ring_off)
        )
        blk = dtypes.int64(get_block_idx())
        s_ring = dtypes.int64(int(self._s_ring))
        slot = s - (s // s_ring) * s_ring
        addr = (
            ring_base
            + dtypes.uint64(blk) * dtypes.uint64(int(self._ring_stride))
            + dtypes.uint64(slot) * dtypes.uint64(int(self._slot_pitch[g]))
        )
        if const_expr(bool(self._var_ring)):
            addr = addr + dtypes.uint64(int(self._grp_ring_off[g]))
        return addr

    @jit
    def _det_tile_issue_wdp(
        self,
        ctx,
        c,
        g,
        n_valid,
        ub_peer_compact,
        ub_peer_j,
        my_rank,
        pack_table,
        wqe_rb,
        jq,
        head,
        batched,
        s_issue0,
        s_issue1,
        s_issue2,
        i,
        mesh_pack_table,
        ub_pair_q,
        ub_pair_head,
        ub_plane,
        win_seq,
        ub_mesh_covered,
        ub_mesh_batch,
    ):
        """发射领先窗的 tile 发射侧：INNER 直读落计数环槽 + NOP 盖帽不等待。"""
        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_issue = s_issue0
            elif const_expr(g == 1):
                s_issue = s_issue1
            else:
                s_issue = s_issue2
        else:
            s_issue = s_issue0
        if const_expr(int(self._wqe_merge_k) >= 2):
            merge_k = int(self._wqe_merge_k)
            j_grp = c - (c // merge_k) * merge_k
            if n_valid > dtypes.int32(0) and j_grp == dtypes.int64(0):
                s_ring = dtypes.int64(int(self._s_ring))
                span = dtypes.int64(n_valid) * dtypes.int64(merge_k)
                if s_issue + span > s_ring:
                    s_issue = dtypes.int64(0)
                # mesh 面每 tile 的 K 合并 WQE 与共享面写同一落点环槽布局，消费侧折叠序一致。
                any_shared = dtypes.int64(0)
                plane_m = dtypes.int64(0)
                plane_s = dtypes.int64(1)
                if const_expr(self._dualplane):
                    plane_off = dtypes.int64((i * 3 + g) * 2)
                    plane_m = dtypes.int64(ub_plane[plane_off])
                    plane_s = dtypes.int64(ub_plane[plane_off + dtypes.int64(1)])
                for t in cannbotdsl.range(
                    dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
                ):
                    j_i = dtypes.int64(ub_peer_j[t])
                    go_mesh_t = False
                    if const_expr(self._dualplane):
                        if plane_m > dtypes.int64(0) and j_i >= dtypes.int64(0):
                            seg_t = (c // dtypes.int64(merge_k)) * dtypes.int64(
                                n_valid
                            ) + dtypes.int64(t)
                            hi = ((seg_t + dtypes.int64(1)) * plane_m) // plane_s
                            lo = (seg_t * plane_m) // plane_s
                            if hi > lo:
                                go_mesh_t = True
                                peer_chk = dtypes.int64(ub_peer_compact[t])
                                if peer_chk >= my_rank:
                                    peer_chk = peer_chk + dtypes.int64(1)
                                if dtypes.uint64(
                                    ub_pair_q[peer_chk, 1]
                                ) == dtypes.uint64(0):
                                    go_mesh_t = False
                    if go_mesh_t:
                        chunk = int(self._chunks[g])
                        elem = 2 if (self._grad_bf16 or self._grad_fp16) else 4
                        slot_addr = self._det_ring_slot_addr_w(
                            ctx, g, s_issue + t * merge_k
                        )
                        peer_compact = dtypes.int64(ub_peer_compact[t])
                        base = self._peer_base(ctx, peer_compact, g)
                        remote_addr = base + dtypes.uint64(
                            j_i * int(self._row_bytes[g]) + c * chunk * elem
                        )
                        peer_rank = peer_compact
                        if peer_rank >= my_rank:
                            peer_rank = peer_rank + dtypes.int64(1)
                        head_m = dtypes.uint64(ub_pair_head[peer_rank])
                        sq_depth = dtypes.uint64(ub_pair_q[peer_rank, 1])
                        wqe = wqe_rb.next_write()
                        # submit 必须用本笔 WQE 的槽位号 slot_head，而不是 fill 返回的推进后 head，否则会写错 SQ 槽。
                        slot_head_m = head_m
                        head_m = urma_pair_read_fill(
                            wqe,
                            mesh_pack_table,
                            peer_rank,
                            remote_addr,
                            slot_addr,
                            chunk * elem * merge_k,
                            slot_head_m,
                            sq_depth,
                            URMA_FLAG_INNER,
                            True,
                        )
                        urma_pair_submit(ub_pair_q, peer_rank, wqe, slot_head_m)
                        window_mod_m = dtypes.int64(int(self._cqe_window) + 1)
                        idx_m = win_seq - (win_seq // window_mod_m) * window_mod_m
                        ub_pair_head[peer_rank] = head_m
                        b4 = peer_rank * dtypes.int64(4)
                        cnt_m = dtypes.int64(ub_mesh_batch[b4]) + dtypes.int64(1)
                        if cnt_m == dtypes.int64(DOORBELL_EVERY):
                            head_m = urma_pair_cover_nop(
                                ub_pair_q, peer_rank, wqe_rb.next_write(), head_m
                            )
                            cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                            cbd.scalar.data_barrier()
                            urma_pair_doorbell(ub_pair_q, peer_rank, head_m)
                            ub_pair_head[peer_rank] = head_m
                            ub_mesh_batch[b4] = dtypes.int64(0)
                            ub_mesh_batch[b4 + dtypes.int64(2)] = dtypes.int64(
                                ub_mesh_batch[b4 + dtypes.int64(2)]
                            ) + dtypes.int64(1)
                        else:
                            ub_mesh_batch[b4] = cnt_m
                        target_m = dtypes.int64(ub_mesh_batch[b4 + dtypes.int64(2)])
                        if dtypes.int64(ub_mesh_batch[b4]) > dtypes.int64(0):
                            target_m = target_m + dtypes.int64(1)
                        ub_mesh_covered[idx_m * int(self._rank_size) + peer_rank] = (
                            dtypes.uint64(target_m)
                        )
                    else:
                        if j_i >= dtypes.int64(0):
                            any_shared = dtypes.int64(1)
                            chunk = int(self._chunks[g])
                            elem = 2 if (self._grad_bf16 or self._grad_fp16) else 4
                            slot_addr = self._det_ring_slot_addr_w(
                                ctx, g, s_issue + t * merge_k
                            )
                            peer_compact = dtypes.int64(ub_peer_compact[t])
                            base = self._peer_base(ctx, peer_compact, g)
                            remote_addr = base + dtypes.uint64(
                                j_i * int(self._row_bytes[g]) + c * chunk * elem
                            )
                            peer_rank = peer_compact
                            if peer_rank >= my_rank:
                                peer_rank = peer_rank + dtypes.int64(1)
                            wqe = wqe_rb.next_write()
                            next_head = urma_read_fill(
                                wqe,
                                pack_table,
                                peer_rank,
                                remote_addr,
                                slot_addr,
                                chunk * elem * merge_k,
                                head,
                                jq,
                                URMA_FLAG_INNER,
                                True,
                            )
                            urma_submit(jq, wqe, head)
                            head = next_head
                            batched = batched + dtypes.int64(1)
                            if batched == dtypes.int64(DOORBELL_EVERY):
                                urma_flush(jq[_JQ_JETTY], head)
                                batched = dtypes.int64(0)
                if any_shared == dtypes.int64(1):
                    head = urma_cover_nop(jq, wqe_rb.next_write(), head)
                    urma_flush(jq[_JQ_JETTY], head)
                s_issue = s_issue + dtypes.int64(n_valid) * dtypes.int64(merge_k)
        elif n_valid > dtypes.int32(0):
            for t in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
            ):
                j_i = dtypes.int64(ub_peer_j[t])
                if j_i >= dtypes.int64(0):
                    chunk = int(self._chunks[g])
                    elem = 2 if (self._grad_bf16 or self._grad_fp16) else 4
                    slot_addr = self._det_ring_slot_addr_w(ctx, g, s_issue)
                    peer_compact = dtypes.int64(ub_peer_compact[t])
                    base = self._peer_base(ctx, peer_compact, g)
                    remote_addr = base + dtypes.uint64(
                        j_i * int(self._row_bytes[g]) + c * chunk * elem
                    )
                    peer_rank = peer_compact
                    if peer_rank >= my_rank:
                        peer_rank = peer_rank + dtypes.int64(1)
                    wqe = wqe_rb.next_write()
                    next_head = urma_read_fill(
                        wqe,
                        pack_table,
                        peer_rank,
                        remote_addr,
                        slot_addr,
                        chunk * elem,
                        head,
                        jq,
                        URMA_FLAG_INNER,
                        True,
                    )
                    urma_submit(jq, wqe, head)
                    head = next_head
                    s_issue = s_issue + dtypes.int64(1)
                    batched = batched + dtypes.int64(1)
                    if batched == dtypes.int64(DOORBELL_EVERY):
                        urma_flush(jq[_JQ_JETTY], head)
                        batched = dtypes.int64(0)
            head = urma_cover_nop(jq, wqe_rb.next_write(), head)
            urma_flush(jq[_JQ_JETTY], head)
        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_issue0 = s_issue
            elif const_expr(g == 1):
                s_issue1 = s_issue
            else:
                s_issue2 = s_issue
        else:
            s_issue0 = s_issue
        return head, batched, s_issue0, s_issue1, s_issue2

    @jit
    def _det_fold_blocks(
        self, ub_stage, ub_seed, ub_out, elem_base, slot_pitch, n_blocks, k_n
    ):
        """折叠累加单遍（多累加器分组展开）：``_FOLD_UNROLL`` 个 ``_VL``"""
        n_groups = int(n_blocks) // _FOLD_UNROLL
        n_main = n_groups * _FOLD_UNROLL
        n_tail = int(n_blocks) - n_main
        group_span = _FOLD_UNROLL * _VL
        base_elem = dtypes.int64(int(elem_base))
        pitch = dtypes.int64(int(slot_pitch))
        out_dt = dtypes.float16 if self._grad_fp16 else dtypes.bfloat16
        with vf(mode="simd"):
            full = full_mask()
            for grp in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(n_groups), dtypes.int64(1)
            ):
                loc = grp * dtypes.int64(group_span)
                seed0 = base_elem + loc
                seed1 = seed0 + dtypes.int64(_VL)
                seed2 = seed0 + dtypes.int64(2 * _VL)
                seed3 = seed0 + dtypes.int64(3 * _VL)
                slot0 = loc
                slot1 = loc + dtypes.int64(_VL)
                slot2 = loc + dtypes.int64(2 * _VL)
                slot3 = loc + dtypes.int64(3 * _VL)
                if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                    r0 = vload(ub_seed, seed0)
                    r1 = vload(ub_seed, seed1)
                    r2 = vload(ub_seed, seed2)
                    r3 = vload(ub_seed, seed3)
                else:
                    r0 = vcast(
                        vload_unpack(ub_seed, seed0, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                    r1 = vcast(
                        vload_unpack(ub_seed, seed1, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                    r2 = vcast(
                        vload_unpack(ub_seed, seed2, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                    r3 = vcast(
                        vload_unpack(ub_seed, seed3, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                for k in cannbotdsl.range(dtypes.int64(0), k_n, dtypes.int64(1)):
                    if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                        koff0 = k * pitch + slot0
                        koff1 = k * pitch + slot1
                        koff2 = k * pitch + slot2
                        koff3 = k * pitch + slot3
                        r0 = vadd(r0, vload(ub_stage, koff0), mask=full)
                        r1 = vadd(r1, vload(ub_stage, koff1), mask=full)
                        r2 = vadd(r2, vload(ub_stage, koff2), mask=full)
                        r3 = vadd(r3, vload(ub_stage, koff3), mask=full)
                    else:
                        koff0 = k * pitch + slot0
                        koff1 = k * pitch + slot1
                        koff2 = k * pitch + slot2
                        koff3 = k * pitch + slot3
                        l0 = vload_unpack(
                            ub_stage, koff0, unpack_mode=UnpackMode.B16_TO_B32
                        )
                        l1 = vload_unpack(
                            ub_stage, koff1, unpack_mode=UnpackMode.B16_TO_B32
                        )
                        l2 = vload_unpack(
                            ub_stage, koff2, unpack_mode=UnpackMode.B16_TO_B32
                        )
                        l3 = vload_unpack(
                            ub_stage, koff3, unpack_mode=UnpackMode.B16_TO_B32
                        )
                        r0 = vadd(r0, vcast(l0, dtypes.float32, mask=full), mask=full)
                        r1 = vadd(r1, vcast(l1, dtypes.float32, mask=full), mask=full)
                        r2 = vadd(r2, vcast(l2, dtypes.float32, mask=full), mask=full)
                        r3 = vadd(r3, vcast(l3, dtypes.float32, mask=full), mask=full)
                if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                    vstore(ub_out, seed0, r0, full)
                    vstore(ub_out, seed1, r1, full)
                    vstore(ub_out, seed2, r2, full)
                    vstore(ub_out, seed3, r3, full)
                else:
                    vstore_pack(
                        ub_out,
                        dtypes.int32(seed0),
                        vcast(r0, out_dt, mask=full, rounding=RoundingMode.RN),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        ub_out,
                        dtypes.int32(seed1),
                        vcast(r1, out_dt, mask=full, rounding=RoundingMode.RN),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        ub_out,
                        dtypes.int32(seed2),
                        vcast(r2, out_dt, mask=full, rounding=RoundingMode.RN),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        ub_out,
                        dtypes.int32(seed3),
                        vcast(r3, out_dt, mask=full, rounding=RoundingMode.RN),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
            for blk in cannbotdsl.range(
                dtypes.int64(n_main), dtypes.int64(n_main + n_tail), dtypes.int64(1)
            ):
                loc = blk * dtypes.int64(_VL)
                seed0 = base_elem + loc
                if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                    r = vload(ub_seed, seed0)
                else:
                    r = vcast(
                        vload_unpack(ub_seed, seed0, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                for k in cannbotdsl.range(dtypes.int64(0), k_n, dtypes.int64(1)):
                    koff = k * pitch + loc
                    if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                        r = vadd(r, vload(ub_stage, koff), mask=full)
                    else:
                        r = vadd(
                            r,
                            vcast(
                                vload_unpack(
                                    ub_stage, koff, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            ),
                            mask=full,
                        )
                if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                    vstore(ub_out, seed0, r, full)
                else:
                    vstore_pack(
                        ub_out,
                        dtypes.int32(seed0),
                        vcast(r, out_dt, mask=full, rounding=RoundingMode.RN),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )

    @jit
    def _det_fold_seed_expand(self, ub_seed, ub_acc, n_elems):
        """批次接力形态的 seed 展开：grad dtype seed → fp32 acc（逐元素"""
        with vf(mode="simd"):
            full = full_mask()
            for off in range_constexpr(0, int(n_elems), _VL):
                vstore(
                    ub_acc,
                    dtypes.int64(off),
                    vcast(
                        vload_unpack(
                            ub_seed,
                            dtypes.int64(off),
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=full,
                    ),
                    full,
                )

    @jit
    def _det_fold_acc_batch(self, ub_stage, ub_acc, slot_pitch, n_blocks, n_b):
        """批次接力形态的单批折叠：acc fp32 + 本批贡献（k 升序）→ acc。"""
        pitch = dtypes.int64(int(slot_pitch))
        with vf(mode="simd"):
            full = full_mask()
            for blk in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(int(n_blocks)), dtypes.int64(1)
            ):
                loc = blk * dtypes.int64(_VL)
                r = vload(ub_acc, loc)
                for k in cannbotdsl.range(dtypes.int64(0), n_b, dtypes.int64(1)):
                    koff = k * pitch + loc
                    if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                        r = vadd(r, vload(ub_stage, koff), mask=full)
                    else:
                        r = vadd(
                            r,
                            vcast(
                                vload_unpack(
                                    ub_stage, koff, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            ),
                            mask=full,
                        )
                vstore(ub_acc, loc, r, full)

    @jit
    def _det_fold_acc_rn(self, ub_acc, ub_out, n_elems):
        """批次接力形态的终轮收口：fp32 acc → 单次 RN → grad dtype"""
        out_dt = dtypes.float16 if self._grad_fp16 else dtypes.bfloat16
        with vf(mode="simd"):
            full = full_mask()
            for off in range_constexpr(0, int(n_elems), _VL):
                vstore_pack(
                    ub_out,
                    dtypes.int32(off),
                    vcast(
                        vload(ub_acc, dtypes.int64(off)),
                        out_dt,
                        mask=full,
                        rounding=RoundingMode.RN,
                    ),
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )

    @jit
    def _det_tile_consume_fold(
        self,
        reals,
        ctx,
        i,
        g,
        c,
        seq,
        n_valid,
        ub_s0,
        ub_acc,
        ub_seed,
        ub_out,
        ub_peer_j,
        ub_covered,
        jq,
        cq_tail,
        sq_tail,
        s_consume0,
        s_consume1,
        s_consume2,
        s_grp0,
        s_grp1,
        s_grp2,
        my_rank,
        ub_peer_compact,
        ub_pair_q,
        ub_pair_head,
        ub_pair_cq_tail,
        ub_pair_sq_tail,
        ub_plane,
        ub_mesh_covered,
        ub_mesh_batch,
        wqe_rb,
    ):
        """发射领先窗的 tile 消费侧（折叠形态）：drain → 拉贡献批 →"""
        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_consume = s_consume0
                s_grp = s_grp0
            elif const_expr(g == 1):
                s_consume = s_consume1
                s_grp = s_grp1
            else:
                s_consume = s_consume2
                s_grp = s_grp2
        else:
            s_consume = s_consume0
            s_grp = s_grp0
        window_mod = dtypes.int64(int(self._cqe_window) + 1)
        idx = seq - (seq // window_mod) * window_mod
        # K 合并形态只有组首 tile 产生 NOP/CQE，drain 也只能在组首执行，否则 CQE 产消失衡。
        drain_ok = const_expr(int(self._wqe_merge_k) < 2)
        if not drain_ok:
            mk_drain = int(self._wqe_merge_k)
            j_grp_drain = c - (c // mk_drain) * mk_drain
            drain_ok = j_grp_drain == dtypes.int64(0)
        if n_valid > dtypes.int32(0) and drain_ok:
            any_shared = dtypes.int64(0)
            plane_m = dtypes.int64(0)
            plane_s = dtypes.int64(1)
            mk_dp = int(self._wqe_merge_k)
            # 组段起点不能再减一次组起点：重复相减会使 g≥1 组落入负偏移，导致平面判定错位和 CQE 漏 drain。
            c_grp = c
            if const_expr(self._dualplane):
                plane_off = dtypes.int64((i * 3 + g) * 2)
                plane_m = dtypes.int64(ub_plane[plane_off])
                plane_s = dtypes.int64(ub_plane[plane_off + dtypes.int64(1)])
            for t in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
            ):
                j_i = dtypes.int64(ub_peer_j[t])
                go_mesh_t = False
                if const_expr(self._dualplane_merge):
                    if plane_m > dtypes.int64(0) and j_i >= dtypes.int64(0):
                        seg_dp_t = (c_grp // dtypes.int64(mk_dp)) * dtypes.int64(
                            n_valid
                        ) + dtypes.int64(t)
                        hi_dp = ((seg_dp_t + dtypes.int64(1)) * plane_m) // plane_s
                        lo_dp = (seg_dp_t * plane_m) // plane_s
                        if hi_dp > lo_dp:
                            go_mesh_t = True
                            peer_chk = dtypes.int64(ub_peer_compact[t])
                            if peer_chk >= my_rank:
                                peer_chk = peer_chk + dtypes.int64(1)
                            if dtypes.uint64(ub_pair_q[peer_chk, 1]) == dtypes.uint64(
                                0
                            ):
                                go_mesh_t = False
                if go_mesh_t:
                    if const_expr(self._dualplane):
                        peer_compact = dtypes.int64(ub_peer_compact[t])
                        peer_rank = peer_compact
                        if peer_rank >= my_rank:
                            peer_rank = peer_rank + dtypes.int64(1)
                        target_m = dtypes.int64(
                            ub_mesh_covered[idx * int(self._rank_size) + peer_rank]
                        )
                        b4c = peer_rank * dtypes.int64(4)
                        if target_m > dtypes.int64(
                            ub_mesh_batch[b4c + dtypes.int64(2)]
                        ):
                            head_c = dtypes.uint64(ub_pair_head[peer_rank])
                            head_c = urma_pair_cover_nop(
                                ub_pair_q, peer_rank, wqe_rb.next_write(), head_c
                            )
                            cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                            cbd.scalar.data_barrier()
                            urma_pair_doorbell(ub_pair_q, peer_rank, head_c)
                            ub_pair_head[peer_rank] = head_c
                            ub_mesh_batch[b4c] = dtypes.int64(0)
                            ub_mesh_batch[b4c + dtypes.int64(2)] = target_m
                        cq_p = dtypes.uint64(ub_pair_cq_tail[peer_rank])
                        sq_p = dtypes.uint64(ub_pair_sq_tail[peer_rank])
                        while (
                            dtypes.int64(ub_mesh_batch[b4c + dtypes.int64(3)])
                            < target_m
                        ):
                            cq_p, sq_p = urma_pair_drain_one(
                                ub_pair_q, peer_rank, cq_p, sq_p
                            )
                            ub_mesh_batch[b4c + dtypes.int64(3)] = dtypes.int64(
                                ub_mesh_batch[b4c + dtypes.int64(3)]
                            ) + dtypes.int64(1)
                        ub_pair_cq_tail[peer_rank] = cq_p
                        ub_pair_sq_tail[peer_rank] = sq_p
                else:
                    if j_i >= dtypes.int64(0):
                        any_shared = dtypes.int64(1)
            if any_shared == dtypes.int64(1):
                covered = ub_covered[idx]
                cq_tail, sq_tail = urma_drain_cover(jq, covered, cq_tail, sq_tail)
        chunk = int(self._chunks[g])
        n_c = int(self._sizes[g]) // chunk
        tile_idx = i * dtypes.int64(n_c) + c
        grad_dt = (
            dtypes.float16
            if self._grad_fp16
            else (dtypes.bfloat16 if self._grad_bf16 else dtypes.float32)
        )
        home_tile = tile_slice(reals[g], (chunk,), (tile_idx,))
        # 读策略用 NOTALLOC_CI 绕开 L2：引擎写入的环槽行若命中陈旧 L2 行会被遮蔽。
        _pull_opts = cbd.copy_options(l2_cache_ctl=6)
        # fp32 下 seed/out 与 acc 别名，折叠遍内先读后写同址，靠程序序保序。
        mem_copy(tile_slice(ub_seed, (chunk,), (0,)), home_tile, options=_pull_opts)
        k_total = dtypes.int64(0)
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
        ):
            j_i = dtypes.int64(ub_peer_j[t])
            if j_i >= dtypes.int64(0):
                k_total = k_total + dtypes.int64(1)
        if k_total <= dtypes.int64(int(self._fold_staging_slots)):
            k_n = dtypes.int64(0)
            for t in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
            ):
                j_i = dtypes.int64(ub_peer_j[t])
                if j_i >= dtypes.int64(0):
                    if const_expr(int(self._wqe_merge_k) >= 2):
                        mk = int(self._wqe_merge_k)
                        jg = c - (c // mk) * mk
                        slot_addr = self._det_ring_slot_addr_w(
                            ctx, g, s_grp + k_n * mk + jg
                        )
                    else:
                        slot_addr = self._det_ring_slot_addr_w(ctx, g, s_consume)
                    scratch = make_tensor(
                        make_pointer(grad_dt, dtypes.int64(slot_addr), MemLoc.GM),
                        make_layout((chunk,)),
                    )
                    mem_copy(
                        tile_slice(ub_s0, (chunk,), (k_n,)),
                        scratch,
                        options=_pull_opts,
                    )
                    if const_expr(int(self._wqe_merge_k) < 2):
                        s_consume = s_consume + dtypes.int64(1)
                    k_n = k_n + dtypes.int64(1)
            # 全管栅栏保证：本 tile 拉拷贝（MTE2）先于 vf 读，上一 tile 写回（MTE3）先于本 tile 写 ub_out。
            cbd.vec_pipe_barrier(cbd.PIPE.ALL)
            cbd.scalar.data_barrier()
            self._det_fold_blocks(ub_s0, ub_seed, ub_out, 0, chunk, chunk // _VL, k_n)
        else:
            # 贡献数超过暂存槽时逐批折叠入 fp32 acc，批间经 fp32 暂存保值，加法序与单批全量逐位一致。
            if const_expr(self._grad_bf16 or self._grad_fp16):
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                cbd.scalar.data_barrier()
                self._det_fold_seed_expand(ub_seed, ub_acc, chunk)
            stage_s = dtypes.int64(int(self._fold_staging_slots))
            n_batches = (k_total + stage_s - dtypes.int64(1)) // stage_s
            for b in cannbotdsl.range(dtypes.int64(0), n_batches, dtypes.int64(1)):
                k_lo = b * stage_s
                k_hi = k_lo + stage_s
                if k_hi > k_total:
                    k_hi = k_total
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                cbd.scalar.data_barrier()
                k_cnt = dtypes.int64(0)
                for t in cannbotdsl.range(
                    dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
                ):
                    j_i = dtypes.int64(ub_peer_j[t])
                    if j_i >= dtypes.int64(0):
                        if k_cnt >= k_lo and k_cnt < k_hi:
                            if const_expr(int(self._wqe_merge_k) >= 2):
                                mk = int(self._wqe_merge_k)
                                jg = c - (c // mk) * mk
                                slot_addr = self._det_ring_slot_addr_w(
                                    ctx, g, s_grp + k_cnt * mk + jg
                                )
                            else:
                                slot_addr = self._det_ring_slot_addr_w(
                                    ctx, g, s_consume
                                )
                            scratch = make_tensor(
                                make_pointer(
                                    grad_dt,
                                    dtypes.int64(slot_addr),
                                    MemLoc.GM,
                                ),
                                make_layout((chunk,)),
                            )
                            mem_copy(
                                tile_slice(ub_s0, (chunk,), (k_cnt - k_lo,)),
                                scratch,
                                options=_pull_opts,
                            )
                            if const_expr(int(self._wqe_merge_k) < 2):
                                s_consume = s_consume + dtypes.int64(1)
                        k_cnt = k_cnt + dtypes.int64(1)
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                cbd.scalar.data_barrier()
                self._det_fold_acc_batch(
                    ub_s0, ub_acc, chunk, chunk // _VL, k_hi - k_lo
                )
            if const_expr(self._grad_bf16 or self._grad_fp16):
                self._det_fold_acc_rn(ub_acc, ub_out, chunk)
        mem_copy(home_tile, tile_slice(ub_out, (chunk,), (0,)))
        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_consume0 = s_consume
            elif const_expr(g == 1):
                s_consume1 = s_consume
            else:
                s_consume2 = s_consume
        else:
            s_consume0 = s_consume
        return (cq_tail, sq_tail, s_consume0, s_consume1, s_consume2)

    @jit
    def _mesh_flush_pending(self, ub_pair_q, ub_pair_head, ub_mesh_batch, wqe_rb):
        """双平面 mesh 面残批盖帽（发射前沿耗尽/kernel 尾的批尾冲刷）。"""
        rank_size = int(self._rank_size)
        for pi in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(rank_size), dtypes.int64(1)
        ):
            b4 = pi * dtypes.int64(4)
            cnt_m = dtypes.int64(ub_mesh_batch[b4])
            if cnt_m > dtypes.int64(0):
                head_m = dtypes.uint64(ub_pair_head[pi])
                head_m = urma_pair_cover_nop(ub_pair_q, pi, wqe_rb.next_write(), head_m)
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                cbd.scalar.data_barrier()
                urma_pair_doorbell(ub_pair_q, pi, head_m)
                ub_pair_head[pi] = head_m
                ub_mesh_batch[b4] = dtypes.int64(0)
                ub_mesh_batch[b4 + dtypes.int64(2)] = dtypes.int64(
                    ub_mesh_batch[b4 + dtypes.int64(2)]
                ) + dtypes.int64(1)

    @jit
    def _det_merge_tiles_wdp(
        self,
        reals,
        ctx,
        my_rank,
        epoch,
        order_base,
        rep_base,
        tile_begin,
        tile_end,
        ub_acc,
        ub_s0,
        ub_seed,
        ub_out,
        ub_peer_compact,
        ub_peer_j,
        ub_covered,
        pack_table,
        wqe_rb,
        jq,
        head,
        cq_tail,
        sq_tail,
        mesh_pack_table,
        ub_pair_q,
        ub_pair_head,
        ub_pair_cq_tail,
        ub_pair_sq_tail,
        ub_plane,
        ub_mesh_covered,
        ub_mesh_batch,
    ):
        """发射领先窗滑窗主循环（W 深）：prologue 发 W → 稳态消费 1 发 1"""
        rank_size = int(self._rank_size)
        window = int(self._cqe_window)
        self._det_wait_peer_flags(ctx, my_rank, epoch)
        head, cq_tail, sq_tail = self._fetch_peer_bases_batch(
            ctx, my_rank, epoch, pack_table, wqe_rb, jq, head, cq_tail, sq_tail
        )
        tiles_per_row = dtypes.int64(self._tiles_per_row)
        window_mod = dtypes.int64(window + 1)
        start1 = dtypes.int64(self._group_tile_starts[1])
        start2 = dtypes.int64(self._group_tile_starts[2])
        total = tile_end - tile_begin
        row_in_buf = dtypes.int64(-1)
        n_valid_buf = dtypes.int32(0)
        s_issue0 = dtypes.int64(0)
        s_issue1 = dtypes.int64(0)
        s_issue2 = dtypes.int64(0)
        s_consume0 = dtypes.int64(0)
        s_consume1 = dtypes.int64(0)
        s_consume2 = dtypes.int64(0)
        s_grp0 = dtypes.int64(0)
        s_grp1 = dtypes.int64(0)
        s_grp2 = dtypes.int64(0)
        batched = dtypes.int64(0)
        prologue_n = dtypes.int64(window)
        if total < prologue_n:
            prologue_n = total
        for k in cannbotdsl.range(dtypes.int64(0), prologue_n, dtypes.int64(1)):
            tile_id = tile_begin + k
            i = tile_id // tiles_per_row
            tile_in_row = tile_id - i * tiles_per_row
            if i != row_in_buf:
                row_in_buf = i
                n_valid_buf = self._det_build_peer_row(
                    order_base,
                    rep_base,
                    i,
                    my_rank,
                    rank_size,
                    ub_peer_compact,
                    ub_peer_j,
                )
            if tile_in_row < start1:
                head, batched, s_issue0, s_issue1, s_issue2 = self._det_tile_issue_wdp(
                    ctx,
                    tile_in_row,
                    0,
                    n_valid_buf,
                    ub_peer_compact,
                    ub_peer_j,
                    my_rank,
                    pack_table,
                    wqe_rb,
                    jq,
                    head,
                    batched,
                    s_issue0,
                    s_issue1,
                    s_issue2,
                    i,
                    mesh_pack_table,
                    ub_pair_q,
                    ub_pair_head,
                    ub_plane,
                    k,
                    ub_mesh_covered,
                    ub_mesh_batch,
                )
            if tile_in_row >= start1 and tile_in_row < start2:
                head, batched, s_issue0, s_issue1, s_issue2 = self._det_tile_issue_wdp(
                    ctx,
                    tile_in_row - start1,
                    1,
                    n_valid_buf,
                    ub_peer_compact,
                    ub_peer_j,
                    my_rank,
                    pack_table,
                    wqe_rb,
                    jq,
                    head,
                    batched,
                    s_issue0,
                    s_issue1,
                    s_issue2,
                    i,
                    mesh_pack_table,
                    ub_pair_q,
                    ub_pair_head,
                    ub_plane,
                    k,
                    ub_mesh_covered,
                    ub_mesh_batch,
                )
            if tile_in_row >= start2:
                head, batched, s_issue0, s_issue1, s_issue2 = self._det_tile_issue_wdp(
                    ctx,
                    tile_in_row - start2,
                    2,
                    n_valid_buf,
                    ub_peer_compact,
                    ub_peer_j,
                    my_rank,
                    pack_table,
                    wqe_rb,
                    jq,
                    head,
                    batched,
                    s_issue0,
                    s_issue1,
                    s_issue2,
                    i,
                    mesh_pack_table,
                    ub_pair_q,
                    ub_pair_head,
                    ub_plane,
                    k,
                    ub_mesh_covered,
                    ub_mesh_batch,
                )
            if n_valid_buf > dtypes.int32(0):
                idx = k - (k // window_mod) * window_mod
                ub_covered[idx] = head
        for seq in cannbotdsl.range(dtypes.int64(0), total, dtypes.int64(1)):
            tile_id = tile_begin + seq
            i = tile_id // tiles_per_row
            tile_in_row = tile_id - i * tiles_per_row
            if i != row_in_buf:
                row_in_buf = i
                n_valid_buf = self._det_build_peer_row(
                    order_base,
                    rep_base,
                    i,
                    my_rank,
                    rank_size,
                    ub_peer_compact,
                    ub_peer_j,
                )
            if const_expr(int(self._wqe_merge_k) >= 2):
                mk_c = int(self._wqe_merge_k)
                jg_c = tile_id - (tile_id // mk_c) * mk_c
                if n_valid_buf > dtypes.int32(0) and jg_c == dtypes.int64(0):
                    s_ring_c = dtypes.int64(int(self._s_ring))
                    span_c = dtypes.int64(n_valid_buf) * dtypes.int64(mk_c)
                    if const_expr(bool(self._var_ring)):
                        if tile_in_row < start1:
                            if s_consume0 + span_c > s_ring_c:
                                s_consume0 = dtypes.int64(0)
                            s_grp0 = s_consume0
                            s_consume0 = s_consume0 + span_c
                        if tile_in_row >= start1 and tile_in_row < start2:
                            if s_consume1 + span_c > s_ring_c:
                                s_consume1 = dtypes.int64(0)
                            s_grp1 = s_consume1
                            s_consume1 = s_consume1 + span_c
                        if tile_in_row >= start2:
                            if s_consume2 + span_c > s_ring_c:
                                s_consume2 = dtypes.int64(0)
                            s_grp2 = s_consume2
                            s_consume2 = s_consume2 + span_c
                    else:
                        if s_consume0 + span_c > s_ring_c:
                            s_consume0 = dtypes.int64(0)
                        s_grp0 = s_consume0
                        s_consume0 = s_consume0 + span_c
            if n_valid_buf > dtypes.int32(0):
                if tile_in_row < start1:
                    (
                        cq_tail,
                        sq_tail,
                        s_consume0,
                        s_consume1,
                        s_consume2,
                    ) = self._det_tile_consume_fold(
                        reals,
                        ctx,
                        i,
                        0,
                        tile_in_row,
                        seq,
                        n_valid_buf,
                        ub_s0,
                        ub_acc,
                        ub_seed,
                        ub_out,
                        ub_peer_j,
                        ub_covered,
                        jq,
                        cq_tail,
                        sq_tail,
                        s_consume0,
                        s_consume1,
                        s_consume2,
                        s_grp0,
                        s_grp1,
                        s_grp2,
                        my_rank,
                        ub_peer_compact,
                        ub_pair_q,
                        ub_pair_head,
                        ub_pair_cq_tail,
                        ub_pair_sq_tail,
                        ub_plane,
                        ub_mesh_covered,
                        ub_mesh_batch,
                        wqe_rb,
                    )
                if tile_in_row >= start1 and tile_in_row < start2:
                    (
                        cq_tail,
                        sq_tail,
                        s_consume0,
                        s_consume1,
                        s_consume2,
                    ) = self._det_tile_consume_fold(
                        reals,
                        ctx,
                        i,
                        1,
                        tile_in_row - start1,
                        seq,
                        n_valid_buf,
                        ub_s0,
                        ub_acc,
                        ub_seed,
                        ub_out,
                        ub_peer_j,
                        ub_covered,
                        jq,
                        cq_tail,
                        sq_tail,
                        s_consume0,
                        s_consume1,
                        s_consume2,
                        s_grp0,
                        s_grp1,
                        s_grp2,
                        my_rank,
                        ub_peer_compact,
                        ub_pair_q,
                        ub_pair_head,
                        ub_pair_cq_tail,
                        ub_pair_sq_tail,
                        ub_plane,
                        ub_mesh_covered,
                        ub_mesh_batch,
                        wqe_rb,
                    )
                if tile_in_row >= start2:
                    (
                        cq_tail,
                        sq_tail,
                        s_consume0,
                        s_consume1,
                        s_consume2,
                    ) = self._det_tile_consume_fold(
                        reals,
                        ctx,
                        i,
                        2,
                        tile_in_row - start2,
                        seq,
                        n_valid_buf,
                        ub_s0,
                        ub_acc,
                        ub_seed,
                        ub_out,
                        ub_peer_j,
                        ub_covered,
                        jq,
                        cq_tail,
                        sq_tail,
                        s_consume0,
                        s_consume1,
                        s_consume2,
                        s_grp0,
                        s_grp1,
                        s_grp2,
                        my_rank,
                        ub_peer_compact,
                        ub_pair_q,
                        ub_pair_head,
                        ub_pair_cq_tail,
                        ub_pair_sq_tail,
                        ub_plane,
                        ub_mesh_covered,
                        ub_mesh_batch,
                        wqe_rb,
                    )
            nxt = seq + dtypes.int64(window)
            if nxt < total:
                tile_id_n = tile_begin + nxt
                i_n = tile_id_n // tiles_per_row
                tir_n = tile_id_n - i_n * tiles_per_row
                if i_n != row_in_buf:
                    row_in_buf = i_n
                    n_valid_buf = self._det_build_peer_row(
                        order_base,
                        rep_base,
                        i_n,
                        my_rank,
                        rank_size,
                        ub_peer_compact,
                        ub_peer_j,
                    )
                if tir_n < start1:
                    head, batched, s_issue0, s_issue1, s_issue2 = (
                        self._det_tile_issue_wdp(
                            ctx,
                            tir_n,
                            0,
                            n_valid_buf,
                            ub_peer_compact,
                            ub_peer_j,
                            my_rank,
                            pack_table,
                            wqe_rb,
                            jq,
                            head,
                            batched,
                            s_issue0,
                            s_issue1,
                            s_issue2,
                            i_n,
                            mesh_pack_table,
                            ub_pair_q,
                            ub_pair_head,
                            ub_plane,
                            nxt,
                            ub_mesh_covered,
                            ub_mesh_batch,
                        )
                    )
                if tir_n >= start1 and tir_n < start2:
                    head, batched, s_issue0, s_issue1, s_issue2 = (
                        self._det_tile_issue_wdp(
                            ctx,
                            tir_n - start1,
                            1,
                            n_valid_buf,
                            ub_peer_compact,
                            ub_peer_j,
                            my_rank,
                            pack_table,
                            wqe_rb,
                            jq,
                            head,
                            batched,
                            s_issue0,
                            s_issue1,
                            s_issue2,
                            i_n,
                            mesh_pack_table,
                            ub_pair_q,
                            ub_pair_head,
                            ub_plane,
                            nxt,
                            ub_mesh_covered,
                            ub_mesh_batch,
                        )
                    )
                if tir_n >= start2:
                    head, batched, s_issue0, s_issue1, s_issue2 = (
                        self._det_tile_issue_wdp(
                            ctx,
                            tir_n - start2,
                            2,
                            n_valid_buf,
                            ub_peer_compact,
                            ub_peer_j,
                            my_rank,
                            pack_table,
                            wqe_rb,
                            jq,
                            head,
                            batched,
                            s_issue0,
                            s_issue1,
                            s_issue2,
                            i_n,
                            mesh_pack_table,
                            ub_pair_q,
                            ub_pair_head,
                            ub_plane,
                            nxt,
                            ub_mesh_covered,
                            ub_mesh_batch,
                        )
                    )
                if n_valid_buf > dtypes.int32(0):
                    idx_n = nxt - (nxt // window_mod) * window_mod
                    ub_covered[idx_n] = head
            else:
                # const 门隔离共享形态构建：占位 ub_pair_q 不得进入 2-D 访问分支。
                if const_expr(self._dualplane):
                    self._mesh_flush_pending(
                        ub_pair_q, ub_pair_head, ub_mesh_batch, wqe_rb
                    )
        head = urma_cover_nop(jq, wqe_rb.next_write(), head)
        urma_flush(jq[_JQ_JETTY], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        cbd.scalar.vec_store_bypass(jq[_JQ_HEAD_T].ptr(0), head)
        if const_expr(self._dualplane):
            self._mesh_flush_pending(ub_pair_q, ub_pair_head, ub_mesh_batch, wqe_rb)
            for p in range_constexpr(MAX_R):
                if p < rank_size and dtypes.int64(p) != my_rank:
                    if dtypes.uint64(ub_pair_q[p, 1]) != dtypes.uint64(0):
                        jq_m, _h, _cq, _sq = urma_mesh_open_addr(
                            ctx_field_u64(ctx, _CTX_MESH_TABLE), dtypes.int64(p)
                        )
                        sq_tail_tensor = make_tensor(
                            jq_m[_JQ_JETTY].get_sq_tail_ptr(), make_layout((1,))
                        )
                        cbd.scalar.vec_store_bypass(
                            sq_tail_tensor.ptr(0),
                            dtypes.uint32(ub_pair_head[p]),
                        )
                        ub_pair_sq_tail[p] = dtypes.uint64(ub_pair_head[p])
            urma_pair_head_writeback_addr(
                ctx_field_u64(ctx, _CTX_MESH_TABLE),
                my_rank,
                ub_pair_q,
                ub_pair_head,
                rank_size,
            )
        # 尾屏障折入 acc kernel：块完成会合后由会合块写尾 flag，kernel 完成即全组完成。
        if const_expr(not self._pair_form):
            self._det_tail_barrier_fold(
                ctx,
                epoch,
                my_rank,
                rank_size,
                pack_table,
                wqe_rb,
                jq,
                head,
                cq_tail,
                sq_tail,
            )

    @jit
    def _det_tail_barrier_fold(
        self,
        ctx,
        epoch,
        my_rank,
        rank_size,
        pack_table,
        wqe_rb,
        jq,
        head,
        cq_tail,
        sq_tail,
    ):
        """尾屏障折入（共享连接形态）：块完成会合 + 会合块写尾 flag/自旋。"""
        ws = ctx_field_u64(ctx, _CTX_LOCAL_WS)
        my_rank_u64 = dtypes.uint64(my_rank)
        blk = dtypes.int64(get_block_idx())
        n_read = int(self._n_read)
        tail_epoch = epoch + dtypes.uint32(1)
        done_base = ws + dtypes.uint64(HEAP_BASE + REDUCE_BLK_DONE_OFF)
        # 块完成槽用 bypass 写：多块共享同一 cache line，行回写会互相覆盖。
        done_self = make_tensor(
            make_pointer(
                dtypes.uint32,
                dtypes.int64(done_base + dtypes.uint64(blk) * dtypes.uint64(4)),
                MemLoc.GM,
            ),
            make_layout((1,)),
        )
        cbd.scalar.vec_store_bypass(done_self.ptr(0), tail_epoch)
        if blk == dtypes.int64(0):
            for j in cannbotdsl.range(
                dtypes.int64(1), dtypes.int64(n_read), dtypes.int64(1)
            ):
                slot_j = make_tensor(
                    make_pointer(
                        dtypes.uint32,
                        dtypes.int64(done_base + dtypes.uint64(j) * dtypes.uint64(4)),
                        MemLoc.GM,
                    ),
                    make_layout((1,)),
                )
                v = dtypes.uint32(cbd.scalar.load_bypass(slot_j.ptr(0)))
                while dtypes.int32(v - tail_epoch) < 0:
                    cbd.vec_busy_wait(slot_j[0], v, cmp=cbd.CmpOp.EQ)
                    v = dtypes.uint32(cbd.scalar.load_bypass(slot_j.ptr(0)))
            # 尾 flag 值取自已写的槽 0（e+1）；4B 读由引擎执行，bypass 落 L2 后对端可见。
            flag_off = dtypes.uint64(HEAP_BASE + BAR_FLAGS_OFF) + my_rank_u64 * (
                dtypes.uint64(4)
            )
            epoch_src = dtypes.int64(done_base)
            head_start_fold = head
            for p in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(rank_size), dtypes.int64(1)
            ):
                if dtypes.uint64(p) != my_rank_u64:
                    head, cq_tail, sq_tail = urma_ensure_space(
                        jq, wqe_rb, head, cq_tail, sq_tail
                    )
                    wqe = wqe_rb.next_write()
                    slot_head = head
                    head = urma_fill_write(
                        wqe,
                        pack_table,
                        p,
                        flag_off,
                        epoch_src,
                        _EPOCH_FLAG_BYTES,
                        head,
                        jq,
                        URMA_FLAG_INNER,
                    )
                    urma_submit(jq, wqe, slot_head)
            if head != head_start_fold:
                urma_flush(jq[_JQ_JETTY], head)
                cbd.scalar.vec_store_bypass(jq[_JQ_HEAD_T].ptr(0), head)
            for p in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(rank_size), dtypes.int64(1)
            ):
                if dtypes.uint64(p) != my_rank_u64:
                    spin_u32_ge_ws(
                        ws,
                        dtypes.uint64(HEAP_BASE + BAR_FLAGS_OFF)
                        + dtypes.uint64(p) * dtypes.uint64(4),
                        tail_epoch,
                    )

    @jit
    def _fetch_peer_bases_pair(
        self,
        ctx,
        my_rank,
        epoch,
        mesh_pack_table,
        wqe_rb,
        ub_pair_q,
        ub_pair_head,
        ub_pair_cq_tail,
        ub_pair_sq_tail,
    ):
        """per-pair 表拉取：全部 peer「先发后等」（逐 peer FINAL 读 + 批发布）。"""
        n_peer = int(self._rank_size - 1)
        ring_slot = epoch - (epoch // dtypes.uint32(_TABLE_RING)) * dtypes.uint32(
            _TABLE_RING
        )
        ws_base = (
            ctx_field_u64(ctx, _CTX_LOCAL_WS)
            + dtypes.uint64(HEAP_BASE)
            + dtypes.uint64(self._copy_off)
        )
        table_off = (
            dtypes.uint64(HEAP_BASE)
            + dtypes.uint64(self._copy_off)
            + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(ring_slot)
        )
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_peer), dtypes.int64(1)
        ):
            peer_rank = t
            if peer_rank >= my_rank:
                peer_rank = peer_rank + dtypes.int64(1)
            landing = ws_base + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(
                t + dtypes.int64(1 + _TABLE_RING)
            )
            head = dtypes.uint64(ub_pair_head[peer_rank])
            sq_depth = dtypes.uint64(ub_pair_q[peer_rank, 1])
            slot = wqe_rb.next_write()
            next_head = urma_pair_read_fill(
                slot,
                mesh_pack_table,
                peer_rank,
                table_off,
                landing,
                _TABLE_STRIDE,
                head,
                sq_depth,
                URMA_FLAG_FINAL,
                False,
            )
            urma_pair_submit(ub_pair_q, peer_rank, slot, head)
            ub_pair_head[peer_rank] = next_head
        cbd.vec_pipe_barrier(cbd.PIPE.ALL)
        cbd.scalar.data_barrier()
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_peer), dtypes.int64(1)
        ):
            peer_rank = t
            if peer_rank >= my_rank:
                peer_rank = peer_rank + dtypes.int64(1)
            urma_pair_doorbell(ub_pair_q, peer_rank, ub_pair_head[peer_rank])
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_peer), dtypes.int64(1)
        ):
            peer_rank = t
            if peer_rank >= my_rank:
                peer_rank = peer_rank + dtypes.int64(1)
            cq_tail = dtypes.uint64(ub_pair_cq_tail[peer_rank])
            sq_tail = dtypes.uint64(ub_pair_sq_tail[peer_rank])
            cq_tail, sq_tail = urma_pair_drain_one(
                ub_pair_q, peer_rank, cq_tail, sq_tail
            )
            ub_pair_cq_tail[peer_rank] = cq_tail
            ub_pair_sq_tail[peer_rank] = sq_tail
        # 轮次标记门：word0 == epoch 即整行到达，与共享形态同判据。
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_peer), dtypes.int64(1)
        ):
            landing = ws_base + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(
                t + dtypes.int64(1 + _TABLE_RING)
            )
            marker = make_tensor(
                make_pointer(dtypes.uint32, dtypes.int64(landing), MemLoc.GM),
                make_layout((1,)),
            )
            word = dtypes.uint32(cbd.scalar.load_bypass(marker.ptr(0)))
            while word != epoch:
                cbd.vec_busy_wait(marker[0], word, cmp=cbd.CmpOp.EQ)
                word = dtypes.uint32(cbd.scalar.load_bypass(marker.ptr(0)))

    @jit
    def _det_tile_issue_pair(
        self,
        ctx,
        c,
        g,
        n_valid,
        ub_peer_compact,
        ub_peer_j,
        my_rank,
        mesh_pack_table,
        wqe_rb,
        ub_pair_q,
        ub_pair_head,
        ub_mesh_covered,
        ub_mesh_batch,
        win_seq,
        s_issue0,
        s_issue1,
        s_issue2,
    ):
        """发射领先窗的 tile 发射侧（per-pair，INNER 批化）：每 (组, peer)"""
        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_issue = s_issue0
            elif const_expr(g == 1):
                s_issue = s_issue1
            else:
                s_issue = s_issue2
        else:
            s_issue = s_issue0
        window_mod_m = dtypes.int64(int(self._cqe_window) + 1)
        idx_m = win_seq - (win_seq // window_mod_m) * window_mod_m
        if const_expr(int(self._wqe_merge_k) >= 2):
            merge_k = int(self._wqe_merge_k)
            j_grp = c - (c // merge_k) * merge_k
            if n_valid > dtypes.int32(0) and j_grp == dtypes.int64(0):
                s_ring = dtypes.int64(int(self._s_ring))
                span = dtypes.int64(n_valid) * dtypes.int64(merge_k)
                if s_issue + span > s_ring:
                    s_issue = dtypes.int64(0)
                for t in cannbotdsl.range(
                    dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
                ):
                    j_i = dtypes.int64(ub_peer_j[t])
                    if j_i >= dtypes.int64(0):
                        chunk = int(self._chunks[g])
                        elem = 2 if (self._grad_bf16 or self._grad_fp16) else 4
                        slot_addr = self._det_ring_slot_addr_w(
                            ctx, g, s_issue + t * merge_k
                        )
                        peer_compact = dtypes.int64(ub_peer_compact[t])
                        base = self._peer_base(ctx, peer_compact, g)
                        remote_addr = base + dtypes.uint64(
                            j_i * int(self._row_bytes[g]) + c * chunk * elem
                        )
                        peer_rank = peer_compact
                        if peer_rank >= my_rank:
                            peer_rank = peer_rank + dtypes.int64(1)
                        head = dtypes.uint64(ub_pair_head[peer_rank])
                        sq_depth = dtypes.uint64(ub_pair_q[peer_rank, 1])
                        wqe = wqe_rb.next_write()
                        next_head = urma_pair_read_fill(
                            wqe,
                            mesh_pack_table,
                            peer_rank,
                            remote_addr,
                            slot_addr,
                            chunk * elem * merge_k,
                            head,
                            sq_depth,
                            URMA_FLAG_INNER,
                            True,
                        )
                        urma_pair_submit(ub_pair_q, peer_rank, wqe, head)
                        ub_pair_head[peer_rank] = next_head
                        b4 = peer_rank * dtypes.int64(4)
                        cnt_m = dtypes.int64(ub_mesh_batch[b4]) + dtypes.int64(1)
                        if cnt_m == dtypes.int64(DOORBELL_EVERY):
                            head_m = urma_pair_cover_nop(
                                ub_pair_q,
                                peer_rank,
                                wqe_rb.next_write(),
                                next_head,
                            )
                            cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                            cbd.scalar.data_barrier()
                            urma_pair_doorbell(ub_pair_q, peer_rank, head_m)
                            ub_pair_head[peer_rank] = head_m
                            ub_mesh_batch[b4] = dtypes.int64(0)
                            ub_mesh_batch[b4 + dtypes.int64(2)] = dtypes.int64(
                                ub_mesh_batch[b4 + dtypes.int64(2)]
                            ) + dtypes.int64(1)
                        else:
                            ub_mesh_batch[b4] = cnt_m
                        target_m = dtypes.int64(ub_mesh_batch[b4 + dtypes.int64(2)])
                        if dtypes.int64(ub_mesh_batch[b4]) > dtypes.int64(0):
                            target_m = target_m + dtypes.int64(1)
                        ub_mesh_covered[idx_m * int(self._rank_size) + peer_rank] = (
                            dtypes.uint64(target_m)
                        )
                s_issue = s_issue + dtypes.int64(n_valid) * dtypes.int64(merge_k)
        elif n_valid > dtypes.int32(0):
            for t in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
            ):
                j_i = dtypes.int64(ub_peer_j[t])
                if j_i >= dtypes.int64(0):
                    chunk = int(self._chunks[g])
                    elem = 2 if (self._grad_bf16 or self._grad_fp16) else 4
                    slot_addr = self._det_ring_slot_addr_w(ctx, g, s_issue)
                    peer_compact = dtypes.int64(ub_peer_compact[t])
                    base = self._peer_base(ctx, peer_compact, g)
                    remote_addr = base + dtypes.uint64(
                        j_i * int(self._row_bytes[g]) + c * chunk * elem
                    )
                    peer_rank = peer_compact
                    if peer_rank >= my_rank:
                        peer_rank = peer_rank + dtypes.int64(1)
                    head = dtypes.uint64(ub_pair_head[peer_rank])
                    sq_depth = dtypes.uint64(ub_pair_q[peer_rank, 1])
                    wqe = wqe_rb.next_write()
                    next_head = urma_pair_read_fill(
                        wqe,
                        mesh_pack_table,
                        peer_rank,
                        remote_addr,
                        slot_addr,
                        chunk * elem,
                        head,
                        sq_depth,
                        URMA_FLAG_INNER,
                        True,
                    )
                    urma_pair_submit(ub_pair_q, peer_rank, wqe, head)
                    ub_pair_head[peer_rank] = next_head
                    b4 = peer_rank * dtypes.int64(4)
                    cnt_m = dtypes.int64(ub_mesh_batch[b4]) + dtypes.int64(1)
                    if cnt_m == dtypes.int64(DOORBELL_EVERY):
                        head_m = urma_pair_cover_nop(
                            ub_pair_q,
                            peer_rank,
                            wqe_rb.next_write(),
                            next_head,
                        )
                        cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                        cbd.scalar.data_barrier()
                        urma_pair_doorbell(ub_pair_q, peer_rank, head_m)
                        ub_pair_head[peer_rank] = head_m
                        ub_mesh_batch[b4] = dtypes.int64(0)
                        ub_mesh_batch[b4 + dtypes.int64(2)] = dtypes.int64(
                            ub_mesh_batch[b4 + dtypes.int64(2)]
                        ) + dtypes.int64(1)
                    else:
                        ub_mesh_batch[b4] = cnt_m
                    target_m = dtypes.int64(ub_mesh_batch[b4 + dtypes.int64(2)])
                    if dtypes.int64(ub_mesh_batch[b4]) > dtypes.int64(0):
                        target_m = target_m + dtypes.int64(1)
                    ub_mesh_covered[idx_m * int(self._rank_size) + peer_rank] = (
                        dtypes.uint64(target_m)
                    )
                    s_issue = s_issue + dtypes.int64(1)
        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_issue0 = s_issue
            elif const_expr(g == 1):
                s_issue1 = s_issue
            else:
                s_issue2 = s_issue
        else:
            s_issue0 = s_issue
        return s_issue0, s_issue1, s_issue2

    @jit
    def _det_tile_consume_fold_pair(
        self,
        reals,
        ctx,
        my_rank,
        i,
        g,
        c,
        seq,
        n_valid,
        ub_s0,
        ub_acc,
        ub_seed,
        ub_out,
        ub_peer_j,
        ub_peer_compact,
        ub_pair_q,
        ub_pair_head,
        ub_pair_cq_tail,
        ub_pair_sq_tail,
        ub_mesh_covered,
        ub_mesh_batch,
        wqe_rb,
        s_consume0,
        s_consume1,
        s_consume2,
        s_grp0,
        s_grp1,
        s_grp2,
    ):
        """发射领先窗的 tile 消费侧（折叠形态）：drain → 拉贡献批 →"""
        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_consume = s_consume0
                s_grp = s_grp0
            elif const_expr(g == 1):
                s_consume = s_consume1
                s_grp = s_grp1
            else:
                s_consume = s_consume2
                s_grp = s_grp2
        else:
            s_consume = s_consume0
            s_grp = s_grp0
        drain_ok = const_expr(int(self._wqe_merge_k) < 2)
        if not drain_ok:
            mk_drain = int(self._wqe_merge_k)
            j_grp_drain = c - (c // mk_drain) * mk_drain
            drain_ok = j_grp_drain == dtypes.int64(0)
        if n_valid > dtypes.int32(0) and drain_ok:
            window_mod = dtypes.int64(int(self._cqe_window) + 1)
            idx = seq - (seq // window_mod) * window_mod
            for t in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
            ):
                peer_compact = dtypes.int64(ub_peer_compact[t])
                peer_rank = peer_compact
                if peer_rank >= my_rank:
                    peer_rank = peer_rank + dtypes.int64(1)
                target_m = dtypes.int64(
                    ub_mesh_covered[idx * int(self._rank_size) + peer_rank]
                )
                b4c = peer_rank * dtypes.int64(4)
                if target_m > dtypes.int64(ub_mesh_batch[b4c + dtypes.int64(2)]):
                    # 批悬置未盖帽时在截止处冲刷：NOP 盖帽 + 全管栅栏 + doorbell，并归零悬置计数。
                    head_c = dtypes.uint64(ub_pair_head[peer_rank])
                    head_c = urma_pair_cover_nop(
                        ub_pair_q, peer_rank, wqe_rb.next_write(), head_c
                    )
                    cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                    cbd.scalar.data_barrier()
                    urma_pair_doorbell(ub_pair_q, peer_rank, head_c)
                    ub_pair_head[peer_rank] = head_c
                    ub_mesh_batch[b4c] = dtypes.int64(0)
                    ub_mesh_batch[b4c + dtypes.int64(2)] = target_m
                cq_p = dtypes.uint64(ub_pair_cq_tail[peer_rank])
                sq_p = dtypes.uint64(ub_pair_sq_tail[peer_rank])
                while dtypes.int64(ub_mesh_batch[b4c + dtypes.int64(3)]) < target_m:
                    cq_p, sq_p = urma_pair_drain_one(ub_pair_q, peer_rank, cq_p, sq_p)
                    ub_mesh_batch[b4c + dtypes.int64(3)] = dtypes.int64(
                        ub_mesh_batch[b4c + dtypes.int64(3)]
                    ) + dtypes.int64(1)
                ub_pair_cq_tail[peer_rank] = cq_p
                ub_pair_sq_tail[peer_rank] = sq_p
        chunk = int(self._chunks[g])
        n_c = int(self._sizes[g]) // chunk
        tile_idx = i * dtypes.int64(n_c) + c
        grad_dt = (
            dtypes.float16
            if self._grad_fp16
            else (dtypes.bfloat16 if self._grad_bf16 else dtypes.float32)
        )
        home_tile = tile_slice(reals[g], (chunk,), (tile_idx,))
        _pull_opts = cbd.copy_options(l2_cache_ctl=6)
        mem_copy(tile_slice(ub_seed, (chunk,), (0,)), home_tile, options=_pull_opts)
        k_total = dtypes.int64(0)
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
        ):
            j_i = dtypes.int64(ub_peer_j[t])
            if j_i >= dtypes.int64(0):
                k_total = k_total + dtypes.int64(1)
        if k_total <= dtypes.int64(int(self._fold_staging_slots)):
            k_n = dtypes.int64(0)
            for t in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
            ):
                j_i = dtypes.int64(ub_peer_j[t])
                if j_i >= dtypes.int64(0):
                    if const_expr(int(self._wqe_merge_k) >= 2):
                        mk = int(self._wqe_merge_k)
                        jg = c - (c // mk) * mk
                        slot_addr = self._det_ring_slot_addr_w(
                            ctx, g, s_grp + k_n * mk + jg
                        )
                    else:
                        slot_addr = self._det_ring_slot_addr_w(ctx, g, s_consume)
                    scratch = make_tensor(
                        make_pointer(grad_dt, dtypes.int64(slot_addr), MemLoc.GM),
                        make_layout((chunk,)),
                    )
                    mem_copy(
                        tile_slice(ub_s0, (chunk,), (k_n,)),
                        scratch,
                        options=_pull_opts,
                    )
                    if const_expr(int(self._wqe_merge_k) < 2):
                        s_consume = s_consume + dtypes.int64(1)
                    k_n = k_n + dtypes.int64(1)
            cbd.vec_pipe_barrier(cbd.PIPE.ALL)
            cbd.scalar.data_barrier()
            self._det_fold_blocks(ub_s0, ub_seed, ub_out, 0, chunk, chunk // _VL, k_n)
        else:
            if const_expr(self._grad_bf16 or self._grad_fp16):
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                cbd.scalar.data_barrier()
                self._det_fold_seed_expand(ub_seed, ub_acc, chunk)
            stage_s = dtypes.int64(int(self._fold_staging_slots))
            n_batches = (k_total + stage_s - dtypes.int64(1)) // stage_s
            for b in cannbotdsl.range(dtypes.int64(0), n_batches, dtypes.int64(1)):
                k_lo = b * stage_s
                k_hi = k_lo + stage_s
                if k_hi > k_total:
                    k_hi = k_total
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                cbd.scalar.data_barrier()
                k_cnt = dtypes.int64(0)
                for t in cannbotdsl.range(
                    dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
                ):
                    j_i = dtypes.int64(ub_peer_j[t])
                    if j_i >= dtypes.int64(0):
                        if k_cnt >= k_lo and k_cnt < k_hi:
                            if const_expr(int(self._wqe_merge_k) >= 2):
                                mk = int(self._wqe_merge_k)
                                jg = c - (c // mk) * mk
                                slot_addr = self._det_ring_slot_addr_w(
                                    ctx, g, s_grp + k_cnt * mk + jg
                                )
                            else:
                                slot_addr = self._det_ring_slot_addr_w(
                                    ctx, g, s_consume
                                )
                            scratch = make_tensor(
                                make_pointer(
                                    grad_dt,
                                    dtypes.int64(slot_addr),
                                    MemLoc.GM,
                                ),
                                make_layout((chunk,)),
                            )
                            mem_copy(
                                tile_slice(ub_s0, (chunk,), (k_cnt - k_lo,)),
                                scratch,
                                options=_pull_opts,
                            )
                            if const_expr(int(self._wqe_merge_k) < 2):
                                s_consume = s_consume + dtypes.int64(1)
                        k_cnt = k_cnt + dtypes.int64(1)
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                cbd.scalar.data_barrier()
                self._det_fold_acc_batch(
                    ub_s0, ub_acc, chunk, chunk // _VL, k_hi - k_lo
                )
            if const_expr(self._grad_bf16 or self._grad_fp16):
                self._det_fold_acc_rn(ub_acc, ub_out, chunk)
        mem_copy(home_tile, tile_slice(ub_out, (chunk,), (0,)))
        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_consume0 = s_consume
            elif const_expr(g == 1):
                s_consume1 = s_consume
            else:
                s_consume2 = s_consume
        else:
            s_consume0 = s_consume
        return s_consume0, s_consume1, s_consume2

    @jit
    def _det_merge_tiles_pair(
        self,
        reals,
        ctx,
        my_rank,
        epoch,
        order_base,
        rep_base,
        tile_begin,
        tile_end,
        ub_acc,
        ub_s0,
        ub_seed,
        ub_out,
        ub_peer_compact,
        ub_peer_j,
        mesh_pack_table,
        wqe_rb,
        ub_pair_q,
        ub_pair_head,
        ub_pair_cq_tail,
        ub_pair_sq_tail,
        ub_mesh_covered,
        ub_mesh_batch,
    ):
        """发射领先窗滑窗主循环（W 深，per-pair，INNER 批化）：prologue 发"""
        rank_size = int(self._rank_size)
        window = int(self._cqe_window)
        self._det_wait_peer_flags(ctx, my_rank, epoch)
        self._fetch_peer_bases_pair(
            ctx,
            my_rank,
            epoch,
            mesh_pack_table,
            wqe_rb,
            ub_pair_q,
            ub_pair_head,
            ub_pair_cq_tail,
            ub_pair_sq_tail,
        )
        tiles_per_row = dtypes.int64(self._tiles_per_row)
        start1 = dtypes.int64(self._group_tile_starts[1])
        start2 = dtypes.int64(self._group_tile_starts[2])
        total = tile_end - tile_begin
        row_in_buf = dtypes.int64(-1)
        n_valid_buf = dtypes.int32(0)
        s_issue0 = dtypes.int64(0)
        s_issue1 = dtypes.int64(0)
        s_issue2 = dtypes.int64(0)
        s_consume0 = dtypes.int64(0)
        s_consume1 = dtypes.int64(0)
        s_consume2 = dtypes.int64(0)
        s_grp0 = dtypes.int64(0)
        s_grp1 = dtypes.int64(0)
        s_grp2 = dtypes.int64(0)
        prologue_n = dtypes.int64(window)
        if total < prologue_n:
            prologue_n = total
        for k in cannbotdsl.range(dtypes.int64(0), prologue_n, dtypes.int64(1)):
            tile_id = tile_begin + k
            i = tile_id // tiles_per_row
            tile_in_row = tile_id - i * tiles_per_row
            if i != row_in_buf:
                row_in_buf = i
                n_valid_buf = self._det_build_peer_row(
                    order_base,
                    rep_base,
                    i,
                    my_rank,
                    rank_size,
                    ub_peer_compact,
                    ub_peer_j,
                )
            if tile_in_row < start1:
                s_issue0, s_issue1, s_issue2 = self._det_tile_issue_pair(
                    ctx,
                    tile_in_row,
                    0,
                    n_valid_buf,
                    ub_peer_compact,
                    ub_peer_j,
                    my_rank,
                    mesh_pack_table,
                    wqe_rb,
                    ub_pair_q,
                    ub_pair_head,
                    ub_mesh_covered,
                    ub_mesh_batch,
                    k,
                    s_issue0,
                    s_issue1,
                    s_issue2,
                )
            if tile_in_row >= start1 and tile_in_row < start2:
                s_issue0, s_issue1, s_issue2 = self._det_tile_issue_pair(
                    ctx,
                    tile_in_row - start1,
                    1,
                    n_valid_buf,
                    ub_peer_compact,
                    ub_peer_j,
                    my_rank,
                    mesh_pack_table,
                    wqe_rb,
                    ub_pair_q,
                    ub_pair_head,
                    ub_mesh_covered,
                    ub_mesh_batch,
                    k,
                    s_issue0,
                    s_issue1,
                    s_issue2,
                )
            if tile_in_row >= start2:
                s_issue0, s_issue1, s_issue2 = self._det_tile_issue_pair(
                    ctx,
                    tile_in_row - start2,
                    2,
                    n_valid_buf,
                    ub_peer_compact,
                    ub_peer_j,
                    my_rank,
                    mesh_pack_table,
                    wqe_rb,
                    ub_pair_q,
                    ub_pair_head,
                    ub_mesh_covered,
                    ub_mesh_batch,
                    k,
                    s_issue0,
                    s_issue1,
                    s_issue2,
                )
        for seq in cannbotdsl.range(dtypes.int64(0), total, dtypes.int64(1)):
            tile_id = tile_begin + seq
            i = tile_id // tiles_per_row
            tile_in_row = tile_id - i * tiles_per_row
            if i != row_in_buf:
                row_in_buf = i
                n_valid_buf = self._det_build_peer_row(
                    order_base,
                    rep_base,
                    i,
                    my_rank,
                    rank_size,
                    ub_peer_compact,
                    ub_peer_j,
                )
            if const_expr(int(self._wqe_merge_k) >= 2):
                mk_c = int(self._wqe_merge_k)
                jg_c = tile_id - (tile_id // mk_c) * mk_c
                if n_valid_buf > dtypes.int32(0) and jg_c == dtypes.int64(0):
                    s_ring_c = dtypes.int64(int(self._s_ring))
                    span_c = dtypes.int64(n_valid_buf) * dtypes.int64(mk_c)
                    if const_expr(bool(self._var_ring)):
                        if tile_in_row < start1:
                            if s_consume0 + span_c > s_ring_c:
                                s_consume0 = dtypes.int64(0)
                            s_grp0 = s_consume0
                            s_consume0 = s_consume0 + span_c
                        if tile_in_row >= start1 and tile_in_row < start2:
                            if s_consume1 + span_c > s_ring_c:
                                s_consume1 = dtypes.int64(0)
                            s_grp1 = s_consume1
                            s_consume1 = s_consume1 + span_c
                        if tile_in_row >= start2:
                            if s_consume2 + span_c > s_ring_c:
                                s_consume2 = dtypes.int64(0)
                            s_grp2 = s_consume2
                            s_consume2 = s_consume2 + span_c
                    else:
                        if s_consume0 + span_c > s_ring_c:
                            s_consume0 = dtypes.int64(0)
                        s_grp0 = s_consume0
                        s_consume0 = s_consume0 + span_c
            if n_valid_buf > dtypes.int32(0):
                if tile_in_row < start1:
                    s_consume0, s_consume1, s_consume2 = (
                        self._det_tile_consume_fold_pair(
                            reals,
                            ctx,
                            my_rank,
                            i,
                            0,
                            tile_in_row,
                            seq,
                            n_valid_buf,
                            ub_s0,
                            ub_acc,
                            ub_seed,
                            ub_out,
                            ub_peer_j,
                            ub_peer_compact,
                            ub_pair_q,
                            ub_pair_head,
                            ub_pair_cq_tail,
                            ub_pair_sq_tail,
                            ub_mesh_covered,
                            ub_mesh_batch,
                            wqe_rb,
                            s_consume0,
                            s_consume1,
                            s_consume2,
                            s_grp0,
                            s_grp1,
                            s_grp2,
                        )
                    )
                if tile_in_row >= start1 and tile_in_row < start2:
                    s_consume0, s_consume1, s_consume2 = (
                        self._det_tile_consume_fold_pair(
                            reals,
                            ctx,
                            my_rank,
                            i,
                            1,
                            tile_in_row - start1,
                            seq,
                            n_valid_buf,
                            ub_s0,
                            ub_acc,
                            ub_seed,
                            ub_out,
                            ub_peer_j,
                            ub_peer_compact,
                            ub_pair_q,
                            ub_pair_head,
                            ub_pair_cq_tail,
                            ub_pair_sq_tail,
                            ub_mesh_covered,
                            ub_mesh_batch,
                            wqe_rb,
                            s_consume0,
                            s_consume1,
                            s_consume2,
                            s_grp0,
                            s_grp1,
                            s_grp2,
                        )
                    )
                if tile_in_row >= start2:
                    s_consume0, s_consume1, s_consume2 = (
                        self._det_tile_consume_fold_pair(
                            reals,
                            ctx,
                            my_rank,
                            i,
                            2,
                            tile_in_row - start2,
                            seq,
                            n_valid_buf,
                            ub_s0,
                            ub_acc,
                            ub_seed,
                            ub_out,
                            ub_peer_j,
                            ub_peer_compact,
                            ub_pair_q,
                            ub_pair_head,
                            ub_pair_cq_tail,
                            ub_pair_sq_tail,
                            ub_mesh_covered,
                            ub_mesh_batch,
                            wqe_rb,
                            s_consume0,
                            s_consume1,
                            s_consume2,
                            s_grp0,
                            s_grp1,
                            s_grp2,
                        )
                    )
            nxt = seq + dtypes.int64(window)
            if nxt < total:
                tile_id_n = tile_begin + nxt
                i_n = tile_id_n // tiles_per_row
                tir_n = tile_id_n - i_n * tiles_per_row
                if i_n != row_in_buf:
                    row_in_buf = i_n
                    n_valid_buf = self._det_build_peer_row(
                        order_base,
                        rep_base,
                        i_n,
                        my_rank,
                        rank_size,
                        ub_peer_compact,
                        ub_peer_j,
                    )
                if tir_n < start1:
                    s_issue0, s_issue1, s_issue2 = self._det_tile_issue_pair(
                        ctx,
                        tir_n,
                        0,
                        n_valid_buf,
                        ub_peer_compact,
                        ub_peer_j,
                        my_rank,
                        mesh_pack_table,
                        wqe_rb,
                        ub_pair_q,
                        ub_pair_head,
                        ub_mesh_covered,
                        ub_mesh_batch,
                        nxt,
                        s_issue0,
                        s_issue1,
                        s_issue2,
                    )
                if tir_n >= start1 and tir_n < start2:
                    s_issue0, s_issue1, s_issue2 = self._det_tile_issue_pair(
                        ctx,
                        tir_n - start1,
                        1,
                        n_valid_buf,
                        ub_peer_compact,
                        ub_peer_j,
                        my_rank,
                        mesh_pack_table,
                        wqe_rb,
                        ub_pair_q,
                        ub_pair_head,
                        ub_mesh_covered,
                        ub_mesh_batch,
                        nxt,
                        s_issue0,
                        s_issue1,
                        s_issue2,
                    )
                if tir_n >= start2:
                    s_issue0, s_issue1, s_issue2 = self._det_tile_issue_pair(
                        ctx,
                        tir_n - start2,
                        2,
                        n_valid_buf,
                        ub_peer_compact,
                        ub_peer_j,
                        my_rank,
                        mesh_pack_table,
                        wqe_rb,
                        ub_pair_q,
                        ub_pair_head,
                        ub_mesh_covered,
                        ub_mesh_batch,
                        nxt,
                        s_issue0,
                        s_issue1,
                        s_issue2,
                    )
            else:
                self._mesh_flush_pending(ub_pair_q, ub_pair_head, ub_mesh_batch, wqe_rb)
        self._mesh_flush_pending(ub_pair_q, ub_pair_head, ub_mesh_batch, wqe_rb)
        for p in range_constexpr(MAX_R):
            if p < rank_size and dtypes.int64(p) != my_rank:
                if dtypes.uint64(ub_pair_q[p, 1]) != dtypes.uint64(0):
                    jq_m, _h, _cq, _sq = urma_mesh_open_addr(
                        ctx_field_u64(ctx, _CTX_MESH_TABLE), dtypes.int64(p)
                    )
                    sq_tail_tensor = make_tensor(
                        jq_m[_JQ_JETTY].get_sq_tail_ptr(), make_layout((1,))
                    )
                    cbd.scalar.vec_store_bypass(
                        sq_tail_tensor.ptr(0),
                        dtypes.uint32(ub_pair_head[p]),
                    )
                    ub_pair_sq_tail[p] = dtypes.uint64(ub_pair_head[p])
        urma_pair_head_writeback_addr(
            ctx_field_u64(ctx, _CTX_MESH_TABLE),
            my_rank,
            ub_pair_q,
            ub_pair_head,
            rank_size,
        )


_URMA_PROGRAMS = {}
_UR_LOCK = threading.Lock()
# 编译烘焙使用模块级全局：global 声明与赋值必须成对修改，漏声明会按缺省值 trace。
_UR_R = 4
_UR_EPN = 1
_UR_SIZES = (1,)
_UR_ELEM = (2,)
_UR_NGROUPS = 2
_UR_COPY_OFF = 0
_UR_CHUNKS = (1,)
_UR_BF16 = True
_UR_FP16 = False
_UR_BLOCKS = 1
_UR_DEPTH = 1
_UR_RING_OFF = 0
_UR_CQE_WINDOW = 0
_UR_FOLD_STAGING_SLOTS = 0
_UR_PAIR_FORM = False
_UR_DUALPLANE = False


@host
def _reduce_urma_host(
    k0,
    k1,
    k2,
    gm_order,
    gm_rep_slot,
    gm_epoch,
    gm_params,
    ctx,
    gm_bounds,
):
    """reduce host entry（CLOS_ONLY / FULLMESH_ONLY）：单 kernel——行单写者确定性"""
    _UrmaReduceAccKernel(
        _UR_R,
        _UR_EPN,
        _UR_SIZES,
        _UR_ELEM,
        _UR_NGROUPS,
        _UR_COPY_OFF,
        _UR_CHUNKS,
        _UR_BLOCKS,
        _UR_BF16,
        _UR_FP16,
        depth=_UR_DEPTH,
        ring_off=_UR_RING_OFF,
        cqe_window=_UR_CQE_WINDOW,
        fold_staging_slots=_UR_FOLD_STAGING_SLOTS,
        pair_form=_UR_PAIR_FORM,
    )[_UR_BLOCKS](
        k0, k1, k2, gm_order, gm_rep_slot, gm_epoch, gm_params, ctx, gm_epoch, gm_bounds
    )


@host
def _reduce_urma_host_dual(
    k0,
    k1,
    k2,
    gm_order,
    gm_rep_slot,
    gm_epoch,
    gm_params,
    ctx,
    gm_plane,
    gm_bounds,
):
    """reduce host entry（CLOS_FULLMESH_DUALPLANE）：共享主平面 + mesh 第二平面。"""
    _UrmaReduceAccKernel(
        _UR_R,
        _UR_EPN,
        _UR_SIZES,
        _UR_ELEM,
        _UR_NGROUPS,
        _UR_COPY_OFF,
        _UR_CHUNKS,
        _UR_BLOCKS,
        _UR_BF16,
        _UR_FP16,
        depth=_UR_DEPTH,
        ring_off=_UR_RING_OFF,
        cqe_window=_UR_CQE_WINDOW,
        fold_staging_slots=_UR_FOLD_STAGING_SLOTS,
        pair_form=False,
        dualplane_split=_UR_DUALPLANE,
    )[_UR_BLOCKS](
        k0, k1, k2, gm_order, gm_rep_slot, gm_epoch, gm_params, ctx, gm_plane, gm_bounds
    )


def get_urma_program(spec):
    """URMA / FULLMESH_ONLY / CLOS_FULLMESH_DUALPLANE 直累 program 缓存（键控——锁内"""
    transport = str(getattr(spec, "transport", "CLOS_ONLY")).strip().upper()
    check_urma_block_limit(int(spec.blocks), f"reduce_grad {transport} 归并")
    if int(spec.rank_size) > MAX_R:
        raise ValueError(
            _moonep_error(
                f"{transport} compact merge supports R <= MAX_R={MAX_R}, got {int(spec.rank_size)}",
                "This compact-merge form supports R <= MAX_R; use a supported rank count",
            ),
        )
    fold_staging_slots = int(getattr(spec, "fold_staging_slots", 0))
    if fold_staging_slots > int(spec.rank_size) - 1:
        raise ValueError(
            _moonep_error(
                "this reduce configuration is incompatible with the EP group size",
                "Use the default reduce settings, or reduce the EP group size",
            ),
        )
    # epn/copy_off/ring_off 是运行期值，经 gm_rep_slot/gm_params 传入，不进 program 缓存键。
    key = spec._replace(copy_off=0, ring_off=0)
    with _UR_LOCK:
        prog = _URMA_PROGRAMS.get(key)
        if prog is not None:
            return prog
        global _UR_R, _UR_EPN, _UR_SIZES, _UR_ELEM
        global _UR_NGROUPS, _UR_COPY_OFF, _UR_CHUNKS
        global _UR_BF16, _UR_BLOCKS, _UR_FP16
        global _UR_DEPTH, _UR_RING_OFF
        global _UR_CQE_WINDOW, _UR_FOLD_STAGING_SLOTS
        global _UR_PAIR_FORM, _UR_DUALPLANE
        _UR_R = spec.rank_size
        _UR_EPN = spec.epn
        _UR_SIZES = spec.sizes
        _UR_ELEM = spec.elem_bytes
        _UR_NGROUPS = spec.ngroups
        _UR_COPY_OFF = spec.copy_off
        _UR_CHUNKS = spec.chunks
        _UR_BF16 = spec.grad_bf16
        _UR_FP16 = spec.grad_fp16
        _UR_BLOCKS = spec.blocks
        _UR_DEPTH = spec.depth
        _UR_RING_OFF = int(getattr(spec, "ring_off", 0))
        _UR_CQE_WINDOW = int(getattr(spec, "cqe_window", 0))
        _UR_FOLD_STAGING_SLOTS = fold_staging_slots
        _UR_PAIR_FORM = transport == "FULLMESH_ONLY"
        _UR_DUALPLANE = transport == "CLOS_FULLMESH_DUALPLANE"
        i32 = dtypes.int32
        i64 = dtypes.int64
        dt = (
            dtypes.float16
            if spec.grad_fp16
            else (dtypes.bfloat16 if spec.grad_bf16 else dtypes.float32)
        )
        epn = int(spec.epn)
        specs = [TensorSpec((2 * epn * s,), dt) for s in spec.sizes]
        specs.append(TensorSpec((epn * spec.rank_size, spec.rank_size), i32))
        specs.append(TensorSpec((spec.rank_size, epn), i32))
        specs.append(TensorSpec((1,), i32))
        specs.append(TensorSpec((2,), i64))
        specs.append(TensorSpec((CTX_BYTES,), dtypes.uint8))
        if _UR_DUALPLANE:
            specs.append(TensorSpec((epn, 3, 2), i32))
            specs.append(TensorSpec((int(spec.blocks) + 1,), dtypes.int64))
            prog = cannbotdsl.compile(_reduce_urma_host_dual, *specs)
        else:
            specs.append(TensorSpec((int(spec.blocks) + 1,), dtypes.int64))
            prog = cannbotdsl.compile(_reduce_urma_host, *specs)
        _URMA_PROGRAMS[key] = prog
        return prog
