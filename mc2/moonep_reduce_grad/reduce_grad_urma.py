# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

"""reduce_grad 的 URMA pull 与归并 kernel。

确定性归并采用 tile 单写者、peer 升序贡献、UB fp32 累加和单次 RN 写回，
跨 run 逐位可重复。``CLOS_ONLY``、``FULLMESH_ONLY`` 与双平面形态仅队列
和流量分配不同，归并顺序一致。

贡献段原位零拷贝，基址表经 workspace 发布。owner 通过 URMA read pull 到
落点环，CQE window（W）控制发射领先量，落点槽在消费后复用。NOP/FINAL
cover 产生 CQE，covered-head 账本约束 drain；CQE 完成证明覆盖范围内的
pull 数据已写入落点环且可见。共享/双平面形态折入尾屏障，确保贡献段在下一轮
覆写前已被全组读完。仅支持 compact 归并（R ≤ MAX_R）。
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
    SCALE_ALIGN_BYTES,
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

# workspace 的 pull 控制区包含基址表、per-peer 落点槽和落点环，各 rank 偏移对称。
_FOLD_UNROLL = 4
# 配比表按 SCALE_ALIGN_BYTES 对齐；int32 一词 4 字节。
_PLANE_ALIGN_WORDS = SCALE_ALIGN_BYTES // 4


def _dualplane_plane_words(rank_size):
    """双平面配比表 UB 容量（int32 词数，向上 _PLANE_ALIGN_WORDS 词对齐）。

    每个 rank 至多持有 MAX_E // rank_size 个专家（E % rank_size == 0 且
    E <= MAX_E 下 epn 的上界），每组每专家 2 个配比字。
    """
    plane = (MAX_E // int(rank_size)) * _MAX_GRAD_GROUPS * 2
    align = _PLANE_ALIGN_WORDS
    return (plane + align - 1) // align * align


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
        """初始化 URMA reduce kernel 的梯度布局、归并参数与传输配置。"""
        self._rank_size = int(rank_size)
        self._plane_words = _dualplane_plane_words(self._rank_size)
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
        # 连接形态进入编译键；共享与 per-pair 形态仅队列面不同，归并顺序保持一致。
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
        # K 由形状派生；任一 chunk 数不整除 K 时降为 1。
        wqe_merge_k = URMA_WQE_MERGE_K
        for g in range(self._ngroups):
            if (self._sizes[g] // self._chunks[g]) % wqe_merge_k:
                wqe_merge_k = 1
                break
        self._wqe_merge_k = wqe_merge_k
        # mesh 发射与消费必须共用 K>=2 的判定；K=1 时不产生 mesh WQE，等待其 CQE 会死锁。
        self._dualplane_merge = bool(dualplane_split) and wqe_merge_k >= 2
        self._slot_pitch = tuple(
            self._chunks[g] * self._elem_bytes[g] for g in range(_MAX_GRAD_GROUPS)
        )
        # 落点环槽数与 host ring_need 一致：K>=2 时为 (W+2K)×(R−1)，否则为 W×(R−1)；变宽组按组划分子区。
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
        # 归并使用 host 预计算的 tile 边界，每个 tile 仅由一个 block 写回。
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
        """URMA reduce pull kernel 入口，按连接形态执行梯度归并。"""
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
            # 共享/双平面形态折入尾屏障，epoch 步长为 +2；per-pair 使用独立尾屏障，步长为 +1。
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
        # covered-head 账本使用 W+1 项；写入第 k 项前，第 k−(W+1) 项必须已 drain，防止覆盖未消费记录。
        ub_covered = Buffer(
            MemLoc.UB, dtypes.uint64, make_layout((self._cqe_window + 1,))
        )
        # 贡献数超过折叠暂存槽时分批累加，保持既定加法顺序。
        ub_s0 = Buffer(
            MemLoc.UB,
            grad_dt,
            make_layout((int(self._fold_staging_slots) * max_chunk,)),
        )
        blk = dtypes.int64(get_block_idx())
        if blk < dtypes.int64(self._n_read):
            # 基址表须先于头部屏障 flag 发布；flag 前的 data_barrier 保证表对所有 peer 可见。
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
                # mesh covered-head 账本以 (tile mod (W+1), peer) 索引；消费侧按同键 drain，避免跨 peer 互等。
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
                # 共享连接的每个 block 独占 jetty；block 上限由 host 校验。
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
                        make_layout((self._plane_words,)),
                    )
                    ub_mesh_covered = Buffer(
                        MemLoc.UB,
                        dtypes.uint64,
                        make_layout(
                            ((int(self._cqe_window) + 1) * int(self._rank_size),)
                        ),
                    )
                    # 批状态使用一维 UB 下标，避免 range 归纳变量作为二维首轴的编译限制。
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
        """将各组贡献段基址和 epoch 发布到 workspace 表环槽；槽随 epoch 轮转复用。"""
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
        """共享连接形态：向分管 peer 批量写头部屏障 flag。"""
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
        """per-pair 形态：逐 peer 写头部屏障 flag 并完成 CQE drain。"""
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
        """共享连接形态：批量 pull 各 peer 的基址表，再统一 drain。"""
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
            # 末笔 FINAL 产生一个 CQE，覆盖并回收本批全部基址表 pull。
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
        """从 peer 的落点槽读取第 g 组贡献段基址。"""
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
        """等待所有 peer 发布本轮头部屏障 flag。"""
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
        """按贡献序号返回落点环槽的 GM 地址。"""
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
        """CQE window 发射侧：发起 INNER pull 并维护落点环与批状态，不等待完成。"""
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
                # mesh 与 Clos 主平面的 K 合并 WQE 使用相同落点环布局，消费侧保持相同折叠顺序。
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
        """按 peer 顺序折叠贡献，每轮展开 ``_FOLD_UNROLL`` 个 ``_VL`` 累加器。"""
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
        """分批折叠前，将 home seed 扩展为 fp32 累加器。"""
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
        """按贡献顺序将一批落点数据累加到 fp32 acc。"""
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
        """折叠结束后，将 fp32 acc 单次 RN 转换为原梯度 dtype。"""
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
        """CQE window 消费侧：按 covered-head 账本 drain，再读取落点环并折叠归并。"""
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
        # K 合并时仅组首 tile 的 NOP 产生 CQE，也只能在组首 drain，确保 CQE 产消一一对应。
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
            # c 已是组内偏移，不得再次减去组起点，否则平面判定和 CQE drain 会错位。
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
        # NOTALLOC_CI 防止陈旧 L2 行遮蔽引擎刚写入的落点环数据。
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
        """在 CQE window 前沿耗尽或 kernel 收尾时，为 mesh 残批补 NOP cover 并 doorbell。"""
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
        """共享/双平面 CQE window 主循环：预发 W 个 tile，稳态消费一个并补发一个。"""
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
                # const_expr 隔离双平面分支，避免共享形态的占位 ub_pair_q 进入二维访问。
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
        # 共享/双平面形态折入尾屏障：块完成会合后由块 0 写尾 flag 并等待全组，kernel 完成即全组 reduce 完成。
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
        """执行共享/双平面形态的块完成会合与全组尾屏障。"""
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
            # 尾 flag 从槽 0 读取 e+1；bypass 写使该值经 L2 对其他 rank 可见。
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
        """per-pair 形态：逐 peer FINAL pull 基址表，统一 doorbell 后分别 drain。"""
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
        # word0 == epoch 表明整条基址表已到达，与共享形态使用相同判据。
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
        """per-pair CQE window 发射侧：按 peer 批化 INNER pull 并维护 covered-head 账本。"""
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
        """CQE window 消费侧：按 covered-head 账本 drain，再读取落点环并折叠归并。"""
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
                    # covered-head 账本指向未收尾批次时，补 NOP cover、同步并 doorbell，再清零 pending 计数。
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
        """per-pair CQE window 主循环：预发 W 个 tile，稳态消费一个并补发一个。"""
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
# host 编译通过模块级全局传参；global 声明须与赋值保持一致。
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
    """共享/per-pair 形态的 reduce pull host 入口。"""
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
    """双平面形态的 reduce pull host 入口。"""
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
    """按 ``_ReduceSpec`` 缓存并返回 reduce pull program。"""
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
    # 构造层容量绊线：配比表容量须覆盖实际 epn（E % R == 0 且 E <= MAX_E 下
    # 不可达；公式被误改导致容量不足时在此拦截，而非编译通过后运行期越界）。
    if transport == "CLOS_FULLMESH_DUALPLANE":
        plane_words = _dualplane_plane_words(int(spec.rank_size))
        need_words = int(spec.epn) * _MAX_GRAD_GROUPS * 2
        if need_words > plane_words:
            raise ValueError(
                _moonep_error(
                    f"the dualplane ratio table holds {plane_words} int32 words at "
                    f"R={int(spec.rank_size)}, but E={int(spec.epn) * int(spec.rank_size)} "
                    f"needs {need_words}",
                    "Check the dualplane plane-table capacity against MAX_E and rank_size",
                ),
            )
    # copy_off/ring_off 经 gm_params 运行期传入，不计入缓存键；epn 保留在键中。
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
