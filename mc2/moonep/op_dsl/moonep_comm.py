# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MoonEP 跨 rank 数据面原语与 URMA 建连。

host 侧注册各 rank 的私有 workspace，并按 ``comm_alg`` 建连：
``auto`` 优先共享单连接，失败时回退 per-pair mesh；
``clos_only`` 仅使用 Clos 端口且不回退。
设备侧提供 GM→UB→远端 GM 搬运和 URMA Write/Read WQE 编码。

block i 独占 jetty i，保证每个 SQ 只有一个提交者。
批内 INNER WQE 使用 Relax 且不产生 CQE；批末 FINAL WQE 使用 Strong+fence+CQE，
flag 可见即此前数据全部可见。
每轮末笔写对端 per-sender 到达槽（4B epoch），接收侧以 ``spin_u32_ge`` 等待对应 epoch。

布局与偏移公式由 moonep_layout 提供，epoch 取号见 moonep_epoch。
"""

from __future__ import annotations

import atexit
import ctypes
import threading
import warnings
from multiprocessing import parent_process
from multiprocessing.util import Finalize

import cannbotdsl as cbd
import torch
from cannbotdsl import Constexpr, comm, datastruct, dtypes
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.arch import get_block_idx
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import MemLoc, make_layout, make_pointer, make_tensor, tile_slice
from cannbotdsl.types.datastruct import StructRef, _marshal_datastruct
from _moonep_errors import _moonep_error
from moonep_epoch import _gm_view, tensor_address
from moonep_layout import (
    HEAP_BASE,
    MAX_R,
    PACK_TABLE_MAIN_OFF,
    PACK_TABLE_MAX_RANKS,
    _URMA_PACK_WORDS,
    pack_table_mesh_off,
)


@datastruct(c_name="MoonepCommCtx")
class MoonepCommCtx:
    rankId: dtypes.uint64
    rankSize: dtypes.uint64
    connectionTable: dtypes.uint64
    localWsAddr: dtypes.uint64  # 本端 workspace 基址
    # 0 = 用逐 peer 连接表（connectionTable）；非 0 = 一条共享连接承载全部 peer。
    urmaConnection: dtypes.uint64
    commModel: dtypes.uint64  # 1 = URMA 批路径（数据面固定为 URMA）
    # 0 = 未启用；非 0 = (MAX_R,) int64 表，存放每个 rank 的 per-pair 连接地址。
    meshConnectionTable: dtypes.uint64


def marshal_ctx(
    rank_id,
    rank_size,
    ws_addr,
    connection_table=0,
    urma_connection=0,
    comm_model=0,
    mesh_connection_table=0,
):
    """将设备上下文序列化为 uint8 NPU 张量，供 kernel 的 StructRef 使用。"""
    value = MoonepCommCtx(
        rankId=rank_id,
        rankSize=rank_size,
        connectionTable=int(connection_table),
        localWsAddr=ws_addr,
        urmaConnection=int(urma_connection),
        commModel=int(comm_model),
        meshConnectionTable=int(mesh_connection_table),
    )
    packed = _marshal_datastruct(value, MoonepCommCtx.__cannbotdsl_datastruct_schema__)
    payload = ctypes.string_at(ctypes.addressof(packed), ctypes.sizeof(packed))
    if len(payload) != CTX_BYTES:
        raise RuntimeError(
            _moonep_error(
                "An internal context-layout mismatch was detected (this usually "
                "means the Python modules and the native library versions do "
                "not match)",
                "Reinstall matching versions of cann_ops_transformer and cannbotdsl",
            ),
        )
    return torch.tensor(list(payload), dtype=torch.uint8).npu()


_BYTE_WEIGHTS = tuple(256**index for index in range(8))
SQE_U64_WORDS = 8
SQE_U64_WORDS_MAX = 12  # UB 暂存槽宽：读写只用前 8 word，余量兼容 96B notify
SQE_BB = 1
SQE_RB_DEPTH = 4
DOORBELL_EVERY = 8
# 三种 WQE 收尾语义：INNER 批内 Relax 无 CQE；FINAL 批末 Strong+fence+CQE，
# 一个 CQE 覆盖整批；SOLO 为独立单笔（Relax+fence+CQE）。
URMA_FLAG_INNER = 0x05
URMA_FLAG_FINAL = 0x2E
URMA_FLAG_SOLO = 0x2D
_URMA_BATCH_MARGIN = 64  # SQ 空闲槽低于该值时提前封批回收
# 共享连接的 jetty 数上限：block i 独占 jetty i，越界会取到未分配队列而挂死。
_URMA_MAX_BLOCKS = 64
# 单笔 WQE（单 SGE）搬运上限；行宽超限时按该值行内切片，切片数再受下一常量约束。
URMA_MAX_WRITE_BYTES = 1 << 28
# 行内切片的编译期展开上限；超出时构造期直接报错，避免发射超限 WQE。
URMA_MAX_ROW_SLICES = 64
# 到达槽内 +0 记主平面 flag、+4 记 mesh 平面 flag；接收侧必须两个槽都到齐。
URMA_MESH_FLAG_OFF = 4


def make_wqe_rb():
    """返回 fill/submit 解耦的 URMA WQE UB 暂存环。"""
    return RingBuffer(
        MemLoc.UB, dtypes.uint64, make_layout((SQE_U64_WORDS_MAX,)), depth=SQE_RB_DEPTH
    )


# jq 五元组 = (sq_base, sq_depth, bb_bytes, head_t, jetty)；
# head_t 是 SQ head 的 GM 写回槽，kernel 尾通过 jq[_JQ_HEAD_T] 落盘，
# 供下次 open 续读。
_JQ_SQ_BASE = 0
_JQ_SQ_DEPTH = 1
_JQ_BB_BYTES = 2
_JQ_HEAD_T = 3
_JQ_JETTY = 4


def urma_flush(jetty, head):
    """经发送 doorbell 发布 SQ head。"""
    cbd.vec_pipe_barrier(cbd.PIPE.ALL)
    cbd.scalar.data_barrier()
    doorbell = _gm_view(jetty.get_sq_doorbell_addr(), 1, dtypes.uint32)
    cbd.scalar.vec_store_bypass(doorbell.ptr(0), dtypes.uint32(head))


@jit
def urma_read_eid_pack(peer):
    """16B 远端 endpoint ID 打包为两个 uint64。"""
    endpoint = make_tensor(peer.get_remote_eid(), make_layout((16,)))
    word0 = dtypes.uint64(0)
    word1 = dtypes.uint64(0)
    for index in range_constexpr(16):
        value = dtypes.uint64(cbd.scalar.load_bypass(endpoint.ptr(index)))
        if index < 8:
            word0 = word0 + value * dtypes.uint64(_BYTE_WEIGHTS[index])
        else:
            word1 = word1 + value * dtypes.uint64(_BYTE_WEIGHTS[index - 8])
    return word0, word1


@jit
def urma_read_pre(jetty, peer):
    """预计算单 jetty 上 Read SQE 的不变字段。"""
    sq_base = dtypes.uint64(jetty.get_sq_base_addr())
    sq_depth = dtypes.uint64(jetty.get_sq_depth())
    bb_bytes = dtypes.uint64(jetty.get_wqe_bb_size())
    token_id = dtypes.uint64(peer.get_token_id(0))
    transport_id = dtypes.uint64(peer.get_tp_id())
    word1 = (
        (transport_id & dtypes.uint64(0xFFFFFF))
        + dtypes.uint64(1 << 24)
        + ((token_id & dtypes.uint64(0xFFFFF)) * dtypes.uint64(1 << 32))
    )
    word2, word3 = urma_read_eid_pack(peer)
    word4 = dtypes.uint64(peer.get_token_value(0))
    remote_base = dtypes.uint64(peer.get_remote_addr(0))
    head_tensor = make_tensor(jetty.get_sq_head_ptr(), make_layout((1,)))
    return (
        sq_base,
        sq_depth,
        bb_bytes,
        word1,
        word2,
        word3,
        word4,
        remote_base,
        head_tensor,
    )


# URMA 批量 WQE 编码器：fill 只写 UB，submit 一次 burst 入 SQ；
# pack_table 存每个 peer 的 SQE 不变字，head 为本笔 WQE 的 SQ 槽位序号。
@jit
def urma_fill_write(
    wqe_ub,
    pack_table,
    peer_rank,
    remote_off,
    src_addr,
    nbytes,
    head,
    jq,
    flag: Constexpr[int],
):
    """在 UB 填充单 SGE Write WQE；不写 SQ，也不推进游标。"""
    _sq_base, sq_depth, _bb_bytes, _head_t, _jetty = jq
    row = dtypes.int64(peer_rank)
    owner = dtypes.uint64(1) - ((head // sq_depth) & dtypes.uint64(1))
    w0 = dtypes.uint64((flag << 16) | (3 << 28) | (3 << 40)) + owner * dtypes.uint64(
        1 << 31
    )
    wqe_ub[0] = w0
    wqe_ub[1] = pack_table[row, 0]
    wqe_ub[2] = pack_table[row, 1]
    wqe_ub[3] = pack_table[row, 2]
    wqe_ub[4] = pack_table[row, 3]
    wqe_ub[5] = pack_table[row, 4] + dtypes.uint64(remote_off)
    wqe_ub[6] = dtypes.uint64(nbytes)
    wqe_ub[7] = dtypes.uint64(src_addr)
    return head + dtypes.uint64(SQE_BB)


@jit
def urma_read_fill(
    wqe_ub,
    pack_table,
    peer_rank,
    remote_off_or_addr,
    dst_addr,
    nbytes,
    head,
    jq,
    flag: Constexpr[int],
    absolute: Constexpr[bool],
):
    """在 UB 填充单 SGE Read WQE；不写 SQ，也不推进游标。"""
    _sq_base, sq_depth, _bb_bytes, _head_t, _jetty = jq
    row = dtypes.int64(peer_rank)
    owner = dtypes.uint64(1) - ((head // sq_depth) & dtypes.uint64(1))
    w0 = dtypes.uint64((flag << 16) | (3 << 28) | (6 << 40)) + owner * dtypes.uint64(
        1 << 31
    )
    wqe_ub[0] = w0
    wqe_ub[1] = pack_table[row, 0]
    wqe_ub[2] = pack_table[row, 1]
    wqe_ub[3] = pack_table[row, 2]
    wqe_ub[4] = pack_table[row, 3]
    if const_expr(absolute):
        wqe_ub[5] = dtypes.uint64(remote_off_or_addr)
    else:
        wqe_ub[5] = pack_table[row, 4] + dtypes.uint64(remote_off_or_addr)
    wqe_ub[6] = dtypes.uint64(nbytes)
    wqe_ub[7] = dtypes.uint64(dst_addr)
    return head + dtypes.uint64(SQE_BB)


@jit
def urma_submit(jq, wqe_ub, head):
    """将 UB 中暂存的 WQE 单次突发写入目标 SQ 槽。"""
    sq_base, sq_depth, bb_bytes, _head_t, _jetty = jq
    slot = sq_base + (head % sq_depth) * bb_bytes
    cbd.mem_copy(
        _gm_view(slot, SQE_U64_WORDS, dtypes.uint64),
        tile_slice(wqe_ub, (SQE_U64_WORDS,), (0,)),
        options=cbd.copy_options(l2_cache_ctl=4),
    )


@jit
def urma_cover_nop(jq, wqe_ub, head):
    """向 SQ 追加带 FINAL 标志的 NOP WQE，以单个 CQE 覆盖整批。"""
    _sq_base, sq_depth, _bb_bytes, _head_t, _jetty = jq
    owner = dtypes.uint64(1) - ((head // sq_depth) & dtypes.uint64(1))
    wqe_ub[0] = dtypes.uint64(
        (URMA_FLAG_FINAL << 16) | (0x11 << 40)
    ) + owner * dtypes.uint64(1 << 31)
    for word in range_constexpr(1, SQE_U64_WORDS):
        wqe_ub[word] = dtypes.uint64(0)
    urma_submit(jq, wqe_ub, head)
    return head + dtypes.uint64(SQE_BB)


@jit
def urma_drain_cover(jq, covered_head, cq_tail, sq_tail):
    """轮询整批唯一的 CQE，回收后将 SQ tail 跳至批末。"""
    _sq_base, _sq_depth, _bb_bytes, _head_t, jetty = jq
    cq_tail, _sq_tail = urma_drain(jetty, 1, cq_tail, sq_tail)
    sq_tail_tensor = make_tensor(jetty.get_sq_tail_ptr(), make_layout((1,)))
    cbd.scalar.vec_store_bypass(sq_tail_tensor.ptr(0), dtypes.uint32(covered_head))
    return cq_tail, covered_head


@jit
def urma_ensure_space(jq, wqe_rb, head, cq_tail, sq_tail):
    """SQ 空闲不足时封批、发布并回收，返回更新后的游标。"""
    _sq_base, sq_depth, _bb_bytes, _head_t, jetty = jq
    if (head - sq_tail) >= (sq_depth - dtypes.uint64(_URMA_BATCH_MARGIN)):
        head = urma_cover_nop(jq, wqe_rb.next_write(), head)
        urma_flush(jetty, head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
    return head, cq_tail, sq_tail


@jit
def urma_fill_write_row(
    wqe_rb,
    pack_table,
    peer,
    remote_off,
    src_addr,
    nbytes: Constexpr[int],
    head,
    jq,
    batched,
    cq_tail,
    sq_tail,
    limit: Constexpr[int] = URMA_MAX_WRITE_BYTES,
):
    """将一行拆为 INNER Write WQE，按需发布 SQ 并回收空间。"""
    slices = (nbytes + limit - 1) // limit
    tail = nbytes - (slices - 1) * limit
    for i in range_constexpr(slices):
        base = i * limit
        chunk = limit if i < slices - 1 else tail
        if const_expr(base == 0):
            row_remote_off = remote_off
            row_src_addr = src_addr
        else:
            row_remote_off = remote_off + dtypes.uint64(base)
            row_src_addr = src_addr + dtypes.uint64(base)
        wqe = wqe_rb.next_write()
        slot_head = head
        head = urma_fill_write(
            wqe,
            pack_table,
            peer,
            row_remote_off,
            row_src_addr,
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
        head, cq_tail, sq_tail = urma_ensure_space(jq, wqe_rb, head, cq_tail, sq_tail)
    return head, cq_tail, sq_tail, batched


@jit
def urma_drain(jetty, count, cq_tail, sq_tail):
    """轮询并回收 count 个 CQE，推进 CQ/SQ tail 并写回 doorbell。"""
    cq_base = dtypes.uint64(jetty.get_cq_base_addr())
    cq_depth = dtypes.uint64(jetty.get_cq_depth())
    cqe_bytes = dtypes.uint64(jetty.get_cqe_size())
    cq_tail_tensor = make_tensor(jetty.get_cq_tail_ptr(), make_layout((1,)))
    sq_tail_tensor = make_tensor(jetty.get_sq_tail_ptr(), make_layout((1,)))
    # CQE 的 phase 位与状态位必须同时匹配；
    # 只看 phase 会把上一圈旧 CQE 误判为本批完成。
    for _ in cbd.range(dtypes.int64(count)):
        completion = _gm_view(
            cq_base + (cq_tail % cq_depth) * cqe_bytes, 1, dtypes.uint32
        )
        header = cbd.scalar.load_bypass(completion.ptr(0))
        stale_phase = (cq_tail // cq_depth) & dtypes.uint64(1)
        while ((dtypes.uint64(header) >> 2) & 1) == stale_phase or (
            dtypes.uint64(header) >> 16
        ) != 0:
            cbd.vec_busy_wait(completion[0], header, cmp=cbd.CmpOp.EQ)
            header = cbd.scalar.load_bypass(completion.ptr(0))
        cq_tail = cq_tail + dtypes.uint64(1)
        sq_tail = sq_tail + dtypes.uint64(SQE_BB)
    cbd.scalar.vec_store_bypass(cq_tail_tensor.ptr(0), dtypes.uint32(cq_tail))
    cbd.scalar.vec_store_bypass(sq_tail_tensor.ptr(0), dtypes.uint32(sq_tail))
    doorbell = _gm_view(jetty.get_cq_doorbell_addr(), 1, dtypes.uint32)
    cbd.scalar.vec_store_bypass(
        doorbell.ptr(0), dtypes.uint32(cq_tail & dtypes.uint64(0xFFFFFF))
    )
    return cq_tail, sq_tail


@jit
def urma_cursors(jetty):
    """读取当前 CQ / SQ 回收游标。"""
    cq_tail_tensor = make_tensor(jetty.get_cq_tail_ptr(), make_layout((1,)))
    sq_tail_tensor = make_tensor(jetty.get_sq_tail_ptr(), make_layout((1,)))
    cq_tail = dtypes.uint64(cbd.scalar.load_bypass(cq_tail_tensor.ptr(0)))
    sq_tail = dtypes.uint64(cbd.scalar.load_bypass(sq_tail_tensor.ptr(0)))
    return cq_tail, sq_tail


def make_urma_pack_table():
    """创建 (MAX_R, _URMA_PACK_WORDS) u64 UB pack table；
    前 5 个 word 为 SQE 不变字，其余为对齐填充。
    """
    return Buffer(MemLoc.UB, dtypes.uint64, make_layout((MAX_R, _URMA_PACK_WORDS)))


@jit
def load_urma_pack_table_ub(pack_table, ws_addr, rank_size, mesh):
    """将构造期生成的 pack table 从 GM 整表装载到 UB，主/mesh 平面同式。

    每行 64B（8 个 u64），前 5 个为有效 SQE 字段，其余 3 个为对齐填充。
    pad_val=0 仅将未写入的尾部清零，rank_size 行之外的区域不被消费。
    """
    ws_base = dtypes.uint64(ws_addr)
    if const_expr(mesh):
        off = int(pack_table_mesh_off(rank_size))
    else:
        off = PACK_TABLE_MAIN_OFF
    src = make_tensor(
        make_pointer(
            dtypes.uint64,
            ws_base + dtypes.uint64(HEAP_BASE + off),
            MemLoc.GM,
        ),
        make_layout((int(rank_size), _URMA_PACK_WORDS)),
    )
    mem_copy(
        tile_slice(pack_table, (int(rank_size), _URMA_PACK_WORDS), (0, 0)),
        tile_slice(src, (int(rank_size), _URMA_PACK_WORDS), (0, 0)),
        options=cbd.copy_options(pad_val=0),
    )


@jit
def urma_pack_peers(ctx, pack_table, rank_size: Constexpr[int]):
    """从共享连接提取各 peer 的 SQE 不变字并写入 UB pack table。"""
    conn = comm.UrmaConnection.from_address(dtypes.uint64(ctx.urmaConnection))
    my_rank = dtypes.uint64(ctx.rankId)
    for p in range_constexpr(MAX_R):
        if p < rank_size and dtypes.uint64(p) != my_rank:
            peer_idx = dtypes.uint32(dtypes.uint64(p))
            if dtypes.uint64(p) > my_rank:
                peer_idx = peer_idx - dtypes.uint32(1)
            peer = conn.get_peer(peer_idx)
            word1 = (
                (dtypes.uint64(peer.get_tp_id()) & dtypes.uint64(0xFFFFFF))
                + dtypes.uint64(1 << 24)
                + (
                    (dtypes.uint64(peer.get_token_id(0)) & dtypes.uint64(0xFFFFF))
                    * dtypes.uint64(1 << 32)
                )
            )
            word2, word3 = urma_read_eid_pack(peer)
            pack_table[p, 0] = word1
            pack_table[p, 1] = word2
            pack_table[p, 2] = word3
            pack_table[p, 3] = dtypes.uint64(peer.get_token_value(0))
            pack_table[p, 4] = dtypes.uint64(peer.get_remote_addr(0))


@jit
def urma_pack_mesh_peers(ctx, mesh_pack_table, rank_size: Constexpr[int]):
    """从 per-pair 连接提取 mesh 平面的 SQE 不变字并写入 UB pack table。"""
    my_rank = dtypes.uint64(ctx.rankId)
    table = make_tensor(
        make_pointer(dtypes.int64, dtypes.int64(ctx.meshConnectionTable), MemLoc.GM),
        make_layout((MAX_R,)),
    )
    for p in range_constexpr(MAX_R):
        if p < rank_size and dtypes.uint64(p) != my_rank:
            address = dtypes.uint64(table[dtypes.int64(p)])
            if address != dtypes.uint64(0):
                conn = comm.UrmaConnection.from_address(address)
                peer = conn.get_peer(dtypes.uint32(0))
                word1 = (
                    (dtypes.uint64(peer.get_tp_id()) & dtypes.uint64(0xFFFFFF))
                    + dtypes.uint64(1 << 24)
                    + (
                        (dtypes.uint64(peer.get_token_id(0)) & dtypes.uint64(0xFFFFF))
                        * dtypes.uint64(1 << 32)
                    )
                )
                word2, word3 = urma_read_eid_pack(peer)
                mesh_pack_table[p, 0] = word1
                mesh_pack_table[p, 1] = word2
                mesh_pack_table[p, 2] = word3
                mesh_pack_table[p, 3] = dtypes.uint64(peer.get_token_value(0))
                mesh_pack_table[p, 4] = dtypes.uint64(peer.get_remote_addr(0))
            else:
                for w in range_constexpr(_URMA_PACK_WORDS):
                    mesh_pack_table[p, w] = dtypes.uint64(0)


@jit
def urma_ctx_open(ctx):
    """打开共享连接中本 block 独占的 jetty，并读取 SQ/CQ 游标。"""
    conn = comm.UrmaConnection.from_address(dtypes.uint64(ctx.urmaConnection))
    jetty = conn.get_jetty(dtypes.uint32(get_block_idx()))
    head_t = make_tensor(jetty.get_sq_head_ptr(), make_layout((1,)))
    head = dtypes.uint64(cbd.scalar.load_bypass(head_t.ptr(0)))
    cq_tail, sq_tail = urma_cursors(jetty)
    jq = (
        dtypes.uint64(jetty.get_sq_base_addr()),
        dtypes.uint64(jetty.get_sq_depth()),
        dtypes.uint64(jetty.get_wqe_bb_size()),
        head_t,
        jetty,
    )
    return jq, head, cq_tail, sq_tail


# u8 上下文视图：kernel 收到的是 MoonepCommCtx 的字节张量，按字段偏移标量读；
# 偏移常量与 marshal_ctx/CTX_BYTES 必须同步，否则会读到错位字段。
CTX_BYTES = 56
_CTX_RANK_ID = 0
_CTX_CONN_TABLE = 16
_CTX_LOCAL_WS = 24
_CTX_URMA_CONN = 32
_CTX_MESH_TABLE = 48


@jit
def ctx_field_u64(ctx, byte_off):
    """从 u8 上下文视图按字节偏移旁路读取 u64 字段。"""
    view = _gm_view(tensor_address(ctx) + dtypes.uint64(byte_off), 1, dtypes.uint64)
    return dtypes.uint64(cbd.scalar.load_bypass(view.ptr(0)))


@jit
def ctx_load_view(ctx):
    """提取 prefetch kernel 所需的 rank、workspace 与连接字段。"""
    my_rank = ctx_field_u64(ctx, _CTX_RANK_ID)
    ws_addr = ctx_field_u64(ctx, _CTX_LOCAL_WS)
    urma_conn = ctx_field_u64(ctx, _CTX_URMA_CONN)
    mesh_table = ctx_field_u64(ctx, _CTX_MESH_TABLE)
    return my_rank, ws_addr, urma_conn, mesh_table


@jit
def urma_ctx_open_addr(urma_conn):
    """按显式连接地址打开本 block 独占的 jetty，并读取 SQ/CQ 游标。"""
    conn = comm.UrmaConnection.from_address(dtypes.uint64(urma_conn))
    jetty = conn.get_jetty(dtypes.uint32(get_block_idx()))
    head_t = make_tensor(jetty.get_sq_head_ptr(), make_layout((1,)))
    head = dtypes.uint64(cbd.scalar.load_bypass(head_t.ptr(0)))
    cq_tail, sq_tail = urma_cursors(jetty)
    jq = (
        dtypes.uint64(jetty.get_sq_base_addr()),
        dtypes.uint64(jetty.get_sq_depth()),
        dtypes.uint64(jetty.get_wqe_bb_size()),
        head_t,
        jetty,
    )
    return jq, head, cq_tail, sq_tail


@jit
def urma_pack_peers_addr(urma_conn, my_rank, pack_table, rank_size: Constexpr[int]):
    """按显式连接地址填充主平面 UB pack table。"""
    conn = comm.UrmaConnection.from_address(dtypes.uint64(urma_conn))
    for p in range_constexpr(MAX_R):
        if p < rank_size and dtypes.uint64(p) != my_rank:
            peer_idx = dtypes.uint32(dtypes.uint64(p))
            if dtypes.uint64(p) > my_rank:
                peer_idx = peer_idx - dtypes.uint32(1)
            peer = conn.get_peer(peer_idx)
            word1 = (
                (dtypes.uint64(peer.get_tp_id()) & dtypes.uint64(0xFFFFFF))
                + dtypes.uint64(1 << 24)
                + (
                    (dtypes.uint64(peer.get_token_id(0)) & dtypes.uint64(0xFFFFF))
                    * dtypes.uint64(1 << 32)
                )
            )
            word2, word3 = urma_read_eid_pack(peer)
            pack_table[p, 0] = word1
            pack_table[p, 1] = word2
            pack_table[p, 2] = word3
            pack_table[p, 3] = dtypes.uint64(peer.get_token_value(0))
            pack_table[p, 4] = dtypes.uint64(peer.get_remote_addr(0))


@jit
def urma_pack_mesh_peers_addr(
    mesh_table, my_rank, mesh_pack_table, rank_size: Constexpr[int]
):
    """按显式连接表地址填充 mesh 平面 UB pack table。"""
    table = make_tensor(
        make_pointer(dtypes.int64, dtypes.int64(mesh_table), MemLoc.GM),
        make_layout((MAX_R,)),
    )
    for p in range_constexpr(MAX_R):
        if p < rank_size and dtypes.uint64(p) != my_rank:
            address = dtypes.uint64(table[dtypes.int64(p)])
            if address != dtypes.uint64(0):
                conn = comm.UrmaConnection.from_address(address)
                peer = conn.get_peer(dtypes.uint32(0))
                word1 = (
                    (dtypes.uint64(peer.get_tp_id()) & dtypes.uint64(0xFFFFFF))
                    + dtypes.uint64(1 << 24)
                    + (
                        (dtypes.uint64(peer.get_token_id(0)) & dtypes.uint64(0xFFFFF))
                        * dtypes.uint64(1 << 32)
                    )
                )
                word2, word3 = urma_read_eid_pack(peer)
                mesh_pack_table[p, 0] = word1
                mesh_pack_table[p, 1] = word2
                mesh_pack_table[p, 2] = word3
                mesh_pack_table[p, 3] = dtypes.uint64(peer.get_token_value(0))
                mesh_pack_table[p, 4] = dtypes.uint64(peer.get_remote_addr(0))
            else:
                for w in range_constexpr(_URMA_PACK_WORDS):
                    mesh_pack_table[p, w] = dtypes.uint64(0)


@jit
def urma_mesh_open_addr(mesh_table, peer_rank):
    """打开 peer 的 per-pair 连接、本 block 独占的 jetty 及 SQ/CQ 游标。"""
    table = make_tensor(
        make_pointer(dtypes.int64, dtypes.int64(mesh_table), MemLoc.GM),
        make_layout((MAX_R,)),
    )
    connection = comm.UrmaConnection.from_address(
        dtypes.uint64(table[dtypes.int64(peer_rank)])
    )
    jetty = connection.get_jetty(dtypes.uint32(get_block_idx()))
    head_t = make_tensor(jetty.get_sq_head_ptr(), make_layout((1,)))
    head = dtypes.uint64(cbd.scalar.load_bypass(head_t.ptr(0)))
    cq_tail, sq_tail = urma_cursors(jetty)
    jq = (
        dtypes.uint64(jetty.get_sq_base_addr()),
        dtypes.uint64(jetty.get_sq_depth()),
        dtypes.uint64(jetty.get_wqe_bb_size()),
        head_t,
        jetty,
    )
    return jq, head, cq_tail, sq_tail


@jit
def urma_mesh_open(ctx, peer_rank):
    """从上下文读取 mesh 连接表并打开对应 peer 的队列。"""
    return urma_mesh_open_addr(dtypes.int64(ctx.meshConnectionTable), peer_rank)


@jit
def urma_pair_pack_state_addr(
    mesh_table,
    my_rank,
    ub_pair_q,
    ub_pair_head,
    ub_pair_cq_tail,
    ub_pair_sq_tail,
    rank_size: Constexpr[int],
):
    """按原始 rank 缓存各 per-pair jetty 的队列地址和 SQ/CQ 游标。"""
    table = make_tensor(
        make_pointer(dtypes.int64, dtypes.int64(mesh_table), MemLoc.GM),
        make_layout((MAX_R,)),
    )
    for p in range_constexpr(MAX_R):
        if p < rank_size and dtypes.int64(p) != my_rank:
            address = dtypes.uint64(table[dtypes.int64(p)])
            if address != dtypes.uint64(0):
                jq_p, head_p, cq_p, sq_p = urma_mesh_open_addr(
                    mesh_table, dtypes.int64(p)
                )
                jetty = jq_p[_JQ_JETTY]
                ub_pair_q[p, 0] = dtypes.uint64(jq_p[0])
                ub_pair_q[p, 1] = dtypes.uint64(jq_p[1])
                ub_pair_q[p, 2] = dtypes.uint64(jq_p[2])
                ub_pair_q[p, 3] = dtypes.uint64(jetty.get_sq_doorbell_addr())
                ub_pair_q[p, 4] = dtypes.uint64(jetty.get_cq_base_addr())
                ub_pair_q[p, 5] = dtypes.uint64(jetty.get_cq_depth())
                ub_pair_q[p, 6] = dtypes.uint64(jetty.get_cqe_size())
                ub_pair_q[p, 7] = dtypes.uint64(jetty.get_cq_doorbell_addr())
                ub_pair_q[p, 8] = tensor_address(
                    make_tensor(jetty.get_cq_tail_ptr(), make_layout((1,)))
                )
                ub_pair_q[p, 9] = tensor_address(
                    make_tensor(jetty.get_sq_tail_ptr(), make_layout((1,)))
                )
                ub_pair_head[p] = head_p
                ub_pair_cq_tail[p] = cq_p
                ub_pair_sq_tail[p] = sq_p
            else:
                for w in range_constexpr(10):
                    ub_pair_q[p, w] = dtypes.uint64(0)
                ub_pair_head[p] = dtypes.uint64(0)
                ub_pair_cq_tail[p] = dtypes.uint64(0)
                ub_pair_sq_tail[p] = dtypes.uint64(0)


@jit
def urma_pair_head_writeback_addr(
    mesh_table, my_rank, ub_pair_q, ub_pair_head, rank_size: Constexpr[int]
):
    """将各 per-pair SQ head 游标写回对应 jetty。"""
    for p in range_constexpr(MAX_R):
        if p < rank_size and dtypes.int64(p) != my_rank:
            if dtypes.uint64(ub_pair_q[p, 1]) != dtypes.uint64(0):
                jq_m, _head_wb, _cq_wb, _sq_wb = urma_mesh_open_addr(
                    mesh_table, dtypes.int64(p)
                )
                cbd.scalar.vec_store_bypass(
                    jq_m[_JQ_HEAD_T].ptr(0), dtypes.uint64(ub_pair_head[p])
                )


# 构造期把每个 peer 的 SQE 不变字写成 GM 打包表，
# push kernel 头整表 MTE2 装载，避免每块逐 peer 解析连接对象。
_PACK_ROW_BYTES = _URMA_PACK_WORDS * 8


@jit
def _pack_peer_words(peer):
    """返回单个 peer 的 5 个 SQE 不变字。"""
    word1 = (
        (dtypes.uint64(peer.get_tp_id()) & dtypes.uint64(0xFFFFFF))
        + dtypes.uint64(1 << 24)
        + (
            (dtypes.uint64(peer.get_token_id(0)) & dtypes.uint64(0xFFFFF))
            * dtypes.uint64(1 << 32)
        )
    )
    word2, word3 = urma_read_eid_pack(peer)
    word4 = dtypes.uint64(peer.get_token_value(0))
    word5 = dtypes.uint64(peer.get_remote_addr(0))
    return word1, word2, word3, word4, word5


@jit
def _pack_table_store_row(row_addr, w0, w1, w2, w3, w4):
    """将单行的 5 个 SQE 不变字旁路写入 GM；调用方负责发射后的数据可见性。"""
    cbd.scalar.vec_store_bypass(_gm_view(row_addr, 1, dtypes.uint64).ptr(0), w0)
    cbd.scalar.vec_store_bypass(
        _gm_view(row_addr + dtypes.uint64(8), 1, dtypes.uint64).ptr(0), w1
    )
    cbd.scalar.vec_store_bypass(
        _gm_view(row_addr + dtypes.uint64(16), 1, dtypes.uint64).ptr(0), w2
    )
    cbd.scalar.vec_store_bypass(
        _gm_view(row_addr + dtypes.uint64(24), 1, dtypes.uint64).ptr(0), w3
    )
    cbd.scalar.vec_store_bypass(
        _gm_view(row_addr + dtypes.uint64(32), 1, dtypes.uint64).ptr(0), w4
    )


@kernel
class _MoonepUrmaPackTableKernel:
    def __init__(self, rank_size):
        """保存生成 URMA pack table 所需的 rank 数。"""
        self._r = int(rank_size)

    def __call__(self, ctx: StructRef[MoonepCommCtx]):
        """按 rank 生成并写入主平面及 mesh 平面的 GM SQE pack table。"""
        rank_size = self._r
        blk = dtypes.int64(get_block_idx())
        my_rank = dtypes.uint64(ctx.rankId)
        ws_base = dtypes.uint64(ctx.localWsAddr)
        row_bytes = dtypes.uint64(_PACK_ROW_BYTES)
        if blk < dtypes.int64(rank_size):
            shared = dtypes.uint64(ctx.urmaConnection)
            main_row = (
                ws_base
                + dtypes.uint64(HEAP_BASE + PACK_TABLE_MAIN_OFF)
                + dtypes.uint64(blk) * row_bytes
            )
            if shared != dtypes.uint64(0):
                if dtypes.uint64(blk) == my_rank:
                    # 本 rank 行没有对应 peer，写零占位；消费侧只读 peer 行。
                    _pack_table_store_row(
                        main_row,
                        dtypes.uint64(0),
                        dtypes.uint64(0),
                        dtypes.uint64(0),
                        dtypes.uint64(0),
                        dtypes.uint64(0),
                    )
                else:
                    conn = comm.UrmaConnection.from_address(shared)
                    peer_idx = dtypes.uint32(dtypes.uint64(blk))
                    if dtypes.uint64(blk) > my_rank:
                        peer_idx = peer_idx - dtypes.uint32(1)
                    peer = conn.get_peer(peer_idx)
                    w0, w1, w2, w3, w4 = _pack_peer_words(peer)
                    _pack_table_store_row(main_row, w0, w1, w2, w3, w4)
            else:
                _pack_table_store_row(
                    main_row,
                    dtypes.uint64(0),
                    dtypes.uint64(0),
                    dtypes.uint64(0),
                    dtypes.uint64(0),
                    dtypes.uint64(0),
                )
            # 只有双平面/PAIR 形态才写 mesh 表；其余形态保持零值。
            if dtypes.uint64(ctx.meshConnectionTable) != dtypes.uint64(0):
                table = make_tensor(
                    make_pointer(
                        dtypes.int64, dtypes.int64(ctx.meshConnectionTable), MemLoc.GM
                    ),
                    make_layout((MAX_R,)),
                )
                mesh_row = (
                    ws_base
                    + dtypes.uint64(HEAP_BASE + int(pack_table_mesh_off(rank_size)))
                    + dtypes.uint64(blk) * row_bytes
                )
                if dtypes.uint64(blk) == my_rank:
                    _pack_table_store_row(
                        mesh_row,
                        dtypes.uint64(0),
                        dtypes.uint64(0),
                        dtypes.uint64(0),
                        dtypes.uint64(0),
                        dtypes.uint64(0),
                    )
                else:
                    address = dtypes.uint64(table[blk])
                    if address != dtypes.uint64(0):
                        conn = comm.UrmaConnection.from_address(address)
                        peer = conn.get_peer(dtypes.uint32(0))
                        w0, w1, w2, w3, w4 = _pack_peer_words(peer)
                        _pack_table_store_row(mesh_row, w0, w1, w2, w3, w4)
                    else:
                        _pack_table_store_row(
                            mesh_row,
                            dtypes.uint64(0),
                            dtypes.uint64(0),
                            dtypes.uint64(0),
                            dtypes.uint64(0),
                            dtypes.uint64(0),
                        )


_PACK_PROGRAMS = {}
_PACK_LOCK = threading.Lock()


def _make_pack_table_host(rank_size):
    """创建启动 URMA pack table kernel 的 host program。"""

    @host
    def _pack_table_host(ctx: StructRef[MoonepCommCtx]):
        """启动按 rank_size 配置的 URMA pack table kernel。"""
        _MoonepUrmaPackTableKernel(rank_size)[rank_size](ctx)

    return _pack_table_host


def get_urma_pack_table_program(rank_size):
    """返回按 rank_size 缓存的 pack table host program。"""
    key = int(rank_size)
    if key < 2 or key > PACK_TABLE_MAX_RANKS:
        raise ValueError(
            _moonep_error(
                f"the EP group size {key} is outside the supported range "
                f"[2, {PACK_TABLE_MAX_RANKS}] for this transfer path",
                "Use an EP group size within that range",
            ),
        )
    with _PACK_LOCK:
        prog = _PACK_PROGRAMS.get(key)
        if prog is None:
            prog = cbd.compile(_make_pack_table_host(key), StructRef[MoonepCommCtx])
            _PACK_PROGRAMS[key] = prog
        return prog


def launch_urma_pack_tables(ctx_tensor, rank_size):
    """写入 SQE pack table，并同步当前流以保证后续数据可见。"""
    get_urma_pack_table_program(rank_size)(ctx_tensor)
    torch.npu.current_stream().synchronize()


# per-pair 连接状态：ub_pair_q 行 = 原始 rank，10 列依次为 SQ/CQ 基址与
# 深度、doorbell、CQE 大小、tail 指针地址；
# ub_pair_{head,cq_tail,sq_tail} 为运行期游标，
# 块 i 与各连接的 get_jetty(i) 一一对应，保证每 SQ 单提交者。
@jit
def urma_pair_read_fill(
    wqe_ub,
    pack_table,
    peer_rank,
    remote_off_or_addr,
    dst_addr,
    nbytes,
    head,
    sq_depth,
    flag: Constexpr[int],
    absolute: Constexpr[bool],
):
    """在 UB 填充 per-pair 单 SGE Read WQE；不写 SQ，也不推进游标。"""
    row = dtypes.int64(peer_rank)
    owner = dtypes.uint64(1) - ((head // sq_depth) & dtypes.uint64(1))
    w0 = dtypes.uint64((flag << 16) | (3 << 28) | (6 << 40)) + owner * dtypes.uint64(
        1 << 31
    )
    wqe_ub[0] = w0
    wqe_ub[1] = pack_table[row, 0]
    wqe_ub[2] = pack_table[row, 1]
    wqe_ub[3] = pack_table[row, 2]
    wqe_ub[4] = pack_table[row, 3]
    if const_expr(absolute):
        wqe_ub[5] = dtypes.uint64(remote_off_or_addr)
    else:
        wqe_ub[5] = pack_table[row, 4] + dtypes.uint64(remote_off_or_addr)
    wqe_ub[6] = dtypes.uint64(nbytes)
    wqe_ub[7] = dtypes.uint64(dst_addr)
    return head + dtypes.uint64(SQE_BB)


@jit
def urma_pair_submit(ub_pair_q, peer_rank, wqe_ub, head):
    """将暂存 WQE 单次突发写入 per-pair SQ 槽。"""
    sq_base = dtypes.uint64(ub_pair_q[peer_rank, 0])
    sq_depth = dtypes.uint64(ub_pair_q[peer_rank, 1])
    bb_bytes = dtypes.uint64(ub_pair_q[peer_rank, 2])
    slot = sq_base + (head % sq_depth) * bb_bytes
    cbd.mem_copy(
        _gm_view(slot, SQE_U64_WORDS, dtypes.uint64),
        tile_slice(wqe_ub, (SQE_U64_WORDS,), (0,)),
        options=cbd.copy_options(l2_cache_ctl=4),
    )


@jit
def urma_pair_doorbell(ub_pair_q, peer_rank, head):
    """通过对应连接的 doorbell 发布 per-pair SQ head。"""
    doorbell = _gm_view(dtypes.uint64(ub_pair_q[peer_rank, 3]), 1, dtypes.uint32)
    cbd.scalar.vec_store_bypass(doorbell.ptr(0), dtypes.uint32(head))


@jit
def urma_pair_drain_one(ub_pair_q, peer_rank, cq_tail, sq_tail):
    """回收一个 per-pair CQE，推进并写回 CQ/SQ tail。"""
    cq_base = dtypes.uint64(ub_pair_q[peer_rank, 4])
    cq_depth = dtypes.uint64(ub_pair_q[peer_rank, 5])
    cqe_bytes = dtypes.uint64(ub_pair_q[peer_rank, 6])
    completion = _gm_view(cq_base + (cq_tail % cq_depth) * cqe_bytes, 1, dtypes.uint32)
    header = cbd.scalar.load_bypass(completion.ptr(0))
    stale_phase = (cq_tail // cq_depth) & dtypes.uint64(1)
    while ((dtypes.uint64(header) >> 2) & 1) == stale_phase or (
        dtypes.uint64(header) >> 16
    ) != 0:
        cbd.vec_busy_wait(completion[0], header, cmp=cbd.CmpOp.EQ)
        header = cbd.scalar.load_bypass(completion.ptr(0))
    cq_tail = cq_tail + dtypes.uint64(1)
    sq_tail = sq_tail + dtypes.uint64(SQE_BB)
    cq_tail_tensor = _gm_view(dtypes.uint64(ub_pair_q[peer_rank, 8]), 1, dtypes.uint32)
    cbd.scalar.vec_store_bypass(cq_tail_tensor.ptr(0), dtypes.uint32(cq_tail))
    sq_tail_tensor = _gm_view(dtypes.uint64(ub_pair_q[peer_rank, 9]), 1, dtypes.uint32)
    cbd.scalar.vec_store_bypass(sq_tail_tensor.ptr(0), dtypes.uint32(sq_tail))
    doorbell = _gm_view(dtypes.uint64(ub_pair_q[peer_rank, 7]), 1, dtypes.uint32)
    cbd.scalar.vec_store_bypass(
        doorbell.ptr(0), dtypes.uint32(cq_tail & dtypes.uint64(0xFFFFFF))
    )
    return cq_tail, sq_tail


@jit
def urma_pair_cover_nop(ub_pair_q, peer_rank, wqe_ub, head):
    """向 per-pair SQ 追加 FINAL NOP WQE，以单个 CQE 覆盖前序整批。"""
    sq_depth = dtypes.uint64(ub_pair_q[peer_rank, 1])
    owner = dtypes.uint64(1) - ((head // sq_depth) & dtypes.uint64(1))
    wqe_ub[0] = dtypes.uint64(
        (URMA_FLAG_FINAL << 16) | (0x11 << 40)
    ) + owner * dtypes.uint64(1 << 31)
    for word in range_constexpr(1, SQE_U64_WORDS):
        wqe_ub[word] = dtypes.uint64(0)
    urma_pair_submit(ub_pair_q, peer_rank, wqe_ub, head)
    return head + dtypes.uint64(SQE_BB)


_CONNECT_LOCK = threading.Lock()
_TAG_SEQ = 0  # 同通信域内连接 tag 唯一化：全 rank 按同一序列推进

_LIVE_CONNECTIONS = []
_REG_LOCK = threading.Lock()
_WORKER_CLEANUP = None


def _register_connection(conn):
    """将连接加入活动连接注册表并返回该连接。"""
    global _WORKER_CLEANUP
    with _REG_LOCK:
        # forkserver 子进程可能跳过 atexit，在首次建链时注册进程退出回调。
        if parent_process() is not None and (
            _WORKER_CLEANUP is None or not _WORKER_CLEANUP.still_active()
        ):
            _WORKER_CLEANUP = Finalize(None, _disconnect_all, exitpriority=10)
        _LIVE_CONNECTIONS.append(conn)
    return conn


def _unregister_connection(conn):
    """从活动连接注册表中移除指定连接。"""
    with _REG_LOCK:
        try:
            _LIVE_CONNECTIONS.remove(conn)
        except ValueError:
            pass


@atexit.register
def _disconnect_all():
    """在进程退出时逆序断开并清空所有活动连接。"""
    with _REG_LOCK:
        conns = list(reversed(_LIVE_CONNECTIONS))
        _LIVE_CONNECTIONS.clear()
    for conn in conns:
        try:
            conn.disconnect()
        except Exception:  # noqa: BLE001
            pass


# 两套拓扑查询面：x86 native handle 提供 get_protocols/check_reachable，
# aarch64 只有逐 peer 的 get_peer_protocols；按可用面选择适配器。
class _TopoNative:
    def __init__(self, domain, handle):
        """保存通信域及 native 拓扑查询句柄。"""
        self._domain = domain
        self._handle = handle

    def protocols(self, layer, peer):
        """通过 native 句柄返回指定 layer 的协议值列表。"""
        return [_proto_value(x) for x in self._handle.get_protocols(layer)]

    def reachable(self, layer, peer, proto):
        """检查本 rank 是否可通过指定 layer 和协议到达 peer。"""
        my_rank = self._domain.get_rank_id()
        return bool(self._handle.check_reachable(my_rank, peer, layer, proto))


class _TopoPeerProto:
    def __init__(self, handle):
        """保存逐 peer 拓扑查询句柄。"""
        self._handle = handle

    def protocols(self, layer, peer):
        """返回指定 layer 上与 peer 通信可用的协议值列表。"""
        return [_proto_value(x) for x in self._handle.get_peer_protocols(layer, peer)]

    def reachable(self, layer, peer, proto):
        """根据 peer 的协议列表判断指定协议是否可达。"""
        return proto in self.protocols(layer, peer)


def _topo_surface(domain):
    """按已安装 runtime 返回统一拓扑查询适配器。"""
    native = getattr(domain, "_native", None)
    if native is not None and hasattr(native, "get_protocols"):
        return _TopoNative(domain, native)
    if hasattr(domain, "get_peer_protocols"):
        return _TopoPeerProto(domain)
    raise comm.CommError(
        _moonep_error(
            "the HCCL runtime does not expose topology information (both the "
            "native and the Python handles are missing)",
            "Check that the cannbotdsl version matches the installed CANN runtime",
        ),
    )


def _proto_value(x):
    """将带名称的协议枚举转换为 runtime 整数值，其余值原样返回。"""
    if hasattr(x, "name"):
        return int(getattr(comm._native(), x.name))
    return x


def _full_coverage_layers(domain, peers, proto_enum):
    """返回所有 peer 均以目标协议可达的 layer，按层序升序排列。"""
    surface = _topo_surface(domain)
    layers = domain.get_layers()
    if not layers:
        raise ValueError(
            _moonep_error(
                "communication domain has no available network layer",
                "Check the HCCL topology and that all ranks joined the same communicator",
            ),
        )
    proto = _proto_value(proto_enum)
    ordered = sorted(peers)
    return [
        layer
        for layer in layers
        if all(
            proto in surface.protocols(layer, p) and surface.reachable(layer, p, proto)
            for p in ordered
        )
    ]


def _full_coverage_layers_urma(domain, peers):
    """返回所有 peer 均 UB_CTP 可达的共享建连候选层。"""
    return _full_coverage_layers(domain, peers, comm.UrmaProtocol.UB_CTP)


def _group_peers_by_layer(domain, peers, proto_enum):
    """按首个可达 layer 对 peer 分组，不可达 peer 归入 None。"""
    surface = _topo_surface(domain)
    layers = domain.get_layers()
    if not layers:
        raise ValueError(
            _moonep_error(
                "communication domain has no available network layer",
                "Check the HCCL topology and that all ranks joined the same communicator",
            ),
        )
    proto = _proto_value(proto_enum)
    groups = {}
    for p in sorted(peers):
        for layer in layers:
            if proto not in surface.protocols(layer, p):
                continue
            if surface.reachable(layer, p, proto):
                groups.setdefault(layer, []).append(p)
                break
        else:
            groups.setdefault(None, []).append(p)
    return groups


def check_urma_block_limit(blocks, what):
    """校验算子启动 block 数不超过共享 URMA 连接的 jetty 数。"""
    blocks = int(blocks)
    if blocks > _URMA_MAX_BLOCKS:
        raise ValueError(
            _moonep_error(
                f"the requested parallelism ({blocks} workers) exceeds the "
                f"shared communication connection capacity "
                f"({_URMA_MAX_BLOCKS} workers)",
                "Lower MOONEP_PUSH_BLOCKS, or unset MOONEP_URMA_BATCH",
            ),
        )
    return blocks


def _connect_urma_shared(domain, rank, peers, memories, unique_tag):
    """优先建立全 peer 共享 URMA 连接，必要时按 layer 分组。"""
    layer_failures = []
    for layer in _full_coverage_layers_urma(domain, peers):
        try:
            connection = _register_connection(
                domain.connect(
                    peers=sorted(peers),
                    layer=layer,
                    transport=comm.Urma(
                        protocol=comm.UrmaProtocol.UB_CTP,
                        jetty_count=_URMA_MAX_BLOCKS,
                    ),
                    memories=memories,
                    tag=f"{unique_tag}-L{layer}",
                )
            )
            return [connection], int(connection.get_address()), None, layer
        except comm.CommError as exc:
            layer_failures.append(f"layer {layer}: {exc}")
            leftover = getattr(exc, "cleanup_connection", None)
            if leftover is not None:
                try:
                    leftover.disconnect()
                except Exception:  # noqa: BLE001
                    pass
    groups = _group_peers_by_layer(domain, peers, comm.UrmaProtocol.UB_CTP)
    unreachable = groups.pop(None, [])
    detail = ""
    if layer_failures:
        detail = "; full-coverage-layer connection failure: " + ";".join(layer_failures)
    if unreachable:
        raise comm.CommError(
            _moonep_error(
                f"URMA unreachable peers: {sorted(unreachable)}{detail}",
                "Check URMA links for the listed peers and that all ranks joined the same group",
            ),
        )
    connections = []
    addresses = [0] * MAX_R
    for layer in sorted(groups):
        group_peers = sorted(groups[layer])
        members = sorted((rank, *group_peers))
        group_tag = f"{unique_tag}-g" + "_".join(str(member) for member in members)
        connection = _register_connection(
            domain.connect(
                peers=group_peers,
                layer=layer,
                transport=comm.Urma(
                    protocol=comm.UrmaProtocol.UB_CTP,
                    jetty_count=_URMA_MAX_BLOCKS,
                ),
                memories=memories,
                tag=group_tag,
            )
        )
        connections.append(connection)
        address = int(connection.get_address())
        for peer in group_peers:
            addresses[peer] = address
    table = torch.tensor(addresses, dtype=torch.int64).npu()
    return connections, 0, table, None


def _compact_connection_table(mesh_table, peers):
    """生成按 peer 紧凑排序的 per-pair 连接地址表。"""
    compact_addresses = [int(mesh_table[peer].item()) for peer in sorted(peers)]
    compact_addresses += [0] * (MAX_R - len(compact_addresses))
    return torch.tensor(compact_addresses, dtype=torch.int64).npu()


def _local_mesh_peers(domain, peers, exclude_layer):
    """返回可用于 mesh 第二平面的本机 peer；L0 mesh 不跨机。"""
    layers = [layer for layer in domain.get_layers() if layer != exclude_layer]
    if not layers:
        return []
    members = set()
    for layer in layers:
        try:
            group = domain.get_net_instance_ranks(layer)
        except Exception:  # noqa: BLE001
            continue
        if group:
            members.update(int(r) for r in group)
    return sorted(peer for peer in peers if peer in members)


def _connect_urma_mesh_table(
    domain, rank, peers, memories, unique_tag, exclude_layer, allow_partial=False
):
    """建立 per-pair mesh 连接表，用作 FULLMESH_ONLY 主平面或第二平面。"""
    surface = _topo_surface(domain)
    layers = [layer for layer in domain.get_layers() if layer != exclude_layer]
    if not layers:
        raise comm.CommError(
            _moonep_error(
                "the second network plane has no unused layer (all network "
                "layers are already used by the main connection)",
                "Use comm_alg='clos_only' (single plane), or a topology with at "
                "least two network layers",
            ),
        )
    proto = _proto_value(comm.UrmaProtocol.UB_CTP)
    connections = []
    addresses = [0] * MAX_R
    failures = []
    for peer in sorted(peers):
        connection = None
        for layer in layers:
            if proto not in surface.protocols(layer, peer):
                continue
            if not surface.reachable(layer, peer, proto):
                continue
            pair_tag = f"{unique_tag}-m{min(rank, peer)}-{max(rank, peer)}-L{layer}"
            try:
                connection = _register_connection(
                    domain.connect(
                        peers=[peer],
                        layer=layer,
                        transport=comm.Urma(
                            protocol=comm.UrmaProtocol.UB_CTP,
                            jetty_count=_URMA_MAX_BLOCKS,
                        ),
                        memories=memories,
                        tag=pair_tag,
                    )
                )
                break
            except comm.CommError as exc:
                leftover = getattr(exc, "cleanup_connection", None)
                if leftover is not None:
                    try:
                        leftover.disconnect()
                    except Exception:  # noqa: BLE001
                        pass
        if connection is None:
            failures.append(peer)
            continue
        connections.append(connection)
        addresses[peer] = int(connection.get_address())
    if failures:
        if allow_partial and connections:
            warnings.warn(
                f"mesh dual plane: some peers have no buildable layer "
                f"(excluded peers: {sorted(failures)} — their traffic always "
                f"takes the shared plane)",
                RuntimeWarning,
                stacklevel=2,
            )
            table = torch.tensor(addresses, dtype=torch.int64).npu()
            return connections, table
        for connection in connections:
            try:
                connection.disconnect()
            except Exception:  # noqa: BLE001
                pass
        raise comm.CommError(
            _moonep_error(
                f"the second network plane could not connect to ranks "
                f"{sorted(failures)} (no layer other than the main one can "
                "reach them)",
                "Use comm_alg='clos_only', or verify the second-plane links",
            ),
        )
    table = torch.tensor(addresses, dtype=torch.int64).npu()
    return connections, table


def _dualplane_requested(comm_alg):
    """返回端口策略是否启用 FullMesh 第二平面。"""
    return comm_alg == "auto"


# 各 rank 建连形态必须一致：pair 端只等到达槽 +0，双平面端分两槽收发；
# 不一致会互相等不到而挂死，构造尾统一协商折算。
_FORM_PAIR = 0
_FORM_SHARED = 1
_FORM_DUALPLANE = 2


def _local_transport_form(urma_connections, mesh_table):
    """将本地建连结果编码为传输形态 token。"""
    if urma_connections:
        return _FORM_DUALPLANE if mesh_table is not None else _FORM_SHARED
    return _FORM_PAIR


def _unified_transport_form(forms):
    """返回全组统一传输形态；无需折算时返回 None。"""
    forms = tuple(forms)
    if not forms:
        return None
    has_pair = _FORM_PAIR in forms
    has_shared = _FORM_SHARED in forms
    has_dual = _FORM_DUALPLANE in forms
    if has_pair:
        return None if not (has_shared or has_dual) else _FORM_PAIR
    if has_dual and has_shared:
        return _FORM_SHARED
    return None


def _disconnect_all_in(connections):
    """幂等断开连接并从活动连接注册表移除。"""
    for connection in connections:
        try:
            connection.disconnect()
        except Exception:  # noqa: BLE001
            pass
        _unregister_connection(connection)


def _negotiate_transport_form(
    domain,
    rank,
    peers,
    memories,
    unique_tag,
    group,
    urma_connections,
    urma_shared,
    connection_table,
    mesh_connections,
    mesh_table,
):
    """建连尾组内一致性协商：all-gather 本地形态，不一致则全组折算。"""
    try:
        import torch.distributed as dist
    except Exception:  # noqa: BLE001
        return (
            urma_connections,
            urma_shared,
            connection_table,
            mesh_connections,
            mesh_table,
        )
    if not (dist.is_available() and dist.is_initialized()):
        return (
            urma_connections,
            urma_shared,
            connection_table,
            mesh_connections,
            mesh_table,
        )
    rank_size = len(peers) + 1
    local = _local_transport_form(urma_connections, mesh_table)
    token = torch.tensor([local], dtype=torch.int64, device="npu")
    gathered = [
        torch.empty(1, dtype=torch.int64, device="npu") for _ in range(rank_size)
    ]
    if group is None:
        dist.all_gather(gathered, token)
    else:
        dist.all_gather(gathered, token, group=group)
    forms = [int(t.item()) for t in gathered]
    target = _unified_transport_form(forms)
    if target is None or target == local:
        return (
            urma_connections,
            urma_shared,
            connection_table,
            mesh_connections,
            mesh_table,
        )
    warnings.warn(
        f"inconsistent connection forms across the group (per-rank forms "
        f"{forms} — shared-plane setup failure / second-plane degradation "
        f"decided independently) — the whole group is uniformly folded into "
        f"form {target}",
        RuntimeWarning,
        stacklevel=2,
    )
    if target == _FORM_SHARED:
        _disconnect_all_in(mesh_connections or [])
        return urma_connections, urma_shared, connection_table, [], None
    _disconnect_all_in(list(urma_connections or []) + list(mesh_connections or []))
    mesh_connections, mesh_table = _connect_urma_mesh_table(
        domain, rank, peers, memories, unique_tag + "-uni", None
    )
    connection_table = _compact_connection_table(mesh_table, peers)
    return [], 0, connection_table, mesh_connections, mesh_table


def connect_moonep_comm(
    group_name,
    rank,
    rank_size,
    workspace,
    tag="moonep",
    comm_alg=None,
    group=None,
):
    """注册 workspace 并建 URMA 连接（数据面唯一传输族）。"""
    global _TAG_SEQ
    if comm_alg is not None and str(comm_alg) not in ("auto", "clos_only"):
        raise ValueError(
            _moonep_error(
                f"comm_alg supports only auto/clos_only, got {comm_alg!r}",
                "Pass comm_alg='auto' or comm_alg='clos_only'",
            ),
        )
    ws_addr = int(workspace.data_ptr())
    memories = [comm.MemoryDesc(ws_addr, int(workspace.numel()))]
    domain = comm.get_comm_by_name(group_name)
    peers = [peer for peer in range(rank_size) if peer != rank]
    urma_shared = 0
    mesh_connections = []
    mesh_table = None
    with _CONNECT_LOCK:
        unique_tag = f"{tag}-{_TAG_SEQ}"
        try:
            urma_connections, urma_shared, connection_table, _layer = (
                _connect_urma_shared(domain, rank, peers, memories, unique_tag)
            )
            if _layer is not None and _dualplane_requested(comm_alg):
                # 第二平面只连本机 peer；跨机流量仍走共享面。
                mesh_peers = _local_mesh_peers(domain, peers, _layer)
                if mesh_peers:
                    try:
                        mesh_connections, mesh_table = _connect_urma_mesh_table(
                            domain,
                            rank,
                            mesh_peers,
                            memories,
                            unique_tag,
                            _layer,
                            allow_partial=True,
                        )
                    except comm.CommError as exc:
                        warnings.warn(
                            f"dual-plane mesh second-plane setup failed "
                            f"({exc}) — degraded back to the shared single "
                            f"plane (the CLOS primary form is unaffected)",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                else:
                    warnings.warn(
                        "dual-plane mesh second plane has no local peers (no "
                        "peers in this rank's network group) — keeping the "
                        "shared single plane",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        except comm.CommError as exc:
            if comm_alg == "clos_only":
                raise comm.CommError(
                    _moonep_error(
                        "with comm_alg='clos_only' the main connection could not "
                        "be established, and the per-peer fallback is disabled "
                        "by this setting",
                        "Use comm_alg='auto' to allow the fallback, or fix the "
                        "main connection",
                    ),
                ) from exc
            # 共享建连失败（含端点一致性拒绝）时回退 per-pair mesh；
            # 失败原因随告警可见。
            warnings.warn(
                f"URMA shared connection setup failed ({exc}) -- falling back to "
                f"per-pair mesh connection setup (transport form adaptively "
                f"becomes FULLMESH_ONLY via the connection table)",
                RuntimeWarning,
                stacklevel=2,
            )
            urma_connections = []
            mesh_connections, mesh_table = _connect_urma_mesh_table(
                domain, rank, peers, memories, unique_tag, None
            )
            connection_table = _compact_connection_table(mesh_table, peers)
        _TAG_SEQ += 1
    # 各 rank 独立回退会让到达槽协议错配，
    # 建连末尾用 all_gather 统一折算形态。
    urma_connections, urma_shared, connection_table, mesh_connections, mesh_table = (
        _negotiate_transport_form(
            domain,
            rank,
            peers,
            memories,
            unique_tag,
            group,
            urma_connections,
            urma_shared,
            connection_table,
            mesh_connections,
            mesh_table,
        )
    )
    ctx_tensor = marshal_ctx(
        rank,
        rank_size,
        ws_addr,
        connection_table=(
            int(connection_table.data_ptr()) if connection_table is not None else 0
        ),
        urma_connection=urma_shared,
        comm_model=1,
        mesh_connection_table=(
            int(mesh_table.data_ptr()) if mesh_table is not None else 0
        ),
    )
    return (
        ctx_tensor,
        urma_connections,
        connection_table,
        mesh_connections,
        mesh_table,
    )
