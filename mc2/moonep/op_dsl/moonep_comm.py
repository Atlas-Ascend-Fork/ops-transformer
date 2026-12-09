# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""moonep_comm：MoonEP 跨 rank 数据面原语（URMA 批路径）。

本模块承接 moonep 全部跨 rank 数据面：设备侧原语、host 侧建连与对称屏障。

- Host 控制面（``connect_moonep_comm``）：本 rank 独立分配 workspace 张量
  并注册（``MemoryDesc``），全组以相同布局公式各自分配（对称布局约定——
  本 rank 私有注册内存，不受 HCCL_BUFFSIZE 约束、与 EB 通信域天然隔离）。
  传输为 URMA 单族：只建 URMA 连接。
- URMA 传输（``comm_alg``，Buffer 构造参数——端口策略唯一真源，
  ``"auto"``/``"clos_only"``）：共享单
  连接多 jetty 批形态（jetty_count 连接期固定，kernel
  block i 独占 get_jetty(i)，地址进 ctx.urmaConnection）。全覆盖层逐层
  try-connect，CommError（端点一致性类）回退下一层；无全覆盖层或全层
  失败时按层分组兜底（组内仍多 jetty，组连接地址表进 connectionTable）；
  共享建连失败时自动回退 per-pair mesh 建连（调用方无感，实际形态经
  ``MoonepContext.effective_comm_model`` 对算子可见；``comm_alg=
  "clos_only"`` 不回退、直接报错）。``"auto"`` 在共享建连成功后加建
  per-pair mesh 第二平面（FullMesh+Clos 双端口，双平面形态）。
- 到达信号（sentinel write）：每 (peer, 轮) 的末笔额外一笔 4B epoch 写
  对端的 per-sender 到达槽（fence + 经 MTE3 数据通道写）——"哨兵到达
  ⇒ 同通道此前数据全部落地"。接收侧 ``spin_u32_ge``（scalar load_bypass
  轮询，判据族与 epoch 取号原语见 moonep_epoch）等本端到达槽 ≥ epoch。
  URMA 形态的到达信号为批末 FINAL WQE
  （Strong+compOrder+fence+CQE——同 SQ 引擎内保序），哨兵语义同构。
- 对称同步屏障（moonep_context，URMA 形态）：flag 经 URMA Write WQE
  直推 + 自旋收齐（共享/PAIR 两形态屏障 kernel 见 moonep_context）。

布局约定（workspace 相对偏移；公式唯一真源 moonep_layout）：
    到达槽（per sender rank）：offset(r) = r * NOTIFY_STRIDE
    值 = 本轮 epoch（u32）；epoch 跨算子单调（moonep_epoch 维护）。
"""

from __future__ import annotations

import atexit
import ctypes
import threading
import warnings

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
from moonep_epoch import _gm_view, tensor_address
from moonep_layout import (
    HEAP_BASE,
    MAX_R,
    PACK_TABLE_MAIN_OFF,
    PACK_TABLE_MAX_RANKS,
    pack_table_mesh_off,
)
# ---------------------------------------------------------------------------
# 到达槽布局（workspace 相对偏移；区域 [0, MAX_R*NOTIFY_STRIDE) ⊂ [0, HEAP_BASE)）
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 设备上下文 datastruct（host 构造字节、kernel 侧 StructRef 读取）
# ---------------------------------------------------------------------------
@datastruct(c_name="MoonepCommCtx")
class MoonepCommCtx:
    """设备侧通信上下文（rank/连接地址/本端 workspace 基址）。

    Host 持有连接与 workspace 的生命周期；kernel 侧仅持借用视图
    （DeviceCommContext 契约）。
    """

    rankId: dtypes.uint64
    rankSize: dtypes.uint64
    connectionTable: dtypes.uint64  # URMA 逐 peer 连接地址表
    localWsAddr: dtypes.uint64  # 本端 workspace 基址（到达槽/flags 轮询寻址）
    # URMA 共享单连接地址（多 jetty 批路径）。0 = 逐 peer 表路径或分组
    # 兜底（connectionTable 承载）；非 0 = 单连接承载全部 peers——kernel
    # 侧据此分流（urma_ctx_open/urma_pack_peers 仅在非 0 形态下使用）。
    urmaConnection: dtypes.uint64
    # 通信模型（1 = URMA 网络语义批路径；URMA-only 数据面下 0 未使用）。
    # 末位追加——前序字段偏移不变；kernel 侧当前不经此分流（传输形态为
    # 编译期 spec 键），字段随 ctx 携带供设备侧自描述。
    commModel: dtypes.uint64
    # mesh per-pair 连接表地址（FULLMESH_ONLY / 双平面第二平面）。0 = 未启用；
    # 非 0 = 指向 (MAX_R,) int64 GM 表（原始 rank 索引，每 peer 一条单
    # peer 连接地址），urma_pack_mesh_peers / urma_mesh_open_addr 以此解析。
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
    """构造设备上下文字节 → uint8 NPU 张量（kernel 的 StructRef 实参）。"""
    value = MoonepCommCtx(
        rankId=rank_id,
        rankSize=rank_size,
        connectionTable=int(connection_table),
        localWsAddr=ws_addr,
        urmaConnection=int(urma_connection),
        commModel=int(comm_model),
        meshConnectionTable=int(mesh_connection_table),
    )
    # __cannbotdsl_datastruct_schema__ 由 @datastruct 装饰器自动生成
    # （cannbotdsl.types.datastruct._DatastructMeta），框架虽未暴露
    # 公共序列化接口，但该属性是框架定义的稳定契约（样例代码同用法）
    packed = _marshal_datastruct(value, MoonepCommCtx.__cannbotdsl_datastruct_schema__)
    payload = ctypes.string_at(ctypes.addressof(packed), ctypes.sizeof(packed))
    if len(payload) != CTX_BYTES:
        raise RuntimeError(
            f"MoonepCtx serialized payload is {len(payload)}B but the u8 view "
            f"length is {CTX_BYTES}B — field additions/removals must keep "
            f"CTX_BYTES and the offset constants in sync"
        )
    return torch.tensor(list(payload), dtype=torch.uint8).npu()


_BYTE_WEIGHTS = tuple(256**index for index in range(8))
SQE_U64_WORDS = 8
SQE_U64_WORDS_MAX = 12  # WQE UB staging slot width (read/write 8 words; compatible with notify 96B limit)
SQE_BB = 1
SQE_RB_DEPTH = 4
DOORBELL_EVERY = 8
URMA_FLAG_INNER = 0x05  # non-final within batch: Relax+compOrder, no CQE
URMA_FLAG_FINAL = 0x2E  # 批末：Strong+compOrder+fence+CQE（批覆盖收尾笔）
URMA_FLAG_SOLO = 0x2D  # 独立单笔：Relax+compOrder+fence+CQE
_URMA_BATCH_MARGIN = 64  # SQ 空闲余量阈值（WQEBB）——低于即提前封批回收
# 共享 URMA 连接的 jetty 数上限（block i 独占 jetty i，i 须 < 本值）。
# 取值 = 全算子单连接 block 上限的 max：plan token_blocks / prefetch
# push blocks / reduce 归并 blocks 三处的 resident_blocks 上限——
# moonep_plan._MAX_PLAN_BLOCKS / prefetch_weight._MAX_PUSH_BLOCKS /
# reduce_grad._HEADER_BARRIER_CAP 均为 64（resident_blocks 返回
# min(核数, cap) ≤ 64）。算子模块反向依赖本模块（不可 import 取值），
# 故此处按同源定值；算子 launch 侧以 check_urma_block_limit 断言不越界。
_URMA_MAX_BLOCKS = 64
# pack 表每 peer 的 SQE 不变字数：word1（tpId|sgeNum|tokenId）、eid_l、
# eid_h、token_value、rmt_base。
_URMA_PACK_WORDS = 5
# URMA 单笔写（一笔 WQE / 单 SGE）搬运字节上限：UB 传输协议常量（读方向
# 同值）。组行宽超限时按本值行内切片规避（urma_fill_write_row）；引擎侧
# 无超限报错路径，超限发射行为未定义。
URMA_MAX_WRITE_BYTES = 1 << 28
# 组行宽行内切片数的编译期展开上限（防御位）：超限行需切片数超过本值时
# 构造期报错（合法形状远在其下）。
URMA_MAX_ROW_SLICES = 64
# mesh 平面到达 flag 在 per-sender 到达槽（NOTIFY_STRIDE=64B）内的字节
# 偏移：+0 为主平面 flag、+4 为 mesh 平面 flag。两平面各自的 FINAL 盖帽
# 只覆盖本平面 SQ 的前序 Relax WQE；双槽分别证明两平面 payload 落地
# （双平面消费侧等两槽：prefetch_weight_urma push 收尾 /
# reduce_grad_urma mesh 段到达）。
URMA_MESH_FLAG_OFF = 4


def make_wqe_rb():
    """URMA WQE staging ring（fill/submit 解耦——fill 纯 UB 写，submit 单 burst）。

    槽宽 ``SQE_U64_WORDS_MAX``（读写 WQE 仅用前 8 word，兼容 notify 96B）。
    """
    return RingBuffer(
        MemLoc.UB, dtypes.uint64, make_layout((SQE_U64_WORDS_MAX,)), depth=SQE_RB_DEPTH
    )


# jq 五元组（urma_ctx_open / urma_mesh_open_addr 返回的队列句柄）槽位：
#   (sq_base, sq_depth, bb_bytes, head_t, jetty)——head_t 为 SQ head 的 GM
#   写回槽张量（kernel 尾 head 写回经 jq[_JQ_HEAD_T].ptr(0) bypass 落
#   地），jetty 为连接 jetty 对象（doorbell flush 取其地址）。
_JQ_SQ_BASE = 0
_JQ_SQ_DEPTH = 1
_JQ_BB_BYTES = 2
_JQ_HEAD_T = 3
_JQ_JETTY = 4


# ---------------------------------------------------------------------------
# 设备原语（@jit；循环携带状态由调用方以变量传递）
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# URMA 批量 WQE 编码器（fill 纯 UB 写 / submit 单 burst 入 SQ；批协议游标件）
#
# jq 五元组（urma_ctx_open 产物）：(sq_base, sq_depth, wqe_bb_bytes,
# head_tensor, jetty)——sq_base/sq_depth/bb_bytes 为 u64 运行期值，
# head_tensor 为 sq_head_ptr 的 GM 张量，jetty 供 flush/drain 寻址。
# pack_table 契约：u64 UB 表（make_urma_pack_table 的 (MAX_R, 5) 形态），
# 二维点读 ``pack_table[peer_rank, k]``（k=0..4 依次 word1/eid_l/eid_h/
# token_value/rmt_base）——与 urma_pack_peers 的写入坐标同款。head 为本笔
# WQE 的 SQ 槽位序号（owner 位随其圈相位）；head GM 的跨 kernel 持久化由
# 消费方经 jq 的 head_tensor 显式写回。
# ---------------------------------------------------------------------------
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
    """Fill one single-SGE Write WQE into UB; no GM write, no cursor update.

    Word layout: w0 = flag<<16 | tokenEn<<28 | rmtJettyType(01)<<29 |
    owner<<31 | opcode(3)<<40 (sqeBbIdx set to 0); w1-w4 from pack_table;
    w5 = rmt_base + remote_off (peer registered-region offset semantics);
    w6 = SGE.len; w7 = SGE.va = local source absolute address. Returns head + SQE_BB
    (single SGE = 1 BB); submission must use this slot's index (this function's head
    input, not the return value) to call ``urma_submit``.
    """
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
    """Fill one single-SGE Read WQE into UB; no GM write, no cursor update.

    Same word layout as ``urma_fill_write``, opcode 6, mirrored direction: w5 is the
    remote source (when ``absolute`` is true, the absolute address, otherwise
    pack_table's rmt_base + offset); w6 = SGE.len; w7 = SGE.va = local destination
    absolute address (must land in the local registered segment).
    ``flag`` takes INNER/FINAL for non-final/batch-final forms, SOLO for the
    standalone single-write form.
    Returns head + SQE_BB.
    """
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
    """Copy one staged WQE from UB into its SQ slot (single burst copy).

    Slot = sq_base + (head % sq_depth) * bb_bytes; the copy takes the first
    ``SQE_U64_WORDS`` words of the staging slot (the read/write path of a 12-word
    slot only uses the first 8). Overwriting an old row in the SQ slot is simply
    discarded -- store side has no allocation policy (UB->GM only supports
    0/1/2/4, NOTALLOC_CI=6 is load-side only). A single WQE 64B <= BB granularity,
    naturally never crosses the ring tail.
    """
    sq_base, sq_depth, bb_bytes, _head_t, _jetty = jq
    slot = sq_base + (head % sq_depth) * bb_bytes
    cbd.mem_copy(
        _gm_view(slot, SQE_U64_WORDS, dtypes.uint64),
        tile_slice(wqe_ub, (SQE_U64_WORDS,), (0,)),
        options=cbd.copy_options(l2_cache_ctl=4),
    )


@jit
def urma_cover_nop(jq, wqe_ub, head):
    """Append and submit a one-BB NOP WQE carrying the FINAL flag set.

    A batch with no natural closing write is capped with a NOP: its
    Strong+fence+CQE header lets one completion cover all preceding Relax WQEs in
    the batch. Returns head + SQE_BB.
    """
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
    """Reclaim one covered batch: poll its single CQE, then jump sq_tail to the batch end.

    The batch-final FINAL WQE is the only CQE producer in the batch (Strong does
    not overtake preceding Relax + compOrder preserves CQE order) -- once that CQE
    is caught up to, the SQ reclaim cursor is set directly to covered_head (the
    batch-final head), not stepped in per-SQE.
    """
    _sq_base, _sq_depth, _bb_bytes, _head_t, jetty = jq
    cq_tail, _sq_tail = urma_drain(jetty, 1, cq_tail, sq_tail)
    sq_tail_tensor = make_tensor(jetty.get_sq_tail_ptr(), make_layout((1,)))
    cbd.scalar.vec_store_bypass(sq_tail_tensor.ptr(0), dtypes.uint32(covered_head))
    return cq_tail, covered_head


@jit
def urma_ensure_space(jq, wqe_rb, head, cq_tail, sq_tail):
    """Close and reclaim the open batch when free SQ space runs low.

    When in-flight WQEBB (head - sq_tail) makes free slots fall below
    ``_URMA_BATCH_MARGIN``, close the batch early: NOP cap + flush + batch-form
    drain. Returns (head, cq_tail, sq_tail).
    """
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
    """Fill and submit one row, slicing in-row under the single-write cap.

    When a group row width ``nbytes`` exceeds the single-write cap ``limit``, slice
    in-row by ``limit`` (slice count unrolled as a compile-time constant): slice i
    has rmtAddr = remote_off + i*limit (peer registered-region offset domain),
    SGE.va = src_addr + i*limit (local absolute-address domain), tail slice length
    ``nbytes - (N-1)*limit``. Each slice goes through the batch-protocol sequence of
    fill + submit + DOORBELL_EVERY-threshold doorbell + ensure_space (slice count
    counted into batched). All INNER -- the batch-final FINAL cap's Strong semantics
    naturally cover all preceding Relax WQEs, with no slot/completion requirements.
    When ``nbytes`` does not exceed ``limit``, it unrolls to a single write, and the
    WQE stream is byte-for-byte identical to the per-slice fill+submit+doorbell+
    ensure_space sequence. Returns (head, cq_tail, sq_tail, batched).
    """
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
    """回收 ``count`` 笔完成项并更新队列游标。"""
    cq_base = dtypes.uint64(jetty.get_cq_base_addr())
    cq_depth = dtypes.uint64(jetty.get_cq_depth())
    cqe_bytes = dtypes.uint64(jetty.get_cqe_size())
    cq_tail_tensor = make_tensor(jetty.get_cq_tail_ptr(), make_layout((1,)))
    sq_tail_tensor = make_tensor(jetty.get_sq_tail_ptr(), make_layout((1,)))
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
    """(MAX_R, 5) u64 UB 表：每 peer 的 Write SQE 不变字（热路径查表）。

    索引键 = 原始 rank；5 word 依次为 word1（tpId|sgeNum=1|tokenId）、
    eid_l、eid_h、token_value、rmt_base。WQE 编码器按
    ``pack_table[peer_rank, w]`` 点读（完整整数坐标，w 在 [0, 5)）——
    peer 紧凑序在表内消化，消费方免换算。
    """
    return Buffer(MemLoc.UB, dtypes.uint64, make_layout((MAX_R, _URMA_PACK_WORDS)))


@jit
def load_urma_pack_table_ub(pack_table, ws_addr, rank_size, mesh):
    """构造期打包表 GM→UB 一次装载（MTE2——主/mesh 平面同式）。

    ``ws_addr`` 为显式 workspace 基址（u8 ctx 视图配套）；
    ``mesh`` 为 Constexpr 位（0 主平面 / 1 mesh 平面——偏移随平面）；
    ``(rank_size, 5)`` 静态 tile（编译期界）。装载后经 MTE2 完成屏障
    （``vec_sync_pipe(PIPE.MTE2)`` 或同分支内更后的统一收口）再由 WQE
    编码器按 ``pack_table[peer, w]`` UB 读消费（值与逐 peer 指针追逐
    形态逐位同源——连接不变字）。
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
    )


@jit
def urma_pack_peers(ctx, pack_table, rank_size: Constexpr[int]):
    """全 peer SQE 不变字一次进 UB（kernel 序；热路径免逐字段 getter）。

    共享单连接形态（ctx.urmaConnection 非 0）：peer 紧凑序 = 全组升序
    去自身，表按原始 rank 索引。
    """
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
    """mesh 平面全 peer SQE 不变字一次进 UB（kernel 序；双平面第二表）。

    每 peer 的 mesh per-pair 连接（ctx.meshConnectionTable 原始 rank 行——
    单 peer 连接，get_peer(0) 即该 peer）解析 5 word，写入第二张
    (MAX_R, 5) 表：形态/索引键与 urma_pack_peers 的主平面表同款（原始
    rank 索引），WQE 编码器按表实参对两平面复用。表行按原始 rank；
    连接地址为 0 的行写零（本机化后跨机行常态为 0——发射/回收侧判
    零行走共享平面；本 rank 行与未用位同零）。
    """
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
    """共享单连接解析：本 block 独占 jetty + 队列游标。

    block i ↔ jetty i（建连期 jetty_count=_URMA_MAX_BLOCKS；block 数
    不越界由算子 launch 侧 check_urma_block_limit 断言）——「每 SQ 单
    提交者」由 block↔jetty 一一对应保证。一次 open 全 kernel 复用
    （head 跨 peer/slot 累积），替代逐 peer urma_open。
    返回 ``(jq, head, cq_tail, sq_tail)``；jq = (sq_base, sq_depth,
    bb_bytes, head_t, jetty) 五元组——WQE 编码器（fill/submit/drain
    族）以此为契约。
    """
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


# ---------------------------------------------------------------------------
# u8 上下文视图族（ctx 以 uint8 张量传入 kernel 的形态）：
# StructRef 形态的 launch 携带 struct 类型操作数，而 c-exchange 快路径
# 仅覆盖全 tensor/int/float 操作数的 launch——struct 操作数使每次调用
# 走 invoke_provider_call 慢路径。prefetch URMA 族改传 marshal_ctx 产出
# 的同一张量，kernel 侧按字段偏移标量读（load_bypass），数值与
# StructRef 字段访问同源同值。字段布局 = MoonepCommCtx 声明序 8×u64；
# 偏移常量与 marshal_ctx/CTX_BYTES 三处联动。
# ---------------------------------------------------------------------------
CTX_BYTES = 56  # u8 上下文视图长度（MoonepCommCtx 7×u64）
_CTX_RANK_ID = 0  # rankId 字节偏移
_CTX_CONN_TABLE = 16  # connectionTable 字节偏移（URMA 逐 peer 连接地址表）
_CTX_LOCAL_WS = 24  # localWsAddr 字节偏移
_CTX_URMA_CONN = 32  # urmaConnection 字节偏移
_CTX_MESH_TABLE = 48  # meshConnectionTable 字节偏移


@jit
def ctx_field_u64(ctx, byte_off):
    """u8 上下文视图按字节偏移读 u64 字段（load_bypass——DCache 旁路）。

    ctx 字节在建连期一次写入、kernel 生命周期内不变，跨 kernel 的
    DCache 残留行恒有效（值稳定），bypass 读同值。
    """
    view = _gm_view(tensor_address(ctx) + dtypes.uint64(byte_off), 1, dtypes.uint64)
    return dtypes.uint64(cbd.scalar.load_bypass(view.ptr(0)))


@jit
def ctx_load_view(ctx):
    """u8 上下文视图四字段一次提取（prefetch 推送 kernel 序首调用）。

    返回 (my_rank_u64, ws_addr, urma_conn, mesh_table)——调用方按需
    取用；四次标量 GM 读每 block 一次，量级 µs 级以下。
    """
    my_rank = ctx_field_u64(ctx, _CTX_RANK_ID)
    ws_addr = ctx_field_u64(ctx, _CTX_LOCAL_WS)
    urma_conn = ctx_field_u64(ctx, _CTX_URMA_CONN)
    mesh_table = ctx_field_u64(ctx, _CTX_MESH_TABLE)
    return my_rank, ws_addr, urma_conn, mesh_table


@jit
def urma_ctx_open_addr(urma_conn):
    """urma_ctx_open 的显式连接地址形态（u8 ctx 视图配套）。"""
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
    """urma_pack_peers 的显式值形态（u8 ctx 视图配套）。"""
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
    """urma_pack_mesh_peers 的显式表地址形态（u8 ctx 视图配套）。"""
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
    """mesh 平面 per-pair 连接解析：本 block 独占该连接的 jetty。

    双平面第二平面 / FULLMESH_ONLY 主平面（``mesh_table`` 原始 rank 行——
    每 peer 一条单 peer 连接，jetty_count 与共享平面同值）：block i ↔
    该连接的 get_jetty(i)，与共享平面 urma_ctx_open 同款一一对应——
    每 SQ 单提交者按平面各自保持。与共享平面的差异：连接逐 peer 解析
    （原始 rank 索引），open 每 (block, peer) 执行一次，head 在该 peer
    的行/组循环内累积、由调用方在该 peer 生命周期尾写回。
    返回 ``(jq, head, cq_tail, sq_tail)``——jq 五元组契约同 urma_ctx_open。
    """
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
    """urma_mesh_open_addr 的 ctx 形态薄转发（StructRef 字段取表基址）。

    寻址源 = ctx.meshConnectionTable（原始 rank 行表）；契约与返回值
    同 urma_mesh_open_addr。plan kernel（StructRef ctx 约定）经本入口
    解析 per-pair 连接。
    """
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
    """per-pair 连接族状态装载（kernel 序一次，行 = 原始 rank）。

    逐 peer 经 ``urma_mesh_open_addr`` 解析本 block 独占 jetty，把队列
    不变量（SQ/CQ 寻址与门铃）与三游标初值写入 UB 表——后续发射/回收
    原语全程查表，不再触连接对象。本 rank 行不写（发射侧按贡献 peer
    寻址，恒非本 rank）。连接地址为 0 的行（本机化后跨机行常态）写全
    零——sq_depth 槽（列 1）零值即发射/回收侧的无连接判定键。
    """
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
    """per-pair head 游标写回（kernel 尾）。

    逐有连接的 peer 重开本 block jetty（游标读回值弃用——仅取 head
    指针张量），把 UB 累积的 head 写回 GM head 槽（软件游标，引擎不
    读，下次 kernel 开头 ``urma_pair_pack_state_addr`` 读回）。cq/sq
    tail 由各次 ``urma_pair_drain_one`` 内部直接写 GM，不经此函数。
    无连接行（ub_pair_q 列 1 sq_depth 零值——本机化后跨机行常态）
    跳过：零地址连接不解引用，且零行 head 恒零无状态可写回。
    """
    for p in range_constexpr(MAX_R):
        if p < rank_size and dtypes.int64(p) != my_rank:
            if dtypes.uint64(ub_pair_q[p, 1]) != dtypes.uint64(0):
                jq_m, _head_wb, _cq_wb, _sq_wb = urma_mesh_open_addr(
                    mesh_table, dtypes.int64(p)
                )
                cbd.scalar.vec_store_bypass(
                    jq_m[_JQ_HEAD_T].ptr(0), dtypes.uint64(ub_pair_head[p])
                )


# ---------------------------------------------------------------------------
# 构造期 SQE 不变字打包表（push kernel 头 MTE2 装载的数据源）。
# 值为连接不变字（urma_pack_peers / urma_pack_mesh_peers 同式 word1..5）；
# 构造期一次写进 plan 区尾部余量，跨调用恒定——push kernel 以整表
# mem_copy 替代逐 peer 连接对象指针追逐（~140 GM 读/块的固定开销）。
# ---------------------------------------------------------------------------
_PACK_ROW_BYTES = _URMA_PACK_WORDS * 8


@jit
def _pack_peer_words(peer):
    """单 peer SQE 不变字 5 元组（urma_pack_peers 的 word 公式同式）。"""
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
    """单行 5 word bypass 直写 GM（构造期打包表；可见性由调用方发射后
    流同步收敛）。"""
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
    """构造期 SQE 不变字打包：主/mesh 平面 (rank_size, 5) u64 表各一次
    写进 plan 区尾部余量。

    块分管行（块 p 打包原始 rank p 行——行单写者，无原子）。主平面行
    仅在 ctx.urmaConnection 非 0（共享建连形态）时按共享连接紧凑序解析
    peer，否则整行写零；mesh 平面行按 ctx.meshConnectionTable 原始
    rank 行解析 per-pair 连接（urma_mesh_open_addr 同式），无连接行写零
    （零行为载荷：push kernel 的 mesh 连接判定读表项 0 值）。值为
    连接不变字——构造期一次读取，跨调用恒定。
    """

    def __init__(self, rank_size):
        self._r = int(rank_size)

    def __call__(self, ctx: StructRef[MoonepCommCtx]):
        rank_size = self._r
        blk = dtypes.int64(get_block_idx())
        my_rank = dtypes.uint64(ctx.rankId)
        ws_base = dtypes.uint64(ctx.localWsAddr)
        row_bytes = dtypes.uint64(_PACK_ROW_BYTES)
        if blk < dtypes.int64(rank_size):
            # —— 主平面表（共享连接形态；无共享连接整行零）
            shared = dtypes.uint64(ctx.urmaConnection)
            main_row = (
                ws_base
                + dtypes.uint64(HEAP_BASE + PACK_TABLE_MAIN_OFF)
                + dtypes.uint64(blk) * row_bytes
            )
            if shared != dtypes.uint64(0):
                if dtypes.uint64(blk) == my_rank:
                    # 本 rank 行无 peer（共享连接紧凑 peer 表共 R-1 项）；
                    # 行值无人消费（WQE 编码/预算判定只按 peer 行读）——
                    # 写零保持表全行有定义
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
            # —— mesh 平面表（per-pair 连接）：形态未建 mesh 表
            # （ctx.meshConnectionTable == 0——非双平面/PAIR 形态）时整段
            # 跳过——表区域无人读（push kernel 仅双平面/pair 分支装载
            # mesh 表，且装载形态前提即该 ctx 字段非 0）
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
                    # 本 rank 行无 mesh 连接（urma_pack_mesh_peers 同款
                    # p != my_rank 跳过语义）——写零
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
    @host
    def _pack_table_host(ctx: StructRef[MoonepCommCtx]):
        _MoonepUrmaPackTableKernel(rank_size)[rank_size](ctx)

    return _pack_table_host


def get_urma_pack_table_program(rank_size):
    """(rank_size) 键控的打包表 program 缓存（host-only 可预编译）。"""
    key = int(rank_size)
    if key < 2 or key > PACK_TABLE_MAX_RANKS:
        raise ValueError(
            f"pack table kernel supports only 2 <= rank_size <= "
            f"{PACK_TABLE_MAX_RANKS} (got {key}) — out-of-range forms should "
            f"fall back to in-kernel per-peer packing"
        )
    with _PACK_LOCK:
        prog = _PACK_PROGRAMS.get(key)
        if prog is None:
            prog = cbd.compile(_make_pack_table_host(key), StructRef[MoonepCommCtx])
            _PACK_PROGRAMS[key] = prog
        return prog


def launch_urma_pack_tables(ctx_tensor, rank_size):
    """构造期 SQE 不变字打包表一次写入 + 发射后流同步。

    URMA 族形态共用一程序（kernel 内按 ctx 连接存在性分流主/mesh
    表）。调用方（Buffer 构造）守卫 rank_size ∈ [2, PACK_TABLE_MAX_RANKS]
    与 URMA 族形态；发射后 current_stream 同步保证表先于任何算子调用
    全局可见。
    """
    get_urma_pack_table_program(rank_size)(ctx_tensor)
    torch.npu.current_stream().synchronize()


# ---------------------------------------------------------------------------
# per-pair 连接族原语（FULLMESH_ONLY 主平面）。与共享平面原语（urma_read_
# fill/urma_submit/urma_flush/urma_drain_*）的契约逐字对应，差异仅在
# 寻址源：连接族状态不随 jetty 对象跨函数域携带（每 SQ 一连接、对象
# 无法入 UB 表），改由调用方在 kernel 序一次装载进 UB 表：
#   ub_pair_q   (rank_size, 10) u64 —— 连接不变量（行 = 原始 rank）：
#       0 sq_base / 1 sq_depth / 2 wqe_bb_bytes / 3 sq_doorbell /
#       4 cq_base / 5 cq_depth / 6 cqe_bytes / 7 cq_doorbell /
#       8 cq_tail_ptr address / 9 sq_tail_ptr address
#   ub_pair_head / ub_pair_cq_tail / ub_pair_sq_tail  (rank_size,) u64
#       -- runtime cursors (head written back to GM at kernel tail; the two tails
#       written to GM each time by the drain primitive -- same persistence form
#       as the shared form's urma_drain).
# The submit-side "single submitter per SQ" is maintained by the one-to-one
# mapping of block i <-> each connection's get_jetty(i) (urma_pair_pack_state_addr
# takes get_block_idx() when resolving).
# ---------------------------------------------------------------------------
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
    """在 per-pair SQ 填充一笔单 SGE Read WQE；不写 GM、不推进游标。

    与 ``urma_read_fill`` 逐 word 同编码，差异仅 sq_depth 直传入参
    （共享形态从 jq 元组取）——owner 位随本笔 SQ 槽位圈相位翻转。
    返回 head + SQE_BB；提交须以本笔槽位序号（head 入参）调
    ``urma_pair_submit``。
    """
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
    """把暂存 WQE 拷入其 per-pair SQ 槽（单笔突发拷贝）。

    槽位 = sq_base + (head % sq_depth) * bb_bytes（查 UB 状态表）；与
    ``urma_submit`` 同款 l2_cache_ctl 发布选项。WQE 发布须经随后的
    全管栅栏 + 门铃（urma_pair_doorbell）方对引擎可见。
    """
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
    """经该连接的发送 doorbell 发布一笔 per-pair SQ head。"""
    doorbell = _gm_view(dtypes.uint64(ub_pair_q[peer_rank, 3]), 1, dtypes.uint32)
    cbd.scalar.vec_store_bypass(doorbell.ptr(0), dtypes.uint32(head))


@jit
def urma_pair_drain_one(ub_pair_q, peer_rank, cq_tail, sq_tail):
    """回收一笔 per-pair 完成项；两 tail 各推进一笔 WQE。

    与 ``urma_drain``（count=1）同判据：CQE 头相位位翻转即到达、状态
    位非零即继续轮询。回收游标按「每 FINAL WQE 一 CQE」的产消平衡步
    进（head 与 sq_tail 同步 +SQE_BB——与共享形态 NOP 盖帽后的
    urma_drain_cover 跳盖口径等价）。两 tail 写回各连接的 GM 游标槽并
    敲 CQ 门铃（跨 kernel 持久化——下次 urma_mesh_open_addr 读回）。
    """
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
    """per-pair SQ 追加一笔 NOP 盖帽 WQE（FINAL 头单 CQE 覆盖批内前序
    Relax WQE）。返回 head + SQE_BB。"""
    sq_depth = dtypes.uint64(ub_pair_q[peer_rank, 1])
    owner = dtypes.uint64(1) - ((head // sq_depth) & dtypes.uint64(1))
    wqe_ub[0] = dtypes.uint64(
        (URMA_FLAG_FINAL << 16) | (0x11 << 40)
    ) + owner * dtypes.uint64(1 << 31)
    for word in range_constexpr(1, SQE_U64_WORDS):
        wqe_ub[word] = dtypes.uint64(0)
    urma_pair_submit(ub_pair_q, peer_rank, wqe_ub, head)
    return head + dtypes.uint64(SQE_BB)


# ---------------------------------------------------------------------------
# Host 控制面：建连（layer 选择 + 校验 + 上下文字节）
# ---------------------------------------------------------------------------
_CONNECT_LOCK = threading.Lock()
_TAG_SEQ = 0  # 同通信域内连接 tag 唯一化（对称进程序列 ⇒ 全 rank 同步推进）

# 活连接注册表：解释器退出前干净断连（逆序）——防通信原生对象在
# 任意 GC 次序下被回收引发的退出期 SIGSEGV；脏退出还会使同卡下一个
# 进程建连挂起（域残留）。atexit 断连同时消两个问题；close() 已断连
# 的重复调用幂等（try 吞），断连条目经 _unregister_connection 移除。
_LIVE_CONNECTIONS = []
_REG_LOCK = threading.Lock()


def _register_connection(conn):
    with _REG_LOCK:
        _LIVE_CONNECTIONS.append(conn)
    return conn


def _unregister_connection(conn):
    with _REG_LOCK:
        try:
            _LIVE_CONNECTIONS.remove(conn)
        except ValueError:
            pass


@atexit.register
def _disconnect_all():
    with _REG_LOCK:
        conns = list(reversed(_LIVE_CONNECTIONS))
        _LIVE_CONNECTIONS.clear()
    for conn in conns:
        try:
            conn.disconnect()
        except Exception:  # noqa: BLE001
            pass


class _TopoNative:
    """x86 面 adapter：native handle 上的 layer 级协议表 + 逐对
    check_reachable（x86 whl 的 Python 层移除旧方法且 get_peer_protocols
    委托的 native 符号缺失——native handle 持完整旧方法面，混装可用）。

    ``handle`` 为 native handle（``domain._native``）；``domain`` 提供
    ``get_rank_id``。
    """

    def __init__(self, domain, handle):
        self._domain = domain
        self._handle = handle

    def protocols(self, layer, peer):
        return [_proto_value(x) for x in self._handle.get_protocols(layer)]

    def reachable(self, layer, peer, proto):
        my_rank = self._domain.get_rank_id()
        return bool(self._handle.check_reachable(my_rank, peer, layer, proto))


class _TopoPeerProto:
    """逐 peer 协议查询适配器。"""

    def __init__(self, handle):
        self._handle = handle

    def protocols(self, layer, peer):
        return [_proto_value(x) for x in self._handle.get_peer_protocols(layer, peer)]

    def reachable(self, layer, peer, proto):
        return proto in self.protocols(layer, peer)


def _topo_surface(domain):
    """按已安装 runtime 返回统一拓扑查询适配器。"""
    native = getattr(domain, "_native", None)
    if native is not None and hasattr(native, "get_protocols"):
        return _TopoNative(domain, native)
    if hasattr(domain, "get_peer_protocols"):
        return _TopoPeerProto(domain)
    raise comm.CommError(
        "communication domain has no available topology query surface "
        "(get_protocols/get_peer_protocols): both native and Python handle "
        "are missing",
    )


def _proto_value(x):
    """协议对象 → native 数值（x86 native 面可返回裸 int）。"""
    if hasattr(x, "name"):
        return int(getattr(comm._native(), x.name))
    return x


def _full_coverage_layers(domain, peers, proto_enum):
    """全部 peer 均可达目标协议的全部 layer（层序升序，空列表 = 无全覆盖层）。

    kernel 侧紧凑序换算假设单条连接承载全部 peers（peer 索引 = 全组
    升序去掉本 rank 后的位置），因此建连应优先选「单层全覆盖」。16 卡
    UB 拓扑中 layer 0 仅覆盖同 8 卡组、layer 1 覆盖全部 peers——旧
    「逐 peer 取首个含协议层」贪心会拆成 layer 0/1 两组并被误判为
    「分层多组」；本函数选出全部全覆盖层。≤8 卡首层即 layer 0。
    """
    surface = _topo_surface(domain)
    layers = domain.get_layers()
    if not layers:
        raise ValueError("communication domain has no available network layer")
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
    """全部 peer 均 UB_CTP 可达的全部 layer（升序；共享建连的候选层集）。

    URMA 共享单连接的层选择：单层全覆盖时一条连接承载全部 peers，
    kernel 侧 peer 紧凑序 = 全组升序去自身。
    """
    return _full_coverage_layers(domain, peers, comm.UrmaProtocol.UB_CTP)


def _group_peers_by_layer(domain, peers, proto_enum):
    """逐 peer 分组：{layer: [peers]}——任意拓扑建链的数据源。

    对每个 peer，在层序中找首个含目标协议且 (my_rank, p) 可达的层。
    同层全互联（4/8 卡）自然聚成单组；跨层级/supernode/异构组网按
    peer 落入不同层组——每组建一条连接（connect 的 peers 序保持升序，
    peer 索引 = 组内位置）。不可达 peer 记 None（调用方决定处理）。
    """
    surface = _topo_surface(domain)
    layers = domain.get_layers()
    if not layers:
        raise ValueError("communication domain has no available network layer")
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
    """校验算子启动 block 数不超过共享 URMA 连接的 jetty 数。

    共享连接建连期固定 jetty_count=_URMA_MAX_BLOCKS，kernel 内 block i
    独占 get_jetty(i)——block 数越界即取到未分配 jetty。URMA 形态
    （comm_model="CLOS_ONLY"）下的算子 launch 处调用：plan 的 token_blocks、
    prefetch 的 push blocks、reduce 的归并 blocks（环境变量或显式
    block_limit 覆盖核数上界的形态）。返回校验后的 block 数。
    """
    blocks = int(blocks)
    if blocks > _URMA_MAX_BLOCKS:
        raise ValueError(
            f"{what} launch block count {blocks} exceeds the shared URMA "
            f"connection jetty limit {_URMA_MAX_BLOCKS} (block i exclusively "
            f"owns jetty i)"
        )
    return blocks


def _connect_urma_shared(domain, rank, peers, memories, unique_tag):
    """建共享 URMA 连接（jetty_count=_URMA_MAX_BLOCKS，多 jetty）。

    全覆盖层按层序逐个 try-connect：某层 connect 被 CommError 拒绝
    （如端点一致性——层协议查询不反映该约束，全 peer 可达的层仍可能
    建连被拒）时断开失败残留、记录层号与错误并回退下一层。全部候选
    层失败或不存在全覆盖层时按 _group_peers_by_layer 分组退化为每组
    一连接（组内仍多 jetty）——urmaConnection 置 0、connectionTable
    承载组连接地址表（原始 rank 索引；组内紧凑序 = 同组中小于该 peer
    的 rank 计数，kernel 侧可推导）。分组兜底形态保留（逐 peer 表路径
    之外的拓扑保底）。

    契约：kernel block i 独占 get_jetty(i)——「每 SQ 单提交者」由
    block↔jetty 一一对应保证；block 数不越界由算子 launch 侧
    check_urma_block_limit 断言。

    返回 ``(connections, urma_connection, group_table, layer)``：单连接
    形态 group_table 为 None、layer 为建连层号；分组兜底形态
    urma_connection 为 0、layer 为 None。全覆盖层
    建连失败的层号与错误并入分组兜底路径的诊断信息。
    """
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
            # 失败连接的半建残留由本端断开（CommError.cleanup_connection
            # 契约）；断连失败则随进程退出兜底清理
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
        raise comm.CommError(f"URMA unreachable peers: {sorted(unreachable)}{detail}")
    connections = []
    addresses = [0] * MAX_R
    for layer in sorted(groups):
        group_peers = sorted(groups[layer])
        # 组连接 tag 以全体成员集（peers + 本 rank）派生：同组成员全端
        # 一致、异组成员集互异——同层多组（多 supernode 分组）不重名。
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
    """per-peer 算子路径（urma_open）用的紧凑序连接表。

    现有逐 peer 路径按紧凑 peer 序（全组升序去自身）索引
    connectionTable；meshConnectionTable 保留原始 rank 序，供 mesh 平面
    pack/open 与诊断使用。两表同源（per-pair 连接地址），仅索引键不同。
    """
    compact_addresses = [int(mesh_table[peer].item()) for peer in sorted(peers)]
    compact_addresses += [0] * (MAX_R - len(compact_addresses))
    return torch.tensor(compact_addresses, dtype=torch.int64).npu()


def _local_mesh_peers(domain, peers, exclude_layer):
    """mesh 第二平面的本机 peer 集合（L0 mesh 不跨机的物理约束收窄）。

     候选层（层序升序去掉共享平面层 exclude_layer）逐层取本 rank 的网络
    组成员（get_net_instance_ranks——节点内 mesh 组的拓扑真源）并集，
     与 peers 取交。单机形态（R <= 8）mesh 层网络组即全组——集合与
     peers 等价（行为不变）；双机 16P 形态跨机 peer 不入集合（无 L0
     链路，mesh 面只承载本机对流量，跨机流量恒走共享平面）。

     返回升序列表；候选层为空（无可建异层）时返回空列表。
    """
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
    """mesh per-pair 连接表（FULLMESH_ONLY 主平面 / 双平面第二平面）。

    每 peer 一条单 peer URMA 连接（jetty_count=_URMA_MAX_BLOCKS——
    block i 独占该连接 jetty i，与共享平面同款一一对应）；层选择在层序
    升序中跳过主平面层 exclude_layer（跨层叠加要求两平面异层——
    per-pair 连接取异于共享层的首个可建层）。tag 带 pair 与层后缀。
    层协议不可达或 connect 被拒（端点一致性类 CommError）均回退下一
    层；主平面形态（exclude_layer=None，allow_partial=False）任一
    peer 无可建层即整体报错（数据可达性硬需求）。双平面第二平面
    （allow_partial=True）为增强面：无可建层的 peer 从表内剔除（行 0
    ——kernel 侧判零行走共享面），全部 peer 均无可建层时整体报错
    （调用方降级回单平面）。

    返回 (connections, table)：table 为 (MAX_R,) int64 GM 表（原始
    rank 索引；本 rank 与未用位为 0）。主平面形态部分 peer 建连成功
    后整体失败时，已建连接先断开再报错（失败原子性）。
    """
    surface = _topo_surface(domain)
    layers = [layer for layer in domain.get_layers() if layer != exclude_layer]
    if not layers:
        raise comm.CommError(
            f"mesh dual plane has no available layer (communication-domain layers "
            f"{domain.get_layers()} are all occupied by the shared-plane layer "
            f"{exclude_layer})"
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
            # 增强面 peer 级容错：无可建层的 peer 留零行（kernel 侧判零行
            # 走共享面），已建连接保留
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
            f"mesh dual-plane connection failure peers: {sorted(failures)} "
            f"(no buildable layer different from the shared layer {exclude_layer})"
        )
    table = torch.tensor(addresses, dtype=torch.int64).npu()
    return connections, table


def _dualplane_requested(comm_alg):
    """双平面（FullMesh 第二平面）是否按端口策略启用。

    ``comm_alg="auto"``：FullMesh 端口和 Clos 端口都使用——启用；
    ``comm_alg="clos_only"``：只使用 Clos 端口、不使用 FullMesh 端口
    ——不启用；``None``（未指定，裸 API 路径）：不启用。
    """
    return comm_alg == "auto"


# 组内形态一致性协商（建连尾）。各 rank 的建连失败/降级是独立决策
# （共享建连 CommError 回退 per-pair、双平面第二平面 peer 级容错/降级）
# ——形态分裂即跨 rank 协议断裂：pair 端发送写主平面到达槽（+0），双
# 平面接收侧等待 mesh 槽（+4）；pair 端接收只等 +0 而双平面端发送分
# 流两槽——两侧任一方向错配都是挂死或读旧梯度。构造尾对本地形态做
# 一次组内 all-gather，任一不一致即全组折算到统一形态。
_FORM_PAIR = 0  # per-pair mesh 单平面（共享建连失败回退 / 显式 FULLMESH_ONLY）
_FORM_SHARED = 1  # 共享单连接单平面
_FORM_DUALPLANE = 2  # 共享主平面 + per-pair mesh 第二平面


def _local_transport_form(urma_connections, mesh_table):
    """本 rank 建连结果 → 形态 token（纯函数）。"""
    if urma_connections:
        return _FORM_DUALPLANE if mesh_table is not None else _FORM_SHARED
    return _FORM_PAIR


def _unified_transport_form(forms):
    """组内形态集合 → 统一目标形态（纯函数；None = 已一致无需折算）。

    - 任一 rank 为 pair → 全组 pair（共享端断开共享连接、补建全量
      per-pair 表；pair 端表已在——共享端对 pair 端的连接在其回退时
      已半失效，重补 per-pair 使两方向同一协议）；
    - 其余混合（dualplane/shared 并存）→ 全组 shared（双平面端丢弃
      第二平面——纯拆连接无需新建；shared 端无需动作）；
    - 全组同型 → None。
    """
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
    """断开并注销一组连接（幂等；close 路径同款）。"""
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
    """建连尾组内一致性协商：all-gather 本地形态，不一致则全组折算。

    返回折算后的 ``(urma_connections, urma_shared, connection_table,
    mesh_connections, mesh_table)``（一致时原样返回）。折算动作：
    - 目标 pair：非 pair 端断开全部已有连接（共享 + 第二平面），补建
      全量 per-pair mesh 表（tag 加 ``-uni`` 后缀——与原 pair 端连接
      tag 互不冲突；建连失败原样上抛——构造期显式失败优于 kernel 期
      挂死）；
    - 目标 shared：双平面端断开第二平面 mesh 连接、表置 None（共享端
      原样）。
    dist 不可用/未初始化时跳过协商（与构造期 barrier 同款守卫——无
    集合通信时无从协商）。
    """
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
    # target == _FORM_PAIR：断开全部已有连接，补建全量 per-pair 表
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
    """注册 workspace 并建 URMA 连接（数据面唯一传输族）。

    共享单连接多 jetty 批形态（jetty_count 连接期固定，kernel block i
    独占 get_jetty(i)，地址进 ctx.urmaConnection）。共享（clos/L1）建连
    失败时自动回退 per-pair mesh 建连（调用方无感；实际形态经
    ``MoonepContext.effective_comm_model`` 折算为 FULLMESH_ONLY 对算子可见）。

    ``comm_alg``（通信端口策略，Buffer 构造参数传导）：``"auto"``
    = 组网中的 FullMesh 端口和 Clos 端口都会使用——共享建连成功后再
    建 per-pair mesh 第二平面（双平面形态）；``"clos_only"`` = 只使用
    Clos 端口、不使用 FullMesh 端口——不建 mesh 第二平面，共享建连
    失败不回退 per-pair（直接上抛）。``None``（缺省，裸 API 路径）
    = 未指定，不建 mesh 第二平面。

    返回 ``(connection, ctx_tensor, urma_connections, connection_table,
    mesh_connections, mesh_table)``：connection 恒 None；拓扑回退后
    mesh_connections 为 per-pair 连接列表、mesh_table 为连接地址表
    （原始 rank 序）；其余形态为空表/None。建连尾经
    ``_negotiate_transport_form`` 做组内形态一致性协商（``group`` 为
    协商集合通信所用 ProcessGroup，None = 默认组）——返回值为折算后的
    最终形态。
    """
    global _TAG_SEQ
    if comm_alg is not None and str(comm_alg) not in ("auto", "clos_only"):
        raise ValueError(f"comm_alg supports only auto/clos_only, got {comm_alg!r}")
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
                # 双平面第二平面：共享主平面层既定——mesh per-pair 表
                # 在异层建（exclude_layer 保证两平面物理隔离、带宽可叠
                # 加）。peer 集合收窄到本机（L0 mesh 不跨机——跨机 peer
                # 恒走共享平面，本机流量按配比分流 mesh）；空集合（无
                # 本机 peer）跳过建连——形态退回共享单平面。第二平面
                # 为增强面：peer 级容错（无可建层 peer 剔除留零行）、
                # 全员失败告警降级回共享单平面（与 CLOS_ONLY→FULLMESH_ONLY 拓
                # 扑降级同哲学——增强面不 fail-fast 主形态）。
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
                # clos_only 只使用 Clos 端口：共享建连失败不回退
                # per-pair mesh（FullMesh 端口）——附策略上下文上抛
                # （无 Clos 端口的 fullmesh-only 拓扑应改用
                # comm_alg="auto"）
                raise comm.CommError(
                    f"under the clos_only port policy the shared (Clos) "
                    f"connection setup failed, and per-pair mesh (FullMesh "
                    f"port) fallback is disabled by semantics: {exc}"
                ) from exc
            # 拓扑自适应回退：共享（clos/L1）建连失败——含端点一致
            # 性结构性拒绝（每 peer 本地端点互异的 fullmesh-only 机型）
            # 与其余共享层建连失败——一律回退 per-pair mesh 建连
            # （调用方无感；effective_comm_model 折算为 FULLMESH_ONLY，
            # 算子派发自动走 per-pair 分支）。per-pair 建连自身的
            # 失败（peer 不可达等）由其报错原样上抛，不静默吞错。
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
    # 组内一致性协商（建连尾，见 _negotiate_transport_form）：形态分裂
    # （各 rank 独立回退/降级）会使跨 rank 到达槽协议断裂——协商折算
    # 后形态键进 ctx 与 effective_comm_model（折算逻辑在 MoonepContext）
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
