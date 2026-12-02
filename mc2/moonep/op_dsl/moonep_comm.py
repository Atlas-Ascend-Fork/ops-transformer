# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""moonep_comm：MoonEP 跨 rank 数据面原语（UbMem 映射内存 + URMA 批路径）。

本模块承接 moonep 全部跨 rank 数据面：设备侧原语、host 侧建连与重排屏障。

- Host 控制面（``connect_moonep_comm``）：本 rank 独立分配 workspace 张量
  并注册（``MemoryDesc``），全组以相同布局公式各自分配（对称布局约定——
  本 rank 私有注册内存，不受 HCCL_BUFFSIZE 约束、与 EB 通信域天然隔离）。
  UbMem 建连优先选「全部 peer 均可达」的最低层单连接；无全覆盖层时按
  逐 peer 分组诊断，部分可达/多层分组直接拒绝。
- URMA 辅助传输（``comm_model="URMA"``，Buffer 构造参数——传输选择唯一
  真源）：共享单连接多 jetty 批形态（jetty_count 连接期固定，kernel
  block i 独占 get_jetty(i)，地址进 ctx.urmaConnection）。全覆盖层逐层
  try-connect，CommError（端点一致性类）回退下一层；无全覆盖层或全层
  失败时按层分组兜底（组内仍多 jetty，组连接地址表进 connectionTable），
  共享建连被端点一致性结构性拒绝（fullmesh-only 拓扑）时自动降级
  per-pair mesh 建连（实际形态经 ``MoonepContext.effective_comm_model``
  对算子可见）。
- UbMem 设备写（``ub_write``）：两跳搬运（GM→UB staging 环→对端
  mapped GM；``mem_copy`` 不支持 GM→GM——含远端 dst），
  字节粒度分块编译期展开。
- 到达信号（sentinel write）：每 (peer, 轮) 的末笔额外一笔 4B epoch 写
  对端的 per-sender 到达槽（fence + 经 MTE3 数据通道写）——"哨兵到达
  ⇒ 同通道此前数据全部落地"。接收侧 ``spin_u32_ge``（scalar load_bypass
  轮询）等本端到达槽 ≥ epoch。
- 对称同步屏障（``comm_barrier_all``）：多 block 对称分担 peer——epoch
  先经 MTE2 入 UB 一份，逐 peer flag 写为 batched mem_copy（MTE3 管栅栏
  + data_barrier 收敛），自旋收齐；块数取 world_size（封顶常驻核数）。

布局约定（workspace 相对偏移；公式唯一真源 moonep_layout）：
    到达槽（per sender rank）：offset(r) = r * NOTIFY_STRIDE
    值 = 本轮 epoch（u32）；epoch 跨算子单调（moonep_context 维护）。
"""

from __future__ import annotations

import atexit
import ctypes
import threading
import warnings

import cannbotdsl as cbd
import torch
from cannbotdsl import Constexpr, comm, datastruct, dtypes
from cannbotdsl._mlir.dialects import cannbotir
from cannbotdsl.buffer import Buffer
from cannbotdsl.core.ir_transport import unwrap_operand
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import MemLoc, make_layout, make_pointer, make_tensor, tile_slice
from cannbotdsl.types._numeric import UInt64
from cannbotdsl.types.datastruct import _marshal_datastruct
from moonep_layout import MAX_R
# ---------------------------------------------------------------------------
# 到达槽布局（workspace 相对偏移；区域 [0, MAX_R*NOTIFY_STRIDE) ⊂ [0, HEAP_BASE)）
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 设备上下文 datastruct（host 构造字节、kernel 侧 StructRef 读取）
# ---------------------------------------------------------------------------
@datastruct(c_name="MoonepCommCtx")
class MoonepCommCtx:
    """设备侧通信上下文（rank/连接地址/本端 workspace 基址）。

    Host 持有 connection 与 workspace 的生命周期；kernel 侧仅持借用视图
    （DeviceCommContext 契约）。
    """

    rankId: dtypes.uint64
    rankSize: dtypes.uint64
    connection: dtypes.uint64  # UbMem 单连接地址
    connectionTable: dtypes.uint64  # URMA 逐 peer 连接地址表
    localWsAddr: dtypes.uint64  # 本端 workspace 基址（到达槽/flags 轮询寻址）
    # URMA 共享单连接地址（多 jetty 批路径）。0 = 逐 peer 表路径或分组
    # 兜底（connectionTable 承载）；非 0 = 单连接承载全部 peers——kernel
    # 侧据此分流（urma_ctx_open/urma_pack_peers 仅在非 0 形态下使用）。
    urmaConnection: dtypes.uint64
    # 通信模型（0 = UBMEM 内存语义；1 = URMA 网络语义批路径）。末位追加
    # ——前序字段偏移不变；kernel 侧当前不经此分流（传输形态为编译期
    # spec 键），字段随 ctx 携带供设备侧自描述。
    commModel: dtypes.uint64
    # mesh per-pair 连接表地址（URMA_PAIR / 双平面第二平面）。0 = 未启用；
    # 非 0 = 指向 (MAX_R,) int64 GM 表（原始 rank 索引，每 peer 一条单
    # peer 连接地址），urma_pack_mesh_peers / urma_mesh_open 以此解析。
    meshConnectionTable: dtypes.uint64


def marshal_ctx(
    rank_id,
    rank_size,
    connection,
    ws_addr,
    connection_table=0,
    urma_connection=0,
    comm_model=0,
    mesh_connection_table=0,
):
    """构造设备上下文字节 → uint8 NPU 张量（kernel 的 StructRef 实参）。"""
    connection_addr = int(connection.get_address()) if connection is not None else 0
    value = MoonepCommCtx(
        rankId=rank_id,
        rankSize=rank_size,
        connection=connection_addr,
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
    return torch.tensor(list(payload), dtype=torch.uint8).npu()


# ---------------------------------------------------------------------------
# UbMem 字节 staging 环（两跳搬运的 UB 中转；depth 流水 MTE2→MTE3）
# ---------------------------------------------------------------------------
UB_XFER_CHUNK = 32768  # 分块（字节）——行 224KB→7 块；小行单块
# depth=3：in-flight 3×32KB=96KB（A5 UB 预算约束：dispatch 表扫描
# 占 128KB，ring 可用 ≤ 96KB（248-128-杂项）；depth=8 会 MLIR UB 超限
# 编译失败——深度 2→3 是预算内最大加深）
UB_XFER_DEPTH = 3

TRANSPORT_UBMEM = "UBMEM"
TRANSPORT_URMA = "URMA"
TRANSPORT_URMA_PAIR = "URMA_PAIR"
_BYTE_WEIGHTS = tuple(256**index for index in range(8))
SQE_U64_WORDS = 8
SQE_U64_WORDS_MAX = 12  # WQE UB 暂存槽宽（读写 8 word；notify 96B 上限兼容）
SQE_BB = 1
SQE_RB_DEPTH = 4
DOORBELL_EVERY = 8
URMA_FLAG_INNER = 0x05  # 批内非末：Relax+compOrder，无 CQE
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
# 只覆盖本平面 SQ 的前序 Relax WQE；双槽分别证明两平面 payload 落地。
URMA_MESH_FLAG_OFF = 4
# mesh:Clos 双平面分片占比（分子/分母）：mesh 单链 53 GB/s 对 Clos 单
# 连接 296 GB/s 的归一占比（53/346 ≈ 15.3%）。分片配额在 kernel 侧折成
# 编译期常量（静态分片红线）；带宽比调优改这两个值。
URMA_MESH_SHARE_NUM = 53
URMA_MESH_SHARE_DEN = 346


def make_xfer_rb(depth=UB_XFER_DEPTH):
    """UbMem 字节 staging 环（kernel __call__ 期分配，逐笔 next_write）。

    depth 由调用方按其 UB 预算选（如 prefetch 用深环提高 MTE 在飞量；
    reduce 的 UB 被 ub_row/ub_acc 大头占据，维持缺省浅环）。
    """
    return RingBuffer(
        MemLoc.UB, dtypes.uint8, make_layout((UB_XFER_CHUNK,)), depth=depth
    )


def make_sqe_rb():
    """URMA SQE 暂存环（单 scatter-gather 工作请求形态）。"""
    return RingBuffer(
        MemLoc.UB, dtypes.uint64, make_layout((SQE_U64_WORDS,)), depth=SQE_RB_DEPTH
    )


def make_wqe_rb():
    """URMA WQE staging ring（fill/submit 解耦——fill 纯 UB 写，submit 单 burst）。

    槽宽 ``SQE_U64_WORDS_MAX``（读写 WQE 仅用前 8 word，兼容 notify 96B）。
    """
    return RingBuffer(
        MemLoc.UB, dtypes.uint64, make_layout((SQE_U64_WORDS_MAX,)), depth=SQE_RB_DEPTH
    )


def _gm_view(address, count, dtype):
    """绝对地址（u64 运行期值）→ GM Tensor（无分配无拷贝）。"""
    return make_tensor(
        make_pointer(dtype, dtypes.int64(address), MemLoc.GM), make_layout((count,))
    )


def tensor_address(tensor):
    """Tensor → u64 GM 地址（提取 signless IR 后显式补 unsigned 语义）。"""
    return UInt64(
        cannbotir.extract_address(cannbotir.extract_pointer(unwrap_operand(tensor)))
    )


# ---------------------------------------------------------------------------
# 设备原语（@jit；循环携带状态由调用方以变量传递）
# ---------------------------------------------------------------------------
@jit
def spin_u32_ge(ctx, offset, epoch):
    """自旋等待本端 workspace[offset] 追平 epoch（scalar bypass 轮询）。

    offset 为 workspace 相对偏移（到达槽/flags 槽，运行期值）；epoch 为
    运行期 uint32 标量。load_bypass（DCache 旁路）读 + while 轮询；
    vec_busy_wait 是自旋降频指令（避免纯死循环 100% 占核），不是功能重复
    ——删去则编译器可能消除轮询副作用。
    用有符号差值判断是否到达，epoch 跨 2^32 回绕时仍然成立。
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
def ub_write(peer, remote_off, src_addr, nbytes, xfer_rb):
    """UbMem 两跳写：GM(src)→UB(staging 环)→对端 mapped GM（字节粒度）。

    nbytes 为编译期常量——整块/尾块编译期展开（tile 计数静态）。当前
    mem_copy 不支持 GM→GM（含远端 dst），故以 UB 环中转；
    depth=2 使 MTE2（GM→UB）与 MTE3（UB→远端）流水。数据落地的完成由
    调用方 fence（``_ub_fence``）或末笔 flag 写（``ub_flag_write``）收敛。
    """
    mapped = dtypes.uint64(peer.get_mapped_addr(0))
    if const_expr(nbytes <= UB_XFER_CHUNK):
        stage = xfer_rb.next_write()
        cbd.mem_copy(
            tile_slice(stage, (nbytes,), (0,)), _gm_view(src_addr, nbytes, dtypes.uint8)
        )
        cbd.mem_copy(
            _gm_view(mapped + dtypes.uint64(remote_off), nbytes, dtypes.uint8),
            tile_slice(stage, (nbytes,), (0,)),
        )
    else:
        full = int(nbytes) // UB_XFER_CHUNK
        tail = int(nbytes) % UB_XFER_CHUNK
        # 运行时循环：IR 恒为一个 loop body（RingBuffer 游标与地址均为
        # 运行期值；小行/大行统一走此路径，避免按块展开导致 IR 随行宽爆炸）。
        for c in cbd.range(full):
            stage = xfer_rb.next_write()
            off = c * dtypes.int64(UB_XFER_CHUNK)
            cbd.mem_copy(
                tile_slice(stage, (UB_XFER_CHUNK,), (0,)),
                _gm_view(src_addr + dtypes.uint64(off), UB_XFER_CHUNK, dtypes.uint8),
            )
            cbd.mem_copy(
                _gm_view(
                    mapped + dtypes.uint64(remote_off) + dtypes.uint64(off),
                    UB_XFER_CHUNK,
                    dtypes.uint8,
                ),
                tile_slice(stage, (UB_XFER_CHUNK,), (0,)),
            )
        if const_expr(tail > 0):
            stage = xfer_rb.next_write()
            off = full * UB_XFER_CHUNK
            cbd.mem_copy(
                tile_slice(stage, (tail,), (0,)),
                _gm_view(src_addr + dtypes.uint64(off), tail, dtypes.uint8),
            )
            cbd.mem_copy(
                _gm_view(
                    mapped + dtypes.uint64(remote_off) + dtypes.uint64(off),
                    tail,
                    dtypes.uint8,
                ),
                tile_slice(stage, (tail,), (0,)),
            )


@jit
def _ub_fence():
    """管同步 + 数据栅栏（MTE 写落地收敛——flag 写前/flush 用）。"""
    cbd.vec_pipe_barrier(cbd.PIPE.ALL)
    cbd.scalar.data_barrier()


@jit
def ub_flag_write_snapshot(peer, slot_off, epoch_ub):
    """4B epoch 快照写对端槽——值取 kernel 起始的一次性 UB 快照。

    与 ``ub_flag_write`` 同通道保序（首尾 fence + MTE3 数据通道：flag
    落地即此前全部行已到对端）。快照源保证同一 kernel 内的自旋阈值、
    本地完成标志与远端写值始终同代。
    """
    mapped = dtypes.uint64(peer.get_mapped_addr(0))
    _ub_fence()
    cbd.mem_copy(_gm_view(mapped + dtypes.uint64(slot_off), 1, dtypes.uint32), epoch_ub)
    _ub_fence()


@jit
def ub_flag_write(peer, slot_off, src_addr):
    """4B epoch 写对端槽——经 MTE3 数据通道（与数据写同 pipe 保序）。"""
    mapped = dtypes.uint64(peer.get_mapped_addr(0))
    _ub_fence()
    # 值经 GM 源（epoch 张量视图）→ UB → MTE3 写对端——全程数据通道，
    # 免 UB 标量运行期赋值（@jit 不支持动态标量写 UB 元素）
    ub_flag = Buffer(MemLoc.UB, dtypes.uint32, make_layout((1,)))
    cbd.mem_copy(ub_flag, _gm_view(src_addr, 1, dtypes.uint32))
    cbd.mem_copy(_gm_view(mapped + dtypes.uint64(slot_off), 1, dtypes.uint32), ub_flag)
    _ub_fence()


@jit
def urma_put(jetty, peer, remote_off, src_addr, nbytes, sqe_rb, head):
    """追加一笔 Write SQE，返回推进后的 SQ head。"""
    sq_base = dtypes.uint64(jetty.get_sq_base_addr())
    sq_depth = dtypes.uint64(jetty.get_sq_depth())
    bb_bytes = dtypes.uint64(jetty.get_wqe_bb_size())
    slot = sqe_rb.next_write()
    comm.urma.build_write_sqe(
        slot,
        jetty,
        head,
        peer,
        0,
        remote_off,
        src_addr,
        nbytes,
    )
    cbd.mem_copy(
        _gm_view(
            sq_base + (head % sq_depth) * bb_bytes,
            SQE_U64_WORDS,
            dtypes.uint64,
        ),
        slot,
    )
    next_head = head + dtypes.uint64(SQE_BB)
    head_tensor = make_tensor(jetty.get_sq_head_ptr(), make_layout((1,)))
    cbd.scalar.vec_store_bypass(head_tensor.ptr(0), next_head)
    return next_head


@jit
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
    owner<<31 | opcode(3)<<40（sqeBbIdx 置 0）；w1-w4 取 pack_table；
    w5 = rmt_base + remote_off（对端注册区偏移语义）；w6 = SGE.len；
    w7 = SGE.va = 本地源绝对地址。返回 head + SQE_BB（单 SGE = 1 BB）；
    提交须以本笔槽位序号（本函数的 head 入参，非返回值）调 ``urma_submit``。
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

    与 ``urma_fill_write`` 同 word 布局、opcode 6、方向镜像：w5 为远端源
    （``absolute`` 为真时取绝对地址，否则 pack_table 的 rmt_base + 偏移）；
    w6 = SGE.len；w7 = SGE.va = 本地目的绝对地址（须落在本地注册段）。
    ``flag`` 取 INNER/FINAL 为批内非末/批末形态、SOLO 为独立单笔形态。
    返回 head + SQE_BB。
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

    槽位 = sq_base + (head % sq_depth) * bb_bytes；拷贝取暂存槽前
    ``SQE_U64_WORDS`` word（12 word 槽的读/写路径只用前 8）。SQ 槽覆写
    旧行即弃——store 侧不分配策略（UB→GM 仅支持 0/1/2/4，NOTALLOC_CI=6
    为 load 侧专用）。单 WQE 64B ≤ BB 粒度，天然不跨环尾。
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

    无自然收尾笔的批以 NOP 盖帽：其 Strong+fence+CQE 头使一个完成项覆盖
    批内全部前序 Relax WQE。返回 head + SQE_BB。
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

    批末 FINAL WQE 是批内唯一 CQE 产生者（Strong 不超越前面 Relax +
    compOrder 保 CQE 序）——追平该 CQE 后 SQ 回收游标直接覆盖为
    covered_head（批末 head），不走逐 SQE 步进口径。
    """
    _sq_base, _sq_depth, _bb_bytes, _head_t, jetty = jq
    cq_tail, _sq_tail = urma_drain(jetty, 1, cq_tail, sq_tail)
    sq_tail_tensor = make_tensor(jetty.get_sq_tail_ptr(), make_layout((1,)))
    cbd.scalar.vec_store_bypass(sq_tail_tensor.ptr(0), dtypes.uint32(covered_head))
    return cq_tail, covered_head


@jit
def urma_ensure_space(jq, wqe_rb, head, cq_tail, sq_tail):
    """Close and reclaim the open batch when free SQ space runs low.

    在飞 WQEBB（head - sq_tail）使空闲槽低于 ``_URMA_BATCH_MARGIN`` 时，
    提前封批：NOP 盖帽 + flush + 批口径 drain。返回
    (head, cq_tail, sq_tail)。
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

    组行宽 ``nbytes`` 超单笔写上限 ``limit`` 时按 ``limit`` 行内切片（片数
    为编译期常量展开）：第 i 片 rmtAddr = remote_off + i*limit（对端注册区
    偏移域）、SGE.va = src_addr + i*limit（本端绝对地址域）、尾片长
    ``nbytes - (N-1)*limit``。每片走 fill + submit + DOORBELL_EVERY 档
    doorbell + ensure_space 的批协议序列（片数计入 batched）。全部
    INNER——批末 FINAL 盖帽的 Strong 语义天然覆盖全部前序 Relax WQE，
    无位点/完成项要求。``nbytes`` 不超 ``limit`` 时展开为单笔，WQE 流与
    逐笔 fill+submit+doorbell+ensure_space 序列逐字节一致。返回
    (head, cq_tail, sq_tail, batched)。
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
            urma_flush(jq[4], head)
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


@jit
def urma_drain_all(jetty, head, cq_tail, sq_tail):
    """按 ``head`` 口径回收全部完成项。"""
    while sq_tail < head:
        cq_tail, sq_tail = urma_drain(jetty, 1, cq_tail, sq_tail)
    return cq_tail, sq_tail


@jit
def connection_from_address(addr):
    """构造 UbMem 连接借用视图（kernel 侧从 ctx.connection 取地址后解析）。"""
    return comm.UbMemConnection.from_address(addr)


@jit
def xfer_open(ctx, peer_idx):
    """解析 peer 传输句柄（ctx.connection 上 get_peer(peer_idx)）。

    返回 peer handle（``peer.get_mapped_addr`` 直接寻址对端 workspace）。
    """
    conn = comm.UbMemConnection.from_address(dtypes.uint64(ctx.connection))
    return conn.get_peer(peer_idx)


@jit
def urma_open(ctx, peer_idx):
    """解析一条 peer 域 URMA 连接及其队列游标。"""
    table = make_tensor(
        make_pointer(dtypes.int64, dtypes.int64(ctx.connectionTable), MemLoc.GM),
        make_layout((MAX_R,)),
    )
    connection = comm.UrmaConnection.from_address(
        dtypes.uint64(table[dtypes.int64(peer_idx)])
    )
    jetty = connection.get_jetty(0)
    peer = connection.get_peer(0)
    head_tensor = make_tensor(jetty.get_sq_head_ptr(), make_layout((1,)))
    head = dtypes.uint64(cbd.scalar.load_bypass(head_tensor.ptr(0)))
    cq_tail, sq_tail = urma_cursors(jetty)
    return jetty, peer, head, cq_tail, sq_tail


def make_urma_pack_table():
    """(MAX_R, 5) u64 UB 表：每 peer 的 Write SQE 不变字（热路径查表）。

    索引键 = 原始 rank；5 word 依次为 word1（tpId|sgeNum=1|tokenId）、
    eid_l、eid_h、token_value、rmt_base。WQE 编码器按
    ``pack_table[peer_rank, w]`` 点读（完整整数坐标，w 在 [0, 5)）——
    peer 紧凑序在表内消化，消费方免换算。
    """
    return Buffer(MemLoc.UB, dtypes.uint64, make_layout((MAX_R, _URMA_PACK_WORDS)))


@jit
def urma_pack_peers(ctx, pack_table, rank_size: Constexpr[int]):
    """全 peer SQE 不变字一次进 UB（kernel 序；热路径免逐字段 getter）。

    共享单连接形态（ctx.urmaConnection 非 0）：peer 紧凑序 = 全组升序
    去自身（与 comm_barrier_all 同式），表按原始 rank 索引。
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
    连接地址为 0 的行写零（建连形态守卫下不出现——host 侧已保证全部
    有效行非 0；零行为防御性兜底）。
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


@jit
def urma_mesh_open(ctx, peer_rank):
    """mesh 平面 per-pair 连接解析：本 block 独占该连接的 jetty。

    双平面第二平面（ctx.meshConnectionTable 原始 rank 行——每 peer
    一条单 peer 连接，jetty_count 与共享平面同值）：block i ↔ 该连接
    get_jetty(i)，与 urma_ctx_open 的共享平面同款一一对应——每 SQ 单
    提交者两平面各自保持。与共享平面的差异：连接按 peer 解析（原始
    rank 索引），故 open 按 per (block, peer) 一次执行、head 跨该
    peer 的行/组循环累积，由调用方在 peer 生命周期结束时写回。
    返回 (jq, head, cq_tail, sq_tail)——jq 五元组契约同 urma_ctx_open。
    """
    table = make_tensor(
        make_pointer(dtypes.int64, dtypes.int64(ctx.meshConnectionTable), MemLoc.GM),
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


# ---------------------------------------------------------------------------
# per-pair 连接族原语（URMA_PAIR 主平面）。与共享平面原语（urma_read_
# fill/urma_submit/urma_flush/urma_drain_*）的契约逐字对应，差异仅在
# 寻址源：连接族状态不随 jetty 对象跨函数域携带（每 SQ 一连接、对象
# 无法入 UB 表），改由调用方在 kernel 序一次装载进 UB 表：
#   ub_pair_q   (rank_size, 10) u64 —— 连接不变量（行 = 原始 rank）：
#       0 sq_base / 1 sq_depth / 2 wqe_bb_bytes / 3 sq_doorbell /
#       4 cq_base / 5 cq_depth / 6 cqe_bytes / 7 cq_doorbell /
#       8 cq_tail_ptr 地址 / 9 sq_tail_ptr 地址
#   ub_pair_head / ub_pair_cq_tail / ub_pair_sq_tail  (rank_size,) u64
#       —— 运行期游标（head 由 kernel 尾写回 GM；两 tail 由 drain 原语
#       逐次写 GM——与共享形态 urma_drain 的持久化口径一致）。
# 提交侧「每 SQ 单提交者」由 block i ↔ 各连接 get_jetty(i) 一一对应保持
# （urma_pair_pack_state 解析时取 get_block_idx()）。
# ---------------------------------------------------------------------------
@jit
def urma_pair_pack_state(
    ctx,
    ub_pair_q,
    ub_pair_head,
    ub_pair_cq_tail,
    ub_pair_sq_tail,
    rank_size: Constexpr[int],
):
    """per-pair 连接族状态装载（kernel 序一次，行 = 原始 rank）。

    逐 peer 经 urma_mesh_open 解析本 block 独占 jetty，把队列不变量
    （SQ/CQ 寻址与门铃）与三游标初值写入 UB 表——后续发射/回收原语
    全程查表，不再触连接对象。本 rank 行不写（发射侧按贡献 peer 寻址，
    恒非本 rank）。
    """
    my_rank = dtypes.int64(ctx.rankId)
    for p in range_constexpr(MAX_R):
        if p < rank_size and dtypes.int64(p) != my_rank:
            jq_p, head_p, cq_p, sq_p = urma_mesh_open(ctx, dtypes.int64(p))
            jetty = jq_p[4]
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
    敲 CQ 门铃（跨 kernel 持久化——下次 urma_mesh_open 读回）。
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
def urma_pair_head_writeback(ctx, ub_pair_head, rank_size: Constexpr[int]):
    """per-pair head 游标写回（kernel 尾）。

    逐有连接的 peer 重开本 block jetty（游标读回值弃用——仅取 head
    指针张量），把 UB 累积的 head 写回 GM head 槽（软件游标，引擎不
    读，下次 kernel 开头 urma_pair_pack_state 读回）。cq/sq tail 由各
    次 urma_pair_drain_one 内部直接写 GM，不经此函数。
    """
    my_rank = dtypes.int64(ctx.rankId)
    for p in range_constexpr(MAX_R):
        if p < rank_size and dtypes.int64(p) != my_rank:
            jq_m, _head_wb, _cq_wb, _sq_wb = urma_mesh_open(ctx, dtypes.int64(p))
            cbd.scalar.vec_store_bypass(jq_m[3].ptr(0), dtypes.uint64(ub_pair_head[p]))


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
@jit
def comm_barrier_all(
    ctx,
    rank_size: Constexpr[int],
    flags_off,
    gm_epoch,
    epoch,
):
    """向全部 peer 直推本轮 epoch flag 并自旋收齐（多 block 并行对称）。

    flags 区：workspace 相对偏移 flags_off 起的 (MAX_R,) int32 槽（旧
    BAR_FLAGS_OFF 布局同款，flag 槽按 sender rank 索引）；flag 数据取
    gm_epoch（[1] int32 张量，host 侧按 epoch 填好）。

    每个 block 以 block_id 起步、num_blocks 为步长分管一部分 peer
    （对称分布——多 block 并行写 + 并行收）。epoch 先经 MTE2 入 UB 一份
    （窄化 MTE2 管栅栏保证读源就绪），逐 peer flag 写复用该 UB 副本
    （batched mem_copy，MTE3 单管批量发射——替代逐 peer ub_flag_write 的
    首尾全管栅栏）；写侧以 MTE3 管栅栏 + data_barrier 收敛后进入自旋。
    返回即：本轮全部 flag 已落地对端且全部对端 flag 已收齐——头部屏障
    语义（对端 kernel 启动即其流序在前的 host 写入已完成）。
    """
    my_rank_u64 = dtypes.uint64(ctx.rankId)
    src_addr = tensor_address(gm_epoch)
    ub_epoch = Buffer(MemLoc.UB, dtypes.uint32, make_layout((1,)))
    block_id = get_block_idx()
    num_blocks = get_block_num()

    cbd.vec_pipe_barrier(cbd.PIPE.MTE2)
    cbd.mem_copy(ub_epoch, _gm_view(src_addr, 1, dtypes.uint32))
    for p in cbd.range(
        dtypes.int64(block_id), dtypes.int64(rank_size), dtypes.int64(num_blocks)
    ):
        if dtypes.uint64(p) != my_rank_u64:
            peer_idx = dtypes.uint32(dtypes.uint64(p))
            if dtypes.uint64(p) > my_rank_u64:
                peer_idx = peer_idx - dtypes.uint32(1)
            peer = xfer_open(ctx, peer_idx)
            mapped = dtypes.uint64(peer.get_mapped_addr(0))
            cbd.mem_copy(
                _gm_view(
                    mapped + dtypes.uint64(flags_off) + my_rank_u64 * dtypes.uint64(4),
                    1,
                    dtypes.uint32,
                ),
                ub_epoch,
            )
    cbd.vec_pipe_barrier(cbd.PIPE.MTE3)
    cbd.scalar.data_barrier()

    for p in cbd.range(
        dtypes.int64(block_id), dtypes.int64(rank_size), dtypes.int64(num_blocks)
    ):
        if dtypes.uint64(p) != my_rank_u64:
            spin_u32_ge(
                ctx,
                dtypes.uint64(flags_off) + dtypes.uint64(p) * dtypes.uint64(4),
                epoch,
            )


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
        "通信域无可用拓扑查询面（get_protocols/get_peer_protocols）："
        "native 与 Python handle 均缺失",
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
        raise ValueError("通信域无可用网络层级")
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


def _full_coverage_layer(domain, peers, proto_enum):
    """全部 peer 均可达目标协议的最低 layer（不存在则 None）。"""
    layers = _full_coverage_layers(domain, peers, proto_enum)
    return layers[0] if layers else None


def _full_coverage_layers_urma(domain, peers):
    """全部 peer 均 UB_CTP 可达的全部 layer（升序；共享建连的候选层集）。

    URMA 共享单连接的层选择：单层全覆盖时一条连接承载全部 peers，
    kernel 侧 peer 紧凑序 = 全组升序去自身（与 UbMem 单连接同款契约）。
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
        raise ValueError("通信域无可用网络层级")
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


def _connect_moonep_ubmem(group_name, rank, rank_size, workspace, tag="moonep"):
    """注册 workspace 并建立单层全覆盖 UbMem 连接。

    - workspace：torch uint8 NPU 张量（调用方持有；对称布局约定——全组
      以相同公式各自分配，区域偏移一致）。
    - UbMem（映射内存）：优先选全部 peer 均可达的最低层，以单连接承载
      全部 peers（kernel 紧凑序契约）；不存在全覆盖层时，部分可达或
      跨层多组直接拒绝（多层混合形态留二期）。
    - 通信域分离不变量自然消解：workspace 为本 rank 私有注册内存。
    """

    ws_addr = int(workspace.data_ptr())
    if not isinstance(workspace, torch.Tensor) or workspace.dtype != torch.uint8:
        raise TypeError("workspace 须为 uint8 NPU 张量（布局公式以字节计）")
    ws_bytes = int(workspace.numel())
    if ws_addr <= 0 or ws_bytes <= 0:
        raise ValueError("workspace 须为有效 NPU 张量")
    if rank_size < 2:
        raise ValueError("rank_size >= 2 才需要建连（单 rank 无通信）")
    domain = comm.get_comm_by_name(group_name)
    if domain.get_rank_size() != rank_size:
        raise ValueError(f"通信域 rank size {domain.get_rank_size()} != {rank_size}")
    peers = [r for r in range(rank_size) if r != rank]
    memories = [comm.MemoryDesc(ws_addr, ws_bytes)]
    global _TAG_SEQ
    connection = None  # 建连真源（None = 尚未连通）
    with _CONNECT_LOCK:
        # tag 追加进程级序号：同通信域多 context（测试池化等）防重名——
        # 全 rank 以同序构造（集体纪律）⇒ 序号一致
        unique_tag = f"{tag}-{_TAG_SEQ}"
        # —— 直连建链：优先「单层全覆盖」——kernel 紧凑序换算假设单条
        #     连接承载全部 peers。16 卡 UB 拓扑（layer 0 仅同 8 卡组可达、
        #     layer 1 全覆盖）由此选 layer 1 单连接，而非被逐 peer 贪心
        #     拆成两组误拒。≤8 卡仍选 layer 0（见 _full_coverage_layer）。
        coverage_layer = _full_coverage_layer(domain, peers, comm.UbMemProtocol.UB_MEM)
        if coverage_layer is not None:
            connection = domain.connect(
                peers=peers,
                layer=coverage_layer,
                transport=comm.UbMem(),
                memories=memories,
                tag=unique_tag,
            )
            _register_connection(connection)
        else:
            # —— 无全覆盖层：逐 peer 分组诊断（同层全互联聚单组；跨层级/
            #     supernode 异构多组当前不支持——单连接 ctx 结构 + kernel
            #     侧 blk↔紧凑序换算假设连接承载全部 peers），直接拒绝。
            ub_groups = _group_peers_by_layer(domain, peers, comm.UbMemProtocol.UB_MEM)
            fallback = ub_groups.pop(None, [])
            if fallback:
                missing = sorted(fallback)
                raise comm.CommError(
                    f"UbMem 不可达 {len(fallback)}/{len(peers)} peers"
                    f"（不可达：{missing}）——部分可达/多层分组形态当前不支持"
                )
            if len(ub_groups) == 1:
                layer, plist = next(iter(ub_groups.items()))
                if len(plist) < len(peers):
                    # 部分可达：kernel 紧凑序换算假设全 peers——直接拒绝
                    raise comm.CommError(
                        f"UbMem 组仅覆盖 {len(plist)}/{len(peers)} peers"
                        "——部分可达形态当前不支持",
                    )
                connection = domain.connect(
                    peers=plist,
                    layer=layer,
                    transport=comm.UbMem(),
                    memories=memories,
                    tag=unique_tag,
                )
                _register_connection(connection)
            elif len(ub_groups) > 1:
                # 多层 UbMem 且无全覆盖层：单连接 ctx 结构不支持多组
                raise comm.CommError(
                    f"UbMem 分层多组（{len(ub_groups)} 组，且无单层全覆盖）"
                )
            else:
                # 拓扑查询全空（协议查询可能返回空列表）——直接 UbMem 试连
                # layer 0：单层全互联形态下连接本身可行（探针观察：查询面空
                # ≠ 传输不可用）；失败即报错（无回退）
                try:
                    connection = domain.connect(
                        peers=peers,
                        layer=0,
                        transport=comm.UbMem(),
                        memories=memories,
                        tag=unique_tag,
                    )
                    _register_connection(connection)
                except comm.CommError:
                    pass  # 试连失败——落到下方统一报错
        _TAG_SEQ += 1
        if connection is None:
            raise comm.CommError(
                "无法建立 UbMem 通信连接——检查 CANN 环境与拓扑"
                "（native 查询面全空且 layer-0 试连失败）",
            )
    ctx_tensor = marshal_ctx(rank, rank_size, connection, ws_addr)
    return connection, ctx_tensor


def check_urma_block_limit(blocks, what):
    """校验算子启动 block 数不超过共享 URMA 连接的 jetty 数。

    共享连接建连期固定 jetty_count=_URMA_MAX_BLOCKS，kernel 内 block i
    独占 get_jetty(i)——block 数越界即取到未分配 jetty。URMA 形态
    （comm_model="URMA"）下的算子 launch 处调用：plan 的 token_blocks、
    prefetch 的 push blocks、reduce 的归并 blocks（环境变量或显式
    block_limit 覆盖核数上界的形态）。返回校验后的
    block 数。
    """
    blocks = int(blocks)
    if blocks > _URMA_MAX_BLOCKS:
        raise ValueError(
            f"{what} 启动 block 数 {blocks} 超过共享 URMA 连接 jetty 上限 "
            f"{_URMA_MAX_BLOCKS}（block i 独占 jetty i）"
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
        detail = "；全覆盖层建连失败：" + "；".join(layer_failures)
    if unreachable:
        raise comm.CommError(f"URMA 不可达 peers: {sorted(unreachable)}{detail}")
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


# 共享建连端点一致性拒绝的错误串签名（fullmesh-only 拓扑判定判据）：
# 命中即降级 per-pair 建连；非该签名的建连失败保持 fail-fast。
_ENDPOINT_MISMATCH_SIGNATURE = "different local endpoints"


def _compact_connection_table(mesh_table, peers):
    """per-peer 算子路径（urma_open）用的紧凑序连接表。

    现有逐 peer 路径按紧凑 peer 序（全组升序去自身）索引
    connectionTable；meshConnectionTable 保留原始 rank 序，供 mesh 平面
    pack/open 与诊断使用。两表同源（per-pair 连接地址），仅索引键不同。
    """
    compact_addresses = [int(mesh_table[peer].item()) for peer in sorted(peers)]
    compact_addresses += [0] * (MAX_R - len(compact_addresses))
    return torch.tensor(compact_addresses, dtype=torch.int64).npu()


def _connect_urma_mesh_table(domain, rank, peers, memories, unique_tag, exclude_layer):
    """mesh per-pair 连接表（URMA_PAIR 主平面 / 双平面第二平面）。

    每 peer 一条单 peer URMA 连接（jetty_count=_URMA_MAX_BLOCKS——
    block i 独占该连接 jetty i，与共享平面同款一一对应）；层选择在层序
    升序中跳过主平面层 exclude_layer（跨层叠加要求两平面异层——
    per-pair 连接取异于共享层的首个可建层）。tag 带 pair 与层后缀。
    层协议不可达或 connect 被拒（端点一致性类 CommError）均回退下一
    层；任一 peer 无可建层即整体报错（建连形态守卫：L1 共享 + L0 表
    齐备才开双平面——跨机 pair 无 mesh 链路的形态整体拒绝）。

    返回 (connections, table)：table 为 (MAX_R,) int64 GM 表（原始
    rank 索引；本 rank 与未用位为 0）。部分 peer 建连成功后整体失败时，
    已建连接先断开再报错（失败原子性）。
    """
    surface = _topo_surface(domain)
    layers = [layer for layer in domain.get_layers() if layer != exclude_layer]
    if not layers:
        raise comm.CommError(
            f"mesh 双平面无可用层（通信域层 {domain.get_layers()} 均被共享"
            f"平面层 {exclude_layer} 占用）"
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
        for connection in connections:
            try:
                connection.disconnect()
            except Exception:  # noqa: BLE001
                pass
        raise comm.CommError(
            f"mesh 双平面建连失败 peers: {sorted(failures)}"
            f"（无异于共享层 {exclude_layer} 的可建层）"
        )
    table = torch.tensor(addresses, dtype=torch.int64).npu()
    return connections, table


def connect_moonep_comm(
    group_name, rank, rank_size, workspace, tag="moonep", comm_model=TRANSPORT_UBMEM
):
    """Register workspace and build the UBMEM connection plus optional URMA transport.

    The default ``UBMEM`` path preserves the verified single-connection API.
    ``comm_model="URMA"`` keeps that UBMEM connection while attaching the URMA
    batch transport used by plan/prefetch/reduce: a single shared multi-jetty
    connection (grouped fallback when no layer covers all peers); 共享建连被
    端点一致性结构性拒绝（fullmesh-only 拓扑——无共享交换平面）时自动
    降级 per-pair mesh 建连（comm_model 语义不变，实际传输形态转
    URMA_PAIR，经 ``MoonepContext.effective_comm_model`` 对算子可见）。
    ``comm_model="URMA_PAIR"`` 为内部形态入口（非公开构造值——公开
    构造入口只收 UBMEM/URMA）：直接建 per-pair mesh 表、不尝试共享
    建连，供测试与强制形态使用。

    返回 ``(connection, ctx_tensor, urma_connections, connection_table,
    mesh_connections, mesh_table)``：URMA_PAIR（含自动降级）时
    mesh_connections 为 per-pair 连接列表、mesh_table 为连接地址表
    （原始 rank 序）；其余形态为空表/None。
    """
    global _TAG_SEQ
    comm_model = str(comm_model).strip().upper()
    if comm_model not in (TRANSPORT_UBMEM, TRANSPORT_URMA, TRANSPORT_URMA_PAIR):
        raise ValueError(f"comm_model 仅支持 UBMEM/URMA/URMA_PAIR，实得 {comm_model}")
    connection, _ubmem_ctx = _connect_moonep_ubmem(
        group_name, rank, rank_size, workspace, tag=tag
    )
    if comm_model == TRANSPORT_UBMEM:
        return connection, _ubmem_ctx, [], None, [], None
    ws_addr = int(workspace.data_ptr())
    memories = [comm.MemoryDesc(ws_addr, int(workspace.numel()))]
    domain = comm.get_comm_by_name(group_name)
    peers = [peer for peer in range(rank_size) if peer != rank]
    urma_shared = 0
    mesh_connections = []
    mesh_table = None
    with _CONNECT_LOCK:
        unique_tag = f"{tag}-{_TAG_SEQ}"
        if comm_model == TRANSPORT_URMA_PAIR:
            urma_connections = []
            mesh_connections, mesh_table = _connect_urma_mesh_table(
                domain, rank, peers, memories, unique_tag, None
            )
            connection_table = _compact_connection_table(mesh_table, peers)
        else:
            try:
                urma_connections, urma_shared, connection_table, _layer = (
                    _connect_urma_shared(domain, rank, peers, memories, unique_tag)
                )
            except comm.CommError as exc:
                # 拓扑自适应降级：共享建连被端点一致性检查结构性拒绝
                # （每 peer 本地端点互异——无 Clos 交换平面的 fullmesh-only
                # 机型，层协议查询不反映该约束故只能试连探测）。错误串
                # 精确匹配才回退；非该签名的建连失败（链路退化/环境异常）
                # 保持 fail-fast，不静默吞错。
                if _ENDPOINT_MISMATCH_SIGNATURE not in str(exc):
                    raise
                warnings.warn(
                    f"URMA 共享建连被端点一致性拒绝（{exc}）——判为无共享"
                    "交换平面的 fullmesh-only 拓扑，自动降级 per-pair mesh "
                    "建连（comm_model='URMA' 语义不变，传输形态经连接表"
                    "自适应为 URMA_PAIR）",
                    RuntimeWarning,
                    stacklevel=2,
                )
                urma_connections = []
                mesh_connections, mesh_table = _connect_urma_mesh_table(
                    domain, rank, peers, memories, unique_tag, None
                )
                connection_table = _compact_connection_table(mesh_table, peers)
        _TAG_SEQ += 1
    ctx_tensor = marshal_ctx(
        rank,
        rank_size,
        connection,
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
        connection,
        ctx_tensor,
        urma_connections,
        connection_table,
        mesh_connections,
        mesh_table,
    )
