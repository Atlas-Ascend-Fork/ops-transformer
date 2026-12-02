# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""prefetch_weight：把本地专家权重（可选 MX scale）直推到各消费 rank 的预取槽。

- 权重按命名参数传入（gate/up/down 或 gate_up/down），形状 ``[epn, ...]``，
  行宽由尾维展平推断；
- fp8 权重必须同序传 ``local_scales``（``float8_e8m0fnu``，``Sg`` 32B 对齐）；
  bf16/fp16 不传 scale；
- 返回 ``(weights, scales)``：前 ``epn`` 行为本地专家，后 ``epn`` 行为预取槽；
  ``async_finish=True`` 时追加完成事件；
- 推送块加权分区（URMA 批路径形态常量）：host 按
  etc 每紧凑 peer 的有效槽数把 block 按数据量比例分配（每 peer 至少
  一块保证到达标志写者不缺位），块内领连续有效行段（段边界是 etc 的
  纯函数）；多块共伺一个 peer 时到达证明为本地块完成标志 + 首块聚合
  （对端 per-sender flag 口径不变）。缺省关 = 逐块等数布局行为不变。
- ``URMA_PAIR``（fullmesh-only 逐 peer 连接形态）复用 per-peer
  ``urma_open`` 路径；不启用共享单连接批路径。
"""

import threading
from typing import NamedTuple, Union

import cannbotdsl
import torch
from cannbotdsl import TensorSpec, dtypes
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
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
    MemLoc,
    make_layout,
    tile_slice,
)
from cannbotdsl.types.datastruct import StructRef
from moonep_context import (
    HEAP_BASE,
    ROWS_PER_EXPERT,
    SCALE_ALIGN_BYTES,
    check_heap_capacity,
    finish_op,
    group_row_offsets,
    next_barrier_epoch,
    prefetch_weight_off,
    reduce_stg_off,
    resident_blocks,
    sync_transport_stream,
    window_stride_bytes,
    workspace_base,
)
from moonep_layout import NOTIFY_STRIDE, PREFETCH_SLICE_FLAGS_OFF
from moonep_comm import (
    SQE_RB_DEPTH,
    URMA_FLAG_FINAL,
    URMA_MAX_ROW_SLICES,
    URMA_MAX_WRITE_BYTES,
    MoonepCommCtx,
    _gm_view,
    check_urma_block_limit,
    make_urma_pack_table,
    make_wqe_rb,
    make_xfer_rb,
    make_sqe_rb,
    spin_u32_ge,
    tensor_address,
    ub_flag_write_snapshot,
    ub_write,
    urma_ctx_open,
    urma_cover_nop,
    urma_drain_all,
    urma_drain_cover,
    urma_fill_write,
    urma_fill_write_row,
    urma_flush,
    urma_open,
    urma_pack_peers,
    urma_put,
    urma_submit,
    xfer_open,
)
from npu_blob import npu_from_blob

_WeightViews = tuple[torch.Tensor, ...]
_ScaleViews = tuple[torch.Tensor, ...]
_PrefetchResult = Union[
    tuple[_WeightViews, _ScaleViews],
    tuple[tuple[_WeightViews, _ScaleViews], torch.Event],
]

_MAX_PUSH_BLOCKS = 64
# 推送块加权分区（URMA 批路径形态常量）：host 按 etc 每紧凑 peer 有效
# 槽数把 block 按数据量比例分配给 peer（每 peer 至少一块），块内领连续
# 有效行段——等数布局（每 peer 等块数或 block-per-peer）仅在非批形态
# 使用。模式位进 program 键隔离编译缓存
_PREFETCH_WEIGHTED = True
# 行分片上限（与 reduce 归并的行分片同构）——每 peer 最多 8 个 block
# 并发驱动其链路（跨 supernode 链路单核仅 ~26 GB/s，需多核聚合）。
_PUSH_SPLIT = 8
# 加权分区 assignment 张量每块 5 个 int32：紧凑 peer 号、scan 段起、scan
# 段止（不含）、本 peer 块区间首块号、本 peer 块数
_ASSIGN_COLS = 5


def _push_block_limit():
    """并发负载下的 push block 上限。"""
    return resident_blocks(_MAX_PUSH_BLOCKS)


# UbMem 深环承载在飞量，prefetch 侧 UB 占用小。
_PREFETCH_XFER_DEPTH = 6
_MAX_PUSH_PROGRAMS = 64
_PUSH_EVENT_ID = 4
_SCAN_EVENT_ID = 5
_SNAP_EVENT_ID = 6  # epoch 快照 MTE2→S（旗语会合单读）
_MAX_WEIGHT_GROUPS = 3  # 权重组槽上限（2 组时第 3 槽不参与推送）
_MAX_SCALE_GROUPS = 3  # scale 组槽上限（fp8 形态每组权重配一个 scale 组）
_MAX_GROUPS = _MAX_WEIGHT_GROUPS + _MAX_SCALE_GROUPS  # kernel 入口固定 6 张量槽
_MIN_GROUPS = 2  # 支持的权重组数下限
_BITS_PER_BYTE = 8

_WEIGHT_DTYPES = (
    torch.bfloat16,
    torch.float16,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
)  # 权重 dtype 白名单（bf16 / fp16 / e4m3fn / e5m2）


# ---------------------------------------------------------------------------
# 参数与布局
# ---------------------------------------------------------------------------
def _is_fp8_weight(dtype):
    """是否 fp8 权重。"""
    return dtype in (torch.float8_e4m3fn, torch.float8_e5m2)


def _push_layout(rank_size, block_limit=None):
    """块布局：(nblk, per_block, n_slices)。

    优先「每 peer n_slices 个 block 行分片」（n_slices ≤ _PUSH_SPLIT）；
    常驻核数不足时退回 block-per-peer（n_slices=1, per_block>1）。分片模式
    下 nblk 裁齐到 n_rem 整数倍，保证每个 peer 的分片数一致。
    """
    n_rem = max(rank_size - 1, 0)
    if n_rem <= 0:
        return 1, 1, 1
    resident = _push_block_limit() if block_limit is None else int(block_limit)
    want = min(n_rem * _PUSH_SPLIT, resident)
    if want >= n_rem:
        nblk = (want // n_rem) * n_rem
        return nblk, 1, nblk // n_rem
    nblk = max(want, 1)
    return nblk, (n_rem + nblk - 1) // nblk, 1


def _peer_block_counts(counts, blocks):
    """每紧凑 peer 的 block 配额（largest remainder，最小 1）。

    ``counts`` 为每紧凑 peer 的有效槽数（python int 序列）；返回配额序列
    （和恰为 ``blocks``、每项 ≥ 1）。权重为行数（同 peer 行宽一致，行数
    与数据量成比例）。零数据量 peer 也保一块（对端 per-sender flag 的
    写者不缺位）。
    """
    n_rem = len(counts)
    if n_rem == 0:
        return []
    spare = int(blocks) - n_rem
    if spare <= 0:
        return [1] * n_rem
    total = sum(counts)
    if total <= 0:
        # 无任何远端行：空配额按 peer 序轮转均摊（任意确定性分配皆正确）
        base_rem = spare % n_rem
        return [1 + spare // n_rem + (1 if p < base_rem else 0) for p in range(n_rem)]
    base = [spare * c // total for c in counts]
    left = spare - sum(base)
    # 余数大者优先补一，同余数 peer 序小者优先（纯函数，确定性）
    order = sorted(range(n_rem), key=lambda p: (-(spare * counts[p] % total), p))
    extra = [0] * n_rem
    for p in order[:left]:
        extra[p] = 1
    return [1 + base[p] + extra[p] for p in range(n_rem)]


def _weighted_push_assign(experts_to_copy, my_rank, epn, blocks):
    """加权分区 assignment 张量（flat int32 ``[_ASSIGN_COLS * blocks]``）。

    每块 5 列：(紧凑 peer 号, scan 段起, scan 段止(不含), 本 peer 块区间
    首块号, 本 peer 块数)。块按 ``_peer_block_counts`` 配额连片分配给
    peer；peer 内按有效行序前缀均切段（段边界 = 该 peer 有效槽位置的纯
    函数），空段用零宽表示。非段内有效槽由 kernel 的行过滤跳过，段并集
    恰覆盖全部有效槽一次（行单写者）。

    有效行掩码、每行计数与逐行有效位置矩阵在 etc 所在 device 侧计算；
    紧凑 peer 的行计数一次回读（``world ≤ 128`` 个 int）供配额的 host
    纯整数运算，逐块段界与 assignment 在 device 侧组装。结果随 etc
    内容确定，调用方按 etc 键缓存。
    """
    world = int(experts_to_copy.shape[0])
    n_rem = world - 1
    epn = int(epn)
    blocks = int(blocks)
    my_rank = int(my_rank)
    lo = my_rank * epn
    hi = lo + epn
    device = experts_to_copy.device
    etc = experts_to_copy.detach()
    masks = (etc >= lo) & (etc < hi)
    row_counts = masks.sum(dim=1)
    all_counts = row_counts.tolist()
    counts = [all_counts[r] for r in range(world) if r != my_rank]
    # 逐行有效位置矩阵 valid[r, v] = 第 r 行第 v 个有效槽的位置；v 超出
    # 该行有效数时为 epn（零数据量 peer 的零宽段边界）。true 槽位经行内
    # 前缀计数映射到 v 槽（scatter 目标在行内唯一，确定性），false 槽位
    # 全部转储到尾部附加列后丢弃
    cum = masks.to(torch.int64).cumsum(dim=1)
    slot = torch.where(masks, cum - 1, torch.full_like(cum, epn))
    valid_pad = torch.full((world, epn + 1), epn, dtype=torch.int64, device=device)
    pos = torch.arange(epn, dtype=torch.int64, device=device)
    valid_pad.scatter_(1, slot, pos.unsqueeze(0).expand(world, epn))
    valid = valid_pad[:, :epn]
    quota = _peer_block_counts(counts, blocks)
    # 逐块 host 整数参数：紧凑 peer 号 / 段界（行内有效序号空间）/
    # 本 peer 块区间首块号 / 本 peer 块数
    peer_ids = []
    seg_v0 = []
    seg_v1 = []
    first_blks = []
    blk_counts = []
    first = 0
    for p in range(n_rem):
        c = counts[p]
        k = quota[p]
        for j in range(k):
            peer_ids.append(p)
            seg_v0.append(j * c // k)
            seg_v1.append((j + 1) * c // k)
            first_blks.append(first)
            blk_counts.append(k)
        first += k
    assign = torch.zeros(_ASSIGN_COLS * blocks, dtype=torch.int32, device=device)
    filled = len(peer_ids)
    if filled == 0:
        return assign
    # 段界 → 行位置：i_begin = valid[行, v0]（v0 超出该行有效数时为
    # epn）；非空段（v1 > v0）i_end = valid[行, v1-1] + 1，空段
    # i_end = i_begin。行号 = 紧凑 peer 跳过本 rank 的 etc 行
    rows = torch.tensor([p if p < my_rank else p + 1 for p in peer_ids], device=device)
    v0_t = torch.tensor(seg_v0, device=device)
    v1_t = torch.tensor(seg_v1, device=device)
    begins = valid[rows, v0_t]
    v1m1_t = (v1_t - 1).clamp(min=0)
    ends = torch.where(v1_t > v0_t, valid[rows, v1m1_t] + 1, begins)
    total = _ASSIGN_COLS * filled
    block_view = assign[:total].view(filled, _ASSIGN_COLS)
    block_view[:, 0] = torch.tensor(peer_ids, dtype=torch.int32, device=device)
    block_view[:, 1] = begins.to(torch.int32)
    block_view[:, 2] = ends.to(torch.int32)
    block_view[:, 3] = torch.tensor(first_blks, dtype=torch.int32, device=device)
    block_view[:, 4] = torch.tensor(blk_counts, dtype=torch.int32, device=device)
    return assign


def _get_weighted_assign(context, experts_to_copy, epn, blocks):
    """assignment 张量按 etc 键缓存（id/_version——graph/eager 重复执行免
    重算；etc 内容不变时同张量复用，图捕获回放地址稳定）。缓存槽持
    ``experts_to_copy`` 引用——被持引张量的 id 不会分配给新张量，键在
    张量换代后不误命中。"""
    cache = getattr(context, "_push_weighted_assign_cache", None)
    key = (
        id(experts_to_copy),
        experts_to_copy._version,
        int(epn),
        int(blocks),
        int(context.rank),
    )
    if cache is not None and cache[0] == key:
        return cache[1]
    assign = _weighted_push_assign(experts_to_copy, context.rank, epn, blocks)
    context._push_weighted_assign_cache = (key, assign, experts_to_copy)
    return assign


def _get_pad_assign(context, blocks, device):
    """非加权形态的占位 assignment（零填充，kernel 不读取）。

    签名统一（与加权形态共用程序形参表）所需；内容不参与任何路径。
    """
    cache = getattr(context, "_push_pad_assign_cache", None)
    key = (int(blocks), str(device))
    if cache is not None and cache[0] == key:
        return cache[1]
    pad = torch.zeros(_ASSIGN_COLS * int(blocks), dtype=torch.int32, device=device)
    context._push_pad_assign_cache = (key, pad)
    return pad


# ---------------------------------------------------------------------------
# 设备侧 kernel
# ---------------------------------------------------------------------------
@kernel
class _MoonepPrefetchPushKernel:
    """按组推送：窗口是一维 uint8 workspace 视图，每组以“本组一行”为瓦片。

    控制面在算子内：rank 取自 ``MoonepCommCtx``，组
    起始行号由编译期 ``sizes`` 计算，收尾 barrier 内联在推送 kernel
    里（flag 与数据同通道保序）。单一入口固定 6 个张量槽（3 权重 + 3
    scale），``ngroups``（权重组数 + scale 组数，2..6）在 trace 阶段裁剪实际
    推送组数；缺组槽由 host 填入重复值、不读取（现状 2 组 pad 逻辑的自然
    延拓）。

    组宽 ``sizes``（元素数）与逐组要素字节宽 ``elem_bytes``（权重 bf16 2B /
    fp8 1B；scale 恒 1B）均为编译期常量（tile_slice 的瓦片尺寸必须静态）；
    tile_slice 的坐标是瓦片序号，因此组基址用“本组一行字节宽”为单位的行号
    表示。各槽区按 (sizes × elem_bytes) 字节前缀和紧密排布，组宽可以不同
    （交织型 W13=2W、down=W；scale 组 Sg 与权重组 Wg 独立）。

    加权分区模式（``weighted``）下块归属来自 ``gm_assign``（按 etc 每紧
    凑 peer 数据量比例分配的连续行段），替代等数布局的
    ``blk % n_rem`` / ``blk // n_rem`` 公式；多块共伺一个 peer 的到达
    证明为本地块完成标志 + 首块聚合（对端 per-sender flag 口径不变）。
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
        transport,
        n_slices=1,
        weighted=False,
    ):
        self._r = int(rank_size)
        self._epn = int(epn)
        # 固定 6 槽，缺省槽用末组占位、不推送
        self._sizes = tuple(int(s) for s in sizes)
        self._elem_bytes = tuple(int(b) for b in elem_bytes)
        self._ngroups = int(ngroups)
        # 逐组一行字节数
        self._row_bytes = tuple(s * b for s, b in zip(self._sizes, self._elem_bytes))
        ngroups = self._ngroups
        actual = self._row_bytes[:ngroups]
        self._group_rows = group_row_offsets(self._epn, actual)
        self._nblk = int(nblk)
        self._per_block = int(per_block)
        self._n_slices = int(n_slices)
        self._weighted = bool(weighted)
        # 通信模型（编译期常量——"URMA" = 共享单连接批路径形态位；
        # "URMA_PAIR" = fullmesh-only 逐 peer 连接形态位）
        normalized_transport = str(transport).strip().upper()
        self._urma = normalized_transport in ("URMA", "URMA_PAIR")
        self._urma_pair = normalized_transport == "URMA_PAIR"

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
        # 真实组在前、pad 槽在后
        reals = (k0, k1, k2, k3, k4, k5)
        # rank 从 ctx 读，不进编译键。三态类型分流（值同、类型按用途）：
        # int64 用于行号/块号等索引算术（与循环变量同型）；int32 用于
        # UB 表槽写与 int32 比较（ub_etc/ub_row 等窄型存储）；uint64
        # 用于地址/位打包算术（基址 + rank×stride、SQE word 位域）
        my_rank = dtypes.int64(ctx.rankId)
        my_rank_i32 = dtypes.int32(ctx.rankId)
        my_rank_u64 = dtypes.uint64(ctx.rankId)
        xfer_rb = make_xfer_rb(_PREFETCH_XFER_DEPTH)
        epoch_addr = tensor_address(gm_epoch)
        push_base = dtypes.uint64(HEAP_BASE + prefetch_weight_off())

        blk = dtypes.int64(get_block_idx())
        n_rem = dtypes.int64(world_size - 1)
        ub_etc = Buffer(MemLoc.UB, dtypes.int32, make_layout((1, self._epn)))
        ub_row = Buffer(MemLoc.UB, dtypes.int32, make_layout((1, self._epn)))
        if const_expr(self._weighted):
            # 加权分区：块领 gm_assign 五元组（紧凑 peer / scan 段 / peer
            # 块区间）——分派与消费保持在同一 const_expr 分支（赋值不跨
            # 分支逃逸）
            base5 = blk * dtypes.int64(_ASSIGN_COLS)
            peer_id = dtypes.int64(gm_assign[base5])
            seg_begin = dtypes.int64(gm_assign[base5 + 1])
            seg_end = dtypes.int64(gm_assign[base5 + 2])
            first_blk = dtypes.int64(gm_assign[base5 + 3])
            peer_blks = dtypes.int64(gm_assign[base5 + 4])
            if const_expr(self._urma and not self._urma_pair and world_size > 1):
                # 共享单连接批形态：kernel 级一次 open + pack（block i 独占
                # jetty i），head/游标 kernel 级携带并写回。world_size>1
                # 为真守卫（R==1 退化形态无连接，不走批路径）且为编译期
                # 常量折叠、零运行期开销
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
            else:
                self._push_one_weighted(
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
                    xfer_rb,
                    peer_id,
                    seg_begin,
                    seg_end,
                    first_blk,
                    peer_blks,
                    blk,
                )
        elif const_expr(self._n_slices > 1):
            # 行分片模式：每 peer n_slices 个 block 并发驱动同一条链路。
            self._push_one(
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
                xfer_rb,
                blk % n_rem,
                blk // n_rem,
            )
        else:
            if const_expr(self._urma and not self._urma_pair and world_size > 1):
                # 共享单连接批形态：kernel 级一次 open + pack，head/游标
                # 跨 peer 累积（urma_ctx_open 的 block i 独占 jetty i）。
                # world_size>1 为真守卫（R==1 退化形态无连接，不走批路
                # 径）且为编译期常量折叠、零运行期开销。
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
                for peer_slot in range_constexpr(self._per_block):
                    peer_id = blk + dtypes.int64(peer_slot * self._nblk)
                    if peer_id < n_rem:
                        if const_expr(self._urma):
                            self._push_one_urma(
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
                            )
                        else:
                            self._push_one(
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
                                xfer_rb,
                                peer_id,
                                dtypes.int64(0),
                            )

    @jit
    def _push_one_urma(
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
    ):
        epn, ngroups = self._epn, self._ngroups
        row_bytes = self._row_bytes
        epn64 = dtypes.int64(epn)
        peer = peer_id if peer_id < my_rank else peer_id + dtypes.int64(1)
        jetty, peer_handle, head, cq_tail, sq_tail = urma_open(
            ctx, dtypes.uint32(dtypes.uint64(peer_id))
        )
        sqe_rb = make_sqe_rb()
        ub_epoch = Buffer(MemLoc.UB, dtypes.uint32, make_layout((1,)))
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
                        dst = dtypes.int64(self._group_rows[g]) + slot_row
                        remote_off = push_base + dtypes.uint64(dst) * dtypes.uint64(
                            row_bytes[g]
                        )
                        src_addr = tensor_address(reals[g]) + dtypes.uint64(
                            row
                        ) * dtypes.uint64(row_bytes[g])
                        head = urma_put(
                            jetty,
                            peer_handle,
                            remote_off,
                            src_addr,
                            row_bytes[g],
                            sqe_rb,
                            head,
                        )
                        batched = batched + dtypes.int64(1)
                        if batched == dtypes.int64(SQE_RB_DEPTH):
                            urma_flush(jetty, head)
                            cq_tail, sq_tail = urma_drain_all(
                                jetty, head, cq_tail, sq_tail
                            )
                            batched = dtypes.int64(0)
        head = urma_put(
            jetty,
            peer_handle,
            my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
            epoch_addr,
            4,
            sqe_rb,
            head,
        )
        urma_flush(jetty, head)
        cq_tail, sq_tail = urma_drain_all(jetty, head, cq_tail, sq_tail)
        spin_u32_ge(
            ctx,
            dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
            epoch,
        )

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

        与 ``_push_one_urma`` 的差异：jetty/游标由调用方 kernel 级
        ``urma_ctx_open`` 传入（head 跨 peer 累积），不再逐 peer
        urma_open；行/组 WQE 全部 INNER，每 ``DOORBELL_EVERY`` 笔只敲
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
        ub_epoch = Buffer(MemLoc.UB, dtypes.uint32, make_layout((1,)))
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
                        dst = dtypes.int64(self._group_rows[g]) + slot_row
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
        # 末尾 epoch flag：天然批覆盖笔（FINAL，含 CQE）——独立 flag put
        # + drain_all + spin 强序口径的批形态等价物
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
        ub_epoch = Buffer(MemLoc.UB, dtypes.uint32, make_layout((1,)))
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
                        dst = dtypes.int64(self._group_rows[g]) + slot_row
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
            dtypes.uint64(PREFETCH_SLICE_FLAGS_OFF)
            + dtypes.uint64(blk) * dtypes.uint64(4)
        )
        mem_copy(_gm_view(flag_addr, 1, dtypes.uint32), ub_epoch)
        if blk == first_blk:
            for b in cannbotdsl.range(
                first_blk, first_blk + peer_blks, dtypes.int64(1)
            ):
                spin_u32_ge(
                    ctx,
                    PREFETCH_SLICE_FLAGS_OFF + dtypes.uint64(b) * dtypes.uint64(4),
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
    def _push_one(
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
        xfer_rb,
        peer_id,
        slice_id,
    ):
        """向单个 peer 推送本 block 分管的行（peer_id 为紧凑序号）。

        分片模式下 ``slice_id`` 为行分片号；slice-0 block 等本 peer 全部分片
        的本地完成标志后，才向对端写原有的 per-sender flag。
        """
        epn, ngroups = self._epn, self._ngroups
        row_bytes = self._row_bytes
        epn64 = dtypes.int64(epn)
        peer = peer_id if peer_id < my_rank else peer_id + dtypes.int64(1)
        # peer 索引按排序非自身 rank 紧凑编号（peer_id 本身即紧凑序号）
        peerh = xfer_open(ctx, dtypes.uint32(dtypes.uint64(peer_id)))
        # epoch 单读快照：自旋阈值、本地分片完成标志与远端 flag 写值
        # 必须来自同一代。epoch 输入可能跨流异步更新；同一 kernel 内
        # 分开读 GM 会在读写时点漂移时得到不同代。
        ub_epoch = Buffer(MemLoc.UB, dtypes.uint32, make_layout((1,)))
        mem_copy(ub_epoch, _gm_view(epoch_addr, 1, dtypes.uint32))
        vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        epoch = dtypes.uint32(ub_epoch[dtypes.int64(0)])
        self._scan_peer(gm_etc, peer, ub_etc, ub_row, my_rank_i32)

        # 逐行直推，每行 ngroups 笔（分片模式以 slice_id 起步、n_slices 步进）
        for i in cannbotdsl.range(slice_id, epn64, dtypes.int64(self._n_slices)):
            row = dtypes.int64(ub_row[dtypes.int64(0), i])
            if row >= dtypes.int64(0):
                # 目的槽行号 = epn + i
                slot_row = epn64 + i
                for g in range_constexpr(_MAX_GROUPS):
                    if g < ngroups:  # 编译期裁剪：缺组槽不发射
                        dst = dtypes.int64(self._group_rows[g]) + slot_row
                        remote_off = push_base + dtypes.uint64(dst) * dtypes.uint64(
                            row_bytes[g]
                        )
                        src_addr = tensor_address(reals[g]) + dtypes.uint64(
                            row
                        ) * dtypes.uint64(row_bytes[g])
                        ub_write(
                            peerh,
                            remote_off,
                            src_addr,
                            self._row_bytes[g],
                            xfer_rb,
                        )
        if const_expr(self._n_slices > 1):
            # 每个分片完成后写本地 (peer, slice) 标志（MTE3 同 pipe，数据
            # 先于标志）；slice-0 汇总本 peer 全部分片后再发远端 flag。
            slice_idx = dtypes.uint64(peer_id) * dtypes.uint64(
                int(self._n_slices)
            ) + dtypes.uint64(slice_id)
            slice_flag_addr = dtypes.uint64(ctx.localWsAddr) + (
                dtypes.uint64(PREFETCH_SLICE_FLAGS_OFF) + slice_idx * dtypes.uint64(4)
            )
            mem_copy(_gm_view(slice_flag_addr, 1, dtypes.uint32), ub_epoch)
            if slice_id == dtypes.int64(0):
                for k in range_constexpr(self._n_slices):
                    k_idx = dtypes.uint64(peer_id) * dtypes.uint64(
                        int(self._n_slices)
                    ) + dtypes.uint64(k)
                    spin_u32_ge(
                        ctx,
                        PREFETCH_SLICE_FLAGS_OFF + k_idx * dtypes.uint64(4),
                        epoch,
                    )
                ub_flag_write_snapshot(
                    peerh,
                    my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
                    ub_epoch,
                )
                spin_u32_ge(
                    ctx,
                    dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
                    epoch,
                )
        else:
            # 尾部 flag 与数据同通道保序（快照写首尾 fence——
            # MTE3 同 pipe：flag 落地即此前全部行已到对端）
            ub_flag_write_snapshot(
                peerh,
                my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
                ub_epoch,
            )
            # 等对端收到本轮 flag
            spin_u32_ge(
                ctx,
                dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
                epoch,
            )

    @jit
    def _push_one_weighted(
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
        xfer_rb,
        peer_id,
        seg_begin,
        seg_end,
        first_blk,
        peer_blks,
        blk,
    ):
        """向单个 peer 推送本块领得的连续有效行段（UBMEM 加权分区形态）。

        与 ``_push_one`` 行分片形态的差异：行集来自 ``gm_assign`` 的连续
        段（段并集恰覆盖该 peer 全部有效槽一次，行单写者；段内无效槽由
        行过滤跳过）；完成证明为本地块完成标志（block 号槽）+ peer 块区
        间首块聚合——与行分片的 slice 标志机制同构（MTE3 同 pipe：标志
        落地即本块全部行已到对端），首块等齐后写远端 per-sender flag 并
        等对端回执。单块独伺 peer 时自写标志自旋即过。
        """
        epn, ngroups = self._epn, self._ngroups
        row_bytes = self._row_bytes
        epn64 = dtypes.int64(epn)
        peer = peer_id if peer_id < my_rank else peer_id + dtypes.int64(1)
        peerh = xfer_open(ctx, dtypes.uint32(dtypes.uint64(peer_id)))
        # epoch 单读快照：自旋阈值、本地块标志与远端 flag 写值须同代
        ub_epoch = Buffer(MemLoc.UB, dtypes.uint32, make_layout((1,)))
        mem_copy(ub_epoch, _gm_view(epoch_addr, 1, dtypes.uint32))
        vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        epoch = dtypes.uint32(ub_epoch[dtypes.int64(0)])
        self._scan_peer(gm_etc, peer, ub_etc, ub_row, my_rank_i32)

        # 段内直推，每行 ngroups 笔（段边界已按有效行序切分）
        for i in cannbotdsl.range(seg_begin, seg_end, dtypes.int64(1)):
            row = dtypes.int64(ub_row[dtypes.int64(0), i])
            if row >= dtypes.int64(0):
                # 目的槽行号 = epn + i
                slot_row = epn64 + i
                for g in range_constexpr(_MAX_GROUPS):
                    if g < ngroups:  # 编译期裁剪：缺组槽不发射
                        dst = dtypes.int64(self._group_rows[g]) + slot_row
                        remote_off = push_base + dtypes.uint64(dst) * dtypes.uint64(
                            row_bytes[g]
                        )
                        src_addr = tensor_address(reals[g]) + dtypes.uint64(
                            row
                        ) * dtypes.uint64(row_bytes[g])
                        ub_write(
                            peerh,
                            remote_off,
                            src_addr,
                            self._row_bytes[g],
                            xfer_rb,
                        )
        # 本地块完成标志（MTE3 同 pipe：行写先于标志落地）
        flag_addr = dtypes.uint64(ctx.localWsAddr) + (
            dtypes.uint64(PREFETCH_SLICE_FLAGS_OFF)
            + dtypes.uint64(blk) * dtypes.uint64(4)
        )
        mem_copy(_gm_view(flag_addr, 1, dtypes.uint32), ub_epoch)
        if blk == first_blk:
            # 首块汇总本 peer 全部块标志后发远端 flag（快照写自带首尾
            # fence——flag 到达对端即本 peer 全部行已全局可见）
            for b in cannbotdsl.range(
                first_blk, first_blk + peer_blks, dtypes.int64(1)
            ):
                spin_u32_ge(
                    ctx,
                    PREFETCH_SLICE_FLAGS_OFF + dtypes.uint64(b) * dtypes.uint64(4),
                    epoch,
                )
            ub_flag_write_snapshot(
                peerh,
                my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
                ub_epoch,
            )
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
        mem_copy(
            tile_slice(ub_etc, (1, epn), (0, 0)),
            tile_slice(gm_etc, (1, epn), (peer, 0)),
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


# ---------------------------------------------------------------------------
# Host 配置与编译缓存
# ---------------------------------------------------------------------------
class _PushConfig(NamedTuple):
    rank_size: int
    epn: int
    sizes: tuple  # 6 槽元素宽（权重 3 + scale 3，缺省槽复用末组）
    elem_bytes: tuple  # 6 槽逐组要素字节宽（bf16 2B / fp8·scale 1B）
    ngroups: int  # 实际推送组数（权重组数 + scale 组数）
    window_bytes: int
    nblk: int
    per_block: int
    transport: str  # 通信模型（URMA = 批路径形态位，进编译键）
    n_slices: int = 1  # 每 peer 行分片数（1 = block-per-peer）
    weighted: bool = False  # 加权分区模式位（块归属来自 gm_assign）


def _make_push_host(cfg):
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
            cfg.epn,
            cfg.sizes,
            cfg.elem_bytes,
            cfg.ngroups,
            cfg.nblk,
            cfg.per_block,
            cfg.transport,
            cfg.n_slices,
            cfg.weighted,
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


_PUSH_PROGRAMS = {}
_PUSH_LOCK = threading.Lock()


def _get_push_program(
    epn,
    weight_sizes,
    scale_sizes,
    weight_bytes,
    window_bytes,
    rank_size,
    block_limit=None,
    *,
    weighted=False,
    transport,
):
    """按配置编译/复用推送程序；sizes/elem_bytes 进键，rank 不进键。"""
    n_w = len(weight_sizes)
    n_s = len(scale_sizes)
    ngroups = n_w + n_s
    real_sizes = tuple(weight_sizes) + tuple(scale_sizes)
    real_elem = (weight_bytes,) * n_w + (1,) * n_s
    if n_s:
        pad_sizes = (weight_sizes[-1],) * (_MAX_WEIGHT_GROUPS - n_w) + (
            scale_sizes[-1],
        ) * (_MAX_SCALE_GROUPS - n_s)
        pad_elem = (weight_bytes,) * (_MAX_WEIGHT_GROUPS - n_w) + (1,) * (
            _MAX_SCALE_GROUPS - n_s
        )
    else:
        pad_sizes = (weight_sizes[-1],) * (_MAX_GROUPS - n_w)
        pad_elem = (weight_bytes,) * (_MAX_GROUPS - n_w)
    sizes = real_sizes + pad_sizes
    elem6 = real_elem + pad_elem
    nblk, per_blk, n_slices = _push_layout(rank_size, block_limit)
    normalized_transport = str(transport).strip().upper()
    if normalized_transport in ("URMA", "URMA_PAIR"):
        n_slices = 1
        # 共享单连接 / per-pair 连接 jetty 上限（block i 独占 jetty i）
        # ——launch 断言
        check_urma_block_limit(nblk, "prefetch push blocks")
    cfg = _PushConfig(
        rank_size,
        epn,
        tuple(sizes),
        tuple(elem6),
        ngroups,
        int(window_bytes),
        nblk,
        per_blk,
        normalized_transport,
        n_slices,
        bool(weighted),
    )
    with _PUSH_LOCK:
        cache_key = (cfg, normalized_transport)
        prog = _PUSH_PROGRAMS.get(cache_key)
        if prog is None:
            # 1B 家族统一 uint8 视图入 TensorSpec
            specs = [
                TensorSpec((epn, s), _dsl_dtype(b))
                for s, b in zip(cfg.sizes, cfg.elem_bytes)
            ]
            specs.append(TensorSpec((rank_size, epn), dtypes.int32))
            # 加权分区 assignment（非加权形态传零填充占位，kernel 不读取）
            specs.append(TensorSpec((_ASSIGN_COLS * nblk,), dtypes.int32))
            specs.append(TensorSpec((1,), dtypes.int32))  # barrier epoch
            specs.append(StructRef[MoonepCommCtx])
            prog = cannbotdsl.compile(_make_push_host(cfg), *specs)
            if len(_PUSH_PROGRAMS) >= _MAX_PUSH_PROGRAMS:
                _PUSH_PROGRAMS.pop(next(iter(_PUSH_PROGRAMS)))
            _PUSH_PROGRAMS[cache_key] = prog
    return prog


# ---------------------------------------------------------------------------
# Host 参数与视图辅助
# ---------------------------------------------------------------------------
def _dsl_dtype(elem_bytes):
    """元素字节宽 → DSL dtype（2B=bf16，1B=uint8）。"""
    if elem_bytes == 2:
        return dtypes.bfloat16
    return dtypes.uint8


def _torch_dtype_str(dtype):
    """torch dtype → npu_from_blob 的 dtype 字符串。"""
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "fp16"
    if dtype == torch.uint8:
        return "uint8"
    if dtype == torch.float8_e4m3fn:
        return "e4m3fn"
    if dtype == torch.float8_e5m2:
        return "e5m2"
    if dtype == torch.float8_e8m0fnu:
        return "e8m0fnu"
    if dtype == torch.float32:
        return "fp32"
    raise TypeError(f"不支持的视图 dtype {dtype}")


def _as_sizes(sizes):
    """归一化每组件宽（元素数），要求为正。"""
    sizes = tuple(int(s) for s in sizes)
    if not sizes or any(s <= 0 for s in sizes):
        raise ValueError(f"每组行宽必须为正，实得 {sizes}")
    return sizes


def _freeze_layout(context, widths, scale_widths, *, what):
    """首调定型组数、各组行宽和 scale 行宽；后续变化立即报错。"""
    if context.layout_groups is None:
        context.layout_groups = len(widths)
    elif context.layout_groups != len(widths):
        raise RuntimeError(
            f"窗口组数不一致（已有 {context.layout_groups}，本次 {len(widths)}），"
            "会导致发布区重叠"
        )
    if context.layout_widths is None:
        context.layout_widths = tuple(int(w) for w in widths)
    elif tuple(int(w) for w in widths) != context.layout_widths:
        raise RuntimeError(
            f"窗口组宽不一致（已有 {context.layout_widths}，本次 {tuple(widths)}）"
            f"（{what}）：宽度变化会使梯度槽区基址错位、发布/槽区重叠"
        )
    scale_widths = tuple(int(s) for s in scale_widths) if scale_widths else ()
    if context.layout_scale_widths is None:
        context.layout_scale_widths = scale_widths
    elif scale_widths != context.layout_scale_widths:
        raise RuntimeError(
            f"scale 组宽不一致（已有 {context.layout_scale_widths}，"
            f"本次 {scale_widths}）（{what}）：scale 随窗口轮转，"
            "宽度变化会使窗口步长错位"
        )


def _create_weight_views(context, epn, sizes, scale_sizes, *, dtype):
    """创建（或复用）权重视图 ``[2*epn, Wg]``。"""
    sizes = _as_sizes(sizes)
    scale_sizes = tuple(int(s) for s in scale_sizes) if scale_sizes else ()
    weight_bytes = int(dtype.itemsize)
    group_row_offsets(
        epn, tuple(int(w) * weight_bytes for w in sizes) + tuple(scale_sizes)
    )
    _freeze_layout(context, sizes, scale_sizes, what="prefetch 权重视图")
    if context.last_plan_shape is None:
        raise RuntimeError(
            "创建权重视图前请设置 context.last_plan_shape（输入形状与窗口布局）"
        )
    key = ("views", int(epn), sizes, str(dtype))
    cached = context.weight_views.get(key)
    if cached is not None:
        return cached
    check_heap_capacity(
        context,
        HEAP_BASE
        + reduce_stg_off(
            epn,
            widths=sizes,
            scale_widths=scale_sizes or None,
            weight_bytes=weight_bytes,
        ),
        "workspace 布局（多组权重发布区）",
    )
    addr = workspace_base(context) + HEAP_BASE + prefetch_weight_off()
    views = []
    for w in sizes:
        views.append(
            npu_from_blob(addr, (ROWS_PER_EXPERT * epn, w), _torch_dtype_str(dtype))
        )
        addr += ROWS_PER_EXPERT * epn * w * weight_bytes
    views = tuple(views)
    # 副本段不做本地初始化（等价 torch.empty）：空槽内容未定义，且空槽在
    # cu_seqlens 中段长为 0、不参与计算。此处不得整段 fill——本地填充会与
    # 对端推送到本槽的副本行竞态（晚到会把已推来的行抹掉）。
    context.weight_views[key] = views
    return views


def _create_scale_views(context, epn, weight_sizes, scale_sizes, *, weight_bytes=2):
    """创建（或复用）scale 视图 ``[2*epn, Sg]``。"""
    scale_sizes = _as_sizes(scale_sizes)
    group_row_offsets(
        epn, tuple(int(w) * weight_bytes for w in weight_sizes) + tuple(scale_sizes)
    )
    _freeze_layout(context, weight_sizes, scale_sizes, what="prefetch scale 视图")
    weight_bytes_total = sum(int(w) for w in weight_sizes) * weight_bytes
    key = (
        "scale_views",
        int(epn),
        tuple(int(w) for w in weight_sizes),
        tuple(int(s) for s in scale_sizes),
        int(weight_bytes),
    )
    cached = context.weight_views.get(key)
    if cached is not None:
        return cached
    addr = (
        workspace_base(context)
        + HEAP_BASE
        + prefetch_weight_off()
        + weight_bytes_total * ROWS_PER_EXPERT * epn
    )
    views = []
    for s in scale_sizes:
        views.append(npu_from_blob(addr, (ROWS_PER_EXPERT * epn, s), "e8m0fnu"))
        addr += ROWS_PER_EXPERT * epn * s
    views = tuple(views)
    context.weight_views[key] = views
    return views


def _sync_transport(local_weights, views, epn):
    """把每组前 epn 行写入视图 home 段；同址时跳过。"""
    for real_w, view_w in zip(local_weights, views):
        if real_w.data_ptr() == view_w[:epn].data_ptr():
            continue
        if real_w.dtype.itemsize == 1:
            view_w[:epn].view(torch.uint8).copy_(real_w.view(torch.uint8))
        else:
            view_w[:epn] = real_w


def _window_bytes(epn, sizes, scale_sizes, weight_bytes):
    """发布窗口总字节数（单槽 LCM 对齐步长——与 kernel SymBuffer 同式）。"""
    return window_stride_bytes(epn, sizes, scale_sizes or None, weight_bytes)


def _normalize_groups(local_weights, epn, context=None):
    """归一化 2/3 组权重，返回 ``(flats, widths, dtype)``。"""
    epn = int(epn)
    if epn <= 0:
        raise ValueError(f"epn 必须为正，实得 {epn}")
    if isinstance(local_weights, torch.Tensor):
        raise TypeError(
            "local_weights 须为 2/3 组 list/tuple（每组 [epn, ...]）——不支持单张量"
        )
    local_weights = tuple(local_weights)
    if len(local_weights) not in (_MIN_GROUPS, _MAX_WEIGHT_GROUPS):
        raise ValueError(
            f"prefetch 支持 2 组或 3 组权重（kernel 入口按组数固定），"
            f"实得 {len(local_weights)} 组"
        )
    flats, sizes = [], []
    dtype = None
    for g, weight in enumerate(local_weights):
        if not isinstance(weight, torch.Tensor):
            raise TypeError(
                f"第 {g} 组权重必须是 torch.Tensor，实得 {type(weight).__name__}"
            )
        if weight.dim() < 2 or int(weight.shape[0]) != int(epn):
            raise ValueError(
                f"第 {g} 组权重形状应为 (epn, ...) >= 2 维，实得 {tuple(weight.shape)}"
            )
        if not weight.is_contiguous():
            raise ValueError(f"第 {g} 组须连续（展平前置）")
        if dtype is None:
            dtype = weight.dtype
        elif weight.dtype != dtype:
            raise TypeError(
                f"多权重组的 dtype 必须一致（第 {g} 组 {weight.dtype} != {dtype}）"
            )
        w = int(weight.numel() // int(epn))
        flats.append(weight.reshape(int(epn), w))
        sizes.append(w)
    if dtype not in _WEIGHT_DTYPES:
        raise TypeError(
            "权重 dtype 仅支持 bf16 / fp16 / float8_e4m3fn / float8_e5m2"
            f"（dtype 终态，uint8 不支持），got {dtype}"
        )
    if context is not None:
        frozen = getattr(context, "weight_dtype", None)
        if frozen is None:
            context.weight_dtype = dtype  # 裸 API：首调冻结
        elif frozen != dtype:
            raise TypeError(
                f"权重 dtype 与定型值不符（构造/首调 {frozen}，本次 {dtype}）"
                "——dtype 进编译键与视图，不可运行期漂移；请以一致的 dtype "
                "重建或转换权重"
            )
    return tuple(flats), _as_sizes(sizes), dtype


def _normalize_scales(local_scales, epn, num_weight_groups, weight_dtype):
    """归一化 scale 组；fp8 权重必须传，bf16/fp16 不可传。"""
    if local_scales is None:
        if _is_fp8_weight(weight_dtype):
            raise ValueError(
                "mxfp8 契约：fp8 权重（e4m3fn/e5m2）⇒ 必须传 local_scales"
                "（ue8m0 block scale 与权重同推；bf16/fp16 形态不传 scale）"
            )
        return (), ()
    if not _is_fp8_weight(weight_dtype):
        raise ValueError(
            "mxfp8 契约：local_scales 仅支持 fp8 权重（e4m3fn/e5m2），"
            f"bf16/fp16 权重不能传，实得权重 dtype {weight_dtype}"
        )
    if isinstance(local_scales, torch.Tensor):
        raise TypeError(
            "local_scales 须为与权重组同长度的 list/tuple"
            f"（每组 [epn, ...] float8_e8m0fnu，共 {num_weight_groups} 组）"
            "——不支持单张量"
        )
    local_scales = tuple(local_scales)
    if len(local_scales) != num_weight_groups:
        raise ValueError(
            f"local_scales 长度须等于权重组数 {num_weight_groups}（同组同序"
            f"——量化 GEMM 按 (weights, scales) 成对消费），"
            f"实得 {len(local_scales)} 组"
        )
    flats, sizes = [], []
    for g, sc in enumerate(local_scales):
        if sc.dim() < 2 or int(sc.shape[0]) != int(epn):
            raise ValueError(
                f"第 {g} 组 scale 形状应为 (epn, ...) >= 2 维，实得 {tuple(sc.shape)}"
            )
        if not sc.is_contiguous():
            raise ValueError(f"第 {g} 组 scale 须连续（展平前置）")
        if sc.dtype != torch.float8_e8m0fnu:
            raise TypeError(
                f"第 {g} 组 scale 须为 float8_e8m0fnu（MX 标准 ue8m0 编码）"
                f"，实得 {sc.dtype}"
            )
        s = int(sc.numel() // int(epn))
        if s <= 0 or s % SCALE_ALIGN_BYTES:
            padded = (
                (s + SCALE_ALIGN_BYTES - 1) // SCALE_ALIGN_BYTES * SCALE_ALIGN_BYTES
            )
            raise ValueError(
                f"第 {g} 组 scale 行宽 Sg={s} 须为正且是 {SCALE_ALIGN_BYTES}B"
                f" 倍数（对齐约束）；请 pad 到 {padded}B"
                f"（消费端按 padded 行宽解）"
            )
        flats.append(sc.reshape(int(epn), s))
        sizes.append(s)
    return tuple(flats), tuple(sizes)


def _require_npu(tensors, name):
    for g, t in enumerate(tensors):
        if t.device.type != "npu":
            raise ValueError(f"{name}[{g}] 必须在 NPU 上，实得 {t.device}")


def _validate_etc(context, experts_to_copy, epn):
    if not isinstance(experts_to_copy, torch.Tensor):
        raise TypeError("experts_to_copy 必须是 int32 Tensor")
    if experts_to_copy.dtype != torch.int32:
        raise TypeError(f"experts_to_copy 须为 int32，实得 {experts_to_copy.dtype}")
    expected = (int(context.rank_size), int(epn))
    if experts_to_copy.dim() != 2 or tuple(experts_to_copy.shape) != expected:
        raise ValueError(
            f"experts_to_copy 形状应为 {expected}，实得 {tuple(experts_to_copy.shape)}"
        )
    if experts_to_copy.device.type != "npu":
        raise ValueError("experts_to_copy 必须在 NPU 上")
    if not experts_to_copy.is_contiguous():
        raise ValueError("experts_to_copy 必须连续")


# ---------------------------------------------------------------------------
# 公开入口
# ---------------------------------------------------------------------------
def prefetch_weight(
    context,
    experts_to_copy,
    local_weights,
    epn,
    *,
    local_scales=None,
    async_finish=False,
) -> _PrefetchResult:
    """按 experts_to_copy 把本地权重（+ 可选 scale）推到各 rank 的预取槽。

    返回 ``(weights, scales)``；``async_finish=True`` 时追加完成事件。
    """
    # 通信模型（唯一真源 = context.comm_model，构造期绑定；拓扑自适应
    # 后的实际形态经 effective_comm_model 折算——共享建连被端点一致性
    # 拒绝的 fullmesh-only 机型自动转 URMA_PAIR）：批路径仅认共享单连
    # 接形态（urma_batch 为 URMA）；URMA_PAIR（自动降级/内部形态）走
    # per-pair 非加权路径（_push_one_urma/urma_open），加权分区随批路
    # 径关闭（weighted_active 要求 urma_batch）
    urma_batch = context.effective_comm_model == "URMA"
    if urma_batch and context.rank_size > 1:
        # 批路径 kernel 侧 urma_ctx_open 只认共享单连接（ctx.urmaConnection）；
        # 逐 peer 表 / 分组兜底形态（connectionTable 承载）与其不兼容
        shared_form = (
            context.connection_table is None
            and len(context.urma_connections or ()) == 1
        )
        if not shared_form:
            raise RuntimeError(
                "URMA 形态仅支持共享单连接建连（ctx.urmaConnection "
                "承载全部 peers）；当前建连为分组兜底形态——请确认共享"
                "建连成功或改用 UBMEM 形态"
            )
    flats, sizes, weight_dtype = _normalize_groups(local_weights, epn, context)
    scale_flats, scale_sizes = _normalize_scales(
        local_scales, epn, len(flats), weight_dtype
    )
    _validate_etc(context, experts_to_copy, epn)
    _require_npu(flats, "local_weights")
    if scale_flats:
        _require_npu(scale_flats, "local_scales")
    weight_bytes = int(weight_dtype.itemsize)
    if context.effective_comm_model in ("URMA", "URMA_PAIR"):
        # URMA 单笔写上限的使用点校验：按实际组行宽（含 W13 交织 2W 行
        # 与 scale 行）计算行内切片数，超编译期展开上限即报错——构造期
        # 只按等宽三组最宽行（W）校验
        row_bytes = max(
            [int(s) * weight_bytes for s in sizes] + [int(s) for s in scale_sizes]
        )
        slices = (row_bytes + URMA_MAX_WRITE_BYTES - 1) // URMA_MAX_WRITE_BYTES
        if slices > URMA_MAX_ROW_SLICES:
            raise ValueError(
                f"URMA 权重行宽 {row_bytes} B 需 {slices} 片行内切片，"
                f"超编译期展开上限 {URMA_MAX_ROW_SLICES} 片"
                f"（单笔写上限 {URMA_MAX_WRITE_BYTES} B）——"
                "请缩小行宽或改用 UBMEM 通信模型"
            )
    # 加权分区激活判定（URMA 批路径形态）：block 数 ≥ 紧凑 peer 数（每
    # peer 至少一块——对端 per-sender flag 写者不缺位）；非批形态或块数
    # 不足（per_block>1 的大 R 形态）时保持等数布局
    push_nblk, _, _ = _push_layout(context.rank_size, _push_block_limit())
    weighted_active = bool(
        _PREFETCH_WEIGHTED
        and urma_batch
        and context.rank_size > 1
        and push_nblk >= context.rank_size - 1
    )
    views = _create_weight_views(
        context,
        epn,
        sizes,
        scale_sizes,
        dtype=weight_dtype,
    )
    scale_views = (
        _create_scale_views(
            context,
            epn,
            sizes,
            scale_sizes,
            weight_bytes=weight_bytes,
        )
        if scale_sizes
        else ()
    )
    sync_transport_stream(context)
    _sync_transport(flats, views, epn)
    if scale_flats:
        _sync_transport(scale_flats, scale_views, epn)
    # 真实组在前、pad 槽在后；kernel 只按字节搬运。
    n_w = len(flats)
    n_s = len(scale_flats)
    if weight_bytes == 1:
        flats_k = tuple(f.view(torch.uint8) for f in flats)
    elif weight_dtype == torch.float16:
        flats_k = tuple(f.view(torch.bfloat16) for f in flats)
    else:
        flats_k = flats
    if n_s:
        scale_flats_k = tuple(s.view(torch.uint8) for s in scale_flats)
        reals6 = (*flats_k, *scale_flats_k) + (
            (flats_k[-1],) * (_MAX_WEIGHT_GROUPS - n_w)
            + (scale_flats_k[-1],) * (_MAX_SCALE_GROUPS - n_s)
        )
    else:
        # 无 scale：pad 全部复用末组权重张量（v1 行为等价）
        reals6 = (*flats_k, *flats_k[-1:] * (_MAX_GROUPS - n_w))
    gm_epoch = next_barrier_epoch(context)
    if weighted_active:
        gm_assign = _get_weighted_assign(context, experts_to_copy, epn, push_nblk)
    else:
        # 签名统一占位（非加权形态 kernel 不读取其内容）
        gm_assign = _get_pad_assign(context, push_nblk, experts_to_copy.device)
    _get_push_program(
        epn,
        sizes,
        scale_sizes,
        weight_bytes,
        _window_bytes(epn, sizes, scale_sizes, weight_bytes),
        context.rank_size,
        _push_block_limit(),
        weighted=weighted_active,
        transport=context.effective_comm_model,
    )(
        *reals6,
        experts_to_copy,
        gm_assign,
        gm_epoch,
        context.ctx_tensor,
    )
    event = finish_op(context, async_finish)
    if async_finish:
        return (views, scale_views), event
    return views, scale_views
