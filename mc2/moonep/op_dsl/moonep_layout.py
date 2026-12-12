# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MoonEP workspace 布局：区域常量、偏移与步长公式（纯计算）。

本模块是布局契约的唯一真源：kernel 编译期、host 视图与容量计算调用
同一组公式，保证全 rank 以及 host/kernel 的偏移逐字节一致。

workspace 依次为：到达槽区、元数据/同步 flag 区、权重发布窗口、
梯度副本区或 reduce 直读控制区。槽步长按各行宽的 LCM 对齐，满足
kernel 的「组起始行 + 槽内行号」寻址整除要求。调整常量时必须保证
尾部固定区仍落在既有余量内（import 期静态校验）。
"""

from __future__ import annotations

import math
import warnings
from typing import NamedTuple

from cannbotdsl import dtypes

from _moonep_errors import _moonep_error

# workspace 内布局（相对 heap 基址、32B 对齐）：
#   [0, HEAP_BASE)               到达槽区（per-sender epoch 哨兵）
#   [HEAP_BASE, PLAN_REGION_END) 元数据、同步标志与固定 flag 区
#   [prefetch_weight_off(), ...) 权重/scale 发布区
NOTIFY_STRIDE = 64  # per-sender 到达槽步长：64B = 1 条 cache line
MAX_E = 1024
MAX_R = 128
# 每 peer 的 SQE 不变字个数：word1、eid_l、eid_h、token_value、rmt_base。
_URMA_PACK_WORDS = 8
HEAP_BASE = max(
    4096, MAX_R * NOTIFY_STRIDE
)  # 到达槽区上界：MAX_R 个 sender 槽不得侵入堆区
DEM_ALL_OFF = 0
READY_OFF = MAX_R * MAX_E * 4
BAR_FLAGS_OFF = READY_OFF + MAX_R * 4
LAYOUT_TAIL_BYTES = 17408  # 尾部余量：承载全部固定 flag 区与打包表（128 rank 双表）
PREFETCH_BLOCK_FLAGS_OFF = BAR_FLAGS_OFF + MAX_R * 4
# epoch 双槽：本 rank 私有，消费侧读当前槽，block 0 预推进配偶槽。
EPOCH_OFF = PREFETCH_BLOCK_FLAGS_OFF + 256
# reduce 块完成会合槽：块尾写 epoch+1，会合块轮询收齐（陈旧轮值不满足判据）。
REDUCE_BLK_DONE_SLOTS = 64
REDUCE_BLK_DONE_OFF = EPOCH_OFF + 16
# 固定 flag 区总界：新增固定区必须仍落在 LAYOUT_TAIL_BYTES 内，越界在 import 期报错。
PLAN_REGION_END = PREFETCH_BLOCK_FLAGS_OFF + LAYOUT_TAIL_BYTES
PACK_TABLE_MAIN_OFF = REDUCE_BLK_DONE_OFF + REDUCE_BLK_DONE_SLOTS * 4
# 打包表行数上限：取尾部余量可容纳值与 MAX_R 的较小者，保证表不越界。
PACK_TABLE_MAX_RANKS = min(
    (PLAN_REGION_END - PACK_TABLE_MAIN_OFF) // (_URMA_PACK_WORDS * 8 * 2), MAX_R
)


def pack_table_mesh_off(rank_size) -> int:
    """mesh 平面打包表基址（主平面表之后；偏移随 rank_size——全 rank"""
    return PACK_TABLE_MAIN_OFF + int(rank_size) * _URMA_PACK_WORDS * 8


def pack_table_region_end(rank_size) -> int:
    """两表合计上界（须 ≤ LAYOUT_TAIL_BYTES——超限由调用方守卫回退）。"""
    return pack_table_mesh_off(rank_size) + int(rank_size) * _URMA_PACK_WORDS * 8


# 末区（打包表）不得越过 PLAN_REGION_END，否则会与后续区域写叠。
if pack_table_region_end(PACK_TABLE_MAX_RANKS) > PLAN_REGION_END:
    raise RuntimeError(
        _moonep_error(
            "Layout tail overflow: the pack-table region end exceeds "
            f"PLAN_REGION_END ({pack_table_region_end(PACK_TABLE_MAX_RANKS)} > "
            f"{PLAN_REGION_END})",
            "Keep LAYOUT_TAIL_BYTES and the pack-table offsets in sync when "
            "changing the layout constants",
        )
    )
WEIGHT_DTYPE = dtypes.bfloat16
WEIGHT_BYTES = WEIGHT_DTYPE.bytes_for(1)
ROWS_PER_EXPERT = 2
# mxfp8 的 ue8m0 scale 行宽须为 32B 倍数，不足时由调用方 pad，消费端按补齐宽度解析。
SCALE_ALIGN_BYTES = 32
_TABLE_STRIDE = 32  # reduce 直读基址表步长：4×u64 = 单 cache line
# 基址表按 r%4 落槽，对端至少 3 轮后才覆写；拉取侧用 word0==epoch 判整行到达。
_TABLE_RING = 4
RING_HEAD_BYTES = (
    _TABLE_STRIDE * (MAX_R + _TABLE_RING)  # 直读控制面：基址表环 + peer landing 槽
)
URMA_MAX_BLOCKS = 64  # 共享 URMA 连接 jetty 上限（环预算按满块预留）
URMA_WQE_MERGE_K = 4  # WQE 合并段数 K（环槽数公式 (W+2K)×(R−1)）
# 加权分区字节权重：R=16 为多档板上扫描的最优值，改动需重新标定。
REDUCE_WEIGHT_BYTES = 16
URMA_FOLD_STAGING_SLOTS = 3
_MAX_GROUPS_PAD = 3
_URMA_UB_BYTES = 253952  # 折叠暂存 UB 预算
_URMA_CHUNK_UB_BF16 = 16384
_URMA_CHUNK_UB_FP32 = 8192


def _adaptive_cqe_window(rank_size: int) -> int:
    """发射领先窗 W（R 派生：R≤16→32 / R≤32→16 / R>32→8）。"""
    r = int(rank_size)
    if r <= 16:
        return 32
    if r <= 32:
        return 16
    return 8


def fold_chunk_limit(
    rank_size: int, grad_16bit: bool, staging_slots: int = URMA_FOLD_STAGING_SLOTS
) -> int:
    """消费段折叠形态的 chunk 上限（暂存槽 UB 预算的 2 的幂上限）。"""
    if int(staging_slots) >= 1:
        slots = min(int(staging_slots), max(int(rank_size) - 1, 1))
    else:
        slots = max(int(rank_size) - 1, 1)
    if grad_16bit:
        bytes_per_element = 2 * (slots + 2) + 4
    else:
        bytes_per_element = 4 * (slots + 1)
    power = 1 << ((_URMA_UB_BYTES // bytes_per_element).bit_length() - 1)
    base_limit = _URMA_CHUNK_UB_BF16 if grad_16bit else _URMA_CHUNK_UB_FP32
    return min(base_limit, power)


def urma_ring_budget(
    rank_size: int, grad_bytes_per_elem: int = 2, *, w_elems: int | None = None
) -> int:
    """落点环预算（URMA 形态堆上界预留，满块口径）。"""
    grad_16bit = int(grad_bytes_per_elem) == 2
    pitch_upper = fold_chunk_limit(rank_size, grad_16bit) * int(grad_bytes_per_elem)
    ring_slots = (_adaptive_cqe_window(rank_size) + 2 * URMA_WQE_MERGE_K) * (
        int(rank_size) - 1
    )
    domain = URMA_MAX_BLOCKS * ring_slots * pitch_upper
    if w_elems is None:
        return domain
    w_base = int(w_elems)
    worst = domain
    for widths in ((w_base, w_base, w_base), (2 * w_base, w_base)):
        try:
            plan = _urma_ring_derive(widths, rank_size, grad_16bit)
        except ValueError:
            continue
        worst = max(worst, URMA_MAX_BLOCKS * plan.ring_need)
    return worst


def pick_weight_chunk(w_elems: int, ub_limit_elems: int) -> int:
    """UB 分块粒度：整行单块（W<=ub_limit）或最大 2 的幂因子（保证整除、无尾块）。"""
    if w_elems <= ub_limit_elems:
        return w_elems
    chunk = ub_limit_elems
    while chunk > 512 and w_elems % chunk != 0:
        chunk //= 2
    if w_elems % chunk != 0:
        raise ValueError(
            _moonep_error(
                f"the row width {w_elems} cannot be split into power-of-two "
                f"chunks within the on-chip memory limit {ub_limit_elems}",
                "Choose W (H x Hp) with a power-of-two factor no larger than the UB limit, or pick a shape whose row width is a multiple of 512",
            ),
        )
    return chunk


class UrmaRingPlan(NamedTuple):
    chunks: tuple
    wqe_merge_k: int  # 生效合并段数（形状不可整除时降为 1）
    slot_pitches: tuple
    ring_slots: int  # 环槽数 (W+2K)×(R−1)；K=1 时为 W×(R−1)
    ring_pitch: int
    ring_need: int
    var_width: bool  # 变宽组按组划分环子区，避免组间槽距冲突
    grp_ring_off: tuple  # 变宽组子区基址；等宽组恒 0


def _urma_ring_derive(
    widths,
    rank_size: int,
    grad_16bit: bool,
    fold_staging_slots: int = URMA_FOLD_STAGING_SLOTS,
) -> UrmaRingPlan:
    """URMA 批路径 reduce 的 chunk 派生与落点环布局派生（无预算对账）。"""
    widths = tuple(int(w) for w in widths)
    if not 2 <= len(widths) <= 3:
        raise ValueError(
            _moonep_error(
                f"local_grads must contain 2 or 3 tensors, got {len(widths)}",
                "Pass local_gate_grad/local_up_grad/local_down_grad, or "
                "local_gate_up_grad/local_down_grad",
            ),
        )
    grad_elem = 2 if grad_16bit else 4
    rank_size = int(rank_size)
    chunk_limit = fold_chunk_limit(
        rank_size, bool(grad_16bit), staging_slots=int(fold_staging_slots)
    )
    chunks = [pick_weight_chunk(w, chunk_limit) for w in widths]
    # 组 chunk 数须为 K 的倍数才能合并发射；对齐下限内仍不整除时降为 K=1，
    # 此时合并收益不可达，对仍具备合并素材的形状发告警而不是静默降级。
    wqe_merge_k = URMA_WQE_MERGE_K
    adjusted = []
    mergeable = True
    for g, w in enumerate(widths):
        c = chunks[g]
        while (w // c) % wqe_merge_k and c > 512:
            c //= 2
        if (w // c) % wqe_merge_k:
            mergeable = False
            break
        adjusted.append(c)
    if mergeable:
        chunks = adjusted
    else:
        wqe_merge_k = 1
        if any(w // c >= URMA_WQE_MERGE_K for w, c in zip(widths, chunks)):
            warnings.warn(
                f"group widths {widths} cannot divide K="
                f"{URMA_WQE_MERGE_K} within the chunk alignment floor, "
                "falling back to K=1 transfer (the merge benefit is unreachable "
                "for this shape — a structural limit of the power-of-two chunk count)",
                stacklevel=2,
            )
    slot_pitches = tuple(c * grad_elem for c in chunks)
    window = _adaptive_cqe_window(rank_size)
    if wqe_merge_k >= 2:
        window_slots = window + 2 * wqe_merge_k
    else:
        window_slots = window
    ring_slots = window_slots * max(rank_size - 1, 0)
    var_width = len(set(slot_pitches)) > 1
    # 环槽数必须覆盖领先窗内的在飞 tile，否则旧槽会被新 tile 覆盖；
    # K=1 形态是边界等式，公式漂移会在这里报错。
    margin_k = wqe_merge_k if wqe_merge_k >= 2 else 0
    min_slots = (window + margin_k) * max(rank_size - 1, 0)
    if ring_slots < min_slots:
        raise RuntimeError(
            _moonep_error(
                "The internal reduce ring configuration is inconsistent for this "
                "shape (the configured ring is smaller than the safety minimum)",
                "Unset MOONEP_REDUCE_LANDING_K (or set it to 0) and retry",
            ),
        )
    pitches3 = slot_pitches + (slot_pitches[-1],) * (3 - len(slot_pitches))
    if var_width:
        grp_ring_off = []
        grp_off = 0
        for pitch_g in pitches3:
            grp_ring_off.append(grp_off)
            grp_off += ring_slots * pitch_g
        grp_ring_off = tuple(grp_ring_off)
        ring_need = ring_slots * sum(slot_pitches)
    else:
        grp_ring_off = (0,) * _MAX_GROUPS_PAD
        ring_need = ring_slots * max(slot_pitches)
    return UrmaRingPlan(
        chunks=tuple(chunks),
        wqe_merge_k=wqe_merge_k,
        slot_pitches=slot_pitches,
        ring_slots=ring_slots,
        ring_pitch=max(slot_pitches),
        ring_need=ring_need,
        var_width=var_width,
        grp_ring_off=grp_ring_off,
    )


def urma_reduce_ring_plan(
    widths,
    rank_size: int,
    grad_16bit: bool,
    fold_staging_slots: int = URMA_FOLD_STAGING_SLOTS,
    *,
    budget_bytes: int | None = None,
) -> UrmaRingPlan:
    """URMA 批路径 reduce 的落点环 host 侧单一真源（派生 + 预算对账）。"""
    plan = _urma_ring_derive(widths, rank_size, grad_16bit, fold_staging_slots)
    if budget_bytes is None:
        budget_bytes = urma_ring_budget(rank_size, 2 if grad_16bit else 4)
    if plan.ring_need > int(budget_bytes):
        raise RuntimeError(
            _moonep_error(
                f"MOONEP_REDUCE_LANDING_K is too large for this shape: the ring "
                f"needs {plan.ring_need} B but only {int(budget_bytes)} B is "
                "reserved",
                "Unset MOONEP_REDUCE_LANDING_K (or set it to 0), or reduce H/Hp",
            ),
        )
    return plan


def prefetch_weight_off() -> int:
    """prefetch 权重发布区基址（紧随 plan 交换区）。"""
    return PLAN_REGION_END


def lcm_window_stride(epn: int, row_bytes) -> int:
    """行宽列表（字节）→ LCM 对齐的窗口步长（lcm_window_stride 唯一真源）。"""
    row_bytes = [int(row_bytes_i) for row_bytes_i in row_bytes]
    if not row_bytes or any(row_bytes_i <= 0 for row_bytes_i in row_bytes):
        # 行宽为 0 会让 LCM 归零并触发除零；这里提前报错，把异常指向调用方参数。
        raise ValueError(
            _moonep_error(
                f"row-width list must be non-empty and positive, got {row_bytes}",
                "Check the group tensor shapes used to derive row widths; empty or zero-width groups are not supported",
            ),
        )
    raw = sum(row_bytes) * ROWS_PER_EXPERT * int(epn)
    lcm = row_bytes[0]
    for row_bytes_i in row_bytes[1:]:
        lcm = lcm * row_bytes_i // math.gcd(lcm, row_bytes_i)
    return (raw + lcm - 1) // lcm * lcm


def window_stride_bytes(epn: int, widths, scale_widths, weight_bytes: int) -> int:
    """预取窗口步长（字节）——LCM 对齐（kernel/host 共用唯一公式）。"""
    row_bytes = [int(w) * int(weight_bytes) for w in widths]
    row_bytes += [int(s) for s in (scale_widths or ())]
    return lcm_window_stride(epn, row_bytes)


def group_row_offsets(epn: int, row_bytes):
    """校验组前缀和可整除，返回每组起始行号。"""
    row_bytes = tuple(int(row_bytes_i) for row_bytes_i in row_bytes)
    window_bytes = lcm_window_stride(epn, row_bytes)
    group_rows = []
    base_bytes = 0
    for g, row_bytes_i in enumerate(row_bytes):
        if base_bytes % row_bytes_i or window_bytes % row_bytes_i:
            raise ValueError(
                _moonep_error(
                    f"the row widths of the tensors you passed cannot be laid "
                    f"out together: the tensor at position {g + 1} in your "
                    f"input list has row width {row_bytes_i} B, "
                    f"which does not divide the required stride {window_bytes} B",
                    "Use input tensors whose flattened row widths divide each "
                    "other cleanly (for example gate/up/down with the same "
                    "width); adjusting H and Hp usually resolves it",
                ),
            )
        group_rows.append(base_bytes // row_bytes_i)
        base_bytes += row_bytes_i * ROWS_PER_EXPERT * int(epn)
    return tuple(group_rows)


def reduce_stg_off(
    epn: int,
    w_elems: int = 0,
    num_groups: int = 1,
    *,
    widths=None,
    scale_widths=None,
    weight_bytes: int = WEIGHT_BYTES,
) -> int:
    """权重发布区后的工作缓冲区基址（发布区按单窗口预留）。"""
    if widths is None:
        widths = (int(w_elems),) * int(num_groups)
    return prefetch_weight_off() + window_stride_bytes(
        epn, widths, scale_widths, weight_bytes
    )


def grad_slot_off(
    epn: int,
    w_elems: int = 0,
    num_groups: int = 1,
    *,
    widths=None,
    scale_widths=None,
    weight_bytes: int = WEIGHT_BYTES,
) -> int:
    """pull 协议梯度副本区基址（紧随权重发布区，变宽组/scale 组同 reduce_stg_off）。"""
    return reduce_stg_off(
        epn,
        w_elems,
        num_groups,
        widths=widths,
        scale_widths=scale_widths,
        weight_bytes=weight_bytes,
    )


def reduce_urma_region_end(
    epn: int,
    w_elems: int = 0,
    num_groups: int = 1,
    grad_bytes_per_elem: int = 2,
    rank_size: int = 1,
    *,
    widths=None,
    scale_widths=None,
    weight_bytes: int = WEIGHT_BYTES,
) -> int:
    """URMA 形态（comm_model="CLOS_ONLY"）堆上界：副本发布区不预留。"""
    window_off = grad_slot_off(
        epn,
        w_elems,
        num_groups,
        widths=widths,
        scale_widths=scale_widths,
        weight_bytes=weight_bytes,
    )
    # 环预算按组宽派生：等宽形态直接用组宽，变宽形态取最窄组
    # （W13 的 w），两种标准形态都由这个基宽推出。
    if widths is not None:
        w_base = min(int(w) for w in widths)
    else:
        w_base = int(w_elems)
    budget = urma_ring_budget(
        rank_size, grad_bytes_per_elem, w_elems=w_base if w_base > 0 else None
    )
    return window_off + RING_HEAD_BYTES + budget + LAYOUT_TAIL_BYTES
