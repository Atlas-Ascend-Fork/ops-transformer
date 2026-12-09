# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MoonEP workspace（堆）布局：常量与区域公式（纯计算，无设备依赖）。

布局常量 + 分区基址/步长公式 +
LCM 对齐。kernel 编译期（prefetch_weight 的 _MoonepPrefetchPushKernel
``__init__``）与 host 视图/容量公式三方同源引用——本模块是布局契约的唯一真源；moonep_context 重导出全部符号（既有 import 面零变更）。
"""

from __future__ import annotations

import math
import warnings
from typing import NamedTuple

from cannbotdsl import dtypes

# 堆（workspace）内布局（字节偏移，均以 heap_base 为基址，32B 对齐）：
#   [0, HEAP_BASE)               到达槽区（per-sender epoch 哨兵，见 notify_slot_off）
#   [HEAP_BASE, PLAN_REGION_END) 元数据与同步标志区
#   [prefetch_weight_off(), ...) 权重视图（每组包含本地专家行与预取槽）
#   [reduce_stg_off(...), ...)   发布区之后的工作缓冲区
# 同步标志与工作缓冲区使用各自的固定基址。
# 各区域基址由下列函数按运行时形状计算，所有 rank 公式一致 → 结果一致。
NOTIFY_STRIDE = 64  # per-sender 到达槽步长（64B=1 cache line，950PR 定值）
MAX_E = 1024  # v1 支持的专家总数上限
MAX_R = 128  # 组内 rank 上限（128 卡适配；下列定宽区域随本常量放大）
HEAP_BASE = max(
    4096, MAX_R * NOTIFY_STRIDE
)  # 到达槽区上界：MAX_R 个 sender 槽不得侵入堆区
DEM_ALL_OFF = 0  # (MAX_R, MAX_E) int32：各 rank 本地计数交换区（512KB@R=128）
READY_OFF = MAX_R * MAX_E * 4  # (MAX_R,) int32：元数据就绪标志
BAR_FLAGS_OFF = READY_OFF + MAX_R * 4  # (MAX_R,) int32：rank 自旋同步屏障的 epoch flag
LAYOUT_TAIL_BYTES = 16384  # 区域尾部对齐余量（32B 对齐要求下取整页；含 MAX_R=128 双平面打包表 2×128×40B=10240B + 固定件 528B）
# prefetch 加权 push 块完成标志（本 rank 本地，按 block 号索引）：
# 块数至多 64 → 槽数 ≤ 64，占用尾部余量前 256B。每 peer 块区间的首块
# 等到本 peer 全部块置位后，才向对端写 per-sender 到达 flag
# （见 prefetch_weight_urma 加权 push 路径）。
PREFETCH_BLOCK_FLAGS_OFF = BAR_FLAGS_OFF + MAX_R * 4
# epoch 双槽（int64 × 2，本 rank 私有——epoch 消费 kernel 读当前槽、
# 固定角色块把下一调值预推进到配偶槽，地址 ^8 互转；见 moonep_epoch
# next_barrier_epoch 与 epoch_slot_advance）。落在 slice flags
# 64×4B=256B 设计区之外、PLAN_REGION_END 尾部余量之内。
EPOCH_OFF = PREFETCH_BLOCK_FLAGS_OFF + 256
# reduce 尾屏障折入块完成会合槽（本 rank 本地，按 block 号索引）：
# 块尾以 epoch+1 单调值 bypass 写己槽（陈旧轮值天然不满足会合判据，
# 免逐轮初始化）；会合块（块 0）只读轮询全部读块槽。槽 ≤ 64，占尾部
# 余量 epoch 双槽之后的 256B；槽 0 兼作尾屏障 flag WQE 的值源。
REDUCE_BLK_DONE_SLOTS = 64
REDUCE_BLK_DONE_OFF = EPOCH_OFF + 16
# 元数据与同步 flag 区总界：自 PREFETCH_BLOCK_FLAGS_OFF 起的
# LAYOUT_TAIL_BYTES 尾部余量承载块完成标志/epoch 双槽/块完成槽/打包
# 表全部固定 flag 区（模块级静态断言封死越界——布局演进新增 flag 区
# 耗尽余量时在 import 期报错，不得静默越界与后续区域写叠）。
PLAN_REGION_END = PREFETCH_BLOCK_FLAGS_OFF + LAYOUT_TAIL_BYTES
# URMA push kernel 的 SQE 不变字打包表（构造期一次写、push kernel 头一次
# MTE2 装载）：主平面 + mesh 平面各 (rank_size, 5) u64——行 = 原始 rank，
# 无连接行写零。两表合计 2×rank_size×5×8B 须容纳在尾部余量内（扣除
# 块完成标志/epoch 双槽/块完成槽）——上限由实际偏移推导，超限形态回
# 退 kernel 内逐 peer 打包路径（构造期守卫见 moonep_buffer）。
PACK_TABLE_MAIN_OFF = REDUCE_BLK_DONE_OFF + REDUCE_BLK_DONE_SLOTS * 4
# 上限 = 尾部余量几何推导与 MAX_R 取小（0b8d00fed 偏移推导公式；16384
# 余量下推导值为 198，由 MAX_R 封顶至 128——表容量全档覆盖 R ≤ MAX_R）
PACK_TABLE_MAX_RANKS = min(
    (PLAN_REGION_END - PACK_TABLE_MAIN_OFF) // (5 * 8 * 2), MAX_R
)


def pack_table_mesh_off(rank_size) -> int:
    """mesh 平面打包表基址（主平面表之后；偏移随 rank_size——全 rank
    公式一致）。"""
    return PACK_TABLE_MAIN_OFF + int(rank_size) * 5 * 8


def pack_table_region_end(rank_size) -> int:
    """两表合计上界（须 ≤ LAYOUT_TAIL_BYTES——超限由调用方守卫回退）。"""
    return pack_table_mesh_off(rank_size) + int(rank_size) * 5 * 8


# 尾部余量耗尽守卫：末区（打包表）末偏移不得超过 PLAN_REGION_END。
assert pack_table_region_end(PACK_TABLE_MAX_RANKS) <= PLAN_REGION_END, (
    "layout tail overflow: pack table region end exceeds PLAN_REGION_END"
)
WEIGHT_DTYPE = dtypes.bfloat16  # 权重发布区缺省 bf16（按构造 weight_dtype 参数化）
WEIGHT_BYTES = WEIGHT_DTYPE.bytes_for(1)  # 权重要素字节数缺省（bf16 = 2；uint8 = 1）
ROWS_PER_EXPERT = 2  # 每专家两行：前 epn 行真实权重，后 epn 行预取槽
# scale 行宽对齐（字节）：mxfp8 的 ue8m0 block scale 每行须为 32B 倍数
# （MVP-A 定档假设——不足时调用方 pad 到 ceil(Sg/32)*32，消费端按 padded 宽解）
SCALE_ALIGN_BYTES = 32
# ---------------------------------------------------------------------------
# reduce URMA 批路径形态（comm_model="CLOS_ONLY"）堆上界公式（纯计算）
# ---------------------------------------------------------------------------
_TABLE_STRIDE = (
    32  # reduce 直读控制面步长（基址表 4×u64，单 cache line——字内落地即整行落地）
)
_TABLE_RING = 4  # 基址表每轮槽数：第 r 轮表落 r%4 槽——对端最晚 3 轮后才覆写，
# 拉取侧轮次标记门（word0==epoch 精确等值）在对端领先时仍可终止且恒读整行
RING_HEAD_BYTES = (
    _TABLE_STRIDE
    * (
        MAX_R + _TABLE_RING
    )  # reduce 直读控制面：基址表环 + peer landing 槽，随 MAX_R 定容
)
URMA_MAX_BLOCKS = 64  # 共享 URMA 连接 jetty 上限（环预算按满块预留）
URMA_WQE_MERGE_K = 4  # WQE 合并段数（环槽数公式 (W+2K)×(R−1) 的 K）
# 加权 tile 分区字节权重倍率（kernel 侧区间扫描与 host 同源）。
# R=16 为 8P 当前成本结构标定（B15 阶段 1 真账 + 板上扫描：R=64 为 E
# 波 16P-era「热块 MTE2-bound」成本结构标定——热块边际成本已降后失准
# （真实热:空 tile 成本比 ~11-16:1），空行区间在 R=64 下堆成万级 tile
# 的遍历墙 pacer 块；R ∈ {8,16,32,64} 扫描，16 双档最优：MV0.2
# 1419→1123.9µs（−20.8%）/ MV1.0 1879→1353.6µs（−28.0%），全臂 hash
# 逐位锚——分区值不变性（行单写者 + 行内 tile 序不变）板上实证。
# 16P 复核（B17）：R64→R16 同配比 3.1471→2.6905ms（−14.5%）——R=16
# 双规模统一，无需规模派生。
REDUCE_WEIGHT_BYTES = 16
URMA_FOLD_STAGING_SLOTS = 3  # 折叠暂存槽数（pitch 上限公式的槽参）
_MAX_GROUPS_PAD = 3  # kernel 组槽上限（3 槽 pad——变宽组子区基址表长）
_URMA_UB_BYTES = 253952  # 折叠暂存 UB 预算（与 reduce 侧 UB 占用公式同源）
_URMA_CHUNK_UB_BF16 = 16384
_URMA_CHUNK_UB_FP32 = 8192


def _adaptive_cqe_window(rank_size: int) -> int:
    """发射领先窗 W（R 派生：R≤16→32 / R≤32→16 / R>32→8）。

    W=32 为 R≤16 板上标定最优（深窗保流水饱和）；大 R 下每 peer 的
    tile 数变小（同行集被更多 peer 分摊），深窗收益递减而环槽数
    (W+2K)×(R−1) 随 R 线性放大——降 W 以 1.5-2.3% 吞吐换 50-60% 环
    预算。环预算公式（urma_ring_budget）与 reduce 侧 spec 同源调用。
    """
    r = int(rank_size)
    if r <= 16:
        return 32
    if r <= 32:
        return 16
    return 8


def fold_chunk_limit(
    rank_size: int, grad_16bit: bool, staging_slots: int = URMA_FOLD_STAGING_SLOTS
) -> int:
    """消费段折叠形态的 chunk 上限（暂存槽 UB 预算的 2 的幂上限）。

    暂存区 S 槽 + seed 1 槽 + out 1 槽（16 位；fp32 三者与 acc 别名仅计
    1 槽）× grad dtype 字节 + acc fp32 4B。reduce host 的消费段折叠
    chunk 上限与环预算的 pitch 上限都经本函数推导（单一真源）。
    """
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
    """落点环预算（URMA 形态堆上界预留，满块口径）。

    域上界（``w_elems=None``，历史口径）：``budget(R) =
    URMA_MAX_BLOCKS × (W + 2K) × (R−1) × pitch_upper``。W 为发射领先
    窗（``_adaptive_cqe_window`` 随 R 三档：R≤16→32 / R≤32→16 /
    R>32→8——槽数随 R 线性增长，降 W 部分抵消）；K 为
    ``URMA_WQE_MERGE_K``（合并组覆盖/回绕裕量）；pitch_upper = 折叠
    chunk 上限 × grad 元素字节（16 位 16384×2B 与 fp32 8192×4B 同为
    32KB——预算与 dtype 无关）。满块预留，运行期环需求恒 ≤ 预算；
    R=128 时约 4 GiB/rank。

    ``w_elems`` 给定时按两规范形态（等宽 3 组 ``(w, w, w)``、W13 交织
    ``(2w, w)``）取单块环需求的最大者：变宽组单块需求 = 环槽数 ×
    Σ_g 组槽距（宽形状 W13 双组同到折叠上限时为等槽距单区；变宽档
    至多 1.5× 域上界槽距——超出域上界的形状按实值预留），并取与域
    上界的较大者（等宽形态与历史形状的预算不缩）。W13 形态行宽不可
    整除分块（窄奇行）时该形态不可用，跳过（reduce 首调按实形报错）。
    """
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
    """UB 分块粒度：整行单块（W<=ub_limit）或最大 2 的幂因子（保证整除、无尾块）。

    DSL 的 tile_slice 拒绝静态部分宽度尾块与超尺寸 tile，因此分块必须
    满足 W % chunk == 0。W=H*Hp（H=3584=2^9*7）必能命中；W 非 512 倍数且超
    上限时抛 ValueError。
    """
    if w_elems <= ub_limit_elems:
        return w_elems
    chunk = ub_limit_elems
    while chunk > 512 and w_elems % chunk != 0:
        chunk //= 2
    if w_elems % chunk != 0:
        raise ValueError(
            f"W={w_elems} has no power-of-two factor that divides it under the UB limit {ub_limit_elems}"
        )
    return chunk


class UrmaRingPlan(NamedTuple):
    """URMA 批路径 reduce 落点环布局（``urma_reduce_ring_plan`` 返回契约）。

    字段为 ``Buffer.__init__`` 构造期预校验与 ``reduce_grad`` spec 构造
    共用的派生结果；kernel 侧（reduce_grad_urma 的 ``_UrmaReduceAccKernel``
    ``__init__``——共享/PAIR 两形态单类分流）从 spec 内键字段
    （chunks/elem_bytes/rank_size/cqe_window）按同式派生——三方不一致
    即布局契约失配。
    """

    chunks: tuple  # 逐组归并 chunk（元素数，长度 = 组数）
    wqe_merge_k: int  # 生效合并段数（不可整除的形状降 1）
    slot_pitches: tuple  # 逐组槽距 = chunk × grad 元素字节
    ring_slots: int  # 环槽数（(W + 2K)×(R−1)；K=1 形态为 W×(R−1)）
    ring_pitch: int  # 最大槽距（字节）
    # 单块环需求（字节）：等宽组 = slots×pitch；变宽组 = slots×Σ_g pitch_g
    ring_need: int
    var_width: bool  # 变宽组（组间槽距不一致——按组环子区布局）
    grp_ring_off: tuple  # 组子区基址（块内字节偏移，3 槽 pad；等宽组恒 0）


def _urma_ring_derive(
    widths,
    rank_size: int,
    grad_16bit: bool,
    fold_staging_slots: int = URMA_FOLD_STAGING_SLOTS,
) -> UrmaRingPlan:
    """URMA 批路径 reduce 的 chunk 派生与落点环布局派生（无预算对账）。

    chunk 派生链：``pick_weight_chunk``（组行宽对折叠 chunk 上限取整行
    或最大 2 的幂因子）→ K 合并对齐（组 chunk 数须为合并段数 K 的倍数
    ——至多两步减半；任一组不可整除时降 K=1，可达 K 由形状 chunk 数的
    2 的幂次结构性决定，存在合并素材的组触发告警）。折叠
    chunk 上限经 ``fold_chunk_limit``（暂存槽 UB 预算公式）。

    落点环布局按槽距一致性二分：等宽组（全组 ``chunk×elem`` 一致）为
    块私有单区（步长 = 环槽数 × 最大槽距），槽序 = 块内全局贡献计数
    取模 × 统一槽距；变宽组（组间 chunk×elem 不一致——W13 交织等形
    态）为按组环子区（块私有区按组切互不重叠子区，组基 = 前缀和
    ``Σ S_ring×pitch_h``，步长 = ``Σ_g S_ring×pitch_g``），组内独立
    计数取模——组间碰撞构造性消除，组内 pitch 恒一致（回绕安全论证
    组内完整恢复）。

    静态校验（领先窗内任意两 tile 的 ``[slot×pitch, +chunk×elem×K)``
    区间两两不相交的充分条件，逐组核验）：组内回绕安全要求
    ``S_ring ≥ (W + K)×(R−1)``（发射领先消费 ≤ W 个 tile ⇒ 组内在飞
    计数 ≤ W×(R−1)；组首合并 span ≤ K×(R−1)；K=1 形态为边界等式
    ``W×(R−1)``——与等宽单区形态同一口径）；组间由子区互不重叠
    构造性消除。公式漂移触达即报错（正常形状恒过）。
    """
    widths = tuple(int(w) for w in widths)
    if not 2 <= len(widths) <= 3:
        raise ValueError(f"gradient group count must be 2 or 3, got {len(widths)}")
    grad_elem = 2 if grad_16bit else 4
    rank_size = int(rank_size)
    chunk_limit = fold_chunk_limit(
        rank_size, bool(grad_16bit), staging_slots=int(fold_staging_slots)
    )
    chunks = [pick_weight_chunk(w, chunk_limit) for w in widths]
    # K 合并对齐：组 chunk 数须为 K 的倍数（组槽布局与 tile 线性序对齐
    # 前提）；chunk 减半使 chunk 数翻倍——至多两步内可达整除。任一组在
    # chunk 对齐下限内不可整除时降 K=1：可达 K 由组宽的 2 的幂次结构性
    # 决定（窄行 chunk 数不足 K 无合并素材；512×奇数族 chunk 数为奇数
    # ——均为合法形状，不报错拦截），存在 chunk 数 ≥K 的组时告警
    # （合并收益受限可见，不静默）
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
    # 静态校验：组内回绕安全的充分条件（k=1 形态为边界等式——与等宽
    # 单区形态同一口径）
    margin_k = wqe_merge_k if wqe_merge_k >= 2 else 0
    min_slots = (window + margin_k) * max(rank_size - 1, 0)
    if ring_slots < min_slots:
        raise RuntimeError(
            f"landing ring slot count {ring_slots} is below the lead-window safety floor {min_slots}"
            f"(W={window}, K={wqe_merge_k}, R−1={max(rank_size - 1, 0)}"
            " — the ring slot count formula and the lead-window safety argument disagree)"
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
    """URMA 批路径 reduce 的落点环 host 侧单一真源（派生 + 预算对账）。

    派生见 ``_urma_ring_derive``（chunk 派生链 / 等宽单区 / 变宽组子区
    布局 / 领先窗区间不相交静态校验）；``Buffer.__init__`` 构造期预校
    验与 ``reduce_grad`` spec 构造同源调用——两侧派生不一致即布局契
    约失配。

    环预算对账：``budget_bytes`` 给定时校验单块环需求不超预算（缺省
    取 ``urma_ring_budget`` 域上界——域上界预留下正常不可达，触达即
    编译键与布局预算失配；调用方传入实际可用环区时为运行期硬校验）。

    Args:
        widths: 各梯度组行宽（元素数，长度 2 或 3）。
        rank_size: EP 组 rank 数。
        grad_16bit: 梯度为 16 位（bf16/fp16；fp32 传 False）。
        fold_staging_slots: 折叠暂存槽数（缺省 URMA_FOLD_STAGING_SLOTS，
            内部按 rank_size−1 收缩——与 reduce 侧同式）。
        budget_bytes: 环预算上限（字节；None 取域上界公式）。
    """
    plan = _urma_ring_derive(widths, rank_size, grad_16bit, fold_staging_slots)
    if budget_bytes is None:
        budget_bytes = urma_ring_budget(rank_size, 2 if grad_16bit else 4)
    if plan.ring_need > int(budget_bytes):
        raise RuntimeError(
            f"landing ring single-block need {plan.ring_slots} slots x "
            f"{plan.ring_pitch if not plan.var_width else plan.ring_need // plan.ring_slots}"
            f"B exceeds the available {int(budget_bytes)}B for the URMA-form landing ring — "
            "chunk derivation and the workspace ring budget disagree (please reserve the workspace per the Buffer construction basis)"
        )
    return plan


def prefetch_weight_off() -> int:
    """prefetch 权重发布区基址（紧随 plan 交换区）。"""
    return PLAN_REGION_END


def lcm_window_stride(epn: int, row_bytes) -> int:
    """行宽列表（字节）→ LCM 对齐的窗口步长（lcm_window_stride 唯一真源）。

    kernel 编译期（sizes×elem_bytes 折成行字节列表）与 host 视图/容量
    公式（widths/scale_widths 折行字节）都收敛到这里——两侧行字节列表
    相同则步长逐字节一致。
    """
    row_bytes = [int(row_bytes_i) for row_bytes_i in row_bytes]
    if not row_bytes or any(row_bytes_i <= 0 for row_bytes_i in row_bytes):
        # 防御深度：0 行宽会使 LCM 归零后除零（上游 E3/normalize_group_list
        # 已友好拦截，这里兜底把 ZeroDivisionError 变为指向根因的报错）
        raise ValueError(
            f"row-width list must be non-empty and positive, got {row_bytes}"
        )
    raw = sum(row_bytes) * ROWS_PER_EXPERT * int(epn)
    lcm = row_bytes[0]
    for row_bytes_i in row_bytes[1:]:
        lcm = lcm * row_bytes_i // math.gcd(lcm, row_bytes_i)
    return (raw + lcm - 1) // lcm * lcm


def window_stride_bytes(epn: int, widths, scale_widths, weight_bytes: int) -> int:
    """预取窗口步长（字节）——LCM 对齐（kernel/host 共用唯一公式）。

    原始步长 = (ΣWg×weight_bytes + ΣSg) × 2×epn；但 push kernel 的槽寻址
    ``dst = group_rows[g] + slot_row`` 以"本组一行字节宽"为单位（tile_slice
    坐标 = 瓦片序号），要求步长被每个组的行字节数整除。scale 组加入后原始
    步长一般不再满足（如交织 (1024,512)+scale (32,16)：原始 12672B 不被
    1024 整除）——向上取整到全部行宽的最小公倍数。代价 ≤ lcm-1 字节/窗口；
    kernel（编译期 __init__）与本侧（视图/容量公式）同式调用，逐字节一致
    （不一致即寻址错位）。
    """
    row_bytes = [int(w) * int(weight_bytes) for w in widths]
    row_bytes += [int(s) for s in (scale_widths or ())]
    return lcm_window_stride(epn, row_bytes)


def group_row_offsets(epn: int, row_bytes):
    """校验组前缀和可整除，返回每组起始行号。

    kernel 按“组起始行 + 槽内行号”寻址，要求每组前缀和与窗口步长都能被
    该组行字节数整除；不满足时在这里提前报错。
    """
    row_bytes = tuple(int(row_bytes_i) for row_bytes_i in row_bytes)
    window_bytes = lcm_window_stride(epn, row_bytes)
    group_rows = []
    base_bytes = 0
    for g, row_bytes_i in enumerate(row_bytes):
        if base_bytes % row_bytes_i or window_bytes % row_bytes_i:
            raise ValueError(
                f"group {g} row width {row_bytes_i}B cannot align with prefix {base_bytes}B / "
                f"window stride {window_bytes}B; please adjust that group's row width or epn"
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
    """权重发布区后的工作缓冲区基址（发布区按单窗口预留）。

    每组发布区是完整的 [2*epn, W] 权重视图（真实行 + 预取槽同址），
    组步长必须按整视图 2*epn*W*elem 字节计——按 epn*W 计会使组间重叠一半
    （组 g+1 起点压在组 g 的预取槽区正中）。

    等宽组传 ``w_elems``/``num_groups``；变宽组（如交织型 W13 宽 2W、
    down 宽 W）传 ``widths=(2W, W)``，总宽按各组件宽求和——交织两组与
    等宽三组字节数相同（2W + W = 3W）。``weight_bytes`` 为每组
    权重要素字节宽（bf16 2B / fp8 1B，进编译键）；``scale_widths`` 为
    各 scale 组行宽（字节——ue8m0 定宽 1B，mxfp8 形态传入；scale 组
    跟随同窗口的权重组之后前缀和排布，None = 无 scale 组）。
    """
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
    """pull 协议梯度副本区基址（紧随权重发布区，变宽组/scale 组同 reduce_stg_off）。

    梯度区为 [epn, Wg] × 组副本发布区——每 rank 只发布自己的
    副本行，owner 经远读拉取归并（无 R 维度、无并发写）；URMA
    形态不预留该副本区，堆上界由 reduce_urma_region_end 给出。
    """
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
    """URMA 形态（comm_model="CLOS_ONLY"）堆上界：副本发布区不预留。

    公共区（到达槽/plan 元数据/权重发布区单窗口步长）逐字节一致；
    副本发布区替换为 reduce 直读控制面（``RING_HEAD_BYTES``, 基址表 +
    peer landing 槽）+ 落点环预算（``urma_ring_budget``——按两规范形态
    最坏单块需求预留，变宽组按组子区合计；运行期环需求恒 ≤ 预算）。
    ``copy_off = grad_slot_off(...)`` 与 ``ring_off = copy_off +
    RING_HEAD_BYTES`` 公式不变（全 rank 偏移一致性不受影响）。
    """
    window_off = grad_slot_off(
        epn,
        w_elems,
        num_groups,
        widths=widths,
        scale_widths=scale_widths,
        weight_bytes=weight_bytes,
    )
    # 环预算的形态基宽：等宽形态即组宽；变宽组传 widths 时取最窄组
    # （W13 (2w, w) 的窄组 w——两规范形态由该基宽派生）
    if widths is not None:
        w_base = min(int(w) for w in widths)
    else:
        w_base = int(w_elems)
    budget = urma_ring_budget(
        rank_size, grad_bytes_per_elem, w_elems=w_base if w_base > 0 else None
    )
    return window_off + RING_HEAD_BYTES + budget + LAYOUT_TAIL_BYTES
