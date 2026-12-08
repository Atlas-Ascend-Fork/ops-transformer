# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

"""MoonEP expert-grad reduce：契约归一化、编译键与传输派发。

owner 直累 reduce_grad：副本梯度归并回 home（full-dW 直入形态）。
kernel 实现按传输拆分（``reduce_grad_urma.py``，``@kernel`` 元类不支持
子类化故各传输独立副本）；本模块持有：

- ``[2*epn, Wg]`` 梯度契约归一化（``_normalize_grad_views``）与编译键
  （``_ReduceSpec``）；
- ``reduce_grad`` 入口：按 ``context.comm_model``（构造期绑定的通信
  模型）派发 kernel program 并维护调用序守卫；URMA 路径缺省
  issue-lead-window 软件流水（W 按 R 自适应 32/16/8），tile 分区
  bounds 按 etc 键缓存；
- URMA 形态（comm_model="URMA"：共享单连接多 jetty 批路径、
  blocks=N 多块归并；comm_model="URMA_PAIR"（含共享建连被端点一致
  性拒绝时建连层的拓扑自适应降级）：per-pair 连接族批路径——确定性
  归并序与共享形态逐位同构，队列面见 ``reduce_grad_urma.py`` 模块
  文档）：加权 tile 分区（host 等负载切连续区间，kernel
  tile 单写者）+ 落点环（每笔贡献读落块私有环槽区——槽数
  (W+2K)×(rank_size−1)、发射领先窗内槽随消费回收，发射-消费解耦，
  消费按 t 序滞后门询，累加序不变；等宽组为块私有单区（全局贡献
  计数取模 × 统一槽距），变宽组（组间 chunk×elem 槽距不一致——W13
  交织等）为按组环子区（组内独立计数取模，组间子区互不重叠）；环
  区复用 URMA 免拷贝形态下空闲的副本区段，块数按环区预算收缩——
  只改 tile→块归属）+ CQE 批到达证明（tile 边界 NOP 盖帽 + 单次
  flush + 批覆盖 drain 的 1 个 CQE 替代逐槽哨兵门）+ 发射领先窗 W
  （发射侧领先消费 W 个 tile 连续推进、drain 后置到消费边界、环槽
  按贡献计数取模分配随消费回收——读通信被消费计算掩盖，稳态吞吐 =
  max(通信, 消费)）+ 空 tile 整段跳过（n_valid=0 的 tile 不
  seed/消费/写回——home 行无远端贡献，本地值即终值，逐位等价）+
  消费段折叠（拉贡献 MTE2 全量前置 + 寄存器驻留单遍累加，暂存槽数
  收缩、贡献数超槽走批次接力——加法序不变）+ WQE 合并（同行同
  peer 的连续 tile 贡献并单笔 URMA 读）。形态常量（加权/环槽数/
  领先窗/槽深/合并段数等）为模块内固定值，随批路径整体生效。

本模块要求：E%R==0；grad_view 为 [2*epn, W]（home 段 + 副本段，行序与
prefetch 视图一致）。

``local_grads`` 为 2 或 3 组 ``[2*epn, Wg]`` 张量——GMM 对全量（home+副本）
权重视图反传的原生形态，行序与 prefetch 视图一致（前 epn 行 home 种子、
后 epn 行副本 dW）。组数/各组行宽从张量解析；dtype 须与构造定型值一致
（交织型传 ``[2*epn, 2W] + [2*epn, W]``）；对外仅导出 ``reduce_grad``。
"""

__all__ = ["reduce_grad"]

from typing import NamedTuple

import torch
from cannbotdsl import dtypes
from cannbotdsl.lang.constexpr import range_constexpr
from cannbotdsl.lang.jit import jit
from moonep_context import (
    BAR_FLAGS_OFF,
    HEAP_BASE,
    LAYOUT_TAIL_BYTES,
    check_heap_capacity,
    finish_op,
    grad_slot_off,
    next_barrier_epoch,
    normalize_group_list,
    pick_weight_chunk,
    resident_blocks,
    sync_transport_stream,
    urma_ring_budget,
)
from moonep_layout import (  # noqa: F401
    _TABLE_STRIDE,
    RING_HEAD_BYTES as _RING_HEAD_BYTES,
    URMA_FOLD_STAGING_SLOTS as _FOLD_STAGING_SLOTS,
    URMA_WQE_MERGE_K as _WQE_MERGE_K,
    _adaptive_cqe_window,
    urma_reduce_ring_plan,
)
from moonep_context import sym_barrier
from moonep_layout import MAX_R
from moonep_comm import (
    check_urma_block_limit,
    tensor_address,
)

# _VL：fp32 归并步进（vf 寄存器 256B//4 = 64）。
_VL = 64
_MAX_GRAD_GROUPS = 3  # 梯度组槽上限（kernel 入口固定 3 张量槽，ngroups 裁剪）

# merge UB 预算：ub_row（grad dtype chunk）+ ub_acc（fp32 chunk）≤ ~96KB
_CHUNK_UB_LIMIT_BF16 = 16384
_CHUNK_UB_LIMIT_FP32 = 8192
_HEADER_BARRIER_CAP = 64  # 头部屏障/读块上限（950PR vector_core_num 满额）
_UB_BYTES = 253952

# —— URMA 批路径形态（板上验证的生产形态，随批路径整体生效）——
# 加权 tile 分区的拉取字节权重（weight = n_valid×R + 1）：host 按权重
# 切等负载连续 tile 区间，kernel 侧行单写者放宽为 tile 单写者；R 为
# 单贡献拉取成本相对空 tile 遍历成本的倍率——热 tile 的消费成本由
# MTE2 拉取字节主导（vf 折叠可忽略），按字节定标使热 tile 摊到全部块。
# R = 64 为形状标定常数（16P/8P 双规模板上扫描定值；R 过大使热行切
# 更多块，per-block 的 peer 元数据重建开销反吃收益）
_WEIGHT_BYTES = 64


def _acc_depth(rank_size):
    """rank 组的流水深度（固定 16；残留编译键字段——URMA kernel 不读取）。"""
    return 16


def _acc_chunk_limit(depth, grad_16bit):
    """深度感知 UB 预算内最大的 2 的幂 chunk。"""
    bytes_per_element = 2 * depth + 8 if grad_16bit else 4 * (depth + 1)
    power = 1 << ((_UB_BYTES // bytes_per_element).bit_length() - 1)
    base_limit = _CHUNK_UB_LIMIT_BF16 if grad_16bit else _CHUNK_UB_LIMIT_FP32
    return min(base_limit, power)


def _normalize_grad_views(context, local_grads, epn):
    """归一化 full-dW 组列表并推导 (groups, widths, dtype)。

    契约：每组 ``[2*epn, Wg]`` 或任意尾维 ``[2*epn, ...]``（连续——内部
    展平为 [2*epn, Wg]）；行序与 prefetch 视图一致（前 epn 行 home 种子、
    后 epn 行副本 dW）。组数 2 或 3、各组行宽可不同；返回
    (flat_views, widths, grad_bf16, grad_fp16)。
    """
    local_grads, widths = normalize_group_list(context, local_grads, "reduce_grad")
    grad_dtype = local_grads[0].dtype
    if grad_dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(
            f"local_grads must be fp32/bf16/fp16 (16-bit halves the transfer, "
            f"fp32 accumulation during merge preserves precision, write-back "
            f"in original dtype), got {grad_dtype}"
        )
    frozen = getattr(context, "grad_dtype", None)
    if frozen is not None and frozen != grad_dtype:
        raise TypeError(
            f"local_grads dtype does not match the construction-time fixed "
            f"value (fixed {frozen}, this call {grad_dtype})"
            "—the gradient receive region is reserved by the fixed dtype "
            "(fp32 is 2× bf16), so it cannot drift at runtime; please "
            "rebuild with grad_dtype=... or convert local_grads"
        )
    flats = []
    for g, t in enumerate(local_grads):
        if t.dtype != grad_dtype:
            raise TypeError("dtype must be consistent across gradient groups")
        if int(t.shape[0]) != 2 * int(epn):
            raise ValueError(
                f"Group {g} row count must be 2*epn={2 * int(epn)} (full-dW "
                f"form: first epn rows home seeds, last epn rows replica dW — "
                f"same order as the prefetch weight views), got {tuple(t.shape)}"
            )
        if not t.is_contiguous():
            raise ValueError(f"Group {g} must be contiguous (flattening precondition)")
        flats.append(t.reshape(2 * int(epn), widths[g]))
    return flats, widths, grad_dtype == torch.bfloat16, grad_dtype == torch.float16


def _grad_region_params(context):
    """(scale_widths, weight_bytes)——梯度接收区基址的两个布局参数。"""
    scale_widths = getattr(context, "layout_scale_widths", None) or None
    weight_dtype = getattr(context, "weight_dtype", None)
    if weight_dtype is None:
        weight_bytes = 2
    else:
        weight_bytes = int(weight_dtype.itemsize)  # bf16/fp16=2, fp8=1
    return scale_widths, weight_bytes


class _ReduceSpec(NamedTuple):
    """reduce 直累 kernel 编译键（副本区偏移 copy_off）。

    键空间为纯形状/布局/传输维：epn/sizes/elem_bytes/ngroups/copy_off/
    chunks/rank_size/grad dtype/blocks + transport（comm_model 键位）/
    ring_off/depth + URMA 形态参数 cqe_window（R 派生）/fold_staging_
    slots（=3，host 按 rank 收缩）——形态开关已全部烘焙为常量。
    """

    epn: int
    sizes: tuple  # 3 槽行宽
    elem_bytes: tuple  # 3 槽要素字节宽
    ngroups: int
    copy_off: int  # 副本区基址（[epn, Wg]——无 R 维度）
    chunks: tuple  # 逐组归并 chunk
    rank_size: int
    grad_bf16: bool
    grad_fp16: bool  # fp16 梯度（16 位路径与 bf16 同构，dtype 三选一）
    blocks: int
    transport: str  # 通信模型（comm_model 键位）
    ring_off: int = 0  # 落点环基址（副本区内偏移；URMA 形态消费）
    depth: int = (
        3  # 残留流水环槽深编译键字段（运行期 16 经 _acc_depth；kernel 体不读取）
    )
    cqe_window: int = 0  # 发射领先窗 W（URMA 形态 R 派生；其他 0）
    fold_staging_slots: int = 0  # 折叠暂存槽数（URMA 形态 3 按 rank 收缩；其他 0）


def _get_acc_program(spec):
    """按 spec.transport 派发到 URMA program 缓存（锁内原子烘焙）。"""
    from reduce_grad_urma import (
        get_urma_program,
    )  # 延迟导入防环

    return get_urma_program(spec)


def _weighted_block_bounds(etc_inv, epn, blocks, tiles_per_row):
    """Build static tile boundaries weighted by each row's remote peer count.

    字节权重模型（``n_valid×R + 1``，R = ``_WEIGHT_BYTES``）：热 tile 的
    消费成本由 MTE2 拉取字节主导（每贡献一笔全 chunk 读），空 tile 仅
    承担遍历跳过开销；R 为单贡献拉取相对空遍历的成本倍率，使热 tile
    均摊到全部块（分区仅改 tile→块归属，行单写者与元素加法序不变——
    逐位等价）。

    ``tiles_per_row`` 为整行 tile 数（3 组合计）；边界在行内任意 tile 位
    置切割（``rows×tiles_per_row + 行内偏移``）。
    """
    device = etc_inv.device
    n_valid = (etc_inv >= 0).sum(dim=1).to(torch.int64)
    weights = n_valid * _WEIGHT_BYTES + 1
    prefix = torch.cumsum(weights, dim=0)
    workload = prefix * int(tiles_per_row)
    total = workload[-1]
    targets = (
        torch.arange(blocks + 1, device=device, dtype=torch.int64) * total // blocks
    )
    rows = torch.searchsorted(workload, targets, right=True)
    safe_rows = rows.clamp_max(epn - 1)
    padded_prefix = torch.cat(
        (torch.zeros(1, dtype=torch.int64, device=device), prefix)
    )
    base = padded_prefix[rows] * int(tiles_per_row)
    offsets = (targets - base) // weights[safe_rows]
    return (rows * int(tiles_per_row) + offsets).to(torch.int32)


def reduce_grad(
    context,
    experts_to_copy,
    local_grads,
    epn,
    *,
    async_finish=False,
):
    """owner 直累 reduce_grad：副本梯度归并回 home（full-dW 直入形态）。

    ``local_grads`` 为 2 或 3 组 ``[2*epn, Wg]`` 张量——GMM 对全量
    （home+副本）权重视图反传的原生形态，行序与 prefetch 视图一致（前
    epn 行 home 种子、后 epn 行副本 dW）。组数/各组行宽从张量解析；
    dtype 须与构造定型值一致（交织型传 ``[2*epn, 2W] + [2*epn, W]``）。

    梯度搬运（owner 直累协议，URMA 传输）：发送侧
    免拷贝（``[epn, 2epn)`` 贡献段原位），owner 经基址表以 URMA Read
    直读对端张量（R ≤ MAX_R）；URMA 形态内
    落点环：贡献读落副本区空闲段的独立环槽（槽互异解锁块内在飞），
    块数按环区预算收缩。owner 侧
    单 kernel 远读 → UB 流水环 → fp32 累加直写 home 段（原位）。

    Args:
        local_grads: list/tuple，每组 ``[2*epn, Wg]`` 连续张量（fp32/bf16，
                     全组同 dtype，与构造 grad_dtype 定型值一致）。
        async_finish: False（缺省）阻塞到全组归并完成（返回 event=None）；
                     True 返回发起流 torch.npu.Event（wait_event 汇合后读
                     归并结果）。

    Returns:
        变长返回：``async_finish=False``（缺省）只返回
        ``home_views`` 单组视图元组；``async_finish=True`` 返回
        ``(home_views, event)``。``home_views`` 为各组归并结果的
        ``[epn, Wg]`` 视图（与输入张量同存储——原位归并的直接读柄，归并
        完成后即全量 dW）；``event`` 同步模式为 None、异步为发起流事件。
    """
    # 归一化 + 行数/宽度/dtype/调用序守卫（组数与行宽从张量解析）。
    local_grads, widths, grad_bf16, grad_fp16 = _normalize_grad_views(
        context, local_grads, epn
    )

    elem_bytes = 2 if (grad_bf16 or grad_fp16) else 4
    # 跨流护栏：本算子与前序通信算子共用 epoch 握手机制，须按发起序
    # 执行（同流为快路径零开销）
    sync_transport_stream(context)

    if context.rank_size == 1:
        # 单 rank 无副本可归并（etc 恒全 -1）——home 段已是全量 dW；
        # 变长返回契约：sync 只返回 home_views；async 返回
        # (home_views, event=None)——无集合操作，事件立即可汇合
        home_views = tuple(t[:epn] for t in local_grads)
        if async_finish:
            return home_views, None
        return home_views

    # —— 副本区布局（紧随权重发布区；[epn, Wg] × 组——pull 恒定，不随 R 增长）——
    scale_widths, weight_bytes = _grad_region_params(context)
    copy_off = grad_slot_off(
        epn,
        widths=widths,
        scale_widths=scale_widths,
        weight_bytes=weight_bytes,
    )
    rank_size = context.rank_size
    # 传输形态（唯一真源 = context.comm_model，构造期绑定；拓扑自适应
    # 后的实际形态经 effective_comm_model 折算——URMA 共享建连被端点一
    # 致性拒绝的 fullmesh-only 机型自动转 URMA_PAIR）：
    # "URMA" = 网络语义共享单连接批路径；"URMA_PAIR" = per-pair 连接族
    # 批路径
    transport = context.effective_comm_model
    urma_form = transport in ("URMA", "URMA_PAIR")
    # URMA 形态堆需求（与 Buffer._workspace_need 同式）：副本发布区
    # 不预留——直读控制面 + 落点环预算（域上界固定推导）
    check_heap_capacity(
        context,
        HEAP_BASE
        + copy_off
        + _RING_HEAD_BYTES
        + urma_ring_budget(rank_size, elem_bytes)
        + LAYOUT_TAIL_BYTES,
        "pull URMA 直读区",
    )
    # 归并 kernel：owner 远读 peer 副本 + vf 流式归并
    gm_epoch = next_barrier_epoch(context)
    # 块数封顶常驻核数（950PR 64 块）——R>64 时不随 R 增长：屏障写者按
    # peer 轮转，读块按 tile 区间划分，避免写者被分波调度推到第二波互等。
    # URMA 侧块数由批路径/落点环形态决定。
    blocks = resident_blocks(_HEADER_BARRIER_CAP)
    acc_depth = _acc_depth(rank_size)
    if urma_form:
        # R 上限 = 全局 MAX_R（context 构造期同源校验；compact 归并结构上
        # 无独立 R 限制——pack 表 (MAX_R, 5) 全 R 复用、紧凑 peer 表按
        # R-1 动态索引、SQE 自描述寻址与 R 无关）
        if rank_size > MAX_R:
            raise ValueError(
                f"URMA forms support compact merge with R ≤ MAX_R={MAX_R}, got R={rank_size}"
            )
        # 免拷贝直读的基址表/landing 槽区（32B × R）落在直读控制面
        # （RING_HEAD_BYTES，容量 = _TABLE_STRIDE × MAX_R）内——超出即
        # 越界写穿环区（R ≤ MAX_R 时恒满足，与构造期上限同源）
        if _TABLE_STRIDE * rank_size > _RING_HEAD_BYTES:
            raise RuntimeError(
                f"URMA direct-read base-address table {_TABLE_STRIDE}×{rank_size}B "
                f"exceeds the direct-read control plane {_RING_HEAD_BYTES}B — "
                f"rank count exceeds control-plane capacity"
            )
        # 批路径 kernel 侧连接面形态守卫：URMA 共享形态只认
        # ctx.urmaConnection 单连接（逐 peer 表/分组兜底形态与其不兼
        # 容）；URMA_PAIR 形态要求 per-pair mesh 表齐备（建连层自适应
        # 降级或显式 opt-in 产物）
        if transport == "URMA":
            shared_form = (
                context.connection_table is None
                and len(context.urma_connections or ()) == 1
            )
            if not shared_form:
                raise RuntimeError(
                    "URMA only supports the shared single-connection form "
                    "(ctx.urmaConnection carries all peers); the current setup is "
                    "the grouped fallback form — please confirm shared connection setup succeeded"
                )
        else:
            if context.mesh_connection_table is None:
                raise RuntimeError(
                    "URMA_PAIR forms require per-pair mesh setup (carried by "
                    "ctx.meshConnectionTable); the current setup has no mesh "
                    "table — please confirm URMA_PAIR setup succeeded"
                )
        # 批路径：block i 独占共享连接 jetty i（一 jetty 一 SQ 一驱动
        # 者）——多块归并解锁；行单写者分区 {b, b+blocks} 不变，
        # blocks 只改行→块归属（确定性归并序不受影响）
        blocks = check_urma_block_limit(blocks, "reduce_grad URMA merge")
    # 暂存槽数收缩（仅全量形态；批次接力为超槽 tile 的正确性兜底）
    fold_staging_slots = min(_FOLD_STAGING_SLOTS, rank_size - 1) if urma_form else 0
    # WQE 合并（仅领先窗折叠全量形态）：K | 每组 chunk 数（组槽布局与
    # tile 线性序的对齐前提——块界上取整到 K 保证组不跨块）
    wqe_merge_k = _WQE_MERGE_K if urma_form else 0
    ring_plan = None
    if urma_form:
        # URMA 批路径的 chunk 派生（pick_weight_chunk + K 合并对齐 +
        # 折叠 chunk 上限）与落点环布局（等宽单区/变宽组子区）统一走
        # moonep_layout 单一真源（urma_reduce_ring_plan——Buffer 构造期
        # 预校验同源调用）。环预算对账基准 = workspace 尾段实际可用环
        # 区（Buffer 构造按最坏规范形态预留恒过；裸 ctx 按实际分配
        # 硬校验——单块需求超即报错）
        ring_avail = int(context.workspace_bytes) - (
            HEAP_BASE + copy_off + _RING_HEAD_BYTES
        )
        ring_plan = urma_reduce_ring_plan(
            widths,
            rank_size,
            grad_bf16 or grad_fp16,
            fold_staging_slots,
            budget_bytes=ring_avail,
        )
        chunks = ring_plan.chunks
        wqe_merge_k = ring_plan.wqe_merge_k
    else:
        chunk_limit = _acc_chunk_limit(acc_depth, grad_bf16 or grad_fp16)
        chunks = tuple(pick_weight_chunk(w, chunk_limit) for w in widths)
    chunks = tuple(chunks)
    # 行宽须为 _VL=64 倍数（归并 tile 步进=_VL——非倍数时尾 tile 越界 UB；
    # Buffer 构造期已查，裸 API 路径在此 fail-fast）
    for w in widths:
        if w % _VL:
            raise ValueError(
                f"Wg={w} must be a multiple of {_VL} (merge _VL trailing-tile out-of-bounds protection)"
            )
    ngroups = len(local_grads)
    # 3 槽：真实组前缀 + pad 尾置（缺省槽复用末组——kernel 不读取）
    sizes = tuple(widths) + (widths[-1],) * (_MAX_GRAD_GROUPS - ngroups)
    # —— 落点环区（URMA 批路径）：直读控制面（基址表与 landing 槽，
    #    RING_HEAD_BYTES）之后的落点环预算区——workspace 构造期按两规
    #    范形态最坏单块需求预留（urma_ring_budget 同源）；块私有环区
    #    （等宽单区步长 = 环槽数 × 最大槽距 / 变宽组按组子区步长 =
    #    Σ_g S_ring×pitch_g）互不重叠；块数按实际可用环区收缩——只改
    #    tile→块归属，不进累加序。全 rank 布局公式对称。
    #    发射领先窗形态的环槽数 = (W+2K)×(rank_size−1)（贡献计数取模
    #    的模数——随消费回收，块步长随窗扩容）。
    ring_off = 0
    if urma_form:
        blocks = min(blocks, ring_avail // ring_plan.ring_need)
        # 屏障写者的 range_constexpr 展开上限：逐 unroll 的 staging 分配
        # 线性消耗 VEC buf_id（容量 32）——环预算收缩致分管数超限时直接
        # 报错而非编译崩溃
        per_writer = (rank_size - 1 + blocks - 1) // blocks
        if per_writer > 32:
            raise ValueError(
                f"After URMA merge block count shrinks to {blocks}, barrier "
                f"writers need to cover {per_writer} peers, exceeding the "
                f"compile-time expansion cap of 32 — please increase the "
                f"workspace (ring budget)"
            )
        ring_off = copy_off + _RING_HEAD_BYTES
    # 环深与 chunk 上限同源计算；depth 进入编译键。确定性归并保持
    # peer 升序、UB fp32 累加与单次写回。
    spec = _ReduceSpec(
        epn=epn,
        sizes=sizes,
        elem_bytes=(elem_bytes,) * _MAX_GRAD_GROUPS,
        ngroups=ngroups,
        copy_off=copy_off,
        chunks=chunks + (chunks[-1],) * (_MAX_GRAD_GROUPS - ngroups),
        rank_size=rank_size,
        grad_bf16=grad_bf16,
        grad_fp16=grad_fp16,
        blocks=blocks,
        ring_off=ring_off,
        depth=acc_depth,
        transport=transport,
        cqe_window=_adaptive_cqe_window(rank_size) if urma_form else 0,
        fold_staging_slots=int(fold_staging_slots),
    )
    # 3 槽实参（缺省槽复用末组张量——kernel 不读取）
    reals3 = tuple(local_grads) + (local_grads[-1],) * (_MAX_GRAD_GROUPS - ngroups)
    # 逆映射 [epn, R]：etc_inv[i, p] = j（peer p 副本区承载本 rank 行 i
    # 的槽位；-1 = 无映射）。device 侧向量化构建（无 host 同步）——kernel
    # 每 tile 一次 R×4B 行拷贝即得全部源，消逐 peer 的 etc 拷贝 + fence
    # + epn 次标量扫描
    # 1 槽 etc_inv 记忆化（同 etc 张量同版本 → 同内容，纯 host 派生
    # 可复用——多 micro-batch/梯度累积循环同 etc 复用；槽持
    # etc 引用防 ptr/id 复用误撞）
    inv_cache = getattr(context, "_pull_etc_inv_cache", None)
    inv_key = (
        id(experts_to_copy),
        experts_to_copy._version,
        epn,
        int(context.reduce_copy_plan_token),
    )
    if inv_cache is not None and inv_cache[0] == inv_key:
        etc_inv = inv_cache[1]
    else:
        dev = experts_to_copy.device
        targets = context.rank * epn + torch.arange(epn, device=dev, dtype=torch.int32)
        eq = experts_to_copy.unsqueeze(-1) == targets  # [R, epn(j), epn(i)]
        has = eq.any(dim=1)  # [R, epn(i)]
        # NPU 的 bool-to-int 转换会使 ArgMax 输入恒为零；先经 where 材料
        # 化成 int32 再归约。ArgMax 恒返 int64，须显式转回 int32。
        matched = torch.where(
            eq,
            torch.ones((), device=dev, dtype=torch.int32),
            torch.zeros((), device=dev, dtype=torch.int32),
        )
        j_idx = matched.argmax(dim=1).to(torch.int32)  # [R, epn(i)]
        etc_inv = (
            torch.where(has, j_idx, torch.tensor(-1, dtype=torch.int32, device=dev))
            .t()
            .contiguous()
        )  # [epn, R]
        context._pull_etc_inv_cache = (
            inv_key,
            etc_inv,
            experts_to_copy,
        )
    # —— tile 分区 bounds（kernel 侧 tile 区间归属真源）：按每行远端贡献
    #    数前缀和切等负载连续区间；按 etc 键（id/_version）缓存——
    #    graph/eager 重复执行免重算前缀和与 searchsorted。kernel 按
    #    bounds 消费 tile 区间。——
    tiles_per_row = sum(
        (int(sizes[g]) + int(spec.chunks[g]) - 1) // int(spec.chunks[g])
        for g in range(ngroups)
    )
    total_tiles = epn * tiles_per_row
    bounds_cache = getattr(context, "_pull_block_bounds_cache", None)
    bounds_key = (
        id(experts_to_copy),
        experts_to_copy._version,
        epn,
        blocks,
        tiles_per_row,
        urma_form,
        int(wqe_merge_k),
    )
    if bounds_cache is not None and bounds_cache[0] == bounds_key:
        block_bounds = bounds_cache[2]
    else:
        block_bounds = _weighted_block_bounds(etc_inv, epn, blocks, tiles_per_row)
        context._pull_block_bounds_cache = (
            bounds_key,
            etc_inv,
            block_bounds,
            experts_to_copy,
        )
    if wqe_merge_k >= 2:
        # WQE 合并的组不跨块：块界上取整到 K 的倍数（tile 线性序组起点
        # ⟺ tile_id % K == 0——组槽布局与块界对齐；末界 = total_tiles 已
        # 对齐，组内 K tile 同行同 grad 组由 chunk 数整除保证）
        block_bounds = (
            (block_bounds.to(torch.int64) + wqe_merge_k - 1)
            // wqe_merge_k
            * wqe_merge_k
        ).to(torch.int32)
        block_bounds[0] = 0
        block_bounds = torch.clamp(block_bounds, max=total_tiles)
    # 确定性归并路径（URMA 直读共用调用形态）。gm_params 携带依赖 epn 的
    # [copy_off, ring_off] 基址，使单一 program 服务所有 epn（epn 从
    # etc_inv.shape[0] 读取）。
    gm_params = torch.tensor(
        [int(copy_off), int(ring_off)],
        dtype=torch.int64,
        device=etc_inv.device,
    )
    _get_acc_program(spec)(
        *(t.reshape(-1) for t in reals3),
        etc_inv,
        block_bounds,
        gm_epoch,
        gm_params,
        context.ctx_tensor,
    )
    # 尾部屏障（入队形态）：保证全组 pull kernel 完成后下一轮的 host 侧
    # 副本区拷贝才入队（若对端上轮远读未完即被覆写，会归并到新旧混合
    # 行）。async 模式由返回事件一并覆盖（barrier kernel 与 pull 同流序）。
    sym_barrier(context, sync=False)

    # 变长返回契约：sync 只返回 home_views 单值；async 二元组。
    event = finish_op(context, async_finish)
    home_views = tuple(t[:epn] for t in local_grads)
    if async_finish:
        return home_views, event
    return home_views


# ---------------------------------------------------------------------------
# AOT 注册（离线构建期预编译；源码树直跑不受影响）。@aot.export 任务编译
# 一份代表性 URMA 配置；__main__ 入口驱动 cannbotdsl.aot.build 供 CMake
# 原生回退。
# ---------------------------------------------------------------------------
try:
    from cannbotdsl import aot
except ImportError:  # 无 cannbotdsl -> 不注册（运行期路径不受影响）
    aot = None

if aot is not None and hasattr(aot, "export"):

    @aot.export("reduce_grad")
    def export_reduce_grad():
        """预编译一份代表性配置（等宽 3 组 W=512，R=4，bf16，URMA）。

        epn 是运行期 Dim（etc_inv.shape[0]），copy_off/ring_off 经 gm_params
        传递，故这一份产物服务所有 epn。

        按 reduce_grad 运行期的同式构建 _ReduceSpec（单一真源
        ``urma_reduce_ring_plan`` 派生 chunk/ring 布局），省去 context/
        workspace 的环预算收缩（编译不受影响；运行期 spec 收缩到实际环区，
        blocks 不同时按需编译）。
        """
        from reduce_grad_urma import get_urma_program

        widths = (512, 512, 512)
        epn, rank_size = 4, 4
        grad_bf16, grad_fp16 = True, False
        weight_bytes = 2  # bf16 weights (no scale groups)
        copy_off = grad_slot_off(
            epn, widths=widths, scale_widths=None, weight_bytes=weight_bytes
        )
        fold_staging_slots = min(_FOLD_STAGING_SLOTS, rank_size - 1)
        ring_plan = urma_reduce_ring_plan(
            widths, rank_size, grad_bf16 or grad_fp16, fold_staging_slots
        )
        chunks = ring_plan.chunks
        blocks = check_urma_block_limit(
            resident_blocks(_HEADER_BARRIER_CAP), "reduce_grad export"
        )
        ring_off = copy_off + _RING_HEAD_BYTES
        ngroups = len(widths)
        spec = _ReduceSpec(
            epn=epn,
            sizes=widths,
            elem_bytes=(2,) * _MAX_GRAD_GROUPS,
            ngroups=ngroups,
            copy_off=copy_off,
            chunks=chunks + (chunks[-1],) * (_MAX_GRAD_GROUPS - ngroups),
            rank_size=rank_size,
            grad_bf16=grad_bf16,
            grad_fp16=grad_fp16,
            blocks=blocks,
            ring_off=ring_off,
            depth=_acc_depth(rank_size),
            transport="URMA",
            cqe_window=_adaptive_cqe_window(rank_size),
            fold_staging_slots=fold_staging_slots,
        )
        get_urma_program(spec)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from build_cannbotdsl import publication

    source = Path(__file__).resolve()
    with publication(Path(sys.argv[1])) as staging:
        aot.build(
            collectors=source.parent,
            target="dav-3510",
            output=staging,
            pattern=source.name,
        )
