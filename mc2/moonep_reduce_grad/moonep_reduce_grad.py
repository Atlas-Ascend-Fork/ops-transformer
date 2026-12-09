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
kernel 实现为 URMA 单传输（``reduce_grad_urma.py``，``@kernel`` 元类
不支持子类化故独立文件）；本模块持有：

- ``[2*epn, Wg]`` 梯度契约归一化（``_normalize_grad_views``）与编译键
  （``_ReduceSpec``）；
- ``reduce_grad`` 入口：按 ``context.effective_comm_model``（构造期
  建连绑定的传输形态）派发 kernel program 并维护调用序守卫；
- URMA 形态（"CLOS_ONLY"：共享单连接多 jetty 批路径、
  blocks=N 多块归并；"FULLMESH_ONLY"（含共享建连被端点一致
  性拒绝时建连层的拓扑自适应降级）：per-pair 连接族批路径——确定性
  归并序与共享形态逐位同构，队列面见 ``reduce_grad_urma.py`` 模块
  文档）：加权 tile 分区（host 等负载前缀和逐值预计算界表——etc 键
  缓存、随调用传递，kernel tile 单写者）+ 落点环（每笔贡献读落块私有环槽区——槽数
  (W+2K)×(rank_size−1)、发射领先窗内槽随消费回收，发射-消费解耦，
  消费按 t 序滞后门询，累加序不变；等宽组为块私有单区（全局贡献
  计数取模 × 统一槽距），变宽组（组间 chunk×elem 槽距不一致——W13
  交织等）为按组环子区（组内独立计数取模，组间子区互不重叠）；环
  区复用 URMA 免拷
  贝形态下空闲的副本区段，块数按环区预算收缩——只改 tile→块归属）+
  CQE 批到达证明（tile 边界 NOP 盖帽 + 单次 flush + 批覆盖 drain 的
  1 个 CQE 替代逐槽哨兵门）+ 发射领先窗 W（发射侧领先消费 W 个 tile
  连续推进、drain 后置到消费边界、环槽按贡献计数取模分配随
  消费回收——读通信被消费计算掩盖，稳态吞吐 = max(通信, 消费)）+
  空 tile 整段跳过（n_valid=0 的 tile 不 seed/消费/写回——home 行无远
  端贡献，本地值即终值，逐位等价）+ 消费段折叠（拉贡献 MTE2 全量前
  置 + 寄存器驻留单遍累加，暂存槽数收缩、贡献数超槽走批次接力——加
  法序不变）+ WQE 合并（同行同 peer 的连续 tile 贡献并单笔 URMA 读）。
  形态常量（加权/环槽数/领先窗/槽深/合并段数等）为模块内固定值，随
  批路径整体生效。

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
from moonep_context import (
    HEAP_BASE,
    LAYOUT_TAIL_BYTES,
    check_heap_capacity,
    finish_op,
    grad_slot_off,
    normalize_group_list,
    resident_blocks,
    sync_transport_stream,
    urma_ring_budget,
)
from moonep_epoch import (
    next_barrier_epoch,
    next_barrier_epoch_fold,
)
from moonep_layout import (  # noqa: F401
    _TABLE_RING,
    _TABLE_STRIDE,
    REDUCE_WEIGHT_BYTES,
    RING_HEAD_BYTES as _RING_HEAD_BYTES,
    URMA_FOLD_STAGING_SLOTS as _FOLD_STAGING_SLOTS,
    URMA_WQE_MERGE_K as _WQE_MERGE_K,
    _adaptive_cqe_window,
    urma_reduce_ring_plan,
)
from moonep_context import sym_barrier
from moonep_layout import MAX_R
from moonep_plan import _ORDER_FIRST_REPLICA
from moonep_comm import check_urma_block_limit

# _VL：fp32 归并步进（vf 寄存器 256B//4 = 64）。
_VL = 64
_MAX_GRAD_GROUPS = 3  # 梯度组槽上限（kernel 入口固定 3 张量槽，ngroups 裁剪）

# 模块级导入钉住本目录的 urma 实现（延迟导入在调用期解析裸名——同名的
# 轮子 op_dsl 平铺模块若已注入 sys.path[0] 会抢先命中；本导入置于
# _VL/_MAX_GRAD_GROUPS 定义后，环（urma 侧反向引用二者）在此处可解）。
from reduce_grad_urma import get_urma_program  # noqa: E402

_HEADER_BARRIER_CAP = 64  # 头部屏障/读块上限（950PR vector_core_num 满额）

# —— URMA 批路径形态（板上验证的生产形态，随批路径整体生效）——
# 加权 tile 分区的拉取字节权重（weight = n_valid×R + 1）：host 按权重
# 切等负载连续 tile 区间，kernel 侧行单写者放宽为 tile 单写者；R 为
# 单贡献拉取成本相对空 tile 遍历成本的倍率——热 tile 的消费成本由
# MTE2 拉取字节主导（vf 折叠可忽略），按字节定标使热 tile 摊到全部块。
# R = 64 为形状标定常数（16P/8P 双规模板上扫描定值；R 过大使热行切
# 更多块，per-block 的 peer 元数据重建开销反吃收益）


def _acc_depth(rank_size):
    """Pipeline depth for a rank group (归并流水环槽深)."""
    return 16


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
            f"local_grads must be fp32/bf16/fp16 (16-bit halves the "
            f"transfer, fp32 accumulation during merge preserves "
            f"precision, write-back in original dtype), got {grad_dtype}"
        )
    frozen = getattr(context, "grad_dtype", None)
    if frozen is not None and frozen != grad_dtype:
        raise TypeError(
            f"local_grads dtype does not match the construction-time fixed "
            f"value (fixed {frozen}, this call {grad_dtype})—the gradient "
            "receive region is reserved by the fixed dtype (fp32 is 2× "
            "bf16), so it cannot drift at runtime; please rebuild with "
            "grad_dtype=... or convert local_grads"
        )
    flats = []
    for g, t in enumerate(local_grads):
        if t.dtype != grad_dtype:
            raise TypeError("dtype must be consistent across gradient groups")
        if int(t.shape[0]) != 2 * int(epn):
            raise ValueError(
                f"Group {g} row count must be 2*epn={2 * int(epn)} "
                f"(full-dW form: first epn rows home seeds, last epn rows "
                f"replica dW — same order as the prefetch weight views), "
                f"got {tuple(t.shape)}"
            )
        if not t.is_contiguous():
            raise ValueError(f"Group {g} must be contiguous (flattening precondition)")
        if t.dim() == 2:
            # 已是目标 [2*epn, Wg] 连续形态（行数/连续性上方已验，
            # widths[g] = numel // shape[0] = shape[1]）——免 aten
            # reshape 派发，直接透传
            flats.append(t)
        else:
            flats.append(t.reshape(2 * int(epn), widths[g]))
    return flats, widths, grad_dtype == torch.bfloat16, grad_dtype == torch.float16


def _grad_region_params(context):
    """(scale_widths, weight_bytes)——梯度接收区基址的两个布局参数。"""
    scale_widths = getattr(context, "layout_scale_widths", None) or None
    weight_dtype = getattr(context, "weight_dtype", None)
    if weight_dtype is None:
        weight_bytes = 2
    else:
        weight_bytes = int(weight_dtype.itemsize)  # bf16/fp16=2，fp8=1
    return scale_widths, weight_bytes


class _ReduceSpec(NamedTuple):
    """reduce 直累 kernel 编译键（副本区偏移 copy_off）。

    键空间为纯形状/布局/传输维：epn/sizes/elem_bytes/ngroups/copy_off/
    chunks/rank_size/grad dtype/blocks + transport（传输形态键位）/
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
    transport: str  # 传输形态（effective_comm_model 键值）
    ring_off: int = 0  # 落点环基址（副本区内偏移；URMA 形态消费）
    depth: int = 3  # 流水环槽深（≥2；进键——UB 占用 = depth×chunk）
    cqe_window: int = 0  # 发射领先窗 W（URMA 形态 R 派生）
    fold_staging_slots: int = 0  # 折叠暂存槽数（URMA 形态 3 按 rank 收缩）


def _get_acc_program(spec):
    """按 spec.transport 派发 URMA program 缓存（锁内原子烘焙）。"""
    return get_urma_program(spec)


def _weighted_block_bounds(
    order_view,
    rep_view,
    rank,
    epn,
    blocks,
    tiles_per_row,
    wqe_merge_k,
    total_tiles,
    valid=None,
    n_valid=None,
):
    """host 侧加权 tile 分区界表（(blocks+1,) int64，逐值预计算）。

    字节权重模型（``n_valid×REDUCE_WEIGHT_BYTES + 1``）：热 tile 的消费
    成本由 MTE2 拉取字节主导（每贡献一笔全 chunk 读），空 tile 仅承担
    遍历跳过开销；倍率为单贡献拉取相对空遍历的成本比，使热 tile 均摊
    到全部块（分区仅改 tile→块归属，行单写者与元素加法序不变——逐位
    等价）。n_valid 与 kernel 消费侧同源双表判定：行 i 的贡献者数 =
    #{p: order[e_i, p] ≥ _ORDER_FIRST_REPLICA 且 rep_slot[p, i] ≥ 0}。

    边界定位（与 kernel 消费序逐值同构）：workload = 前缀和×
    tiles_per_row（非降）；rows = #{workload ≤ target}（searchsorted
    right）；base = 计行前缀×tiles_per_row（padded_prefix[rows]）；
    offsets = (target − base) // w[min(rows, epn−1)]；界 = rows×
    tiles_per_row + offsets。WQE 合并形态块界上取整到 K 的倍数（组不
    跨块）、b0 归零、total_tiles clamp——纯整数运算无舍入，逐值可对拍。
    """
    device = order_view.device
    epn = int(epn)
    e_lo = int(rank) * epn
    if valid is None:
        order_ev = order_view[e_lo : e_lo + epn, :]
        valid = (order_ev >= _ORDER_FIRST_REPLICA) & (rep_view.t() >= 0)
    if n_valid is None:
        n_valid = valid.sum(dim=1).to(torch.int64)
    weights = n_valid * int(REDUCE_WEIGHT_BYTES) + 1
    prefix = torch.cumsum(weights, dim=0)
    workload = prefix * int(tiles_per_row)
    total = workload[-1]
    targets = (
        torch.arange(int(blocks) + 1, device=device, dtype=torch.int64)
        * total
        // int(blocks)
    )
    rows = torch.searchsorted(workload, targets, right=True)
    safe_rows = rows.clamp_max(epn - 1)
    padded_prefix = torch.cat(
        (torch.zeros(1, dtype=torch.int64, device=device), prefix)
    )
    base = padded_prefix[rows] * int(tiles_per_row)
    offsets = (targets - base) // weights[safe_rows]
    bounds = rows * int(tiles_per_row) + offsets
    k = int(wqe_merge_k)
    if k >= 2:
        # WQE 合并的组不跨块：块界上取整到 K 的倍数（tile 线性序组起点
        # ⟺ tile_id % K == 0——组槽布局与块界对齐；末界 = total_tiles 已
        # 对齐，组内 K tile 同行同 grad 组由 chunk 数整除保证）
        bounds = (bounds + k - 1) // k * k
    bounds[0] = 0
    return bounds.clamp(max=int(total_tiles))


# 双平面配比（r_mesh:r_clos 链路速率对，模块内常量）——E 波后板上固定
# 点标定（Clos 速率随分片负载上浮的收敛值；一阶公式 53:202 起步，
# 53:296 为探针近最优上界）。供等完成时间预算模型分流（见
# ``_dualplane_split_params``）。
_DUALPLANE_RATIO = (45, 246)


def _dualplane_split_params(
    etc_inv,
    epn,
    sizes,
    chunks,
    wqe_merge_k,
    elem_bytes,
    rank_size,
    mesh_table,
    ratio_num,
    ratio_den,
    n_valid=None,
):
    """双平面段级配比表：etc_inv → V 矩阵 → per-pair 水位 → Bresenham。

    输出 ``(epn, 3, 2)`` int32 张量：``(i, g)`` 行的 ``(m, s)`` 对——
    ``m`` = 该行该组的 mesh 段数（0 = 全 Clos），``s`` = 该行该组总段数
    （``sizes[g] // (chunks[g] × K)``）。kernel 侧发射/drain 同表查
    平面位：``is_mesh(seg) = ((seg+1)·m)//s > (seg·m)//s``——行内均匀
    交错（任意配比精度的周期化替代）。

    配比模型（per-pair 水位，E1 探针标定口径）：mesh 平面 h 条独立
    per-pair 链（h = 候选 peer 数，每链速率 r_m），Clos 共享管道（速率
    r_c）——``T* = V_total/(h·r_m + r_c)``；per-pair mesh 字节
    ``m_p = min(V_p, r_m·T*)``（肥 pair clamp 自身流量——均匀等分在肥
    pair 溢出成墙，实测反例慢 14%）；pair 内按行均摊、行内按组字节份
    额分摊。mesh 候选行 = 单源行（n_valid == 1）且唯一 peer 有 mesh 连
    接（表行非 0）；多源行/无源行恒 Clos。全程张量化零同步（确定性
    ——同 etc_inv 同表，etc 键记忆化算一次）：``v_total``/``h`` 以设备
    标量参与水位运算（无 ``.item()`` D2H）；候选胞经布尔掩码广播聚合
    （免 ``nonzero`` 的数据依赖形状同步）；逐组列向量化为 ``[epn, 3]``
    整表算（aten 派发数收敛）；退化输入（无候选胞/零水位）与提前
    返回路径同值（水位全 0 → m 列全 0）。``n_valid`` 可由调用方共享
    传入（bounds 同源——免重复求和）。
    """
    device = etc_inv.device
    segs_g = [int(sizes[g]) // (int(chunks[g]) * int(wqe_merge_k)) for g in range(3)]
    table = torch.zeros((int(epn), 3, 2), dtype=torch.int32, device=device)
    if mesh_table is None:
        table[:, :, 1] = torch.tensor(segs_g, dtype=torch.int32, device=device).view(
            1, 3
        )
        return table
    # 连接掩码（mesh 表非零行；表按 peer rank 写址，行号 < R 恒成立，
    # 与取非零位回填 bool 向量逐位等价）——直接广播参与候选胞判定，
    # 免 nonzero 的形状依赖同步
    mesh_valid = mesh_table.reshape(-1)[: int(rank_size)] != 0
    valid = etc_inv >= 0
    if n_valid is None:
        n_valid = valid.sum(dim=1)
    # 候选胞 = (行, 贡献者) 对（每段唯一源 peer——多源行逐贡献者段独立
    # 分流）；无 mesh 连接的 peer 胞 kernel 侧强制共享面（双侧一致）
    conn = valid & mesh_valid.view(1, -1)
    row_bytes_g = [int(sizes[g]) * int(elem_bytes[g]) for g in range(3)]
    row_bytes = sum(row_bytes_g)
    # s 序 = segs_g × n_valid（[epn, 3] 整表一次成形；n_valid==0 行无
    # tile 不触表——s 为 0 亦不进 Bresenham 分母）
    segs = torch.tensor(segs_g, dtype=torch.int64, device=device)
    s_stack = (n_valid.unsqueeze(1) * segs.view(1, 3)).to(torch.int32)
    table[:, :, 1] = s_stack
    rows_per_peer = conn.sum(dim=0)
    v_total = (valid.sum() * row_bytes).to(torch.float64)  # 每贡献者一整行拷贝
    # 等完成时间：T* = V/(h·r_m + r_c)——Clos 共享管道按总量；per-pair
    # mesh 字节上限 = r_m·T*（肥 pair clamp 到自身流量）；h 下界 1（零
    # 行态水位全 0——与提前返回路径同值，分母恒正）
    h = (rows_per_peer > 0).sum().clamp_min(1).to(torch.float64)
    t_star = v_total / (h * ratio_num + ratio_den)
    pair_cap = ratio_num * t_star
    v_pair = rows_per_peer.to(torch.float64) * float(row_bytes)
    m_pair_bytes = torch.minimum(v_pair, pair_cap)
    # 行级预算：本行 mesh 段字节 = Σ over 本行（有连接）贡献者的
    # (m_pair_bytes[p] / rows_per_peer[p])——逐胞预算按行聚合（胞值仅
    # 依赖 peer：掩码广播后逐行求和；零行 peer 分母取 1 免除零——
    # 掩码外胞恒 0）
    per_peer = m_pair_bytes / rows_per_peer.clamp_min(1).to(torch.float64)
    per_cell = per_peer.to(torch.float32).unsqueeze(0) * conn
    m_row_budget = per_cell.sum(dim=1)
    cand = m_row_budget > 0
    # m 列 [epn, 3] 整表一次成形：round → clamp → s 上界 → 候选行掩
    # 罩。份额/段字节以 [1, 3] f32 张量参与（python 标量乘除本就按
    # f32 标量包装——逐位同值）；segs_g ≤ 0 组 s=0 → m 上界为 0，
    # 与逐组跳过同值（段字节数下界 1 免零除）
    shares = torch.tensor(
        [row_bytes_g[g] / float(row_bytes) for g in range(3)],
        dtype=torch.float32,
        device=device,
    ).view(1, 3)
    seg_bytes = (
        torch.tensor(
            [int(chunks[g]) * int(wqe_merge_k) * int(elem_bytes[g]) for g in range(3)],
            dtype=torch.float32,
            device=device,
        )
        .view(1, 3)
        .clamp_min(1.0)
    )
    m_stack = m_row_budget.unsqueeze(1) * shares / seg_bytes
    col = torch.round(m_stack).to(torch.int32)
    col = col.clamp(min=0)
    col = torch.minimum(col, s_stack)
    col = torch.where(cand.unsqueeze(1), col, torch.zeros_like(col))
    table[:, :, 0] = col
    return table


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

    梯度搬运（owner 直累协议）：发送侧免拷贝（``[epn, 2epn)`` 贡献段
    原位），owner 经基址表以 URMA Read 直读对端张量（R ≤ MAX_R），
    URMA 形态内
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
    # 执行（同流为快路径零开销）；发起流传给 finish_op 免其内部二次
    # current_stream 查询（调用内无换流——两次查询恒同值）
    op_stream = sync_transport_stream(context)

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
    rank_size = context.rank_size
    # 传输形态（端口策略 comm_alg 构造期绑定；拓扑自适应
    # 后的实际形态经 effective_comm_model 折算——URMA 共享建连被端点一
    # 致性拒绝的 fullmesh-only 机型自动转 FULLMESH_ONLY）：
    # "CLOS_ONLY" = 网络语义共享单连接批路径；"FULLMESH_ONLY" = per-pair 连接族
    # 批路径
    transport = context.effective_comm_model
    # pack 表为唯一装载形态：构造期（Buffer）写入 plan 区尾部的 SQE
    # 不变字表必须就绪——R 超出打包表容量或表未随上下文构建时显式报错
    if not getattr(context, "pack_tables_valid", False):
        raise RuntimeError(
            "reduce_grad requires the construction-time URMA pack tables "
            "(written by moonep.Buffer at construction; requires "
            "2 <= rank_size <= pack-table capacity and a shared/"
            "fullmesh connection form) — construct the context via "
            "moonep.Buffer"
        )
    # 归并 kernel：owner 远读 peer 副本 + vf 流式归并
    # 块数封顶常驻核数（950PR 64 块）——R>64 时不随 R 增长：屏障写者按
    # peer 轮转，读块按 tile 区间划分，避免写者被分波调度推到第二波互等。
    # 块数由批路径/落点环形态决定。
    blocks = resident_blocks(_HEADER_BARRIER_CAP)
    acc_depth = _acc_depth(rank_size)
    # R 上限 = 全局 MAX_R（context 构造期同源校验；compact 归并结构上
    # 无独立 R 限制——pack 表 (MAX_R, 5) 全 R 复用、紧凑 peer 表按
    # R-1 动态索引、SQE 自描述寻址与 R 无关）
    if rank_size > MAX_R:
        raise ValueError(
            f"URMA forms support compact merge with R <= MAX_R={MAX_R}, "
            f"got R={rank_size}"
        )
    # 免拷贝直读的基址表环/landing 槽区（32B × (R + _TABLE_RING)）落在
    # 直读控制面（RING_HEAD_BYTES，容量 = _TABLE_STRIDE ×
    # (MAX_R + _TABLE_RING)）内——超出即越界写穿环区（R ≤ MAX_R 时
    # 恒满足，与构造期上限同源）
    if _TABLE_STRIDE * (rank_size + _TABLE_RING) > _RING_HEAD_BYTES:
        raise RuntimeError(
            f"URMA direct-read base-address table {_TABLE_STRIDE}x"
            f"{rank_size + _TABLE_RING}B exceeds the direct-read "
            f"control plane {_RING_HEAD_BYTES}B — rank count exceeds "
            f"control-plane capacity"
        )
    # 批路径 kernel 侧连接面形态守卫：CLOS_ONLY 共享形态只认
    # ctx.urmaConnection 单连接（逐 peer 表/分组兜底形态与其不兼
    # 容）；FULLMESH_ONLY 形态要求 per-pair mesh 表齐备（建连层自适应
    # 降级或显式 opt-in 产物）
    if transport == "CLOS_ONLY":
        shared_form = (
            context.connection_table is None
            and len(context.urma_connections or ()) == 1
        )
        if not shared_form:
            raise RuntimeError(
                "URMA only supports the shared single-connection form "
                "(ctx.urmaConnection carries all peers); the current "
                "setup is the grouped fallback form — please confirm "
                "shared connection setup succeeded"
            )
    elif transport == "CLOS_FULLMESH_DUALPLANE":
        # 双平面形态守卫：共享单连接主平面 + per-pair mesh 第二平面
        # 两表齐备（comm_alg="auto" 建连产物；任一缺失即
        # 形态断裂——回单平面须重建 context）
        dual_form = (
            context.connection_table is None
            and len(context.urma_connections or ()) == 1
            and context.mesh_connection_table is not None
        )
        if not dual_form:
            raise RuntimeError(
                "CLOS_FULLMESH_DUALPLANE requires both the shared "
                "single-connection primary plane and the per-pair mesh "
                "second plane (tables complete) — please confirm "
                'comm_alg="auto" connection setup succeeded (the '
                "degradation warning names the missing plane)"
            )
    else:
        if context.mesh_connection_table is None:
            raise RuntimeError(
                "FULLMESH_ONLY forms require per-pair mesh setup "
                "(carried by ctx.meshConnectionTable); the current "
                "setup has no mesh table — please confirm "
                "FULLMESH_ONLY setup succeeded"
            )
    # 批路径：block i 独占共享连接 jetty i（一 jetty 一 SQ 一驱动
    # 者）——多块归并解锁；行单写者分区 {b, b+blocks} 不变，
    # blocks 只改行→块归属（确定性归并序不受影响）
    blocks = check_urma_block_limit(blocks, "reduce_grad URMA 归并")
    # 暂存槽数收缩（仅全量形态；批次接力为超槽 tile 的正确性兜底）
    fold_staging_slots = min(_FOLD_STAGING_SLOTS, rank_size - 1)
    # —— 布局派生 1 槽缓存（URMA 形态）：copy_off / 落点环 plan / chunks /
    #    wqe_merge_k / 块数环收缩 / ring_off / bounds_tpr 全为键的纯派生
    #    （键 = epn×widths×scale_widths×elem_bytes×fold 槽×workspace×
    #    块上限×transport）——同键稳态零重算（repeated plan/graph 重放/
    #    benchmark 稳态）；派生路径含校验（环预算/分管上限）——失败
    #    raise 不落缓存，逐调重验
    ring_plan = None
    bounds_tpr = None
    layout_cache = getattr(context, "_pull_layout_cache", None)
    layout_key = (
        int(epn),
        widths,
        scale_widths,
        int(weight_bytes),
        int(elem_bytes),
        int(rank_size),
        bool(grad_bf16),
        bool(grad_fp16),
        int(fold_staging_slots),
        int(context.workspace_bytes),
        int(blocks),
        transport,
    )
    if layout_cache is not None and layout_cache[0] == layout_key:
        (
            copy_off,
            ring_plan,
            chunks,
            wqe_merge_k,
            blocks,
            ring_off,
            bounds_tpr,
        ) = layout_cache[1]
    else:
        # URMA 批路径的 chunk 派生（pick_weight_chunk + K 合并对齐 +
        # 折叠 chunk 上限）与落点环布局（等宽单区/变宽组子区）统一走
        # moonep_layout 单一真源（urma_reduce_ring_plan——Buffer 构造期
        # 预校验同源调用）。环预算对账基准 = workspace 尾段实际可用环
        # 区（Buffer 构造按最坏规范形态预留恒过；裸 ctx 按实际分配
        # 硬校验——单块需求超即报错）
        copy_off = grad_slot_off(
            epn,
            widths=widths,
            scale_widths=scale_widths,
            weight_bytes=weight_bytes,
        )
        # —— 落点环区（URMA 批路径）：直读控制面（基址表与 landing
        #    槽，RING_HEAD_BYTES）之后的落点环预算区——workspace 构造
        #    期按两规范形态最坏单块需求预留（urma_ring_budget 同源）；
        #    块私有环区（等宽单区步长 = 环槽数 × 最大槽距 / 变宽组按
        #    组子区步长 = Σ_g S_ring×pitch_g）互不重叠；块数按实际可
        #    用环区收缩——只改 tile→块归属，不进累加序。全 rank 布局
        #    公式对称。发射领先窗形态的环槽数 = (W+2K)×(rank_size−1)
        #    （贡献计数取模的模数——随消费回收，块步长随窗扩容）。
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
        blocks = min(blocks, ring_avail // ring_plan.ring_need)
        # 屏障写者的 range_constexpr 展开上限：逐 unroll 的 staging 分配
        # 线性消耗 VEC buf_id（容量 32）——环预算收缩致分管数超限时直接
        # 报错而非编译崩溃
        per_writer = (rank_size - 1 + blocks - 1) // blocks
        if per_writer > 32:
            raise ValueError(
                f"After URMA merge block count shrinks to {blocks}, "
                f"barrier writers need to cover {per_writer} peers, "
                f"exceeding the compile-time expansion cap of 32 — "
                f"please increase the workspace (ring budget)"
            )
        ring_off = copy_off + _RING_HEAD_BYTES
        bounds_tpr = sum(
            (int(widths[g]) + int(chunks[g]) - 1) // int(chunks[g])
            for g in range(len(widths))
        )
        context._pull_layout_cache = (
            layout_key,
            (
                copy_off,
                ring_plan,
                chunks,
                wqe_merge_k,
                blocks,
                ring_off,
                bounds_tpr,
            ),
        )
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
    chunks = tuple(chunks)
    # 行宽须为 _VL=64 倍数（归并 tile 步进=_VL——非倍数时尾 tile 越界 UB；
    # Buffer 构造期已查，裸 API 路径在此 fail-fast）
    for w in widths:
        if w % _VL:
            raise ValueError(
                f"Wg={w} must be a multiple of {_VL} (merge _VL "
                f"trailing-tile out-of-bounds protection)"
            )
    ngroups = len(local_grads)
    # 3 槽：真实组前缀 + pad 尾置（缺省槽复用末组——kernel 不读取）
    sizes = tuple(widths) + (widths[-1],) * (_MAX_GRAD_GROUPS - ngroups)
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
        cqe_window=_adaptive_cqe_window(rank_size),
        fold_staging_slots=int(fold_staging_slots),
    )
    # 3 槽实参（缺省槽复用末组张量——kernel 不读取）
    reals3 = tuple(local_grads) + (local_grads[-1],) * (_MAX_GRAD_GROUPS - ngroups)
    # —— plan workspace 直读绑定：etc 张量身份 → 其 plan 的表（order/
    #    rep_slot）。host 反演层（etc_inv 向量化构建 + 加权 bounds + K
    #    对齐）整删——kernel 双表直读（_det_read_j）+ 块区间 kernel 内
    #    扫描（host 切分的逐位同构）。多槽注册表键含 etc 身份：单槽时代
    #    的同形交替覆写错配免疫；视图按 ws 张量身份 1 槽缓存（≤8 张量
    #    轮换——稳态零新增 aten）。
    ws_slots = getattr(context, "plan_ws_slots", None)
    ws_entry = (
        None
        if ws_slots is None
        else ws_slots.get((id(experts_to_copy), experts_to_copy._version))
    )
    if ws_entry is not None and ws_entry[4]() is not experts_to_copy:
        # id 复用撞键（旧 etc 已亡、新张量复用同 id 与 _version）——按失
        # 配处理（槽重建由 moonep_plan 侧负责）
        ws_entry = None
    if ws_entry is None:
        raise RuntimeError(
            "experts_to_copy must be the view returned by moonep_plan on "
            "the same context (plan-workspace direct-read binding) — "
            "produce the copy list via moonep_plan before entering "
            "reduce_grad"
        )
    gm_ws = ws_entry[1]
    view_cache = getattr(context, "_pull_ws_views", None)
    vkey = (id(gm_ws), gm_ws._version)
    if view_cache is not None and view_cache[0] == vkey:
        order_view, rep_view = view_cache[1], view_cache[2]
    else:
        e_total = epn * rank_size
        order_view = gm_ws[ws_entry[2] : ws_entry[2] + e_total * rank_size].view(
            e_total, rank_size
        )
        rep_view = gm_ws[ws_entry[3] : ws_entry[3] + rank_size * epn].view(
            rank_size, epn
        )
        context._pull_ws_views = (vkey, order_view, rep_view, gm_ws)
    # —— 加权 tile 分区界表（URMA 形态）：host 等负载前缀和切分逐值
    #    预计算（kernel 块界 2 笔直读——同构公式见 _weighted_block_bounds
    #    docstring）；按 etc 键 + 形状派生键缓存——同 plan 重复调用
    #    （graph/eager 重复执行）零重算。valid/n_valid 双消费（bounds +
    #    双平面配比）——首个 miss 消费者计算并共享（fresh 路径免重复
    #    4 笔派发；稳态双缓存命中零计算）
    gm_bounds = None
    shared_valid = None
    shared_n_valid = None
    bounds_total_tiles = int(epn) * bounds_tpr
    bounds_cache = getattr(context, "_pull_block_bounds_cache", None)
    bounds_key = (
        id(experts_to_copy),
        experts_to_copy._version,
        int(epn),
        int(blocks),
        int(bounds_tpr),
        int(wqe_merge_k),
    )
    if bounds_cache is not None and bounds_cache[0] == bounds_key:
        gm_bounds = bounds_cache[1]
    else:
        e_lo = context.rank * epn
        order_ev = order_view[e_lo : e_lo + epn, :]
        shared_valid = (order_ev >= _ORDER_FIRST_REPLICA) & (rep_view.t() >= 0)
        shared_n_valid = shared_valid.sum(dim=1).to(torch.int64)
        gm_bounds = _weighted_block_bounds(
            order_view,
            rep_view,
            context.rank,
            epn,
            blocks,
            bounds_tpr,
            wqe_merge_k,
            bounds_total_tiles,
            valid=shared_valid,
            n_valid=shared_n_valid,
        )
        context._pull_block_bounds_cache = (
            bounds_key,
            gm_bounds,
            experts_to_copy,
        )
    # 双平面配比表（etc 键记忆化——视图反演 ~4 op，仅 CLOS_FULLMESH_DUALPLANE 形
    # 态支付；纯 host 确定性算术）
    gm_plane = None
    if transport == "CLOS_FULLMESH_DUALPLANE":
        dp_cache = getattr(context, "_pull_dualplane_cache", None)
        dp_key = (
            id(experts_to_copy),
            experts_to_copy._version,
            epn,
            int(wqe_merge_k),
        )
        if dp_cache is not None and dp_cache[0] == dp_key:
            gm_plane = dp_cache[1]
        else:
            ratio_num, ratio_den = _DUALPLANE_RATIO
            if shared_valid is None:
                e_lo = context.rank * epn
                order_ev = order_view[e_lo : e_lo + epn, :]
                shared_valid = (order_ev >= _ORDER_FIRST_REPLICA) & (rep_view.t() >= 0)
                shared_n_valid = shared_valid.sum(dim=1).to(torch.int64)
            valid = shared_valid
            etc_inv = torch.where(
                valid,
                rep_view.t(),
                torch.tensor(-1, dtype=torch.int32, device=gm_ws.device),
            )
            gm_plane = _dualplane_split_params(
                etc_inv,
                epn,
                sizes,
                chunks + (chunks[-1],) * (_MAX_GRAD_GROUPS - len(chunks)),
                int(wqe_merge_k),
                (elem_bytes,) * 3,
                rank_size,
                context.mesh_connection_table,
                ratio_num,
                ratio_den,
                n_valid=shared_n_valid,
            )
            context._pull_dualplane_cache = (
                dp_key,
                gm_plane,
                etc_inv,
                experts_to_copy,
            )
    # epoch 取号（计数跨算子单调的轮次新鲜度序号——取号后 kernel 序首
    # 预推进配偶槽）：置于全部校验之后、紧邻发射——发射前任何 raise
    # 不得推进计数（取号-发射原子性：镜像计数与槽值错位会使重试轮读
    # 旧槽/陈旧放行）；正常路径发射序与值序列不变。形态按传输分流：
    # CLOS_ONLY 共享/双平面 = 尾屏障折入 acc kernel（单 fill + 计数跨轮推进
    # 2——e+1 由 kernel 内算）；FULLMESH_ONLY 保留独立尾屏障 kernel（计数
    # +1——跨轮间隙载荷同源）
    if transport != "FULLMESH_ONLY":
        gm_epoch = next_barrier_epoch_fold(context)
    else:
        gm_epoch = next_barrier_epoch(context)
    # 确定性归并路径（UbMem 映射读 / URMA 直读共用调用形态；URMA 形态
    # 追加 gm_params 与加权分区界表实参、双平面形态再追加配比表实参
    # ——kernel 侧组级平面分流与块界真源）。URMA 族形态的
    # epn/copy_off/ring_off 经 ``gm_params`` int64[2] 运行期传入
    # （epn 由 kernel 从 rep_slot 形状读）——program 按 shape/rank/
    # blocks 键共享，epn 维度差异免冷编译。张量按 (copy_off, ring_off)
    # 单槽缓存（同 context 内布局恒定——零逐拍 alloc）
    params_cache = getattr(context, "_pull_rt_params", None)
    params_key = (int(copy_off), int(ring_off))
    if params_cache is not None and params_cache[0] == params_key:
        gm_params = params_cache[1]
    else:
        gm_params = torch.tensor(
            params_key,
            dtype=torch.int64,
            device=gm_ws.device,
        )
        context._pull_rt_params = (params_key, gm_params)
    # program memo（布局键 → program 对象）：编译键查询链（守卫 +
    # spec._replace 折叠 + 锁内查表）稳态免重走——同布局键的折叠
    # spec 恒同 → 同一 program
    prog_memo = getattr(context, "_pull_prog_memo", None)
    if prog_memo is not None and prog_memo[0] == layout_key:
        acc_program = prog_memo[1]
    else:
        acc_program = _get_acc_program(spec)
        context._pull_prog_memo = (layout_key, acc_program)
    if gm_plane is not None:
        acc_program(
            *(t.reshape(-1) for t in reals3),
            order_view,
            rep_view,
            gm_epoch,
            gm_params,
            context.ctx_tensor,
            gm_plane,
            gm_bounds,
        )
    else:
        acc_program(
            *(t.reshape(-1) for t in reals3),
            order_view,
            rep_view,
            gm_epoch,
            gm_params,
            context.ctx_tensor,
            gm_bounds,
        )
    # 尾部屏障：保证全组 pull kernel 完成后下一轮对本 rank 数据的覆写
    # 不与在飞远读重叠（跨轮覆写保护）。CLOS_ONLY 共享/双平面形态折入 acc
    # kernel 尾（块完成会合 + 会合块写 flag/自旋——kernel 完成即全组
    # 完成，流序保证等价）；FULLMESH_ONLY 保留独立 barrier kernel。
    # async 模式由返回事件一并覆盖（事件记录点在屏障之后——流序含
    # 屏障）。完成事件由 finish_op 记录。
    if transport == "FULLMESH_ONLY":
        sym_barrier(context, sync=False)

    # 变长返回契约：sync 只返回 home_views 单值；async 二元组。
    event = finish_op(context, async_finish, stream=op_stream)
    home_views = tuple(t[:epn] for t in local_grads)
    if async_finish:
        return home_views, event
    return home_views


# ---------------------------------------------------------------------------
# AOT 注册（离线构建期预编译；源码树直跑不受影响）。@aot.export 任务
# 编译代表性 URMA 配置；__main__ 入口驱动 cannbotdsl.aot.build 供 CMake
# native 回退构建（入口文件名 = 算子目录名 moonep_reduce_grad.py——
# enable_cannbotdsl_kernel 的 ${source_dir}/<op_name>.py 约定）。
# ---------------------------------------------------------------------------
try:
    from cannbotdsl import aot
except ImportError:  # 无 cannbotdsl -> 不注册（运行路径不受影响）
    aot = None

if aot is not None and hasattr(aot, "export"):

    @aot.export("reduce_grad")
    def export_reduce_grad():
        """预编译代表性配置（等宽 3 组 W=512，R=4，bf16，双平面形态）。

        与运行期 reduce_grad 同式构造 _ReduceSpec（chunk/落点环布局
        单一真源 urma_reduce_ring_plan 推导），减去 context/环预算收缩
        （编译不受影响；运行期 spec 按实际环区收缩、blocks 不同时按需
        编译）。
        """
        widths = (512, 512, 512)
        epn, rank_size = 4, 4
        grad_bf16, grad_fp16 = True, False
        weight_bytes = 2  # bf16 权重（无 scale 组）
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
            transport="CLOS_FULLMESH_DUALPLANE",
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
