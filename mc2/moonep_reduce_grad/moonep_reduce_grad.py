# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

"""reduce_grad：将各 rank 的副本梯度 pull 到 owner 并归并到 home 段。

输入为 2/3 组 ``[2*epn, Wg]`` 梯度，前 ``epn`` 行为 home seed，后 ``epn``
行为副本 dW（full-dW 形态）。host 侧负责参数校验、调用序守卫、workspace
派生表和 ``_ReduceSpec`` 编译键；kernel 实现在 ``reduce_grad_urma.py``。

URMA pull 采用贡献段原位零拷贝和基址表发布。加权 tile 分区、落点环、
CQE window、covered-head 账本及通信完成语义见 kernel 文件。本模块要求
``E % R == 0``，梯度行序与 prefetch 权重视图一致。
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
from _moonep_errors import _moonep_error

_VL = 64
_MAX_GRAD_GROUPS = 3

# 延迟导入，避免 op_dsl 的 sys.path 平铺模块遮蔽同名模块。
from reduce_grad_urma import get_urma_program  # noqa: E402

_HEADER_BARRIER_CAP = 64

# pair 线性表（pair 队列/覆盖账本/批状态）在 FULLMESH_ONLY 与
# CLOS_FULLMESH_DUALPLANE 两种 pair 形态下都会分配，mesh 账本表为
# 双平面独有；16 位梯度的 16K chunk 四表（acc/seed/out/折叠暂存）
# 约 229 KB。16K 分片叠加 R 线性 pair/mesh 表后，静态 UB 在高
# rank 段越过 256 KiB kernel 容量（mesh 账本表使双平面为最紧
# 形态）。pair 形态高 rank 段把 chunk 压到 8192（与 fp32 既有
# _URMA_CHUNK_UB_FP32 同款上限，同因预算）换取容量，收窄阈值 64
# 位于越限点下方留余量。分片粒度变化不改变逐元素累加序与单写者
# 归属，数值逐位不变。
_PAIR_FORM_CHUNK_SPLIT_R = 64
_PAIR_FORM_HI_R_CHUNK = 8192


def _pair_form_chunk_limit_cap(rank_size, transport):
    """pair 形态（FULLMESH_ONLY / CLOS_FULLMESH_DUALPLANE）高 rank 的
    chunk 上限；其余形态返回 None 维持原布局。"""
    if (
        str(transport) in ("CLOS_FULLMESH_DUALPLANE", "FULLMESH_ONLY")
        and int(rank_size) > _PAIR_FORM_CHUNK_SPLIT_R
    ):
        return _PAIR_FORM_HI_R_CHUNK
    return None


def _reduce_layout(
    *,
    epn,
    widths,
    scale_widths,
    weight_bytes,
    rank_size,
    grad_bf16,
    grad_fp16,
    fold_staging_slots,
    workspace_bytes,
    blocks,
    transport,
):
    """派生 pull 形态的落点环/分片/屏障布局（入口与测试共用的唯一真源）。

    全键传参：位置形参中 grad_bf16/grad_fp16 相邻、多个同类型数字，
    错位/插参不报编译错，布局会静默错；调用方一律按名传值。
    pair 形态高 rank 的 chunk 收窄决策（_pair_form_chunk_limit_cap）在本函数
    内部完成，调用方无从漏传；测试复用本函数即可与生产布局逐字段一致。
    """
    copy_off = grad_slot_off(
        epn,
        widths=widths,
        scale_widths=scale_widths,
        weight_bytes=weight_bytes,
    )
    ring_avail = int(workspace_bytes) - (HEAP_BASE + copy_off + _RING_HEAD_BYTES)
    ring_plan = urma_reduce_ring_plan(
        widths,
        rank_size,
        grad_bf16 or grad_fp16,
        fold_staging_slots,
        budget_bytes=ring_avail,
        chunk_limit_cap=_pair_form_chunk_limit_cap(rank_size, transport),
    )
    chunks = ring_plan.chunks
    wqe_merge_k = ring_plan.wqe_merge_k
    blocks = min(int(blocks), ring_avail // ring_plan.ring_need)
    # 头部屏障写者按 range_constexpr 展开，每块分管数超过 32 会耗尽 VEC buf_id。
    per_writer = (rank_size - 1 + blocks - 1) // blocks
    if per_writer > 32:
        raise ValueError(
            _moonep_error(
                f"the EP group size is too large for the current merge "
                f"configuration (only {blocks} workers remain, but each "
                f"must cover {per_writer} ranks)",
                "Reduce the EP group size, or unset MOONEP_REDUCE_LANDING_K",
            ),
        )
    ring_off = copy_off + _RING_HEAD_BYTES
    bounds_tpr = sum(
        (int(widths[g]) + int(chunks[g]) - 1) // int(chunks[g])
        for g in range(len(widths))
    )
    return copy_off, ring_plan, chunks, wqe_merge_k, blocks, ring_off, bounds_tpr


def _acc_depth(rank_size):
    """返回 reduce 流水环的槽深。"""
    return 16


def _normalize_grad_views(context, local_grads, epn):
    """归一化 full-dW 组列表并推导 (groups, widths, dtype)。"""
    if isinstance(local_grads, torch.Tensor):
        local_grads = [local_grads]
    if len(local_grads) == 3:
        grad_names = ("local_gate_grad", "local_up_grad", "local_down_grad")
    else:
        grad_names = ("local_gate_up_grad", "local_down_grad")
    local_grads, widths = normalize_group_list(
        context, local_grads, "reduce_grad", names=grad_names
    )
    grad_dtype = local_grads[0].dtype
    if grad_dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(
            _moonep_error(
                f"the {grad_names[0]} argument dtype {grad_dtype} is not "
                f"supported; local_grads must be fp32/bf16/fp16 (16-bit halves "
                f"the transfer, fp32 accumulation during merge preserves "
                f"precision, write-back in original dtype)",
                f"Cast {grad_names[0]} to bf16/fp16 (or fp32) matching the "
                f"Buffer's grad_dtype",
            ),
        )
    frozen = getattr(context, "grad_dtype", None)
    if frozen is not None and frozen != grad_dtype:
        raise TypeError(
            _moonep_error(
                f"local_grads dtype should be {frozen}, but got {grad_dtype}",
                "Create the Buffer with grad_dtype=... or convert local_grads",
            ),
        )
    flats = []
    for g, t in enumerate(local_grads):
        if t.dtype != grad_dtype:
            raise TypeError(
                _moonep_error(
                    f"all tensors in local_grads should share one dtype: {grad_names[g]} is {t.dtype}, but earlier tensors are {grad_dtype}",
                    "Cast every gradient argument to one dtype (the Buffer grad_dtype)",
                ),
            )
        if int(t.shape[0]) != 2 * int(epn):
            raise ValueError(
                _moonep_error(
                    f"the {grad_names[g]} argument should have 2 * experts_per_rank = {2 * int(epn)} rows, but got shape {tuple(t.shape)}",
                    f"Reshape {grad_names[g]} to [2 * experts_per_rank, ...] "
                    "before calling reduce_grad()",
                ),
            )
        if not t.is_contiguous():
            raise ValueError(
                _moonep_error(
                    f"the {grad_names[g]} argument must be contiguous",
                    f"Call .contiguous() on {grad_names[g]} before calling "
                    "reduce_grad()",
                ),
            )
        if t.dim() == 2:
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
        weight_bytes = int(weight_dtype.itemsize)
    return scale_widths, weight_bytes


class _ReduceSpec(NamedTuple):
    epn: int
    sizes: tuple
    elem_bytes: tuple
    ngroups: int
    copy_off: int
    chunks: tuple
    rank_size: int
    grad_bf16: bool
    grad_fp16: bool
    blocks: int
    transport: str
    ring_off: int = 0
    depth: int = 3
    cqe_window: int = 0
    fold_staging_slots: int = 0


def _get_acc_program(spec):
    """按 ``_ReduceSpec`` 缓存并返回 reduce pull program。"""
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
    """预计算 host 侧加权 tile 分区边界，形状为 ``(blocks + 1,)``。"""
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
        # K 合并组不得跨 block，块界须对齐到 K 的倍数。
        bounds = (bounds + k - 1) // k * k
    bounds[0] = 0
    return bounds.clamp(max=int(total_tiles))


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
    """计算双平面 segment 配比表，按等完成时间预算分配 mesh/Clos 流量。"""
    device = etc_inv.device
    segs_g = [int(sizes[g]) // (int(chunks[g]) * int(wqe_merge_k)) for g in range(3)]
    table = torch.zeros((int(epn), 3, 2), dtype=torch.int32, device=device)
    if mesh_table is None:
        table[:, :, 1] = torch.tensor(segs_g, dtype=torch.int32, device=device).view(
            1, 3
        )
        return table
    mesh_valid = mesh_table.reshape(-1)[: int(rank_size)] != 0
    valid = etc_inv >= 0
    if n_valid is None:
        n_valid = valid.sum(dim=1)
    conn = valid & mesh_valid.view(1, -1)
    row_bytes_g = [int(sizes[g]) * int(elem_bytes[g]) for g in range(3)]
    row_bytes = sum(row_bytes_g)
    segs = torch.tensor(segs_g, dtype=torch.int64, device=device)
    s_stack = (n_valid.unsqueeze(1) * segs.view(1, 3)).to(torch.int32)
    table[:, :, 1] = s_stack
    rows_per_peer = conn.sum(dim=0)
    v_total = (valid.sum() * row_bytes).to(torch.float64)
    h = (rows_per_peer > 0).sum().clamp_min(1).to(torch.float64)
    t_star = v_total / (h * ratio_num + ratio_den)
    pair_cap = ratio_num * t_star
    v_pair = rows_per_peer.to(torch.float64) * float(row_bytes)
    m_pair_bytes = torch.minimum(v_pair, pair_cap)
    per_peer = m_pair_bytes / rows_per_peer.clamp_min(1).to(torch.float64)
    per_cell = per_peer.to(torch.float32).unsqueeze(0) * conn
    m_row_budget = per_cell.sum(dim=1)
    cand = m_row_budget > 0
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
    """将副本梯度 pull 到 owner，并确定性归并到 home 段（full-dW）。"""
    local_grads, widths, grad_bf16, grad_fp16 = _normalize_grad_views(
        context, local_grads, epn
    )

    elem_bytes = 2 if (grad_bf16 or grad_fp16) else 4
    # 与前序通信算子共用 epoch 握手，先同步传输流以保持发起顺序。
    op_stream = sync_transport_stream(context)

    scale_widths, weight_bytes = _grad_region_params(context)
    rank_size = context.rank_size
    transport = context.effective_comm_model
    # pack 表在 Buffer 构造期写入；缺失时不得退化为逐 peer 打包。
    if not getattr(context, "pack_tables_valid", False):
        raise RuntimeError(
            _moonep_error(
                "This Buffer was created without the internal transfer metadata "
                "that reduce_grad needs (this can happen with some topology "
                "fallbacks)",
                "Re-create the Buffer; if the problem persists, use comm_alg='auto'",
            ),
        )
    blocks = resident_blocks(_HEADER_BARRIER_CAP)
    acc_depth = _acc_depth(rank_size)
    # rank 数超过 MAX_R 会越出紧凑布局，须在入口拒绝。
    if rank_size > MAX_R:
        raise ValueError(
            _moonep_error(
                f"this transport supports at most {MAX_R} ranks, got {rank_size}",
                "Use an EP group size within the supported range",
            ),
        )
    # 基址表环必须完整位于 pull 控制区内，防止越界写相邻区域。
    if _TABLE_STRIDE * (rank_size + _TABLE_RING) > _RING_HEAD_BYTES:
        raise RuntimeError(
            _moonep_error(
                f"the EP group size R={rank_size} is too large for this transport",
                "Reduce the EP group size",
            ),
        )
    if transport == "CLOS_ONLY":
        shared_form = (
            context.connection_table is None
            and len(context.urma_connections or ()) == 1
        )
        if not shared_form:
            raise RuntimeError(
                _moonep_error(
                    "the current transport setup does not use one shared "
                    "connection for all ranks (a grouped fallback was selected)",
                    "Re-create the Buffer with MOONEP_URMA_BATCH=1, or use the "
                    "default transport setup",
                ),
            )
    elif transport == "CLOS_FULLMESH_DUALPLANE":
        dual_form = (
            context.connection_table is None
            and len(context.urma_connections or ()) == 1
            and context.mesh_connection_table is not None
        )
        if not dual_form:
            raise RuntimeError(
                _moonep_error(
                    'CLOS_FULLMESH_DUALPLANE requires both the shared single-connection primary plane and the per-pair mesh second plane (tables complete) — please confirm comm_alg="auto" connection setup succeeded (the degradation warning names the missing plane)',
                    "Use comm_alg='auto' with both planes available, or use a single-plane form",
                ),
            )
    else:
        if context.mesh_connection_table is None:
            raise RuntimeError(
                _moonep_error(
                    "FULLMESH_ONLY forms require per-pair mesh setup (carried by ctx.meshConnectionTable); the current setup has no mesh table — please confirm FULLMESH_ONLY setup succeeded",
                    "Use comm_alg='auto' so the per-pair mesh fallback is allowed, or fix the mesh setup",
                ),
            )
    # reduce pull 的每个 block 独占 jetty/SQ，block 数不得超过已分配队列。
    blocks = check_urma_block_limit(blocks, "reduce_grad URMA 归并")
    # 贡献数超过暂存槽时分批折叠，保持既定加法顺序。
    fold_staging_slots = min(_FOLD_STAGING_SLOTS, rank_size - 1)
    # 布局派生结果按完整键缓存；失败结果不缓存。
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
        (
            copy_off,
            ring_plan,
            chunks,
            wqe_merge_k,
            blocks,
            ring_off,
            bounds_tpr,
        ) = _reduce_layout(
            epn=epn,
            widths=widths,
            scale_widths=scale_widths,
            weight_bytes=weight_bytes,
            rank_size=rank_size,
            grad_bf16=grad_bf16,
            grad_fp16=grad_fp16,
            fold_staging_slots=fold_staging_slots,
            workspace_bytes=int(context.workspace_bytes),
            blocks=blocks,
            transport=transport,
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
    # 行宽必须是 _VL=64 的倍数，否则归并尾块越界 UB。
    for w in widths:
        if w % _VL:
            raise ValueError(
                _moonep_error(
                    f"Wg={w} must be a multiple of {_VL} (merge _VL trailing-tile out-of-bounds protection)",
                    "Choose H and Hp so that H x Hp is a multiple of 64",
                ),
            )
    ngroups = len(local_grads)
    sizes = tuple(widths) + (widths[-1],) * (_MAX_GRAD_GROUPS - ngroups)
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
    reals3 = tuple(local_grads) + (local_grads[-1],) * (_MAX_GRAD_GROUPS - ngroups)
    # plan workspace 条目按 experts_to_copy 的身份和版本校验；弱引用失效后拒绝复用，
    # 防止 plan/workspace 生命周期错位。后续视图缓存保留 gm_ws 引用。
    ws_slots = getattr(context, "plan_ws_slots", None)
    ws_entry = (
        None
        if ws_slots is None
        else ws_slots.get((id(experts_to_copy), experts_to_copy._version))
    )
    if ws_entry is not None and ws_entry[4]() is not experts_to_copy:
        ws_entry = None
    if ws_entry is None:
        raise RuntimeError(
            _moonep_error(
                "experts_to_copy should be the view returned by moonep_plan on the same context, but got a different tensor",
                "Pass plan.experts_to_copy from moonep_plan on the same context",
            ),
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
    # epoch 取号尽量靠近发射，缩短取号到发射的准备窗口，降低重试使用旧槽或提前接受陈旧数据的风险。
    if transport != "FULLMESH_ONLY":
        gm_epoch = next_barrier_epoch_fold(context)
    else:
        gm_epoch = next_barrier_epoch(context)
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
    # FULLMESH_ONLY 在 host 侧执行尾屏障；共享/双平面形态由 kernel 折入。
    # 尾屏障确保全组读完本 rank 数据后才允许下一轮 host 覆写，避免新旧数据混读。
    if transport == "FULLMESH_ONLY":
        sym_barrier(context, sync=False)

    event = finish_op(context, async_finish, stream=op_stream)
    home_views = tuple(t[:epn] for t in local_grads)
    if async_finish:
        return home_views, event
    return home_views
