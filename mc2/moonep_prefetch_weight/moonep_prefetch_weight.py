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
- 推送 kernel 位于 ``prefetch_weight_urma.py``（URMA 为唯一数据面）：本模块
  持有契约归一化（组数/组宽/dtype）、workspace 视图、加权分区 assignment 与
  编译键（``_PushConfig``）的 host 单一真源，``_get_push_program`` 按
  ``context.effective_comm_model`` 派发到 URMA 的 program 缓存；
- URMA 形态的推送块加权分区（host 按 etc 每紧凑 peer 的有效槽数把 block
  按数据量比例分配，每 peer 至少一块保证到达标志写者不缺位，块内领连续
  有效行段）；多块共伺一个 peer 时到达证明为本地块完成标志 + 首块聚合
  （对端 per-sender flag 口径不变）。
"""

from typing import NamedTuple, Union

import torch
from cannbotdsl import dtypes
from cannbotdsl.buffer import Buffer
from cannbotdsl.tensor import MemLoc, make_layout
from moonep_context import (
    HEAP_BASE,
    MAX_E,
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
from moonep_comm import (
    URMA_MAX_ROW_SLICES,
    URMA_MAX_WRITE_BYTES,
    check_urma_block_limit,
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
# 行分片上限：每 peer 最多 8 个 block 并发驱动其链路（跨 supernode 链路
# 单核仅 ~26 GB/s，需多核聚合）。
_PUSH_SPLIT = 8
# 加权分区 assignment 张量每块 5 个 int32：紧凑 peer 号、scan 段起、scan
# 段止（不含）、本 peer 块区间首块号、本 peer 块数
_ASSIGN_COLS = 5


def _push_block_limit():
    """并发负载下的 push block 上限。"""
    return resident_blocks(_MAX_PUSH_BLOCKS)


_MAX_WEIGHT_GROUPS = 3  # 权重组槽上限（2 组时第 3 槽不参与推送）
_MAX_SCALE_GROUPS = 3  # scale 组槽上限（fp8 形态每组权重配一个 scale 组）
_MAX_GROUPS = _MAX_WEIGHT_GROUPS + _MAX_SCALE_GROUPS  # kernel 入口固定 6 张量槽
_MIN_GROUPS = 2  # 支持的权重组数下限
_BITS_PER_BYTE = 8
# 运行期 Dim epn 上界：最坏 E=MAX_E 且 R=2 -> MAX_E/2。UB 扫描
# 缓冲按此容量分配。
_MAX_EPN = MAX_E // 2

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

    计算行分片布局（n_slices = nblk/n_rem ≤ _PUSH_SPLIT，nblk 裁齐到
    n_rem 的整数倍）；常驻核数不足时退回 block-per-peer（n_slices=1,
    per_block>1）。注：调用方（_get_push_program）把 n_slices 固定为 1，
    故行分片形态当前不进入下游。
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
# 设备侧 UB 构造点（与传输 kernel 模块共用——构造函数留在本模块，
# kernel trace 期经函数体解析 Buffer 名）
# ---------------------------------------------------------------------------
def make_ub_scan(epn):
    """(1, epn) int32 UB 扫描缓冲（etc 行与行号映射）。"""
    return Buffer(MemLoc.UB, dtypes.int32, make_layout((1, int(epn))))


def make_ub_epoch():
    """(1,) uint32 UB 标量（epoch 单读快照）。"""
    return Buffer(MemLoc.UB, dtypes.uint32, make_layout((1,)))


# ---------------------------------------------------------------------------
# 编译键与派发
# ---------------------------------------------------------------------------
class _PushConfig(NamedTuple):
    """推送程序编译键（纯形状/布局/传输维）。

    epn 为运行期 Dim，不进键；window_bytes 仅 host 侧定尺寸用。
    """

    rank_size: int
    sizes: tuple  # 6 槽元素宽（权重 3 + scale 3，缺省槽复用末组）
    elem_bytes: tuple  # 6 槽逐组要素字节宽（bf16 2B / fp8·scale 1B）
    ngroups: int  # 实际推送组数（权重组数 + scale 组数）
    nblk: int
    per_block: int
    transport: str  # 通信模型（comm_model 键位）
    n_slices: int = 1  # 保留（调用方固定为 1；行分片模式未使用）
    weighted: bool = False  # 加权分区模式位（块归属来自 gm_assign）


def _get_push_program(
    weight_sizes,
    scale_sizes,
    weight_bytes,
    rank_size,
    block_limit=None,
    *,
    weighted=False,
    transport,
):
    """按配置编译/复用推送程序；sizes/elem_bytes 进键，rank 不进键。

    URMA / URMA_PAIR → ``prefetch_weight_urma.get_urma_program``（延迟导入
    防环）。
    """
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
    n_slices = 1
    # 共享单连接 / per-pair 连接 jetty 上限（block i 独占 jetty i）
    # ——launch 断言
    check_urma_block_limit(nblk, "prefetch push blocks")
    cfg = _PushConfig(
        rank_size,
        tuple(sizes),
        tuple(elem6),
        ngroups,
        nblk,
        per_blk,
        normalized_transport,
        n_slices,
        bool(weighted),
    )
    from prefetch_weight_urma import get_urma_program  # 延迟导入防环

    return get_urma_program(cfg)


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
    raise TypeError(f"unsupported view dtype {dtype}")


def _as_sizes(sizes):
    """归一化每组件宽（元素数），要求为正。"""
    sizes = tuple(int(s) for s in sizes)
    if not sizes or any(s <= 0 for s in sizes):
        raise ValueError(f"each group's row width must be positive, got {sizes}")
    return sizes


def _freeze_layout(context, widths, scale_widths, *, what):
    """首调定型组数、各组行宽和 scale 行宽；后续变化立即报错。"""
    if context.layout_groups is None:
        context.layout_groups = len(widths)
    elif context.layout_groups != len(widths):
        raise RuntimeError(
            f"window group count mismatch (existing {context.layout_groups}, this time {len(widths)}), "
            "which would cause publish-region overlap"
        )
    if context.layout_widths is None:
        context.layout_widths = tuple(int(w) for w in widths)
    elif tuple(int(w) for w in widths) != context.layout_widths:
        raise RuntimeError(
            f"window group width mismatch (existing {context.layout_widths}, this time {tuple(widths)}) "
            f"({what}): a width change would misalign the gradient-slot-region base and overlap publish/slot regions"
        )
    scale_widths = tuple(int(s) for s in scale_widths) if scale_widths else ()
    if context.layout_scale_widths is None:
        context.layout_scale_widths = scale_widths
    elif scale_widths != context.layout_scale_widths:
        raise RuntimeError(
            f"scale group width mismatch (existing {context.layout_scale_widths}, "
            f"this time {scale_widths}) ({what}): scale rotates with the window, "
            "a width change would misalign the window stride"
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
        raise ValueError(f"epn must be positive, got {epn}")
    if isinstance(local_weights, torch.Tensor):
        raise TypeError(
            "local_weights must be a 2/3-group list/tuple (each group [epn, ...]) — single tensor not supported"
        )
    local_weights = tuple(local_weights)
    if len(local_weights) not in (_MIN_GROUPS, _MAX_WEIGHT_GROUPS):
        raise ValueError(
            f"prefetch supports 2 or 3 weight groups (the kernel entry is fixed by group count), "
            f"got {len(local_weights)} groups"
        )
    flats, sizes = [], []
    dtype = None
    for g, weight in enumerate(local_weights):
        if not isinstance(weight, torch.Tensor):
            raise TypeError(
                f"group {g} weight must be a torch.Tensor, got {type(weight).__name__}"
            )
        if weight.dim() < 2 or int(weight.shape[0]) != int(epn):
            raise ValueError(
                f"group {g} weight shape should be (epn, ...) >= 2 dims, got {tuple(weight.shape)}"
            )
        if not weight.is_contiguous():
            raise ValueError(f"group {g} must be contiguous (flattening precondition)")
        if dtype is None:
            dtype = weight.dtype
        elif weight.dtype != dtype:
            raise TypeError(
                f"dtype across multiple weight groups must be consistent (group {g} {weight.dtype} != {dtype})"
            )
        w = int(weight.numel() // int(epn))
        flats.append(weight.reshape(int(epn), w))
        sizes.append(w)
    if dtype not in _WEIGHT_DTYPES:
        raise TypeError(
            "weight dtype supports only bf16 / fp16 / float8_e4m3fn / float8_e5m2 "
            f"(dtype is final, uint8 not supported), got {dtype}"
        )
    if context is not None:
        frozen = getattr(context, "weight_dtype", None)
        if frozen is None:
            context.weight_dtype = dtype  # 裸 API：首调冻结
        elif frozen != dtype:
            raise TypeError(
                f"weight dtype does not match the frozen value (construction/first call {frozen}, this time {dtype}) "
                "— dtype goes into the compile key and views and must not drift at runtime; please rebuild or convert the weights with a consistent dtype"
            )
    return tuple(flats), _as_sizes(sizes), dtype


def _normalize_scales(local_scales, epn, num_weight_groups, weight_dtype):
    """归一化 scale 组；fp8 权重必须传，bf16/fp16 不可传。"""
    if local_scales is None:
        if _is_fp8_weight(weight_dtype):
            raise ValueError(
                "mxfp8 contract: fp8 weights (e4m3fn/e5m2) => must pass local_scales "
                "(ue8m0 block scale pushed along with the weights; bf16/fp16 shapes pass no scale)"
            )
        return (), ()
    if not _is_fp8_weight(weight_dtype):
        raise ValueError(
            "mxfp8 contract: local_scales supports only fp8 weights (e4m3fn/e5m2), "
            f"bf16/fp16 weights cannot pass them, got weight dtype {weight_dtype}"
        )
    if isinstance(local_scales, torch.Tensor):
        raise TypeError(
            "local_scales must be a list/tuple of the same length as the weight groups "
            f"(each group [epn, ...] float8_e8m0fnu, {num_weight_groups} groups in total) "
            "— single tensor not supported"
        )
    local_scales = tuple(local_scales)
    if len(local_scales) != num_weight_groups:
        raise ValueError(
            f"local_scales length must equal the weight group count {num_weight_groups} (same group, same order "
            f"— the quantized GEMM consumes (weights, scales) in pairs), "
            f"got {len(local_scales)} groups"
        )
    flats, sizes = [], []
    for g, sc in enumerate(local_scales):
        if sc.dim() < 2 or int(sc.shape[0]) != int(epn):
            raise ValueError(
                f"group {g} scale shape should be (epn, ...) >= 2 dims, got {tuple(sc.shape)}"
            )
        if not sc.is_contiguous():
            raise ValueError(
                f"group {g} scale must be contiguous (flattening precondition)"
            )
        if sc.dtype != torch.float8_e8m0fnu:
            raise TypeError(
                f"group {g} scale must be float8_e8m0fnu (MX standard ue8m0 encoding), "
                f"got {sc.dtype}"
            )
        s = int(sc.numel() // int(epn))
        if s <= 0 or s % SCALE_ALIGN_BYTES:
            padded = (
                (s + SCALE_ALIGN_BYTES - 1) // SCALE_ALIGN_BYTES * SCALE_ALIGN_BYTES
            )
            raise ValueError(
                f"group {g} scale row width Sg={s} must be positive and a multiple of {SCALE_ALIGN_BYTES}B "
                f"(alignment constraint); please pad to {padded}B "
                f"(the consumer side decodes by the padded row width)"
            )
        flats.append(sc.reshape(int(epn), s))
        sizes.append(s)
    return tuple(flats), tuple(sizes)


def _require_npu(tensors, name):
    for g, t in enumerate(tensors):
        if t.device.type != "npu":
            raise ValueError(f"{name}[{g}] must be on NPU, got {t.device}")


def _validate_etc(context, experts_to_copy, epn):
    if not isinstance(experts_to_copy, torch.Tensor):
        raise TypeError("experts_to_copy must be an int32 Tensor")
    if experts_to_copy.dtype != torch.int32:
        raise TypeError(f"experts_to_copy must be int32, got {experts_to_copy.dtype}")
    expected = (int(context.rank_size), int(epn))
    if experts_to_copy.dim() != 2 or tuple(experts_to_copy.shape) != expected:
        raise ValueError(
            f"experts_to_copy shape should be {expected}, got {tuple(experts_to_copy.shape)}"
        )
    if experts_to_copy.device.type != "npu":
        raise ValueError("experts_to_copy must be on NPU")
    if not experts_to_copy.is_contiguous():
        raise ValueError("experts_to_copy must be contiguous")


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
    # per-pair 批路径（urma_mesh_open + WQE 编码器），加权分区随批路径关闭
    # （weighted_active 要求 urma_batch）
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
                "URMA only supports the shared single-connection form "
                "(ctx.urmaConnection carries all peers); the current setup is the "
                "grouped fallback form — please confirm shared connection setup succeeded"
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
                f"URMA weight row width {row_bytes} B needs {slices} in-row slices, "
                f"exceeding the compile-time unroll cap of {URMA_MAX_ROW_SLICES} slices "
                f"(single-write cap {URMA_MAX_WRITE_BYTES} B) — "
                "please reduce the row width"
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
        sizes,
        scale_sizes,
        weight_bytes,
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

    @aot.export("prefetch_weight")
    def export_prefetch_weight():
        """预编译一份代表性配置（等宽 3 组 W=512，R=4，URMA）。

        epn 为运行期 Dim，故一份 program 覆盖该形状下所有 epn。
        """
        sizes, weight_bytes, rank_size = (512, 512, 512), 2, 4
        _get_push_program(
            sizes,
            (),
            weight_bytes,
            rank_size,
            None,
            weighted=True,
            transport="URMA",
        )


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
