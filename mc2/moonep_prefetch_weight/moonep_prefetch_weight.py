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
- 推送 kernel 为 URMA 单传输（``prefetch_weight_urma.py``，``@kernel``
  元类不支持子类化故独立文件）：本模块持有
  契约归一化（组数/组宽/dtype）、workspace 视图、加权分区 assignment 与
  编译键（``_PushConfig``）的 host 单一真源，``_get_push_program``
  编译/复用 URMA program 缓存；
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
    prefetch_weight_off,
    reduce_stg_off,
    resident_blocks,
    sync_transport_stream,
    window_stride_bytes,
    workspace_base,
)
from moonep_epoch import next_barrier_epoch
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
# 推送 program 模块级 memo（cfg 派生输入全键——命中直接返回 program
# 对象，跳过 pad 槽派生/块布局/断言/NamedTuple 构建链；get_urma_program
# 的 cfg 键控缓存仍为编译真源，本 memo 只免键派生）
_PROGRAM_MEMO = {}
# 推送块加权分区（URMA 批路径形态常量）：host 按 etc 每紧凑 peer 有效
# 槽数把 block 按数据量比例分配给 peer（每 peer 至少一块），块内领连续
# 有效行段——等数布局（每 peer 等块数或 block-per-peer）仅在非批形态
# 使用。模式位进 program 键隔离编译缓存；当前恒开（等数布局路径为非批
# 形态保留）
_PREFETCH_WEIGHTED = True
# 行分片上限（与 reduce 归并的行分片同构）：每 peer 最多 8 个 block
# 并发驱动其链路（跨 supernode 链路单核仅 ~26 GB/s，需多核聚合）。
_PUSH_SPLIT = 8


def _push_block_limit():
    """并发负载下的 push block 上限。"""
    return resident_blocks(_MAX_PUSH_BLOCKS)


_MAX_WEIGHT_GROUPS = 3  # 权重组槽上限（2 组时第 3 槽不参与推送）
_MAX_SCALE_GROUPS = 3  # scale 组槽上限（fp8 形态每组权重配一个 scale 组）
_MAX_GROUPS = _MAX_WEIGHT_GROUPS + _MAX_SCALE_GROUPS  # kernel 入口固定 6 张量槽
_MIN_GROUPS = 2  # 支持的权重组数下限
_BITS_PER_BYTE = 8
# 运行期 epn 维度上限（E=MAX_E、R=2 最小编组）——UB 扫描缓冲按该容量
# 静态分配，运行期经动态 tile 收窄到实际 epn；Dim 上限同源
_MAX_EPN = MAX_E // 2


def _etc_row_capacity(rank_size):
    """etc 行表每行专家容量上限（编译期值）。

    行表行数即 rank 数、每行承载一个 peer 的 etc 条目，运行期 epn
    上界为 ceil(MAX_E / rank_size)（E 取域内最大、分片最不均衡）。
    rank 数进编译键，故容量编译期可算；按 rank 数取容量使高 rank
    形态的行表体积从定值 512 列（R=128 时 128×512×4B=256KiB，超出
    kernel UB 预算）收窄到 rank 比例规模（R=128 时 8 列）。
    """
    return (MAX_E + int(rank_size) - 1) // int(rank_size)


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


# ---------------------------------------------------------------------------
# 设备侧 UB 构造点（两传输 kernel 模块共用——构造函数留在本模块，
# kernel trace 期经函数体解析 Buffer 名）
# ---------------------------------------------------------------------------
def make_ub_scan(epn):
    """(1, epn) int32 UB 扫描缓冲（etc 行与行号映射）。"""
    return Buffer(MemLoc.UB, dtypes.int32, make_layout((1, int(epn))))


def make_ub_scan_rows(rank_size, epn):
    """(rank_size, 32B 对齐行距) int32 UB 表（etc 全表一次进 UB 的统计
    扫描载体）。

    行距按 32B 对齐 padded：MTE2 行拷贝（GM2UB）的 UB 目的地址须
    32B 对齐——epn×4B 非 32 倍数的小 epn 形态（如 epn=4 的 16B 行）
    行距补齐到 32B；pad 列无人读（统计读按下标 e < epn）。
    """
    row_elems = ((int(epn) * 4 + 31) // 32) * 8
    return Buffer(MemLoc.UB, dtypes.int32, make_layout((int(rank_size), row_elems)))


def make_ub_epoch():
    """(1,) uint32 UB 标量（epoch 单读快照）。"""
    return Buffer(MemLoc.UB, dtypes.uint32, make_layout((1,)))


def make_ub_assign(n):
    """(n,) int64 UB（加权分派 kernel 侧直出的计数/余数/配额表）。"""
    return Buffer(MemLoc.UB, dtypes.int64, make_layout((int(n),)))


# ---------------------------------------------------------------------------
# 编译键与派发
# ---------------------------------------------------------------------------
class _PushConfig(NamedTuple):
    """推送程序编译键（纯形状/布局/传输维——rank 不进键）。

    epn 为运行期 Dim（kernel 从 ``gm_etc.shape[1]`` 读），不进键——
    同 shape/rank 不同 epn 共享同一 program；window_bytes 仅供 host
    视图/容量公式使用，不烘焙进 program。
    """

    rank_size: int
    sizes: tuple  # 6 槽元素宽（权重 3 + scale 3，缺省槽复用末组）
    elem_bytes: tuple  # 6 槽逐组要素字节宽（bf16 2B / fp8·scale 1B）
    ngroups: int  # 实际推送组数（权重组数 + scale 组数）
    nblk: int
    per_block: int
    transport: str  # 传输形态（effective_comm_model 键值）
    n_slices: int = 1  # 每 peer 行分片数（1 = block-per-peer）
    weighted: bool = False  # 加权分区模式位（块归属 kernel 侧直出）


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

    epn 运行期化不进键（kernel 从 ``gm_etc.shape[1]`` 读——同 rank/
    sizes 不同 epn 共享 program）。``transport``（``context.
    effective_comm_model``）为 URMA 族，经 ``prefetch_weight_urma.
    get_urma_program`` 编译/复用。稳态调用经 ``_PROGRAM_MEMO`` 直接
    复用 program，跳过键派生全链；memo 键含全部 cfg 派生输入，命中
    即同一 program 对象。
    """
    norm_transport = str(transport).strip().upper()
    # memo 键 = cfg 全部派生输入（epn/window_bytes 不进键——运行期值
    # /host 容量公式量，非 program 维度）
    sizes_t = tuple(int(s) for s in weight_sizes)
    scales_t = tuple(int(s) for s in scale_sizes) if scale_sizes else ()
    wb_i = int(weight_bytes)
    memo_key = (
        sizes_t,
        scales_t,
        wb_i,
        int(rank_size),
        None if block_limit is None else int(block_limit),
        bool(weighted),
        norm_transport,
    )
    hit = _PROGRAM_MEMO.get(memo_key)
    if hit is not None:
        return hit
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
    if norm_transport in ("CLOS_ONLY", "FULLMESH_ONLY", "CLOS_FULLMESH_DUALPLANE"):
        n_slices = 1
        # 共享单连接 / per-pair 连接 jetty 上限（block i 独占 jetty i）
        # ——launch 断言
        check_urma_block_limit(nblk, "prefetch push blocks")
    cfg = _PushConfig(
        int(rank_size),
        tuple(sizes),
        tuple(elem6),
        ngroups,
        nblk,
        per_blk,
        norm_transport,
        n_slices,
        bool(weighted),
    )
    prog = get_urma_program(cfg)
    _PROGRAM_MEMO[memo_key] = prog
    return prog


# ---------------------------------------------------------------------------
# Host 参数与视图辅助
# ---------------------------------------------------------------------------
def _dsl_dtype(elem_bytes):
    """元素字节宽 → DSL dtype（2B=bf16，1B=uint8）。"""
    if elem_bytes == 2:
        return dtypes.bfloat16
    return dtypes.uint8


# 模块级导入钉住本目录的 urma 实现（延迟导入在调用期解析裸名——同名的
# 轮子 op_dsl 平铺模块若已注入 sys.path[0] 会抢先命中；本导入置于
# urma 侧反向引用的全部符号（_MAX_GROUPS/_dsl_dtype/make_ub_*）定义后，
# 环在此处可解）。
from prefetch_weight_urma import get_urma_program  # noqa: E402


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
            f"window group count mismatch (existing {context.layout_groups}, "
            f"this time {len(widths)}), which would cause publish-region overlap"
        )
    if context.layout_widths is None:
        context.layout_widths = tuple(int(w) for w in widths)
    elif tuple(int(w) for w in widths) != context.layout_widths:
        raise RuntimeError(
            f"window group width mismatch (existing {context.layout_widths}, "
            f"this time {tuple(widths)}) ({what}): a width change would "
            f"misalign the gradient-slot-region base and overlap "
            f"publish/slot regions"
        )
    scale_widths = tuple(int(s) for s in scale_widths) if scale_widths else ()
    if context.layout_scale_widths is None:
        context.layout_scale_widths = scale_widths
    elif scale_widths != context.layout_scale_widths:
        raise RuntimeError(
            f"scale group width mismatch (existing {context.layout_scale_widths}, "
            f"this time {scale_widths}) ({what}): scale rotates with the "
            f"window, a width change would misalign the window stride"
        )


def _create_weight_views(context, epn, sizes, scale_sizes, *, dtype):
    """创建（或复用）权重视图 ``[2*epn, Wg]``。

    缓存命中路径只做键查询：组数/组宽/scale 宽的首调冻结与布局对齐
    校验（``_freeze_layout`` / ``group_row_offsets``）都在首次创建时
    已对同一 (epn, sizes, scale_sizes) 组合执行过——后续同键调用结果
    确定（校验必过），异键调用落 miss 分支照常校验报错，守卫语义
    逐位等价。
    """
    key = ("views", int(epn), tuple(sizes), dtype)
    cached = context.weight_views.get(key)
    if cached is not None:
        return cached
    sizes = _as_sizes(sizes)
    scale_sizes = tuple(int(s) for s in scale_sizes) if scale_sizes else ()
    weight_bytes = int(dtype.itemsize)
    group_row_offsets(
        epn, tuple(int(w) * weight_bytes for w in sizes) + tuple(scale_sizes)
    )
    _freeze_layout(context, sizes, scale_sizes, what="prefetch 权重视图")
    if context.last_plan_shape is None:
        raise RuntimeError(
            "creating weight views requires context.last_plan_shape to be "
            "set first (input shape and window layout)"
        )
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
    """创建（或复用）scale 视图 ``[2*epn, Sg]``。

    缓存命中路径只做键查询（与 ``_create_weight_views`` 同款：校验在
    miss 分支执行，同键必过、异键照常报错）。
    """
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
    scale_sizes = _as_sizes(scale_sizes)
    group_row_offsets(
        epn, tuple(int(w) * weight_bytes for w in weight_sizes) + tuple(scale_sizes)
    )
    _freeze_layout(context, weight_sizes, scale_sizes, what="prefetch scale 视图")
    weight_bytes_total = sum(int(w) for w in weight_sizes) * weight_bytes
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
    """把每组前 epn 行写入视图 home 段；同址时跳过。

    同址判定用视图基址（``view_w[:epn]`` 首行即视图第 0 行，基址相同
    ——免逐组切片视图创建）。
    """
    for real_w, view_w in zip(local_weights, views):
        if real_w.data_ptr() == view_w.data_ptr():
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
            "local_weights must be a 2/3-group list/tuple (each group "
            "[epn, ...]) — single tensor not supported"
        )
    local_weights = tuple(local_weights)
    if len(local_weights) not in (_MIN_GROUPS, _MAX_WEIGHT_GROUPS):
        raise ValueError(
            f"prefetch supports 2 or 3 weight groups (the kernel entry is "
            f"fixed by group count), got {len(local_weights)} groups"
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
                f"group {g} weight shape should be (epn, ...) >= 2 dims, "
                f"got {tuple(weight.shape)}"
            )
        if not weight.is_contiguous():
            raise ValueError(f"group {g} must be contiguous (flattening precondition)")
        if dtype is None:
            dtype = weight.dtype
        elif weight.dtype != dtype:
            raise TypeError(
                f"dtype across multiple weight groups must be consistent "
                f"(group {g} {weight.dtype} != {dtype})"
            )
        w = int(weight.numel() // int(epn))
        if weight.dim() == 2:
            # 已是 (epn, w) 连续 2D——reshape 同形状返回本张量，免
            # aten dispatch（kernel 操作数同对象，逐位等价）
            flats.append(weight)
        else:
            flats.append(weight.reshape(int(epn), w))
        sizes.append(w)
    if dtype not in _WEIGHT_DTYPES:
        raise TypeError(
            "weight dtype supports only bf16 / fp16 / float8_e4m3fn / "
            f"float8_e5m2 (dtype is final, uint8 not supported), got {dtype}"
        )
    if context is not None:
        frozen = getattr(context, "weight_dtype", None)
        if frozen is None:
            context.weight_dtype = dtype  # 裸 API：首调冻结
        elif frozen != dtype:
            raise TypeError(
                f"weight dtype does not match the frozen value "
                f"(construction/first call {frozen}, this time {dtype}) "
                "— dtype goes into the compile key and views and must not "
                "drift at runtime; please rebuild or convert the weights "
                "with a consistent dtype"
            )
    return tuple(flats), _as_sizes(sizes), dtype


def _normalize_scales(local_scales, epn, num_weight_groups, weight_dtype):
    """归一化 scale 组；fp8 权重必须传，bf16/fp16 不可传。"""
    if local_scales is None:
        if _is_fp8_weight(weight_dtype):
            raise ValueError(
                "mxfp8 contract: fp8 weights (e4m3fn/e5m2) => must pass "
                "local_scales (ue8m0 block scale pushed along with the "
                "weights; bf16/fp16 shapes pass no scale)"
            )
        return (), ()
    if not _is_fp8_weight(weight_dtype):
        raise ValueError(
            "mxfp8 contract: local_scales supports only fp8 weights "
            f"(e4m3fn/e5m2), bf16/fp16 weights cannot pass them, got "
            f"weight dtype {weight_dtype}"
        )
    if isinstance(local_scales, torch.Tensor):
        raise TypeError(
            "local_scales must be a list/tuple of the same length as the "
            f"weight groups (each group [epn, ...] float8_e8m0fnu, "
            f"{num_weight_groups} groups in total) — single tensor not "
            "supported"
        )
    local_scales = tuple(local_scales)
    if len(local_scales) != num_weight_groups:
        raise ValueError(
            f"local_scales length must equal the weight group count "
            f"{num_weight_groups} (same group, same order — the quantized "
            f"GEMM consumes (weights, scales) in pairs), got "
            f"{len(local_scales)} groups"
        )
    flats, sizes = [], []
    for g, sc in enumerate(local_scales):
        if sc.dim() < 2 or int(sc.shape[0]) != int(epn):
            raise ValueError(
                f"group {g} scale shape should be (epn, ...) >= 2 dims, "
                f"got {tuple(sc.shape)}"
            )
        if not sc.is_contiguous():
            raise ValueError(
                f"group {g} scale must be contiguous (flattening precondition)"
            )
        if sc.dtype != torch.float8_e8m0fnu:
            raise TypeError(
                f"group {g} scale must be float8_e8m0fnu (MX standard ue8m0 "
                f"encoding), got {sc.dtype}"
            )
        s = int(sc.numel() // int(epn))
        if s <= 0 or s % SCALE_ALIGN_BYTES:
            padded = (
                (s + SCALE_ALIGN_BYTES - 1) // SCALE_ALIGN_BYTES * SCALE_ALIGN_BYTES
            )
            raise ValueError(
                f"group {g} scale row width Sg={s} must be positive and a "
                f"multiple of {SCALE_ALIGN_BYTES}B (alignment constraint); "
                f"please pad to {padded}B (the consumer side decodes by the "
                f"padded row width)"
            )
        if sc.dim() == 2:
            # 同 _normalize_groups：2D 连续 (epn, s) 免 reshape dispatch
            flats.append(sc)
        else:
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
    # 传输形态（端口策略 comm_alg 构造期绑定；拓扑自适应
    # 后的实际形态经 effective_comm_model 折算——共享建连被端点一致性
    # 拒绝的 fullmesh-only 机型自动转 FULLMESH_ONLY）：批路径仅认共享单连
    # 接形态（urma_batch 为 CLOS_ONLY）；FULLMESH_ONLY（自动降级形态）走
    # per-pair 批路径（urma_mesh_open_addr + WQE 编码器），加权分区随批路径关闭
    # （weighted_active 要求 urma_batch）
    ecm = context.effective_comm_model
    rank_size = context.rank_size
    # pack 表为唯一装载形态：构造期（Buffer）写入 plan 区尾部的 SQE
    # 不变字表必须就绪——R 超出打包表容量或表未随上下文构建时显式报错
    if not getattr(context, "pack_tables_valid", False):
        raise RuntimeError(
            "prefetch_weight requires the construction-time URMA pack "
            "tables (written by moonep.Buffer at construction; requires "
            "2 <= rank_size <= pack-table capacity and a shared/fullmesh "
            "connection form) — construct the context via moonep.Buffer"
        )
    urma_batch = ecm in ("CLOS_ONLY", "CLOS_FULLMESH_DUALPLANE")
    if urma_batch and rank_size > 1:
        # 批路径 kernel 侧 urma_ctx_open 只认共享单连接（ctx.urmaConnection）；
        # 逐 peer 表 / 分组兜底形态（connectionTable 承载）与其不兼容
        shared_form = (
            context.connection_table is None
            and len(context.urma_connections or ()) == 1
        )
        if not shared_form:
            raise RuntimeError(
                "URMA only supports the shared single-connection form "
                "(ctx.urmaConnection carries all peers); the current setup "
                "is the grouped fallback form — please confirm shared "
                "connection setup succeeded"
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
    if ecm in ("CLOS_ONLY", "FULLMESH_ONLY", "CLOS_FULLMESH_DUALPLANE"):
        # URMA 单笔写上限的使用点校验：按实际组行宽（含 W13 交织 2W 行
        # 与 scale 行）计算行内切片数，超编译期展开上限即报错——构造期
        # 只按等宽三组最宽行（W）校验
        row_bytes = max(
            [int(s) * weight_bytes for s in sizes] + [int(s) for s in scale_sizes]
        )
        slices = (row_bytes + URMA_MAX_WRITE_BYTES - 1) // URMA_MAX_WRITE_BYTES
        if slices > URMA_MAX_ROW_SLICES:
            raise ValueError(
                f"URMA weight row width {row_bytes}B needs {slices} "
                f"in-row slices, exceeding the compile-time unroll cap of "
                f"{URMA_MAX_ROW_SLICES} slices (single-write upper bound "
                f"{URMA_MAX_WRITE_BYTES}B) — please reduce the row width"
            )
    # 加权分区激活判定（共享单平面批路径）：block 数 ≥ 紧凑 peer 数（每
    # peer 至少一块——对端 per-sender flag 写者不缺位）；非批形态、块数
    # 不足或双平面字节配比分流时保持等数布局。判定为 context 级不变量
    # （建连/常驻核数在连接生命周期内固定），首调缓存
    weighted_active = getattr(context, "_pfw_weighted_active", None)
    if weighted_active is None:
        push_nblk, _, _ = _push_layout(rank_size, _push_block_limit())
        weighted_active = bool(
            _PREFETCH_WEIGHTED
            and ecm == "CLOS_ONLY"
            and urma_batch
            and rank_size > 1
            and push_nblk >= rank_size - 1
        )
        context._pfw_weighted_active = weighted_active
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
    op_stream = sync_transport_stream(context)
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
    _get_push_program(
        sizes,
        scale_sizes,
        weight_bytes,
        rank_size,
        _push_block_limit(),
        weighted=weighted_active,
        transport=ecm,
    )(
        *reals6,
        experts_to_copy,
        gm_epoch,
        context.ctx_tensor,
    )
    event = finish_op(context, async_finish, stream=op_stream)
    if async_finish:
        return (views, scale_views), event
    return views, scale_views


# ---------------------------------------------------------------------------
# AOT 注册（离线构建期预编译；源码树直跑不受影响）。@aot.export 任务
# 编译代表性 URMA 配置；__main__ 入口驱动 cannbotdsl.aot.build 供 CMake
# native 回退构建（入口文件名 = 算子目录名 moonep_prefetch_weight.py——
# enable_cannbotdsl_kernel 的 ${source_dir}/<op_name>.py 约定）。
# ---------------------------------------------------------------------------
try:
    from cannbotdsl import aot
except ImportError:  # 无 cannbotdsl -> 不注册（运行路径不受影响）
    aot = None

if aot is not None and hasattr(aot, "export"):

    @aot.export("prefetch_weight")
    def export_prefetch_weight():
        """预编译代表性配置（等宽 3 组 W=512，R=4，双平面形态）。

        双平面形态恒等数布局（weighted 加权分区仅 CLOS_ONLY 单平面
        形态激活——host 激活门互斥）。
        """
        sizes, weight_bytes, rank_size = (512, 512, 512), 2, 4
        _get_push_program(
            sizes,
            (),
            weight_bytes,
            rank_size,
            weighted=False,
            transport="CLOS_FULLMESH_DUALPLANE",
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
