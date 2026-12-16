# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""prefetch_weight：将本地专家权重及可选 MX scale push 到各 rank 的预取槽。

输入为 2/3 组 ``[epn, ...]`` 权重；fp8 权重须配对提供
``float8_e8m0fnu`` block scale，scale 行宽按 32B 对齐。返回
``(weights, scales)``，其中前 ``epn`` 行为 home 段，后 ``epn`` 行为预取槽。

host 侧负责参数与布局校验、workspace 视图、block 分配和 program 缓存；
URMA push kernel 位于 ``prefetch_weight_urma.py``。workspace 视图由 context
缓存并随 Buffer 复用，首次调用固定布局。``experts_to_copy`` 决定 push 目标，
对端 per-sender flag 提供本批 push 的通信完成与数据可见性证明。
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
from _moonep_errors import _moonep_error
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
# program 查询缓存；编译缓存由 get_urma_program 维护。
_PROGRAM_MEMO = {}
# URMA batch push 使用加权 block 分配（每 peer 至少一块）；其他形态使用等数布局。
_PREFETCH_WEIGHTED = True
# 每 peer 的 push 并发上限；跨 supernode 单核带宽约 26 GB/s。
_PUSH_SPLIT = 8


def _push_block_limit():
    """返回当前资源约束下的 push block 上限。"""
    return resident_blocks(_MAX_PUSH_BLOCKS)


_MAX_WEIGHT_GROUPS = 3
_MAX_SCALE_GROUPS = 3
_MAX_GROUPS = (
    _MAX_WEIGHT_GROUPS + _MAX_SCALE_GROUPS
)  # kernel 固定接收 3 组权重 + 3 组 scale。
_MIN_GROUPS = 2
_BITS_PER_BYTE = 8
# UB 扫描缓冲按最大 epn 静态分配，运行期 tile 使用实际 epn。
_MAX_EPN = MAX_E // 2


def _etc_row_capacity(rank_size):
    """返回 etc 行表的编译期行容量。

    行容量为 ``ceil(MAX_E / rank_size)``；``rank_size`` 已进入编译键，
    按实际 rank 数分配可避免固定 512 列超出 kernel UB 预算。
    """
    return (MAX_E + int(rank_size) - 1) // int(rank_size)


_WEIGHT_DTYPES = (
    torch.bfloat16,
    torch.float16,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
)


def _is_fp8_weight(dtype):
    """判断权重 dtype 是否为支持的 FP8 类型。"""
    return dtype in (torch.float8_e4m3fn, torch.float8_e5m2)


def _push_layout(rank_size, block_limit=None):
    """返回 push block 布局 ``(nblk, per_block, n_slices)``。"""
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


def make_ub_scan(epn):
    """创建 etc 行与行号映射的 int32 UB 扫描缓冲。"""
    return Buffer(MemLoc.UB, dtypes.int32, make_layout((1, int(epn))))


def make_ub_scan_rows(rank_size, epn):
    """创建 etc 全表的 int32 UB 缓冲区，行距按 32B 对齐。"""
    row_elems = ((int(epn) * 4 + 31) // 32) * 8
    return Buffer(MemLoc.UB, dtypes.int32, make_layout((int(rank_size), row_elems)))


def make_ub_epoch():
    """创建单个 epoch 快照的 uint32 UB 标量。"""
    return Buffer(MemLoc.UB, dtypes.uint32, make_layout((1,)))


def make_ub_assign(n):
    """创建加权分配使用的 int64 UB 表。"""
    return Buffer(MemLoc.UB, dtypes.int64, make_layout((int(n),)))


class _PushConfig(NamedTuple):
    rank_size: int
    sizes: tuple  # 6 槽元素宽（权重 3 + scale 3，缺省槽复用末组）
    elem_bytes: tuple  # 6 槽逐组要素字节宽（bf16 2B / fp8·scale 1B）
    ngroups: int
    nblk: int
    per_block: int
    transport: str
    n_slices: int = 1  # 每 peer 行分片数（1 = block-per-peer）
    weighted: bool = False
    epn: int = 0  # 每 rank 的本地专家数，计入编译键


def _get_push_program(
    weight_sizes,
    scale_sizes,
    weight_bytes,
    rank_size,
    epn,
    block_limit=None,
    *,
    weighted=False,
    transport,
):
    """编译或复用与 ``_PushConfig`` 对应的 prefetch push program。"""
    norm_transport = str(transport).strip().upper()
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
        int(epn),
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
        # URMA 形态 block i 独占 jetty i，block 数不能超过共享连接上限。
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
        int(epn),
    )
    prog = get_urma_program(cfg)
    _PROGRAM_MEMO[memo_key] = prog
    return prog


def _dsl_dtype(elem_bytes):
    """元素字节宽 → DSL dtype（2B=bf16，1B=uint8）。"""
    if elem_bytes == 2:
        return dtypes.bfloat16
    return dtypes.uint8


# 延迟导入，避免 op_dsl 的 sys.path 平铺模块遮蔽同名模块。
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
    raise TypeError(
        _moonep_error(
            f"unsupported view dtype {dtype}",
            "Use bf16, fp16, e4m3fn, e5m2, e8m0fnu, uint8 or fp32 weights and scales",
        ),
    )


def _as_sizes(sizes):
    """归一化每组件宽（元素数），要求为正。"""
    sizes = tuple(int(s) for s in sizes)
    if not sizes or any(s <= 0 for s in sizes):
        raise ValueError(
            _moonep_error(
                f"each tensor you pass must have a positive row width "
                f"(elements per row), got {sizes}",
                "Check the shapes of local_weights/local_scales; every tensor "
                "must be non-empty",
            ),
        )
    return sizes


def _freeze_layout(context, widths, scale_widths, *, what):
    """固定首次调用的组数及权重/scale 行宽，后续调用必须保持一致。"""
    if context.layout_groups is None:
        context.layout_groups = len(widths)
    elif context.layout_groups != len(widths):
        raise RuntimeError(
            _moonep_error(
                f"the number of weight tensors should be {context.layout_groups}, but got {len(widths)}",
                "Pass the same set of weight arguments (same count) on every "
                "call; re-create the Buffer if the model structure changes",
            ),
        )
    if context.layout_widths is None:
        context.layout_widths = tuple(int(w) for w in widths)
    elif tuple(int(w) for w in widths) != context.layout_widths:
        raise RuntimeError(
            _moonep_error(
                f"the row widths of the weight tensors should be {context.layout_widths}, but got {tuple(widths)}",
                "Pass tensors with the same shapes on every call, or "
                "re-create the Buffer",
            ),
        )
    scale_widths = tuple(int(s) for s in scale_widths) if scale_widths else ()
    if context.layout_scale_widths is None:
        context.layout_scale_widths = scale_widths
    elif scale_widths != context.layout_scale_widths:
        raise RuntimeError(
            _moonep_error(
                f"the scale row widths should be {context.layout_scale_widths}, but got {scale_widths}",
                "Pass local_*_scales with the same shapes on every call, or "
                "re-create the Buffer",
            ),
        )


def _create_weight_views(context, epn, sizes, scale_sizes, *, dtype):
    """创建或复用 workspace 中的权重视图 ``[2*epn, Wg]``。"""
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
            _moonep_error(
                "prefetch_weight() was called before dispatch() created a plan "
                "for this Buffer",
                "Run dispatch() before calling prefetch_weight() on this context",
            ),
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
    # 不初始化 prefetch 槽：整段填充会与对端 push 竞态，覆盖已到达数据。
    context.weight_views[key] = views
    return views


def _create_scale_views(context, epn, weight_sizes, scale_sizes, *, weight_bytes=2):
    """创建或复用 workspace 中的 scale 视图 ``[2*epn, Sg]``。"""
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
    """把每组前 epn 行写入视图 home 段；同址时跳过。"""
    for real_w, view_w in zip(local_weights, views):
        if real_w.data_ptr() == view_w.data_ptr():
            continue
        if real_w.dtype.itemsize == 1:
            view_w[:epn].view(torch.uint8).copy_(real_w.view(torch.uint8))
        else:
            view_w[:epn] = real_w


def _window_bytes(epn, sizes, scale_sizes, weight_bytes):
    """返回权重发布区的单槽 LCM 对齐步长（字节），与 kernel 布局一致。"""
    return window_stride_bytes(epn, sizes, scale_sizes or None, weight_bytes)


def _normalize_groups(local_weights, epn, context=None):
    """归一化 2/3 组权重，返回 ``(flats, widths, dtype)``。"""
    epn = int(epn)
    if epn <= 0:
        raise ValueError(
            _moonep_error(
                f"experts_per_rank should be positive, but got {epn}",
                "Pass experts_per_rank = E // R for the current Buffer",
            ),
        )
    if isinstance(local_weights, torch.Tensor):
        raise TypeError(
            _moonep_error(
                "local_weights must be a list/tuple of weight tensors, not a "
                "single tensor",
                "Pass (local_gate_weight, local_up_weight, local_down_weight), "
                "or (local_gate_up_weight, local_down_weight)",
            ),
        )
    local_weights = tuple(local_weights)
    if len(local_weights) not in (_MIN_GROUPS, _MAX_WEIGHT_GROUPS):
        raise ValueError(
            _moonep_error(
                f"local_weights must contain 2 or 3 tensors (one per projection), "
                f"got {len(local_weights)}",
                "Pass (local_gate_weight, local_up_weight, local_down_weight), "
                "or (local_gate_up_weight, local_down_weight)",
            ),
        )
    if len(local_weights) == _MAX_WEIGHT_GROUPS:
        weight_names = ("local_gate_weight", "local_up_weight", "local_down_weight")
    else:
        weight_names = ("local_gate_up_weight", "local_down_weight")
    flats, sizes = [], []
    dtype = None
    for g, weight in enumerate(local_weights):
        if not isinstance(weight, torch.Tensor):
            raise TypeError(
                _moonep_error(
                    f"the {weight_names[g]} argument should be a torch.Tensor, but got {type(weight).__name__}",
                    "Pass each weight projection as a tensor shaped "
                    "[experts_per_rank, ...]",
                ),
            )
        if weight.dim() < 2 or int(weight.shape[0]) != int(epn):
            raise ValueError(
                _moonep_error(
                    f"the {weight_names[g]} argument should have at least 2 dimensions with shape[0] == experts_per_rank ({epn}), but got shape {tuple(weight.shape)}",
                    f"Reshape {weight_names[g]} to "
                    "[experts_per_rank, ...] (flatten the remaining dimensions)",
                ),
            )
        if not weight.is_contiguous():
            raise ValueError(
                _moonep_error(
                    f"the {weight_names[g]} argument must be contiguous",
                    f"Call .contiguous() on {weight_names[g]} before calling "
                    "prefetch_weight()",
                ),
            )
        if dtype is None:
            dtype = weight.dtype
        elif weight.dtype != dtype:
            raise TypeError(
                _moonep_error(
                    f"all weight arguments should share one dtype: {weight_names[g]} is {weight.dtype}, but earlier arguments are {dtype}",
                    "Cast local_gate_weight/local_up_weight/local_down_weight "
                    "(or local_gate_up_weight/local_down_weight) to one dtype",
                ),
            )
        if weight.dtype not in _WEIGHT_DTYPES:
            raise TypeError(
                _moonep_error(
                    f"the {weight_names[g]} argument dtype {weight.dtype} is "
                    f"not supported; weight dtype supports only bf16 / fp16 / "
                    f"float8_e4m3fn / float8_e5m2 (dtype is final, uint8 not "
                    f"supported)",
                    f"Cast {weight_names[g]} to bf16/fp16, or to "
                    f"float8_e4m3fn/e5m2 for mxfp8 weights",
                ),
            )
        w = int(weight.numel() // int(epn))
        if weight.dim() == 2:
            flats.append(weight)
        else:
            flats.append(weight.reshape(int(epn), w))
        sizes.append(w)
    if context is not None:
        frozen = getattr(context, "weight_dtype", None)
        if frozen is None:
            context.weight_dtype = dtype
        elif frozen != dtype:
            raise TypeError(
                _moonep_error(
                    f"{weight_names[0]} dtype mismatch: expected {frozen}, got {dtype}",
                    "Create the Buffer with the intended weight dtype, or convert the weights to it",
                ),
            )
    return tuple(flats), _as_sizes(sizes), dtype


def _normalize_scales(local_scales, epn, num_weight_groups, weight_dtype):
    """归一化 scale 组；fp8 权重必须传，bf16/fp16 不可传。"""
    if local_scales is None:
        if _is_fp8_weight(weight_dtype):
            raise ValueError(
                _moonep_error(
                    "fp8 weights (e4m3fn/e5m2) should be paired with local_scales (ue8m0 block scale), but got none",
                    "Pass local_scales (one float8_e8m0fnu tensor per weight group, same order as the weights)",
                ),
            )
        return (), ()
    if not _is_fp8_weight(weight_dtype):
        raise ValueError(
            _moonep_error(
                f"local_scales should be used with fp8 weights (e4m3fn/e5m2), but got weight dtype {weight_dtype}",
                "Remove local_scales for bf16/fp16 weights, or use fp8 weights with mxfp8 scales",
            ),
        )
    if isinstance(local_scales, torch.Tensor):
        raise TypeError(
            _moonep_error(
                f"local_scales should be a list/tuple of {num_weight_groups} float8_e8m0fnu tensors, but got a single tensor",
                "Pass scales in the same order and count as the weight arguments",
            ),
        )
    local_scales = tuple(local_scales)
    if len(local_scales) != num_weight_groups:
        raise ValueError(
            _moonep_error(
                f"local_scales should contain one tensor per weight argument ({num_weight_groups}), but got {len(local_scales)}",
                "Pass one scale tensor per weight argument, in the same order",
            ),
        )
    if num_weight_groups == _MAX_WEIGHT_GROUPS:
        scale_names = ("local_gate_scales", "local_up_scales", "local_down_scales")
    else:
        scale_names = ("local_gate_up_scales", "local_down_scales")
    flats, sizes = [], []
    for g, sc in enumerate(local_scales):
        if sc.dim() < 2 or int(sc.shape[0]) != int(epn):
            raise ValueError(
                _moonep_error(
                    f"the {scale_names[g]} argument should have at least 2 dimensions with shape[0] == experts_per_rank ({epn}), but got shape {tuple(sc.shape)}",
                    f"Reshape {scale_names[g]} to [experts_per_rank, ...]",
                ),
            )
        if not sc.is_contiguous():
            raise ValueError(
                _moonep_error(
                    f"the {scale_names[g]} argument must be contiguous",
                    f"Call .contiguous() on {scale_names[g]} before calling "
                    "prefetch_weight()",
                ),
            )
        if sc.dtype != torch.float8_e8m0fnu:
            raise TypeError(
                _moonep_error(
                    f"the {scale_names[g]} argument must be float8_e8m0fnu "
                    f"(mxfp8 block scales), got {sc.dtype}",
                    f"Convert {scale_names[g]} to torch.float8_e8m0fnu",
                ),
            )
        s = int(sc.numel() // int(epn))
        if s <= 0 or s % SCALE_ALIGN_BYTES:
            padded = (
                (s + SCALE_ALIGN_BYTES - 1) // SCALE_ALIGN_BYTES * SCALE_ALIGN_BYTES
            )
            raise ValueError(
                _moonep_error(
                    f"the {scale_names[g]} argument row width should be a positive multiple of {SCALE_ALIGN_BYTES} bytes, but got {s}",
                    f"Pad the row width of {scale_names[g]} to {padded}",
                ),
            )
        if sc.dim() == 2:
            flats.append(sc)
        else:
            flats.append(sc.reshape(int(epn), s))
        sizes.append(s)
    return tuple(flats), tuple(sizes)


def _require_npu(tensors, name):
    """校验权重或 scale 张量均位于 NPU。"""
    if name == "local_weights":
        names = (
            ("local_gate_weight", "local_up_weight", "local_down_weight")
            if len(tensors) == 3
            else ("local_gate_up_weight", "local_down_weight")
        )
    elif name == "local_scales":
        names = (
            ("local_gate_scales", "local_up_scales", "local_down_scales")
            if len(tensors) == 3
            else ("local_gate_up_scales", "local_down_scales")
        )
    else:
        names = ()
    for g, t in enumerate(tensors):
        if t.device.type != "npu":
            label = names[g] if g < len(names) else f"{name}[{g}]"
            raise ValueError(
                _moonep_error(
                    f"the {label} argument should be on the NPU, but got {t.device}",
                    f"Move {label} to the NPU with .npu()",
                ),
            )


def _validate_etc(context, experts_to_copy, epn):
    """校验 experts_to_copy 的类型、dtype、形状、设备与连续性。"""
    if not isinstance(experts_to_copy, torch.Tensor):
        raise TypeError(
            _moonep_error(
                "experts_to_copy must be an int32 Tensor",
                "Pass plan.experts_to_copy from a dispatch() call",
            ),
        )
    if experts_to_copy.dtype != torch.int32:
        raise TypeError(
            _moonep_error(
                f"experts_to_copy should be int32, but got {experts_to_copy.dtype}",
                "Pass plan.experts_to_copy unchanged; do not cast the plan tensors",
            ),
        )
    expected = (int(context.rank_size), int(epn))
    if experts_to_copy.dim() != 2 or tuple(experts_to_copy.shape) != expected:
        raise ValueError(
            _moonep_error(
                f"experts_to_copy shape should be {expected}, got {tuple(experts_to_copy.shape)}",
                "Pass plan.experts_to_copy from a dispatch() call with the same E and group size",
            ),
        )
    if experts_to_copy.device.type != "npu":
        raise ValueError(
            _moonep_error(
                "experts_to_copy must be on NPU",
                "Use the plan returned by dispatch(); its tensors are already on the NPU",
            ),
        )
    if not experts_to_copy.is_contiguous():
        raise ValueError(
            _moonep_error(
                "experts_to_copy must be contiguous",
                "Use plan.experts_to_copy as returned by dispatch(); do not slice or transpose it",
            ),
        )


def prefetch_weight(
    context,
    experts_to_copy,
    local_weights,
    epn,
    *,
    local_scales=None,
    async_finish=False,
) -> _PrefetchResult:
    """按 experts_to_copy 将本地权重及可选 scale push 到各 rank 的预取槽。"""
    ecm = context.effective_comm_model
    rank_size = context.rank_size
    # pack 表在 Buffer 构造期写入；缺失时不得退化为逐 peer 打包。
    if not getattr(context, "pack_tables_valid", False):
        raise RuntimeError(
            _moonep_error(
                "This Buffer was created without the internal transfer metadata "
                "that prefetch_weight needs (this can happen with some "
                "topology fallbacks)",
                "Re-create the Buffer; if the problem persists, use comm_alg='auto'",
            ),
        )
    urma_batch = ecm in ("CLOS_ONLY", "CLOS_FULLMESH_DUALPLANE")
    if urma_batch and rank_size > 1:
        # URMA batch push 要求共享单连接；per-pair 表或分组回退与 kernel 寻址不兼容。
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
        # 按实际权重/scale 行宽计算行内分片数，并在发射前检查编译期展开上限。
        row_bytes = max(
            [int(s) * weight_bytes for s in sizes] + [int(s) for s in scale_sizes]
        )
        slices = (row_bytes + URMA_MAX_WRITE_BYTES - 1) // URMA_MAX_WRITE_BYTES
        if slices > URMA_MAX_ROW_SLICES:
            raise ValueError(
                _moonep_error(
                    f"URMA weight row width {row_bytes}B needs {slices} in-row slices, exceeding the compile-time unroll cap of {URMA_MAX_ROW_SLICES} slices (single-write upper bound {URMA_MAX_WRITE_BYTES}B) — please reduce the row width",
                    "Reduce H/Hp so that one weight row fits the URMA single-write slice limit",
                ),
            )
    # 加权分配须为每 peer 保留至少一个 block，确保 per-sender flag 有写者；判定在连接生命周期内固定并缓存。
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
        # 无 scale 时 pad 槽复用末组权重张量；kernel 不读取重复槽。
        reals6 = (*flats_k, *flats_k[-1:] * (_MAX_GROUPS - n_w))
    gm_epoch = next_barrier_epoch(context)
    _get_push_program(
        sizes,
        scale_sizes,
        weight_bytes,
        rank_size,
        epn,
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
