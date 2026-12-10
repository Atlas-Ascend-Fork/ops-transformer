# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""prefetch_weight：把本地专家权重（可选 MX scale）推到各 rank 的预取槽。

权重按命名参数成组传入（gate/up/down 或 fused gate_up/down），形状
``[epn, ...]``；fp8 权重必须成对提供 float8_e8m0fnu 的 block scale
（行宽 32B 对齐）。返回 ``(weights, scales)``：前 epn 行为本地专家，
后 epn 行为预取槽。

本模块是 host 侧单一真源：参数/布局校验、workspace 视图、加权块分配、
编译键与 program 缓存；实际推送 kernel 在 ``prefetch_weight_urma.py``。
推送目标由 experts_to_copy 决定，到达证明依赖对端 per-sender flag。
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
# 本 memo 只缓存 program 查找；真正的编译键缓存仍在 get_urma_program。
_PROGRAM_MEMO = {}
# URMA 批路径按数据量加权分配 block（每 peer 至少一块）；等数布局仅用于非批形态，模式位进编译键。
_PREFETCH_WEIGHTED = True
# 每个 peer 最多用 8 个 block 并发驱动链路；跨 supernode 单核约 26 GB/s，需要多核聚合。
_PUSH_SPLIT = 8


def _push_block_limit():
    """并发负载下的 push block 上限。"""
    return resident_blocks(_MAX_PUSH_BLOCKS)


_MAX_WEIGHT_GROUPS = 3  # 权重组槽上限（2 组时第 3 槽不参与推送）
_MAX_SCALE_GROUPS = 3  # scale 组槽上限（fp8 形态每组权重配一个 scale 组）
_MAX_GROUPS = _MAX_WEIGHT_GROUPS + _MAX_SCALE_GROUPS  # kernel 入口固定 6 张量槽
_MIN_GROUPS = 2
_BITS_PER_BYTE = 8
# UB 扫描缓冲按最坏 epn（E=MAX_E、R=2）静态分配，运行期用动态 tile 收窄到实际 epn。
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
)


def _is_fp8_weight(dtype):
    """是否 fp8 权重。"""
    return dtype in (torch.float8_e4m3fn, torch.float8_e5m2)


def _push_layout(rank_size, block_limit=None):
    """块布局：(nblk, per_block, n_slices)。"""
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
    """(1, epn) int32 UB 扫描缓冲（etc 行与行号映射）。"""
    return Buffer(MemLoc.UB, dtypes.int32, make_layout((1, int(epn))))


def make_ub_scan_rows(rank_size, epn):
    """(rank_size, 32B 对齐行距) int32 UB 表（etc 全表一次进 UB 的统计"""
    row_elems = ((int(epn) * 4 + 31) // 32) * 8
    return Buffer(MemLoc.UB, dtypes.int32, make_layout((int(rank_size), row_elems)))


def make_ub_epoch():
    """(1,) uint32 UB 标量（epoch 单读快照）。"""
    return Buffer(MemLoc.UB, dtypes.uint32, make_layout((1,)))


def make_ub_assign(n):
    """(n,) int64 UB（加权分派 kernel 侧直出的计数/余数/配额表）。"""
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
    epn: int = 0  # local experts per rank; part of compile key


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
    """按配置编译/复用推送程序；sizes/elem_bytes 进键，rank 不进键。"""
    norm_transport = str(transport).strip().upper()
    # memo 键只含编译期派生输入；epn/window_bytes 是运行期值，不进键。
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


# 延迟导入：op_dsl 的同名平铺模块可能已在 sys.path 前部，放在使用前可避免导入顺序问题。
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
    """首调定型组数、各组行宽和 scale 行宽；后续变化立即报错。"""
    if context.layout_groups is None:
        context.layout_groups = len(widths)
    elif context.layout_groups != len(widths):
        raise RuntimeError(
            _moonep_error(
                f"the number of weight tensors you pass changed from "
                f"{context.layout_groups} to {len(widths)}; the input layout "
                "must stay the same for the life of the Buffer",
                "Pass the same set of weight arguments (same count) on every "
                "call; re-create the Buffer if the model structure changes",
            ),
        )
    if context.layout_widths is None:
        context.layout_widths = tuple(int(w) for w in widths)
    elif tuple(int(w) for w in widths) != context.layout_widths:
        raise RuntimeError(
            _moonep_error(
                f"the row widths of the tensors you pass changed from "
                f"{context.layout_widths} to {tuple(widths)}; the input shapes "
                "must stay the same for the life of the Buffer",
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
                f"the scale row widths you pass changed from "
                f"{context.layout_scale_widths} to {scale_widths}; the input "
                "shapes must stay the same for the life of the Buffer",
                "Pass local_*_scales with the same shapes on every call, or "
                "re-create the Buffer",
            ),
        )


def _create_weight_views(context, epn, sizes, scale_sizes, *, dtype):
    """创建（或复用）权重视图 ``[2*epn, Wg]``。"""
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
    # 副本段不做本地初始化：空槽不参与计算，整段 fill 会与对端晚到的推送行竞态，把已到达的行抹掉。
    context.weight_views[key] = views
    return views


def _create_scale_views(context, epn, weight_sizes, scale_sizes, *, weight_bytes=2):
    """创建（或复用）scale 视图 ``[2*epn, Sg]``。"""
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
    """发布窗口总字节数（单槽 LCM 对齐步长——与 kernel SymBuffer 同式）。"""
    return window_stride_bytes(epn, sizes, scale_sizes or None, weight_bytes)


def _normalize_groups(local_weights, epn, context=None):
    """归一化 2/3 组权重，返回 ``(flats, widths, dtype)``。"""
    epn = int(epn)
    if epn <= 0:
        raise ValueError(
            _moonep_error(
                f"experts_per_rank must be positive, got {epn}",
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
                    f"the {weight_names[g]} argument must be a torch.Tensor, "
                    f"got {type(weight).__name__}",
                    "Pass each weight projection as a tensor shaped "
                    "[experts_per_rank, ...]",
                ),
            )
        if weight.dim() < 2 or int(weight.shape[0]) != int(epn):
            raise ValueError(
                _moonep_error(
                    f"the {weight_names[g]} argument must have at least 2 dimensions "
                    f"with shape[0] == experts_per_rank ({epn}), got shape "
                    f"{tuple(weight.shape)}",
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
                    f"all weight arguments must share one dtype: "
                    f"{weight_names[g]} is {weight.dtype}, but earlier "
                    f"arguments are {dtype}",
                    "Cast local_gate_weight/local_up_weight/local_down_weight "
                    "(or local_gate_up_weight/local_down_weight) to one dtype",
                ),
            )
        w = int(weight.numel() // int(epn))
        if weight.dim() == 2:
            # 已是 (epn, w) 连续 2D 时直接透传，省一次 reshape 派发，结果逐位等价。
            flats.append(weight)
        else:
            flats.append(weight.reshape(int(epn), w))
        sizes.append(w)
    if dtype not in _WEIGHT_DTYPES:
        raise TypeError(
            _moonep_error(
                f"weight dtype supports only bf16 / fp16 / float8_e4m3fn / float8_e5m2 (dtype is final, uint8 not supported), got {dtype}",
                "Cast the weights to bf16/fp16, or to float8_e4m3fn/e5m2 for mxfp8 weights",
            ),
        )
    if context is not None:
        frozen = getattr(context, "weight_dtype", None)
        if frozen is None:
            context.weight_dtype = dtype
        elif frozen != dtype:
            raise TypeError(
                _moonep_error(
                    f"weight dtype does not match the frozen value (construction/first call {frozen}, this time {dtype}) — dtype goes into the compile key and views and must not drift at runtime; please rebuild or convert the weights with a consistent dtype",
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
                    "mxfp8 contract: fp8 weights (e4m3fn/e5m2) => must pass local_scales (ue8m0 block scale pushed along with the weights; bf16/fp16 shapes pass no scale)",
                    "Pass local_scales (one float8_e8m0fnu tensor per weight group, same order as the weights)",
                ),
            )
        return (), ()
    if not _is_fp8_weight(weight_dtype):
        raise ValueError(
            _moonep_error(
                f"mxfp8 contract: local_scales supports only fp8 weights (e4m3fn/e5m2), bf16/fp16 weights cannot pass them, got weight dtype {weight_dtype}",
                "Remove local_scales for bf16/fp16 weights, or use fp8 weights with mxfp8 scales",
            ),
        )
    if isinstance(local_scales, torch.Tensor):
        raise TypeError(
            _moonep_error(
                f"local_scales must be a list/tuple with one float8_e8m0fnu "
                f"tensor per weight argument ({num_weight_groups} in total), "
                f"not a single tensor",
                "Pass scales in the same order and count as the weight arguments",
            ),
        )
    local_scales = tuple(local_scales)
    if len(local_scales) != num_weight_groups:
        raise ValueError(
            _moonep_error(
                f"local_scales must contain one tensor per weight argument "
                f"({num_weight_groups}), got {len(local_scales)}",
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
                    f"the {scale_names[g]} argument must have at least 2 dimensions "
                    f"with shape[0] == experts_per_rank ({epn}), got shape "
                    f"{tuple(sc.shape)}",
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
                    f"the {scale_names[g]} argument has row width {s}, which must "
                    f"be positive and a multiple of {SCALE_ALIGN_BYTES} bytes",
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
                    f"the {label} argument must be on the NPU, got {t.device}",
                    f"Move {label} to the NPU with .npu()",
                ),
            )


def _validate_etc(context, experts_to_copy, epn):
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
                f"experts_to_copy must be int32, got {experts_to_copy.dtype}",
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
    # per-pair 形态走 mesh 连接解析 + WQE 编码器；加权分区只在批路径生效。
    """按 experts_to_copy 把本地权重（+ 可选 scale）推到各 rank 的预取槽。"""
    ecm = context.effective_comm_model
    rank_size = context.rank_size
    # SQE 不变字表在 Buffer 构造期写入；表未就绪时必须显式报错，不能退化为逐 peer 打包。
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
        # 批路径只认共享单连接；逐 peer 表或分组兜底形态会与 kernel 寻址方式冲突。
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
        # 按实际行宽（含 W13 的 2W 行与 scale 行）计算行内切片数，超过编译期展开上限就在发核前拒绝。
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
    # 加权布局要求每 peer 至少一块，保证对端到达 flag 的写者不缺位；该判定在连接生命周期内固定，首调缓存。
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
