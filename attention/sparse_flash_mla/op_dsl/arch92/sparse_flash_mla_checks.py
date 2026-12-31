# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Input contracts and layout derivation for the arch92 SMLA DSL."""

import ctypes
from dataclasses import dataclass
import math
import numbers

import torch


_HEAD_DIM = 512
_BASE_TILE_SIZE = 128
_QUERY_HEAD_TILE_SIZE = 64
_MAX_QUERY_HEADS = 128
_TND_RANK = 3
_BSND_RANK = 4
_MASK_CAUSAL = 3
_MASK_SLIDING_WINDOW = 4


@dataclass(frozen=True)
class SparseN64Call:
    q: torch.Tensor
    ori_kv: torch.Tensor
    cmp_kv: object = None
    ori_sparse_indices: object = None
    cmp_sparse_indices: object = None
    ori_block_table: object = None
    cmp_block_table: object = None
    cu_seqlens_q: object = None
    cu_seqlens_ori_kv: object = None
    cu_seqlens_cmp_kv: object = None
    seqused_q: object = None
    seqused_ori_kv: object = None
    seqused_cmp_kv: object = None
    cmp_residual_kv: object = None
    ori_topk_length: object = None
    cmp_topk_length: object = None
    sinks: object = None
    metadata: object = None
    softmax_scale: float = 1.0
    cmp_ratio: int = 1
    ori_mask_mode: int = 0
    cmp_mask_mode: int = 0
    ori_win_left: int = -1
    ori_win_right: int = -1
    layout_q: str = "BSND"
    layout_kv: str = "BSND"
    topk_value_mode: int = 1
    return_softmax_lse: bool = False
    batch_consistency: bool = False

    @property
    def has_cmp(self):
        return self.cmp_kv is not None

    @property
    def is_ori_dense(self):
        return self.ori_sparse_indices is None

    @property
    def dense_kv(self):
        return self.is_ori_dense and self.cmp_sparse_indices is None

    @property
    def pa_mode(self):
        return self.layout_kv == "PA_BBND"


@dataclass(frozen=True)
class SparseN64Layout:
    rank: int
    batch_count: int
    query_rows_per_batch: int
    batch_mode: str
    cube_core_count: int
    lse_shape: tuple


# ACLNN represents these base storage formats as strided ND descriptors.
_ACL_BASE_FORMATS = (0, 1, 2, 30)
_INT32_LIMIT = 1 << 31
_MAX_PAGE_STRIDE = (1 << 32) - 1
_MAX_PAGE_SIZE = 1024
_METADATA_ALIGNMENT = 1024
_FA_WORDS = 9
_FD_WORDS = 8
_CMP_INPUTS = (
    "cmp_sparse_indices",
    "cmp_topk_length",
    "cmp_block_table",
    "seqused_cmp_kv",
    "cu_seqlens_cmp_kv",
    "cmp_residual_kv",
)


class TilingError(ValueError):
    """Keep the failing input name for the NPU opbase diagnostic."""

    def __init__(self, name, reason):
        super().__init__(
            f"Invalid_Argument(EZ0037): Parameter {name} of SparseFlashMla is invalid. Reason: {reason}"
        )
        self.name = name
        self.reason = reason


def _require(condition, name, reason):
    if not condition:
        raise TilingError(name, reason)


def _tensor(call, name, dtype, rank, *, paged=False, capacity_axes=0):
    value = getattr(call, name)
    _require(isinstance(value, torch.Tensor), name, "Expected a tensor")
    _require(value.device == call.q.device, name, "Device must match q")
    _require(value.layout == torch.strided, name, "Expected ND format")
    if value.device.type == "npu":
        import torch_npu

        _require(
            int(torch_npu.get_npu_format(value)) in _ACL_BASE_FORMATS,
            name,
            "Expected ND format",
        )
    _require(value.dtype == dtype, name, f"Expected {dtype}, got {value.dtype}")
    _require(value.ndim == rank, name, f"Expected rank {rank}, got {value.ndim}")
    _require(
        all(value.shape[capacity_axes:]), name, "Fixed dimensions must be positive"
    )
    if not paged:
        _require(value.is_contiguous(), name, "Expected contiguous storage")
    return value


def _shape(value, name, expected):
    if tuple(value.shape) != expected:
        raise TilingError(name, f"Expected shape {expected}, got {tuple(value.shape)}")


def _check_query(call):
    _require(isinstance(call.q, torch.Tensor), "q", "Query must be a tensor")
    _require(call.layout_q in ("BSND", "TND"), "layout_q", "Expected BSND or TND")
    _require(
        call.pa_mode or call.layout_kv == call.layout_q,
        "layout_kv",
        "Must match layout_q or be PA_BBND",
    )
    rank = _BSND_RANK if call.layout_q == "BSND" else _TND_RANK
    q = _tensor(call, "q", call.q.dtype, rank, capacity_axes=rank - 2)
    _require(q.dtype in (torch.float16, torch.bfloat16), "q", "Expected FP16 or BF16")
    _require(q.shape[-1] == _HEAD_DIM, "q", "Head dimension must be 512")
    _require(1 <= q.shape[-2] <= _MAX_QUERY_HEADS, "q", "Expected 1..128 query heads")
    return rank


def _check_attributes(call):
    scale = call.softmax_scale
    _require(
        isinstance(scale, numbers.Real) and not isinstance(scale, bool),
        "softmax_scale",
        "Expected a real number",
    )
    try:
        finite = math.isfinite(ctypes.c_float(float(scale)).value)
    except OverflowError:
        finite = False
    _require(finite, "softmax_scale", "Softmax_scale must be finite in FP32")
    for name in (
        "ori_mask_mode",
        "cmp_mask_mode",
        "ori_win_left",
        "ori_win_right",
        "topk_value_mode",
        "cmp_ratio",
    ):
        value = getattr(call, name)
        _require(
            isinstance(value, numbers.Integral) and not isinstance(value, bool),
            name,
            "Expected an integer",
        )
        _require(-(1 << 63) <= value < (1 << 63), name, "Expected an int64 attribute")
    _require(
        isinstance(call.return_softmax_lse, bool),
        "return_softmax_lse",
        "Expected a boolean",
    )
    _require(
        call.ori_mask_mode in (0, _MASK_CAUSAL, _MASK_SLIDING_WINDOW),
        "ori_mask_mode",
        "Expected 0, 3 or 4",
    )
    _require(
        call.cmp_mask_mode in (0, _MASK_CAUSAL), "cmp_mask_mode", "Expected 0 or 3"
    )
    for name in ("ori_win_left", "ori_win_right"):
        window = getattr(call, name)
        _require(window >= -1, name, "Expected -1 or a non-negative window")
        _require(
            call.ori_mask_mode == _MASK_SLIDING_WINDOW or window == -1,
            name,
            "Must be -1 outside mask mode 4",
        )
    _require(1 <= call.cmp_ratio <= 128, "cmp_ratio", "Expected a ratio in [1, 128]")
    _require(call.topk_value_mode in (1, 2), "topk_value_mode", "Expected 1 or 2")
    if call.topk_value_mode == 2:
        _require(
            call.pa_mode and not call.dense_kv,
            "topk_value_mode",
            "Mode 2 requires PA_BBND and sparse indices",
        )


def _check_presence(call):
    _require(call.ori_kv is not None, "ori_kv", "The tensor of ori_kv is nullptr")
    _require(call.sinks is not None, "sinks", "sinks must be provided")
    _require(
        call.metadata is not None,
        "metadata",
        "Metadata is required in the current version",
    )
    if not call.has_cmp:
        for name in _CMP_INPUTS:
            _require(getattr(call, name) is None, name, "Requires cmp_kv")
        _require(call.cmp_ratio == 1, "cmp_ratio", "Must be 1 without cmp_kv")
        _require(call.cmp_mask_mode == 0, "cmp_mask_mode", "Must be 0 without cmp_kv")
    residual = (
        call.has_cmp and call.cmp_mask_mode == _MASK_CAUSAL and call.cmp_ratio != 1
    )
    _require(
        (call.cmp_residual_kv is not None) == residual,
        "cmp_residual_kv",
        "Required exactly for causal CMP with cmp_ratio != 1",
    )


def _check_lengths(call, rank):
    if rank == _BSND_RANK:
        _require(
            call.cu_seqlens_q is None, "cu_seqlens_q", "Only valid for TND queries"
        )
        batch = call.q.shape[0]
    else:
        batch = _tensor(call, "cu_seqlens_q", torch.int32, 1).numel() - 1
        _require(
            batch or not call.q.shape[0], "cu_seqlens_q", "Nonzero T requires a batch"
        )
    for name in ("cu_seqlens_ori_kv", "cu_seqlens_cmp_kv"):
        required = call.layout_kv == "TND" and (
            name == "cu_seqlens_ori_kv" or call.has_cmp
        )
        if required:
            _shape(_tensor(call, name, torch.int32, 1), name, (batch + 1,))
        else:
            _require(
                getattr(call, name) is None,
                name,
                "Only valid for the corresponding TND cache",
            )
    for name in ("seqused_q", "seqused_ori_kv", "seqused_cmp_kv", "cmp_residual_kv"):
        if getattr(call, name) is not None:
            _shape(_tensor(call, name, torch.int32, 1, capacity_axes=1), name, (batch,))
    return batch


def _check_sparse(call, side):
    name = side + "_sparse_indices"
    length_name = side + "_topk_length"
    sparse = getattr(call, name) is not None
    needs_length = sparse and getattr(call, side + "_mask_mode") == 0
    _require(
        (getattr(call, length_name) is not None) == needs_length,
        length_name,
        "Required exactly when the corresponding sparse indices are present with mask mode 0",
    )
    if sparse:
        indices = _tensor(
            call, name, torch.int32, call.q.ndim, capacity_axes=call.q.ndim - 2
        )
        _shape(indices, name, (*call.q.shape[:-2], 1, indices.shape[-1]))
        _require(
            0 < indices.shape[-1] < _INT32_LIMIT,
            name,
            "Sparse width exceeds the int32 ABI",
        )
    if needs_length:
        lengths = _tensor(
            call,
            length_name,
            torch.int32,
            call.q.ndim - 1,
            capacity_axes=call.q.ndim - 2,
        )
        _shape(lengths, length_name, (*call.q.shape[:-2], 1))
    if call.pa_mode and not needs_length:
        used = "seqused_" + side + "_kv"
        _require(
            getattr(call, used) is not None,
            used,
            "PA requires sequence lengths unless mask 0 supplies top-k lengths",
        )


def _check_cache(call, side, batch):
    name = side + "_kv"
    table_name = side + "_block_table"
    rank = _TND_RANK if call.layout_kv == "TND" else _BSND_RANK
    kv = _tensor(
        call,
        name,
        call.q.dtype,
        rank,
        paged=call.pa_mode,
        capacity_axes=1 if call.pa_mode else rank - 2,
    )
    _require(
        tuple(kv.shape[-2:]) == (1, _HEAD_DIM),
        name,
        "Expected a single KV head of dimension 512",
    )
    if not call.pa_mode:
        _require(
            not kv.numel() or kv.stride(0) == math.prod(kv.shape[1:]),
            name,
            "Unexpected KV stride",
        )
        if call.layout_kv == "TND":
            _require(batch or not kv.shape[0], name, "Nonzero T requires a batch")
        _require(
            getattr(call, table_name) is None,
            table_name,
            "Block tables require PA_BBND",
        )
        if call.layout_kv == "BSND":
            _require(kv.shape[0] == batch, name, "Batch must match q")
        return
    page = kv.shape[1]
    _require(1 <= page <= _MAX_PAGE_SIZE, name, "Page size must be in [1, 1024]")
    strides = kv.stride()
    _require(
        1 <= strides[0] <= _MAX_PAGE_STRIDE,
        name,
        f"axis 0 stride {strides[0]} must be in [1, {_MAX_PAGE_STRIDE}]",
    )
    # Check N2 explicitly even when it is a singleton dimension.
    n2, dim = kv.shape[-2:]
    for axis, expected in enumerate((n2 * dim, dim, 1), start=1):
        _require(
            strides[axis] == expected,
            name,
            f"axis {axis} stride {strides[axis]} must be {expected}",
        )
    _require(
        not kv.shape[0] or (kv.shape[0] - 1) * strides[0] + page * _HEAD_DIM < 1 << 63,
        name,
        "Storage exceeds int64 addressing",
    )
    table = _tensor(
        call, table_name, torch.int32, 2, capacity_axes=2 if kv.shape[0] == 0 else 1
    )
    _require(
        table.shape[0] == batch, table_name, "First dimension must match batch size"
    )
    _require(
        table.shape[1] * page < _INT32_LIMIT,
        table_name,
        "Logical capacity exceeds the int32 ABI",
    )


def check_tiling(call, core_counts):
    """Check the A6 descriptors before creating storage views or allocating workspace.

    Tensor contents, including prefix sums and page indices, remain device inputs.
    The Python entry owns both output descriptors, with N2 fixed to one.
    """
    rank = _check_query(call)
    _check_attributes(call)
    _check_presence(call)
    batch = _check_lengths(call, rank)
    for side in ("ori", "cmp") if call.has_cmp else ("ori",):
        _check_cache(call, side, batch)
        _check_sparse(call, side)
    heads = call.q.shape[-2]
    _shape(_tensor(call, "sinks", torch.float32, 1), "sinks", (heads,))
    cubes, vectors = core_counts
    _require(
        cubes > 0 and vectors > 0, "core_counts", "Insufficient cores for one MIX block"
    )
    words = cubes * _FA_WORDS + vectors * _FD_WORDS
    required = (
        (words + _METADATA_ALIGNMENT - 1) // _METADATA_ALIGNMENT * _METADATA_ALIGNMENT
    )
    metadata = _tensor(call, "metadata", torch.int32, 1)
    _require(
        metadata.numel() >= required,
        "metadata",
        f"Expected at least {required} int32 elements",
    )
    if call.q.numel() and call.has_cmp and call.cmp_kv.numel():
        _require(call.ori_kv.numel(), "ori_kv", "CMP-only attention is unsupported")
        _require(
            call.is_ori_dense or call.cmp_sparse_indices is not None,
            "cmp_sparse_indices",
            "Sparse ORI with dense CMP uses Ascend C",
        )
    rows = call.q.shape[1] if rank == _BSND_RANK else call.q.shape[0]
    mode = "single" if batch == 1 else call.layout_q.lower()
    lse = (batch, 1, rows, heads) if rank == _BSND_RANK else (1, rows, heads)
    return SparseN64Layout(
        rank,
        batch,
        rows,
        mode,
        min(cubes, vectors),
        lse if call.return_softmax_lse else (0,),
    )
