# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Input contracts and layout derivation for the arch92 N64 DSL."""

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


# fmt: off
def _require(condition, message):
    if not condition:
        raise ValueError(f"SMLA high-performance: {message}")


def _validate_tensor(tensor, dtype, device, name):
    _require(isinstance(tensor, torch.Tensor), f"{name} must be a Tensor")
    _require(tensor.dtype == dtype and tensor.device == device, f"{name} has an invalid dtype or device")
    _require(tensor.is_contiguous(), f"{name} must be contiguous")


def validate_topk_length(q, length, layout_q, num_heads_kv, name):
    """Validate the public Transformer top-k length shape before flattening."""
    if length is None:
        return
    _validate_tensor(length, torch.int32, q.device, name)
    rank = _BSND_RANK if layout_q == "BSND" else _TND_RANK
    _require(layout_q in ("BSND", "TND") and q.ndim == rank, "Invalid Q layout/rank")
    expected = (q.shape[0], q.shape[1], num_heads_kv) if layout_q == "BSND" else (q.shape[0], num_heads_kv)
    _require(tuple(length.shape) == expected, f"{name} must have shape {expected}")


def _validate_scale(sm_scale):
    _require(
        isinstance(sm_scale, numbers.Real) and not isinstance(sm_scale, bool) and math.isfinite(sm_scale),
        "Scale must be a finite real number")


def _validate_seqused_kv(tensor, batch_count, query, name):
    _validate_tensor(tensor, torch.int32, query.device, name)
    _require(tuple(tensor.shape) == (batch_count,), f"{name} must be INT32 [{batch_count}]")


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


def _validate_n64_query(call):
    _require(isinstance(call.q, torch.Tensor), "q must be a Tensor")
    _require(isinstance(call.ori_kv, torch.Tensor), "ori_kv is required")
    _validate_scale(call.softmax_scale)
    _require(
        call.layout_q in ("BSND", "TND") and (call.pa_mode or call.layout_kv == call.layout_q),
        "Query must be BSND/TND and KV must match or use PA_BBND")
    rank = _BSND_RANK if call.layout_q == "BSND" else _TND_RANK
    _require(call.q.ndim == rank and call.q.shape[-1] == _HEAD_DIM, "Query rank or D is invalid")
    _require(all(size > 0 for size in call.q.shape), "q dimensions must be positive")
    _require(1 <= call.q.shape[-2] <= _MAX_QUERY_HEADS, "A6 SMLA requires 1..128 query heads")
    _validate_tensor(call.q, call.q.dtype, call.q.device, "Query")
    _require(call.q.dtype in (torch.float16, torch.bfloat16), "FP16/BF16 required")
    _validate_tensor(call.metadata, torch.int32, call.q.device, "metadata")
    _require(call.metadata.ndim == 1, "metadata must be one-dimensional")
    return rank


def _validate_n64_modes(call):
    """Check mask, compression and top-k modes before deriving batch-dependent lengths."""
    if call.sinks is not None:
        _validate_tensor(call.sinks, torch.float32, call.q.device, "sinks")
        _require(tuple(call.sinks.shape) == (call.q.shape[-2],), "sinks must be FP32[N1]")
    _require(
        call.ori_mask_mode in (0, _MASK_CAUSAL, _MASK_SLIDING_WINDOW) and call.cmp_mask_mode in (0, _MASK_CAUSAL),
        "Unsupported mask mode")
    _require(call.ori_win_left >= -1 and call.ori_win_right >= -1, "Invalid ORI window")
    _require(
        call.ori_mask_mode == _MASK_SLIDING_WINDOW or (call.ori_win_left == -1 and call.ori_win_right == -1),
        "ori_win_left and ori_win_right must be -1 unless ori_mask_mode is 4")
    _require(
        call.topk_value_mode == 1
        or (
            call.topk_value_mode == 2
            and call.pa_mode
            and (call.ori_sparse_indices is not None or call.cmp_sparse_indices is not None)),
        "TopK offset mode requires PA_BBND and sparse indices")
    _require(1 <= call.cmp_ratio <= _BASE_TILE_SIZE, "Invalid CMP ratio")
    for indices, length, mask in (
        (call.ori_sparse_indices, call.ori_topk_length, call.ori_mask_mode),
        (call.cmp_sparse_indices, call.cmp_topk_length, call.cmp_mask_mode)):
        _require(
            length is None or (indices is not None and mask == 0),
            "TopK lengths require sparse indices and mask mode 0")
    _require(
        call.is_ori_dense or call.cmp_kv is None or call.cmp_sparse_indices is not None,
        "ORI sparse with dense CMP is unsupported")
    _require(
        call.cmp_residual_kv is None
        or (call.has_cmp and call.cmp_mask_mode == _MASK_CAUSAL and call.cmp_ratio != 1),
        "cmp_residual_kv requires cmp_kv, cmp_mask_mode=3 and cmp_ratio!=1")
    if not call.has_cmp:
        for name in (
            "cmp_sparse_indices", "cmp_topk_length", "cmp_residual_kv", "cmp_block_table", "cu_seqlens_cmp_kv",
            "seqused_cmp_kv"):
            _require(getattr(call, name) is None, f"{name} requires cmp_kv")
    if not call.pa_mode:
        _require(
            call.ori_block_table is None and call.cmp_block_table is None,
            "block tables are only supported when layout_kv is PA_BBND")


def _validate_n64_sparse_selection(call, rank):
    if not call.is_ori_dense:
        _validate_sparse_indices(
            call.q, call.ori_sparse_indices,
            ((call.q.shape[0], 1),) if rank == _TND_RANK else ((call.q.shape[0], call.q.shape[1], 1),),
            "ORI sparse indices")
        _require(
            call.ori_mask_mode != 0 or call.ori_topk_length is not None, "ORI mask0 requires ori_topk_length")
    if call.has_cmp:
        if not call.dense_kv:
            _validate_sparse_indices(
                call.q, call.cmp_sparse_indices,
                ((call.q.shape[0], 1),) if rank == _TND_RANK else ((call.q.shape[0], call.q.shape[1], 1),),
                "CMP sparse indices")
            _require(
                call.cmp_mask_mode != 0 or call.cmp_topk_length is not None, "CMP mask0 requires cmp_topk_length")
        _require(
            call.cmp_mask_mode != _MASK_CAUSAL or call.cmp_ratio == 1 or call.cmp_residual_kv is not None,
            "Compressed causal residual is required")
    else:
        _require(call.cmp_ratio == 1 and call.cmp_mask_mode == 0, "ORI-only requires CMP ratio1/mask0")


def _validate_n64_layout(call, rank):
    """Derive batch and sequence bounds from the query layout and available KV streams."""
    if rank == _BSND_RANK:
        _require(call.cu_seqlens_q is None, "cu_seqlens_q is only supported for TND Q")
        batch_count = call.q.shape[0]
        query_rows_per_batch = call.q.shape[1]
        batch_mode = "single" if batch_count == 1 else "bsnd"
    else:
        _require(call.cu_seqlens_q is not None, "TND requires Q prefixes")
        _validate_tensor(call.cu_seqlens_q, torch.int32, call.q.device, "cu_seqlens_q")
        _require(
            call.cu_seqlens_q.ndim == 1 and call.cu_seqlens_q.numel() >= 2,
            "cu_seqlens_q must be INT32 [B+1] with B>0")
        batch_count = call.cu_seqlens_q.numel() - 1
        query_rows_per_batch = call.q.shape[0]
        batch_mode = "single" if batch_count == 1 else "tnd"
        if not call.pa_mode:
            _require(call.cu_seqlens_ori_kv is not None, "Linear TND requires ORI KV prefixes")
        if call.cmp_kv is not None and not call.pa_mode:
            _require(call.cu_seqlens_cmp_kv is not None, "TND CMP prefix is required")
    _require(batch_count > 0, "batch size must be greater than 0")
    if call.layout_kv != "TND":
        _require(
            call.cu_seqlens_ori_kv is None and call.cu_seqlens_cmp_kv is None,
            "KV cu_seqlens inputs are only supported for TND KV")
    else:
        for tensor, name in (
            (call.cu_seqlens_ori_kv, "cu_seqlens_ori_kv"), (call.cu_seqlens_cmp_kv, "cu_seqlens_cmp_kv")):
            if tensor is not None:
                _validate_tensor(tensor, torch.int32, call.q.device, name)
                _require(tuple(tensor.shape) == (batch_count + 1,), f"{name} must be [B+1]")
    return SparseN64Layout(rank, batch_count, query_rows_per_batch, batch_mode)


def _validate_n64_lengths(call, layout):
    for tensor, name in (
        (call.seqused_q, "seqused_q"), (call.seqused_ori_kv, "seqused_ori_kv"),
        (call.seqused_cmp_kv, "seqused_cmp_kv"), (call.cmp_residual_kv, "cmp_residual_kv")):
        if tensor is not None:
            _validate_tensor(tensor, torch.int32, call.q.device, name)
            _require(tuple(tensor.shape) == (layout.batch_count,), f"{name} must be [B]")
    for length, kv, name in (
        (call.ori_topk_length, call.ori_kv, "ori_topk_length"),
        (call.cmp_topk_length, call.cmp_kv, "cmp_topk_length")):
        n2 = kv.shape[-2] if isinstance(kv, torch.Tensor) else 1
        validate_topk_length(call.q, length, call.layout_q, n2, name)
    if call.pa_mode:
        _require(
            call.seqused_ori_kv is not None or (not call.is_ori_dense and call.ori_topk_length is not None),
            "ORI PA requires seqused_ori_kv unless ORI sparse supplies ori_topk_length")
        if call.has_cmp:
            _require(
                call.seqused_cmp_kv is not None or call.cmp_topk_length is not None,
                "CMP PA requires seqused_cmp_kv unless CMP sparse supplies cmp_topk_length")


def _validate_sparse_kv(query, kv, rank, batch_count, name):
    _validate_tensor(kv, query.dtype, query.device, name)
    _require(
        kv.ndim == rank and tuple(kv.shape[-2:]) == (1, _HEAD_DIM) and kv.numel() > 0,
        f"{name} has an invalid shape")
    if rank == _BSND_RANK:
        _require(kv.shape[0] == batch_count, f"{name} batch size must match query")


def _validate_sparse_indices(query, indices, prefixes, name):
    _validate_tensor(indices, torch.int32, query.device, name)
    _require(
        indices.ndim >= 2 and tuple(indices.shape[:-1]) in prefixes and indices.shape[-1] > 0,
        f"{name} has an invalid shape")
# fmt: on
