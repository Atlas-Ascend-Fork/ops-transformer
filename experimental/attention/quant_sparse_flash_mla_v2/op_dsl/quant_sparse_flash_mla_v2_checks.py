# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate QSMLA host descriptors before allocating workspace or launching the kernel."""

import ctypes
from dataclasses import dataclass
import math
import numbers

import cannbotdsl
from cannbotdsl import dtypes
import torch

from .quant_sparse_flash_mla_v2_compile_env import _compilation_environment

_HEAD_DIM = 512
_BASE_TILE_SIZE = 128
_QUERY_HEAD_TILE_SIZE = 64
_INT32_LIMIT = 1 << 31
_TND_RANK = 3
_BSND_RANK = 4
_MASK_CAUSAL = 3
_MASK_SLIDING_WINDOW = 4


def _require(condition, message):
    if not condition:
        raise ValueError(f"QuantSparseFlashMlaV2: {message}")


def _shape_string(shape):
    return "(" + ", ".join(str(dim) for dim in shape) + ")"


@cannbotdsl.host
def _emit_asc_input_error(
    anchor: cannbotdsl.Tensor,
    template_name: cannbotdsl.Constexpr[str],
    fields: cannbotdsl.Constexpr[tuple],
):
    getattr(cannbotdsl.log, template_name)("QuantSparseFlashMlaV2", *fields)


def _report_asc_input_error(query, legacy_message, template, *fields):
    """Report the matching opbase template before returning to the Python caller."""
    if not isinstance(query, torch.Tensor) or query.device.type != "npu":
        _require(False, legacy_message)

    anchor = torch.empty((1,), dtype=torch.int32, device=query.device)
    acl = ctypes.CDLL("libascendcl.so")
    recent_error = acl.aclGetRecentErrMsg
    recent_error.restype = ctypes.c_char_p
    recent_error.argtypes = []
    with _compilation_environment():
        # Error messages are specialized to the bad input, outside kernel AOT.
        _emit_asc_input_error.setOpConfig(compile={"force_jit": True})
        program = cannbotdsl.compile(
            _emit_asc_input_error,
            cannbotdsl.TensorSpec((1,), dtypes.int32),
            template.__name__,
            fields,
        )
    try:
        program(anchor)
        message = recent_error()
    finally:
        program.close()
    if not message:
        raise RuntimeError(legacy_message)
    raise RuntimeError(message.decode("utf-8", errors="replace"))


def _validate_tensor(tensor, dtype, device, name):
    _require(isinstance(tensor, torch.Tensor), f"{name} must be a Tensor")
    _require(
        tensor.dtype == dtype and tensor.device == device,
        f"{name} has an invalid dtype or device",
    )
    _require(tensor.is_contiguous(), f"{name} must be contiguous")


_ASC_DTYPE = {
    torch.float32: 0,
    torch.float16: 1,
    torch.int8: 2,
    torch.int32: 3,
    torch.uint8: 4,
    torch.int16: 6,
    torch.int64: 9,
    torch.float64: 11,
    torch.bool: 12,
    torch.bfloat16: 27,
}


def _validate_asc_tensor(query, tensor, dtype, name, legacy_name=None):
    label = legacy_name or name
    if (
        isinstance(tensor, torch.Tensor)
        and tensor.device == query.device
        and tensor.dtype != dtype
        and tensor.dtype in _ASC_DTYPE
    ):
        _report_asc_input_error(
            query,
            f"{label} has an invalid dtype or device",
            cannbotdsl.log.error_for_invalid_dtype,
            name,
            _ASC_DTYPE[tensor.dtype],
            _ASC_DTYPE[dtype],
        )
    _validate_tensor(tensor, dtype, query.device, label)


def _validate_asc_rank(query, tensor, name, rank, legacy_message):
    if tensor.ndim != rank:
        _report_asc_input_error(
            query,
            legacy_message,
            cannbotdsl.log.error_for_invalid_shapedim,
            name,
            tensor.ndim,
            rank,
        )


def _validate_asc_nonempty(query, tensor, name, legacy_message):
    if any(dim <= 0 for dim in tensor.shape):
        _report_asc_input_error(
            query,
            legacy_message,
            cannbotdsl.log.error_for_invalid_shape_with_reason,
            name,
            _shape_string(tensor.shape),
            "Each dimension must be greater than 0",
        )


def _validate_topk_shape(q, length, layout_q, num_heads_kv, name):
    """Rank, dtype and empty tensors were checked in check_single_para."""
    expected = (
        (q.shape[0], q.shape[1], num_heads_kv)
        if layout_q == "BSND"
        else (q.shape[0], num_heads_kv)
    )
    legacy_message = f"{name} must have shape {expected}"
    if tuple(length.shape) != expected:
        _report_asc_input_error(
            q,
            legacy_message,
            cannbotdsl.log.error_for_invalid_shape,
            name,
            _shape_string(length.shape),
            "(b, q_s, kv_n)" if layout_q == "BSND" else "(q_t, kv_n)",
        )


def _validate_scale(sm_scale):
    _require(
        isinstance(sm_scale, numbers.Real)
        and not isinstance(sm_scale, bool)
        and math.isfinite(sm_scale),
        "Scale must be a finite real number",
    )


def _validate_seqused_kv(tensor, batch_count, query, name):
    _validate_tensor(tensor, torch.int32, query.device, name)
    _require(
        tuple(tensor.shape) == (batch_count,),
        f"{name} must be INT32 [{batch_count}]",
    )


@dataclass(frozen=True)
class QuantSparseN64RawInputs:
    q: torch.Tensor
    ori_kv: torch.Tensor
    q_descale: torch.Tensor
    ori_kv_descale: torch.Tensor
    cmp_kv_descale: object = None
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

    @property
    def has_cmp(self):
        return self.cmp_kv is not None

    @property
    def is_ori_dense(self):
        return self.ori_sparse_indices is None

    @property
    def pa_mode(self):
        return self.layout_kv == "PA_BBND"


@dataclass(frozen=True)
class QuantSparseN64Layout:
    rank: int
    batch_count: int
    query_rows_per_batch: int
    batch_mode: str


def _validate_sparse_kv(query, kv, rank, batch_count, name):
    _validate_tensor(kv, query.dtype, query.device, name)
    _require(
        kv.ndim == rank and tuple(kv.shape[-2:]) == (1, _HEAD_DIM) and kv.numel() > 0,
        f"{name} has an invalid shape",
    )
    if rank == _BSND_RANK:
        _require(kv.shape[0] == batch_count, f"{name} batch size must match query")


def _validate_sparse_indices(query, indices, prefixes, name, legacy_name):
    message = f"{legacy_name} has an invalid shape"
    rank = len(prefixes[0]) + 1
    if tuple(indices.shape[:-1]) not in prefixes:
        _report_asc_input_error(
            query,
            message,
            cannbotdsl.log.error_for_invalid_shape,
            name,
            _shape_string(indices.shape),
            "(b, q_s, kv_n, topk)" if rank == _BSND_RANK else "(q_t, kv_n, topk)",
        )


def _validate_pa_kv(query, kv, block_table, batch_count, seqused, name):
    _require(isinstance(kv, torch.Tensor), f"{name} must be a Tensor")
    _require(
        kv.dtype == query.dtype and kv.device == query.device,
        f"{name} has an invalid dtype or device",
    )
    _require(
        kv.ndim == _BSND_RANK
        and kv.shape[0] > 0
        and kv.shape[1] > 0
        and tuple(kv.shape[-2:]) == (1, _HEAD_DIM),
        f"{name} PA shape must be [blocks, page_size, 1, {_HEAD_DIM}]",
    )
    _require(
        kv.stride(-1) == 1 and kv.stride(-2) == _HEAD_DIM and kv.stride(1) == _HEAD_DIM,
        f"{name} PA inner rows must be contiguous",
    )
    page_size = kv.shape[1]
    _require(page_size <= 1024, f"{name} PA page size must be <= 1024")
    page_stride_elements = kv.stride(0)
    _require(
        page_stride_elements >= page_size * _HEAD_DIM,
        f"{name} PA page stride is smaller than page size",
    )
    _validate_tensor(block_table, torch.int32, query.device, f"{name} block table")
    _require(
        block_table.ndim == 2
        and block_table.shape[0] == batch_count
        and block_table.shape[1] > 0,
        f"{name} block table must be INT32 [B, max_pages]",
    )
    _require(
        block_table.shape[1] * page_size < _INT32_LIMIT,
        f"{name} PA logical capacity exceeds the int32 ABI",
    )
    if seqused is not None:
        _validate_seqused_kv(seqused, batch_count, query, f"{name} seqused KV")
    storage_elements = (kv.shape[0] - 1) * page_stride_elements + page_size * _HEAD_DIM
    _require(storage_elements < 2**63, f"{name} PA storage exceeds int64 addressing")


class BaseChecker:
    """Run single-input, presence, feature and cross-input checks in this order."""

    def check_single_para(self, call, required_metadata_elements):
        pass

    def check_para_existence(self, call):
        pass

    def check_feature(self, call):
        pass

    def check_multi_para(self, call, layout):
        pass


class CommonChecker(BaseChecker):
    def check_single_para(self, call, required_metadata_elements):
        _require(isinstance(call.q, torch.Tensor), "q must be a Tensor")
        rank = _BSND_RANK if call.layout_q == "BSND" else _TND_RANK
        if call.q.device.type == "npu":
            if call.layout_q not in ("BSND", "TND"):
                raise RuntimeError(
                    f"The layout of query only support BSND and TND, but got {call.layout_q}"
                )
            if call.q.numel() == 0:
                raise RuntimeError("Tensor query is empty.")
            if call.q.ndim != rank:
                raise RuntimeError(
                    f"When the layout of query is {call.layout_q}, the query dimension "
                    f"must be {rank}, but got {call.q.ndim}"
                )
        _require(isinstance(call.ori_kv, torch.Tensor), "ori_kv is required")
        if isinstance(call.softmax_scale, numbers.Real) and not math.isfinite(
            call.softmax_scale
        ):
            _report_asc_input_error(
                call.q,
                "Scale must be a finite real number",
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "softmax_scale",
                str(call.softmax_scale),
                "Softmax_scale must be finite",
            )
        _validate_scale(call.softmax_scale)
        _require(
            call.layout_q in ("BSND", "TND")
            and (call.pa_mode or call.layout_kv == call.layout_q),
            "Query must be BSND/TND and KV must match or use PA_BBND",
        )
        _require(call.q.ndim == rank, "Query rank or D is invalid")
        _require(
            all(size > 0 for size in call.q.shape), "q dimensions must be positive"
        )
        _require(
            1 <= call.q.shape[-2] <= _QUERY_HEAD_TILE_SIZE,
            "QuantSparseN64Kernel requires 1..64 query heads",
        )
        _validate_tensor(call.q, call.q.dtype, call.q.device, "Query")
        _require(call.q.dtype == torch.uint8, "HiFloat8 query must use uint8 storage")
        _require(
            call.has_cmp == (call.cmp_kv_descale is not None),
            "cmp_kv_descale must be present exactly when cmp_kv is present",
        )
        for name in ("q_descale", "ori_kv_descale", "cmp_kv_descale"):
            if name == "cmp_kv_descale" and not call.has_cmp:
                continue
            value = getattr(call, name)
            _validate_tensor(value, torch.float32, call.q.device, name)
            _require(value.shape == (1,), f"{name} must have shape [1]")

    def check_multi_para(self, call, layout):
        if call.q.shape[-1] != _HEAD_DIM:
            _report_asc_input_error(
                call.q,
                "Query rank or D is invalid",
                cannbotdsl.log.error_for_invalid_value,
                "q head dimension",
                call.q.shape[-1],
                _HEAD_DIM,
            )


class SeqLenChecker(BaseChecker):
    def check_single_para(self, call, required_metadata_elements):
        for tensor, name in _n64_sequence_inputs(call):
            if tensor is not None:
                _validate_asc_tensor(call.q, tensor, torch.int32, name)
                message = (
                    f"{name} must be [B+1]"
                    if name.startswith("cu_seqlens")
                    else f"{name} must be [B]"
                )
                _validate_asc_rank(call.q, tensor, name, 1, message)
                _validate_asc_nonempty(call.q, tensor, name, message)

    def check_multi_para(self, call, layout):
        for tensor, name in (
            (call.seqused_q, "seqused_q"),
            (call.seqused_ori_kv, "seqused_ori_kv"),
            (call.seqused_cmp_kv, "seqused_cmp_kv"),
            (call.cmp_residual_kv, "cmp_residual_kv"),
        ):
            if tensor is not None:
                message = f"{name} must be [B]"
                if tensor.shape[0] != layout.batch_count:
                    _report_asc_input_error(
                        call.q,
                        message,
                        cannbotdsl.log.error_for_invalid_shape_with_reason,
                        name,
                        tensor.shape[0],
                        f"The length must be {layout.batch_count}",
                    )


def _n64_sequence_inputs(call):
    return (
        (call.cu_seqlens_q, "cu_seqlens_q"),
        (call.cu_seqlens_ori_kv, "cu_seqlens_ori_kv"),
        (call.cu_seqlens_cmp_kv, "cu_seqlens_cmp_kv"),
        (call.seqused_q, "seqused_q"),
        (call.seqused_ori_kv, "seqused_ori_kv"),
        (call.seqused_cmp_kv, "seqused_cmp_kv"),
        (call.cmp_residual_kv, "cmp_residual_kv"),
    )


class SparseCompressionChecker(BaseChecker):
    def check_single_para(self, call, required_metadata_elements):
        rank = call.q.ndim
        _require(
            call.ori_sparse_indices is not None or call.cmp_sparse_indices is not None,
            "ori_sparse_indices or cmp_sparse_indices is required",
        )
        _require(call.topk_value_mode == 1, "Topk value mode 1 is required")
        if not 1 <= call.cmp_ratio <= _BASE_TILE_SIZE:
            _report_asc_input_error(
                call.q,
                "Invalid CMP ratio",
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "cmp_ratio",
                call.cmp_ratio,
                "Cmp_ratio must be in range [1, 128]",
            )
        for tensor, name, label in (
            (call.ori_sparse_indices, "ori_sparse_indices", "ORI sparse indices"),
            (call.cmp_sparse_indices, "cmp_sparse_indices", "CMP sparse indices"),
        ):
            if tensor is not None:
                _validate_asc_tensor(call.q, tensor, torch.int32, name, label)
                message = f"{label} has an invalid shape"
                _validate_asc_rank(call.q, tensor, name, rank, message)
                _validate_asc_nonempty(call.q, tensor, name, message)
        for tensor, name, kv in (
            (call.ori_topk_length, "ori_topk_length", call.ori_kv),
            (call.cmp_topk_length, "cmp_topk_length", call.cmp_kv),
        ):
            if tensor is not None:
                _validate_asc_tensor(call.q, tensor, torch.int32, name)
                n2 = (
                    kv.shape[-2] if isinstance(kv, torch.Tensor) and kv.ndim >= 2 else 1
                )
                expected = (*call.q.shape[: rank - 2], n2)
                message = f"{name} must have shape {expected}"
                _validate_asc_rank(call.q, tensor, name, rank - 1, message)
                _validate_asc_nonempty(call.q, tensor, name, message)

    def check_para_existence(self, call):
        argument_error = cannbotdsl.log.error_for_invalid_argument_with_reason
        if not call.has_cmp:
            for name in (
                "cmp_sparse_indices",
                "cmp_topk_length",
                "cmp_residual_kv",
                "cmp_block_table",
                "cu_seqlens_cmp_kv",
                "seqused_cmp_kv",
            ):
                if getattr(call, name) is not None:
                    _report_asc_input_error(
                        call.q,
                        f"{name} requires cmp_kv",
                        argument_error,
                        name,
                        f"{name.capitalize()} requires cmp_kv",
                    )
            if call.cmp_ratio != 1:
                _report_asc_input_error(
                    call.q,
                    "ORI-only requires CMP ratio1/mask0",
                    cannbotdsl.log.error_for_invalid_value_with_reason,
                    "cmp_ratio",
                    call.cmp_ratio,
                    "Cmp_ratio must be 1 when cmp_kv is absent",
                )
        if call.has_cmp and call.cmp_mask_mode == _MASK_CAUSAL and call.cmp_ratio != 1:
            if call.cmp_residual_kv is None:
                _report_asc_input_error(
                    call.q,
                    "Compressed causal residual is required",
                    argument_error,
                    "cmp_residual_kv",
                    "Cmp_residual_kv is required when cmp_mask_mode is 3 and cmp_ratio is not 1",
                )
        elif call.cmp_residual_kv is not None:
            _report_asc_input_error(
                call.q,
                "cmp_residual_kv requires cmp_kv, cmp_mask_mode=3 and cmp_ratio!=1",
                argument_error,
                "cmp_residual_kv",
                "Cmp_residual_kv is not supported when cmp_mask_mode is 0 or cmp_ratio is 1, "
                f"but got cmp_mask_mode={call.cmp_mask_mode}, cmp_ratio={call.cmp_ratio}",
            )
        if not call.is_ori_dense:
            if call.ori_mask_mode == 0 and call.ori_topk_length is None:
                _report_asc_input_error(
                    call.q,
                    "ORI mask0 requires ori_topk_length",
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    "ori_topk_length",
                    "Ori_topk_length is required when ori_sparse_indices is present and ori_mask_mode is 0",
                )
        if call.cmp_kv is not None:
            _require(
                call.cmp_sparse_indices is not None, "CMP sparse indices are required"
            )
            if call.cmp_mask_mode == 0 and call.cmp_topk_length is None:
                _report_asc_input_error(
                    call.q,
                    "CMP mask0 requires cmp_topk_length",
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    "cmp_topk_length",
                    "Cmp_topk_length is required when cmp_sparse_indices is present and cmp_mask_mode is 0",
                )

    def check_multi_para(self, call, layout):
        rank = layout.rank
        for length, kv, name in (
            (call.ori_topk_length, call.ori_kv, "ori_topk_length"),
            (call.cmp_topk_length, call.cmp_kv, "cmp_topk_length"),
        ):
            if length is not None:
                n2 = (
                    kv.shape[-2] if isinstance(kv, torch.Tensor) and kv.ndim >= 2 else 1
                )
                _validate_topk_shape(call.q, length, call.layout_q, n2, name)

        prefix = (*call.q.shape[: rank - 2], 1)
        for indices, name, label in (
            (call.ori_sparse_indices, "ori_sparse_indices", "ORI sparse indices"),
            (call.cmp_sparse_indices, "cmp_sparse_indices", "CMP sparse indices"),
        ):
            if indices is not None:
                _validate_sparse_indices(call.q, indices, (prefix,), name, label)
                _require(
                    indices.shape[-1] < _INT32_LIMIT,
                    "Sparse width exceeds the int32 ABI",
                )


class MaskChecker(BaseChecker):
    def check_single_para(self, call, required_metadata_elements):
        if call.ori_mask_mode not in (0, _MASK_CAUSAL, _MASK_SLIDING_WINDOW):
            _report_asc_input_error(
                call.q,
                "Unsupported mask mode",
                cannbotdsl.log.error_for_invalid_value,
                "ori_mask_mode",
                call.ori_mask_mode,
                "0, 3 or 4",
            )
        if call.cmp_mask_mode not in (0, _MASK_CAUSAL):
            _report_asc_input_error(
                call.q,
                "Unsupported mask mode",
                cannbotdsl.log.error_for_invalid_value,
                "cmp_mask_mode",
                call.cmp_mask_mode,
                "0 or 3",
            )
        if call.ori_win_left < -1 or call.ori_win_right < -1:
            _report_asc_input_error(
                call.q,
                "Invalid ORI window",
                cannbotdsl.log.error_for_invalid_values_with_reason,
                "ori_win_left and ori_win_right",
                f"{call.ori_win_left}, {call.ori_win_right}",
                "Both values must be -1 or non-negative",
            )

    def check_feature(self, call):
        if call.ori_mask_mode != _MASK_SLIDING_WINDOW and (
            call.ori_win_left != -1 or call.ori_win_right != -1
        ):
            _report_asc_input_error(
                call.q,
                "ori_win_left and ori_win_right must be -1 unless ori_mask_mode is 4",
                cannbotdsl.log.error_for_invalid_values_with_reason,
                "ori_win_left and ori_win_right",
                f"{call.ori_win_left}, {call.ori_win_right}",
                "Ori_win_left and ori_win_right must be -1 when ori_mask_mode is not 4",
            )
        _require(
            not call.is_ori_dense
            or (call.cmp_kv is not None and call.cmp_sparse_indices is not None),
            "Dense ORI is supported only for CSA",
        )
        if not call.has_cmp and call.cmp_mask_mode != 0:
            _report_asc_input_error(
                call.q,
                "ORI-only requires CMP ratio1/mask0",
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "cmp_mask_mode",
                call.cmp_mask_mode,
                "Cmp_mask_mode must be 0 when cmp_kv is absent",
            )
        if not call.pa_mode:
            _require(
                call.ori_block_table is None and call.cmp_block_table is None,
                "block tables are only supported when layout_kv is PA_BBND",
            )


class SinksChecker(BaseChecker):
    def check_single_para(self, call, required_metadata_elements):
        if call.sinks is not None:
            _validate_asc_tensor(call.q, call.sinks, torch.float32, "sinks")
            message = "sinks must be FP32[N1]"
            _validate_asc_rank(call.q, call.sinks, "sinks", 1, message)
            _validate_asc_nonempty(call.q, call.sinks, "sinks", message)

    def check_multi_para(self, call, layout):
        if call.sinks is not None:
            message = "sinks must be FP32[N1]"
            if call.sinks.shape[0] != call.q.shape[-2]:
                _report_asc_input_error(
                    call.q,
                    message,
                    cannbotdsl.log.error_for_invalid_shape_with_reason,
                    "sinks",
                    call.sinks.shape[0],
                    f"The length must equal q_n {call.q.shape[-2]}",
                )


class MetadataChecker(BaseChecker):
    def check_single_para(self, call, required_metadata_elements):
        if call.metadata is None:
            return
        _validate_asc_tensor(call.q, call.metadata, torch.int32, "metadata")
        _validate_asc_rank(
            call.q, call.metadata, "metadata", 1, "1-D INT32 metadata is required"
        )
        if call.metadata.shape[0] < required_metadata_elements:
            _report_asc_input_error(
                call.q,
                f"INT32 metadata must contain at least {required_metadata_elements} elements",
                cannbotdsl.log.error_for_invalid_shapesize,
                "metadata",
                str(call.metadata.shape[0]),
                f"at least {required_metadata_elements}",
            )

    def check_para_existence(self, call):
        if call.metadata is None:
            _report_asc_input_error(
                call.q,
                "metadata must be a Tensor",
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                "metadata",
                "Metadata is required in the current version",
            )


class PagedAttentionChecker(BaseChecker):
    def check_multi_para(self, call, layout):
        if call.pa_mode:
            _require(
                call.seqused_ori_kv is not None
                or (not call.is_ori_dense and call.ori_topk_length is not None),
                "ORI PA requires seqused_ori_kv unless ORI sparse supplies ori_topk_length",
            )
            if call.has_cmp:
                _require(
                    call.seqused_cmp_kv is not None or call.cmp_topk_length is not None,
                    "CMP PA requires seqused_cmp_kv unless CMP sparse supplies cmp_topk_length",
                )

        for kv, table, used, name in (
            (call.ori_kv, call.ori_block_table, call.seqused_ori_kv, "ORI KV"),
            (call.cmp_kv, call.cmp_block_table, call.seqused_cmp_kv, "CMP KV"),
        ):
            if kv is None:
                continue
            if call.pa_mode:
                _validate_pa_kv(call.q, kv, table, layout.batch_count, used, name)
            else:
                _validate_sparse_kv(call.q, kv, layout.rank, layout.batch_count, name)


class QuantSparseN64Checker:
    def __init__(self, checkers):
        self._checkers = tuple(checkers)

    def process(self, raw_inputs, required_metadata_elements):
        for checker in self._checkers:
            checker.check_single_para(raw_inputs, required_metadata_elements)
        # Validate sequence prefixes before any cross-input check reads a batch axis.
        layout = self.derive_quant_sparse_n64_layout(raw_inputs)
        for checker in self._checkers:
            checker.check_para_existence(raw_inputs)
        for checker in self._checkers:
            checker.check_feature(raw_inputs)
        for checker in self._checkers:
            checker.check_multi_para(raw_inputs, layout)
        return layout

    @staticmethod
    def derive_quant_sparse_n64_layout(call):
        rank = call.q.ndim
        argument_error = cannbotdsl.log.error_for_invalid_argument_with_reason
        if rank == _BSND_RANK:
            if call.cu_seqlens_q is not None:
                _report_asc_input_error(
                    call.q,
                    "cu_seqlens_q is only supported for TND Q",
                    argument_error,
                    "cu_seqlens_q",
                    "Cu_seqlens_q is only supported when layout_q is TND",
                )
            batch_count = call.q.shape[0]
            query_rows_per_batch = call.q.shape[1]
            batch_mode = "single" if batch_count == 1 else "bsnd"
        else:
            if call.cu_seqlens_q is None:
                _report_asc_input_error(
                    call.q,
                    "TND requires Q prefixes",
                    argument_error,
                    "cu_seqlens_q",
                    "Cu_seqlens_q is required when layout_q is TND",
                )
            _require(
                call.cu_seqlens_q.ndim == 1 and call.cu_seqlens_q.numel() >= 2,
                "cu_seqlens_q must be INT32 [B+1] with B>0",
            )
            batch_count = call.cu_seqlens_q.numel() - 1
            query_rows_per_batch = call.q.shape[0]
            batch_mode = "single" if batch_count == 1 else "tnd"
            if not call.pa_mode and call.cu_seqlens_ori_kv is None:
                _report_asc_input_error(
                    call.q,
                    "Linear TND requires ORI KV prefixes",
                    argument_error,
                    "cu_seqlens_ori_kv",
                    "Cu_seqlens_ori_kv is required when layout_kv is TND",
                )
            if call.has_cmp and not call.pa_mode and call.cu_seqlens_cmp_kv is None:
                _report_asc_input_error(
                    call.q,
                    "TND CMP prefix is required",
                    argument_error,
                    "cu_seqlens_cmp_kv",
                    "Cu_seqlens_cmp_kv is required when TND cmp_kv is present",
                )
        _require(batch_count > 0, "batch size must be greater than 0")
        if call.layout_kv != "TND":
            if call.cu_seqlens_ori_kv is not None or call.cu_seqlens_cmp_kv is not None:
                _report_asc_input_error(
                    call.q,
                    "KV cu_seqlens inputs are only supported for TND KV",
                    argument_error,
                    "cu_seqlens_ori_kv and cu_seqlens_cmp_kv",
                    "KV cu_seqlens inputs are only supported when layout_kv is TND",
                )
        else:
            for tensor, name in (
                (call.cu_seqlens_ori_kv, "cu_seqlens_ori_kv"),
                (call.cu_seqlens_cmp_kv, "cu_seqlens_cmp_kv"),
            ):
                if tensor is not None:
                    if tensor.shape[0] != batch_count + 1:
                        _report_asc_input_error(
                            call.q,
                            f"{name} must be [B+1]",
                            cannbotdsl.log.error_for_invalid_shape_with_reason,
                            name,
                            tensor.shape[0],
                            f"The length must be {batch_count + 1}",
                        )
        return QuantSparseN64Layout(rank, batch_count, query_rows_per_batch, batch_mode)


quant_sparse_n64_checker = QuantSparseN64Checker(
    (
        CommonChecker(),
        SeqLenChecker(),
        SparseCompressionChecker(),
        MaskChecker(),
        SinksChecker(),
        MetadataChecker(),
        PagedAttentionChecker(),
    )
)
