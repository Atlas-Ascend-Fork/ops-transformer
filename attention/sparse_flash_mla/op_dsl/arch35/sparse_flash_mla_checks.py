# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Host-side input validation for the routed sparse N64 operator."""

import ctypes
import math
import numbers
from dataclasses import dataclass

import cannbotdsl
import torch
from cannbotdsl import dtypes

from .sparse_flash_mla_compile_env import _compilation_environment

_HEAD_DIM = 512
_BASE_TILE_SIZE = 128
_QUERY_HEAD_TILE_SIZE = 64
_TND_RANK = 3
_BSND_RANK = 4
_MAX_PAGE_STRIDE = (1 << 32) - 1
_MASK_CAUSAL = 3
_MASK_SLIDING_WINDOW = 4
_ACL_BASE_FORMATS = (0, 1, 2, 30)  # NCHW, NHWC, ND, NCDHW


def _require(condition, message):
    if not condition:
        raise ValueError(f"SMLA high-performance: {message}")


def _shape_string(shape):
    return "(" + ", ".join(str(dim) for dim in shape) + ")"


@cannbotdsl.host
def _emit_asc_input_error(
    anchor: cannbotdsl.Tensor,
    template_name: cannbotdsl.Constexpr[str],
    fields: cannbotdsl.Constexpr[tuple],
):
    getattr(cannbotdsl.log, template_name)("SparseFlashMla", *fields)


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

# Host layout discovery may expose fewer dtypes than the runtime Torch build.
for _dtype_name, _ge_dtype in (("uint16", 7), ("uint32", 8), ("uint64", 10)):
    if hasattr(torch, _dtype_name):
        _ASC_DTYPE[getattr(torch, _dtype_name)] = _ge_dtype


def _validate_asc_format(tensor, name):
    if tensor.device.type == "npu":
        import torch_npu

        tensor_format = int(torch_npu.get_npu_format(tensor))
        if tensor_format in _ACL_BASE_FORMATS:
            return
    elif tensor.layout == torch.strided:
        return
    else:
        tensor_format = str(tensor.layout)
    _report_asc_input_error(
        tensor,
        f"{name} has an invalid format",
        cannbotdsl.log.error_for_invalid_format,
        name,
        tensor_format,
        "ND",
    )


def _validate_asc_tensor(query, tensor, dtype, name, legacy_name=None):
    label = legacy_name or name
    if isinstance(tensor, torch.Tensor) and tensor.device == query.device:
        _validate_asc_format(tensor, name)
        if tensor.dtype != dtype and tensor.dtype in _ASC_DTYPE:
            _report_asc_input_error(
                query,
                f"{label} has an invalid dtype or device",
                cannbotdsl.log.error_for_invalid_dtype,
                name,
                _ASC_DTYPE[tensor.dtype],
                _ASC_DTYPE[dtype],
            )
    _validate_tensor(tensor, dtype, query.device, label)


def _check_tensor_ndim(query, tensor, name, expected_ndim, legacy_message):
    if tensor.ndim != expected_ndim:
        _report_asc_input_error(
            query,
            legacy_message,
            cannbotdsl.log.error_for_invalid_shapedim,
            name,
            tensor.ndim,
            expected_ndim,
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


@dataclass(frozen=True)
class SparseN64RawInputs:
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
class SparseN64Layout:
    query_ndim: int
    batch_count: int
    query_rows_per_batch: int
    batch_mode: str


class BaseChecker:
    @staticmethod
    def _topk_length_allowed(mask_mode, sparse_indices):
        # This DSL implementation targets DAV_3510.
        return mask_mode == 0 and sparse_indices is not None

    def _can_omit_seqused_kv(self, mask_mode, sparse_indices, topk_length):
        return (
            self._topk_length_allowed(mask_mode, sparse_indices)
            and topk_length is not None
        )

    def check_single_para(self, raw_inputs, required_metadata_elements):
        pass

    def check_para_existence(self, raw_inputs):
        pass

    def check_feature(self, raw_inputs):
        pass

    def check_multi_para(self, raw_inputs, layout):
        pass


class CommonChecker(BaseChecker):
    def check_single_para(self, raw_inputs, required_metadata_elements):
        query_ndim = _BSND_RANK if raw_inputs.layout_q == "BSND" else _TND_RANK
        q = raw_inputs.q
        scale = raw_inputs.softmax_scale
        failed, error_args = self._nonfinite_scale_error(scale)
        if failed:
            _report_asc_input_error(q, *error_args)
        _require(
            self._is_valid_softmax_scale(scale), "Scale must be a finite real number"
        )
        _validate_asc_format(q, "q")
        _require(q.ndim == query_ndim, "Query rank or D is invalid")
        _require(
            all(size > 0 for size in q.shape),
            "q dimensions must be positive",
        )
        valid_query_heads = 1 <= q.shape[-2] <= _QUERY_HEAD_TILE_SIZE
        _require(valid_query_heads, "SparseN64Kernel requires 1..64 query heads")
        _validate_tensor(q, q.dtype, q.device, "Query")
        query_dtype = q.dtype
        failed, error_args = self._query_dtype_error(query_dtype)
        if failed:
            _report_asc_input_error(q, *error_args)
        _require(query_dtype in (torch.float16, torch.bfloat16), "FP16/BF16 required")

        expected_ndim = _TND_RANK if raw_inputs.layout_kv == "TND" else _BSND_RANK
        for name in ("ori_kv", "cmp_kv"):
            tensor = getattr(raw_inputs, name)
            if tensor is None:
                continue
            if isinstance(tensor, torch.Tensor):
                _validate_asc_format(tensor, name)
            failed, error_args = self._kv_descriptor_error(tensor, name, expected_ndim)
            if failed:
                _report_asc_input_error(q, *error_args)
            _validate_asc_nonempty(q, tensor, name, f"{name} is empty")
            _check_tensor_ndim(
                q, tensor, name, expected_ndim, f"{name} has an invalid rank"
            )

        for name in ("ori_kv", "cmp_kv"):
            tensor = getattr(raw_inputs, name)
            if tensor is None:
                continue
            _require(
                tensor.device == q.device,
                f"{name} must be on the query device",
            )
            failed, error_args = self._kv_stride_error(tensor, name, raw_inputs.pa_mode)
            if failed:
                _report_asc_input_error(q, *error_args)
            _require(
                self._kv_storage_covers_layout(tensor, raw_inputs.pa_mode),
                f"{name} storage cannot cover the declared KV layout",
            )

    @staticmethod
    def _nonfinite_scale_error(scale) -> tuple[bool, tuple]:
        if isinstance(scale, numbers.Real) and not math.isfinite(scale):
            return True, (
                "Scale must be a finite real number",
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "softmax_scale",
                str(scale),
                "Softmax_scale must be finite",
            )
        return False, ()

    @staticmethod
    def _query_dtype_error(dtype) -> tuple[bool, tuple]:
        if dtype not in (torch.float16, torch.bfloat16) and dtype in _ASC_DTYPE:
            return True, (
                "FP16/BF16 required",
                cannbotdsl.log.error_for_invalid_dtype,
                "q",
                _ASC_DTYPE[dtype],
                "1, 27",
            )
        return False, ()

    @staticmethod
    def _is_valid_softmax_scale(scale):
        return (
            isinstance(scale, numbers.Real)
            and not isinstance(scale, bool)
            and math.isfinite(scale)
        )

    @staticmethod
    def _kv_descriptor_error(tensor, name, expected_ndim) -> tuple[bool, tuple]:
        if tensor.numel() and tensor.ndim != expected_ndim:
            layout_name = "layout_kv" if name == "ori_kv" else "kvLayout"
            reason = (
                f"{name.capitalize()} strideVec size[{tensor.ndim}] not match "
                f"{layout_name} expect len[{expected_ndim}]"
            )
            return True, (
                reason,
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                name,
                reason,
            )
        if tensor.dtype not in (torch.float16, torch.bfloat16):
            return True, (
                f"{name} requires FP16/BF16",
                cannbotdsl.log.error_for_invalid_dtype,
                name,
                _ASC_DTYPE[tensor.dtype],
                "1, 27",
            )
        return False, ()

    @staticmethod
    def _kv_stride_error(tensor, name, pa_mode) -> tuple[bool, tuple]:
        if pa_mode:
            strides = tensor.stride()
            if not 1 <= strides[0] <= _MAX_PAGE_STRIDE:
                return CommonChecker._pa_stride_error(
                    name, 0, strides[0], f"[1, {_MAX_PAGE_STRIDE}]"
                )
            # is_contiguous() ignores singleton dimensions, including N2 == 1.
            n2, dim = tensor.shape[-2:]
            for axis, expected in enumerate((n2 * dim, dim, 1), start=1):
                if strides[axis] != expected:
                    return CommonChecker._pa_stride_error(
                        name, axis, strides[axis], expected
                    )
        elif tensor.stride(0) != math.prod(tensor.shape[1:]):
            reason = (
                f"{name.capitalize()} only support non-continuous keying on the 0-axis"
            )
            return True, (
                reason,
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                name,
                reason,
            )
        return False, ()

    @staticmethod
    def _pa_stride_error(name, axis, actual, expected):
        return True, (
            f"{name} axis {axis} has incorrect stride {actual}, expected {expected}",
            cannbotdsl.log.error_for_invalid_stride,
            f"{name} axis {axis}",
            str(actual),
            str(expected),
        )

    @staticmethod
    def _kv_storage_covers_layout(tensor, pa_mode):
        # Native kernels address a flat span relative to the original view's storage offset.
        elements = tensor.numel()
        if pa_mode:
            elements = (tensor.shape[0] - 1) * tensor.stride(0) + math.prod(
                tensor.shape[1:]
            )
        available = (
            tensor.untyped_storage().nbytes() // tensor.element_size()
            - tensor.storage_offset()
        )
        return elements <= available

    def check_multi_para(self, raw_inputs, layout):
        if raw_inputs.q.shape[-1] != _HEAD_DIM:
            _report_asc_input_error(
                raw_inputs.q,
                "Query rank or D is invalid",
                cannbotdsl.log.error_for_invalid_value,
                "q head dimension",
                raw_inputs.q.shape[-1],
                _HEAD_DIM,
            )

        for name in ("ori_kv", "cmp_kv"):
            tensor = getattr(raw_inputs, name)
            if tensor is None:
                continue
            failed, error_args = self._kv_shape_error(tensor, name, raw_inputs.pa_mode)
            if failed:
                _report_asc_input_error(raw_inputs.q, *error_args)
        for name in ("ori_kv", "cmp_kv"):
            tensor = getattr(raw_inputs, name)
            if tensor is not None and tensor.dtype != raw_inputs.q.dtype:
                reason = f"Q and {name} dtype must be the same"
                _report_asc_input_error(
                    raw_inputs.q,
                    reason,
                    cannbotdsl.log.error_for_invalid_dtypes_with_reason,
                    f"q and {name}",
                    f"{_ASC_DTYPE[raw_inputs.q.dtype]} and {_ASC_DTYPE[tensor.dtype]}",
                    reason,
                )
        if raw_inputs.layout_kv == "BSND":
            for name in ("ori_kv", "cmp_kv"):
                tensor = getattr(raw_inputs, name)
                if tensor is not None and tensor.shape[0] != raw_inputs.q.shape[0]:
                    reason = f"{name.capitalize()} batch must equal q batch"
                    _report_asc_input_error(
                        raw_inputs.q,
                        reason,
                        cannbotdsl.log.error_for_invalid_shapes_with_reason,
                        f"q and {name} batch",
                        f"{raw_inputs.q.shape[0]} and {tensor.shape[0]}",
                        reason,
                    )

    @staticmethod
    def _kv_shape_error(tensor, name, pa_mode) -> tuple[bool, tuple]:
        for axis, expected, label in (
            (-2, 1, "kv_n"),
            (-1, _HEAD_DIM, "head dimension"),
        ):
            if tensor.shape[axis] != expected:
                field = f"{name} {label}"
                return True, (
                    f"{field} must be {expected}",
                    cannbotdsl.log.error_for_invalid_value,
                    field,
                    tensor.shape[axis],
                    expected,
                )
        if pa_mode and tensor.shape[1] > 1024:
            return True, (
                "PA page size must be <= 1024",
                cannbotdsl.log.error_for_invalid_value,
                f"{name} block size",
                tensor.shape[1],
                "[1, 1024]",
            )
        return False, ()


class SeqLenChecker(BaseChecker):
    def check_single_para(self, raw_inputs, required_metadata_elements):
        for name, tensor in self._n64_sequence_inputs(raw_inputs).items():
            if tensor is not None:
                _validate_asc_tensor(raw_inputs.q, tensor, torch.int32, name)
                message = (
                    f"{name} must be [B+1]"
                    if name.startswith("cu_seqlens")
                    else f"{name} must be [B]"
                )
                _check_tensor_ndim(raw_inputs.q, tensor, name, 1, message)
                _validate_asc_nonempty(raw_inputs.q, tensor, name, message)

    def check_para_existence(self, raw_inputs):
        def reject(name, reason):
            _report_asc_input_error(
                raw_inputs.q,
                reason,
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                name,
                reason,
            )

        failed, error_args = self._query_cu_seqlens_error(raw_inputs)
        if failed:
            reject(*error_args)
        failed, error_args = self._kv_cu_seqlens_error(raw_inputs)
        if failed:
            reject(*error_args)
        if not raw_inputs.pa_mode:
            return
        failed, error_args = self._pa_seqused_kv_error(raw_inputs)
        if failed:
            name, reason = error_args
            _report_asc_input_error(
                raw_inputs.q,
                reason,
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                name,
                reason,
            )

    def _pa_seqused_kv_error(self, raw_inputs) -> tuple[bool, tuple]:
        if raw_inputs.seqused_ori_kv is None and not self._can_omit_seqused_kv(
            raw_inputs.ori_mask_mode,
            raw_inputs.ori_sparse_indices,
            raw_inputs.ori_topk_length,
        ):
            reason = (
                "Seqused_ori_kv is required for Paged Attention unless ORI_SPARSE or ORI_CMP_SPARSE "
                "uses mask_mode=0 with ori_sparse_indices and ori_topk_length"
            )
            return True, ("seqused_ori_kv and ori_topk_length", reason)
        if (
            raw_inputs.has_cmp
            and raw_inputs.seqused_cmp_kv is None
            and not self._can_omit_seqused_kv(
                raw_inputs.cmp_mask_mode,
                raw_inputs.cmp_sparse_indices,
                raw_inputs.cmp_topk_length,
            )
        ):
            reason = (
                "Seqused_cmp_kv is required for Paged Attention cmp_kv unless ORI_CMP_SPARSE uses "
                "mask_mode=0 with cmp_sparse_indices and cmp_topk_length"
            )
            return True, ("seqused_cmp_kv and cmp_topk_length", reason)
        return False, ()

    @staticmethod
    def _query_cu_seqlens_error(raw_inputs) -> tuple[bool, tuple]:
        if raw_inputs.layout_q == "TND":
            if raw_inputs.cu_seqlens_q is None:
                return True, (
                    "cu_seqlens_q",
                    "When layout_q is TND, cu_seqlens_q must be provided",
                )
        elif raw_inputs.cu_seqlens_q is not None:
            return True, (
                "cu_seqlens_q",
                "When layout_q is BSND, cu_seqlens_q should be null",
            )
        return False, ()

    @staticmethod
    def _kv_cu_seqlens_error(raw_inputs) -> tuple[bool, tuple]:
        if raw_inputs.layout_kv == "TND":
            if raw_inputs.cu_seqlens_ori_kv is None:
                return True, (
                    "cu_seqlens_ori_kv",
                    "Cu_seqlens_ori_kv is required when layout_kv is TND",
                )
            if raw_inputs.has_cmp and raw_inputs.cu_seqlens_cmp_kv is None:
                return True, (
                    "cu_seqlens_cmp_kv",
                    "Cu_seqlens_cmp_kv is required when TND cmp_kv is present",
                )
        elif (
            raw_inputs.cu_seqlens_ori_kv is not None
            or raw_inputs.cu_seqlens_cmp_kv is not None
        ):
            return True, (
                "cu_seqlens_ori_kv and cu_seqlens_cmp_kv",
                "KV cu_seqlens inputs are only supported when layout_kv is TND",
            )
        return False, ()

    def check_multi_para(self, raw_inputs, layout):
        if layout.batch_count <= 0:
            reason = "Batch size must be greater than 0"
            _report_asc_input_error(
                raw_inputs.q,
                reason,
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "batch size",
                layout.batch_count,
                reason,
            )
        for name, tensor in self._n64_sequence_inputs(raw_inputs).items():
            expected = layout.batch_count + int(name.startswith("cu_seqlens"))
            if tensor is not None and tensor.shape[0] != expected:
                _report_asc_input_error(
                    raw_inputs.q,
                    f"{name} must contain {expected} elements",
                    cannbotdsl.log.error_for_invalid_shape_with_reason,
                    name,
                    tensor.shape[0],
                    f"The length must be {expected}",
                )

    @staticmethod
    def _n64_sequence_inputs(call):
        return {
            "cu_seqlens_q": call.cu_seqlens_q,
            "cu_seqlens_ori_kv": call.cu_seqlens_ori_kv,
            "cu_seqlens_cmp_kv": call.cu_seqlens_cmp_kv,
            "seqused_q": call.seqused_q,
            "seqused_ori_kv": call.seqused_ori_kv,
            "seqused_cmp_kv": call.seqused_cmp_kv,
            "cmp_residual_kv": call.cmp_residual_kv,
        }


class SparseCompressionChecker(BaseChecker):
    def check_single_para(self, raw_inputs, required_metadata_elements):
        query_ndim = raw_inputs.q.ndim
        _require(raw_inputs.topk_value_mode == 1, "Topk value mode 1 is required")
        if not 1 <= raw_inputs.cmp_ratio <= _BASE_TILE_SIZE:
            _report_asc_input_error(
                raw_inputs.q,
                "Invalid CMP ratio",
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "cmp_ratio",
                raw_inputs.cmp_ratio,
                "Cmp_ratio must be in range [1, 128]",
            )
        for tensor, name, label in (
            (raw_inputs.ori_sparse_indices, "ori_sparse_indices", "ORI sparse indices"),
            (raw_inputs.cmp_sparse_indices, "cmp_sparse_indices", "CMP sparse indices"),
        ):
            if tensor is not None:
                _validate_asc_tensor(raw_inputs.q, tensor, torch.int32, name, label)
                message = f"{label} has an invalid shape"
                _check_tensor_ndim(raw_inputs.q, tensor, name, query_ndim, message)
                _validate_asc_nonempty(raw_inputs.q, tensor, name, message)
        for tensor, name, kv in (
            (raw_inputs.ori_topk_length, "ori_topk_length", raw_inputs.ori_kv),
            (raw_inputs.cmp_topk_length, "cmp_topk_length", raw_inputs.cmp_kv),
        ):
            if tensor is not None:
                _validate_asc_tensor(raw_inputs.q, tensor, torch.int32, name)
                n2 = (
                    kv.shape[-2] if isinstance(kv, torch.Tensor) and kv.ndim >= 2 else 1
                )
                expected = (*raw_inputs.q.shape[: query_ndim - 2], n2)
                message = f"{name} must have shape {expected}"
                _check_tensor_ndim(raw_inputs.q, tensor, name, query_ndim - 1, message)
                _validate_asc_nonempty(raw_inputs.q, tensor, name, message)

    def check_para_existence(self, raw_inputs):
        failed, error_args = self._missing_cmp_kv_error(raw_inputs)
        if failed:
            _report_asc_input_error(raw_inputs.q, *error_args)
        failed, error_args = self._cmp_residual_presence_error(raw_inputs)
        if failed:
            _report_asc_input_error(raw_inputs.q, *error_args)
        failed, error_args = self._topk_length_presence_error(raw_inputs)
        if failed:
            _report_asc_input_error(raw_inputs.q, *error_args)
        if raw_inputs.has_cmp:
            _require(
                raw_inputs.cmp_sparse_indices is not None,
                "CMP sparse indices are required",
            )

    @staticmethod
    def _missing_cmp_kv_error(raw_inputs) -> tuple[bool, tuple]:
        if raw_inputs.has_cmp:
            return False, ()
        for name in (
            "cmp_sparse_indices",
            "cmp_topk_length",
            "cmp_residual_kv",
            "cmp_block_table",
            "cu_seqlens_cmp_kv",
            "seqused_cmp_kv",
        ):
            if getattr(raw_inputs, name) is not None:
                return True, (
                    f"{name} requires cmp_kv",
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    name,
                    f"{name.capitalize()} requires cmp_kv",
                )
        if raw_inputs.cmp_ratio != 1:
            return True, (
                "ORI-only requires CMP ratio1/mask0",
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "cmp_ratio",
                raw_inputs.cmp_ratio,
                "Cmp_ratio must be 1 when cmp_kv is absent",
            )
        return False, ()

    @staticmethod
    def _cmp_residual_presence_error(raw_inputs) -> tuple[bool, tuple]:
        argument_error = cannbotdsl.log.error_for_invalid_argument_with_reason
        if (
            raw_inputs.has_cmp
            and raw_inputs.cmp_mask_mode == _MASK_CAUSAL
            and raw_inputs.cmp_ratio != 1
        ):
            if raw_inputs.cmp_residual_kv is None:
                return True, (
                    "Compressed causal residual is required",
                    argument_error,
                    "cmp_residual_kv",
                    "Cmp_residual_kv is required when cmp_mask_mode is 3 and cmp_ratio is not 1",
                )
        elif raw_inputs.cmp_residual_kv is not None:
            return True, (
                "cmp_residual_kv requires cmp_kv, cmp_mask_mode=3 and cmp_ratio!=1",
                argument_error,
                "cmp_residual_kv",
                "Cmp_residual_kv is not supported when cmp_mask_mode is 0 or cmp_ratio is 1, "
                f"but got cmp_mask_mode={raw_inputs.cmp_mask_mode}, cmp_ratio={raw_inputs.cmp_ratio}",
            )
        return False, ()

    def _topk_length_presence_error(self, raw_inputs) -> tuple[bool, tuple]:
        argument_error = cannbotdsl.log.error_for_invalid_argument_with_reason
        ori_topk_length_allowed = self._topk_length_allowed(
            raw_inputs.ori_mask_mode, raw_inputs.ori_sparse_indices
        )
        cmp_topk_length_allowed = self._topk_length_allowed(
            raw_inputs.cmp_mask_mode, raw_inputs.cmp_sparse_indices
        )
        if ori_topk_length_allowed and raw_inputs.ori_topk_length is None:
            return True, (
                "ORI mask0 requires ori_topk_length",
                argument_error,
                "ori_topk_length",
                "Ori_topk_length is required when ori_sparse_indices is present and ori_mask_mode is 0",
            )
        if cmp_topk_length_allowed and raw_inputs.cmp_topk_length is None:
            return True, (
                "CMP mask0 requires cmp_topk_length",
                argument_error,
                "cmp_topk_length",
                "Cmp_topk_length is required when cmp_sparse_indices is present and cmp_mask_mode is 0",
            )
        if raw_inputs.ori_topk_length is not None and not ori_topk_length_allowed:
            reason = "Ori_topk_length is only allowed when ori_sparse_indices is present and ori_mask_mode is 0"
            return True, (reason, argument_error, "ori_topk_length", reason)
        if raw_inputs.cmp_topk_length is not None and not cmp_topk_length_allowed:
            reason = "Cmp_topk_length is only allowed when cmp_sparse_indices is present and cmp_mask_mode is 0"
            return True, (reason, argument_error, "cmp_topk_length", reason)
        return False, ()

    def check_multi_para(self, raw_inputs, layout):
        query_ndim = layout.query_ndim
        if not raw_inputs.is_ori_dense:
            self._validate_sparse_indices(
                raw_inputs.q,
                raw_inputs.ori_sparse_indices,
                ((raw_inputs.q.shape[0], 1),)
                if query_ndim == _TND_RANK
                else ((raw_inputs.q.shape[0], raw_inputs.q.shape[1], 1),),
                "ori_sparse_indices",
                "ORI sparse indices",
            )
        if raw_inputs.cmp_kv is not None:
            self._validate_sparse_indices(
                raw_inputs.q,
                raw_inputs.cmp_sparse_indices,
                ((raw_inputs.q.shape[0], 1),)
                if query_ndim == _TND_RANK
                else ((raw_inputs.q.shape[0], raw_inputs.q.shape[1], 1),),
                "cmp_sparse_indices",
                "CMP sparse indices",
            )

        for indices in (raw_inputs.ori_sparse_indices, raw_inputs.cmp_sparse_indices):
            if indices is not None:
                _require(
                    indices.shape[-1] < 1 << 31, "Sparse width exceeds the int32 ABI"
                )
        for name in ("ori_topk_length", "cmp_topk_length"):
            self.validate_topk_length(
                raw_inputs.q, getattr(raw_inputs, name), raw_inputs.layout_q, 1, name
            )

    @staticmethod
    def _validate_sparse_indices(query, indices, prefixes, name, legacy_name):
        message = f"{legacy_name} has an invalid shape"
        indices_ndim = len(prefixes[0]) + 1
        if tuple(indices.shape[:-1]) not in prefixes:
            _report_asc_input_error(
                query,
                message,
                cannbotdsl.log.error_for_invalid_shape,
                name,
                _shape_string(indices.shape),
                "(b, q_s, kv_n, topk)"
                if indices_ndim == _BSND_RANK
                else "(q_t, kv_n, topk)",
            )

    @staticmethod
    def validate_topk_length(q, length, layout_q, num_heads_kv, name):
        """Validate the public Transformer top-k length shape before flattening."""
        if length is None:
            return
        _validate_asc_tensor(q, length, torch.int32, name)
        query_ndim = _BSND_RANK if layout_q == "BSND" else _TND_RANK
        _require(
            layout_q in ("BSND", "TND") and q.ndim == query_ndim,
            "Invalid Q layout/rank",
        )
        expected = (
            (q.shape[0], q.shape[1], num_heads_kv)
            if layout_q == "BSND"
            else (q.shape[0], num_heads_kv)
        )
        legacy_message = f"{name} must have shape {expected}"
        _check_tensor_ndim(q, length, name, len(expected), legacy_message)
        _validate_asc_nonempty(q, length, name, legacy_message)
        if tuple(length.shape) != expected:
            _report_asc_input_error(
                q,
                legacy_message,
                cannbotdsl.log.error_for_invalid_shape,
                name,
                _shape_string(length.shape),
                "(b, q_s, kv_n)" if layout_q == "BSND" else "(q_t, kv_n)",
            )


class MaskChecker(BaseChecker):
    def check_single_para(self, raw_inputs, required_metadata_elements):
        if raw_inputs.ori_mask_mode not in (0, _MASK_CAUSAL, _MASK_SLIDING_WINDOW):
            _report_asc_input_error(
                raw_inputs.q,
                "Unsupported mask mode",
                cannbotdsl.log.error_for_invalid_value,
                "ori_mask_mode",
                raw_inputs.ori_mask_mode,
                "0, 3 or 4",
            )
        if raw_inputs.cmp_mask_mode not in (0, _MASK_CAUSAL):
            _report_asc_input_error(
                raw_inputs.q,
                "Unsupported mask mode",
                cannbotdsl.log.error_for_invalid_value,
                "cmp_mask_mode",
                raw_inputs.cmp_mask_mode,
                "0 or 3",
            )
        if raw_inputs.ori_win_left < -1 or raw_inputs.ori_win_right < -1:
            _report_asc_input_error(
                raw_inputs.q,
                "Invalid ORI window",
                cannbotdsl.log.error_for_invalid_values_with_reason,
                "ori_win_left and ori_win_right",
                f"{raw_inputs.ori_win_left}, {raw_inputs.ori_win_right}",
                "Both values must be -1 or non-negative",
            )

    def check_feature(self, raw_inputs):
        if raw_inputs.ori_mask_mode != _MASK_SLIDING_WINDOW and (
            raw_inputs.ori_win_left != -1 or raw_inputs.ori_win_right != -1
        ):
            _report_asc_input_error(
                raw_inputs.q,
                "ori_win_left and ori_win_right must be -1 unless ori_mask_mode is 4",
                cannbotdsl.log.error_for_invalid_values_with_reason,
                "ori_win_left and ori_win_right",
                f"{raw_inputs.ori_win_left}, {raw_inputs.ori_win_right}",
                "Ori_win_left and ori_win_right must be -1 when ori_mask_mode is not 4",
            )
        _require(
            not raw_inputs.is_ori_dense
            or (
                raw_inputs.cmp_kv is not None
                and raw_inputs.cmp_sparse_indices is not None
            ),
            "Dense ORI is supported only for CSA",
        )
        _require(
            raw_inputs.is_ori_dense
            or raw_inputs.cmp_kv is None
            or raw_inputs.cmp_sparse_indices is not None,
            "ORI sparse with dense CMP is unsupported",
        )
        if not raw_inputs.has_cmp and raw_inputs.cmp_mask_mode != 0:
            _report_asc_input_error(
                raw_inputs.q,
                "ORI-only requires CMP ratio1/mask0",
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "cmp_mask_mode",
                raw_inputs.cmp_mask_mode,
                "Cmp_mask_mode must be 0 when cmp_kv is absent",
            )
        if not raw_inputs.pa_mode:
            _require(
                raw_inputs.ori_block_table is None
                and raw_inputs.cmp_block_table is None,
                "block tables are only supported when layout_kv is PA_BBND",
            )


class PagedAttentionChecker(BaseChecker):
    def check_single_para(self, raw_inputs, required_metadata_elements):
        for name in ("ori_block_table", "cmp_block_table"):
            table = getattr(raw_inputs, name)
            if table is not None:
                _validate_asc_tensor(raw_inputs.q, table, torch.int32, name)
                _check_tensor_ndim(
                    raw_inputs.q, table, name, 2, f"{name} must have two dimensions"
                )
                _validate_asc_nonempty(
                    raw_inputs.q, table, name, f"{name} must be nonempty"
                )

    def check_para_existence(self, raw_inputs):
        def reject(name, reason):
            _report_asc_input_error(
                raw_inputs.q,
                reason,
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                name,
                reason,
            )

        if not raw_inputs.pa_mode:
            if (
                raw_inputs.ori_block_table is not None
                or raw_inputs.cmp_block_table is not None
            ):
                reject(
                    "ori_block_table and cmp_block_table",
                    "Block tables are only supported when layout_kv is PA_BBND",
                )
            return
        if raw_inputs.ori_block_table is None:
            reject(
                "ori_block_table",
                "Ori_block_table is required when layout_kv is PA_BBND",
            )
        if raw_inputs.has_cmp != (raw_inputs.cmp_block_table is not None):
            reject(
                "cmp_block_table",
                "Cmp_block_table must be present exactly when PA cmp_kv is present",
            )
        if raw_inputs.seqused_ori_kv is None and not self._can_omit_seqused_kv(
            raw_inputs.ori_mask_mode,
            raw_inputs.ori_sparse_indices,
            raw_inputs.ori_topk_length,
        ):
            reject(
                "seqused_ori_kv and ori_topk_length",
                "Seqused_ori_kv is required with ori_block_table unless ORI_SPARSE or ORI_CMP_SPARSE uses "
                "mask_mode=0 with ori_sparse_indices and ori_topk_length",
            )
        if (
            raw_inputs.has_cmp
            and raw_inputs.seqused_cmp_kv is None
            and not self._can_omit_seqused_kv(
                raw_inputs.cmp_mask_mode,
                raw_inputs.cmp_sparse_indices,
                raw_inputs.cmp_topk_length,
            )
        ):
            reject(
                "seqused_cmp_kv and cmp_topk_length",
                "Seqused_cmp_kv is required with cmp_block_table unless ORI_CMP_SPARSE uses mask_mode=0 "
                "with cmp_sparse_indices and cmp_topk_length",
            )

    def check_multi_para(self, raw_inputs, layout):
        for name in ("ori_block_table", "cmp_block_table"):
            table = getattr(raw_inputs, name)
            if table is not None and table.shape[0] != layout.batch_count:
                reason = (
                    f"The first dimension must equal batch size {layout.batch_count}"
                )
                _report_asc_input_error(
                    raw_inputs.q,
                    reason,
                    cannbotdsl.log.error_for_invalid_shape_with_reason,
                    name,
                    table.shape[0],
                    reason,
                )

        for kv, table in (
            (raw_inputs.ori_kv, raw_inputs.ori_block_table),
            (raw_inputs.cmp_kv, raw_inputs.cmp_block_table),
        ):
            if table is not None:
                _require(
                    table.shape[1] * kv.shape[1] < 1 << 31,
                    "PA logical capacity exceeds the int32 ABI",
                )


class SinksChecker(BaseChecker):
    def check_single_para(self, raw_inputs, required_metadata_elements):
        if raw_inputs.sinks is not None:
            _validate_asc_tensor(raw_inputs.q, raw_inputs.sinks, torch.float32, "sinks")
            message = "sinks must be FP32[N1]"
            _check_tensor_ndim(raw_inputs.q, raw_inputs.sinks, "sinks", 1, message)
            _validate_asc_nonempty(raw_inputs.q, raw_inputs.sinks, "sinks", message)

    def check_multi_para(self, raw_inputs, layout):
        if raw_inputs.sinks is not None:
            message = "sinks must be FP32[N1]"
            if raw_inputs.sinks.shape[0] != raw_inputs.q.shape[-2]:
                _report_asc_input_error(
                    raw_inputs.q,
                    message,
                    cannbotdsl.log.error_for_invalid_shape_with_reason,
                    "sinks",
                    raw_inputs.sinks.shape[0],
                    f"The length must equal q_n {raw_inputs.q.shape[-2]}",
                )


class MetadataChecker(BaseChecker):
    def check_single_para(self, raw_inputs, required_metadata_elements):
        if raw_inputs.metadata is None:
            return
        _validate_asc_tensor(raw_inputs.q, raw_inputs.metadata, torch.int32, "metadata")
        _check_tensor_ndim(
            raw_inputs.q,
            raw_inputs.metadata,
            "metadata",
            1,
            "1-D INT32 metadata is required",
        )
        if raw_inputs.metadata.shape[0] < required_metadata_elements:
            _report_asc_input_error(
                raw_inputs.q,
                f"INT32 metadata must contain at least {required_metadata_elements} elements",
                cannbotdsl.log.error_for_invalid_shapesize,
                "metadata",
                str(raw_inputs.metadata.shape[0]),
                f"at least {required_metadata_elements}",
            )

    def check_para_existence(self, raw_inputs):
        if raw_inputs.metadata is None:
            _report_asc_input_error(
                raw_inputs.q,
                "metadata must be a Tensor",
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                "metadata",
                "Metadata is required in the current version",
            )


class SoftmaxLseChecker(BaseChecker):
    """The Python entry point owns the LSE output descriptor and allocation."""


class SparseN64Checker:
    def __init__(self, checkers):
        self._checkers = tuple(checkers)

    def process(self, raw_inputs, required_metadata_elements):
        self._check_query_descriptor_from_wrapper(raw_inputs)
        self._check_parser_prerequisites(raw_inputs)
        for checker in self._checkers:
            checker.check_single_para(raw_inputs, required_metadata_elements)
        for checker in self._checkers:
            checker.check_para_existence(raw_inputs)
        for checker in self._checkers:
            checker.check_feature(raw_inputs)
        layout = self.derive_sparse_n64_layout(raw_inputs)
        for checker in self._checkers:
            checker.check_multi_para(raw_inputs, layout)
        return layout

    @staticmethod
    def _check_query_descriptor_from_wrapper(call):
        _require(isinstance(call.q, torch.Tensor), "q must be a Tensor")
        query_ndim = _BSND_RANK if call.layout_q == "BSND" else _TND_RANK
        if call.q.device.type == "npu":
            if call.layout_q not in ("BSND", "TND"):
                raise RuntimeError(
                    f"The layout of query only support BSND and TND, but got {call.layout_q}"
                )
            if call.q.numel() == 0:
                raise RuntimeError("Tensor query is empty.")
            if call.q.ndim != query_ndim:
                raise RuntimeError(
                    f"When the layout of query is {call.layout_q}, the query dimension "
                    f"must be {query_ndim}, but got {call.q.ndim}"
                )

    @staticmethod
    def _check_parser_prerequisites(raw_inputs):
        # These parser diagnostics precede descriptor and residual/presence checks in ASC.
        failed, error_args = SparseN64Checker._parser_required_input_error(raw_inputs)
        if failed:
            _report_asc_input_error(raw_inputs.q, *error_args)
        if raw_inputs.layout_q == "BSND" and raw_inputs.q.ndim == _BSND_RANK:
            batch_count = raw_inputs.q.shape[0]
        elif raw_inputs.layout_q == "TND" and isinstance(
            raw_inputs.cu_seqlens_q, torch.Tensor
        ):
            batch_count = raw_inputs.cu_seqlens_q.numel() - 1
        else:
            return

        failed, error_args = SparseN64Checker._parser_cmp_indices_prefix_error(
            raw_inputs
        )
        if failed:
            _report_asc_input_error(raw_inputs.q, *error_args)
        # A zero-length TND prefix cannot supply B for the CMP checks below.
        if batch_count < 0 and (
            raw_inputs.seqused_cmp_kv is not None
            or raw_inputs.cmp_residual_kv is not None
            or (raw_inputs.pa_mode and raw_inputs.cmp_block_table is not None)
        ):
            reason = "The shape size of cu_seqlens_q should be greater than 0"
            _report_asc_input_error(
                raw_inputs.q,
                reason,
                cannbotdsl.log.error_for_invalid_shapesize_with_reason,
                "cu_seqlens_q",
                raw_inputs.cu_seqlens_q.numel(),
                reason,
            )
        if raw_inputs.pa_mode and raw_inputs.ori_block_table is not None:
            # GetMaxBlockNumPerBatch inspects both table ranks before using CMP's batch axis.
            for name in ("ori_block_table", "cmp_block_table"):
                table = getattr(raw_inputs, name)
                if table is not None:
                    _check_tensor_ndim(
                        raw_inputs.q, table, name, 2, f"{name} must have two dimensions"
                    )
            failed, error_args = SparseN64Checker._parser_cmp_block_table_batch_error(
                raw_inputs.cmp_block_table, batch_count
            )
            if failed:
                _report_asc_input_error(raw_inputs.q, *error_args)
        for name in ("seqused_cmp_kv", "cmp_residual_kv"):
            tensor = getattr(raw_inputs, name)
            if isinstance(tensor, torch.Tensor) and tensor.numel() != batch_count:
                reason = (
                    f"{name.capitalize()}'s dimension should be equal to {batch_count}"
                )
                _report_asc_input_error(
                    raw_inputs.q,
                    reason,
                    cannbotdsl.log.error_for_invalid_shapesize_with_reason,
                    name,
                    tensor.numel(),
                    reason,
                )

    @staticmethod
    def _parser_required_input_error(raw_inputs) -> tuple[bool, tuple]:
        argument_error = cannbotdsl.log.error_for_invalid_argument_with_reason
        if raw_inputs.ori_kv is None:
            reason = "The tensor of ori_kv is nullptr"
            return True, (reason, argument_error, "ori_kv", reason)
        if raw_inputs.layout_kv not in ("BSND", "TND", "PA_BBND"):
            return True, (
                "Invalid layout_kv",
                cannbotdsl.log.error_for_invalid_value,
                "layout_kv",
                raw_inputs.layout_kv,
                "BSND, PA_BBND or TND",
            )
        if not raw_inputs.pa_mode and raw_inputs.layout_kv != raw_inputs.layout_q:
            reason = "Layout_q and layout_kv only support BSND/BSND, TND/TND, BSND/PA_BBND or TND/PA_BBND"
            return True, (
                reason,
                cannbotdsl.log.error_for_invalid_values_with_reason,
                "layout_q and layout_kv",
                f"{raw_inputs.layout_q} and {raw_inputs.layout_kv}",
                reason,
            )
        if raw_inputs.cmp_sparse_indices is not None and not raw_inputs.has_cmp:
            reason = "When cmp_sparse_indices is not nullptr, cmp_kv cannot be nullptr"
            return True, (reason, argument_error, "cmp_kv", reason)
        if raw_inputs.sinks is None:
            reason = "sinks must be provided"
            return True, (reason, argument_error, "sinks", reason)
        return False, ()

    @staticmethod
    def _parser_cmp_indices_prefix_error(raw_inputs) -> tuple[bool, tuple]:
        indices = raw_inputs.cmp_sparse_indices
        if indices is not None and raw_inputs.has_cmp:
            is_tnd = raw_inputs.layout_q == "TND"
            sequence_axis = 0 if is_tnd else 1
            query_ndim = _TND_RANK if is_tnd else _BSND_RANK
            if (
                indices.ndim != query_ndim
                or indices.shape[sequence_axis] != raw_inputs.q.shape[sequence_axis]
            ):
                reason = "T size check failed" if is_tnd else "S1 size check failed"
                return True, (
                    reason,
                    cannbotdsl.log.error_for_invalid_shape_with_reason,
                    "cmp_sparse_indices",
                    str(list(indices.shape)),
                    reason,
                )
        return False, ()

    @staticmethod
    def _parser_cmp_block_table_batch_error(table, batch_count) -> tuple[bool, tuple]:
        if table is not None and table.shape[0] != batch_count:
            reason = (
                f"Cmp_block_table's first dimension({table.shape[0]}) "
                f"should be equal to query's B({batch_count})"
            )
            shape = ", ".join(str(dim) for dim in table.shape)
            return True, (
                reason,
                cannbotdsl.log.error_for_invalid_shape_with_reason,
                "cmp_block_table",
                shape,
                reason,
            )
        return False, ()

    @staticmethod
    def derive_sparse_n64_layout(raw_inputs):
        if raw_inputs.layout_q == "BSND":
            batch_count, query_rows_per_batch = raw_inputs.q.shape[:2]
            batch_mode = "bsnd"
        else:
            batch_count = raw_inputs.cu_seqlens_q.numel() - 1
            query_rows_per_batch = raw_inputs.q.shape[0]
            batch_mode = "tnd"
        return SparseN64Layout(
            raw_inputs.q.ndim,
            batch_count,
            query_rows_per_batch,
            "single" if batch_count == 1 else batch_mode,
        )


sparse_n64_checker = SparseN64Checker(
    (
        CommonChecker(),
        SeqLenChecker(),
        SparseCompressionChecker(),
        MaskChecker(),
        PagedAttentionChecker(),
        SinksChecker(),
        MetadataChecker(),
        SoftmaxLseChecker(),
    )
)
