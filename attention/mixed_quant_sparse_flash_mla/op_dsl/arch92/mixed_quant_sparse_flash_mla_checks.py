# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Arch92 host-side checks for MixedQuantSparseFlashMla."""

import ctypes
import math
from dataclasses import dataclass, fields
from typing import Optional

import cannbotdsl
import torch

_OP_NAME = "MixedQuantSparseFlashMla"
_LAYOUT = {"BSND": 0, "TND": 1, "PA_BBND": 2}
# Torch's ACLNN adapter treats these storage formats as ordinary strided tensors.
_ACL_BASE_FORMATS = (0, 1, 2, 30)  # NCHW, NHWC, ND, NCDHW
_ASC_DTYPE = {
    getattr(torch, name): code
    for name, code in (
        ("float32", 0),
        ("float16", 1),
        ("int8", 2),
        ("int32", 3),
        ("uint8", 4),
        ("int16", 6),
        ("uint16", 7),
        ("uint32", 8),
        ("int64", 9),
        ("uint64", 10),
        ("float64", 11),
        ("bool", 12),
        ("complex64", 16),
        ("complex128", 17),
        ("qint8", 18),
        ("qint32", 20),
        ("quint8", 21),
        ("bfloat16", 27),
        ("complex32", 33),
        ("float8_e5m2", 35),
        ("float8_e4m3fn", 36),
        ("float8_e8m0fnu", 37),
        ("float4_e2m1fn_x2", 40),
    )
    if hasattr(torch, name)
}
_LENGTHS = (
    "cu_seqlens_q",
    "cu_seqlens_ori_kv",
    "cu_seqlens_cmp_kv",
    "seqused_q",
    "seqused_ori_kv",
    "seqused_cmp_kv",
    "cmp_residual_kv",
)
_INDICES = ("ori_sparse_indices", "cmp_sparse_indices")
_TOPK = ("ori_topk_length", "cmp_topk_length")
_TABLES = ("ori_block_table", "cmp_block_table")
_KV = ("ori_kv", "cmp_kv")
_KV_RECORD_BYTES = {1: (608, 608), 2: (584, 584), 4: (544, 320)}
_MAX_PAGE_STRIDE = (1 << 31) - 1


@cannbotdsl.host
def _emit_asc_input_error(
    anchor: cannbotdsl.Tensor,
    template_name: cannbotdsl.Constexpr[str],
    args: cannbotdsl.Constexpr[tuple],
):
    getattr(cannbotdsl.log, template_name)(_OP_NAME, *args)


_emit_asc_input_error.setOpConfig(compile={"force_jit": True})


def _report_asc_input_error(q, template, *args):
    """Use the opbase template and ACL error manager, as in SparseFlashMla."""
    template_name = template.__name__
    args = tuple(map(str, args))
    if isinstance(q, torch.Tensor) and q.device.type == "npu":
        anchor = torch.empty((1,), dtype=torch.int32, device=q.device)
        recent_error = ctypes.CDLL("libascendcl.so").aclGetRecentErrMsg
        recent_error.restype = ctypes.c_char_p
        recent_error.argtypes = []
        program = cannbotdsl.compile(
            _emit_asc_input_error,
            cannbotdsl.TensorSpec((1,), cannbotdsl.dtypes.int32),
            template_name,
            args,
        )
        try:
            program(anchor)
            message = recent_error()
        finally:
            program.close()
        if message:
            raise RuntimeError(message.decode("utf-8", errors="replace"))

    from cannbotdsl.utils._error_message_catalog import TEMPLATES

    spec = TEMPLATES[template_name]
    values = dict(zip(spec["params"], (_OP_NAME, *args)))
    raise RuntimeError(spec["message"] % tuple(values[k] for k in spec["key_params"]))


def _shape_string(shape):
    return "(" + ", ".join(map(str, shape)) + ")"


def normalize_layouts(layout_q, layout_kv):
    layout_q, layout_kv = str(layout_q), str(layout_kv)
    q_name, kv_name = layout_q.upper(), layout_kv.upper()
    if q_name in ("BSND", "TND"):
        layout_q = q_name
    if kv_name == "PA":
        layout_kv = "PA_BBND"
    elif kv_name in _LAYOUT:
        layout_kv = kv_name
    return layout_q, layout_kv


def check_query_from_wrapper(q, layout_q):
    """Check the query descriptor before allocating Torch outputs."""
    if not isinstance(q, torch.Tensor):
        _report_asc_input_error(
            q,
            cannbotdsl.log.error_for_invalid_argument_with_reason,
            "q",
            "Q is required",
        )
    if layout_q not in ("BSND", "TND"):
        _report_asc_input_error(
            q,
            cannbotdsl.log.error_for_invalid_value_with_reason,
            "layout_q",
            layout_q,
            "must be BSND or TND",
        )
    if any(dim <= 0 for dim in q.shape):
        _report_asc_input_error(
            q,
            cannbotdsl.log.error_for_invalid_shape_with_reason,
            "q",
            _shape_string(q.shape),
            "Each dimension must be greater than 0",
        )
    ndim = 4 if layout_q == "BSND" else 3
    if q.ndim != ndim:
        _report_asc_input_error(
            q, cannbotdsl.log.error_for_invalid_shapedim, "q", q.ndim, ndim
        )


@dataclass
class MixedQuantRawInputs:
    q: torch.Tensor
    quant_mode: int
    layout_q: str
    layout_kv: str
    attention_out: torch.Tensor
    softmax_lse: torch.Tensor
    ori_kv: Optional[torch.Tensor] = None
    cmp_kv: Optional[torch.Tensor] = None
    ori_sparse_indices: Optional[torch.Tensor] = None
    cmp_sparse_indices: Optional[torch.Tensor] = None
    ori_block_table: Optional[torch.Tensor] = None
    cmp_block_table: Optional[torch.Tensor] = None
    cu_seqlens_q: Optional[torch.Tensor] = None
    cu_seqlens_ori_kv: Optional[torch.Tensor] = None
    cu_seqlens_cmp_kv: Optional[torch.Tensor] = None
    seqused_q: Optional[torch.Tensor] = None
    seqused_ori_kv: Optional[torch.Tensor] = None
    seqused_cmp_kv: Optional[torch.Tensor] = None
    cmp_residual_kv: Optional[torch.Tensor] = None
    ori_topk_length: Optional[torch.Tensor] = None
    cmp_topk_length: Optional[torch.Tensor] = None
    sinks: Optional[torch.Tensor] = None
    metadata: Optional[torch.Tensor] = None
    rope_head_dim: Optional[int] = None
    softmax_scale: Optional[float] = None
    cmp_ratio: int = 1
    ori_mask_mode: int = 0
    cmp_mask_mode: int = 0
    ori_win_left: int = -1
    ori_win_right: int = -1
    topk_value_mode: int = 1
    return_softmax_lse: bool = False
    key_dtype: Optional[int] = None
    value_dtype: Optional[int] = None
    kv_batch_strides: Optional[tuple] = None

    def __post_init__(self):
        if self.quant_mode == 4:
            self.layout_q, self.layout_kv = normalize_layouts(
                self.layout_q, self.layout_kv
            )
        self.softmax_scale = ctypes.c_float(
            512**-0.5 if self.softmax_scale is None else self.softmax_scale
        ).value
        if self.rope_head_dim is None:
            self.rope_head_dim = 64
        if isinstance(self.sinks, torch.Tensor) and self.sinks.shape == (0,):
            # MixedQuantSparseFlashMlaProcessSinks treats this descriptor as nullptr.
            self.sinks = None

    @property
    def query_rank(self):
        return 4 if self.layout_q == "BSND" else 3

    @property
    def batch_size(self):
        if self.layout_q == "BSND":
            return self.q.shape[0]
        return self.cu_seqlens_q.shape[0] - 1

    @property
    def pa_mode(self):
        return self.layout_kv == "PA_BBND"

    def reject(self, template, *args):
        _report_asc_input_error(self.q, template, *args)


class BaseChecker:
    def check_single_para(self, call):
        pass

    def check_para_existence(self, call):
        pass

    def check_feature(self, call):
        pass

    def check_multi_para(self, call):
        pass

    @staticmethod
    def check_tensor_desc(call, name, *dtypes, allow_uint8_view=False):
        tensor = getattr(call, name)
        if not isinstance(tensor, torch.Tensor):
            call.reject(
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                name,
                "Tensor desc cannot be null",
            )
        if tensor.device.type == "npu":
            import torch_npu

            npu_format = int(torch_npu.get_npu_format(tensor))
            if npu_format not in _ACL_BASE_FORMATS:
                call.reject(
                    cannbotdsl.log.error_for_invalid_format, name, npu_format, "ND"
                )
        elif tensor.layout != torch.strided:
            call.reject(
                cannbotdsl.log.error_for_invalid_format, name, str(tensor.layout), "ND"
            )
        if tensor.dtype not in dtypes and not (
            allow_uint8_view and tensor.dtype == torch.uint8
        ):
            call.reject(
                cannbotdsl.log.error_for_invalid_dtype,
                name,
                _ASC_DTYPE.get(tensor.dtype, 28),
                ", ".join(str(_ASC_DTYPE[dtype]) for dtype in dtypes),
            )

    @staticmethod
    def check_dim_num(call, name, ndim):
        actual = getattr(call, name).ndim
        if actual != ndim:
            call.reject(cannbotdsl.log.error_for_invalid_shapedim, name, actual, ndim)

    @staticmethod
    def check_no_empty_dim(call, name, *, allow_empty_first_axis=False):
        shape = getattr(call, name).shape
        if allow_empty_first_axis and shape and shape[0] == 0:
            return
        if any(dim <= 0 for dim in shape):
            call.reject(
                cannbotdsl.log.error_for_invalid_shape_with_reason,
                name,
                _shape_string(shape),
                "Each dimension must be greater than 0",
            )

    @staticmethod
    def check_shape(call, name, expected):
        shape = getattr(call, name).shape
        actual = _shape_string(shape)
        if len(shape) != len(expected):
            call.reject(
                cannbotdsl.log.error_for_invalid_shape_with_reason,
                name,
                actual,
                "Shape dim number does not match the documented shape",
            )
        for axis, (dim, size) in enumerate(zip(shape, expected)):
            if dim != size:
                call.reject(
                    cannbotdsl.log.error_for_invalid_shape_with_reason,
                    name,
                    actual,
                    f"Dimension {axis} must be {size}",
                )

    @staticmethod
    def check_same_shape(call, left, right):
        left_shape, right_shape = getattr(call, left).shape, getattr(call, right).shape
        names = f"{left} and {right}"
        shapes = f"{_shape_string(left_shape)} and {_shape_string(right_shape)}"
        if len(left_shape) != len(right_shape):
            call.reject(
                cannbotdsl.log.error_for_invalid_shapes_with_reason,
                names,
                shapes,
                "Tensor dim numbers must be the same",
            )
        for axis, (left_dim, right_dim) in enumerate(zip(left_shape, right_shape)):
            if left_dim != right_dim:
                call.reject(
                    cannbotdsl.log.error_for_invalid_shapes_with_reason,
                    names,
                    shapes,
                    f"Dimension {axis} must be the same",
                )

    def check_int32_tensor(self, call, name, ndim, *, allow_empty_first_axis=False):
        if getattr(call, name) is not None:
            self.check_tensor_desc(call, name, torch.int32)
            self.check_dim_num(call, name, ndim)
            self.check_no_empty_dim(
                call, name, allow_empty_first_axis=allow_empty_first_axis
            )


class CommonChecker(BaseChecker):
    def check_single_para(self, call):
        if not math.isfinite(call.softmax_scale):
            scale = f"{call.softmax_scale:f}"
            if (
                math.isnan(call.softmax_scale)
                and math.copysign(1, call.softmax_scale) < 0
            ):
                scale = "-nan"
            call.reject(
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "softmax_scale",
                scale,
                "Softmax_scale must be finite",
            )
        # AscendC checks tensor descriptors before rejecting TurboQuant on arch92.
        io_dtypes = (torch.bfloat16,)
        if call.quant_mode == 3:
            io_dtypes = (torch.float16, torch.bfloat16)
        kv_rank = 3 if call.layout_kv == "TND" else 4
        if call.quant_mode == 3:
            ori_dtypes, cmp_dtypes = io_dtypes, (torch.uint8,)
        elif call.quant_mode == 4:
            ori_dtypes = cmp_dtypes = (torch.uint8,)
        else:
            ori_dtypes = cmp_dtypes = (torch.float8_e4m3fn,)

        for name, dtypes, ndim in (
            ("q", io_dtypes, call.query_rank),
            ("ori_kv", ori_dtypes, kv_rank),
            ("cmp_kv", cmp_dtypes, kv_rank),
            ("attention_out", io_dtypes, call.query_rank),
        ):
            if getattr(call, name) is not None:
                self.check_tensor_desc(
                    call,
                    name,
                    *dtypes,
                    allow_uint8_view=call.quant_mode not in (3, 4) and name in _KV,
                )
                self.check_no_empty_dim(
                    call,
                    name,
                    allow_empty_first_axis=(
                        call.quant_mode == 3
                        and call.layout_q == "TND"
                        and name not in _KV
                    ),
                )
                self.check_dim_num(call, name, ndim)

    def check_para_existence(self, call):
        if call.q is None:
            call.reject(
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                "q",
                "Q is required",
            )
        if call.ori_kv is None:
            if call.quant_mode != 4:
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    "ori_kv",
                    "Ori_kv is required in all supported modes",
                )
            elif call.cmp_kv is None:
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    "ori_kv/cmp_kv",
                    "At least one KV input is required when quant_mode is 4",
                )
        if call.attention_out is None:
            call.reject(
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                "attention_out",
                "Attention_out is required",
            )

    def check_feature(self, call):
        if not call.pa_mode and call.layout_q != call.layout_kv:
            call.reject(
                cannbotdsl.log.error_for_invalid_values_with_reason,
                "layout_q and layout_kv",
                f"{_LAYOUT[call.layout_q]} and {_LAYOUT[call.layout_kv]}",
                "Non-PA layout_q and layout_kv must be the same",
            )

    def check_multi_para(self, call):
        self.check_same_shape(call, "q", "attention_out")
        q_heads, q_dim = call.q.shape[-2:]
        if not 1 <= q_heads <= 128:
            call.reject(
                cannbotdsl.log.error_for_invalid_value, "q_n", q_heads, "[1, 128]"
            )
        if q_dim != 512:
            call.reject(
                cannbotdsl.log.error_for_invalid_value, "q head dimension", q_dim, "512"
            )
        for name, head_dim in zip(_KV, _KV_RECORD_BYTES[call.quant_mode]):
            kv = getattr(call, name)
            if kv is None:
                continue
            if kv.shape[-2] != 1:
                call.reject(
                    cannbotdsl.log.error_for_invalid_value,
                    f"{name} kv_n",
                    kv.shape[-2],
                    "1",
                )
            if kv.shape[-1] != head_dim:
                call.reject(
                    cannbotdsl.log.error_for_invalid_value,
                    f"{name} head dimension",
                    kv.shape[-1],
                    head_dim,
                )
            if call.pa_mode and not 1 <= kv.shape[1] <= 1024:
                call.reject(
                    cannbotdsl.log.error_for_invalid_value,
                    f"{name} block size",
                    kv.shape[1],
                    "[1, 1024]",
                )
            if call.pa_mode:
                self._check_pa_strides(call, name, kv)

        if call.layout_kv == "BSND":
            for name in _KV:
                kv = getattr(call, name)
                if kv is not None and kv.shape[0] != call.q.shape[0]:
                    call.reject(
                        cannbotdsl.log.error_for_invalid_shapes_with_reason,
                        f"q and {name} batch",
                        f"{call.q.shape[0]} and {kv.shape[0]}",
                        f"{name.capitalize()} batch must equal q batch",
                    )

    @staticmethod
    def _check_pa_strides(call, name, kv):
        strides = kv.stride()
        if not 1 <= strides[0] <= _MAX_PAGE_STRIDE:
            call.reject(
                cannbotdsl.log.error_for_invalid_stride,
                f"{name} axis 0",
                strides[0],
                f"[1, {_MAX_PAGE_STRIDE}]",
            )
        n2, dim = kv.shape[-2:]
        for axis, expected in enumerate((n2 * dim, dim, 1), start=1):
            if strides[axis] != expected:
                call.reject(
                    cannbotdsl.log.error_for_invalid_stride,
                    f"{name} axis {axis}",
                    strides[axis],
                    expected,
                )


class SeqLenChecker(BaseChecker):
    def check_single_para(self, call):
        for name in _LENGTHS:
            self.check_int32_tensor(call, name, 1)

    def check_para_existence(self, call):
        if call.layout_q == "TND":
            if call.cu_seqlens_q is None:
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    "cu_seqlens_q",
                    "Cu_seqlens_q is required when layout_q is TND",
                )
        elif call.cu_seqlens_q is not None:
            call.reject(
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                "cu_seqlens_q",
                "Cu_seqlens_q is only supported when layout_q is TND",
            )

        if call.layout_kv == "TND":
            if call.quant_mode != 4 or call.kv_batch_strides is None:
                if call.ori_kv is not None and call.cu_seqlens_ori_kv is None:
                    call.reject(
                        cannbotdsl.log.error_for_invalid_argument_with_reason,
                        "cu_seqlens_ori_kv",
                        "Cu_seqlens_ori_kv is required when layout_kv is TND",
                    )
                if call.cmp_kv is not None and call.cu_seqlens_cmp_kv is None:
                    call.reject(
                        cannbotdsl.log.error_for_invalid_argument_with_reason,
                        "cu_seqlens_cmp_kv",
                        "Cu_seqlens_cmp_kv is required when TND cmp_kv is present",
                    )
        elif call.cu_seqlens_ori_kv is not None or call.cu_seqlens_cmp_kv is not None:
            call.reject(
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                "cu_seqlens_ori_kv and cu_seqlens_cmp_kv",
                "KV cu_seqlens inputs are only supported when layout_kv is TND",
            )

        if call.pa_mode:
            if (
                call.ori_kv is not None
                and call.seqused_ori_kv is None
                and call.ori_topk_length is None
            ):
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    "seqused_ori_kv and ori_topk_length",
                    "Seqused_ori_kv is required for Paged Attention unless ORI_SPARSE or ORI_CMP_SPARSE "
                    "uses mask_mode=0 with ori_topk_length",
                )
            if (
                call.cmp_kv is not None
                and call.seqused_cmp_kv is None
                and call.cmp_topk_length is None
            ):
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    "seqused_cmp_kv and cmp_topk_length",
                    "Seqused_cmp_kv is required for Paged Attention cmp_kv unless ORI_CMP_SPARSE uses "
                    "mask_mode=0 with cmp_topk_length",
                )

    def check_multi_para(self, call):
        batch = call.batch_size
        if batch <= 0:
            call.reject(
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "batch size",
                batch,
                "Batch size must be greater than 0",
            )
        for name in _LENGTHS:
            tensor = getattr(call, name)
            expected = batch + name.startswith("cu_seqlens_")
            if tensor is not None and tensor.shape[0] != expected:
                call.reject(
                    cannbotdsl.log.error_for_invalid_shape_with_reason,
                    name,
                    tensor.shape[0],
                    f"The length must be {expected}",
                )


class SparseCompressionChecker(BaseChecker):
    def check_single_para(self, call):
        if not 1 <= call.cmp_ratio <= 128:
            call.reject(
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "cmp_ratio",
                call.cmp_ratio,
                "Cmp_ratio must be in range [1, 128]",
            )
        if call.topk_value_mode not in (1, 2):
            call.reject(
                cannbotdsl.log.error_for_invalid_value,
                "topk_value_mode",
                call.topk_value_mode,
                "1 or 2",
            )
        for name in _INDICES:
            self.check_int32_tensor(
                call,
                name,
                call.query_rank,
                allow_empty_first_axis=(
                    call.quant_mode == 3
                    and call.layout_q == "TND"
                    and name == "cmp_sparse_indices"
                ),
            )
        for name in _TOPK:
            self.check_int32_tensor(call, name, call.query_rank - 1)

    def check_para_existence(self, call):
        if call.cmp_kv is None:
            for name in (
                "cmp_sparse_indices",
                "cmp_topk_length",
                "cmp_residual_kv",
                "cmp_block_table",
                "cu_seqlens_cmp_kv",
                "seqused_cmp_kv",
            ):
                if getattr(call, name) is not None:
                    call.reject(
                        cannbotdsl.log.error_for_invalid_argument_with_reason,
                        name,
                        f"{name.capitalize()} requires cmp_kv",
                    )
            if call.cmp_ratio != 1:
                call.reject(
                    cannbotdsl.log.error_for_invalid_value_with_reason,
                    "cmp_ratio",
                    call.cmp_ratio,
                    "Cmp_ratio must be 1 when cmp_kv is absent",
                )

        if call.cmp_kv is not None and call.cmp_mask_mode == 3 and call.cmp_ratio != 1:
            if call.cmp_residual_kv is None:
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    "cmp_residual_kv",
                    "Cmp_residual_kv is required when cmp_mask_mode is 3 and cmp_ratio is not 1",
                )
        if call.cmp_residual_kv is not None and (
            call.cmp_mask_mode == 0 or call.cmp_ratio == 1
        ):
            call.reject(
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                "cmp_residual_kv",
                "Cmp_residual_kv is not supported when cmp_mask_mode is 0 or cmp_ratio is 1, "
                f"but got cmp_mask_mode={call.cmp_mask_mode}, cmp_ratio={call.cmp_ratio}",
            )
        for side in ("ori", "cmp"):
            if (
                getattr(call, f"{side}_sparse_indices") is not None
                and getattr(call, f"{side}_mask_mode") == 0
                and getattr(call, f"{side}_topk_length") is None
            ):
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    f"{side}_topk_length",
                    f"{side.capitalize()}_topk_length is required when {side}_sparse_indices is present "
                    f"and {side}_mask_mode is 0",
                )

    def check_feature(self, call):
        if call.topk_value_mode == 2:
            if not call.pa_mode:
                call.reject(
                    cannbotdsl.log.error_for_invalid_value_with_reason,
                    "topk_value_mode",
                    _LAYOUT[call.layout_kv],
                    "Topk_value_mode 2 is only supported when layout_kv is PA_BBND",
                )
            if call.ori_sparse_indices is None and call.cmp_sparse_indices is None:
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    "ori_sparse_indices/cmp_sparse_indices",
                    "At least one sparse_indices input is required when topk_value_mode is 2",
                )
        # CheckIndex rejects empty dimensions before the native cmpTopk check.

    def check_multi_para(self, call):
        prefix = "(b, q_s, kv_n" if call.layout_q == "BSND" else "(q_t, kv_n"
        expected = (*call.q.shape[:-2], 1)
        for name in _INDICES:
            tensor = getattr(call, name)
            if tensor is not None and tensor.shape[:-1] != expected:
                call.reject(
                    cannbotdsl.log.error_for_invalid_shape,
                    name,
                    _shape_string(tensor.shape),
                    prefix + ", topk)",
                )
        for name in _TOPK:
            tensor = getattr(call, name)
            if tensor is not None and tensor.shape != expected:
                call.reject(
                    cannbotdsl.log.error_for_invalid_shape,
                    name,
                    _shape_string(tensor.shape),
                    prefix + ")",
                )


class MaskChecker(BaseChecker):
    def check_single_para(self, call):
        if call.ori_mask_mode not in (0, 3, 4):
            call.reject(
                cannbotdsl.log.error_for_invalid_value,
                "ori_mask_mode",
                call.ori_mask_mode,
                "0, 3 or 4",
            )
        if call.cmp_mask_mode not in (0, 3):
            call.reject(
                cannbotdsl.log.error_for_invalid_value,
                "cmp_mask_mode",
                call.cmp_mask_mode,
                "0 or 3",
            )
        if call.ori_win_left < -1 or call.ori_win_right < -1:
            call.reject(
                cannbotdsl.log.error_for_invalid_values_with_reason,
                "ori_win_left and ori_win_right",
                f"{call.ori_win_left}, {call.ori_win_right}",
                "Both values must be -1 or non-negative",
            )

    def check_feature(self, call):
        if call.ori_mask_mode != 4 and (
            call.ori_win_left != -1 or call.ori_win_right != -1
        ):
            call.reject(
                cannbotdsl.log.error_for_invalid_values_with_reason,
                "ori_win_left and ori_win_right",
                f"{call.ori_win_left}, {call.ori_win_right}",
                "Ori_win_left and ori_win_right must be -1 when ori_mask_mode is not 4",
            )
        if call.cmp_kv is None and call.cmp_mask_mode != 0:
            call.reject(
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "cmp_mask_mode",
                call.cmp_mask_mode,
                "Cmp_mask_mode must be 0 when cmp_kv is absent",
            )


class PagedAttentionChecker(BaseChecker):
    def check_single_para(self, call):
        for name in _TABLES:
            self.check_int32_tensor(call, name, 2)

    def check_para_existence(self, call):
        if not call.pa_mode:
            if any(getattr(call, name) is not None for name in _TABLES):
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    "ori_block_table and cmp_block_table",
                    "Block tables are only supported when layout_kv is PA_BBND",
                )
            return
        if call.ori_kv is not None and call.ori_block_table is None:
            call.reject(
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                "ori_block_table",
                "Ori_block_table is required when layout_kv is PA_BBND",
            )
        if (call.cmp_kv is not None) != (call.cmp_block_table is not None):
            call.reject(
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                "cmp_block_table",
                "Cmp_block_table must be present exactly when PA cmp_kv is present",
            )
        # SeqLenChecker applies the same predicates for missing seqused inputs first.

    def check_multi_para(self, call):
        for name in _TABLES:
            table = getattr(call, name)
            if table is not None and table.shape[0] != call.batch_size:
                call.reject(
                    cannbotdsl.log.error_for_invalid_shape_with_reason,
                    name,
                    table.shape[0],
                    f"The first dimension must equal batch size {call.batch_size}",
                )


class SinksChecker(BaseChecker):
    def check_single_para(self, call):
        if call.sinks is not None:
            self.check_tensor_desc(call, "sinks", torch.float32)
            self.check_dim_num(call, "sinks", 1)
            self.check_no_empty_dim(call, "sinks")

    def check_para_existence(self, call):
        if call.sinks is None and call.quant_mode != 4:
            call.reject(
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                "sinks",
                "Sinks is required in the current version",
            )

    def check_multi_para(self, call):
        heads = call.q.shape[-2]
        if call.sinks is not None and call.sinks.shape[0] != heads:
            call.reject(
                cannbotdsl.log.error_for_invalid_shape_with_reason,
                "sinks",
                call.sinks.shape[0],
                f"The length must equal q_n {heads}",
            )


class MetadataChecker(BaseChecker):
    def check_single_para(self, call):
        if call.metadata is None:
            return
        self.check_tensor_desc(call, "metadata", torch.int32)
        self.check_dim_num(call, "metadata", 1)
        from ...mixed_quant_sparse_flash_mla import _get_smla_metadata_size

        required = (
            _get_smla_metadata_size(call.q.device)
            if isinstance(call.q, torch.Tensor) and call.q.device.type == "npu"
            else 1024
        )
        if call.metadata.shape[0] < required:
            call.reject(
                cannbotdsl.log.error_for_invalid_shapesize,
                "metadata",
                call.metadata.shape[0],
                f"at least {required}",
            )

    def check_para_existence(self, call):
        if call.metadata is None:
            call.reject(
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                "metadata",
                "Metadata is required in the current version",
            )


class SoftmaxLseChecker(BaseChecker):
    def check_single_para(self, call):
        if call.softmax_lse is not None and (
            call.return_softmax_lse or call.quant_mode == 4
        ):
            self.check_tensor_desc(call, "softmax_lse", torch.float32)

    def check_multi_para(self, call):
        if call.quant_mode != 4 and (
            not call.return_softmax_lse or call.softmax_lse is None
        ):
            return
        if call.softmax_lse is None:
            call.reject(
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                "softmax_lse",
                "Softmax_lse output tensor is required",
            )
        self.check_shape(
            call,
            "softmax_lse",
            softmax_lse_shape(call.q, call.layout_q)
            if call.return_softmax_lse
            else (0,),
        )


def softmax_lse_shape(q, layout_q):
    if layout_q == "BSND":
        return q.shape[0], 1, q.shape[1], q.shape[2]
    return 1, q.shape[0], q.shape[1]


class MixedQuantVariantChecker(BaseChecker):
    def check_single_para(self, call):
        if call.quant_mode not in (1, 2, 3, 4):
            call.reject(
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "quant_mode",
                call.quant_mode,
                "must be 1, 2 or 3",
            )
        if call.quant_mode == 3:
            call.reject(
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "quant_mode",
                call.quant_mode,
                "arch22 supports INT8 CSA mode 1 or TurboQuant mode 3; arch35/arch92 support modes 1/2",
            )
        if call.rope_head_dim != 64:
            call.reject(
                cannbotdsl.log.error_for_invalid_value,
                "rope_head_dim",
                call.rope_head_dim,
                "64",
            )
        if call.quant_mode == 2 and not call.pa_mode:
            call.reject(
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "layout_kv",
                call.layout_kv,
                "quant_mode 2 only supports PA_BBND KV layout",
            )
        if call.quant_mode == 4 and call.ori_kv is None and call.cmp_kv is not None:
            for name in (
                "ori_sparse_indices",
                "ori_block_table",
                "ori_topk_length",
                "cu_seqlens_ori_kv",
                "seqused_ori_kv",
            ):
                if getattr(call, name) is not None:
                    call.reject(
                        cannbotdsl.log.error_for_invalid_argument_with_reason,
                        name,
                        f"{name.capitalize()} requires ori_kv",
                    )

    def check_feature(self, call):
        if call.quant_mode != 4:
            return
        if call.topk_value_mode != 1:
            call.reject(
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "topk_value_mode",
                call.topk_value_mode,
                "must be 1 when quant_mode is 4",
            )
        for side in ("ori", "cmp"):
            if (
                getattr(call, f"{side}_kv") is not None
                and getattr(call, f"{side}_sparse_indices") is None
            ):
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    f"{side}_sparse_indices",
                    f"{side.capitalize()}_sparse_indices is required when {side}_kv is present",
                )

        for name in ("ori_mask_mode", "cmp_mask_mode"):
            value = getattr(call, name)
            if value != 0:
                call.reject(cannbotdsl.log.error_for_invalid_value, name, value, "0")
        for name in ("key_dtype", "value_dtype"):
            if getattr(call, name) is not None:
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    name,
                    "Explicit KV dtype overrides are not supported when quant_mode is 4",
                )

    def check_multi_para(self, call):
        if call.quant_mode != 4:
            return
        q_heads = call.q.shape[-2]
        if q_heads > 64:
            call.reject(
                cannbotdsl.log.error_for_invalid_value, "q_n", q_heads, "[1, 64]"
            )
        for field in fields(call):
            tensor = getattr(call, field.name)
            if not isinstance(tensor, torch.Tensor):
                continue
            name = field.name
            if tensor.device != call.q.device:
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    name,
                    "Tensor must be on the same device as q",
                )
            if call.pa_mode and name in _KV:
                continue  # CommonChecker validates PA strides for all quantization modes.
            if not tensor.is_contiguous():
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    name,
                    "Tensor must be contiguous",
                )

        if call.kv_batch_strides is not None:
            self._check_kv_batch_strides(call)

    @staticmethod
    def _check_kv_batch_strides(call):
        strides = call.kv_batch_strides
        if (
            call.layout_kv != "TND"
            or not isinstance(strides, (tuple, list))
            or len(strides) != 2
        ):
            call.reject(
                cannbotdsl.log.error_for_invalid_argument_with_reason,
                "kv_batch_strides",
                "Requires TND KV and (ori_tokens, cmp_tokens)",
            )
        for name, stride in zip(_KV, strides):
            kv = getattr(call, name)
            if kv is None:
                if stride is not None:
                    call.reject(
                        cannbotdsl.log.error_for_invalid_argument_with_reason,
                        "kv_batch_strides",
                        f"The entry for absent {name} must be None",
                    )
            elif type(stride) is not int or stride <= 0:
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    "kv_batch_strides",
                    f"The entry for {name} must be a positive integer",
                )
            elif kv.shape[0] != call.batch_size * stride:
                call.reject(
                    cannbotdsl.log.error_for_invalid_shapesize,
                    name,
                    kv.shape[0],
                    call.batch_size * stride,
                )


class Checker:
    _checkers = (
        CommonChecker(),
        SeqLenChecker(),
        SparseCompressionChecker(),
        MaskChecker(),
        PagedAttentionChecker(),
        SinksChecker(),
        MetadataChecker(),
        SoftmaxLseChecker(),
        MixedQuantVariantChecker(),
    )

    @staticmethod
    def _check_parser_prerequisites(call):
        if call.layout_q not in ("BSND", "TND"):
            call.reject(
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "layout_q",
                call.layout_q,
                "must be BSND or TND",
            )
        if call.layout_kv not in _LAYOUT:
            call.reject(
                cannbotdsl.log.error_for_invalid_value_with_reason,
                "layout_kv",
                call.layout_kv,
                "must be BSND, PA_BBND or TND",
            )
        if call.layout_q == "TND" and isinstance(call.cu_seqlens_q, torch.Tensor):
            size = call.cu_seqlens_q.numel()
            if size <= 1:
                call.reject(
                    cannbotdsl.log.error_for_invalid_shapesize_with_reason,
                    "cu_seqlens_q",
                    size,
                    "The shape size of cu_seqlens_q should be greater than 1",
                )
        if call.pa_mode:
            if call.ori_block_table is None and (
                call.quant_mode != 4 or call.ori_kv is not None
            ):
                call.reject(
                    cannbotdsl.log.error_for_invalid_argument_with_reason,
                    "ori_block_table",
                    "The layout_kv is PA_BBND, ori_block_table must be provided",
                )
            for name in _TABLES:
                table = getattr(call, name)
                if isinstance(table, torch.Tensor):
                    BaseChecker.check_dim_num(call, name, 2)
                    if table.shape[1] <= 0:
                        call.reject(
                            cannbotdsl.log.error_for_invalid_shape_with_reason,
                            name,
                            ", ".join(map(str, table.shape)),
                            f"{name}'s second dimension should be greater than 0",
                        )

    def process(self, call):
        self._check_parser_prerequisites(call)
        for phase in (
            "check_single_para",
            "check_para_existence",
            "check_feature",
            "check_multi_para",
        ):
            for checker in self._checkers:
                getattr(checker, phase)(call)
        return call.softmax_scale


mixed_quant_sparse_flash_mla_checker = Checker()
