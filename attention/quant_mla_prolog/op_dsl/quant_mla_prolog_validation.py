# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


import math as _math
import struct as _struct
from enum import Enum as _Enum
from enum import IntEnum as _IntEnum
from functools import wraps as _wraps
from pathlib import Path as _Path
from typing import NamedTuple
import cannbotdsl as dsl
import torch as _torch

from .quant_mla_prolog_kernel import (
    MX_GROUP_ELEMENTS,
    _dfx_text,
    _mode_label,
    describe_received_value,
)

if hasattr(_torch, "library"):
    import torch_npu as _torch_npu  # noqa: F401


_VALID_PAIRS = ((0, 1), (0, 2), (1, 1), (2, 1), (3, 2))
_NZ_FORMAT = 29


class WQrQuantMode(_IntEnum):
    A8W8_MXFP8 = 1
    A8W8_HIFLOAT8_PER_TENSOR = 2
    A4W4_HIFLOAT4 = 3


class QkvQuantMode(_Enum):
    A16C16 = 0
    A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE = 1
    A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR = 2
    A8C8_QKV_HIFLOAT8_PER_TENSOR = 3


class CacheMode(_Enum):
    PA_BSND = 0
    PA_NZ = 1


class RopeMode(_Enum):
    NO_ROPE = 0
    ROPE_INTERLEAVE_HALF = 1
    ROPE_HALF = 2


_W_QR_QUANT_MODE_VALUES = tuple(_m.value for _m in WQrQuantMode)
_QKV_QUANT_MODE_VALUES = tuple(_m.value for _m in QkvQuantMode)
_CACHE_MODE_VALUES = tuple(_m.value for _m in CacheMode)
_ROPE_MODE_VALUES = tuple(_m.value for _m in RopeMode)
_SUPPORTED_W_QR_MODE_LABELS = ", ".join(
    _mode_label(WQrQuantMode(mode))
    for mode in sorted({weight for _, weight in _VALID_PAIRS})
)


def _mode_options(enum_type):
    if enum_type is WQrQuantMode:
        return _SUPPORTED_W_QR_MODE_LABELS
    return ", ".join(_mode_label(mode) for mode in enum_type)


if hasattr(_torch, "library"):
    _E4 = _torch.float8_e4m3fn
    _E8 = _torch.float8_e8m0fnu


def _make_validation_exception(code, message):
    if code is NotImplementedError:
        return NotImplementedError(message)
    return dsl.CANNBotError(code, _dfx_text(message), discover_source=False)


def host_validation_error(code, *, parameter, diagnostic):
    template, actual, guidance = diagnostic
    if not template.endswith("_with_reason"):
        guidance = f"Expected {guidance}"
    message = f"{parameter} received {actual}. {guidance}"
    error = _make_validation_exception(code, message)
    error._mla_input_diagnostic = (parameter, diagnostic)
    return error


def call_torch_with_dfx(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except (dsl.CANNBotError, RuntimeError) as error:
        diagnostic = vars(error).pop("_mla_input_diagnostic", None)
        if diagnostic is not None:
            _report_torch_validation(*diagnostic)
        raise


def _with_torch_dfx(function):
    @_wraps(function)
    def dispatch(*args, **kwargs):
        return call_torch_with_dfx(function, *args, **kwargs)

    return dispatch


def _report_torch_validation(parameter, diagnostic):
    try:
        log = dsl.log
        template, *fields = diagnostic
        report = getattr(log, template)
        fields = [_dfx_text(value) for value in fields]
        report(
            "quant_mla_prolog", _dfx_text(parameter), *fields, tag="quant_mla_prolog"
        )
    except (AttributeError, RuntimeError, TypeError, ValueError):
        # Preserve the original exception if the framework logger is unavailable.
        pass


def require_shape_size(condition, parameter, actual, expected):
    if not condition:
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter=parameter,
            diagnostic=("error_for_invalid_shapesize", actual, expected),
        )


def mode_value(name, value, enum_type):
    if type(value) is int:
        return value
    if isinstance(value, enum_type):
        return value.value
    # The Torch wrapper defines its own WQrQuantMode for lazy DSL import.
    if (
        enum_type is WQrQuantMode
        and isinstance(value, _IntEnum)
        and type(value).__name__ == WQrQuantMode.__name__
        and value.value in _W_QR_QUANT_MODE_VALUES
        and WQrQuantMode(value.value).name == value.name
    ):
        return value.value
    actual = describe_received_value(value)
    expected = _mode_options(enum_type)
    raise host_validation_error(
        "INVALID_TYPE",
        parameter=name,
        diagnostic=("error_with_invalid_attr", actual, expected),
    )


def validate_modes(w_qr_quant_mode, qkv_quant_mode, cache_mode, rope_mode):
    for name, value, enum_type, allowed in (
        ("w_qr_quant_mode", w_qr_quant_mode, WQrQuantMode, _W_QR_QUANT_MODE_VALUES),
        ("qkv_quant_mode", qkv_quant_mode, QkvQuantMode, _QKV_QUANT_MODE_VALUES),
        ("cache_mode", cache_mode, CacheMode, _CACHE_MODE_VALUES),
        ("rope_mode", rope_mode, RopeMode, _ROPE_MODE_VALUES),
    ):
        if type(value) is not int:
            actual = describe_received_value(value)
            expected = _mode_options(enum_type)
            raise host_validation_error(
                "INVALID_TYPE",
                parameter=name,
                diagnostic=(
                    "error_with_invalid_attr",
                    actual,
                    f"integer from {expected}",
                ),
            )
        if value not in allowed:
            expected = _mode_options(enum_type)
            raise host_validation_error(
                "INVALID_ARGUMENT",
                parameter=name,
                diagnostic=("error_with_invalid_attr", _dfx_text(value), expected),
            )
    _validate_projection_mode_pair(qkv_quant_mode, w_qr_quant_mode)
    grouped_kv_mode = QkvQuantMode.A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE
    if cache_mode == CacheMode.PA_NZ.value and qkv_quant_mode == grouped_kv_mode.value:
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter="qkv_quant_mode/cache_mode",
            diagnostic=(
                "error_for_invalid_values_with_reason",
                f"qkv_quant_mode={_mode_label(grouped_kv_mode)}, cache_mode={_mode_label(CacheMode(cache_mode))}",
                f"The selected qkv_quant_mode requires cache_mode={_mode_label(CacheMode.PA_BSND)}",
            ),
        )


def _validate_projection_mode_pair(qkv_quant_mode, w_qr_quant_mode):
    if (qkv_quant_mode, w_qr_quant_mode) not in _VALID_PAIRS:
        allowed = ", ".join(
            _mode_label(WQrQuantMode(weight_mode))
            for query_mode, weight_mode in sorted(_VALID_PAIRS)
            if query_mode == qkv_quant_mode
        )
        if w_qr_quant_mode == WQrQuantMode.A4W4_HIFLOAT4.value:
            reason = (
                f"A4W4_HIFLOAT4 is not implemented. Use {allowed} with "
                f"qkv_quant_mode={_mode_label(QkvQuantMode(qkv_quant_mode))}"
            )
            raise host_validation_error(
                NotImplementedError,
                parameter="w_qr_quant_mode",
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    _mode_label(WQrQuantMode.A4W4_HIFLOAT4),
                    reason,
                ),
            )
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter="w_qr_quant_mode/qkv_quant_mode",
            diagnostic=(
                "error_for_invalid_values_with_reason",
                f"w_qr_quant_mode={_mode_label(WQrQuantMode(w_qr_quant_mode))}, "
                f"qkv_quant_mode={_mode_label(QkvQuantMode(qkv_quant_mode))}",
                f"Use one of these w_qr_quant_mode values with the selected qkv_quant_mode: {allowed}",
            ),
        )


def require_rank(name, value, rank, shape_description):
    if not isinstance(value, _torch.Tensor):
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter=name,
            diagnostic=(
                "error_for_invalid_value_with_reason",
                describe_received_value(value),
                f"Expected a rank-{rank} Tensor {shape_description}",
            ),
        )
    actual_rank = value.ndim
    if actual_rank != rank:
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter=name,
            diagnostic=(
                "error_for_invalid_shape_with_reason",
                str(tuple(value.shape)),
                f"Expected a rank-{rank} Tensor {shape_description}",
            ),
        )


def describe_npu_format(value):
    code = int(value)
    name = {2: "ND", 29: "FRACTAL_NZ"}.get(code)
    return f"{name} ({code})" if name is not None else f"NPU format {code}"


def validate_return_qr(return_qr, error_code="INVALID_ARGUMENT"):
    if not isinstance(return_qr, bool):
        raise host_validation_error(
            error_code,
            parameter="return_qr",
            diagnostic=(
                "error_for_invalid_value_with_reason",
                describe_received_value(return_qr),
                "return_qr must be bool (True or False)",
            ),
        )


def validate_no_rope_mode(Dr, rope_mode):
    if Dr == 0 and rope_mode != RopeMode.NO_ROPE.value:
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter="rope_mode",
            diagnostic=(
                "error_with_invalid_attr",
                _mode_label(RopeMode(rope_mode)),
                f"{_mode_label(RopeMode.NO_ROPE)} when Dr=0",
            ),
        )


def validate_contiguous(name, value):
    if not value.is_contiguous():
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter=name,
            diagnostic=(
                "error_for_invalid_stride",
                str(value.stride()),
                "contiguous strides",
            ),
        )


def validate_tensor(
    name, value, shape, dtype, device, *, weight_is_nz=False, cache_axis0=False
):
    if not isinstance(value, _torch.Tensor):
        raise host_validation_error(
            "INVALID_TYPE",
            parameter=name,
            diagnostic=(
                "error_for_invalid_value_with_reason",
                describe_received_value(value),
                f"Expected a Tensor of shape {tuple(shape)} with dtype {dtype}",
            ),
        )
    actual_shape = tuple(value.shape)
    if actual_shape != tuple(shape):
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter=name,
            diagnostic=(
                "error_for_invalid_shape",
                str(actual_shape),
                str(tuple(shape)),
            ),
        )
    allowed = dtype if isinstance(dtype, tuple) else (dtype,)
    if value.dtype not in allowed:
        raise host_validation_error(
            "INVALID_TYPE",
            parameter=name,
            diagnostic=("error_for_invalid_dtype", str(value.dtype), str(dtype)),
        )
    if value.device != device:
        raise _make_validation_exception(
            "INVALID_ARGUMENT",
            f"{name} is on {value.device}. Move it to the same device as x ({device})",
        )
    if cache_axis0:
        width = shape[-1]
        strides = value.stride()
        expected_inner_strides = (width, width, 1)
        if tuple(strides[1:]) != expected_inner_strides:
            raise host_validation_error(
                "INVALID_ARGUMENT",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_stride",
                    str(tuple(strides[1:])),
                    str(expected_inner_strides),
                ),
            )
        minimum_stride = shape[1] * width
        if strides[0] < minimum_stride:
            raise host_validation_error(
                "INVALID_ARGUMENT",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_stride",
                    str(strides[0]),
                    f"at least {minimum_stride} for shape {tuple(shape)}",
                ),
            )
    else:
        validate_contiguous(name, value)
    if not weight_is_nz:
        _validate_nd_tensor_format(name, value)


def _validate_nd_tensor_format(name, value):
    # Torch tags ordinary contiguous rank-4 carriers NCHW(0).
    fmt = _torch_npu.get_npu_format(value)
    if fmt not in (0, 2):
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter=name,
            diagnostic=("error_for_invalid_format", describe_npu_format(fmt), "ND"),
        )


def validate_weight_descale(
    name, scale, outputs, reduction, device, mode, weight_is_nz
):
    if not isinstance(scale, _torch.Tensor):
        raise host_validation_error(
            "INVALID_TYPE",
            parameter=name,
            diagnostic=(
                "error_for_invalid_value_with_reason",
                describe_received_value(scale),
                "Expected a Tensor",
            ),
        )
    if mode != WQrQuantMode.A8W8_MXFP8.value:
        validate_tensor(name, scale, (1, outputs), _torch.float32, device)
        return
    if scale.device != device:
        raise _make_validation_exception(
            "INVALID_ARGUMENT",
            f"{name} is on {scale.device}. Move it to the same device as x ({device})",
        )
    scale_format = _torch_npu.get_npu_format(scale)
    allowed_formats = (_NZ_FORMAT,) if weight_is_nz else (0, 2)
    if scale_format not in allowed_formats:
        weight_name = name.removeprefix("descale_")
        expected_format = "FRACTAL_NZ (29)" if weight_is_nz else "ND"
        actual_format = "ND" if scale_format == 0 else describe_npu_format(scale_format)
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter=name,
            diagnostic=(
                "error_for_invalid_format_with_reason",
                actual_format,
                f"must match weight format for {weight_name}. Expected {expected_format}",
            ),
        )
    if not weight_is_nz:
        validate_tensor(name, scale, (outputs, reduction // 64, 2), _E8, device)
        return
    validate_tensor(
        name, scale, (reduction // 64, outputs, 2), _E8, device, weight_is_nz=True
    )
    validate_nz_weight_descale_storage(name, scale, outputs, reduction)


def validate_nz_weight_descale_storage(name, scale, outputs, reduction):
    is_view, storage_offset = scale._is_view(), scale.storage_offset()
    if is_view or storage_offset != 0:
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter=name,
            diagnostic=(
                "error_for_invalid_value_with_reason",
                f"is_view={is_view}, storage_offset={storage_offset}",
                "FRACTAL_NZ (29) MX scale must be the original allocation with storage_offset=0",
            ),
        )
    storage = scale.untyped_storage()
    elements = outputs * reduction // MX_GROUP_ELEMENTS
    matches_base = scale.data_ptr() == storage.data_ptr()
    storage_size = _torch_npu.get_storage_size(scale)
    storage_bytes = storage.nbytes()
    if not matches_base or storage_size != elements or storage_bytes != elements:
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter=name,
            diagnostic=(
                "error_for_invalid_value_with_reason",
                (
                    f"storage_size={storage_size}, storage_nbytes={storage_bytes}, "
                    f"matches_storage_base={matches_base}"
                ),
                f"FRACTAL_NZ (29) MX scale requires storage shape (O/16, K/64, 16, 2), "
                f"{elements} bytes and a matching storage base",
            ),
        )


def validate_scalars(norm_eps, qr_scale, kvr_scale):
    norm_eps_expected = "Expected a finite FP32 value greater than 0"
    scale_expected = (
        "Expected a finite FP32 value. Zero and negative values are allowed. "
        "NaN and infinity are invalid"
    )
    for name, value in (
        ("norm_eps", norm_eps),
        ("qr_scale", qr_scale),
        ("kvr_scale", kvr_scale),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise host_validation_error(
                "INVALID_TYPE",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    describe_received_value(value),
                    "Expected an int or float that converts to a finite FP32 value greater than 0"
                    if name == "norm_eps"
                    else (
                        "Expected an int or float that converts to a finite FP32 value. "
                        "Zero and negative values are allowed"
                    ),
                ),
            )
        try:
            fp32_value = _struct.unpack("f", _struct.pack("f", float(value)))[0]
        except (OverflowError, _struct.error) as error:
            raise host_validation_error(
                "INVALID_ARGUMENT",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    _dfx_text(value),
                    norm_eps_expected if name == "norm_eps" else scale_expected,
                ),
            ) from error
        if not _math.isfinite(fp32_value):
            raise host_validation_error(
                "INVALID_ARGUMENT",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    repr(value),
                    norm_eps_expected if name == "norm_eps" else scale_expected,
                ),
            )
        if name == "norm_eps" and fp32_value <= 0:
            raise host_validation_error(
                "INVALID_ARGUMENT",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    repr(value),
                    f"{norm_eps_expected}. FP32 value after conversion is {fp32_value!r}",
                ),
            )


def validate_rope_inputs(rope_sin, rope_cos, T, Dr, rope_mode, device, *, fake=False):
    if rope_sin is None and rope_cos is None:
        if Dr and rope_mode:
            raise host_validation_error(
                "INVALID_ARGUMENT",
                parameter="rope_sin/rope_cos",
                diagnostic=(
                    "error_for_invalid_values_with_reason",
                    f"rope_sin={describe_received_value(rope_sin)}, rope_cos={describe_received_value(rope_cos)}",
                    f"Expected BF16 tensors for rope_sin and rope_cos, each with shape {(T, Dr)} for {_mode_label(RopeMode(rope_mode))}",
                ),
            )
        return
    if rope_sin is None or rope_cos is None:
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter="rope_sin/rope_cos",
            diagnostic=(
                "error_for_invalid_values_with_reason",
                f"rope_sin={describe_received_value(rope_sin)}, rope_cos={describe_received_value(rope_cos)}",
                f"Expected two BF16 tensors of shape {(T, Dr)}. If RoPE is disabled, both may be None",
            ),
        )
    for name, value in (("rope_sin", rope_sin), ("rope_cos", rope_cos)):
        if fake:
            # Fake tensors expose metadata only; device format is checked at execution.
            if not isinstance(value, _torch.Tensor):
                raise host_validation_error(
                    "INVALID_ARGUMENT",
                    parameter=name,
                    diagnostic=(
                        "error_for_invalid_value_with_reason",
                        describe_received_value(value),
                        "Expected a Tensor",
                    ),
                )
            if tuple(value.shape) != (T, Dr):
                raise host_validation_error(
                    "INVALID_ARGUMENT",
                    parameter=name,
                    diagnostic=(
                        "error_for_invalid_shape",
                        str(tuple(value.shape)),
                        str((T, Dr)),
                    ),
                )
            if value.dtype != _torch.bfloat16:
                raise host_validation_error(
                    "INVALID_ARGUMENT",
                    parameter=name,
                    diagnostic=(
                        "error_for_invalid_dtype",
                        str(value.dtype),
                        str(_torch.bfloat16),
                    ),
                )
            if value.device != device:
                raise _make_validation_exception(
                    "INVALID_ARGUMENT",
                    f"{name} is on {value.device}. Move it to the same device as x ({device})",
                )
            validate_contiguous(name, value)
        else:
            validate_tensor(name, value, (T, Dr), _torch.bfloat16, device)


class _ProjectionDimensions(NamedTuple):
    T: int
    dim: int
    q_lora: int
    N: int
    Dn: int
    Dr: int
    weight_is_nz: bool


def validate_projection_dimensions(x, wqa, wqb, wkva, wkb, norm_weight_qa, rope_mode):
    require_rank("x", x, 2, "(T, dim)")
    if x.device.type != "npu":
        raise _make_validation_exception(
            "INVALID_ARGUMENT", f"x must be on an NPU, got device {x.device}"
        )
    T, dim = x.shape
    require_shape_size(
        1024 <= dim <= 8192 and dim % 256 == 0,
        "x.shape[1] (dim)",
        dim,
        "in [1024, 8192] and divisible by 256",
    )
    require_rank("norm_weight_qa", norm_weight_qa, 1, "(q_lora,)")
    q_lora = norm_weight_qa.shape[0]
    require_shape_size(
        q_lora in (640, 1024, 1536, 2048),
        "norm_weight_qa.shape[0] (q_lora)",
        q_lora,
        "one of 640, 1024, 1536, 2048",
    )
    require_rank("wkb", wkb, 3, "(N, Dn, 512)")
    N, Dn, kv_lora = wkb.shape
    require_shape_size(1 <= N <= 128, "wkb.shape[0] (N)", N, "in [1, 128]")
    require_shape_size(kv_lora == 512, "wkb.shape[2] (kv_lora)", kv_lora, "512")
    for name, weight, nd_shape, nz_shape in (
        ("wqa", wqa, "(q_lora, dim)", "(dim, q_lora)"),
        ("wqb", wqb, "(N * (Dn + Dr), q_lora)", "(q_lora, N * (Dn + Dr))"),
        ("wkva", wkva, "(512 + Dr, dim)", "(dim, 512 + Dr)"),
    ):
        require_rank(
            name,
            weight,
            2,
            f"with logical shape {nd_shape} in ND (format 2) "
            f"or {nz_shape} in FRACTAL_NZ (format 29)",
        )
        if weight.device != x.device:
            raise _make_validation_exception(
                "INVALID_ARGUMENT",
                f"{name} is on {weight.device}. Move it to the same device as x ({x.device})",
            )
    formats = tuple(_torch_npu.get_npu_format(w) for w in (wqa, wqb, wkva))
    if formats not in ((2, 2, 2), (_NZ_FORMAT,) * 3):
        actual_formats = ", ".join(
            f"{name}={describe_npu_format(fmt)}"
            for name, fmt in zip(("wqa", "wqb", "wkva"), formats)
        )
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter="wqa/wqb/wkva",
            diagnostic=(
                "error_for_invalid_formats_with_reason",
                actual_formats,
                "all three weights must use ND (2) or all use FRACTAL_NZ (29)",
            ),
        )
    weight_is_nz = formats[0] == _NZ_FORMAT
    Dr = wkva.shape[1 if weight_is_nz else 0] - 512
    if (Dn, Dr) not in ((128, 64), (192, 64), (256, 0)):
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter="wkb/wkva (Dn, Dr)",
            diagnostic=(
                "error_for_invalid_shapesizes_with_reason",
                str((Dn, Dr)),
                "Supported (Dn, Dr) pairs are (128, 64), (192, 64), and (256, 0)",
            ),
        )
    validate_no_rope_mode(Dr, rope_mode)
    return _ProjectionDimensions(T, dim, q_lora, N, Dn, Dr, weight_is_nz)


def validate_cache_tensors(
    kv_cache, cache_index, quant_scale_kv, T, Dr, qkv_quant_mode, device
):
    require_rank("kv_cache", kv_cache, 4, "(block_number, block_size, 1, Dtile)")
    block_number, block_size, cache_heads, dtile = kv_cache.shape
    require_shape_size(
        block_number > 0, "kv_cache.shape[0] (block_number)", block_number, "positive"
    )
    require_shape_size(
        16 <= block_size <= 1024 and block_size % 16 == 0,
        "kv_cache.shape[1] (block_size)",
        block_size,
        "in [16, 1024] and divisible by 16",
    )
    expected_dtile = 512 + 2 * Dr + 16 if qkv_quant_mode == 1 else 512 + Dr
    cache_dtype = _torch.bfloat16 if qkv_quant_mode == 0 else _E4
    if qkv_quant_mode == 3:
        cache_dtype = _torch.uint8
    validate_tensor(
        "kv_cache",
        kv_cache,
        (block_number, block_size, 1, expected_dtile),
        cache_dtype,
        device,
        cache_axis0=True,
    )
    require_shape_size(
        cache_heads == 1 and dtile == expected_dtile,
        "kv_cache.shape[2:] (Nkv, Dtile)",
        str((cache_heads, dtile)),
        str((1, expected_dtile)),
    )
    validate_tensor("cache_index", cache_index, (T,), _torch.int64, device)
    if qkv_quant_mode in (2, 3):
        if quant_scale_kv is None:
            raise host_validation_error(
                "INVALID_TYPE",
                parameter="quant_scale_kv",
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    "None",
                    "Expected a torch.float32 Tensor of shape (1,) containing a finite scale "
                    f"when qkv_quant_mode is {_mode_label(QkvQuantMode(qkv_quant_mode))}",
                ),
            )
        validate_tensor("quant_scale_kv", quant_scale_kv, (1,), _torch.float32, device)
    elif quant_scale_kv is not None:
        raise host_validation_error(
            "INVALID_ARGUMENT",
            parameter="quant_scale_kv",
            diagnostic=(
                "error_for_invalid_value_with_reason",
                describe_received_value(quant_scale_kv),
                f"Expected None when qkv_quant_mode is {_mode_label(QkvQuantMode(qkv_quant_mode))}",
            ),
        )


def validate_projection_tensors(tensors, dimensions, columns, reductions, mode):
    x, wqa, wqb, wkva, wkb, norm_weight_qa, norm_weight_kva = tensors
    T, dim, q_lora, N, Dn, _, weight_is_nz = dimensions
    device = x.device
    data_dtype = _E4 if mode == 1 else _torch.uint8
    validate_tensor("x", x, (T, dim), data_dtype, device)
    for name, weight, width, reduction in zip(
        ("wqa", "wqb", "wkva"), (wqa, wqb, wkva), columns, reductions
    ):
        validate_tensor(
            name,
            weight,
            (reduction, width) if weight_is_nz else (width, reduction),
            data_dtype,
            device,
            weight_is_nz=weight_is_nz,
        )
    validate_tensor("wkb", wkb, (N, Dn, 512), _torch.bfloat16, device)
    validate_tensor("norm_weight_qa", norm_weight_qa, (q_lora,), _torch.float32, device)
    validate_tensor("norm_weight_kva", norm_weight_kva, (512,), _torch.float32, device)


def validate_projection_descales(
    descale_x, weight_descales, dimensions, columns, reductions, mode, device
):
    T, dim, _, _, _, _, weight_is_nz = dimensions
    descale_x_shape = (T, dim // 32) if mode == 1 else (1,)
    descale_x_dtype = _E8 if mode == 1 else _torch.float32
    validate_tensor("descale_x", descale_x, descale_x_shape, descale_x_dtype, device)
    for name, scale, width, reduction in zip(
        ("descale_wqa", "descale_wqb", "descale_wkva"),
        weight_descales,
        columns,
        reductions,
    ):
        validate_weight_descale(
            name, scale, width, reduction, device, mode, weight_is_nz
        )


def validate_inputs(
    x,
    wqa,
    wqb,
    wkva,
    wkb,
    descale_x,
    descale_wqa,
    descale_wqb,
    descale_wkva,
    norm_weight_qa,
    norm_weight_kva,
    kv_cache,
    cache_index,
    *,
    quant_scale_kv,
    rope_sin,
    rope_cos,
    norm_eps,
    w_qr_quant_mode,
    qkv_quant_mode,
    cache_mode,
    qr_scale,
    kvr_scale,
    rope_mode,
    return_qr,
):
    """Validate metadata without reading, copying or mutating device data."""
    validate_modes(w_qr_quant_mode, qkv_quant_mode, cache_mode, rope_mode)
    validate_return_qr(return_qr)
    validate_scalars(norm_eps, qr_scale, kvr_scale)
    T, dim, q_lora, N, Dn, Dr, weight_is_nz = validate_projection_dimensions(
        x, wqa, wqb, wkva, wkb, norm_weight_qa, rope_mode
    )
    dimensions = (T, dim, q_lora, N, Dn, Dr, weight_is_nz)
    columns = (q_lora, N * (Dn + Dr), 512 + Dr)
    reductions = (dim, q_lora, dim)
    validate_projection_tensors(
        (x, wqa, wqb, wkva, wkb, norm_weight_qa, norm_weight_kva),
        dimensions,
        columns,
        reductions,
        w_qr_quant_mode,
    )
    device = x.device
    validate_projection_descales(
        descale_x,
        (descale_wqa, descale_wqb, descale_wkva),
        dimensions,
        columns,
        reductions,
        w_qr_quant_mode,
        device,
    )
    validate_cache_tensors(
        kv_cache, cache_index, quant_scale_kv, T, Dr, qkv_quant_mode, device
    )
    validate_rope_inputs(rope_sin, rope_cos, T, Dr, rope_mode, device)
    return _ProjectionDimensions(T, dim, q_lora, N, Dn, Dr, weight_is_nz)


def validate_mx_scale_dtypes(descales, dtype):
    for name, value in zip(
        ("descale_x", "descale_wqa", "descale_wqb", "descale_wkva"), descales
    ):
        if not isinstance(value, _torch.Tensor):
            raise host_validation_error(
                "INVALID_TYPE",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    describe_received_value(value),
                    f"Expected a Tensor with dtype {dtype}",
                ),
            )
        if value.dtype != dtype:
            raise host_validation_error(
                "INVALID_TYPE",
                parameter=name,
                diagnostic=("error_for_invalid_dtype", str(value.dtype), str(dtype)),
            )


def validate_deployment_profile(profile):
    fields = {
        "T",
        "dim",
        "q_lora",
        "N",
        "Dn",
        "Dr",
        "w_qr_quant_mode",
        "qkv_quant_mode",
        "cache_mode",
        "rope_mode",
        "weight_format",
    }
    if set(profile) != fields:
        received = ", ".join(_dfx_text(field) for field in profile)
        raise ValueError(
            "deployment profiles accept only public shape/mode/format fields; "
            f"core_num and tiling parameters are not supported, got fields [{received}]"
        )
    T = profile["T"]
    if (
        any(type(profile[name]) is not int for name in fields - {"weight_format"})
        or T < 0
    ):
        received = ", ".join(
            f"{field}={_dfx_text(profile[field])}" for field in sorted(fields)
        )
        raise ValueError(f"invalid deployment metadata: {received}")
    dim, q_lora, N, Dn, Dr = (profile[k] for k in ("dim", "q_lora", "N", "Dn", "Dr"))
    w_qr_quant_mode, qkv_quant_mode, cache_mode, rope_mode = (
        profile[k]
        for k in ("w_qr_quant_mode", "qkv_quant_mode", "cache_mode", "rope_mode")
    )
    weight_format = profile["weight_format"]
    _validate_deployment_shape(T, dim, q_lora, N, Dn, Dr)
    _validate_deployment_modes(
        qkv_quant_mode, w_qr_quant_mode, weight_format, cache_mode, rope_mode, Dr
    )
    return T, dim, q_lora, N, Dn, Dr, w_qr_quant_mode, qkv_quant_mode, weight_format


def _validate_deployment_shape(T, dim, q_lora, N, Dn, Dr):
    if not (
        1024 <= dim <= 8192
        and dim % 256 == 0
        and q_lora in (640, 1024, 1536, 2048)
        and 1 <= N <= 128
        and (Dn, Dr) in ((128, 64), (192, 64), (256, 0))
    ):
        raise ValueError(
            f"invalid deployment shape profile: T={T}, dim={dim}, q_lora={q_lora}, N={N}, Dn={Dn}, Dr={Dr}"
        )


def _validate_deployment_modes(
    qkv_quant_mode, w_qr_quant_mode, weight_format, cache_mode, rope_mode, Dr
):
    if not (
        (qkv_quant_mode, w_qr_quant_mode) in _VALID_PAIRS
        and isinstance(weight_format, str)
        and weight_format in ("ND", "NZ")
        and cache_mode in (0, 1)
        and not (qkv_quant_mode == 1 and cache_mode == 1)
        and rope_mode in (0, 1, 2)
        and (Dr != 0 or rope_mode == 0)
    ):
        raise ValueError(
            f"invalid deployment mode profile: w_qr_quant_mode={w_qr_quant_mode}, qkv_quant_mode={qkv_quant_mode}, "
            f"cache_mode={cache_mode}, rope_mode={rope_mode}, weight_format={_dfx_text(weight_format)}"
        )


def validate_requested_core_num(core_num, available_core_num):
    if type(core_num) is not int:
        raise TypeError(
            f"core_num must be an integer or None, got {describe_received_value(core_num)}"
        )
    if not 1 <= core_num <= available_core_num:
        raise ValueError(
            f"core_num must be in [1,{available_core_num}] for the current stream, got {core_num}"
        )


def validate_native_variant_identity(variant, binary_key, target):
    if variant["binary_key"] != binary_key or variant["target"] != target:
        raise ValueError(
            f"MLA Native variant identity mismatch. Expected {binary_key!r} for {target!r}, "
            f"got key={variant['binary_key']!r}, target={variant['target']!r}"
        )


def validate_native_sidecar(binary, sidecar):
    if sidecar != _Path(str(binary) + ".meta.json"):
        raise ValueError(
            f"MLA Native sidecar path mismatch. Expected {binary.name}.meta.json next to the binary, "
            f"got {sidecar.name!r} (file name only)"
        )


def validate_native_metadata(metadata, variant, checksums, abi, contract_digest):
    if metadata["binary_sha256"] != checksums.get(variant["binary"]):
        raise ValueError(
            f"MLA Native binary SHA metadata mismatch for {variant['binary']!r} must be {checksums.get(variant['binary'])!r}, "
            f"got {metadata['binary_sha256']!r}"
        )
    if metadata["host_abi_version"] != abi:
        raise ValueError(
            f"MLA Native ABI mismatch. Expected {abi!r}, got {metadata['host_abi_version']!r}"
        )
    if metadata["contract_digest"] != contract_digest:
        raise ValueError(
            f"MLA Native call contract mismatch. Expected {contract_digest!r}, got {metadata['contract_digest']!r}"
        )


def validate_native_program_contract(program, host_abi, contract_digest):
    if (
        program.host_abi_version != host_abi
        or program.contract_digest != contract_digest
    ):
        abi, contract = program.host_abi_version, program.contract_digest
        program.close()
        raise ValueError(
            f"Loaded MLA Native ABI/contract mismatch. Expected {(host_abi, contract_digest)!r}, "
            f"got {(abi, contract)!r}"
        )


def validate_fake_inputs(
    x,
    wkb,
    norm_weight_qa,
    descales,
    w_qr_quant_mode,
    qkv_quant_mode,
    cache_mode,
    rope_mode,
    return_qr,
    scalars,
    rope_tables,
    graph_byte_scales,
):
    validate_modes(w_qr_quant_mode, qkv_quant_mode, cache_mode, rope_mode)
    if w_qr_quant_mode == WQrQuantMode.A8W8_MXFP8.value:
        validate_mx_scale_dtypes(descales, _torch.uint8 if graph_byte_scales else _E8)
    validate_return_qr(return_qr)
    validate_scalars(*scalars)
    require_rank("x", x, 2, "(T, dim)")
    require_rank("wkb", wkb, 3, "(N, Dn, 512)")
    require_rank("norm_weight_qa", norm_weight_qa, 1, "(q_lora,)")
    T = x.shape[0]
    N = wkb.shape[0]
    Dr = 0 if wkb.shape[1] == 256 else 64
    q_lora = norm_weight_qa.shape[0]
    validate_no_rope_mode(Dr, rope_mode)
    validate_rope_inputs(*rope_tables, T, Dr, rope_mode, x.device, fake=True)
    return T, N, q_lora, Dr


def validate_stream_core_quota(device):
    get_limit = getattr(_torch.npu, "get_stream_limit", None)
    if not callable(get_limit):
        raise RuntimeError(
            "current Stream quota query requires torch.npu.get_stream_limit"
        )
    try:
        limits = get_limit(_torch.npu.current_stream(device))
        cube_limit, vector_limit = limits["cube_core_num"], limits["vector_core_num"]
        if any(
            type(value) is not int or value < 0 for value in (cube_limit, vector_limit)
        ):
            raise ValueError(
                f"Stream quotas must be nonnegative integers, got "
                f"cube_core_num={_dfx_text(cube_limit)}, vector_core_num={_dfx_text(vector_limit)}"
            )
    except Exception as error:
        raise RuntimeError(
            "failed to query current Stream quota; refusing full-device fallback"
        ) from error
    return cube_limit, vector_limit
