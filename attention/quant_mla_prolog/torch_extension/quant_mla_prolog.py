# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from enum import IntEnum as _IntEnum
from importlib import import_module
import math as _math
from pathlib import Path
import reprlib as _reprlib
import struct as _struct
from typing import Optional as _Optional
from typing import Union as _Union

import torch as _torch
from torch._subclasses.fake_tensor import FakeTensor as _FakeTensor
from torch.library import impl

from cann_ops_transformer.op_builder import get_as_library


KV_ELEMENTS = 512
MX_GROUP_ELEMENTS = 32


class WQrQuantMode(_IntEnum):
    A8W8_MXFP8 = 1
    A8W8_HIFLOAT8_PER_TENSOR = 2
    A4W4_HIFLOAT4 = 3


class QkvQuantMode(_IntEnum):
    A16C16 = 0
    A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE = 1
    A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR = 2
    A8C8_QKV_HIFLOAT8_PER_TENSOR = 3


class CacheMode(_IntEnum):
    PA_BSND = 0
    PA_NZ = 1


class RopeMode(_IntEnum):
    NO_ROPE = 0
    ROPE_INTERLEAVE_HALF = 1
    ROPE_HALF = 2


def _mode_label(mode):
    return f"{mode.name} ({mode.value})"


_W_QR_QUANT_MODE_VALUES = tuple((_m.value for _m in WQrQuantMode))
_QKV_QUANT_MODE_VALUES = tuple((_m.value for _m in QkvQuantMode))
_CACHE_MODE_VALUES = tuple((_m.value for _m in CacheMode))
_ROPE_MODE_VALUES = tuple((_m.value for _m in RopeMode))
_VALID_PAIRS = {(0, 1), (0, 2), (1, 1), (2, 1), (3, 2), (0, 3), (2, 3)}
_SUPPORTED_W_QR_MODE_LABELS = ", ".join(
    _mode_label(WQrQuantMode(mode))
    for mode in sorted({weight for _, weight in _VALID_PAIRS})
)


def _mode_options(enum_type):
    if enum_type is WQrQuantMode:
        return _SUPPORTED_W_QR_MODE_LABELS
    return ", ".join(_mode_label(mode) for mode in enum_type)


_E4 = _torch.float8_e4m3fn
_E8 = _torch.float8_e8m0fnu


@_torch.compiler.assume_constant_result
def _diagnostic_repr(value):
    return _reprlib.repr(value)


def _describe_received_value(value):
    if value is None:
        return "None"
    kind = type(value)
    if isinstance(value, _torch.Tensor):
        type_name = "Tensor" if isinstance(value, _FakeTensor) else kind.__name__
        return f"type {type_name}, shape={tuple(value.shape)}, dtype={value.dtype}"
    if isinstance(value, _IntEnum):
        label = _mode_label(value) if type(value.value) is int else value.name
        return f"{kind.__name__}.{label}"
    scalar_types = (type(None), bool, int, float, complex, str, bytes)
    if kind is int and value.bit_length() > 4096:
        return f"type int, bit_length={value.bit_length()}"
    if kind in scalar_types:
        return f"type {kind.__name__}, value={_diagnostic_repr(value)}"
    if kind in (list, tuple):
        sample = kind(
            item
            if type(item) in scalar_types
            and (type(item) is not int or item.bit_length() <= 4096)
            else f"<{type(item).__name__}>"
            for item in value[:4]
        )
        suffix = f" (first 4 of {len(value)})" if len(value) > 4 else ""
        return f"type {kind.__name__}, value={_diagnostic_repr(sample)}{suffix}"
    return f"type {kind.__name__}"


def _dfx_text(value):
    if type(value) is float or (type(value) is int and value.bit_length() <= 4096):
        return repr(value)
    if not isinstance(value, str):
        return f"{_describe_received_value(value)} (converted to text for DFX)"
    compatible = value.encode("utf-8", errors="backslashreplace").decode("utf-8")
    if compatible != value:
        compatible += " (invalid Unicode escaped for DFX)"
    if "\x00" in compatible:
        compatible = compatible.replace("\x00", "<NUL>")
        compatible += " (contains a NUL character)"
    return compatible


def _report_validation(parameter, diagnostic):
    try:
        from cannbotdsl import log

        template, *fields = diagnostic
        report = getattr(log, template)
        fields = [_dfx_text(value) for value in fields]
        report(
            "quant_mla_prolog", _dfx_text(parameter), *fields, tag="quant_mla_prolog"
        )
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        # Preserve the original exception if the framework logger is unavailable.
        pass


def _make_validation_exception(code, message):
    if code is NotImplementedError:
        return NotImplementedError(message)
    # Keep the Torch module importable on Python 3.9 without loading the DSL.
    try:
        from cannbotdsl import CANNBotError
    except ImportError:
        return RuntimeError(_dfx_text(message))
    return CANNBotError(code, _dfx_text(message), discover_source=False)


@_torch.compiler.assume_constant_result
def _raise_compiling_validation_error(code, message, parameter, diagnostic):
    # Dynamo runs this error path outside the trace, where the DFX logger can read its context.
    _report_validation(parameter, diagnostic)
    raise _make_validation_exception(code, message)


def _validation_error(code, *, parameter, diagnostic):
    template, actual, guidance = diagnostic
    if not template.endswith("_with_reason"):
        guidance = f"Expected {guidance}"
    message = f"{parameter} received {actual}. {guidance}"
    if _torch.compiler.is_compiling():
        _raise_compiling_validation_error(code, message, parameter, diagnostic)
    _report_validation(parameter, diagnostic)
    return _make_validation_exception(code, message)


def _require_rank(name, value, rank, shape_description):
    if not isinstance(value, _torch.Tensor):
        raise _validation_error(
            "INVALID_ARGUMENT",
            parameter=name,
            diagnostic=(
                "error_for_invalid_value_with_reason",
                _describe_received_value(value),
                f"Expected a rank-{rank} Tensor {shape_description}",
            ),
        )
    if value.ndim != rank:
        raise _validation_error(
            "INVALID_ARGUMENT",
            parameter=name,
            diagnostic=(
                "error_for_invalid_shape_with_reason",
                str(tuple(value.shape)),
                f"Expected a rank-{rank} Tensor {shape_description}",
            ),
        )


def _mode_value(name, value, enum_type):
    if type(value) is enum_type:
        return value.value
    if type(value) is int:
        return value
    # Native and Torch wrappers expose separate enum classes with the same members.
    if (
        enum_type is WQrQuantMode
        and isinstance(value, _IntEnum)
        and type(value).__name__ == WQrQuantMode.__name__
        and value.value in _W_QR_QUANT_MODE_VALUES
        and WQrQuantMode(value.value).name == value.name
    ):
        return value.value
    actual = _describe_received_value(value)
    expected = _mode_options(enum_type)
    raise _validation_error(
        "INVALID_TYPE",
        parameter=name,
        diagnostic=("error_with_invalid_attr", actual, expected),
    )


def _validate_modes(w_qr_quant_mode, qkv_quant_mode, cache_mode, rope_mode):
    for name, value, enum_type, allowed in (
        ("w_qr_quant_mode", w_qr_quant_mode, WQrQuantMode, _W_QR_QUANT_MODE_VALUES),
        ("qkv_quant_mode", qkv_quant_mode, QkvQuantMode, _QKV_QUANT_MODE_VALUES),
        ("cache_mode", cache_mode, CacheMode, _CACHE_MODE_VALUES),
        ("rope_mode", rope_mode, RopeMode, _ROPE_MODE_VALUES),
    ):
        if type(value) is not int:
            actual = _describe_received_value(value)
            expected = _mode_options(enum_type)
            raise _validation_error(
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
            raise _validation_error(
                "INVALID_ARGUMENT",
                parameter=name,
                diagnostic=("error_with_invalid_attr", _dfx_text(value), expected),
            )
    if (qkv_quant_mode, w_qr_quant_mode) not in _VALID_PAIRS:
        allowed = ", ".join(
            _mode_label(WQrQuantMode(weight_mode))
            for query_mode, weight_mode in sorted(_VALID_PAIRS)
            if query_mode == qkv_quant_mode
        )
        raise _validation_error(
            "INVALID_ARGUMENT",
            parameter="w_qr_quant_mode/qkv_quant_mode",
            diagnostic=(
                "error_for_invalid_values_with_reason",
                f"w_qr_quant_mode={_mode_label(WQrQuantMode(w_qr_quant_mode))}, "
                f"qkv_quant_mode={_mode_label(QkvQuantMode(qkv_quant_mode))}",
                f"Use one of these w_qr_quant_mode values with the selected qkv_quant_mode: {allowed}",
            ),
        )
    grouped_kv_mode = QkvQuantMode.A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE
    if cache_mode == CacheMode.PA_NZ.value and qkv_quant_mode == grouped_kv_mode.value:
        raise _validation_error(
            "INVALID_ARGUMENT",
            parameter="qkv_quant_mode/cache_mode",
            diagnostic=(
                "error_for_invalid_values_with_reason",
                f"qkv_quant_mode={_mode_label(grouped_kv_mode)}, cache_mode={_mode_label(CacheMode(cache_mode))}",
                f"The selected qkv_quant_mode requires cache_mode={_mode_label(CacheMode.PA_BSND)}",
            ),
        )


def _output_specs(T, N, q_lora, Dr, w_qr_quant_mode, qkv_quant_mode, return_qr):
    q_dtype = (
        _torch.bfloat16
        if qkv_quant_mode in (0, 1)
        else _E4
        if qkv_quant_mode == 2
        else _torch.uint8
    )
    qr_dtype = _E4 if w_qr_quant_mode == 1 else _torch.uint8
    descale_qr_dtype = _E8 if w_qr_quant_mode == 1 else _torch.float32
    descale_q_shape = (
        (T, N, 1)
        if qkv_quant_mode == 2
        else (int(T != 0),)
        if qkv_quant_mode == 3
        else (0,)
    )
    if not return_qr:
        qr_shape = descale_qr_shape = (0,)
    elif w_qr_quant_mode == WQrQuantMode.A4W4_HIFLOAT4.value:
        qr_shape = (T, q_lora // 2)
        descale_qr_shape = (T, q_lora // 64)
    else:
        qr_shape = (T, q_lora)
        descale_qr_shape = (
            (T, q_lora // MX_GROUP_ELEMENTS) if w_qr_quant_mode == 1 else (int(T != 0),)
        )
    return (
        ((T, N, KV_ELEMENTS + Dr), q_dtype),
        (descale_q_shape, _torch.float32),
        (qr_shape, qr_dtype),
        (descale_qr_shape, descale_qr_dtype),
    )


def _validate_scalars(norm_eps, qr_scale, kvr_scale):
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
            raise _validation_error(
                "INVALID_TYPE",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    _describe_received_value(value),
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
            raise _validation_error(
                "INVALID_ARGUMENT",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    _dfx_text(value),
                    norm_eps_expected if name == "norm_eps" else scale_expected,
                ),
            ) from error
        if not _math.isfinite(fp32_value):
            raise _validation_error(
                "INVALID_ARGUMENT",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    repr(value),
                    norm_eps_expected if name == "norm_eps" else scale_expected,
                ),
            )
        if name == "norm_eps" and fp32_value <= 0:
            raise _validation_error(
                "INVALID_ARGUMENT",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    repr(value),
                    f"{norm_eps_expected}. FP32 value after conversion is {fp32_value!r}",
                ),
            )


def _validate_rope_inputs(rope_sin, rope_cos, T, Dr, rope_mode, device, *, fake=False):
    if rope_sin is None and rope_cos is None:
        if Dr and rope_mode:
            raise _validation_error(
                "INVALID_ARGUMENT",
                parameter="rope_sin/rope_cos",
                diagnostic=(
                    "error_for_invalid_values_with_reason",
                    f"rope_sin={_describe_received_value(rope_sin)}, rope_cos={_describe_received_value(rope_cos)}",
                    f"Expected BF16 tensors for rope_sin and rope_cos, each with shape {(T, Dr)} for {_mode_label(RopeMode(rope_mode))}",
                ),
            )
        return
    if rope_sin is None or rope_cos is None:
        raise _validation_error(
            "INVALID_ARGUMENT",
            parameter="rope_sin/rope_cos",
            diagnostic=(
                "error_for_invalid_values_with_reason",
                f"rope_sin={_describe_received_value(rope_sin)}, rope_cos={_describe_received_value(rope_cos)}",
                f"Expected two BF16 tensors of shape {(T, Dr)}. If RoPE is disabled, both may be None",
            ),
        )
    for name, value in (("rope_sin", rope_sin), ("rope_cos", rope_cos)):
        if not isinstance(value, _torch.Tensor):
            raise _validation_error(
                "INVALID_ARGUMENT",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    _describe_received_value(value),
                    "Expected a Tensor",
                ),
            )
        if tuple(value.shape) != (T, Dr):
            raise _validation_error(
                "INVALID_ARGUMENT",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_shape",
                    str(tuple(value.shape)),
                    str((T, Dr)),
                ),
            )
        if value.dtype != _torch.bfloat16:
            raise _validation_error(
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
        if not value.is_contiguous():
            raise _validation_error(
                "INVALID_ARGUMENT",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_stride",
                    str(value.stride()),
                    "contiguous strides",
                ),
            )


# Preserve bool through Torch dispatch for the shared input validators.
_TORCH_SCHEMA = "quant_mla_prolog(Tensor x, Tensor wqa, Tensor wqb, Tensor wkva, Tensor wkb, Tensor descale_x, Tensor descale_wqa, Tensor descale_wqb, Tensor descale_wkva, Tensor norm_weight_qa, Tensor norm_weight_kva, Tensor(a!) kv_cache, Tensor cache_index, Scalar w_qr_quant_mode, Scalar qkv_quant_mode, *, Tensor? quant_scale_kv=None, Tensor? rope_sin=None, Tensor? rope_cos=None, Scalar norm_eps=1e-5, Scalar cache_mode=0, Scalar qr_scale=1., Scalar kvr_scale=1., Scalar rope_mode=1, bool return_qr=False) -> (Tensor, Tensor, Tensor, Tensor)"


def _validate_mx_descale_dtypes(x, descales, dtype):
    for name, scale in zip(
        ("descale_x", "descale_wqa", "descale_wqb", "descale_wkva"), descales
    ):
        if not isinstance(scale, _torch.Tensor):
            expected = f"Expected a Tensor with dtype {dtype}"
            if name == "descale_x" and isinstance(x, _torch.Tensor) and x.ndim == 2:
                T, dim = x.shape
                expected = f"Expected a Tensor of shape {(T, dim // MX_GROUP_ELEMENTS)} with dtype {dtype}"
            raise _validation_error(
                "INVALID_TYPE",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    _describe_received_value(scale),
                    expected,
                ),
            )
        if scale.dtype != dtype:
            raise _validation_error(
                "INVALID_TYPE",
                parameter=name,
                diagnostic=("error_for_invalid_dtype", str(scale.dtype), str(dtype)),
            )


def _mx_descale_byte_views(x, descales):
    _validate_mx_descale_dtypes(x, descales, _E8)
    return tuple(scale.view(_torch.uint8) for scale in descales)


def _require_size(condition, name, actual, expected):
    if not condition:
        raise _validation_error(
            "INVALID_ARGUMENT",
            parameter=name,
            diagnostic=("error_for_invalid_shapesize", str(actual), expected),
        )


def _validate_fake_tensor(name, tensor, shape, dtype, device, *, cache=False):
    _require_rank(name, tensor, len(shape), shape)
    if tuple(tensor.shape) != shape:
        raise _validation_error(
            "INVALID_ARGUMENT",
            parameter=name,
            diagnostic=(
                "error_for_invalid_shape",
                str(tuple(tensor.shape)),
                str(shape),
            ),
        )
    if tensor.dtype not in (dtype if isinstance(dtype, tuple) else (dtype,)):
        raise _validation_error(
            "INVALID_TYPE",
            parameter=name,
            diagnostic=("error_for_invalid_dtype", str(tensor.dtype), str(dtype)),
        )
    if tensor.device != device:
        raise _validation_error(
            "INVALID_ARGUMENT",
            parameter=name,
            diagnostic=(
                "error_for_invalid_value_with_reason",
                str(tensor.device),
                f"Expected the same device as x ({device})",
            ),
        )
    if cache:
        width = shape[-1]
        stride = tensor.stride()
        if tuple(stride[1:]) == (width, width, 1) and stride[0] >= shape[1] * width:
            return
        expected = f"(s, {width}, {width}, 1) with s >= {shape[1] * width}"
    elif tensor.is_contiguous():
        return
    else:
        expected = "contiguous strides"
    raise _validation_error(
        "INVALID_ARGUMENT",
        parameter=name,
        diagnostic=("error_for_invalid_stride", str(tensor.stride()), expected),
    )


def _validate_fake_projections(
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
    w_qr_quant_mode,
    mx_scale_dtype,
):
    _require_rank("x", x, 2, "(T, dim)")
    _require_rank("wkb", wkb, 3, "(N, Dn, 512)")
    _require_rank("norm_weight_qa", norm_weight_qa, 1, "(q_lora,)")
    packed = w_qr_quant_mode == WQrQuantMode.A4W4_HIFLOAT4.value
    factor = 2 if packed else 1
    T, width = x.shape
    dim = width * factor
    N, Dn, _ = wkb.shape
    q_lora = norm_weight_qa.shape[0]
    _require_size(
        1024 <= dim <= 8192 and dim % 256 == 0,
        "x.shape[1]",
        dim,
        "in [1024, 8192] and divisible by 256",
    )
    _require_size(
        q_lora in (640, 1024, 1536, 2048),
        "norm_weight_qa.shape[0]",
        q_lora,
        "one of 640, 1024, 1536, 2048",
    )
    _require_size(1 <= N <= 128, "wkb.shape[0]", N, "in [1, 128]")
    _require_rank("wkva", wkva, 2, "(512 + Dr, dim) in ND or (dim, 512 + Dr) in NZ")
    # wkva distinguishes the two logical layouts even when wqa or wqb is square.
    weight_is_nz = wkva.shape[0] == dim
    Dr = (wkva.shape[1] * factor if weight_is_nz else wkva.shape[0]) - KV_ELEMENTS
    if (Dn, Dr) not in ((128, 64), (192, 64), (256, 0)):
        raise _validation_error(
            "INVALID_ARGUMENT",
            parameter="wkb/wkva (Dn, Dr)",
            diagnostic=(
                "error_for_invalid_shapesizes_with_reason",
                str((Dn, Dr)),
                "Supported (Dn, Dr) pairs are (128, 64), (192, 64), and (256, 0)",
            ),
        )
    mx = w_qr_quant_mode == WQrQuantMode.A8W8_MXFP8.value
    dtype = (_torch.int8, _torch.uint8) if packed else _E4 if mx else _torch.uint8
    scale_dtype = mx_scale_dtype if mx else _torch.float32
    device = x.device
    _validate_fake_tensor("x", x, (T, width), dtype, device)
    # HiF4 packs 64 values into the same 32 bytes used by one MXFP8 group.
    x_scale_shape = (T, width // MX_GROUP_ELEMENTS) if mx or packed else (1,)
    _validate_fake_tensor("descale_x", descale_x, x_scale_shape, scale_dtype, device)
    for name, weight, scale, outputs, reduction in (
        ("wqa", wqa, descale_wqa, q_lora, dim),
        ("wqb", wqb, descale_wqb, N * (Dn + Dr), q_lora),
        ("wkva", wkva, descale_wkva, KV_ELEMENTS + Dr, dim),
    ):
        shape = (
            (reduction, outputs // factor)
            if weight_is_nz
            else (outputs, reduction // factor)
        )
        _validate_fake_tensor(name, weight, shape, dtype, device)
        scale_shape = (1, outputs)
        if mx or packed:
            pair_groups = reduction // (2 * MX_GROUP_ELEMENTS * factor)
            scale_shape = (
                (pair_groups, outputs, 2) if weight_is_nz else (outputs, pair_groups, 2)
            )
        _validate_fake_tensor(
            f"descale_{name}", scale, scale_shape, scale_dtype, device
        )
    _validate_fake_tensor("wkb", wkb, (N, Dn, KV_ELEMENTS), _torch.bfloat16, device)
    _validate_fake_tensor(
        "norm_weight_qa", norm_weight_qa, (q_lora,), _torch.float32, device
    )
    _validate_fake_tensor(
        "norm_weight_kva", norm_weight_kva, (KV_ELEMENTS,), _torch.float32, device
    )
    return T, N, q_lora, Dr


def _validate_fake_cache(kv_cache, cache_index, quant_scale_kv, T, Dr, mode, device):
    _require_rank("kv_cache", kv_cache, 4, "(block_number, block_size, 1, Dtile)")
    blocks, block_size = kv_cache.shape[:2]
    _require_size(blocks > 0, "kv_cache.shape[0]", blocks, "positive")
    _require_size(
        16 <= block_size <= 1024 and block_size % 16 == 0,
        "kv_cache.shape[1]",
        block_size,
        "in [16, 1024] and divisible by 16",
    )
    width = KV_ELEMENTS + 2 * Dr + 16 if mode == 1 else KV_ELEMENTS + Dr
    dtype = (_torch.bfloat16, _E4, _E4, _torch.uint8)[mode]
    _validate_fake_tensor(
        "kv_cache", kv_cache, (blocks, block_size, 1, width), dtype, device, cache=True
    )
    _validate_fake_tensor("cache_index", cache_index, (T,), _torch.int64, device)
    if mode in (2, 3):
        _validate_fake_tensor(
            "quant_scale_kv", quant_scale_kv, (1,), _torch.float32, device
        )
    elif quant_scale_kv is not None:
        raise _validation_error(
            "INVALID_ARGUMENT",
            parameter="quant_scale_kv",
            diagnostic=(
                "error_for_invalid_value_with_reason",
                _describe_received_value(quant_scale_kv),
                f"Expected None when qkv_quant_mode is {mode}",
            ),
        )


def _fake(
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
    w_qr_quant_mode,
    qkv_quant_mode,
    *,
    quant_scale_kv=None,
    rope_sin=None,
    rope_cos=None,
    norm_eps=1e-05,
    cache_mode=0,
    qr_scale=1.0,
    kvr_scale=1.0,
    rope_mode=1,
    return_qr=False,
    _graph_byte_scales=False,
):
    _validate_modes(w_qr_quant_mode, qkv_quant_mode, cache_mode, rope_mode)
    mx_scale_dtype = _torch.uint8 if _graph_byte_scales else _E8
    if w_qr_quant_mode == WQrQuantMode.A8W8_MXFP8.value:
        _validate_mx_descale_dtypes(
            x,
            (descale_x, descale_wqa, descale_wqb, descale_wkva),
            mx_scale_dtype,
        )
    if type(return_qr) is not bool:
        raise _validation_error(
            "INVALID_ARGUMENT",
            parameter="return_qr",
            diagnostic=(
                "error_for_invalid_value_with_reason",
                _describe_received_value(return_qr),
                "return_qr must be bool (True or False)",
            ),
        )
    _validate_scalars(norm_eps, qr_scale, kvr_scale)
    T, N, q_lora, Dr = _validate_fake_projections(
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
        w_qr_quant_mode,
        mx_scale_dtype,
    )
    _validate_fake_cache(
        kv_cache, cache_index, quant_scale_kv, T, Dr, qkv_quant_mode, x.device
    )
    if Dr == 0 and rope_mode != RopeMode.NO_ROPE.value:
        raise _validation_error(
            "INVALID_ARGUMENT",
            parameter="rope_mode",
            diagnostic=(
                "error_with_invalid_attr",
                _mode_label(RopeMode(rope_mode)),
                f"{_mode_label(RopeMode.NO_ROPE)} when Dr=0",
            ),
        )
    _validate_rope_inputs(rope_sin, rope_cos, T, Dr, rope_mode, x.device, fake=True)
    return tuple(
        (
            x.new_empty(shape, dtype=dtype)
            for (shape, dtype) in _output_specs(
                T, N, q_lora, Dr, w_qr_quant_mode, qkv_quant_mode, return_qr
            )
        )
    )


def _graph_fake(*args, **attrs):
    (q, descale_q, qr, descale_qr) = _fake(*args, _graph_byte_scales=True, **attrs)
    weight_mode = args[13] if len(args) > 13 else attrs["w_qr_quant_mode"]
    if weight_mode == WQrQuantMode.A8W8_MXFP8.value:
        descale_qr = descale_qr.view(_torch.uint8)
    return (q, descale_q, qr, descale_qr)


def _is_graph_capturing(device):
    npu = _torch.npu
    if device.index is None or device.index == npu.current_device():
        return npu.is_current_stream_capturing()
    with npu.device(device):
        return npu.is_current_stream_capturing()


def quant_mla_prolog(
    x: _torch.Tensor,
    wqa: _torch.Tensor,
    wqb: _torch.Tensor,
    wkva: _torch.Tensor,
    wkb: _torch.Tensor,
    descale_x: _torch.Tensor,
    descale_wqa: _torch.Tensor,
    descale_wqb: _torch.Tensor,
    descale_wkva: _torch.Tensor,
    norm_weight_qa: _torch.Tensor,
    norm_weight_kva: _torch.Tensor,
    kv_cache: _torch.Tensor,
    cache_index: _torch.Tensor,
    w_qr_quant_mode: _Union[int, WQrQuantMode],
    qkv_quant_mode: _Union[int, QkvQuantMode],
    *,
    quant_scale_kv: _Optional[_torch.Tensor] = None,
    rope_sin: _Optional[_torch.Tensor] = None,
    rope_cos: _Optional[_torch.Tensor] = None,
    norm_eps: float = 1e-05,
    cache_mode: _Union[int, CacheMode] = CacheMode.PA_BSND,
    qr_scale: float = 1.0,
    kvr_scale: float = 1.0,
    rope_mode: _Union[int, RopeMode] = RopeMode.ROPE_INTERLEAVE_HALF,
    return_qr: bool = False,
) -> tuple[_torch.Tensor, _torch.Tensor, _torch.Tensor, _torch.Tensor]:
    """Run quantized MLA projection, normalization, RoPE and cache update.

    ``x``, weights and their descales use the selected MXFP8/HiF8 layout.
    FP32 normalization weights and
    ``cache_index`` describe normalization and the slots updated in ``kv_cache``.
    Optional scale and RoPE tensors are keyword arguments. Mode attributes accept
    integer values or the corresponding enums. Scalar attributes control epsilon and
    output scaling. Callers guarantee that quant_scale_kv contains a finite value.

    Returns ``(q, descale_q, qr, descale_qr)``; the QR slots are empty when
    ``return_qr`` is false. Cache is updated in place and is not returned.
    """
    if type(return_qr) is not bool:
        raise _validation_error(
            "INVALID_TYPE",
            parameter="return_qr",
            diagnostic=(
                "error_for_invalid_value_with_reason",
                _describe_received_value(return_qr),
                "return_qr must be bool (True or False)",
            ),
        )
    _validate_scalars(norm_eps, qr_scale, kvr_scale)
    w_qr_quant_mode = _mode_value("w_qr_quant_mode", w_qr_quant_mode, WQrQuantMode)
    qkv_quant_mode = _mode_value("qkv_quant_mode", qkv_quant_mode, QkvQuantMode)
    cache_mode = _mode_value("cache_mode", cache_mode, CacheMode)
    rope_mode = _mode_value("rope_mode", rope_mode, RopeMode)
    _validate_modes(w_qr_quant_mode, qkv_quant_mode, cache_mode, rope_mode)
    if (
        w_qr_quant_mode == WQrQuantMode.A4W4_HIFLOAT4.value
        and not _torch.compiler.is_compiling()
        and _architecture(x) != "arch92"
    ):
        raise NotImplementedError("A4W4_HIFLOAT4 requires Ascend960")
    graph_execution = _torch.compiler.is_compiling() or (
        isinstance(x, _torch.Tensor)
        and x.device.type in ("npu", "privateuseone")
        and x.ndim > 0
        and x.shape[0] != 0
        and _is_graph_capturing(x.device)
    )
    if graph_execution and w_qr_quant_mode == WQrQuantMode.A8W8_MXFP8.value:
        descale_x, descale_wqa, descale_wqb, descale_wkva = _mx_descale_byte_views(
            x, (descale_x, descale_wqa, descale_wqb, descale_wkva)
        )
    args = (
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
    )
    attrs = dict(
        quant_scale_kv=quant_scale_kv,
        rope_sin=rope_sin,
        rope_cos=rope_cos,
        norm_eps=norm_eps,
        w_qr_quant_mode=w_qr_quant_mode,
        qkv_quant_mode=qkv_quant_mode,
        cache_mode=cache_mode,
        qr_scale=qr_scale,
        kvr_scale=kvr_scale,
        rope_mode=rope_mode,
        return_qr=return_qr,
    )
    dispatch = (
        _torch.ops.cann_ops_transformer._quant_mla_prolog_graph.default
        if graph_execution
        else _torch.ops.cann_ops_transformer.quant_mla_prolog.default
    )
    result = dispatch(*args, **attrs)
    if graph_execution and w_qr_quant_mode == WQrQuantMode.A8W8_MXFP8.value:
        return (result[0], result[1], result[2], result[3].view(_E8))
    return result


get_as_library().define(_TORCH_SCHEMA)
get_as_library().define(
    _TORCH_SCHEMA.replace("quant_mla_prolog(", "_quant_mla_prolog_graph(", 1)
)
get_as_library().define(
    _TORCH_SCHEMA.replace("quant_mla_prolog(", "_quant_mla_prolog_functional(", 1)
    .replace("Tensor(a!) kv_cache", "Tensor kv_cache", 1)
    .replace(
        "-> (Tensor, Tensor, Tensor, Tensor)",
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor)",
        1,
    )
)
impl(get_as_library(), "quant_mla_prolog", "Meta")(_fake)
impl(get_as_library(), "_quant_mla_prolog_graph", "Meta")(_graph_fake)


_DSL_PREFIX = ".op_dsl" if Path(__file__).with_name("op_dsl").is_dir() else "..op_dsl"


def _architecture(x=None):
    device = getattr(x, "device", None)
    if device is None or device.type not in ("npu", "privateuseone"):
        device = _torch.npu.current_device()
    name = _torch.npu.get_device_properties(device).name.upper()
    if name.startswith("ASCEND950"):
        return "arch35"
    if name.startswith("ASCEND960"):
        return "arch92"
    raise ValueError(f"quant_mla_prolog DSL does not support device {name}")


def _dsl_module(x=None):
    return import_module(
        f"{_DSL_PREFIX}.{_architecture(x)}.quant_mla_prolog", __package__
    )


@impl(get_as_library(), "quant_mla_prolog", "PrivateUse1")
def _dispatch_eager(x, *values, **attributes):
    implementation = _dsl_module(x)
    return implementation.call_torch_with_dfx(
        implementation.execute_async, x, *values, **attributes
    )


@impl(get_as_library(), "_quant_mla_prolog_graph", "PrivateUse1")
def _dispatch_graph(x, *values, **attributes):
    implementation = _dsl_module(x)
    return implementation.call_torch_with_dfx(
        implementation.execute_graph, x, *values, **attributes
    )


@impl(get_as_library(), "_quant_mla_prolog_functional", "Meta")
def _functional_fake(*args, **attrs):
    kv_cache = args[11] if len(args) > 11 else attrs["kv_cache"]
    return (*_graph_fake(*args, **attrs), kv_cache.clone())


@impl(get_as_library(), "_quant_mla_prolog_functional", "PrivateUse1")
def _dispatch_functional(x, *args, **attrs):
    implementation = _dsl_module(x)
    return implementation.call_torch_with_dfx(
        implementation.execute_graph, x, *args, functional=True, **attrs
    )


def _register_graph_reinplace():
    try:
        from npugraph_ex._acl_concrete_graph.graph_pass import (
            InplaceableNpuOp,
            check_multi_stream_for_multi_reinplace,
            inplaceable_npu_ops,
        )
    except ImportError:
        return

    ops = _torch.ops.cann_ops_transformer
    inplaceable_npu_ops[ops._quant_mla_prolog_functional.default] = InplaceableNpuOp(
        inplace_op=ops._quant_mla_prolog_graph.default,
        mutated_arg=[11],
        extra_check=check_multi_stream_for_multi_reinplace,
    )


@_torch.ops.cann_ops_transformer.quant_mla_prolog.default.py_functionalize_impl
def _functionalize(
    ctx,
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
    w_qr_quant_mode,
    qkv_quant_mode,
    **attrs,
):
    _register_graph_reinplace()
    projections = ctx.unwrap_tensors((x, wqa, wqb, wkva, wkb))
    descales = ctx.unwrap_tensors((descale_x, descale_wqa, descale_wqb, descale_wkva))
    cache_inputs = ctx.unwrap_tensors(
        (norm_weight_qa, norm_weight_kva, kv_cache, cache_index)
    )
    optional_inputs = ctx.unwrap_tensors(attrs)
    with ctx.redispatch_to_next():
        mx_scale_bytes = (
            type(w_qr_quant_mode) is int
            and w_qr_quant_mode == WQrQuantMode.A8W8_MXFP8.value
        )
        if mx_scale_bytes:
            descales = _mx_descale_byte_views(projections[0], descales)
        q, descale_q, qr, descale_qr, updated_cache = (
            _torch.ops.cann_ops_transformer._quant_mla_prolog_functional.default(
                *projections,
                *descales,
                *cache_inputs,
                w_qr_quant_mode,
                qkv_quant_mode,
                **optional_inputs,
            )
        )
        if mx_scale_bytes:
            descale_qr = descale_qr.view(_E8)
    ctx.replace(kv_cache, updated_cache)
    ctx.commit_update(kv_cache)
    ctx.sync(kv_cache)
    return ctx.wrap_tensors((q, descale_q, qr, descale_qr))


@impl(get_as_library(), "quant_mla_prolog", "Functionalize")
def _functionalize_dispatch(*args, **attrs):
    from torch._subclasses.functional_tensor import CppFunctionalizeAPI

    return _functionalize(CppFunctionalizeAPI(), *args, **attrs)


# The package root exposes the dispatcher handle, while .ops exports the wrapper.
for _entry in (quant_mla_prolog, _torch.ops.cann_ops_transformer.quant_mla_prolog):
    _entry.QkvQuantMode = QkvQuantMode
    _entry.CacheMode = CacheMode
    _entry.RopeMode = RopeMode
    _entry.WQrQuantMode = WQrQuantMode
