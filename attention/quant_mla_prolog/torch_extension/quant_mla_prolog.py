# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from enum import IntEnum as _IntEnum
import math as _math
import reprlib as _reprlib
import struct as _struct
from typing import Optional as _Optional
from typing import Union as _Union

import torch as _torch
from torch.library import impl

from cann_ops_transformer.op_builder import get_as_library


KV_ELEMENTS = 512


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
_VALID_PAIRS = {(0, 1), (0, 2), (1, 1), (2, 1), (3, 2)}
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


def _describe_received_value(value):
    if value is None:
        return "None"
    kind = type(value)
    if isinstance(value, _torch.Tensor):
        return f"type {kind.__name__}, shape={tuple(value.shape)}, dtype={value.dtype}"
    if isinstance(value, _IntEnum):
        label = _mode_label(value) if type(value.value) is int else value.name
        return f"{kind.__name__}.{label}"
    scalar_types = (type(None), bool, int, float, complex, str, bytes)
    if kind is int and value.bit_length() > 4096:
        return f"type int, bit_length={value.bit_length()}"
    if kind in scalar_types:
        return f"type {kind.__name__}, value={_reprlib.repr(value)}"
    if kind in (list, tuple):
        sample = kind(
            item
            if type(item) in scalar_types
            and (type(item) is not int or item.bit_length() <= 4096)
            else f"<{type(item).__name__}>"
            for item in value[:4]
        )
        suffix = f" (first 4 of {len(value)})" if len(value) > 4 else ""
        return f"type {kind.__name__}, value={_reprlib.repr(sample)}{suffix}"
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


def _validation_error(error_type, message, *, parameter="inputs", diagnostic=None):
    try:
        from cannbotdsl import log

        parameter = _dfx_text(parameter)
        if diagnostic is not None:
            template, *fields = diagnostic
            report = getattr(log, template, None)
            if report is not None:
                fields = [_dfx_text(value) for value in fields]
                try:
                    report(
                        "quant_mla_prolog", parameter, *fields, tag="quant_mla_prolog"
                    )
                except (TypeError, ValueError):
                    pass
                else:
                    return error_type(message)
        log.error_for_invalid_argument_with_reason(
            "quant_mla_prolog", parameter, _dfx_text(message), tag="quant_mla_prolog"
        )
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        # Preserve the original exception if the framework logger is unavailable.
        pass
    return error_type(message)


def _require_rank(name, value, rank, shape_description):
    if not isinstance(value, _torch.Tensor):
        raise _validation_error(
            ValueError,
            f"{name} must be a rank-{rank} Tensor {shape_description}, "
            f"got {_describe_received_value(value)}",
            parameter=name,
        )
    if value.ndim != rank:
        raise _validation_error(
            ValueError,
            f"{name} must have rank {rank} {shape_description}, "
            f"got rank {value.ndim} with shape {tuple(value.shape)}",
            parameter=name,
            diagnostic=(
                "error_for_invalid_shapedim_with_reason",
                str(value.ndim),
                f"expected rank {rank} {shape_description}, got shape {tuple(value.shape)}",
            ),
        )


def _require(condition, message):
    if not condition:
        raise _validation_error(ValueError, message)


def _mode_value(name, value, enum_type):
    if type(value) is enum_type:
        return value.value
    if type(value) is int:
        return value
    raise _validation_error(
        TypeError,
        f"{name} must be an int or {enum_type.__name__} enum, got {_describe_received_value(value)}. "
        f"Use one of {_mode_options(enum_type)}",
        parameter=name,
    )


def _validate_modes(w_qr_quant_mode, qkv_quant_mode, cache_mode, rope_mode):
    for name, value, enum_type, allowed in (
        ("w_qr_quant_mode", w_qr_quant_mode, WQrQuantMode, _W_QR_QUANT_MODE_VALUES),
        ("qkv_quant_mode", qkv_quant_mode, QkvQuantMode, _QKV_QUANT_MODE_VALUES),
        ("cache_mode", cache_mode, CacheMode, _CACHE_MODE_VALUES),
        ("rope_mode", rope_mode, RopeMode, _ROPE_MODE_VALUES),
    ):
        if type(value) is not int:
            raise _validation_error(
                TypeError,
                f"{name} schema value must be int, got {_describe_received_value(value)}. "
                f"Use one of {_mode_options(enum_type)}",
                parameter=name,
            )
        if value not in allowed:
            expected = _mode_options(enum_type)
            raise _validation_error(
                ValueError,
                f"{name} has unsupported schema value {_dfx_text(value)}, expected one of {expected}",
                parameter=name,
                diagnostic=("error_with_invalid_attr", _dfx_text(value), expected),
            )
    if (qkv_quant_mode, w_qr_quant_mode) not in _VALID_PAIRS:
        allowed = ", ".join(
            _mode_label(WQrQuantMode(weight_mode))
            for query_mode, weight_mode in sorted(_VALID_PAIRS)
            if query_mode == qkv_quant_mode
        )
        if w_qr_quant_mode == WQrQuantMode.A4W4_HIFLOAT4.value:
            raise _validation_error(
                NotImplementedError,
                f"A4W4_HIFLOAT4 is not implemented. Use {allowed} with "
                f"qkv_quant_mode={_mode_label(QkvQuantMode(qkv_quant_mode))}",
                parameter="w_qr_quant_mode",
            )
        raise _validation_error(
            ValueError,
            f"unsupported w_qr_quant_mode={_mode_label(WQrQuantMode(w_qr_quant_mode))} "
            f"for qkv_quant_mode={_mode_label(QkvQuantMode(qkv_quant_mode))}, expected {allowed}",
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
            ValueError,
            f"qkv_quant_mode={_mode_label(grouped_kv_mode)} only supports "
            f"cache_mode={_mode_label(CacheMode.PA_BSND)}, got cache_mode={_mode_label(CacheMode(cache_mode))}",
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
    qr_shape = (T, q_lora) if return_qr else (0,)
    descale_qr_shape = (
        ((T, q_lora // 32) if w_qr_quant_mode == 1 else (int(T != 0),))
        if return_qr
        else (0,)
    )
    return (
        ((T, N, KV_ELEMENTS + Dr), q_dtype),
        (descale_q_shape, _torch.float32),
        (qr_shape, qr_dtype),
        (descale_qr_shape, descale_qr_dtype),
    )


def _validate_scalars(norm_eps, qr_scale, kvr_scale):
    for name, value in (
        ("norm_eps", norm_eps),
        ("qr_scale", qr_scale),
        ("kvr_scale", kvr_scale),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _validation_error(
                TypeError,
                f"{name} must be a real scalar (int or float), got {_describe_received_value(value)}",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    _describe_received_value(value),
                    "expected a real scalar (int or float)",
                ),
            )
        try:
            fp32_value = _struct.unpack("f", _struct.pack("f", float(value)))[0]
        except (OverflowError, _struct.error) as error:
            raise _validation_error(
                ValueError,
                f"{name} must be finite in FP32, got {_dfx_text(value)}",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    _dfx_text(value),
                    "must be finite in FP32",
                ),
            ) from error
        if not _math.isfinite(fp32_value):
            raise _validation_error(
                ValueError,
                f"{name} must be finite in FP32, got {value!r}",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    repr(value),
                    "must be finite in FP32",
                ),
            )
        if name == "norm_eps" and fp32_value <= 0:
            raise _validation_error(
                ValueError,
                "norm_eps must be strictly positive in FP32, "
                f"got {value!r} (FP32: {fp32_value!r})",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    repr(value),
                    f"must be positive in FP32, got {fp32_value!r} after conversion",
                ),
            )


def _validate_rope_inputs(rope_sin, rope_cos, T, Dr, rope_mode, device, *, fake=False):
    if rope_sin is None and rope_cos is None:
        if Dr and rope_mode:
            raise _validation_error(
                ValueError,
                f"rope_sin/rope_cos are required for active RoPE "
                f"(rope_mode={_mode_label(RopeMode(rope_mode))}, Dr={Dr}), got rope_sin=None, rope_cos=None",
                parameter="rope_sin/rope_cos",
                diagnostic=(
                    "error_for_invalid_values_with_reason",
                    f"rope_sin={_describe_received_value(rope_sin)}, rope_cos={_describe_received_value(rope_cos)}",
                    f"Provide rope_sin and rope_cos as BF16 tensors of shape {(T, Dr)} for {_mode_label(RopeMode(rope_mode))}",
                ),
            )
        return
    if rope_sin is None or rope_cos is None:
        raise _validation_error(
            ValueError,
            f"rope_sin/rope_cos must be supplied together, got rope_sin={_describe_received_value(rope_sin)}, "
            f"rope_cos={_describe_received_value(rope_cos)}",
            parameter="rope_sin/rope_cos",
            diagnostic=(
                "error_for_invalid_values_with_reason",
                f"rope_sin={_describe_received_value(rope_sin)}, rope_cos={_describe_received_value(rope_cos)}",
                f"Provide both as BF16 tensors of shape {(T, Dr)}. If RoPE is disabled, both may be None",
            ),
        )
    for name, value in (("rope_sin", rope_sin), ("rope_cos", rope_cos)):
        if not isinstance(value, _torch.Tensor):
            raise _validation_error(
                ValueError,
                f"{name} must be a Tensor, got {_describe_received_value(value)}",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    _describe_received_value(value),
                    "expected a Tensor",
                ),
            )
        if tuple(value.shape) != (T, Dr):
            raise _validation_error(
                ValueError,
                f"{name} shape must be {(T, Dr)}, got {tuple(value.shape)}",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_shape",
                    str(tuple(value.shape)),
                    str((T, Dr)),
                ),
            )
        if value.dtype != _torch.bfloat16:
            raise _validation_error(
                ValueError,
                f"{name} must be BF16, got {value.dtype}",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_dtype",
                    str(value.dtype),
                    str(_torch.bfloat16),
                ),
            )
        if value.device != device:
            raise ValueError(
                f"{name} is on {value.device}. Move it to the same device as x ({device})"
            )
        if not value.is_contiguous():
            raise _validation_error(
                ValueError,
                f"{name} must be contiguous, got strides {value.stride()}",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_stride",
                    str(value.stride()),
                    "contiguous strides",
                ),
            )


_TORCH_SCHEMA = "quant_mla_prolog(Tensor x, Tensor wqa, Tensor wqb, Tensor wkva, Tensor wkb, Tensor descale_x, Tensor descale_wqa, Tensor descale_wqb, Tensor descale_wkva, Tensor norm_weight_qa, Tensor norm_weight_kva, Tensor(a!) kv_cache, Tensor cache_index, int w_qr_quant_mode, int qkv_quant_mode, *, Tensor? quant_scale_kv=None, Tensor? rope_sin=None, Tensor? rope_cos=None, float norm_eps=1e-5, int cache_mode=0, float qr_scale=1., float kvr_scale=1., int rope_mode=1, bool return_qr=False) -> (Tensor, Tensor, Tensor, Tensor)"


def _validate_mx_descale_dtypes(descales, dtype):
    for name, scale in zip(
        ("descale_x", "descale_wqa", "descale_wqb", "descale_wkva"), descales
    ):
        if not isinstance(scale, _torch.Tensor) or scale.dtype != dtype:
            actual = (
                f"dtype {scale.dtype}"
                if isinstance(scale, _torch.Tensor)
                else _describe_received_value(scale)
            )
            raise _validation_error(
                TypeError,
                f"{name} must be a {dtype} Tensor, got {actual}",
                parameter=name,
                diagnostic=(
                    ("error_for_invalid_dtype", str(scale.dtype), str(dtype))
                    if isinstance(scale, _torch.Tensor)
                    else None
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
    if w_qr_quant_mode == WQrQuantMode.A8W8_MXFP8.value:
        _validate_mx_descale_dtypes(
            (descale_x, descale_wqa, descale_wqb, descale_wkva),
            _torch.uint8 if _graph_byte_scales else _E8,
        )
    if type(return_qr) is not bool:
        raise _validation_error(
            ValueError,
            "Pass True to return QR or False to omit it. "
            f"return_qr must be bool, got {_describe_received_value(return_qr)}",
            parameter="return_qr",
        )
    _validate_scalars(norm_eps, qr_scale, kvr_scale)
    _require_rank("x", x, 2, "(T, dim)")
    _require_rank("wkb", wkb, 3, "(N, Dn, 512)")
    _require_rank("norm_weight_qa", norm_weight_qa, 1, "(q_lora,)")
    T = x.shape[0]
    N = wkb.shape[0]
    Dr = 0 if wkb.shape[1] == 256 else 64
    q_lora = norm_weight_qa.shape[0]
    if Dr == 0 and rope_mode != RopeMode.NO_ROPE.value:
        raise _validation_error(
            ValueError,
            f"Dr=0 requires rope_mode={_mode_label(RopeMode.NO_ROPE)}, got {_mode_label(RopeMode(rope_mode))}",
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


def _reject_functionalization(*args, **kwargs):
    raise _validation_error(
        RuntimeError,
        "This graph backend cannot run quant_mla_prolog with in-place KV Cache updates. "
        "Use eager execution or a graph backend that preserves the in-place update",
        parameter="graph backend",
    )


def _graph_fake(*args, **attrs):
    (q, descale_q, qr, descale_qr) = _fake(*args, _graph_byte_scales=True, **attrs)
    weight_mode = args[13] if len(args) > 13 else attrs["w_qr_quant_mode"]
    if weight_mode == WQrQuantMode.A8W8_MXFP8.value:
        descale_qr = descale_qr.view(_torch.uint8)
    return (q, descale_q, qr, descale_qr)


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
    output scaling. ``precheck`` validates scale contents before graph capture.

    Returns ``(q, descale_q, qr, descale_qr)``; the QR slots are empty when
    ``return_qr`` is false. Cache is updated in place and is not returned.
    """
    if type(return_qr) is not bool:
        raise _validation_error(
            TypeError,
            "Pass True to return QR or False to omit it. "
            f"return_qr must be bool, got {_describe_received_value(return_qr)}",
            parameter="return_qr",
        )
    _validate_scalars(norm_eps, qr_scale, kvr_scale)
    w_qr_quant_mode = _mode_value("w_qr_quant_mode", w_qr_quant_mode, WQrQuantMode)
    qkv_quant_mode = _mode_value("qkv_quant_mode", qkv_quant_mode, QkvQuantMode)
    cache_mode = _mode_value("cache_mode", cache_mode, CacheMode)
    rope_mode = _mode_value("rope_mode", rope_mode, RopeMode)
    _validate_modes(w_qr_quant_mode, qkv_quant_mode, cache_mode, rope_mode)
    graph_execution = _torch.compiler.is_compiling() or (
        isinstance(x, _torch.Tensor)
        and x.device.type in ("npu", "privateuseone")
        and (x.shape[0] != 0)
        and _torch.npu.is_current_stream_capturing()
    )
    if graph_execution and w_qr_quant_mode == WQrQuantMode.A8W8_MXFP8.value:
        descales = (descale_x, descale_wqa, descale_wqb, descale_wkva)
        _validate_mx_descale_dtypes(descales, _E8)
        descale_x, descale_wqa, descale_wqb, descale_wkva = (
            scale.view(_torch.uint8) for scale in descales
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
impl(get_as_library(), "quant_mla_prolog", "Meta")(_fake)
impl(get_as_library(), "_quant_mla_prolog_graph", "Meta")(_graph_fake)


@impl(get_as_library(), "quant_mla_prolog", "PrivateUse1")
def _dispatch_eager(*values, **attributes):
    from .op_dsl import quant_mla_prolog as implementation

    return implementation.call_torch_with_dfx(
        implementation.execute_async, *values, **attributes
    )


@impl(get_as_library(), "_quant_mla_prolog_graph", "PrivateUse1")
def _dispatch_graph(*values, **attributes):
    from .op_dsl import quant_mla_prolog as implementation

    return implementation.call_torch_with_dfx(
        implementation.execute_graph, *values, **attributes
    )


def quant_mla_prolog_precheck(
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
) -> None:
    from .op_dsl import quant_mla_prolog as implementation

    w_qr_quant_mode = _mode_value("w_qr_quant_mode", w_qr_quant_mode, WQrQuantMode)
    qkv_quant_mode = _mode_value("qkv_quant_mode", qkv_quant_mode, QkvQuantMode)
    cache_mode = _mode_value("cache_mode", cache_mode, CacheMode)
    rope_mode = _mode_value("rope_mode", rope_mode, RopeMode)
    _validate_modes(w_qr_quant_mode, qkv_quant_mode, cache_mode, rope_mode)
    return implementation.call_torch_with_dfx(
        implementation.quant_mla_prolog_precheck,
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
        quant_scale_kv=quant_scale_kv,
        rope_sin=rope_sin,
        rope_cos=rope_cos,
        norm_eps=norm_eps,
        w_qr_quant_mode=implementation.WQrQuantMode(w_qr_quant_mode),
        qkv_quant_mode=implementation.QkvQuantMode(qkv_quant_mode),
        cache_mode=implementation.CacheMode(cache_mode),
        qr_scale=qr_scale,
        kvr_scale=kvr_scale,
        rope_mode=implementation.RopeMode(rope_mode),
        return_qr=return_qr,
    )


impl(get_as_library(), "quant_mla_prolog", "Functionalize")(_reject_functionalization)
# The package root exposes the dispatcher handle, while .ops exports the wrapper.
for _entry in (quant_mla_prolog, _torch.ops.cann_ops_transformer.quant_mla_prolog):
    _entry.QkvQuantMode = QkvQuantMode
    _entry.CacheMode = CacheMode
    _entry.RopeMode = RopeMode
    _entry.WQrQuantMode = WQrQuantMode
    _entry.precheck = quant_mla_prolog_precheck
