# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import reprlib
from enum import IntEnum
from importlib import import_module
from pathlib import Path
from typing import Optional, Tuple, Union

import torch
from torch.library import impl

from cann_ops_transformer.op_builder import get_as_library


class CacheMode(IntEnum):
    PA_BSND = 0
    PA_NZ = 1


class QkvQuantMode(IntEnum):
    A16C16 = 0
    A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE = 1
    A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR = 2
    A8C8_QKV_HIFLOAT8_PER_TENSOR = 3


class RopeMode(IntEnum):
    NO_ROPE = 0
    ROPE_INTERLEAVE_HALF = 1
    ROPE_HALF = 2


def _mode_label(mode):
    return f"{mode.name} ({mode.value})"


def _mode_options(enum_type):
    return ", ".join(_mode_label(mode) for mode in enum_type)


_QKV_QUANT_MODE_VALUES = tuple((_m.value for _m in QkvQuantMode))
_CACHE_MODE_VALUES = tuple((_m.value for _m in CacheMode))
_ROPE_MODE_VALUES = tuple((_m.value for _m in RopeMode))


@torch.compiler.assume_constant_result
def _diagnostic_repr(value):
    return reprlib.repr(value)


def _describe_received_value(value):
    if value is None:
        return "None"
    kind = type(value)
    if isinstance(value, torch.Tensor):
        return f"type {kind.__name__}, shape={tuple(value.shape)}, dtype={value.dtype}"
    if isinstance(value, IntEnum):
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
        report("mla_prolog_v4", _dfx_text(parameter), *fields, tag="mla_prolog_v4")
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        # Preserve the original exception if the framework logger is unavailable.
        pass


def _make_validation_exception(code, message):
    # Keep the Torch module importable on Python 3.9 without loading the DSL.
    try:
        from cannbotdsl import CANNBotError
    except ImportError:
        return RuntimeError(_dfx_text(message))
    return CANNBotError(code, _dfx_text(message), discover_source=False)


@torch.compiler.assume_constant_result
def _raise_compiling_validation_error(code, message, parameter, diagnostic):
    # Dynamo runs this error path outside the trace, where the DFX logger can read its context.
    _report_validation(parameter, diagnostic)
    raise _make_validation_exception(code, message)


def _validation_error(code, *, parameter, diagnostic):
    template, actual, guidance = diagnostic
    if not template.endswith("_with_reason"):
        guidance = f"Expected {guidance}"
    message = f"{parameter} received {actual}. {guidance}"
    if torch.compiler.is_compiling():
        _raise_compiling_validation_error(code, message, parameter, diagnostic)
    _report_validation(parameter, diagnostic)
    return _make_validation_exception(code, message)


def _require_rank(name, value, rank, shape_description):
    if not isinstance(value, torch.Tensor):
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
    actual = _describe_received_value(value)
    expected = _mode_options(enum_type)
    raise _validation_error(
        "INVALID_TYPE",
        parameter=name,
        diagnostic=("error_with_invalid_attr", actual, expected),
    )


def _cache_mode_value(value):
    if isinstance(value, str):
        try:
            return CacheMode[value.strip().upper()].value
        except KeyError as error:
            expected = _mode_options(CacheMode)
            raise _validation_error(
                "INVALID_ARGUMENT",
                parameter="cache_mode",
                diagnostic=(
                    "error_with_invalid_attr",
                    _describe_received_value(value),
                    expected,
                ),
            ) from error
    return _mode_value("cache_mode", value, CacheMode)


def _validate_scalar_types(norm_eps, qr_scale, kvr_scale):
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


# Preserve bool through Torch dispatch for the shared input validators.
_TORCH_SCHEMA = "mla_prolog_v2(Tensor x, Tensor wqa, Tensor wqb, Tensor wkva, Tensor wkb, Tensor norm_weight_qa, Tensor norm_weight_kva, Tensor(a!) kv_cache, Tensor cache_index, Scalar qkv_quant_mode, *, Tensor? quant_scale_kv=None, Tensor? rope_sin=None, Tensor? rope_cos=None, Scalar norm_eps=1e-5, Scalar cache_mode=0, Scalar qr_scale=1.0, Scalar kvr_scale=1.0, Scalar rope_mode=1, bool return_qr=False) -> (Tensor, Tensor, Tensor)"


def _validate_schema_modes(qkv_quant_mode, cache_mode, rope_mode):
    for name, value, enum_type, allowed in (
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


def mla_prolog_v2_fake(
    x: torch.Tensor,
    wqa: torch.Tensor,
    wqb: torch.Tensor,
    wkva: torch.Tensor,
    wkb: torch.Tensor,
    norm_weight_qa: torch.Tensor,
    norm_weight_kva: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_index: torch.Tensor,
    qkv_quant_mode: int,
    *,
    quant_scale_kv: Optional[torch.Tensor] = None,
    rope_sin: Optional[torch.Tensor] = None,
    rope_cos: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-05,
    cache_mode: int = 0,
    qr_scale: float = 1.0,
    kvr_scale: float = 1.0,
    rope_mode: int = 1,
    return_qr: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Describe fixed output slots without reading device data or launching DSL."""
    _validate_schema_modes(qkv_quant_mode, cache_mode, rope_mode)
    _validate_scalar_types(norm_eps, qr_scale, kvr_scale)
    _require_rank("x", x, 2, "(T, dim)")
    _require_rank("wkb", wkb, 3, "(N, Dn, 512)")
    if return_qr:
        _require_rank("norm_weight_qa", norm_weight_qa, 1, "(q_lora,)")
    # T and Dn can be symbolic during graph tracing.
    t, heads, dr = x.shape[0], wkb.shape[0], torch.sym_ite(wkb.shape[1] == 256, 0, 64)
    q_dtype = (
        torch.bfloat16
        if qkv_quant_mode < 2
        else torch.float8_e4m3fn
        if qkv_quant_mode == 2
        else torch.uint8
    )
    scale_shape = (
        (0,)
        if qkv_quant_mode < 2
        else (t, heads, 1)
        if qkv_quant_mode == 2
        else (torch.sym_min(t, 1),)
    )
    return (
        x.new_empty((t, heads, 512 + dr), dtype=q_dtype),
        x.new_empty(scale_shape, dtype=torch.float32),
        x.new_empty(
            (t, norm_weight_qa.shape[0]) if return_qr else (0,), dtype=torch.bfloat16
        ),
    )


def _is_graph_capturing(device):
    npu = torch.npu
    if device.index is None or device.index == npu.current_device():
        return npu.is_current_stream_capturing()
    with npu.device(device):
        return npu.is_current_stream_capturing()


def mla_prolog_v2(
    x: torch.Tensor,
    wqa: torch.Tensor,
    wqb: torch.Tensor,
    wkva: torch.Tensor,
    wkb: torch.Tensor,
    norm_weight_qa: torch.Tensor,
    norm_weight_kva: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_index: torch.Tensor,
    qkv_quant_mode: Union[int, QkvQuantMode],
    *,
    quant_scale_kv: Optional[torch.Tensor] = None,
    rope_sin: Optional[torch.Tensor] = None,
    rope_cos: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-05,
    cache_mode: Union[int, CacheMode, str] = CacheMode.PA_BSND,
    qr_scale: float = 1.0,
    kvr_scale: float = 1.0,
    rope_mode: Union[int, RopeMode] = RopeMode.ROPE_INTERLEAVE_HALF,
    return_qr: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project BF16 MLA inputs, apply RMSNorm/RoPE and update ``kv_cache``.

    ``x`` has shape ``(T, dim)``; weights use the selected ND/NZ layout.
    ``norm_weight_qa`` and ``norm_weight_kva`` are FP32
    RMSNorm weights; ``cache_index`` selects the slots updated in ``kv_cache``.
    Optional quantization scale and RoPE tensors are keyword arguments.
    Mode attributes accept integer values or the corresponding enums.
    ``cache_mode`` also accepts the layout names PA_BSND and PA_NZ.
    ``norm_eps``, ``qr_scale`` and ``kvr_scale`` control normalization and output scaling.
    Callers guarantee that quant_scale_kv contains a finite value.

    Returns ``(q, descale_q, qr)``. ``return_qr`` controls whether ``qr`` is empty.
    Cache is updated in place and is not included in the return values.
    """
    qkv_quant_mode = _mode_value("qkv_quant_mode", qkv_quant_mode, QkvQuantMode)
    cache_mode = _cache_mode_value(cache_mode)
    rope_mode = _mode_value("rope_mode", rope_mode, RopeMode)
    _validate_schema_modes(qkv_quant_mode, cache_mode, rope_mode)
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
    _validate_scalar_types(norm_eps, qr_scale, kvr_scale)
    dispatch = (
        torch.ops.cann_ops_transformer._mla_prolog_v2_graph.default
        if torch.compiler.is_compiling()
        or (
            isinstance(x, torch.Tensor)
            and x.device.type in ("npu", "privateuseone")
            and _is_graph_capturing(x.device)
        )
        else torch.ops.cann_ops_transformer.mla_prolog_v2.default
    )
    return dispatch(
        x,
        wqa,
        wqb,
        wkva,
        wkb,
        norm_weight_qa,
        norm_weight_kva,
        kv_cache,
        cache_index,
        quant_scale_kv=quant_scale_kv,
        rope_sin=rope_sin,
        rope_cos=rope_cos,
        norm_eps=norm_eps,
        qkv_quant_mode=qkv_quant_mode,
        cache_mode=cache_mode,
        qr_scale=qr_scale,
        kvr_scale=kvr_scale,
        rope_mode=rope_mode,
        return_qr=return_qr,
    )


get_as_library().define(_TORCH_SCHEMA)
get_as_library().define(
    _TORCH_SCHEMA.replace("mla_prolog_v2(", "mla_prolog_v2.cache_layout(", 1).replace(
        "Scalar cache_mode=0", "str cache_mode", 1
    )
)
get_as_library().define(
    _TORCH_SCHEMA.replace("mla_prolog_v2(", "_mla_prolog_v2_graph(", 1)
)
impl(get_as_library(), "mla_prolog_v2", "Meta")(mla_prolog_v2_fake)
impl(get_as_library(), "_mla_prolog_v2_graph", "Meta")(mla_prolog_v2_fake)


_DSL_PREFIX = ".op_dsl" if Path(__file__).with_name("op_dsl").is_dir() else "..op_dsl"


def _architecture(x=None):
    """Select the architecture of the input NPU or the current NPU."""
    device = getattr(x, "device", None)
    if device is None or device.type not in ("npu", "privateuseone"):
        device = torch.npu.current_device()
    name = torch.npu.get_device_properties(device).name.upper()
    if name.startswith("ASCEND950"):
        return "arch35"
    if name.startswith("ASCEND960"):
        return "arch92"
    raise ValueError(f"mla_prolog_v4 DSL does not support device {name}")


def _dsl_module(x=None):
    return import_module(f"{_DSL_PREFIX}.{_architecture(x)}.mla_prolog_v4", __package__)


@impl(get_as_library(), "mla_prolog_v2", "PrivateUse1")
def _dispatch_eager(x, *values, **attributes):
    implementation = _dsl_module(x)
    return implementation.call_torch_with_dfx(
        implementation.mla_prolog_v2_npu, x, *values, **attributes
    )


@impl(get_as_library(), "mla_prolog_v2.cache_layout", "Meta")
def _cache_layout_fake(*values, cache_mode, **attributes):
    return mla_prolog_v2_fake(
        *values, cache_mode=_cache_mode_value(cache_mode), **attributes
    )


@impl(get_as_library(), "mla_prolog_v2.cache_layout", "PrivateUse1")
def _dispatch_cache_layout(*values, cache_mode, **attributes):
    return _dispatch_eager(
        *values, cache_mode=_cache_mode_value(cache_mode), **attributes
    )


@impl(get_as_library(), "_mla_prolog_v2_graph", "PrivateUse1")
def _dispatch_graph(x, *values, **attributes):
    implementation = _dsl_module(x)
    return implementation.call_torch_with_dfx(
        implementation.mla_prolog_v2_graph_npu, x, *values, **attributes
    )


# The package root exposes the dispatcher handle, while .ops exports the wrapper.
for _entry in (mla_prolog_v2, torch.ops.cann_ops_transformer.mla_prolog_v2):
    _entry.QkvQuantMode = QkvQuantMode
    _entry.CacheMode = CacheMode
    _entry.RopeMode = RopeMode
