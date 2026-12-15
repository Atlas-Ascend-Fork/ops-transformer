#!/usr/bin/python
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Quant MLA 的 TTK 入口适配，保留 CSV 槽位顺序和属性，在接口边界转换公开枚举。"""

import importlib.util
import math
import os
import struct
import sys
from importlib import import_module

import numpy as np
import torch


def _transport():
    name = "quant_mla_prolog_ttk_assets_impl_transport"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(__file__), "impl", "transport.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _resolve_sample_file():
    return _load_under_test().__file__


# 模式属性名称映射为成员名称，接受 CSV 的枚举名或原始整数。

_MODE_NAMES = {
    "w_qr_quant_mode": {
        "MXFP8": 1,
        "A8W8_MXFP8": 1,
        "HIF8": 2,
        "A8W8_HIFLOAT8_PER_TENSOR": 2,
        "HIFLOAT4": 3,
        "A4W4_HIFLOAT4": 3,
    },
    "qkv_quant_mode": {
        "NO_QUANT": 0,
        "A16C16": 0,
        "KV_FP8_PER_TOKEN_GROUP": 1,
        "A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE": 1,
        "Q_KV_FP8": 2,
        "A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR": 2,
        "Q_KV_HIF8": 3,
        "A8C8_QKV_HIFLOAT8_PER_TENSOR": 3,
    },
    "cache_mode": {"PA_BSND": 0, "PA_NZ": 1},
    "rope_mode": {
        "NONE": 0,
        "NO_ROPE": 0,
        "INTERLEAVE_HALF": 1,
        "ROPE_INTERLEAVE_HALF": 1,
        "HALF": 2,
        "ROPE_HALF": 2,
    },
}

# 按模式名称获取公开枚举，调用入口前将原始整数映射为对应枚举成员。

_ENUM_ATTRS = {
    "w_qr_quant_mode": "WQrQuantMode",
    "qkv_quant_mode": "QkvQuantMode",
    "cache_mode": "CacheMode",
    "rope_mode": "RopeMode",
}


def _load_under_test(x=None):
    """复用公开 Torch 算子的架构选择和模块实例。"""
    from cann_ops_transformer.ops import quant_mla_prolog

    return import_module(quant_mla_prolog.__module__)._dsl_module(x)


# 公开接口支持的 (qkv_quant_mode,w_qr_quant_mode) 组合。
_VALID_MODE_PAIRS = {(0, 1), (0, 2), (1, 1), (2, 1), (3, 2), (0, 3), (2, 3)}


def _mode_int(name, value):
    """解析 CSV 整数或模式名称，不截断数值，也不接受其他类型的枚举。

    枚举遵循公开接口契约；CSV 名称是显式传输形式，不作为任意数字字符串处理。
    """
    from enum import Enum

    if type(value) is int:
        return value
    if isinstance(value, Enum):
        from cann_ops_transformer.ops import quant_mla_prolog

        enum_names = {
            "qkv_quant_mode": "QkvQuantMode",
            "cache_mode": "CacheMode",
            "rope_mode": "RopeMode",
            "w_qr_quant_mode": "WQrQuantMode",
        }
        expected = getattr(quant_mla_prolog, enum_names[name])
        if type(value) is not expected:
            raise TypeError(f"{name} must use the operator's {expected.__name__} enum")
        return value.value
    if type(value) is str:
        key = value.strip().upper()
        if key in _MODE_NAMES.get(name, {}):
            return _MODE_NAMES[name][key]
    raise TypeError(
        f"{name} must be a plain integer, a named CSV mode, or its public enum"
    )


def validate_cache_index(index, cache, tokens):
    """Reject a broadcastable but invalid mask before computing written Cache rows."""
    slots = _ensure_torch(index)
    if slots is None or slots.dtype != torch.int64 or slots.shape != (tokens,):
        raise ValueError(f"cache_index must be int64 with shape ({tokens},)")
    slots = slots.detach().cpu()
    valid = slots[slots >= 0]
    if (
        valid >= cache.shape[0] * cache.shape[1]
    ).any() or valid.unique().numel() != valid.numel():
        raise ValueError("nonnegative cache indices must be unique and within capacity")


def validate_cache_scale(scale, mode, *, promoted=False):
    """Check the value outside device timing and graph capture, also for manual replay."""
    if mode not in (2, 3):
        if scale is not None:
            raise ValueError("quant_scale_kv must be None in modes 0 and 1")
        return
    if scale is None:
        raise ValueError("quant_scale_kv is required in modes 2 and 3")
    value = _ensure_torch(scale)
    allowed = (torch.float32, torch.float64) if promoted else (torch.float32,)
    if value.shape != (1,) or value.dtype not in allowed:
        raise ValueError(
            "quant_scale_kv must be FP32 with shape (1,) before Golden promotion"
        )
    # TTK may promote FP32 inputs on the Golden leg. Check after the public FP32 conversion.
    scalar = value.detach().float().item()
    if not math.isfinite(scalar):
        raise ValueError(
            f"quant_scale_kv must be finite in FP32, got {scalar!r} in qkv_quant_mode={mode}"
        )


def _validate_scalars(norm_eps, qr_scale, kvr_scale):
    """校验标量契约，拒绝 bool，并保证转换为 FP32 后仍为有限值。"""
    if type(norm_eps) not in (float, int):
        raise TypeError("norm_eps must be a Python float or int, not bool or Tensor")
    try:
        fp32_eps = struct.unpack("f", struct.pack("f", norm_eps))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError(
            "norm_eps is not representable as positive finite FP32"
        ) from error
    if not (math.isfinite(fp32_eps) and fp32_eps > 0):
        raise ValueError("norm_eps must be finite and strictly positive")
    for name, value in (("qr_scale", qr_scale), ("kvr_scale", kvr_scale)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a Python float or int, not bool or Tensor")
        try:
            fp32_value = struct.unpack("f", struct.pack("f", float(value)))[0]
        except (OverflowError, struct.error) as error:
            raise ValueError(f"{name} must be finite in FP32") from error
        if not math.isfinite(fp32_value):
            raise ValueError(f"{name} must be finite in FP32")


def _validate_modes(qkv_quant_mode, w_qr_quant_mode, cache_mode, rope_mode, return_qr):
    """按公开算子的模式契约校验输入，保留对应异常消息。"""
    qkv = _mode_int("qkv_quant_mode", qkv_quant_mode)
    w_qr = _mode_int("w_qr_quant_mode", w_qr_quant_mode)
    cache = _mode_int("cache_mode", cache_mode)
    rope = _mode_int("rope_mode", rope_mode)
    if (qkv, w_qr) not in _VALID_MODE_PAIRS:
        raise ValueError(f"unsupported (qkv_quant_mode,w_qr_quant_mode)=({qkv},{w_qr})")
    if cache not in (0, 1):
        raise ValueError("cache_mode must be 0(PA_BSND) or 1(PA_NZ)")
    if qkv == 1 and cache == 1:
        raise ValueError("qkv_quant_mode=1 does not support PA_NZ")
    if rope not in (0, 1, 2):
        raise ValueError("rope_mode must be 0, 1, or 2")
    if type(return_qr) is not bool:
        raise TypeError("return_qr must be bool")


def _as_e8m0(tensor):
    """Restore E8M0 dtype and MX scale packing from TTK's raw bytes."""
    if tensor is None or not torch.is_tensor(tensor):
        return tensor
    native = torch.float8_e8m0fnu
    if tensor.dtype not in (native, torch.uint8, torch.int8):
        return tensor
    if _device_format(tensor) == _NZ_FORMAT:
        import torch_npu

        expected = tensor.numel()
        if (
            torch_npu.get_storage_size(tensor) != expected
            or tensor.untyped_storage().nbytes() != expected
        ):
            # Ordinary byte NZ pads the pair axis. Unpack it before reinterpreting.
            logical = torch_npu.npu_format_cast(tensor.view(torch.uint8), 2)
            tensor = torch_npu.npu_format_cast(logical.view(native), _NZ_FORMAT)
            if (
                torch_npu.get_storage_size(tensor) != expected
                or tensor.untyped_storage().nbytes() != expected
            ):
                raise ValueError("MX scale packing differs from the E8M0 contract")
    return tensor if tensor.dtype == native else tensor.view(native)


def _pack_nz_descale(scale, byte_carrier=False):
    """构造 FRACTAL_NZ 的 MX 权重 descale。

    逻辑 ND 形状为 (O,K//64,2)，设备 format-29 的逻辑形状为 (K//64,O,2)，
    物理形状为 (O/16,K//64,16,2)。先 reshape/permute 打包，再构造逻辑视图并转换设备格式。
    byte_carrier 路径以 uint8 传递字节，同时指定 E8M0 input_dtype。
    """
    if scale is None or not torch.is_tensor(scale) or scale.dim() != 3:
        return scale
    width, groups, pair = scale.shape
    if width % 16:
        raise ValueError(f"NZ descale needs width%16==0, got {tuple(scale.shape)}")
    import torch_npu  # 延迟导入，使没有 torch_npu 的主机也能解析 CSV。

    raw = scale.view(torch.uint8) if scale.dtype != torch.uint8 else scale
    packed = raw.reshape(width // 16, 16, groups, pair).permute(0, 2, 1, 3).contiguous()
    logical = packed.permute(1, 0, 2, 3).contiguous().reshape(groups, width, pair)
    native = getattr(torch, "float8_e8m0fnu", None)
    if byte_carrier or native is None:
        return (
            torch_npu.npu_format_cast(logical.npu(), 29, input_dtype=native)
            if native is not None
            else logical.npu()
        )
    return torch_npu.npu_format_cast(logical.view(native).npu(), 29)


_TTK_INJECTED_KWARGS = frozenset(
    {
        "device",
        "backend",
        "golden_mode",
        "tensor_formats",
        "tensor_dtypes",
        "use_numpy",
        "short_soc_version",
        "testcase_name",
        "scalar_dtypes",
        "input_ranges",
        "batch_axis",
        "batch_slice_info",
        "batch_seed",
    }
)
_ASSET_KWARGS = frozenset(
    {
        "cache_index_rule",
        "hif8_input_style",
        "e8m0_input_style",
        "hif4_scale_input_style",
    }
)


def _validate_unknown_attributes(kwargs, allowed=_ASSET_KWARGS):
    """拒绝没有消费者的属性名，避免拼写错误静默使用默认值。

    TTK 会将未匹配的 CSV 属性和框架元数据传入 **kwargs，不能直接丢弃未知属性。
    """
    unknown = sorted(
        name
        for name in kwargs
        if name not in allowed
        and name not in _TTK_INJECTED_KWARGS
        and not name.startswith("batch_")
    )
    if unknown:
        raise TypeError(f"unexpected attribute(s): {', '.join(unknown)}")


def _resolve_weight_format(weights, tensor_formats=None, legacy=None):
    """CPU 端依据 CSV 格式声明，设备端依据张量实际格式。

    兼容属性只能核对格式声明，不能覆盖声明。
    """
    import ast

    def normalize(value):
        key = str(value).strip().upper()
        if key in ("ND", "0", "2"):
            return "ND"
        if key in ("NZ", "FRACTAL_NZ", "29"):
            return "NZ"
        raise ValueError(f"unsupported weight tensor format: {value!r}")

    declared = None
    if isinstance(tensor_formats, str):
        tensor_formats = ast.literal_eval(tensor_formats)
    if tensor_formats is not None:
        if len(tensor_formats) < 4:
            raise ValueError("incomplete tensor_formats for wqa/wqb/wkva")
        formats = [normalize(tensor_formats[i]) for i in (1, 2, 3)]
        if len(set(formats)) != 1:
            raise ValueError(
                "wqa/wqb/wkva tensor_formats must be uniformly ND or FRACTAL_NZ"
            )
        declared = formats[0]
    actual = []
    for weight in weights:
        if weight is not None and str(getattr(weight, "device", "")).startswith("npu"):
            import torch_npu

            actual.append(normalize(torch_npu.get_npu_format(weight)))
    if actual:
        if len(actual) != 3 or len(set(actual)) != 1:
            raise ValueError("wqa/wqb/wkva actual formats must be uniform")
        if declared is not None and declared != actual[0]:
            raise ValueError("actual weight formats differ from tensor_formats")
        declared = actual[0]
    if legacy is not None:
        previous = normalize(legacy)
        if declared is not None and previous != declared:
            raise ValueError("legacy weight_format conflicts with tensor_formats")
        if declared is None:
            declared = previous
    if declared is None:
        raise ValueError(
            "weight format requires tensor_formats or actual device tensors"
        )
    return declared


def _is_nz(weight_format):
    """严格解析 weight_format，只接受 ND/NZ。"""
    key = str(weight_format).strip().upper()
    if key in ("NZ", "FRACTAL_NZ", "29"):
        return True
    if key in ("ND", "0", "2"):
        return False
    raise ValueError(
        f"unsupported weight_format: {weight_format!r} (expected 'ND' or 'NZ')"
    )


_NZ_FORMAT = 29
_ND_FORMATS = (0, 2)


def _device_format(tensor):
    """返回设备张量的实际 NPU 格式；主机张量或缺少 torch_npu 时返回 None。"""
    if tensor is None or not torch.is_tensor(tensor):
        return None
    if tensor.device.type != "npu":
        return None
    try:
        import torch_npu  # 按需导入设备依赖。

        return int(torch_npu.get_npu_format(tensor))
    except Exception:  # noqa: BLE001  # 主机张量没有设备格式
        return None


def _validate_device_formats(weights, descales, descale_x, mode, weight_format):
    """只校验张量实际设备格式，不执行格式转换。

    MXFP8 的 NZ 权重要求 format-29 权重 descale，ND 权重要求 ND descale，descale_x 始终为 ND。
    HiF8 权重可为 ND/NZ，但 FP32 权重 descale 与 descale_x 均要求 ND。
    """
    actual = [_device_format(w) for w in weights]
    if any(fmt is None for fmt in actual):
        return  # 主机张量或缺少 torch_npu 时不查询设备格式。
    configured = _is_nz(weight_format)
    expects_nz = _NZ_FORMAT if configured else _ND_FORMATS
    ok = lambda fmt: fmt == _NZ_FORMAT if configured else fmt in _ND_FORMATS  # noqa: E731
    if not all(ok(fmt) for fmt in actual) or len(set(actual)) != 1:
        raise ValueError(
            "wqa/wqb/wkva actual formats must be uniformly "
            f"{'FRACTAL_NZ (29)' if configured else 'ND'} to match weight_format="
            f"{weight_format!r}, got {actual}"
        )
    if mode in (1, 3):
        for name, scale in zip(
            ("descale_wqa", "descale_wqb", "descale_wkva"), descales
        ):
            fmt = _device_format(scale)
            if fmt is None:
                continue
            if not ok(fmt):
                raise ValueError(
                    f"{name} must match weight format: "
                    f"{'FRACTAL_NZ (29)' if configured else 'ND'}, got format {fmt}"
                )
        x_fmt = _device_format(descale_x)
        if x_fmt is not None and x_fmt not in _ND_FORMATS:
            raise ValueError(f"descale_x must be ND, got format {x_fmt}")
    else:
        for name, scale in zip(
            ("descale_wqa", "descale_wqb", "descale_wkva"), descales
        ):
            fmt = _device_format(scale)
            if fmt is not None and fmt not in _ND_FORMATS:
                raise ValueError(f"{name} must stay ND for HiF8, got format {fmt}")
        x_fmt = _device_format(descale_x)
        if x_fmt is not None and x_fmt not in _ND_FORMATS:
            raise ValueError(f"descale_x must be ND, got format {x_fmt}")
    return expects_nz


def _ensure_torch(value):
    """将 NumPy 输入适配为 Torch 张量，语义 HiF8 保留原始字节。

    出现非 Torch 原生 dtype 时，TTK 的 NumPy 回退路径会将全部输入表示为 ndarray。
    HiF8 无对应 Torch dtype 时，通过 uint8 视图传递，遵循公开接口的 uint8/int8 载体契约。
    """
    if value is None:
        return value
    if torch.is_tensor(value):
        # 原生 HiF8 以 uint8/int8 单字节载体暴露给公开接口，不进行数值转换。

        return value.view(torch.uint8) if "hifloat" in str(value.dtype) else value
    arr = np.asarray(value)
    name = str(arr.dtype)
    if "hifloat8" in name or name in ("uint8", "int8") and arr.dtype.itemsize == 1:
        if name in ("uint8", "int8"):
            return torch.from_numpy(arr).view(torch.uint8)
        return torch.from_numpy(arr.view(np.uint8))
    if "bfloat16" in name:
        return torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16)
    if "float8_e4m3fn" in name:
        return torch.from_numpy(arr.view(np.uint8)).view(torch.float8_e4m3fn)
    if "float8_e5m2" in name:
        return torch.from_numpy(arr.view(np.uint8)).view(torch.float8_e5m2)
    if "e8m0" in name:
        native = getattr(torch, "float8_e8m0fnu", None)
        raw = torch.from_numpy(arr.view(np.uint8))
        return raw.view(native) if native is not None else raw
    return torch.from_numpy(arr)
