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

"""MLA v4 的 TTK 参数校验和张量转换辅助函数。"""

import importlib.util
import math
import os
import sys
from importlib import import_module

import torch


def _transport():
    name = "mla_prolog_v4_ttk_assets_impl_transport"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(__file__), "impl", "transport.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _load_under_test(x=None):
    """复用 Torch 分派使用的实现模块及其枚举类型。"""
    from cann_ops_transformer.ops import mla_prolog_v2

    frontend = import_module(mla_prolog_v2.__module__)
    return frontend._dsl_module(x)


# 模式属性映射为整数值，CSV 可使用整数或受支持的枚举成员名称。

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
_ASSET_KWARGS = frozenset({"cache_index_rule"})


def _validate_unknown_attributes(kwargs, allowed=_ASSET_KWARGS):
    """拒绝没有消费者的属性名，避免拼写错误静默使用默认值。"""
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


def _validate_weight_format(weight_format):
    """严格解析 weight_format，只接受 ND/NZ。"""
    key = str(weight_format).strip().upper()
    if key in ("NZ", "FRACTAL_NZ", "29"):
        return True
    if key in ("ND", "0", "2"):
        return False
    raise ValueError(
        f"unsupported weight_format: {weight_format!r} (expected 'ND' or 'NZ')"
    )


_MODE_NAMES = {
    "qkv_quant_mode": {
        "A16C16": 0,
        "NO_QUANT": 0,
        "A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE": 1,
        "KV_FP8_PER_TOKEN_GROUP": 1,
        "A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR": 2,
        "Q_KV_FP8": 2,
        "A8C8_QKV_HIFLOAT8_PER_TENSOR": 3,
        "Q_KV_HIF8": 3,
    },
    # TTK's Python signature parser supplies cache_mode as a string, even
    # when a CSV originally stored the numeric enum.
    "cache_mode": {"PA_BSND": 0, "PA_NZ": 1, "0": 0, "1": 1},
    "rope_mode": {
        "NO_ROPE": 0,
        "NONE": 0,
        "ROPE_INTERLEAVE_HALF": 1,
        "INTERLEAVE_HALF": 1,
        "ROPE_HALF": 2,
        "HALF": 2,
    },
}


def validate_cache_index(index, cache):
    """Validate the caller's contract before dispatch, including manual replay."""
    slots = index.detach().cpu()
    valid = slots[slots >= 0]
    if (
        valid >= cache.shape[0] * cache.shape[1]
    ).any() or valid.unique().numel() != valid.numel():
        raise ValueError("nonnegative cache indices must be unique and within capacity")


def validate_cache_scale(scale, mode):
    """Check the value outside device timing and graph capture, also for manual replay."""
    if mode not in (2, 3):
        if scale is not None:
            raise ValueError("quant_scale_kv must be None in modes 0 and 1")
        return
    if scale is None:
        raise ValueError("quant_scale_kv is required in modes 2 and 3")
    value = _transport().to_torch(scale)
    if value.shape != (1,) or value.dtype != torch.float32:
        raise ValueError("quant_scale_kv must be FP32 with shape (1,)")
    scalar = value.item()
    if not math.isfinite(scalar):
        raise ValueError(f"quant_scale_kv must be finite in FP32, got {scalar}")


def _finite_scalar(name, value, positive=False):
    """校验实数标量，拒绝 bool、非标量、非有限值和 FP32 溢出。"""
    if not (isinstance(value, (int, float)) and not isinstance(value, bool)):
        raise ValueError(f"{name} must be a real scalar")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    scalar = torch.tensor(value, dtype=torch.float32).item()
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite in FP32")
    if positive and not scalar > 0.0:
        raise ValueError(f"{name} must be positive in FP32")
    return scalar


def _mode_int(name, value, sample=None):
    """解析 CSV 整数或模式名称，不截断数值，也不接受其他类型的枚举。

    枚举遵循公开接口契约；CSV 名称是显式传输形式，不作为任意数字字符串处理。
    """
    from enum import Enum

    if type(value) is int:
        return value
    if isinstance(value, Enum):
        enum_names = {
            "qkv_quant_mode": "QkvQuantMode",
            "cache_mode": "CacheMode",
            "rope_mode": "RopeMode",
        }
        enum_name = enum_names[name]
        if sample is not None and type(value) is getattr(sample, enum_name):
            return value.value
        from cann_ops_transformer.ops import mla_prolog_v2

        if type(value) is getattr(mla_prolog_v2, enum_name):
            return value.value
        if sample is None:
            # CPU Golden may receive an implementation enum without a current NPU.
            frontend = import_module(mla_prolog_v2.__module__)
            prefix = importlib.util.resolve_name(
                frontend._DSL_PREFIX, frontend.__package__
            )
            for arch in ("arch35", "arch92"):
                module = sys.modules.get(f"{prefix}.{arch}.mla_prolog_v4")
                if type(value) is getattr(module, enum_name, None):
                    return value.value
        raise TypeError(f"{name} must use the operator's {enum_name} enum")
    if type(value) is str:
        key = value.strip().upper()
        if key in _MODE_NAMES.get(name, {}):
            return _MODE_NAMES[name][key]
    raise TypeError(
        f"{name} must be a plain integer, a named CSV mode, or its public enum"
    )


def _validate_attributes(
    norm_eps, qr_scale, kvr_scale, qkv_quant_mode, cache_mode, rope_mode, return_qr
):
    """执行公开属性契约检查。

    返回规范化的 (norm_eps, qr_scale, kvr_scale, qkv, cache, rope)。
    """
    norm_eps = _finite_scalar("norm_eps", norm_eps, positive=True)
    qr_scale = _finite_scalar("qr_scale", qr_scale)
    kvr_scale = _finite_scalar("kvr_scale", kvr_scale)
    qkv = _mode_int("qkv_quant_mode", qkv_quant_mode)
    if qkv not in (0, 1, 2, 3):
        raise ValueError("qkv_quant_mode must be 0/1/2/3")
    rope = _mode_int("rope_mode", rope_mode)
    if rope not in (0, 1, 2):
        raise ValueError("rope_mode must be 0/1/2")
    cache = _mode_int("cache_mode", cache_mode)
    if cache not in (0, 1):
        raise ValueError("cache_mode must be 0(PA_BSND) or 1(PA_NZ)")
    if type(return_qr) is not bool:
        raise ValueError("return_qr must be bool")
    if qkv == 1 and cache == 1:
        raise ValueError("mode 1 supports PA_BSND only")
    return norm_eps, qr_scale, kvr_scale, qkv, cache, rope
