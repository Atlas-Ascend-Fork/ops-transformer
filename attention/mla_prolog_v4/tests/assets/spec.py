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

"""注册 MLA v4 的 TTK 插件及 CPU、设备和图执行钩子。

实现模块按需从 impl 目录加载，并将 assets 目录加入模块搜索路径。
"""

import importlib.util
import sys
from pathlib import Path

__spec__ = {
    "torch.ops.cann_ops_transformer.mla_prolog_v2": "MlaPrologV2TargetSpec",
}

_ASSETS_DIR = str(Path(__file__).resolve().parent)
if _ASSETS_DIR not in sys.path:
    sys.path.insert(0, _ASSETS_DIR)

_ASSET_IMPL_DIR = Path(__file__).with_name("impl")
_PACKAGE = "_mla_prolog_v4_ttk_impl"


def _load_impl_module(stem):
    """延迟加载实现模块，避免导入时依赖设备环境。"""
    if _PACKAGE not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            _PACKAGE,
            _ASSET_IMPL_DIR / "__init__.py",
            submodule_search_locations=[str(_ASSET_IMPL_DIR)],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[_PACKAGE] = module
        spec.loader.exec_module(module)
    return importlib.import_module(f"{_PACKAGE}.{stem}")


class _GraphHook:
    def __init__(self, name):
        self.name = name

    def __get__(self, instance, owner):
        return getattr(_load_impl_module("graph"), self.name)


def _call_torch_hook(hook, args, kwargs):
    # The Torch schema places qkv_quant_mode after the nine required tensors.
    if len(args) == 10 and "qkv_quant_mode" not in kwargs:
        *tensors, qkv_quant_mode = args
        return hook(*tensors, qkv_quant_mode=qkv_quant_mode, **kwargs)
    return hook(*args, **kwargs)


def _xpu(*args, **kwargs):
    return _call_torch_hook(
        _load_impl_module("xpu_reference").xpu_reference, args, kwargs
    )


def _quantized(args, kwargs):
    mode = (
        args[9]
        if len(args) == 10 and "qkv_quant_mode" not in kwargs
        else kwargs["qkv_quant_mode"]
    )
    return mode in (1, 2, 3)


def _xpu_views(*args, **kwargs):
    return _xpu(
        *args, numeric_views=_quantized(args, kwargs), _a5_reference=False, **kwargs
    )


def _a5_xpu_views(*args, **kwargs):
    return _xpu(
        *args, numeric_views=_quantized(args, kwargs), _a5_reference=True, **kwargs
    )


class MlaPrologV2RawSpec:
    """Four physical outputs for ABI regression and profiling."""

    tolerance = {
        "bfloat16": {"standard": "cross_check", "level": "L2"},
        "float32": {"standard": "cross_check", "level": "L2"},
        # Encoded regression only. A mixed cache includes BF16 and FP32 bytes.
        "float8_e4m3fn": {"standard": "binary_equal"},
    }
    third_party = {"torch": _xpu}

    @staticmethod
    def golden(*args, **kwargs):
        return _call_torch_hook(
            _load_impl_module("golden").mla_prolog_v4_golden, args, kwargs
        )

    @staticmethod
    def customize_inputs(*args, **kwargs):
        _call_torch_hook(_load_impl_module("inputs").customize_inputs, args, kwargs)

    @staticmethod
    def npu_preprocess(*args, testcase_name=None, tensor_dtypes=None, **kwargs):
        from ttk.core_modules.framework_api.torch.api_loader import ensure_registered

        from mla_prolog_v4_ttk_ops import (
            _transport,
            validate_cache_index,
            validate_cache_scale,
        )

        ensure_registered("torch.ops.cann_ops_transformer.mla_prolog_v2")
        mode = args[9] if len(args) == 10 else kwargs["qkv_quant_mode"]
        validate_cache_scale(kwargs.get("quant_scale_kv"), mode)
        validate_cache_index(args[8], args[7])
        declared = tensor_dtypes or ()
        cache_dtype = declared[7] if len(declared) > 7 else None
        _transport().prepare_device_cache(args[7], testcase_name, cache_dtype)

    torch_graph = _GraphHook("MlaPrologV4AclGraph")


class MlaPrologV2TorchSpec(MlaPrologV2RawSpec):
    """Run the public Torch operator and project its actual outputs for L2."""

    third_party = {"torch": _xpu_views}
    torch_graph = _GraphHook("MlaPrologV4NumericalGraph")
    # TTK selects requant from Q's hifloat8 dtype. Spec.tolerance rejects that token.
    tolerance = {
        **MlaPrologV2RawSpec.tolerance,
        "bool": {"standard": "binary_equal"},
    }

    @staticmethod
    def golden(*args, **kwargs):
        return MlaPrologV2RawSpec.golden(
            *args, numeric_views=_quantized(args, kwargs), **kwargs
        )

    @staticmethod
    def npu_preprocess(*args, **kwargs):
        MlaPrologV2RawSpec.npu_preprocess(*args, **kwargs)
        _load_impl_module("eager_compat").enable(MlaPrologV2TorchSpec)

    @staticmethod
    def eager_outputs(result, args, kwargs, original_args, original_kwargs):
        return _load_impl_module("l2_views").eager_outputs(
            result, args, kwargs, original_args[7]
        )


class MlaPrologV2A5TorchSpec(MlaPrologV2TorchSpec):
    """The device hooks, Golden and tolerances are shared with arch92."""

    third_party = {"torch": _a5_xpu_views}


def _target_spec():
    # TTK detects the DUT before loading the plugin. It sends the concrete
    # class name to the XPU, but does not forward short_soc_version in attrs.
    switches = sys.modules.get("ttk.switches")
    soc = (
        getattr(switches.get_global_storage(), "short_soc_version", None)
        if switches
        else None
    )
    family = str(soc).strip().lower().split("_", 1)[0]
    if family in (
        "ascend950",
        "ascend950pr",
        "ascend950dt",
        "dav-3510",
        "arch35",
        "3510",
        "a5",
    ):
        return MlaPrologV2A5TorchSpec
    return MlaPrologV2TorchSpec


MlaPrologV2TargetSpec = _target_spec()
