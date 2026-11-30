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
import math
import sys
from pathlib import Path

__spec__ = {
    "torch.ops.cann_ops_transformer.mla_prolog_v2": "MlaPrologV2TorchSpec",
}

_ASSETS_DIR = str(Path(__file__).resolve().parent)
if _ASSETS_DIR not in sys.path:
    sys.path.insert(0, _ASSETS_DIR)

_ASSET_IMPL_DIR = Path(__file__).with_name("impl")

_impl_cache = {}


def _load_impl_module(stem):
    """延迟加载实现模块，避免导入时依赖设备环境。"""
    if stem not in _impl_cache:
        path = _ASSET_IMPL_DIR / f"{stem}.py"
        spec = importlib.util.spec_from_file_location(
            f"mla_prolog_v4_ttk_assets_impl_{stem}", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _impl_cache[stem] = module
    return _impl_cache[stem]


def _call_torch_hook(hook, args, kwargs):
    # The Torch schema places qkv_quant_mode after the nine required tensors.
    if len(args) == 10:
        *tensors, qkv_quant_mode = args
        return hook(*tensors, qkv_quant_mode=qkv_quant_mode, **kwargs)
    return hook(*args, **kwargs)


class MlaPrologV2TorchSpec:
    """TTK hooks for the registered Torch operator."""

    compare = _load_impl_module("compare").mla_prolog_v2_compare

    @staticmethod
    def golden(*args, **kwargs):
        q, descale_q, qr, _cache = _call_torch_hook(
            _load_impl_module("golden").mla_prolog_v4_golden, args, kwargs
        )
        return q, descale_q, qr

    @staticmethod
    def customize_inputs(*args, **kwargs):
        _call_torch_hook(_load_impl_module("inputs").customize_inputs, args, kwargs)

    @staticmethod
    def npu_preprocess(
        *args, quant_scale_kv=None, testcase_name=None, tensor_dtypes=None, **_
    ):
        from mla_prolog_v4_ttk_ops import _transport

        declared = tensor_dtypes or ()
        cache_dtype = declared[7] if len(declared) > 7 else None
        _transport().prepare_device_cache(args[7], testcase_name, cache_dtype)
        if quant_scale_kv is not None and not math.isfinite(
            quant_scale_kv.detach().cpu().item()
        ):
            raise ValueError("quant_scale_kv must be finite")

    torch_graph = _load_impl_module("graph").MlaPrologV4AclGraph
