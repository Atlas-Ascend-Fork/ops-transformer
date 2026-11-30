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

"""注册 Quant MLA 的 TTK 插件及 CPU、设备和图执行钩子。

实现模块按需从 impl 目录加载，并将 assets 与 impl 目录加入模块搜索路径。
"""

import importlib.util
import sys
from pathlib import Path

__spec__ = {
    "torch.ops.cann_ops_transformer.quant_mla_prolog": "QuantMlaPrologTorchSpec",
}

_ASSETS_DIR = str(Path(__file__).resolve().parent)
_ASSET_IMPL_DIR = str(Path(__file__).with_name("impl"))
for _dir in (_ASSETS_DIR, _ASSET_IMPL_DIR):
    if _dir not in sys.path:
        sys.path.insert(0, _dir)

_impl_cache = {}


def _load_impl_module(stem):
    """延迟加载实现模块，避免导入时依赖设备环境。"""
    if stem not in _impl_cache:
        path = Path(_ASSET_IMPL_DIR) / f"{stem}.py"
        spec = importlib.util.spec_from_file_location(
            f"quant_mla_prolog_ttk_assets_impl_{stem}", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _impl_cache[stem] = module
    return _impl_cache[stem]


def _call_torch_hook(hook, args, kwargs):
    # Torch places the two required modes after the 13 mandatory tensors.
    tensors = args[:13]
    modes = dict(zip(("w_qr_quant_mode", "qkv_quant_mode"), args[13:]))
    return hook(*tensors, **modes, **kwargs)


class QuantMlaPrologTorchSpec:
    """TTK hooks for the installed Torch operator."""

    compare = _load_impl_module("compare").quant_mla_prolog_compare
    tolerance = _load_impl_module("compare").TOLERANCE
    torch_graph = _load_impl_module("graph").QuantMlaPrologAclGraph

    @staticmethod
    def golden(*args, **kwargs):
        golden = _load_impl_module("golden").quant_mla_prolog_golden
        q, descale_q, qr, descale_qr, _cache = _call_torch_hook(golden, args, kwargs)
        return q, descale_q, qr, descale_qr

    @staticmethod
    def customize_inputs(*args, **kwargs):
        _call_torch_hook(_load_impl_module("inputs").customize_inputs, args, kwargs)

    @staticmethod
    def npu_preprocess(*args, **kwargs):
        return _call_torch_hook(_load_impl_module("npu_preprocess").run, args, kwargs)
