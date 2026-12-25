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
from functools import wraps
from pathlib import Path

__spec__ = {
    "torch.ops.cann_ops_transformer.quant_mla_prolog": "QuantMlaPrologTargetSpec",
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
    if len(args) > 15:
        raise TypeError(
            "Optional tensors must be passed by keyword after the two quantization modes"
        )
    tensors = args[:13]
    modes = dict(zip(("w_qr_quant_mode", "qkv_quant_mode"), args[13:]))
    return hook(*tensors, **modes, **kwargs)


class QuantMlaPrologRawSpec:
    """TTK hooks for the installed Torch operator."""

    compare = _load_impl_module("compare").quant_mla_prolog_compare
    tolerance = _load_impl_module("compare").TOLERANCE
    torch_graph = _load_impl_module("graph").QuantMlaPrologAclGraph

    @staticmethod
    def golden(*args, **kwargs):
        golden = _load_impl_module("golden").quant_mla_prolog_golden
        return _call_torch_hook(golden, args, kwargs)

    @staticmethod
    def customize_inputs(*args, **kwargs):
        _call_torch_hook(_load_impl_module("inputs").customize_inputs, args, kwargs)

    @staticmethod
    def npu_preprocess(*args, **kwargs):
        return _call_torch_hook(_load_impl_module("npu_preprocess").run, args, kwargs)


def _reference(args, kwargs, *, high):
    import torch

    from quant_l2_reference import reference

    # Keep ordinary FP32 projections reproducible, including the HiF8 requant
    # target computed on the Golden worker. Restore the worker's prior setting.
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        return _call_torch_hook(reference, args, dict(kwargs, high=high))
    finally:
        torch.set_float32_matmul_precision(previous)


def _ordinary_reference(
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
    input_formats=None,
    **kwargs,
):
    from quant_mla_ttk_ops import _mode_int

    if input_formats is not None:
        kwargs.setdefault("tensor_formats", input_formats)
    if (
        _mode_int("w_qr_quant_mode", w_qr_quant_mode) == 3
        and kwargs.get("tensor_formats") is None
        and kwargs.get("weight_format") is None
    ):
        # E2E XPU requests can omit CSV formats. Match the packed WKVA and its
        # paired scale against the HiF4 activation reduction size.
        packed_k = x.shape[-1]
        groups = packed_k // 64
        if wkva.shape[1] == packed_k and descale_wkva.shape == (
            wkva.shape[0],
            groups,
            2,
        ):
            kwargs["weight_format"] = "ND"
        elif wkva.shape[0] == 2 * packed_k and descale_wkva.shape == (
            groups,
            2 * wkva.shape[1],
            2,
        ):
            kwargs["weight_format"] = "FRACTAL_NZ"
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
        w_qr_quant_mode,
        qkv_quant_mode,
    )
    return _reference(args, kwargs, high=False)


class QuantMlaPrologTorchSpec:
    """Use cross_check/L2 for numerical views and TTK's requant for HiFloat8."""

    tolerance = {
        "bfloat16": {"standard": "cross_check", "level": "L2"},
        "float32": {"standard": "cross_check", "level": "L2"},
    }
    third_party = {"torch": _ordinary_reference}
    torch_graph = _load_impl_module("graph").QuantMlaPrologNumericalGraph

    # TTK can dispatch the Spec itself as a remote Torch callable.
    __call__ = staticmethod(_ordinary_reference)

    @staticmethod
    def customize_inputs(*args, **kwargs):
        # CSV MX descale ranges are exponent codes, including 0 and 254.
        kwargs.setdefault("e8m0_input_style", "csv")
        QuantMlaPrologRawSpec.customize_inputs(*args, **kwargs)

    @staticmethod
    def golden(*args, **kwargs):
        return _reference(args, kwargs, high=True)

    @staticmethod
    def npu_preprocess(*args, **kwargs):
        from ttk.core_modules.framework_api.torch.api_loader import ensure_registered

        ensure_registered("torch.ops.cann_ops_transformer.quant_mla_prolog")
        result = QuantMlaPrologRawSpec.npu_preprocess(*args, **kwargs)
        _load_impl_module("eager_compat").enable(QuantMlaPrologTorchSpec)
        return result

    @staticmethod
    def eager_outputs(result, args, kwargs, original_args, original_kwargs):
        from quant_l2_views import eager_outputs

        return eager_outputs(result, args, kwargs, original_args[11])


@wraps(_ordinary_reference, assigned=())
def _arch35_reference(*args, **kwargs):
    return _ordinary_reference(*args, _arch35=True, **kwargs)


class QuantMlaPrologArch35Spec(QuantMlaPrologTorchSpec):
    third_party = {"torch": _arch35_reference}
    __call__ = staticmethod(_arch35_reference)

    @staticmethod
    def golden(*args, **kwargs):
        return _reference(args, dict(kwargs, _arch35=True), high=True)


@wraps(_ordinary_reference, assigned=())
def _arch92_mix64_reference(*args, **kwargs):
    return _ordinary_reference(*args, _mx_qb_cores=64, **kwargs)


class QuantMlaPrologArch92Mix64Spec(QuantMlaPrologTorchSpec):
    third_party = {"torch": _arch92_mix64_reference}
    __call__ = staticmethod(_arch92_mix64_reference)

    @staticmethod
    def golden(*args, **kwargs):
        # The mode-3 Q code target also runs an ordinary projection.
        return _reference(args, dict(kwargs, _mx_qb_cores=64), high=True)


def _target_spec():
    # TTK sends the resolved class name to the XPU, without the DUT's core quota.
    switches = sys.modules.get("ttk.switches")
    config = switches.get_global_storage() if switches else None
    soc = str(getattr(config, "short_soc_version", "")).lower()
    device = str(getattr(config, "dev_plat", "") or "").lower()
    family = soc if device in ("", "auto") else device
    if family.startswith(("ascend950", "dav-3510", "arch35", "3510", "a5")):
        return QuantMlaPrologArch35Spec
    # An offline TTK worker reports "cpu" even with an explicit target platform.
    offline = soc in ("", "none", "cpu")
    target = device if offline else soc
    if not target.startswith(("ascend960", "dav-9201", "arch92", "9201")):
        return QuantMlaPrologTorchSpec
    limits = getattr(config, "core_limit", None) or ()
    npu = getattr(sys.modules.get("torch"), "npu", None)
    try:
        if not offline and npu is not None and npu.is_initialized():
            props = npu.get_device_properties(npu.current_device())
            quota = npu.get_stream_limit(npu.current_stream())
            cores = min(
                props.cube_core_num,
                props.vector_core_num,
                quota["cube_core_num"],
                quota["vector_core_num"],
            )
        else:
            # Avoid opening a device context while the launcher indexes the plugin.
            from ttk.core_modules.common.device import get_npu_hw_info

            info = get_npu_hw_info(config.dev_plat)
            cores = min(info["cube_core_cnt"], info["vector_core_cnt"])
    except (
        ImportError,
        AttributeError,
        LookupError,
        OSError,
        RuntimeError,
        ValueError,
    ):
        # A CPU-only installation may lack CANN platform_config.
        if offline and tuple(limits) == (64, 64):
            return QuantMlaPrologArch92Mix64Spec
        return QuantMlaPrologTorchSpec
    if min([cores] + [limit for limit in limits if limit is not None]) == 64:
        return QuantMlaPrologArch92Mix64Spec
    return QuantMlaPrologTorchSpec


QuantMlaPrologTargetSpec = _target_spec()
