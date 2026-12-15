#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Torch extension reference and device-side preparation of FRACTAL_NZ weight."""

from pathlib import Path
from runpy import run_path

import en_dtypes
import numpy as np

_ACL_FRACTAL_NZ = 29
_GE_FLOAT8_E5M2 = 35
_GE_FLOAT8_E4M3FN = 36
_GE_FLOAT4_E2M1 = 40
_GE_FLOAT4_E1M2 = 41
_ACL_DTYPE_OFFSET = 256
_FLOAT4_E2M1_IDS = (_GE_FLOAT4_E2M1, _ACL_DTYPE_OFFSET + _GE_FLOAT4_E2M1)
_FLOAT4_E1M2_IDS = (_GE_FLOAT4_E1M2, _ACL_DTYPE_OFFSET + _GE_FLOAT4_E1M2)
_FLOAT4_IDS = _FLOAT4_E2M1_IDS + _FLOAT4_E1M2_IDS
_PACKED_FP4_MASK = 0xF
_FP4_BITS = 4
_WEIGHT_ROW_AXIS = -2
_WEIGHT_COL_AXIS = -1
_WEIGHT_SCALE_K_AXIS = -3
_WEIGHT_SCALE_N_AXIS = -2
_GMM_PARENT_INDEX = 2

_ASSETS = Path(__file__).resolve().parent
_REFERENCE = run_path(str(_ASSETS / "gmmaq_reference.py"))
grouped_matmul_activation_quant_golden = _REFERENCE[
    "grouped_matmul_activation_quant_golden"
]
_make_valid_group_list = run_path(str(_ASSETS / "inputs.py"))["_make_valid_group_list"]
as_numpy = _REFERENCE["as_numpy"]
_TENSOR_CODEC = run_path(
    str(
        _ASSETS.parents[_GMM_PARENT_INDEX]
        / "common"
        / "tests"
        / "ttk"
        / "tensor_codec.py"
    )
)
_decode_tensor = _TENSOR_CODEC["_decode"]
_restore_tensor_views = _TENSOR_CODEC["restore_tensor_views"]


def _decode_scale(tensor):
    return as_numpy(tensor).view(en_dtypes.float8_e8m0).astype(np.float32)


class GmmaqTorchTestSpec:
    @staticmethod
    def customize_inputs(
        x,
        group_list,
        weight,
        weight_scale,
        activation_type,
        *,
        group_list_type=0,
        ttk_group_list=None,
        **kwargs,
    ):
        values = (
            ttk_group_list
            if ttk_group_list is not None
            else _make_valid_group_list(
                as_numpy(group_list), x.shape[0], group_list_type, np.int64
            )
        )
        group_list[...] = (
            group_list.new_tensor(values)
            if hasattr(group_list, "new_tensor")
            else values
        )
        if kwargs.get("ttk_fp4_transpose"):
            weight[0] = (
                weight[0]
                .transpose(_WEIGHT_COL_AXIS, _WEIGHT_ROW_AXIS)
                .contiguous()
                .transpose(_WEIGHT_COL_AXIS, _WEIGHT_ROW_AXIS)
            )
            weight_scale[0] = (
                weight_scale[0]
                .transpose(_WEIGHT_SCALE_K_AXIS, _WEIGHT_SCALE_N_AXIS)
                .contiguous()
                .transpose(_WEIGHT_SCALE_K_AXIS, _WEIGHT_SCALE_N_AXIS)
            )

    @staticmethod
    def npu_preprocess(
        x,
        group_list,
        weight,
        weight_scale,
        activation_type,
        **kwargs,
    ):
        import torch
        import torch_npu

        _restore_tensor_views(
            kwargs.get("ttk_view_strides", {}), weight=weight, weight_scale=weight_scale
        )
        (weight_view,) = weight
        transposed = weight_view.stride(_WEIGHT_ROW_AXIS) < weight_view.stride(
            _WEIGHT_COL_AXIS
        )
        source = (
            weight_view.transpose(_WEIGHT_COL_AXIS, _WEIGHT_ROW_AXIS).contiguous()
            if transposed
            else weight_view
        )
        if "float4" in str(source.dtype):
            source = source.view(torch.uint8)

        weight_type = kwargs.get("weight_dtype")
        if weight_type is None:
            weight_type = weight_view.dtype
        is_e2m1 = "e2m1" in str(weight_type) or weight_type in _FLOAT4_E2M1_IDS
        if x.dtype == torch.float8_e4m3fn and is_e2m1:
            converted = torch_npu.npu_format_cast(
                source,
                _ACL_FRACTAL_NZ,
                customize_dtype=x.dtype,
                input_dtype=torch.float4_e2m1fn_x2,
            )
        else:
            converted = torch_npu.npu_format_cast(source, _ACL_FRACTAL_NZ)
        weight[0] = (
            converted.transpose(_WEIGHT_COL_AXIS, _WEIGHT_ROW_AXIS)
            if transposed
            else converted
        )

    @staticmethod
    def golden(
        x,
        group_list,
        weight,
        weight_scale,
        activation_type,
        *,
        bias=None,
        x_scale,
        group_list_type=0,
        y_dtype=None,
        scale_alg=0,
        **kwargs,
    ):
        if kwargs.get("ttk_view_strides"):
            _restore_tensor_views(
                kwargs["ttk_view_strides"], weight=weight, weight_scale=weight_scale
            )
        x_attr = kwargs.get("x_dtype")
        if x_attr is None:
            x_attr = x.dtype
        logical = str(x_attr)
        fp4 = "float4" in logical or x_attr in _FLOAT4_IDS
        semantic = (
            "float4_e1m2"
            if "e1m2" in logical or x_attr in _FLOAT4_E1M2_IDS
            else "float4_e2m1"
        )
        x_values = (
            (_decode_tensor(x, semantic) if hasattr(x, "detach") else as_numpy(x))
            if fp4
            else as_numpy(x)
        )
        w = weight[0]
        weight_attr = kwargs.get("weight_dtype")
        if weight_attr is None:
            weight_attr = w.dtype
        weight_type = str(weight_attr).lower()
        weight_fp4 = "float4" in weight_type or weight_attr in _FLOAT4_IDS
        weight_semantic = (
            "float4_e1m2"
            if "e1m2" in weight_type or weight_attr in _FLOAT4_E1M2_IDS
            else "float4_e2m1"
        )
        w_values = (
            _decode_tensor(w, weight_semantic)
            if weight_fp4 and hasattr(w, "detach")
            else as_numpy(w)
        )
        if y_dtype is None:
            if fp4:
                y_dtype = (
                    _GE_FLOAT4_E1M2 if semantic == "float4_e1m2" else _GE_FLOAT4_E2M1
                )
            else:
                y_dtype = (
                    _GE_FLOAT8_E5M2
                    if str(x.dtype).endswith("e5m2")
                    else _GE_FLOAT8_E4M3FN
                )
        return grouped_matmul_activation_quant_golden(
            x_values,
            as_numpy(group_list),
            w_values,
            _decode_scale(weight_scale[0]),
            bias,
            activation_type,
            x_scale=_decode_scale(x_scale),
            group_list_type=group_list_type,
            y_dtype=y_dtype,
            scale_alg=scale_alg,
        )

    @staticmethod
    def pre_compare(y, y_scale, expected_y, expected_scale):
        if y.dtype == np.uint8 and "float4" in str(expected_y.dtype):
            codes = np.stack(
                (y & _PACKED_FP4_MASK, y >> _FP4_BITS), axis=_WEIGHT_COL_AXIS
            ).reshape(expected_y.shape)
            y = codes.view(expected_y.dtype)
        if y_scale.dtype in (np.int8, np.uint8):
            # Integer carrier outputs are compared as E8M0 encodings.
            expected_scale = expected_scale.astype(en_dtypes.float8_e8m0).view(
                y_scale.dtype
            )
        return y, y_scale, expected_y, expected_scale


__spec__ = {
    "torch.ops.cann_ops_transformer.grouped_matmul_activation_quant": "GmmaqTorchTestSpec"
}
