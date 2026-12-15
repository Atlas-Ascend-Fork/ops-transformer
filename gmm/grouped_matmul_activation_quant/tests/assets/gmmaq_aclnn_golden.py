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
"""ACLNN reference for an NZ allocation exposed through a logical weight view."""

from pathlib import Path
from runpy import run_path

import numpy as np

_ASSETS = Path(__file__).resolve().parent
_REFERENCE = run_path(str(_ASSETS / "gmmaq_reference.py"))
grouped_matmul_activation_quant_golden = _REFERENCE[
    "grouped_matmul_activation_quant_golden"
]
_make_valid_group_list = run_path(str(_ASSETS / "inputs.py"))["_make_valid_group_list"]
as_numpy = _REFERENCE["as_numpy"]
_WEIGHT_INPUT_INDEX = 2
_WEIGHT_NZ_ROW_BLOCK = 16
_MXFP8_NZ_C0 = 32
_MXFP4_NZ_C0 = 64
_LAST_MATRIX_ROW_AXIS = -2
_LAST_MATRIX_COL_AXIS = -1
_SCALE_K_AXIS = -3
_SCALE_N_AXIS = -2
_OUTPUT_COUNT = 2
_GMM_PARENT_INDEX = 2


def _nz_storage(weight, transpose, c0=_MXFP8_NZ_C0):
    e, k, n = weight.shape
    rows, cols = (n, k) if transpose else (k, n)
    row_blocks = (rows + _WEIGHT_NZ_ROW_BLOCK - 1) // _WEIGHT_NZ_ROW_BLOCK
    shape = (e, (cols + c0 - 1) // c0, row_blocks, _WEIGHT_NZ_ROW_BLOCK, c0)
    if hasattr(weight, "untyped_storage"):
        size = weight.untyped_storage().nbytes() // weight.element_size()
        return as_numpy(weight.as_strided((size,), (1,), 0)).reshape(shape)
    backing = weight
    while isinstance(backing.base, np.ndarray):
        backing = backing.base
    return np.asarray(backing).reshape(shape)


class AclnnGroupedMatmulActivationQuantWeightNzTestSpec:
    @staticmethod
    def customize_inputs(
        x,
        groupList,
        weight,
        weightScale,
        bias,
        xScaleOptional,
        activationType,
        groupListType,
        *args,
        ttk_group_list=None,
        **kwargs,
    ):
        groups = as_numpy(groupList)
        values = (
            ttk_group_list
            if ttk_group_list is not None
            else _make_valid_group_list(groups, x.shape[0], groupListType, groups.dtype)
        )
        groupList[...] = (
            groupList.new_tensor(values) if hasattr(groupList, "new_tensor") else values
        )

    @staticmethod
    def golden(
        x,
        groupList,
        weight,
        weightScale,
        bias,
        xScaleOptional,
        activationType,
        groupListType,
        tuningConfig,
        quantMode,
        roundMode,
        scaleAlg,
        dstTypeMax,
        y=None,
        yScale=None,
        *,
        tensor_dtypes=(),
        **kwargs,
    ):
        (w,) = weight
        (ws,) = weightScale
        transpose = (
            w.stride(_LAST_MATRIX_ROW_AXIS) == 1
            if hasattr(w, "stride")
            else w.strides[_LAST_MATRIX_ROW_AXIS] == w.itemsize
        )
        transpose = kwargs.get("ttk_transpose", transpose)
        scale = as_numpy(ws)
        if transpose:
            scale = scale.swapaxes(_SCALE_K_AXIS, _SCALE_N_AXIS)
        x_dtype = str(tensor_dtypes[0]).lower()
        weight_dtype = str(tensor_dtypes[_WEIGHT_INPUT_INDEX]).lower()
        if "float4" in weight_dtype:
            codec = run_path(
                str(
                    _ASSETS.parents[_GMM_PARENT_INDEX]
                    / "common/tests/ttk/tensor_codec.py"
                )
            )
            e, k, n = w.shape
            # TTK Promote converts FP8 X to FP32 while preserving FP4 inputs.
            # With FP4 weight, only the two-FP4 path uses the C0=64 layout.
            c0 = _MXFP4_NZ_C0 if "float4" in x_dtype else _MXFP8_NZ_C0
            rows, cols = (n, k) if transpose else (k, n)
            row_blocks = (rows + _WEIGHT_NZ_ROW_BLOCK - 1) // _WEIGHT_NZ_ROW_BLOCK
            shape = (e, (cols + c0 - 1) // c0, row_blocks, _WEIGHT_NZ_ROW_BLOCK, c0)
            storage = codec["_whole"](w)
            if isinstance(w, np.ndarray):
                storage = storage.view(w.dtype)
            dense = codec["_nd"](
                storage.reshape(shape),
                "FRACTAL_NZ",
                (e, n, k) if transpose else (e, k, n),
            )
            if transpose:
                dense = dense.swapaxes(_LAST_MATRIX_COL_AXIS, _LAST_MATRIX_ROW_AXIS)
            transpose = False
            scale = as_numpy(ws)
        else:
            dense = _nz_storage(w, transpose)
        return grouped_matmul_activation_quant_golden(
            as_numpy(x),
            as_numpy(groupList),
            dense,
            scale,
            bias,
            activationType,
            x_scale=as_numpy(xScaleOptional),
            transpose_weight=transpose,
            group_list_type=groupListType,
            quant_mode=quantMode,
            round_mode=roundMode,
            scale_alg=scaleAlg,
            dst_type_max=dstTypeMax,
            output_dtypes=tensor_dtypes[-_OUTPUT_COUNT:],
        )


__spec__ = {
    "aclnnGroupedMatmulActivationQuantWeightNz": "AclnnGroupedMatmulActivationQuantWeightNzTestSpec"
}
