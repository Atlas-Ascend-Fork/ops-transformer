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
"""CPU reference shared by the three GMMIA test entry points."""

from pathlib import Path
from runpy import run_path

import numpy as np

_CODEC = run_path(
    str(Path(__file__).resolve().parents[3] / "common/tests/ttk/tensor_codec.py")
)
_TYPES = {
    290: "hifloat8",
    291: "float8_e5m2",
    292: "float8_e4m3fn",
    293: "float8_e8m0",
    296: "float4_e2m1",
    297: "float4_e1m2",
    42: "hifloat4",
    43: "hifloat4_scale",
    298: "hifloat4",
    299: "hifloat4_scale",
}


def as_array(value, carrier=None):
    """Decode Torch byte carriers; preserve opaque HIF4 scale words."""
    if value is None:
        return None
    semantic = _TYPES.get(carrier, carrier)
    if isinstance(semantic, str):
        semantic = semantic.rsplit(".", 1)[-1]
        semantic = {
            "float8_e8m0fnu": "float8_e8m0",
            "float4_e2m1fn_x2": "float4_e2m1",
            "float4_e1m2fn_x2": "float4_e1m2",
        }.get(semantic, semantic)
    if hasattr(value, "detach"):
        if semantic in ("hifloat4", "float4_e2m1", "float4_e1m2"):
            return _CODEC["_decode"](value, semantic).astype(np.float32)
        value = value.detach().cpu()
        value = value.float() if "float8" in str(value.dtype) else value
        value = value.numpy()
    result = np.asarray(value)
    if semantic == "hifloat4_scale":
        if result.dtype.itemsize != 4:
            raise ValueError("HIF4 scale requires 32-bit words")
        return np.ascontiguousarray(result).view(np.float32)
    if semantic in ("hifloat8", "float8_e8m0") and result.dtype in (np.int8, np.uint8):
        if semantic == "float8_e8m0":
            codes = result.view(np.uint8).astype(np.int32)
            return np.where(codes == 255, np.nan, np.exp2(codes - 127)).astype(
                np.float32
            )
        import en_dtypes

        result = np.ascontiguousarray(result).view(en_dtypes.hifloat8)
    if semantic in ("hifloat4", "float4_e2m1", "float4_e1m2") and result.dtype in (
        np.int8,
        np.uint8,
    ):
        import torch

        # Framework hooks may receive numpy byte carriers instead of Torch tensors.
        # Keep transpose strides so packed values expand along the source axis.
        return _CODEC["_decode"](torch.from_numpy(result), semantic).astype(np.float32)
    return result.astype(np.float32)


def _expand_group_scale(scale, count, hif4):
    if hif4:
        return _CODEC["expand_hifloat4_scale"](scale, count, 0)
    rows = scale.swapaxes(1, 2).reshape(-1, scale.shape[1])
    return np.repeat(rows, 32, axis=0)[:count]


def inplace(x1, x2, scale1, scale2, groups, y, group_list_type, *, scale_types=None):
    """K-grouped TN GEMM, adding each group's contribution to its own old y."""
    groups = np.asarray(groups, dtype=np.int64)
    counts = groups if group_list_type == 1 else np.diff(np.r_[0, groups])
    if np.any(counts < 0) or counts.sum() > x1.shape[0]:
        raise ValueError("Invalid K group lengths")
    if x1.shape[0] != x2.shape[0] or y.shape != (len(counts), x1.shape[1], x2.shape[1]):
        raise ValueError("GMMIA logical input/output shape mismatch")
    output = y.copy()
    start = 0
    mx = scale2.ndim == 3
    scale_types = scale_types or (None, None)
    for expert, count_value in enumerate(counts):
        count = int(count_value)
        stop = start + count
        if not count:
            continue
        a, b = x1[start:stop], x2[start:stop]
        if mx:
            offset = start // 64 + expert
            blocks = (count + 63) // 64
            a_scale = _expand_group_scale(
                scale1[offset : offset + blocks],
                count,
                scale_types[0] == "hifloat4_scale",
            )
            if scale_types[1] == "hifloat4_scale":
                b_scale = _CODEC["split_hif4_scale"](
                    scale2[offset : offset + blocks][None, ...], count
                )[0]
            else:
                b_scale = _expand_group_scale(
                    scale2[offset : offset + blocks],
                    count,
                    False,
                )
            if a_scale.shape != a.shape or b_scale.shape != b.shape:
                raise ValueError("Insufficient GMMIA group scale rows")
            output[expert] += (a * a_scale).T @ (b * b_scale)
        else:
            out = (a.T @ b) * scale2[expert]
            if scale1 is not None:
                out *= scale1.reshape(-1)[expert]
            output[expert] += out
        start = stop
    return [output]


def reference(
    x1,
    x2,
    scale1,
    scale2,
    groups,
    y,
    group_list_type,
    *,
    input_types=None,
    api_view=False,
):
    """Normalize route-specific views without changing legacy A5 semantics."""
    types = input_types or (None, None, None, None)
    arrays = [
        as_array(value, dtype) for value, dtype in zip((x1, x2, scale1, scale2), types)
    ]
    if api_view:
        arrays[0] = arrays[0].T
        if (
            arrays[2] is not None
            and arrays[2].ndim == 3
            and types[2] != "hifloat4_scale"
        ):
            arrays[2] = arrays[2].swapaxes(0, 1)
    return inplace(
        *arrays, as_array(groups), as_array(y), group_list_type, scale_types=types[2:]
    )
