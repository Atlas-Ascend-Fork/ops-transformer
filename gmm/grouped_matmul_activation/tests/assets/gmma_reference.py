# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent MXFP4 GMM + split SwiGLU reference and TTK input adapters."""

from pathlib import Path
from runpy import run_path

import numpy as np
import torch

_SHARED = Path(__file__).resolve().parents[3] / "common/tests/ttk"
_CODEC = run_path(str(_SHARED / "tensor_codec.py"))
_FUSED = run_path(str(_SHARED / "fused_spec.py"))
_array, _matrix = _FUSED["array"], _FUSED["matrix"]
_nd, _whole, _decode = (_CODEC[k] for k in ("_nd", "_whole", "_decode"))


def reference(
    x,
    x_scale,
    groups,
    weight,
    weight_scale,
    *,
    group_list_type=0,
    clamp_limit=7.0,
    glu_alpha=1.702,
    glu_bias=1.0,
):
    """Decode scales before the K reduction; apply SwiGLU in FP32, cast once."""
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    xs = np.asarray(x_scale, dtype=np.float32)
    ws = np.asarray(weight_scale, dtype=np.float32)
    groups = np.asarray(groups, dtype=np.int64)
    m, k = x.shape
    e, wk, n = w.shape
    if wk != k or k % 64 or n % 2 or groups.shape != (e,):
        raise ValueError("MX matrix, group or scale dimensions disagree")
    if xs.shape != (m, k // 64, 2) or ws.shape != (e, k // 64, n, 2):
        raise ValueError("MX scales must include both K32 lanes")
    if group_list_type not in (0, 1):
        raise ValueError("group_list_type must be 0 or 1")
    counts = np.diff(np.r_[0, groups]) if group_list_type == 0 else groups
    if np.any(counts < 0) or counts.sum() != m:
        raise ValueError(
            "precision cases require a partition covering every output row"
        )
    if not np.isfinite([clamp_limit, glu_alpha, glu_bias]).all() or clamp_limit <= 0:
        raise ValueError("activation parameters must be finite with positive clamp")
    a = x * np.repeat(xs.reshape(m, k // 32), 32, axis=1)
    out = np.zeros((m, n // 2), np.float32)
    start = 0
    for expert, count in enumerate(counts):
        stop = start + int(count)
        bscale = np.repeat(
            ws[expert].transpose(0, 2, 1).reshape(k // 32, n), 32, axis=0
        )
        c = a[start:stop] @ (w[expert] * bscale)
        u, v = np.split(c, 2, axis=1)
        u = np.minimum(u, np.float32(clamp_limit))
        v = np.clip(v, -clamp_limit, clamp_limit) + np.float32(glu_bias)
        z = np.float32(glu_alpha) * u
        sigmoid = np.exp(-np.logaddexp(np.float32(0), -z))
        out[start:stop] = (u * sigmoid) * v
        start = stop
    import ml_dtypes

    return out.astype(ml_dtypes.bfloat16)


def set_groups(group, values):
    if values is None:
        raise ValueError("TTK cases must declare ttk_group_list explicitly")
    if isinstance(group, torch.Tensor):
        group.copy_(torch.tensor(values, dtype=group.dtype, device=group.device))
    else:
        group[...] = values


def math_attrs(kwargs):
    return {
        k: kwargs[k]
        for k in ("group_list_type", "clamp_limit", "glu_alpha", "glu_bias")
        if k in kwargs
    }


class KernelSpec:
    @staticmethod
    def customize_inputs(
        x,
        x_scale,
        group_list,
        weight,
        weight_scale,
        bias,
        *,
        ttk_group_list=None,
        **kwargs,
    ):
        set_groups(group_list, ttk_group_list)
        return x, x_scale, group_list, weight, weight_scale, bias

    @staticmethod
    def golden(
        x,
        x_scale,
        group_list,
        weight,
        weight_scale,
        bias,
        *,
        transpose_weight=False,
        input_ori_shapes=(),
        **kwargs,
    ):
        shape = tuple(input_ori_shapes[3][0])
        dense = _nd(np.asarray(weight[0]).astype(np.float32), "FRACTAL_NZ", shape)
        if transpose_weight:
            dense = dense.swapaxes(-1, -2)
        scales = np.asarray(weight_scale[0]).astype(np.float32)
        if transpose_weight:
            scales = scales.swapaxes(-3, -2)
        return reference(
            np.asarray(x).astype(np.float32),
            np.asarray(x_scale).astype(np.float32),
            group_list,
            dense,
            scales,
            **math_attrs(kwargs),
        )


class AclnnSpec:
    @staticmethod
    def customize_inputs(
        x,
        xScale,
        groupList,
        weight,
        weightScale,
        bias,
        *args,
        ttk_group_list=None,
        **kwargs,
    ):
        set_groups(groupList, ttk_group_list)

    @staticmethod
    def golden(
        x,
        xScale,
        groupList,
        weight,
        weightScale,
        bias,
        dequantMode,
        dequantDtype,
        actType,
        groupListType,
        tuningConfig,
        swigluMode,
        clampLimit,
        gluAlpha,
        gluBias,
        y=None,
        *,
        ttk_transpose=False,
        **kwargs,
    ):
        m, k = (
            tuple(kwargs["tensor_view_shapes"][0])
            if "tensor_view_shapes" in kwargs
            else (x.shape[0], x.shape[1] * (2 if x.dtype == torch.uint8 else 1))
        )
        e = groupList.shape[0]
        n = weightScale[0].shape[-2]
        storage = (
            (e, k // 64, n // 16, 16, 64)
            if ttk_transpose
            else (e, n // 64, k // 16, 16, 64)
        )
        raw = _array(_whole(weight[0]), "float4_e2m1").reshape(storage)
        dense = _nd(raw, "FRACTAL_NZ", (e, n, k) if ttk_transpose else (e, k, n))
        if ttk_transpose:
            dense = dense.swapaxes(-1, -2)
        return reference(
            _array(x, "float4_e2m1"),
            _array(xScale, "float8_e8m0"),
            _array(groupList),
            dense,
            _array(weightScale[0], "float8_e8m0"),
            group_list_type=groupListType,
            clamp_limit=clampLimit,
            glu_alpha=gluAlpha,
            glu_bias=gluBias,
        )


class TorchSpec:
    @staticmethod
    def customize_inputs(
        x, x_scale, group_list, weight, weight_scale, *, ttk_group_list=None, **kwargs
    ):
        set_groups(group_list, ttk_group_list)

    @staticmethod
    def npu_preprocess(
        x, x_scale, group_list, weight, weight_scale, *, ttk_transpose=False, **kwargs
    ):
        import torch_npu

        if ttk_transpose:
            v = weight[0]
            if v.stride(-2) != 1:
                weight[0] = v.transpose(-1, -2).contiguous().transpose(-1, -2)
            scale = weight_scale[0]
            weight_scale[0] = scale.transpose(-3, -2).contiguous().transpose(-3, -2)
        # Packed FP4 bytes use a C0=32 byte tile (64 logical FP4 elements).
        value = weight[0]
        source = (
            value.transpose(-1, -2).contiguous()
            if ttk_transpose
            else value.contiguous()
        )
        converted = torch_npu.npu_format_cast(source, 29)
        weight[0] = converted.transpose(-1, -2) if ttk_transpose else converted

    @staticmethod
    def golden(
        x, x_scale, group_list, weight, weight_scale, *, ttk_transpose=False, **kwargs
    ):
        w = weight[0]
        if ttk_transpose:
            # CPU transfer can materialize a dense view; restore packed source orientation.
            w = w.transpose(-1, -2).contiguous()
        decoded = _decode(w, "float4_e2m1")
        if ttk_transpose:
            decoded = decoded.swapaxes(-1, -2)
        return reference(
            _decode(x, "float4_e2m1"),
            _decode(x_scale, "float8_e8m0"),
            _array(group_list),
            decoded,
            _decode(weight_scale[0], "float8_e8m0"),
            **math_attrs(kwargs),
        )
