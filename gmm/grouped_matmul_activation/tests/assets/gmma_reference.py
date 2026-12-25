# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Grouped matmul + split SwiGLU reference for FP16/BF16 ND and MXFP4 WeightNZ."""

from pathlib import Path
from runpy import run_path

import numpy as np
import torch

_SHARED = Path(__file__).resolve().parents[3] / "common/tests/ttk"
_CODEC = run_path(str(_SHARED / "tensor_codec.py"))
_FUSED = run_path(str(_SHARED / "fused_spec.py"))
_array = _FUSED["array"]
_nd, _whole, _decode = (_CODEC[k] for k in ("_nd", "_whole", "_decode"))


def _group_counts(groups, group_list_type, m):
    if group_list_type not in (0, 1):
        raise ValueError("group_list_type must be 0 or 1")
    groups = np.asarray(_array(groups), dtype=np.int64)
    if groups.ndim != 1 or not groups.size or np.any(groups < 0) or np.any(groups > m):
        raise ValueError(
            "group partition must be a nonempty vector with values in [0, M]"
        )
    counts = np.diff(groups, prepend=0) if group_list_type == 0 else groups
    if np.any(counts < 0):
        raise ValueError("cumulative group partition must be nondecreasing")
    if counts.sum() > m:
        raise ValueError("group partition must cover at most M rows")
    return counts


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
    """Accumulate in FP32 and retain FP32 results for promoted ND inputs."""
    # TTK promotes both FP16 and BF16 inputs to FP32 for mixed-tolerance checks.
    promoted_nd = x_scale is None and x.dtype in (np.float32, torch.float32)
    fp16_output = x_scale is None and x.dtype in (np.float16, torch.float16)
    x = np.asarray(_array(x), dtype=np.float32)
    w = np.asarray(_array(weight), dtype=np.float32)
    m, k = x.shape
    e, wk, n = w.shape
    counts = _group_counts(groups, group_list_type, m)
    if wk != k or n % 2 or counts.shape != (e,):
        raise ValueError("matrix and group dimensions disagree")
    if (x_scale is None) != (weight_scale is None):
        raise ValueError("x and weight scales must be supplied together")
    if x_scale is not None:
        if counts.sum() != m:
            raise ValueError(
                "MX precision cases require a partition covering all M rows"
            )
        xs = np.asarray(x_scale, dtype=np.float32)
        ws = np.asarray(weight_scale, dtype=np.float32)
        if k % 64 or xs.shape != (m, k // 64, 2) or ws.shape != (e, k // 64, n, 2):
            raise ValueError("MX scales must include both K32 lanes")
        x = x * np.repeat(xs.reshape(m, k // 32), 32, axis=1)
    if not np.isfinite([clamp_limit, glu_alpha, glu_bias]).all() or clamp_limit <= 0:
        raise ValueError("activation parameters must be finite with positive clamp")
    # TTK allocates the kernel output from this shape. Uncovered ND rows are
    # placeholders only and must be excluded from the precision comparison.
    out = np.zeros((m, n // 2), np.float32)
    start = 0
    for expert, count in enumerate(counts):
        if not count:
            continue
        stop = start + int(count)
        b = w[expert]
        if weight_scale is not None:
            b = b * np.repeat(
                ws[expert].transpose(0, 2, 1).reshape(k // 32, n), 32, axis=0
            )
        c = x[start:stop] @ b
        u, v = np.split(c, 2, axis=1)
        u = np.minimum(u, np.float32(clamp_limit))
        v = np.clip(v, -clamp_limit, clamp_limit) + np.float32(glu_bias)
        z = np.float32(glu_alpha) * u
        sigmoid = np.exp(-np.logaddexp(np.float32(0), -z))
        out[start:stop] = (u * sigmoid) * v
        start = stop
    if promoted_nd:
        return out
    import ml_dtypes

    return out.astype(np.float16 if fp16_output else ml_dtypes.bfloat16)


def _covered_outputs(output, expected, attrs):
    if output.shape != expected.shape or expected.ndim != 2:
        raise ValueError("GMMA output and golden must have the same (M, N/2) shape")
    kind = attrs.get("group_list_type", attrs.get("groupListType", 0))
    counts = _group_counts(attrs["ttk_group_list"], kind, expected.shape[0])
    rows = int(counts.sum())
    return output[:rows], expected[:rows]


def _compare_output(output, expected, *, compare_context):
    """Use TTK's selected precision standard on the rows written by GMM."""
    from ttk.core_modules.common.comparison import get_comparison
    from ttk.core_modules.common.comparison.resolve import resolve_tolerance
    from ttk.core_modules.common.testcase.base import TestcaseBase
    from ttk.switches import get_global_storage
    from ttk.utilities.dtypes import dtype_to_name

    # The pre_compare hook lacks group attributes. Reuse TTK's CSV tolerance
    # parsing here so partial and full partitions use the same precision rules.
    output, expected = _covered_outputs(output, expected, compare_context.attributes)
    case = TestcaseBase()
    case.testcase_name = compare_context.testcase_name
    for name in ("precision_tolerances", "absolute_precision"):
        value = compare_context.csv_fields.get(
            name, compare_context.attributes.get(name)
        )
        if value is not None and value != "":
            if isinstance(value, str):
                value = case.get_header_func(name)(value)
            setattr(case, name, value)
    case._normalize_range_field_by_dist("precision_tolerances", (0,))
    case._normalize_scalar_field_by_dist("absolute_precision", (0,))
    if not case.is_valid:
        raise ValueError("Invalid GMMA output tolerances")
    dtype = dtype_to_name(output.dtype)
    (standard,) = resolve_tolerance(
        None,
        case.precision_tolerances,
        case.absolute_precision,
        (dtype,),
        get_global_storage().compare_method,
    )
    comparator = get_comparison(standard.token)(
        output, expected, 0, dtype, standard.params
    )
    precision, log, passed, metrics = comparator.compare()
    return {
        "pass": passed,
        "precision": precision,
        "error_info": "" if passed else log,
        "metrics": metrics,
    }


def set_groups(group, values):
    if values is None:
        raise ValueError("TTK cases must declare ttk_group_list explicitly")
    if isinstance(group, torch.Tensor):
        group.copy_(torch.tensor(values, dtype=group.dtype, device=group.device))
    else:
        group[...] = values


def set_nd_probe(x, weight, seed, *, physical_transpose=False):
    """Give paired layout/group cases identical logical operands on all three paths."""
    if seed is None:
        return
    rng = np.random.default_rng(seed)
    logical_weight = weight.swapaxes(-1, -2) if physical_transpose else weight
    for tensor in (x, logical_weight):
        values = rng.uniform(-1, 1, size=tensor.shape).astype(np.float32)
        if isinstance(tensor, torch.Tensor):
            tensor.copy_(torch.from_numpy(values))
        else:
            tensor[...] = values


def math_attrs(kwargs):
    return {
        k: kwargs[k]
        for k in ("group_list_type", "clamp_limit", "glu_alpha", "glu_bias")
        if k in kwargs
    }


class KernelSpec:
    compare = staticmethod(_compare_output)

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
        ttk_seed=None,
        transpose_weight=False,
        **kwargs,
    ):
        set_groups(group_list, ttk_group_list)
        set_nd_probe(x, weight[0], ttk_seed, physical_transpose=transpose_weight)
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
        # The non-quantized kernel ABI retains a required, zero-length scale tensor.
        if x_scale.shape == (0,):
            dense = _array(weight[0])
            if transpose_weight:
                dense = dense.swapaxes(-1, -2)
            return reference(x, None, group_list, dense, None, **math_attrs(kwargs))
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
    compare = staticmethod(_compare_output)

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
        ttk_seed=None,
        **kwargs,
    ):
        set_groups(groupList, ttk_group_list)
        set_nd_probe(x, weight[0], ttk_seed)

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
        attrs = dict(
            group_list_type=groupListType,
            clamp_limit=clampLimit,
            glu_alpha=gluAlpha,
            glu_bias=gluBias,
        )
        if xScale is None:
            return reference(x, None, groupList, weight[0], None, **attrs)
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
            **attrs,
        )


class TorchSpec:
    compare = staticmethod(_compare_output)

    @staticmethod
    def customize_inputs(
        x,
        x_scale,
        group_list,
        weight,
        weight_scale,
        *,
        ttk_group_list=None,
        ttk_seed=None,
        **kwargs,
    ):
        set_groups(group_list, ttk_group_list)
        set_nd_probe(x, weight[0], ttk_seed)

    @staticmethod
    def npu_preprocess(
        x, x_scale, group_list, weight, weight_scale, *, ttk_transpose=False, **kwargs
    ):
        if ttk_transpose:
            v = weight[0]
            if v.stride(-2) != 1:
                weight[0] = v.transpose(-1, -2).contiguous().transpose(-1, -2)
        if x_scale is None or x_scale.shape == (0,):
            return

        import torch_npu

        if ttk_transpose:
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
        if x_scale is None or x_scale.shape == (0,):
            return reference(x, None, group_list, w, None, **math_attrs(kwargs))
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
