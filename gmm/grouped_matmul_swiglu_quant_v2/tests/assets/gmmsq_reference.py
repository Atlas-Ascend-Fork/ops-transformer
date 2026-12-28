# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared CPU reference and legacy-case dispatch for GMMSQ TTK tests."""

from pathlib import Path
from runpy import run_path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[4]
_SHARED = run_path(str(_ROOT / "gmm/common/tests/ttk/fused_spec.py"))
_CODEC = _SHARED["_CODEC"]


def one(value):
    return value[0] if isinstance(value, (tuple, list)) else value


def prepare(x, w, xs, ws, groups, smooth, kind, counts, group_type, seed, packed):
    rng = np.random.default_rng(seed)
    weights = list(w) if isinstance(w, (list, tuple)) else [w]
    scales = list(ws) if isinstance(ws, (list, tuple)) else [ws]
    for value, fp4 in [(x, kind == "a4w4")] + [(v, kind != "a8w8") for v in weights]:
        if packed and fp4:
            data = rng.integers(0, 256, tuple(value.shape), dtype=np.uint8)
        else:
            data = rng.choice(
                np.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5], np.float32),
                tuple(value.shape),
            )
        _SHARED["_copy"](value, data)
    for value in [xs] + scales:
        exponents = rng.integers(-2, 2, tuple(value.shape))
        data = (
            (exponents + 127).astype(np.uint8)
            if str(value.dtype).endswith(("int8", "uint8"))
            else np.exp2(exponents).astype(np.float32)
        )
        _SHARED["_copy"](value, data)
    _SHARED["_copy"](
        groups, np.cumsum(counts) if group_type == 0 else np.asarray(counts, np.int64)
    )
    if smooth is not None:
        _SHARED["_copy"](
            smooth,
            rng.choice(
                np.array([0.25, 0.5, 1.0, 2.0], np.float32), tuple(smooth.shape)
            ),
        )


def compute(
    x,
    w,
    xs,
    ws,
    groups,
    smooth,
    kind,
    group_type,
    clamp,
    alpha,
    bias,
    alg,
    output_dtype=None,
):
    mm = _SHARED["mm"](x, w, xs, ws, groups, group_type)
    value = _SHARED["swiglu"](mm, 2, clamp, alpha, bias)
    if smooth is not None:
        counts = (
            np.asarray(groups, np.int64)
            if group_type
            else np.diff(np.r_[0, groups]).astype(np.int64)
        )
        covered_rows = int(np.sum(counts))
        value[:covered_rows] *= np.repeat(
            np.asarray(smooth, np.float32), counts, axis=0
        )
    output_dtype = output_dtype or "float8_e4m3fn"
    outputs = _SHARED["quantize"](value, output_dtype, alg)
    # E8M0 has no numerical zero. Public padding is code 0 (2**-127),
    # rather than the NaN code obtained by converting floating-point zero.
    if value.shape[1] % 64:
        outputs[1].view(np.uint8)[:, -1, -1] = 0
    return outputs


def numeric(value, semantic=None):
    return _SHARED["array"](value, semantic).astype(np.float32)


def group_indices(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.int64)


def pre_compare(*values, valid_rows=None):
    count = len(values) // 2
    result = list(values)
    for i in range(count):
        actual, expected = values[i], values[count + i]
        if expected is None:
            if actual is not None:
                raise ValueError("expected no optional output")
            continue
        name = str(expected.dtype)
        if (
            actual is not None
            and name.startswith("float4")
            and actual.ndim == 1
            and actual.size == expected.size
        ):
            actual = actual.reshape(expected.shape)
        if (
            actual is not None
            and str(expected.dtype).startswith("float4")
            and actual.shape[-1] * 2 == expected.shape[-1]
        ):
            if isinstance(actual, torch.Tensor):
                actual = actual.detach().cpu().numpy()
            raw = np.asarray(actual).astype(np.uint8)
            codes = np.stack((raw & 15, raw >> 4), axis=-1).reshape(expected.shape)
            import en_dtypes

            actual = codes.view(getattr(en_dtypes, str(expected.dtype))).astype(
                np.float32
            )
        if actual is None or actual.shape != expected.shape:
            raise ValueError(
                f"output shape mismatch actual={None if actual is None else actual.shape}, expected={expected.shape}, dtype={name}"
            )
        name = str(expected.dtype)
        if isinstance(actual, torch.Tensor):
            actual = _SHARED["array"](actual)
        if isinstance(expected, torch.Tensor):
            expected = _SHARED["array"](expected)
        if actual.dtype in (np.dtype("uint8"), np.dtype("int8")) and name in (
            "float8_e4m3fn",
            "float8_e8m0",
        ):
            actual = np.ascontiguousarray(actual).view(np.uint8).view(expected.dtype)
        a, b = np.asarray(actual, np.float32), np.asarray(expected, np.float32)
        if valid_rows is not None:
            a, b = a[:valid_rows], b[:valid_rows]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("nonfinite result")
        denominator = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-12)
        result[i] = (a - b) / denominator
        result[count + i] = np.zeros_like(b)
    return result


def compare_quantized(*values, compare_context):
    """Apply the agreed symmetric 1e-3 / 1e-3 rule; scales remain exact."""
    from ast import literal_eval

    tolerances = literal_eval(
        compare_context.csv_fields.get("precision_tolerances") or "((0.001,0.001),)"
    )
    count = len(values) // 2
    metrics = []
    for i in range(count):
        # pre_compare has decoded carriers and normalized each difference by max(abs(a), abs(b)).
        error = np.asarray(values[i], np.float32)
        rtol, ptol = tolerances[min(i, len(tolerances) - 1)]
        bad = int(np.count_nonzero(np.abs(error) > (0.0 if i == 1 else rtol)))
        finite = bool(np.isfinite(error).all())
        limit = 0 if i == 1 else ptol * error.size
        metrics.append(
            {
                "pass": finite and bad <= limit,
                "bad_elements": bad,
                "elements": int(error.size),
                "rtol": 0.0 if i == 1 else rtol,
                "ptol": 0.0 if i == 1 else ptol,
            }
        )
    return {
        "pass": all(item["pass"] for item in metrics),
        "precision": min(
            100 * (1 - item["bad_elements"] / max(1, item["elements"]))
            for item in metrics
        ),
        "metrics": {"outputs": metrics},
    }


class E2eSpec:
    compare = staticmethod(compare_quantized)
    tolerance = {
        name: {"standard": "isclose"}
        for name in ("float4_e2m1", "float4_e1m2", "float8_e4m3fn")
    }

    pre_compare = staticmethod(pre_compare)

    @staticmethod
    def customize_inputs(
        x,
        weight,
        weight_scale,
        x_scale,
        group_list,
        smooth_scale=None,
        weight_assist_matrix=None,
        bias=None,
        *,
        ttk_kind,
        ttk_group_list,
        group_list_type=0,
        ttk_seed=1,
        **kwargs,
    ):
        prepare(
            x,
            weight,
            x_scale,
            weight_scale,
            group_list,
            smooth_scale,
            ttk_kind,
            ttk_group_list,
            group_list_type,
            ttk_seed,
            True,
        )

    @staticmethod
    def golden(
        x,
        weight,
        weight_scale,
        x_scale,
        group_list,
        smooth_scale=None,
        weight_assist_matrix=None,
        bias=None,
        *,
        ttk_kind,
        ttk_transpose=False,
        group_list_type=0,
        clamp_limit=7.0,
        glu_alpha=1.702,
        glu_bias=1.0,
        scale_alg=0,
        **kwargs,
    ):
        xd = kwargs.get(
            "ttk_x_dtype", "float4_e2m1" if ttk_kind == "a4w4" else "float8_e4m3fn"
        )
        wd = kwargs.get(
            "ttk_weight_dtype", "float8_e4m3fn" if ttk_kind == "a8w8" else "float4_e2m1"
        )
        yd = kwargs.get("ttk_output_dtype", "float8_e4m3fn")
        a = numeric(x, xd)
        multi = kwargs.get("ttk_multi", False)
        weights = [numeric(v, wd) for v in weight]
        scales = [numeric(v, "float8_e8m0") for v in weight_scale]
        w = np.stack(weights) if multi else weights[0]
        ws = np.stack(scales) if multi else scales[0]
        if ttk_transpose:
            w, ws = w.swapaxes(-1, -2), ws.swapaxes(-3, -2)
        values = compute(
            a,
            w,
            numeric(x_scale, "float8_e8m0"),
            ws,
            group_indices(group_list),
            None if smooth_scale is None else numeric(smooth_scale),
            ttk_kind,
            group_list_type,
            clamp_limit,
            glu_alpha,
            glu_bias,
            scale_alg,
            yd,
        )
        return values

    @staticmethod
    def npu_preprocess(
        x,
        weight,
        weight_scale,
        x_scale,
        group_list,
        smooth_scale=None,
        weight_assist_matrix=None,
        bias=None,
        *,
        ttk_kind,
        ttk_transpose=False,
        **kwargs,
    ):
        import torch_npu

        for i in range(len(weight)):
            if ttk_kind == "a8w8":
                weight[i] = torch_npu.npu_format_cast(
                    weight[i], 29, customize_dtype=torch.float8_e4m3fn
                )
            else:
                weight[i] = torch_npu.npu_format_cast(weight[i], 29)
            if ttk_transpose:
                weight[i] = weight[i].transpose(-1, -2)
                weight_scale[i] = weight_scale[i].transpose(-3, -2)


class AclnnSpec:
    compare = staticmethod(compare_quantized)
    tolerance = E2eSpec.tolerance

    pre_compare = staticmethod(pre_compare)

    @staticmethod
    def customize_inputs(
        x,
        weight,
        weightScale,
        weightAssistMatrix,
        bias,
        xScale,
        smoothScale,
        groupList,
        dequantMode,
        dequantDtype,
        quantMode,
        groupListType,
        tuningConfigOptional,
        swigluMode,
        clampLimit,
        gluAlpha,
        gluBias,
        roundMode,
        scaleAlg,
        dstTypeMax,
        output,
        outputScale,
        *,
        ttk_kind,
        ttk_group_list,
        ttk_seed=1,
        **kwargs,
    ):
        prepare(
            x,
            weight,
            xScale,
            weightScale,
            groupList,
            smoothScale,
            ttk_kind,
            ttk_group_list,
            groupListType,
            ttk_seed,
            False,
        )

    @staticmethod
    def golden(
        x,
        weight,
        weightScale,
        weightAssistMatrix,
        bias,
        xScale,
        smoothScale,
        groupList,
        dequantMode,
        dequantDtype,
        quantMode,
        groupListType,
        tuningConfigOptional,
        swigluMode,
        clampLimit,
        gluAlpha,
        gluBias,
        roundMode,
        scaleAlg,
        dstTypeMax,
        output,
        outputScale,
        *,
        ttk_kind,
        **kwargs,
    ):
        multi = kwargs.get("ttk_multi", False)
        trans = _CODEC["is_transposed"](one(weight))
        xd = kwargs.get(
            "ttk_x_dtype", "float4_e2m1" if ttk_kind == "a4w4" else "float8_e4m3fn"
        )
        wd = kwargs.get(
            "ttk_weight_dtype", "float8_e4m3fn" if ttk_kind == "a8w8" else "float4_e2m1"
        )
        yd = kwargs.get("ttk_output_dtype", "float8_e4m3fn")
        a = numeric(x, xd)
        # Logical semantic views have N/2 columns even for packed FP4 outputs.
        logical_n = one(weight).shape[-1]
        if multi:
            w = np.stack(
                _CODEC["_weights"](
                    weight,
                    wd,
                    trans,
                    32 if ttk_kind == "a8w8" else 64,
                    "",
                    a.shape[-1],
                    logical_n,
                )
            ).astype(np.float32)
        else:
            w = _CODEC["_weights"](
                weight,
                wd,
                trans,
                32 if ttk_kind == "a8w8" else 64,
                "",
                a.shape[-1],
                logical_n,
            )[0].astype(np.float32)
        ws = (
            np.stack([numeric(v, "float8_e8m0") for v in weightScale])
            if multi
            else numeric(one(weightScale), "float8_e8m0")
        )
        return compute(
            a,
            w,
            numeric(xScale, "float8_e8m0"),
            ws,
            group_indices(groupList),
            None if smoothScale is None else numeric(smoothScale),
            ttk_kind,
            groupListType,
            clampLimit,
            gluAlpha,
            gluBias,
            scaleAlg,
            yd,
        )


class KernelSpec:
    compare = staticmethod(compare_quantized)
    tolerance = E2eSpec.tolerance

    pre_compare = staticmethod(pre_compare)

    @staticmethod
    def customize_inputs(
        *args, ttk_kind, ttk_group_list, ttk_seed=1, group_list_type=0, **kwargs
    ):
        smooth = args[7] if len(args) == 8 else None
        prepare(
            args[0],
            args[3],
            args[1],
            args[4],
            args[2],
            smooth,
            ttk_kind,
            ttk_group_list,
            group_list_type,
            ttk_seed,
            False,
        )
        return args

    @staticmethod
    def golden(
        *args,
        ttk_kind,
        input_ori_shapes,
        transpose_weight=False,
        group_list_type=0,
        clamp_limit=7.0,
        glu_alpha=1.702,
        glu_bias=1.0,
        scale_alg=0,
        **kwargs,
    ):
        src = one(input_ori_shapes[3])
        multi = kwargs.get("ttk_multi", False)
        xd = kwargs.get(
            "ttk_x_dtype", "float4_e2m1" if ttk_kind == "a4w4" else "float8_e4m3fn"
        )
        wd = kwargs.get(
            "ttk_weight_dtype", "float8_e4m3fn" if ttk_kind == "a8w8" else "float4_e2m1"
        )
        yd = kwargs.get("ttk_output_dtype", "float8_e4m3fn")
        k, n = (src[-1], src[-2]) if transpose_weight else (src[-2], src[-1])
        e = len(args[3]) if multi else src[0]
        if multi:
            matrices = []
            for tensor in args[3]:
                dense = _CODEC["_nd"](
                    numeric(tensor, wd),
                    "FRACTAL_NZ",
                    (n, k) if transpose_weight else (k, n),
                )
                matrices.append(dense.swapaxes(-1, -2) if transpose_weight else dense)
            w = np.stack(matrices).astype(np.float32)
        else:
            w = _SHARED["matrix"](
                args[3], "FRACTAL_NZ", transpose_weight, (e, k, n), wd
            ).astype(np.float32)
        ws = np.stack([numeric(v) for v in args[4]]) if multi else numeric(one(args[4]))
        if transpose_weight:
            ws = ws.swapaxes(-3, -2)
        values = compute(
            numeric(args[0], xd),
            w,
            numeric(args[1]),
            ws,
            group_indices(args[2]),
            None if len(args) == 6 or args[7] is None else numeric(args[7]),
            ttk_kind,
            group_list_type,
            clamp_limit,
            glu_alpha,
            glu_bias,
            scale_alg,
            yd,
        )
        return values


def make_dispatch(base, route):
    """Select the V3 MX spec for MX cases and delegate the other cases."""
    target = {"e2e": E2eSpec, "aclnn": AclnnSpec, "kernel": KernelSpec}[route]
    mx_kinds = ("a8w8", "a8w4", "a4w4")

    def select_hook(name):
        def hook(*args, **kwargs):
            owner = target if kwargs.get("ttk_kind") in mx_kinds else base
            fn = getattr(owner, name, None)
            return None if fn is None else fn(*args, **kwargs)

        return staticmethod(hook)

    def compare_hook(*values):
        fn = getattr(base, "pre_compare", None)
        return values if fn is None else fn(*values)

    members = {name: select_hook(name) for name in ("golden", "customize_inputs")}
    members["pre_compare"] = staticmethod(compare_hook)

    def custom_compare(*values, compare_context):
        if compare_context.attributes.get("ttk_kind") not in mx_kinds:
            fn = getattr(base, "compare", None)
            return None if fn is None else fn(*values, compare_context=compare_context)
        attrs = dict(compare_context.attributes)
        groups = attrs.get("ttk_group_list")
        if groups is None:
            groups = attrs.get("ttk_reference", {}).get("counts")
        valid_rows = None if groups is None else int(np.sum(groups))
        return compare_quantized(
            *pre_compare(*values, valid_rows=valid_rows),
            compare_context=compare_context,
        )

    members["compare"] = staticmethod(custom_compare)
    if route == "e2e":
        members["npu_preprocess"] = select_hook("npu_preprocess")
    return type("Mxa4w4DispatchSpec", (base,), members)
