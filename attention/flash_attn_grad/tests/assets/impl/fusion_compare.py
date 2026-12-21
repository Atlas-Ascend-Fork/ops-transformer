# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Three-way FAG comparison with native and FusionOp-compatible policies."""

import logging
import torch

from . import fusionop_enabled

POLICY = "fag_fusion_l2_abs_no_floor_v1"
FUSIONOP_POLICY = "fag_fusionop_l2_abs_npu_v1"
LEVELS = {0: (10.0, 2.0, 2.0), 1: (5.0, 1.5, 1.5), 2: (2.0, 1.2, 1.2)}


def current_policy():
    return FUSIONOP_POLICY if fusionop_enabled() else POLICY


def _standard(golden, actual, dtype):
    """FusionOp data_compare, reported separately from the three-way verdict."""
    tol = {torch.float16: 0.001, torch.bfloat16: 0.004, torch.float32: 1e-6}[dtype]
    g, a = golden.float(), actual.float()
    diff = (g - a).abs()
    minimum = (2.0**-126 if dtype == torch.float32 else 2.0**-14) / tol
    denom = torch.maximum(g.abs(), a.abs()).clamp_min_(minimum) + 1e-9
    error = torch.where(diff < tol, diff, diff / denom)
    finite = torch.isfinite(g) & torch.isfinite(a)
    same = (g == a) | (g.isnan() & a.isnan())
    invalid = (~finite & ~same) | (finite & ~error.isfinite())
    bad = (finite & (error > tol)) | invalid
    count = int(bad.sum())
    # data_compare uses the same limit for point errors and maximum error.
    # Thus even one over-limit point fails regardless of the percentage gate.
    return {
        "status": "Failed" if count else "Pass",
        "fulfill_percent": (g.numel() - count) / g.numel() * 100.0,
        "max_error": None if invalid.any() else float(error.masked_fill(~bad, 0).max()),
    }


def _status(actual, reference, factor):
    if actual > factor * reference:
        return "error"
    return "pass" if actual < reference else "warning"


def _ratio(actual, reference):
    # Diagnostic only. Never divide by zero and never insert a tolerance floor.
    if reference == 0:
        return 0.0 if actual == 0 else "+inf"
    return actual / reference


@torch.no_grad()
def compare_with_metrics(cpu_tensor, npu_tensor, gpu_tensor, level=2):
    if level not in LEVELS:
        raise ValueError(f"unsupported comparison level: {level}")
    if cpu_tensor.shape != npu_tensor.shape or gpu_tensor.shape != npu_tensor.shape:
        raise ValueError("comparison requires matching shapes")
    if gpu_tensor.dtype != npu_tensor.dtype:
        raise ValueError("low-precision reference dtype must match actual dtype")
    if not cpu_tensor.numel():
        raise ValueError("empty outputs must be handled by the comparison adapter")
    actual_dtype = npu_tensor.dtype
    if actual_dtype == torch.bfloat16:
        threshold, atol = 2.0**-8, 2.0**-16
    elif actual_dtype == torch.float16:
        threshold, atol = 2.0**-11, 2.0**-16
    elif actual_dtype == torch.float32:
        threshold, atol = 2.0**-14, 2.0**-30
    else:
        raise ValueError(f"unsupported actual dtype: {actual_dtype}")
    fusionop = fusionop_enabled()
    g = cpu_tensor.detach().cpu().flatten()
    # flash_attn.py compares dq/dk/dv against FP32 and dsink against FP64.
    if fusionop and actual_dtype != torch.float32:
        g = g.float()
    else:
        g = g.double()
    a = npu_tensor.detach().cpu().flatten().to(g.dtype)
    r = gpu_tensor.detach().cpu().flatten().to(g.dtype)
    gd = g.to(actual_dtype)
    finite = torch.isfinite(gd) & torch.isfinite(a) & torch.isfinite(r)
    special = {}
    for name, predicate in (
        ("negative_inf", torch.isneginf),
        ("inf", torch.isinf),
        ("nan", torch.isnan),
    ):
        # Retain reference SFAG masks; isinf intentionally includes both signs.
        gm, am, rm = predicate(gd), predicate(a), predicate(r)
        special[name] = int(((am != gm) & ~(gm & rm)).sum().item())
    statuses = {"infnan": "pass" if not any(special.values()) else "error"}
    # Always classify by magnitude. FusionOp includes the threshold itself.
    magnitude = g.abs()
    small = finite & ((magnitude <= threshold) if fusionop else (magnitude < threshold))
    normal = finite & ~small
    small_a = int(((a[small] - g[small]).abs() > atol).sum().item())
    small_r = int(((r[small] - g[small]).abs() > atol).sum().item())
    statuses["smallvalue"] = _status(small_a, max(small_r, 1), 2)

    normal_count = int(normal.sum())

    def normal_metrics(value):
        if not normal_count:
            return (0.0, 0.0, 0.0)
        if fusionop:
            # Preserve the reduction order of the full, zero-masked tensors.
            diff = (value.double() - g.double()).abs().masked_fill_(~normal, 0)
            re = (diff / (g.double().abs() + 1e-7)).masked_fill_(~normal, 0)
            return (
                float(re.max()),
                float(re.sum() / normal_count),
                float((diff.square().sum() / normal_count).sqrt()),
            )
        diff = (value[normal] - g[normal]).abs()
        re = diff / (g[normal].abs() + 1e-7)
        return (float(re.max()), float(re.mean()), float(diff.square().mean().sqrt()))

    am, rm = normal_metrics(a), normal_metrics(r)
    names = ("max_re", "avg_re", "rmse")
    for name, av, rv, factor in zip(names, am, rm, LEVELS[level]):
        statuses[name] = _status(av, rv, factor)

    def meets_level(av, rv, factor):
        # Only the FusionOp display level has a floor. _status never does.
        if fusionop:
            return av / max(rv, atol) <= factor
        return av <= factor * rv

    satisfied = [
        n
        for n, factors in LEVELS.items()
        if all(meets_level(av, rv, factor) for av, rv, factor in zip(am, rm, factors))
    ]
    if statuses["infnan"] == "error" or (
        fusionop and statuses["smallvalue"] == "error"
    ):
        satisfied = []
    statuses["satisfy_level"] = f"L{max(satisfied)}" if satisfied else "error"

    def bias(value):
        count = ((value > g).sum() - (value < g).sum()).abs()
        return float(count.float() / g.numel()) if fusionop else int(count) / g.numel()

    eb_a, eb_r = bias(a), bias(r)
    statuses["eb"] = _status(eb_a, eb_r, 2)
    metrics = {
        "policy": current_policy(),
        "level": f"L{level}",
        "actual_dtype": str(actual_dtype),
        "eps": 1e-7,
        "small_value_threshold": threshold,
        "small_value_atol": atol,
        "normal_count": normal_count,
        "small_count": int(small.sum()),
        "total_count": g.numel(),
        "small_error_count_npu": small_a,
        "small_error_count_reference": small_r,
        "infnan_error_counts": special,
        "eb_npu": eb_a,
        "eb_reference": eb_r,
        "normal_gate": "npu <= factor * reference; no denominator floor",
    }
    if fusionop:
        metrics["standard"] = _standard(g, a, actual_dtype)
        metrics["small_value_rule"] = "abs(golden) <= threshold"
        metrics["comparison_golden_dtype"] = str(g.dtype)
        metrics["small_error_count_reference_gate"] = max(small_r, 1)
        abs_error = (a.double() - g.double()).abs()
        abs_error = abs_error[abs_error.isfinite()]
        metrics["max_abs_npu"] = float(abs_error.max()) if abs_error.numel() else None
        metrics["mean_abs_npu"] = float(abs_error.mean()) if abs_error.numel() else None
    for name, av, rv in zip(names, am, rm):
        metrics[name + "_npu"] = av
        metrics[name + "_reference"] = rv
        metrics[name + "_ratio"] = _ratio(av, rv)
    metrics["statuses"] = statuses
    logging.getLogger(__name__).info("FAG comparison %s", metrics)
    return statuses, metrics


def check_with_gpu_compare_standard(cpu_tensor, npu_tensor, gpu_tensor, level=2):
    """The historical gpu_tensor argument carries the selected benchmark."""
    return compare_with_metrics(cpu_tensor, npu_tensor, gpu_tensor, level)[0]
