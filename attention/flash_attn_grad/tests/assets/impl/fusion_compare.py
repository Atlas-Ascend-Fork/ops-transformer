# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""SFAG Fusion comparison adapted to the explicitly agreed FAG policy.

Changes: abs(golden) < threshold; the boundary belongs to normal values;
displayed levels use the same multiplication gates as the verdict (no floor).
The SFAG special-value masks, EB gate and warning semantics are retained.
The third argument is a CPU low-precision reference, NOT a measured GPU result.
"""

import logging
import torch

POLICY = "fag_fusion_l2_abs_no_floor_v1"
LEVELS = {0: (10.0, 2.0, 2.0), 1: (5.0, 1.5, 1.5), 2: (2.0, 1.2, 1.2)}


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
    g = cpu_tensor.detach().cpu().flatten().double()
    a = npu_tensor.detach().cpu().flatten().double()
    r = gpu_tensor.detach().cpu().flatten().double()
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
    small = finite & (g.abs() < threshold)
    normal = finite & (g.abs() >= threshold)
    small_a = int(((a[small] - g[small]).abs() > atol).sum().item())
    small_r = int(((r[small] - g[small]).abs() > atol).sum().item())
    statuses["smallvalue"] = _status(small_a, max(small_r, 1), 2)

    def normal_metrics(value):
        if not bool(normal.any()):
            return (0.0, 0.0, 0.0)
        diff = (value[normal] - g[normal]).abs()
        re = diff / (g[normal].abs() + 1e-7)
        return (float(re.max()), float(re.mean()), float(diff.square().mean().sqrt()))

    am, rm = normal_metrics(a), normal_metrics(r)
    names = ("max_re", "avg_re", "rmse")
    for name, av, rv, factor in zip(names, am, rm, LEVELS[level]):
        statuses[name] = _status(av, rv, factor)
    satisfied = [
        n
        for n, factors in LEVELS.items()
        if all(av <= factor * rv for av, rv, factor in zip(am, rm, factors))
    ]
    statuses["satisfy_level"] = (
        f"L{max(satisfied)}" if satisfied and statuses["infnan"] == "pass" else "error"
    )
    eb_a = abs(int((a > g).sum()) - int((a < g).sum())) / g.numel()
    eb_r = abs(int((r > g).sum()) - int((r < g).sum())) / g.numel()
    statuses["eb"] = _status(eb_a, eb_r, 2)
    metrics = {
        "policy": POLICY,
        "level": f"L{level}",
        "actual_dtype": str(actual_dtype),
        "eps": 1e-7,
        "small_value_threshold": threshold,
        "small_value_atol": atol,
        "normal_count": int(normal.sum()),
        "small_count": int(small.sum()),
        "total_count": g.numel(),
        "small_error_count_npu": small_a,
        "small_error_count_reference": small_r,
        "infnan_error_counts": special,
        "eb_npu": eb_a,
        "eb_reference": eb_r,
        "normal_gate": "npu <= factor * reference; no denominator floor",
    }
    for name, av, rv in zip(names, am, rm):
        metrics[name + "_npu"] = av
        metrics[name + "_reference"] = rv
        metrics[name + "_ratio"] = _ratio(av, rv)
    metrics["statuses"] = statuses
    logging.getLogger(__name__).info("FAG comparison %s", metrics)
    return statuses, metrics


def check_with_gpu_compare_standard(cpu_tensor, npu_tensor, gpu_tensor, level=2):
    """Compatibility name inherited from SFAG; gpu_tensor is the CPU baseline."""
    return compare_with_metrics(cpu_tensor, npu_tensor, gpu_tensor, level)[0]
