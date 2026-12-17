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

"""精度比对：生态算子开源精度标准（混合容差）。

标准：https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md

逐元素：|actual - golden| <= atol + rtol * |golden|
用例通过需同时满足：
    matched_ratio >= 0.99
    max_abs_error <= max(兜底值, 32 * ULP(golden 收窄到输出 dtype))
"""

import math

import torch

# dtype -> (rtol, atol, max_abs 兜底值, 显式尾数位数)
THRESHOLDS = {
    torch.float16: (2.0**-10, 2.0**-10, 1e-1, 10),
    torch.bfloat16: (2.0**-7, 2.0**-7, 1e-1, 7),
    torch.float32: (2.0**-13, 2.0**-13, 1e-2, 23),
}
REQUIRED_MATCHED_RATIO = 0.99


def ulp_at(value, explicit_bits):
    """value 所在 binade 的 ULP。"""
    v = abs(float(value))
    if v == 0.0 or not math.isfinite(v):
        return 0.0
    _, exponent = math.frexp(v)  # v = m * 2**e, 0.5 <= m < 1
    return 2.0 ** ((exponent - 1) - explicit_bits)


def check_result(actual, golden, dtype=None):
    """返回 dict(passed, matched_ratio, max_abs_error, max_abs_error_limit, rel_rms)。"""
    dtype = dtype or actual.dtype
    rtol, atol, floor, bits = THRESHOLDS[dtype]

    a = actual.detach().to("cpu", torch.float32).reshape(-1).to(torch.float64)
    g = golden.detach().to("cpu", torch.float32).reshape(-1).to(torch.float64)
    finite = torch.isfinite(a) & torch.isfinite(g)
    a, g = a[finite], g[finite]
    diff = (a - g).abs()

    if diff.numel() == 0:
        return dict(
            passed=False,
            matched_ratio=0.0,
            max_abs_error=float("inf"),
            max_abs_error_limit=floor,
            rel_rms=float("inf"),
            reason="no finite element to compare",
        )

    matched = diff <= atol + rtol * g.abs()
    ratio = float(matched.double().mean().item())

    max_abs = float(diff.max().item())
    idx = int(diff.argmax().item())
    narrowed = float(
        torch.tensor([float(g[idx].item())], dtype=torch.float64)
        .to(dtype)
        .to(torch.float64)
        .item()
    )
    limit = max(floor, 32.0 * ulp_at(narrowed, bits))

    denom = float(g.pow(2).sum().sqrt().item())
    rel_rms = float((diff.pow(2).sum().sqrt() / denom).item()) if denom > 0 else 0.0

    passed = (ratio >= REQUIRED_MATCHED_RATIO) and (max_abs <= limit)
    return dict(
        passed=bool(passed),
        matched_ratio=ratio,
        max_abs_error=max_abs,
        max_abs_error_limit=limit,
        rel_rms=rel_rms,
        rtol=rtol,
        atol=atol,
    )
