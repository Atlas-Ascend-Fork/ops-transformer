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

"""Na3dVarlen 单算子精度测试。

默认只跑 tier == "ci" 的小规模用例；设 NA3D_VARLEN_FULL=1 追加 full 档生产形状；
设 NA3D_VARLEN_MANUAL=1 连 manual 档（token 数最大的上边界，CPU golden 小时级）一起跑。

    cd tests/pytest && bash test_run.sh single
    NA3D_VARLEN_FULL=1 bash test_run.sh single
    NA3D_VARLEN_MANUAL=1 bash test_run.sh single
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import na3d_varlen_aclnn as op  # noqa: E402
import na3d_varlen_golden as golden_lib  # noqa: E402
import result_compare_method as compare  # noqa: E402
from na3d_varlen_paramset import ENABLED_PARAMS  # noqa: E402

RUN_FULL = os.getenv("NA3D_VARLEN_FULL") == "1"
RUN_MANUAL = os.getenv("NA3D_VARLEN_MANUAL") == "1"


def _selected():
    """ci 档默认；NA3D_VARLEN_FULL=1 叠加 full 档；NA3D_VARLEN_MANUAL=1 全跑。"""
    if RUN_MANUAL:
        return list(ENABLED_PARAMS)
    if RUN_FULL:
        return [p for p in ENABLED_PARAMS if p["tier"] in ("ci", "full")]
    return [p for p in ENABLED_PARAMS if p["tier"] == "ci"]


CASES = _selected()


def _make_inputs(case):
    dtype = getattr(torch, case["dtype"])
    tokens = sum(t * h * w for t, h, w in case["sample_shapes"])
    gen = torch.Generator(device="cpu").manual_seed(int(case["seed"]))
    # 与 fixture 生成口径一致：fp32 正态采样后按 dtype 收窄
    q = torch.randn(
        tokens, case["heads"], case["dim"], generator=gen, dtype=torch.float32
    ).to(dtype)
    k = torch.randn(
        tokens, case["heads"], case["dim"], generator=gen, dtype=torch.float32
    ).to(dtype)
    v = torch.randn(
        tokens, case["heads"], case["dim"], generator=gen, dtype=torch.float32
    ).to(dtype)
    return q, k, v


@pytest.mark.ci
@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_na3d_varlen(case):
    torch.npu.set_device(0)
    q, k, v = _make_inputs(case)

    out = op.forward(
        q.npu(),
        k.npu(),
        v.npu(),
        case["sample_shapes"],
        case["kernel"],
        case["causal"],
        case["scale"],
    )
    actual = out.cpu()

    expect = golden_lib.na3d_varlen_golden(
        q, k, v, case["sample_shapes"], case["kernel"], case["causal"], case["scale"]
    )

    result = compare.check_result(actual, expect, getattr(torch, case["dtype"]))
    print(
        "\n[%s] matched_ratio=%.6f max_abs=%.6f limit=%.6f rel_rms=%.3e"
        % (
            case["name"],
            result["matched_ratio"],
            result["max_abs_error"],
            result["max_abs_error_limit"],
            result["rel_rms"],
        )
    )

    assert result["matched_ratio"] >= compare.REQUIRED_MATCHED_RATIO, (
        "%s: matched_ratio %.6f < %.2f"
        % (case["name"], result["matched_ratio"], compare.REQUIRED_MATCHED_RATIO)
    )
    assert result["max_abs_error"] <= result["max_abs_error_limit"], (
        "%s: max_abs %.6f > limit %.6f"
        % (case["name"], result["max_abs_error"], result["max_abs_error_limit"])
    )
