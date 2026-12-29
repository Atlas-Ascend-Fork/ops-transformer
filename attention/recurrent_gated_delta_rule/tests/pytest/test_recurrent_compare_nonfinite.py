#!/usr/bin/env python3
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

"""CPU-only regression for issue #6066 (RecurrentGatedDeltaRule TTK comparator).

A mismatched element that is NaN/Inf on either side must fail the comparison outright
instead of being tolerated by the 0.5% pass-rate policy. Matching NaN/Inf pairs and the
finite-value error policy keep their existing behaviour.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

# tests/pytest/<this file> -> tests/assets/impl/compare.py
COMPARE_PY = Path(__file__).resolve().parents[1] / "assets/impl/compare.py"


@pytest.fixture(scope="module")
def compare():
    spec = importlib.util.spec_from_file_location("compare_under_test", COMPARE_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# (golden value, actual value); None keeps the finite value.
NONFINITE_MISMATCHES = [
    (None, np.inf),
    (None, -np.inf),
    (None, np.nan),
    (np.inf, None),
    (-np.inf, None),
    (np.nan, None),
    (np.nan, np.inf),
    (np.inf, -np.inf),
]


@pytest.mark.parametrize(
    "golden_value, actual_value",
    NONFINITE_MISMATCHES,
    ids=[
        "golden_finite_vs_posinf",
        "golden_finite_vs_neginf",
        "golden_finite_vs_nan",
        "golden_posinf_vs_finite",
        "golden_neginf_vs_finite",
        "golden_nan_vs_finite",
        "golden_nan_vs_posinf",
        "golden_posinf_vs_neginf",
    ],
)
def test_sparse_nonfinite_mismatch_fails(compare, golden_value, actual_value):
    golden = np.ones(1000, dtype=np.float32)
    actual = golden.copy()
    if golden_value is not None:
        golden[17] = golden_value
    if actual_value is not None:
        actual[17] = actual_value
    assert compare.numerical_compare(actual, golden)["pass"] is False


def test_matching_nonfinite_values_keep_equal_nan_policy(compare):
    data = np.array([1.0, np.inf, -np.inf, np.nan], dtype=np.float32)
    assert compare.numerical_compare(data.copy(), data)["pass"] is True


def test_finite_error_ratio_policy_is_unchanged(compare):
    golden = np.ones(1000, dtype=np.float32)
    actual = golden.copy()
    actual[17] = 100.0  # a single finite error stays within the 0.5% tolerance
    assert compare.numerical_compare(actual, golden)["pass"] is True
