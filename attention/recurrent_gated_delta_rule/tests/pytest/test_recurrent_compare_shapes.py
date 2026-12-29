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

"""Host-side shape-check regression for the RecurrentGatedDeltaRule TTK comparator.

The comparator (``attention/recurrent_gated_delta_rule/tests/assets/impl/compare.py``)
must reject NPU outputs whose original shape differs from the golden shape, even
when both flatten to the same number of elements (including zero). These checks
are CPU-only and do not validate NPU execution.

Run from the repository root: python3 -m pytest attention/recurrent_gated_delta_rule/tests/pytest/test_recurrent_compare_shapes.py -q
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

# Paths are relative to the operator tests/ directory (tests/pytest/<this file> -> tests/)
COMPARE_PY = "assets/impl/compare.py"


def load_module(relative):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "host_module_under_test", root / relative
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("as_tensor", [False, True])
def test_equal_element_count_does_not_hide_output_shape(as_tensor):
    module = load_module(COMPARE_PY)
    golden = np.arange(4, dtype=np.float32).reshape(2, 2)
    actual = golden.reshape(4)
    if as_tensor:
        actual, golden = torch.from_numpy(actual), torch.from_numpy(golden)
    result = module.numerical_compare(actual, golden)
    assert result["pass"] is False
    assert result["precision"] == "shape_mismatch"


def test_empty_output_retains_shape_contract():
    module = load_module(COMPARE_PY)
    result = module.numerical_compare(np.empty((0, 3)), np.empty((0, 2)))
    assert result["pass"] is False
    assert result["precision"] == "shape_mismatch"


def test_matching_shapes_and_values_still_pass():
    module = load_module(COMPARE_PY)
    data = np.arange(4, dtype=np.float32).reshape(2, 2)
    assert module.numerical_compare(data.copy(), data)["pass"] is True
