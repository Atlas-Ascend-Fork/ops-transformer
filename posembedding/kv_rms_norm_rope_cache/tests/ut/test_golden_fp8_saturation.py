# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check FP8 cache conversion against the default saturating Reg::Cast."""

import importlib.util
import unittest
from pathlib import Path

import torch


spec = importlib.util.spec_from_file_location(
    "kv_golden", Path(__file__).resolve().parents[1] / "assets/golden.py"
)
kv_golden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kv_golden)


class TestGoldenFp8Saturation(unittest.TestCase):
    def test_special_values_and_finite_limits(self):
        for name, limit in (("float8_e4m3fn", 448.0), ("float8_e5m2", 57344.0)):
            with self.subTest(dtype=name):
                values = torch.tensor(
                    [float("nan"), float("inf"), -float("inf"), -0.0, 1.0, 2 * limit]
                )
                expected = torch.tensor([0.0, limit, -limit, -0.0, 1.0, limit])
                result = kv_golden._quantize(values, torch.ones(1), None, name)
                expected = expected.to(getattr(torch, name))
                self.assertTrue(
                    torch.equal(result.view(torch.uint8), expected.view(torch.uint8))
                )
