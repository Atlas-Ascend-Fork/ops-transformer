#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""HiFloat4 encoding and scatter regressions for the kernel and ACLNN V2 references."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import ml_dtypes


def load_golden(name):
    path = Path(__file__).resolve().parents[2] / "assets" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.IndexerQuantCacheTestSpec.golden


KERNEL = load_golden("golden")
ACLNN = load_golden("golden_v2")


class TestHiFloat4(unittest.TestCase):
    def test_thresholds_and_scatter(self):
        # Ea=1. Eb compares every eight values and Ec compares every four values.
        # The negative value in the high nibble also checks packing order.
        for dtype in (np.float16, ml_dtypes.bfloat16):
            x = np.zeros((2, 64), dtype=dtype)
            x[0, [0, 8, 9, 16]] = [7, 3.75, -3.75, 1.875]
            x[1] = 1
            cache = np.full((2, 2, 1, 40), 0x5A, np.uint8)
            scale = np.full((2, 2, 1, 2), 1, np.float32)
            slots = np.array([2, -1], np.int32)
            for alg in (None, 0, 1):
                expected = cache.copy()
                expected[1, 0, 0, :32] = 0
                expected[1, 0, 0, [0, 4, 8]] = [7, 0xC4, 4] if alg else [7, 0xF7, 7]
                flags = [192, 3, 21, 0] if alg else [192, 1, 5, 0]
                scale_bits = scale.copy().view(np.uint8)
                scale_bits[1, 0, 0, :4] = flags
                for reference in (KERNEL, ACLNN):
                    attrs = {} if alg is None else {"scaleAlg": alg}
                    data, scales = reference(
                        cache, scale, x, slots, quantMode=4, **attrs
                    )
                    np.testing.assert_array_equal(data, expected)
                    np.testing.assert_array_equal(scales.view(np.uint8), scale_bits)

    def test_multi_group_and_signed_zero(self):
        x = np.zeros((1, 128), np.float16)
        x[0, [0, 1, 8, 16]] = [672, -0.0, 360, 180]
        for reference in (KERNEL, ACLNN):
            data, scales = reference(
                np.zeros((1, 1, 1, 64), np.uint8),
                np.zeros((1, 1, 1, 2), np.float32),
                x,
                np.array([0], np.int32),
                quant_mode=4,
                scale_alg=1,
            )
            expected = np.zeros(64, np.uint8)
            expected[[0, 4, 8]] = [0x87, 4, 4]
            np.testing.assert_array_equal(data.ravel(), expected)
            np.testing.assert_array_equal(
                scales.view(np.uint8).ravel(), [218, 3, 21, 0, 0, 0, 0, 0]
            )

    def test_zero_and_subminimum_scales(self):
        # E6M2 code 0x00 decodes to 2^-48. The second row also checks its reciprocal.
        for dtype in (np.float16, ml_dtypes.bfloat16):
            x = np.zeros((2, 64), dtype=dtype)
            expected = np.zeros((2, 32), np.uint8)
            if dtype == ml_dtypes.bfloat16:
                x[1, 0] = 2.0**-48
                expected[1, 0] = 4  # 2^-48 * 2^48 = 1.0 in E1M2
            for alg in (0, 1):
                for reference in (KERNEL, ACLNN):
                    data, scales = reference(
                        np.full((1, 2, 1, 32), 0x55, np.uint8),
                        np.ones((1, 2, 1, 1), np.float32),
                        x,
                        np.array([0, 1], np.int32),
                        quant_mode=4,
                        scale_alg=alg,
                    )
                    np.testing.assert_array_equal(data.reshape(2, 32), expected)
                    np.testing.assert_array_equal(scales.view(np.uint8), 0)

    def test_invalid_attributes(self):
        for mode, alg, d in ((4, -1, 64), (4, 2, 64), (4, 1, 32), (2, 1, 64)):
            for reference in (KERNEL, ACLNN):
                with self.assertRaises(ValueError):
                    reference(
                        np.zeros((1, 1, 1, 32), np.uint8),
                        np.zeros((1, 1, 1, 1), np.float32),
                        np.ones((1, d), np.float16),
                        np.array([0], np.int32),
                        quant_mode=mode,
                        scale_alg=alg,
                    )


if __name__ == "__main__":
    unittest.main()
