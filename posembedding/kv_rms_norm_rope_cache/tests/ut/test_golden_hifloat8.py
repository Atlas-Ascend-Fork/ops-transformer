# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""HiFloat8 K/V caches preserve their storage encoding during scatter."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np


spec = importlib.util.spec_from_file_location(
    "kv_golden", Path(__file__).resolve().parents[1] / "assets/golden.py"
)
kv_golden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kv_golden)


@unittest.skipUnless(
    importlib.util.find_spec("en_dtypes"), "HiFloat8 storage requires en_dtypes"
)
class TestGoldenHiFloat8(unittest.TestCase):
    def test_mixed_cache_saturation_and_skipped_slot(self):
        from en_dtypes import hifloat8

        kv = np.array([[[[1, 1, 65536, -65536]]]], dtype=np.float32)
        gamma = np.ones(2, dtype=np.float32)
        cos = np.ones((1, 1, 1, 2), dtype=np.float32)
        sin = np.zeros_like(cos)
        index = np.array([1], dtype=np.int64)
        scale = np.ones(1, dtype=np.float32)
        for k_type, v_type in (
            (hifloat8, np.float32),
            (np.float32, hifloat8),
            (hifloat8, hifloat8),
        ):
            with self.subTest(k_type=k_type, v_type=v_type):
                k_cache = np.full((1, 1, 2, 2), 7, dtype=k_type)
                v_cache = np.full_like(k_cache, 8, dtype=v_type)
                outputs = kv_golden.kv_rms_norm_rope_cache_golden(
                    kv,
                    gamma,
                    cos,
                    sin,
                    index,
                    k_cache,
                    v_cache,
                    scale if k_type is hifloat8 else None,
                    scale if v_type is hifloat8 else None,
                    epsilon=0.0,
                )
                limit = 32768 if k_type is hifloat8 else 65536
                expected_k = np.array([7, 7, limit, -limit], dtype=k_type)
                expected_v = np.array([8, 8, 1, 1], dtype=v_type)
                for actual, expected in zip(outputs[:2], (expected_k, expected_v)):
                    self.assertEqual(actual.dtype, expected.dtype)
                    np.testing.assert_array_equal(
                        actual.ravel().view(np.uint8), expected.view(np.uint8)
                    )
