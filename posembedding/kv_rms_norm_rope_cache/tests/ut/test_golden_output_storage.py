# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Promote keeps KV's declared output type at both Golden entry points."""

import importlib.util
import unittest
from pathlib import Path

import ml_dtypes
import numpy as np


spec = importlib.util.spec_from_file_location(
    "kv_golden", Path(__file__).resolve().parents[1] / "assets/golden.py"
)
kv_golden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kv_golden)


class TestGoldenOutputStorage(unittest.TestCase):
    def test_promoted_kv_outputs(self):
        kv = np.array([[[[3, 4, 2, 1]]]], dtype=np.float32)
        gamma = np.array([1, 1], dtype=np.float32)
        cos = np.ones((1, 1, 1, 2), dtype=np.float32)
        sin = np.zeros_like(cos)
        index = np.array([0], dtype=np.int64)
        cache = np.zeros_like(cos)
        inputs = (kv, gamma, cos, sin, index, cache, cache.copy())
        for declared_type in (np.float16, ml_dtypes.bfloat16):
            dtype = np.dtype(declared_type)
            reference_rms = (np.array([3, 4]) / np.sqrt(12.5 + 1e-5)).astype(dtype)
            for route in ("kernel", "aclnn"):
                with self.subTest(dtype=dtype, route=route):
                    if route == "kernel":
                        outputs = kv_golden.kv_rms_norm_rope_cache_golden(
                            *inputs,
                            is_output_kv=True,
                            golden_mode="Promote",
                            original_output_dtypes=[dtype] * 4,
                        )
                    else:
                        outputs = kv_golden.AclnnKvRmsNormRopeCacheTestSpec.golden(
                            *inputs,
                            is_output_kv=True,
                            golden_mode="Promote",
                            original_tensor_dtypes=[dtype] * 4
                            + [np.int64, dtype, dtype],
                        )
                    self.assertEqual(outputs[2].dtype, dtype)
                    self.assertEqual(outputs[3].dtype, dtype)
                    np.testing.assert_array_equal(
                        outputs[2].ravel(), np.array([2, 1], dtype=dtype)
                    )
                    np.testing.assert_array_equal(outputs[3].ravel(), reference_rms)
