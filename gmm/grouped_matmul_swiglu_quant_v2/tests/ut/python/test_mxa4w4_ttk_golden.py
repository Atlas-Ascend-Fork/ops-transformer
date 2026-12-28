# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU contracts for the three quantized MXA4W4 output types."""

from pathlib import Path
from runpy import run_path
import unittest

import numpy as np
import torch

_REF = run_path(str(Path(__file__).resolve().parents[2] / "assets/gmmsq_reference.py"))


class TestMxa4w4TtkGolden(unittest.TestCase):
    def test_group_indices_preserve_int64_boundaries(self):
        expected = np.array([2**24 + 1, 2**53 + 1], np.int64)
        for value in (expected, torch.from_numpy(expected.copy())):
            actual = _REF["group_indices"](value)
            self.assertEqual(actual.dtype, np.int64)
            np.testing.assert_array_equal(actual, expected)

    def test_packed_nibble_order_and_semantic_dtype(self):
        raw = torch.tensor([[0x21, 0xFA]], dtype=torch.uint8)
        np.testing.assert_array_equal(
            _REF["numeric"](raw, "float4_e2m1"), [[0.5, 1, -1, -6]]
        )
        np.testing.assert_array_equal(
            _REF["numeric"](raw, "float4_e1m2"), [[0.25, 0.5, -0.5, -1.75]]
        )

    def test_quantized_outputs_both_directions(self):
        for trans in (False, True):
            for output_dtype in ("float4_e2m1", "float4_e1m2", "float8_e4m3fn"):
                for alg in (0, 1):
                    with self.subTest(trans=trans, output_dtype=output_dtype, alg=alg):
                        x = torch.full((3, 64), 0x22, dtype=torch.uint8)
                        w = torch.full((2, 128, 64), 0x22, dtype=torch.uint8)
                        ws = torch.full(
                            (2, 128, 2, 2) if trans else (2, 2, 128, 2),
                            127,
                            dtype=torch.uint8,
                        )
                        xs = torch.full((3, 2, 2), 127, dtype=torch.uint8)
                        y, scale = _REF["E2eSpec"].golden(
                            x,
                            [w],
                            [ws],
                            xs,
                            torch.tensor([0, 3]),
                            ttk_kind="a4w4",
                            group_list_type=1,
                            ttk_transpose=trans,
                            clamp_limit=3,
                            glu_alpha=0,
                            glu_bias=1,
                            scale_alg=alg,
                            ttk_output_dtype=output_dtype,
                        )
                        self.assertEqual(y.shape, (3, 64))
                        self.assertEqual(str(y.dtype), output_dtype)
                        self.assertEqual(scale.shape, (3, 1, 2))
                        self.assertEqual(str(scale.dtype), "float8_e8m0")
                        # a=6, scaleAlg=1: ceil(log2(6/R)); reference maxima are independent constants.
                        if alg == 1:
                            expected_scale = {
                                "float4_e2m1": 1,
                                "float4_e1m2": 4,
                                "float8_e4m3fn": 1 / 64,
                            }[output_dtype]
                            np.testing.assert_array_equal(
                                scale.astype(np.float32)[2], expected_scale
                            )

    def test_partial_group_coverage_with_smooth(self):
        from types import SimpleNamespace

        x = np.ones((4, 64), np.float32)
        w = np.ones((2, 64, 128), np.float32)
        xs = np.ones((4, 1, 2), np.float32)
        ws = np.ones((2, 1, 128, 2), np.float32)
        smooth = np.array([[0.5] * 64, [2.0] * 64], np.float32)
        for group_type, groups in ((0, [1, 2]), (1, [1, 1])):
            with self.subTest(group_type=group_type):
                y, scale = _REF["compute"](
                    x,
                    w,
                    xs,
                    ws,
                    groups,
                    smooth,
                    "a8w4",
                    group_type,
                    3.0,
                    0.0,
                    1.0,
                    0,
                )
                self.assertEqual(y.shape, (4, 64))
                context = SimpleNamespace(
                    attributes={"ttk_kind": "a8w4", "ttk_group_list": [1, 1]},
                    csv_fields={},
                )
                actual = y.astype(np.float32)
                actual[2:] = np.nan
                actual_scale = scale.astype(np.float32)
                actual_scale[2:] = np.nan
                base = type("Base", (), {})
                spec = _REF["make_dispatch"](base, "e2e")
                self.assertTrue(
                    spec.compare(
                        actual, actual_scale, y, scale, compare_context=context
                    )["pass"]
                )
                actual[0, 0] = np.nan
                with self.assertRaises(ValueError):
                    spec.compare(
                        actual, actual_scale, y, scale, compare_context=context
                    )

    def test_e1m2_cublas_maximum_boundary(self):
        quantize = _REF["_SHARED"]["quantize"]
        for maximum, expected_scale in ((1.75, 1), (1.765625, 2), (3.5, 2)):
            _, scales = quantize(
                np.full((1, 64), maximum, np.float32), "float4_e1m2", 1
            )
            np.testing.assert_array_equal(scales.astype(np.float32), expected_scale)

    def test_group_customization(self):
        x = torch.zeros((3, 64), dtype=torch.uint8)
        w = [torch.zeros((2, 128, 64), dtype=torch.uint8)]
        ws = [torch.zeros((2, 2, 128, 2), dtype=torch.uint8)]
        xs = torch.zeros((3, 2, 2), dtype=torch.uint8)
        groups = torch.zeros(2, dtype=torch.int64)
        _REF["E2eSpec"].customize_inputs(
            x, w, ws, xs, groups, ttk_kind="a4w4", ttk_group_list=[0, 3]
        )
        self.assertEqual(groups.tolist(), [0, 3])
        self.assertGreater(torch.unique(x).numel(), 10)
        self.assertTrue(bool(((xs >= 125) & (xs <= 128)).all()))

    def test_precompare_rejects_shape_mismatch_and_nonfinite(self):
        for value in (np.array([np.nan]), np.ones(2)):
            with self.assertRaises(ValueError):
                _REF["pre_compare"](value, np.ones(1))

    def test_numeric_threshold_and_exact_scales(self):
        from types import SimpleNamespace

        ctx = SimpleNamespace(
            csv_fields={"precision_tolerances": "((0.001,0.001),(0.001,0.001))"}
        )
        compare = _REF["compare_quantized"]
        actual = np.zeros(1000, np.float32)
        expected = np.zeros_like(actual)
        scale = np.zeros(32, np.float32)
        self.assertTrue(
            compare(-actual, scale, expected, scale, compare_context=ctx)["pass"]
        )
        actual[0] = 0.01
        self.assertTrue(
            compare(actual, scale, expected, scale, compare_context=ctx)["pass"]
        )
        actual[1] = 0.01
        self.assertFalse(
            compare(actual, scale, expected, scale, compare_context=ctx)["pass"]
        )
        scale_error = scale.copy()
        scale_error[0] = 1e-6
        self.assertFalse(
            compare(expected, scale_error, expected, scale, compare_context=ctx)["pass"]
        )

    def test_legacy_dispatch_preserves_hooks(self):
        class Legacy:
            @staticmethod
            def golden(*args, **kwargs):
                return ["legacy"]

            @staticmethod
            def customize_inputs(*args, **kwargs):
                return "unchanged"

        spec = _REF["make_dispatch"](Legacy, "aclnn")
        self.assertEqual(spec.golden(), ["legacy"])
        self.assertEqual(spec.customize_inputs(), "unchanged")
        from types import SimpleNamespace

        self.assertIsNone(spec.compare(compare_context=SimpleNamespace(attributes={})))
        value = np.ones(1)
        actual, expected = spec.pre_compare(value, value)
        self.assertIs(actual, value)
        self.assertIs(expected, value)


if __name__ == "__main__":
    unittest.main()
