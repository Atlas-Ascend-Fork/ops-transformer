# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Regression tests for the FAG FusionOp profile with symmetric small values."""

import json
import os
import unittest
from unittest.mock import patch

import torch

from assets.impl import low_precision
from assets.impl.fusion_compare import FUSIONOP_POLICY, compare_with_metrics
from assets.impl.inputs import make_inputs


@patch.dict(os.environ, FAG_TEST_PROFILE="fusionop")
class FusionOpTests(unittest.TestCase):
    def test_bnsd_sampling_and_independent_seeds(self):
        case = dict(B=2, S1=3, S2=4, N1=4, N2=2, D=8, seed=23, use_sinks=True)
        state = torch.random.get_rng_state()
        for layout in ("BNSD", "BSND", "TND"):
            inputs = make_inputs(dict(case, layout=layout))
            for i, (heads, tokens) in enumerate(((4, 3), (2, 4), (2, 4), (4, 3))):
                b, s = (1, 2 * tokens) if layout == "TND" else (2, tokens)
                expected = torch.randn(
                    b, heads, s, 8, generator=torch.Generator().manual_seed(23 + i)
                ).half()
                if layout == "BSND":
                    expected = expected.transpose(1, 2)
                if layout == "TND":
                    expected = expected[0].transpose(0, 1)
                self.assertTrue(torch.equal(inputs[i], expected))
            sinks = torch.randn(4, generator=torch.Generator().manual_seed(123)) * 0.3
            self.assertTrue(torch.equal(inputs[10], sinks))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_negative_normal_errors_and_both_thresholds(self):
        for dtype, threshold in (
            (torch.float16, 2**-11),
            (torch.bfloat16, 2**-8),
            (torch.float32, 2**-14),
        ):
            with self.subTest(dtype=dtype):
                g = torch.tensor(
                    [-0.5, 0.5, -threshold, threshold, 0.0], dtype=torch.float64
                )
                r = g.to(dtype)
                a = r.clone()
                a[0] = -0.75
                status, m = compare_with_metrics(g, a, r)
                self.assertEqual(m["policy"], FUSIONOP_POLICY)
                self.assertEqual(m["normal_count"], 2)
                self.assertEqual(m["small_count"], 3)
                self.assertEqual(m["small_error_count_npu"], 0)
                self.assertEqual(m["max_abs_npu"], 0.25)
                self.assertAlmostEqual(m["mean_abs_npu"], 0.05)
                self.assertAlmostEqual(m["max_re_npu"], 0.25 / (0.5 + 1e-7))
                self.assertAlmostEqual(m["avg_re_npu"], 0.125 / (0.5 + 1e-7))
                self.assertAlmostEqual(m["rmse_npu"], 0.25 / 2**0.5)
                self.assertEqual(status["avg_re"], "error")
                self.assertEqual(m["standard"]["status"], "Failed")
                self.assertEqual(m["standard"]["fulfill_percent"], 80.0)
                _, flipped = compare_with_metrics(-g, -a, -r)
                self.assertEqual(flipped, m)

    def test_standard_and_display_level_do_not_override_l2(self):
        g = torch.tensor([1.0 + 2**-32], dtype=torch.float64)
        a = torch.ones(1, dtype=torch.float32)
        r = a.clone()
        status, m = compare_with_metrics(g, a, r)
        self.assertEqual(m["comparison_golden_dtype"], "torch.float64")
        self.assertGreater(m["rmse_npu"], 0.0)
        self.assertEqual(status["rmse"], "warning")
        _, half = compare_with_metrics(g, a.half(), r.half())
        self.assertEqual(half["comparison_golden_dtype"], "torch.float32")
        self.assertEqual(half["rmse_npu"], 0.0)

        # A one-ULP miss against a perfect low-precision reference still fails.
        g = torch.tensor([2**-13], dtype=torch.float64)
        r = g.float()
        a = r + 2**-36
        status, m = compare_with_metrics(g, a, r)
        self.assertEqual(m["standard"]["status"], "Pass")
        self.assertEqual(status["rmse"], "error")
        self.assertEqual(m["rmse_ratio"], "+inf")
        json.dumps(m, allow_nan=False)

    def test_no_silent_cpu_fallback(self):
        inputs = make_inputs(dict(B=1, S1=2, S2=3, N1=1, N2=1, D=4))
        with patch.object(torch, "npu", create=True) as npu:
            npu.is_available.return_value = False
            with self.assertRaisesRegex(RuntimeError, "requires torch_npu"):
                low_precision.backward(inputs)

    def test_invalid_profile_is_rejected(self):
        with patch.dict(os.environ, FAG_TEST_PROFILE="invalid"):
            with self.assertRaisesRegex(ValueError, "FAG_TEST_PROFILE"):
                make_inputs({})
