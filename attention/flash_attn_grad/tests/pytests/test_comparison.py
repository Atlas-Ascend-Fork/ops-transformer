# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Regression tests for the user's frozen FAG precision policy."""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from assets.impl.compare import compare
from assets.impl.fusion_compare import compare_with_metrics


class ComparisonTests(unittest.TestCase):
    def test_negative_normal_values_are_not_small(self):
        g = torch.tensor([-1.0], dtype=torch.float64)
        a = torch.tensor([-1.009765625], dtype=torch.float16)
        r = torch.tensor([-1.0009765625], dtype=torch.float16)
        statuses, metrics = compare_with_metrics(g, a, r)
        self.assertEqual(metrics["normal_count"], 1)
        self.assertEqual(metrics["small_count"], 0)
        self.assertEqual(statuses["max_re"], "error")
        self.assertEqual(statuses["satisfy_level"], "error")

    def test_small_domain_is_strict_abs_less_than(self):
        threshold = 2**-11
        g = torch.tensor([threshold, -threshold, 1e-4, -1e-4], dtype=torch.float64)
        a = g.half()
        _, metrics = compare_with_metrics(g, a, a)
        self.assertEqual(metrics["small_count"], 2)
        self.assertEqual(metrics["normal_count"], 2)

    def test_zero_reference_error_has_no_floor(self):
        g = torch.tensor([1.0], dtype=torch.float64)
        a = torch.tensor([1.0 + 2**-20], dtype=torch.float32)
        r = torch.tensor([1.0], dtype=torch.float32)
        statuses, metrics = compare_with_metrics(g, a, r)
        self.assertEqual(statuses["max_re"], "error")
        self.assertEqual(statuses["avg_re"], "error")
        self.assertEqual(statuses["rmse"], "error")
        self.assertEqual(statuses["satisfy_level"], "error")
        self.assertEqual(metrics["max_re_ratio"], "+inf")
        json.dumps(metrics, allow_nan=False)

    def test_zero_errors_pass_and_empty_normal_domain(self):
        g = torch.zeros(8, dtype=torch.float64)
        a = torch.zeros(8, dtype=torch.bfloat16)
        statuses, metrics = compare_with_metrics(g, a, a)
        self.assertNotIn("error", statuses.values())
        self.assertEqual(statuses["satisfy_level"], "L2")
        self.assertEqual(metrics["normal_count"], 0)
        self.assertEqual(metrics["max_re_ratio"], 0.0)

    def test_small_error_requires_both_conditions(self):
        g = torch.zeros(4, dtype=torch.float64)
        r = torch.tensor([1e-4, 0, 0, 0], dtype=torch.float16)
        a = torch.tensor([1e-4, -1e-4, 1e-4, 0], dtype=torch.float16)
        statuses, metrics = compare_with_metrics(g, a, r)
        self.assertEqual(metrics["small_error_count_reference"], 1)
        self.assertEqual(metrics["small_error_count_npu"], 3)
        self.assertEqual(statuses["smallvalue"], "error")

    def test_special_value_masks_preserve_reference_policy(self):
        g = torch.tensor([float("nan")], dtype=torch.float64)
        a = torch.tensor([0.0], dtype=torch.float32)
        r = torch.tensor([float("nan")], dtype=torch.float32)
        statuses, _ = compare_with_metrics(g, a, r)
        self.assertEqual(statuses["infnan"], "pass")
        g = torch.tensor([1.0], dtype=torch.float64)
        r = torch.tensor([1.0], dtype=torch.float32)
        a = torch.tensor([float("nan")], dtype=torch.float32)
        self.assertEqual(compare_with_metrics(g, a, r)[0]["infnan"], "error")

    def test_empty_outputs_require_all_shapes_and_dtypes(self):
        a = [torch.empty(0, dtype=torch.float16) for _ in range(3)]
        a.append(torch.zeros(1, dtype=torch.float32))
        g = [x.double() for x in a]
        results = compare(*(a + g), reference_outputs=a)
        self.assertTrue(all(x["pass"] for x in results))
        self.assertEqual([x["precision"] for x in results[:3]], ["EMPTY"] * 3)
        bad = list(a)
        bad[0] = torch.empty(0, 1, dtype=torch.float16)
        self.assertFalse(compare(*(a + g), reference_outputs=bad)[0]["pass"])

    def test_missing_required_golden_cannot_be_suppressed(self):
        a = [torch.ones(1, dtype=torch.float16) for _ in range(3)]
        a.append(torch.ones(1, dtype=torch.float32))
        g = [None] + [x.double() for x in a[1:]]
        self.assertFalse(compare(*(a + g), reference_outputs=a)[0]["pass"])

    def test_no_sink_suppresses_only_fourth_numerical_output(self):
        a = [torch.zeros(1, 1, 2, 1, dtype=torch.float16) for _ in range(3)]
        a.append(torch.empty(2, dtype=torch.float32))
        g = [x.double() for x in a[:3]] + [None]
        ctx = SimpleNamespace(
            input_tensors=[a[0], a[1], a[2]] + [None] * 10,
            attributes={"layout_q": "BSND"},
            testcase_name="no_sink",
            api_name="torch.ops.cann_ops_transformer.flash_attn_grad",
        )
        results = compare(
            *(a + g), compare_context=ctx, reference_outputs=a[:3] + [None]
        )
        self.assertTrue(all(x["pass"] for x in results))
        self.assertEqual(results[3]["precision"], "SUPPRESSED")

    def test_missing_context_is_explicit_failure(self):
        a = [torch.zeros(1, dtype=torch.float16) for _ in range(3)] + [torch.zeros(1)]
        results = compare(*(a + [x.double() for x in a]))
        self.assertFalse(results[0]["pass"])
        self.assertIn("compare_context", results[0]["error_info"])

    def test_success_metrics_are_persisted(self):
        a = [torch.zeros(1, dtype=torch.float16) for _ in range(3)] + [torch.zeros(1)]
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"FAG_METRICS_DIR": directory}):
                compare(*(a + [x.double() for x in a]), reference_outputs=a)
            lines = list(Path(directory).glob("metrics_*.jsonl"))
            self.assertEqual(len(lines), 1)
            record = json.loads(lines[0].read_text().strip())
            self.assertEqual(len(record["outputs"]), 4)
            self.assertTrue(all(x["pass"] for x in record["outputs"]))
            self.assertIn("max_re_reference", record["outputs"][0]["metrics"])

    def test_eb_error_is_reported_without_failing_precision(self):
        g = torch.tensor([1.0, -1.0], dtype=torch.float64)
        a = torch.tensor([1.0001, -0.9999], dtype=torch.float32)
        r = torch.tensor([1.0002, -1.0002], dtype=torch.float32)
        for profile in ("native", "fusionop"):
            with (
                self.subTest(profile=profile),
                patch.dict(os.environ, FAG_TEST_PROFILE=profile),
            ):
                result = compare(*([a] * 4 + [g] * 4), reference_outputs=[r] * 4)[0]
                self.assertTrue(result["pass"])
                self.assertEqual(result["precision"], "L2")
                self.assertIsNone(result["error_info"])
                self.assertEqual(result["metrics"]["eb_npu"], 1.0)
                self.assertEqual(result["metrics"]["eb_reference"], 0.0)
                self.assertEqual(result["metrics"]["statuses"]["eb"], "error")

    def test_eb_error_does_not_mask_precision_errors(self):
        g = torch.tensor([1.0, -1.0], dtype=torch.float64)
        a = torch.tensor([1.01, -0.99], dtype=torch.float32)
        r = torch.tensor([1.0002, -1.0002], dtype=torch.float32)
        result = compare(*([a] * 4 + [g] * 4), reference_outputs=[r] * 4)[0]
        self.assertFalse(result["pass"])
        self.assertEqual(result["precision"], "FAIL")
        self.assertEqual(result["metrics"]["statuses"]["eb"], "error")
        self.assertIn("rmse", result["error_info"])
        self.assertNotIn("eb", result["error_info"])


if __name__ == "__main__":
    unittest.main()
