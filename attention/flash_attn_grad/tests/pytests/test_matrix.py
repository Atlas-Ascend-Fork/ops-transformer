# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate all 102 original CPU references, including excluded NPU cases."""

import unittest
import torch
from assets.case_converter.case_schema import (
    core_cases,
    deterministic_cases,
    api_attributes,
    tensor_specs,
)
from assets.impl import inputs, golden, low_precision


class MatrixTests(unittest.TestCase):
    def test_original_full_matrix_has_valid_independent_references(self):
        cases = core_cases(include_excluded=True) + deterministic_cases(
            include_excluded=True
        )
        self.assertEqual(len(cases), 102)
        for case in cases:
            with self.subTest(case=case["testcase_name"]):
                tensors = inputs.make_inputs(case)
                shapes, dtypes = tensor_specs(case)
                for index, (tensor, shape, dtype) in enumerate(
                    zip(tensors, shapes, dtypes)
                ):
                    if index == 12 or shape is None:
                        self.assertIsNone(tensor)
                    else:
                        self.assertEqual(tuple(tensor.shape), shape)
                        self.assertEqual(str(tensor.dtype), "torch." + dtype)
                if case["noncontiguous"]:
                    self.assertTrue(all(not t.is_contiguous() for t in tensors[:5]))
                attrs = api_attributes(case)
                high, low = (
                    golden.backward(tensors, **attrs),
                    low_precision.backward(tensors, **attrs),
                )
                for i in range(4):
                    if i == 3 and not case["use_sinks"]:
                        self.assertIsNone(high[i])
                        self.assertIsNone(low[i])
                        continue
                    expected = tensors[i] if i < 3 else tensors[10]
                    self.assertEqual(high[i].shape, expected.shape)
                    self.assertEqual(low[i].shape, expected.shape)
                    self.assertEqual(high[i].dtype, torch.float64)
                    self.assertEqual(low[i].dtype, expected.dtype)
                    self.assertTrue(bool(torch.isfinite(high[i]).all()))
                    self.assertTrue(bool(torch.isfinite(low[i]).all()))


if __name__ == "__main__":
    unittest.main()
