# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU precision checks for the three non-quantized ND GMM entry points."""

from pathlib import Path
from runpy import run_path
import unittest

import ml_dtypes
import numpy as np
import torch


GMM = run_path(str(Path(__file__).resolve().parents[2] / "assets/gmm_reference.py"))


class TestNoQuantNdReference(unittest.TestCase):
    def test_native_and_promoted_precision(self):
        for declared, promoted in (
            ("float16", "float32"),
            ("bfloat16", "float32"),
            ("float32", "float64"),
        ):
            for mode in ("Enable", "Promote"):
                for trans in (False, True):
                    for gl, groups in enumerate(([1, 1, 2], [1, 0, 1])):
                        with self.subTest(
                            dtype=declared, mode=mode, trans=trans, gl=gl
                        ):
                            self._check_case(
                                declared, promoted, mode, trans, gl, groups
                            )

    def _check_case(self, declared, promoted, mode, trans, gl, groups):
        # The small product survives only if the accumulation AND return use
        # the promoted dtype. The middle expert has no rows.
        delta = 2**-13 if declared == "float32" else 2**-7
        target = promoted if mode == "Promote" else declared
        dtype = getattr(torch, target)
        x = torch.tensor([[1, delta], [1, delta]], dtype=dtype)
        w = torch.tensor(
            [
                [[1, 2, 3], [delta, 0, 0]],
                [[7, 7, 7], [9, 9, 9]],
                [[-1, 4, 5], [-delta, 0, 0]],
            ],
            dtype=dtype,
        )
        if trans:
            w = w.transpose(-1, -2).contiguous().transpose(-1, -2)
        g = torch.tensor(groups)
        expected = torch.tensor(
            [[1 + delta**2, 2, 3], [-1 - delta**2, 4, 5]], dtype=torch.float64
        ).to(dtype)
        output = torch.empty_like(expected, dtype=getattr(torch, declared))
        aclnn = GMM["GroupedMatmulV5TestSpec"].golden(
            [x],
            [w],
            None,
            None,
            None,
            None,
            None,
            None,
            g,
            None,
            None,
            None,
            3,
            0,
            gl,
            0,
            [],
            [output],
            None,
            None,
            tensor_dtypes=(target, target) + ("float32",) * 10,
            tensor_formats=("ND",) * 12,
        )[0]
        attrs = dict(group_type=0, group_list_type=gl, split_item=3, golden_mode=mode)
        e2e = GMM["TorchNpuGroupedMatmulTestSpec"].golden(
            [x], [w], group_list=g, output_dtype=output.dtype, **attrs
        )[0]
        np_type = ml_dtypes.bfloat16 if target == "bfloat16" else np.dtype(target)
        raw_weight = w.transpose(-1, -2) if trans else w
        kernel = GMM["GroupedMatmulTestSpec"].golden(
            [x.double().numpy().astype(np_type)],
            [raw_weight.double().numpy().astype(np_type)],
            None,
            None,
            None,
            None,
            None,
            g.numpy(),
            None,
            input_dtypes=(target, target),
            output_dtypes=(target,),
            transpose_weight=trans,
            **attrs,
        )[0]
        self.assertEqual(e2e.dtype, dtype)
        torch.testing.assert_close(e2e, expected, rtol=0, atol=0)
        for actual in (kernel, aclnn):
            self.assertEqual(actual.dtype, np.dtype(np_type))
            np.testing.assert_array_equal(
                actual.astype(np.float64), expected.double().numpy()
            )

    def test_other_torch_layouts_keep_declared_output(self):
        x = torch.ones(2, 2)
        w = torch.ones(2, 2, 3)
        for fmt, split, gl, groups in (
            ("ACL_FORMAT_FRACTAL_NZ", 3, 1, [1, 1]),
            ("ND", 2, 1, [1, 1]),
            ("ND", 3, 2, [[0, 1], [1, 1]]),
        ):
            with self.subTest(weight_format=fmt, split_item=split, group_list_type=gl):
                actual = GMM["TorchNpuGroupedMatmulTestSpec"].golden(
                    [x],
                    [w],
                    group_type=0,
                    group_list_type=gl,
                    split_item=split,
                    group_list=torch.tensor(groups),
                    output_dtype=torch.bfloat16,
                    tensor_formats=("ND", fmt),
                    golden_mode="Promote",
                )[0]
                self.assertEqual(actual.dtype, torch.bfloat16)
                torch.testing.assert_close(actual, torch.full_like(actual, 2))

    def test_quantized_scales_still_apply(self):
        x = np.array([[1, 2]], dtype=np.int8)
        w = np.array([[[2, 4], [3, 4]]], dtype=np.int8)
        actual = GMM["GroupedMatmulTestSpec"].golden(
            [x],
            [w],
            None,
            [np.array([[0.5, 0.25]], dtype=np.float32)],
            None,
            None,
            None,
            np.array([1], dtype=np.int64),
            None,
            group_type=0,
            group_list_type=1,
            split_item=3,
            input_dtypes=("int8", "int8", "float32", "float32"),
            output_dtypes=("float16",),
        )[0]
        self.assertEqual(actual.dtype, np.float16)
        np.testing.assert_array_equal(actual, [[4, 3]])


if __name__ == "__main__":
    unittest.main()
