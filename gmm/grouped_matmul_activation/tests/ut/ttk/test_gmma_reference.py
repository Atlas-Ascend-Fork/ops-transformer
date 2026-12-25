# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU checks for the MX lanes, expert routing and SwiGLU contract."""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import ml_dtypes
import torch

specs = run_path(str(Path(__file__).resolve().parents[2] / "assets/gmma_reference.py"))
reference = specs["reference"]


class ReferenceTest(unittest.TestCase):
    def test_nd_adapters_match_torch_for_both_group_encodings_and_layouts(self):
        for dtype, array_type in (
            (torch.bfloat16, ml_dtypes.bfloat16),
            (torch.float16, np.float16),
        ):
            with self.subTest(dtype=dtype):
                self.check_nd_adapters(dtype, array_type)

    def check_nd_adapters(self, dtype, array_type):
        kernel, aclnn, e2e = (
            specs[name] for name in ("KernelSpec", "AclnnSpec", "TorchSpec")
        )
        x = torch.empty((4, 128), dtype=dtype)
        w = torch.empty((3, 128, 384), dtype=dtype)
        specs["set_nd_probe"](x, w, 2026)
        left, right = torch.cat(
            (x[:1].float() @ w[0].float(), x[1:].float() @ w[2].float())
        ).chunk(2, dim=1)
        u = left.clamp(max=1.5)
        expected = (u * torch.sigmoid(-u) * (right.clamp(-1.5, 1.5) - 0.5)).to(dtype)
        for trans in (False, True):
            for g, groups in enumerate(([1, 1, 4], [1, 0, 3])):
                with self.subTest(transpose=trans, group_type=g):
                    attrs = dict(
                        group_list_type=g,
                        clamp_limit=1.5,
                        glu_alpha=-1.0,
                        glu_bias=-0.5,
                    )
                    probe = dict(ttk_group_list=groups, ttk_seed=2026)
                    kx = np.empty(x.shape, dtype=array_type)
                    kw = np.empty((3, 384, 128) if trans else w.shape, dtype=array_type)
                    empty_scale = np.empty((0,), dtype=ml_dtypes.float8_e8m0fnu)
                    args = (
                        kx,
                        empty_scale,
                        np.empty(3, np.int64),
                        [kw],
                        [empty_scale],
                        [kx[:0, 0]],
                    )
                    kernel.customize_inputs(*args, transpose_weight=trans, **probe)
                    results = [kernel.golden(*args, transpose_weight=trans, **attrs)]
                    args = (
                        torch.empty_like(x),
                        None,
                        torch.empty(3, dtype=torch.int64),
                        [torch.empty_like(w)],
                        None,
                    )
                    e2e.customize_inputs(*args, **probe)
                    e2e.npu_preprocess(*args, ttk_transpose=trans)
                    self.assertEqual(
                        args[3][0].stride(),
                        (128 * 384, 1, 128) if trans else w.stride(),
                    )
                    results.append(e2e.golden(*args, **attrs))
                    aclnn.customize_inputs(*args, None, **probe)
                    results.append(
                        aclnn.golden(
                            *args, None, 2, 0, "swiglu", g, [], 2, 1.5, -1.0, -0.5
                        )
                    )
                    for actual in results:
                        self.assertEqual(actual.dtype, array_type)
                        np.testing.assert_array_equal(
                            actual.astype(np.float32), expected.float().numpy()
                        )

    def test_promoted_nd_golden_keeps_fp32_on_all_paths(self):
        # TTK promotes both operands before calling the golden. Both GMM halves equal 1.
        x = torch.ones((1, 128), dtype=torch.float32)
        w = torch.full((1, 128, 128), 1.0 / 128, dtype=torch.float32)
        groups = torch.tensor([1])
        args = (x, None, groups, [w], None)
        results = (
            specs["KernelSpec"].golden(
                x.numpy(), np.empty(0), groups.numpy(), [w.numpy()], None, None
            ),
            specs["AclnnSpec"].golden(
                *args, None, 2, 0, "swiglu", 0, [], 2, 7.0, 1.702, 1.0
            ),
            specs["TorchSpec"].golden(*args),
        )
        expected = 2.0 / (1.0 + np.exp(-1.702))
        for actual in results:
            self.assertEqual(actual.dtype, np.float32)
            self.assertEqual(actual.shape, (1, 64))
            np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_nd_partial_partition_preserves_shape_and_compares_only_valid_rows(self):
        for dtype, output_type in (
            (torch.float16, np.float16),
            (torch.bfloat16, ml_dtypes.bfloat16),
        ):
            x = torch.ones((4, 128), dtype=dtype)
            w = torch.zeros((5, 128, 128), dtype=dtype)
            w[1].fill_(1 / 128)
            w[3].fill_(2 / 128)
            # With alpha=0 and bias=1, experts 1 and 3 produce 1 and 3.
            for kind, groups in ((0, [0, 1, 1, 3, 3]), (1, [0, 1, 0, 2, 0])):
                with self.subTest(dtype=dtype, group_list_type=kind):
                    expected = reference(
                        x, None, groups, w, None, group_list_type=kind, glu_alpha=0.0
                    )
                    self.assertEqual(expected.shape, (4, 64))
                    self.assertEqual(expected.dtype, output_type)
                    actual = np.full((4, 64), np.nan, dtype=output_type)
                    actual[:1] = 1
                    actual[1:3] = 3
                    for key in ("group_list_type", "groupListType"):
                        attrs = {"ttk_group_list": groups, key: kind}
                        y, golden = specs["_covered_outputs"](actual, expected, attrs)
                        self.assertEqual(y.shape, (3, 64))
                        np.testing.assert_array_equal(y, golden)

    def test_ttk_comparison_detects_only_covered_errors(self):
        try:
            from ttk.switches import get_global_storage
        except ModuleNotFoundError as exc:
            if exc.name in ("ttk", "ttk.switches"):
                self.skipTest("ops-test-kit is not installed")
            raise

        context = SimpleNamespace(
            testcase_name="gmma_partial",
            csv_fields={
                "precision_tolerances": "((0.004, 0.01),)",
                "absolute_precision": "0.01",
            },
        )
        expected = np.ones((4, 64), dtype=np.float32)
        for name in ("KernelSpec", "AclnnSpec", "TorchSpec"):
            with (
                self.subTest(path=name),
                patch.object(get_global_storage(), "compare_method", "close"),
            ):
                key = "groupListType" if name == "AclnnSpec" else "group_list_type"
                context.attributes = {"ttk_group_list": [1, 0, 2], key: 1}
                compare = specs[name].compare
                actual = np.ones_like(expected, dtype=np.float16)
                actual[3] = np.nan
                result = compare(actual, expected, compare_context=context)
                self.assertTrue(result["pass"])
                actual[2] = 5
                result = compare(actual, expected, compare_context=context)
                self.assertFalse(result["pass"])

    def test_nd_empty_partition_still_checks_output_shape(self):
        x = np.ones((4, 128), np.float16)
        w = np.ones((2, 128, 128), np.float16)
        for kind in (0, 1):
            expected = reference(x, None, [0, 0], w, None, group_list_type=kind)
            self.assertEqual(expected.shape, (4, 64))
            attrs = {"ttk_group_list": [0, 0], "group_list_type": kind}
            y, golden = specs["_covered_outputs"](
                np.ones_like(expected), expected, attrs
            )
            self.assertEqual(y.shape, (0, 64))
            self.assertEqual(golden.shape, (0, 64))
            with self.assertRaisesRegex(ValueError, "shape"):
                specs["_covered_outputs"](expected[:1], expected, attrs)

    def test_invalid_nd_partitions_rejected(self):
        x = np.ones((4, 128), np.float16)
        w = np.ones((2, 128, 128), np.float16)
        for kind, groups in ((0, [3, 2]), (0, [1, 5]), (1, [3, 2]), (1, [-1, 3])):
            with self.subTest(group_list_type=kind, groups=groups):
                with self.assertRaisesRegex(ValueError, "partition"):
                    reference(x, None, groups, w, None, group_list_type=kind)

    def test_mx_still_requires_full_coverage(self):
        with self.assertRaisesRegex(ValueError, "partition"):
            reference(
                np.ones((2, 64)),
                np.ones((2, 1, 2)),
                [1],
                np.ones((1, 64, 2)),
                np.ones((1, 1, 2, 2)),
            )

    def test_mx_lanes_are_applied_before_reduction(self):
        x = np.ones((1, 64), np.float32)
        w = np.ones((1, 64, 2), np.float32)
        xs = np.array([[[1.0, 2.0]]])
        ws = np.array([[[[3.0, 4.0], [5.0, 6.0]]]])
        result = reference(
            x, xs, [1], w, ws, clamp_limit=1000.0, glu_alpha=0.0, glu_bias=0.0
        )
        self.assertEqual(result.dtype, ml_dtypes.bfloat16)
        self.assertEqual(
            float(result[0, 0]), float(np.float32(176 * 544).astype(result.dtype))
        )

    def test_empty_experts_and_partition_forms_agree(self):
        x = np.ones((3, 64), np.float32)
        w = np.ones((3, 64, 2), np.float32)
        xs = np.ones((3, 1, 2), np.float32)
        ws = np.ones((3, 1, 2, 2), np.float32)
        a = reference(x, xs, [0, 1, 3], w, ws)
        b = reference(x, xs, [0, 1, 2], w, ws, group_list_type=1)
        np.testing.assert_array_equal(a, b)

    def test_negative_partition_rejected(self):
        with self.assertRaisesRegex(ValueError, "partition"):
            reference(
                np.ones((1, 64)),
                np.ones((1, 1, 2)),
                [-1],
                np.ones((1, 64, 2)),
                np.ones((1, 1, 2, 2)),
            )


if __name__ == "__main__":
    unittest.main()
