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
import unittest
import numpy as np

reference = run_path(
    str(Path(__file__).resolve().parents[2] / "assets/gmma_reference.py")
)["reference"]


class ReferenceTest(unittest.TestCase):
    def test_mx_lanes_are_applied_before_reduction(self):
        x = np.ones((1, 64), np.float32)
        w = np.ones((1, 64, 2), np.float32)
        xs = np.array([[[1.0, 2.0]]])
        ws = np.array([[[[3.0, 4.0], [5.0, 6.0]]]])
        result = reference(
            x, xs, [1], w, ws, clamp_limit=1000.0, glu_alpha=0.0, glu_bias=0.0
        )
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
