# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise the real cumsum verifier CLI on float32 binary files."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

VERIFIER = Path(__file__).with_name("verify_result.py")
SMALLEST_FLOAT32 = np.nextafter(np.float32(0), np.float32(1))


class VerifyResultCpuTests(unittest.TestCase):
    def run_verifier(self, golden, actual):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            golden_path = root / "golden.bin"
            actual_path = root / "actual.bin"
            np.asarray(golden, dtype=np.float32).tofile(golden_path)
            np.asarray(actual, dtype=np.float32).tofile(actual_path)
            env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
            return subprocess.run(
                [sys.executable, str(VERIFIER), str(actual_path), str(golden_path)],
                cwd=root,
                env=env,
                text=True,
                capture_output=True,
                timeout=60,
            )

    def assert_passes(self, golden, actual):
        result = self.run_verifier(golden, actual)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("test pass!", result.stdout)

    def assert_precision_failure(self, golden, actual):
        result = self.run_verifier(golden, actual)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("AssertionError", result.stderr)
        self.assertNotIn("ZeroDivisionError", result.stderr)
        self.assertNotIn("test pass!", result.stdout)

    def test_matching_zero(self):
        self.assert_passes([0.0, -0.0, 0.0, -0.0], [0.0, -0.0, 0.0, -0.0])

    def test_matching_finite_values(self):
        for scale in (1.0, 1e-30, SMALLEST_FLOAT32, 1e20):
            with self.subTest(scale=scale):
                values = np.asarray([scale, -scale, scale, -scale], dtype=np.float32)
                self.assert_passes(values, values)

    def test_below_relative_threshold(self):
        for scale in (1.0, 1e-30, 1e20):
            with self.subTest(scale=scale):
                golden = np.full(4, scale, dtype=np.float32)
                self.assert_passes(golden, golden * np.float32(1.002))

    def test_above_relative_threshold(self):
        for scale in (1.0, 1e-30, 1e20):
            with self.subTest(scale=scale):
                golden = np.full(4, scale, dtype=np.float32)
                self.assert_precision_failure(golden, golden * np.float32(1.01))

    def test_zero_reference_mismatch(self):
        for scale in (1.0, 1e-30, SMALLEST_FLOAT32):
            with self.subTest(scale=scale):
                self.assert_precision_failure(np.zeros(4), np.full(4, scale))

    def test_zero_result_nonzero_reference(self):
        for scale in (1.0, 1e-30):
            with self.subTest(scale=scale):
                self.assert_precision_failure(np.full(4, scale), np.zeros(4))

    def test_nonfinite_actual_fails(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                self.assert_precision_failure(np.ones(4), [value, 1.0, 1.0, 1.0])

    def test_nonfinite_reference_fails(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                self.assert_precision_failure([value, 1.0, 1.0, 1.0], np.ones(4))


if __name__ == "__main__":
    unittest.main()
