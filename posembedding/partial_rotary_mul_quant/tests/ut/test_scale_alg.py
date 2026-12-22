# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU checks for the PRMQ scale algorithm and TorchAir argument forwarding."""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROOT = Path(__file__).resolve().parents[2]
golden = load_module(ROOT / "tests/assets/golden.py")


class TestScaleAlg(unittest.TestCase):
    def setUp(self):
        # Ea = 1. Each of the eight groups has one nonzero value in its first quartet.
        self.x = np.zeros((1, 1, 1, 64), dtype=np.float32)
        self.x[..., ::8] = [7, 3.75, 1.875, 3.5, 4, 2, 3.875, 1.9375]
        self.args = (self.x, np.ones_like(self.x), np.zeros_like(self.x))

    def test_thresholds(self):
        for alg, eb, ec, codes in (
            (0, 0x11, [0x45, 0x15], [7, 7, 7, 7, 4, 4, 7, 7]),
            (1, 0x53, [0x55, 0x55], [7, 4, 4, 7, 4, 4, 4, 4]),
        ):
            y, scale = golden.PartialRotaryMulQuantV2AclnnTestSpec.golden(
                *self.args, yDtype=1, partialSliceOptional=[0, 64], scaleAlg=alg
            )
            self.assertEqual(scale.shape, (1, 1, 1, 1, 1))
            np.testing.assert_array_equal(scale.view(np.uint8).ravel(), [0xC0, eb, *ec])
            expected = np.zeros(64, dtype=np.uint8)
            expected[::8] = codes
            np.testing.assert_array_equal(y.view(np.uint8).ravel(), expected)

    def test_partial_rotation_and_independent_groups(self):
        # Rotate (3.75, 0) by 90 degrees in the suffix. The prefix keeps Ea=2.
        x = np.zeros((1, 1, 1, 128), dtype=np.float32)
        x[..., 0] = 14
        x[..., 64] = 7
        x[..., 72] = 3.75
        c = np.zeros((1, 1, 1, 64), dtype=np.float32)
        for mode, target in [(0, 104), (1, 73)]:
            y, scale = golden.PartialRotaryMulQuantTestSpec.golden(
                x,
                c,
                np.ones_like(c),
                y_dtype=1,
                rotary_mode=mode,
                partial_slice=[64, 128],
                scale_alg=1,
            )
            np.testing.assert_array_equal(
                scale.view(np.uint8).reshape(2, 4)[:, 0], [0xC4, 0xC0]
            )
            self.assertEqual(y.view(np.uint8).ravel()[0], 7)
            self.assertEqual(y.view(np.uint8).ravel()[target], 4)

    def test_zero_and_subminimum_scales(self):
        # Identity rotation. The prefix in each row must keep its own scale.
        x = np.zeros((1, 1, 2, 128), dtype=np.float32)
        x[..., 0] = 7
        x[0, 0, 1, 64] = 2.0**-48
        cos = np.ones((1, 1, 1, 64), dtype=np.float32)
        for alg in (0, 1):
            y, scales = golden.PartialRotaryMulQuantV2AclnnTestSpec.golden(
                x,
                cos,
                np.zeros_like(cos),
                yDtype=1,
                partialSliceOptional=[64, 128],
                scaleAlg=alg,
            )
            bits = scales.view(np.uint8).reshape(2, 2, 4)
            np.testing.assert_array_equal(bits[:, 0], [[0xC0, 1, 1, 0]] * 2)
            np.testing.assert_array_equal(bits[:, 1], 0)
            # Code 0x00 represents 2^-48. The tiny input scales to exactly 1.
            expected = np.zeros((2, 64), dtype=np.uint8)
            expected[1, 0] = 4
            np.testing.assert_array_equal(
                y.view(np.uint8).reshape(2, 128)[:, 64:], expected
            )

    def test_legacy_compatibility(self):
        for dtype in (0, 1):
            args = (*self.args, None, dtype, 0, "round", -1, 0, [0, 64])
            old = golden.PartialRotaryMulQuantAclnnTestSpec.golden(*args, None, None)
            new = golden.PartialRotaryMulQuantV2AclnnTestSpec.golden(
                *args, 0, None, None
            )
            for a, b in zip(old, new):
                np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))

    def test_torch_packing_and_broadcast(self):
        x = np.tile(self.x, (2, 3, 4, 2))
        x[..., 1] = -1
        for mode in (0, 1):
            args = (x, *self.args[1:])
            opts = dict(
                y_dtype=1, partial_slice=[64, 128], rotary_mode=mode, scale_alg=1
            )
            y, s = golden.PartialRotaryMulQuantE2eTestSpec.golden(*args, **opts)
            self.assertEqual(y.shape, (2, 3, 4, 64))
            self.assertEqual(s.shape, (2, 3, 4, 2, 1))
            self.assertTrue(np.all(y[..., 0] == 0x97))
            self.assertTrue(np.all(y[..., 36] == 4))

    def test_rejections(self):
        for dtype, alg in [(0, 1), (1, -1), (1, 2)]:
            with self.assertRaisesRegex(ValueError, "scaleAlg"):
                golden.PartialRotaryMulQuantTestSpec.golden(
                    *self.args, y_dtype=dtype, scale_alg=alg
                )


class TestConverter(unittest.TestCase):
    def test_dispatch(self):
        try:
            import torch_npu
            from torchair._ge_concrete_graph import fx2ge_converter
        except ImportError:
            self.skipTest("Requires TorchAir")
        # Avoid global dispatcher registration and stop at the GE call, before
        # graph construction. This also works on 950 hosts without HiFloat4.
        with (
            patch.object(torch.ops, "cann_ops_transformer", Mock()),
            patch.object(
                fx2ge_converter,
                "register_fx_node_ge_converter",
                return_value=lambda f: f,
            ),
        ):
            converter = load_module(
                ROOT / "torch_extension/graph_convert_partial_rotary_mul_quant.py"
            )
        converter._HIFLOAT4_AVAILABLE = True
        convert = converter.convert_partial_rotary_mul_quant
        args = (None, None, None, None, 1, 0, "round", -1, 0, [0, 64])
        with patch.object(
            converter, "PartialRotaryMulQuant", side_effect=StopIteration
        ) as lower:
            for tail, kwargs, expected in [
                ([], {}, 0),
                ([1], {}, 1),
                ([], {"scale_alg": 1}, 1),
            ]:
                with self.assertRaises(StopIteration):
                    convert(*args, *tail, meta_outputs=None, **kwargs)
                self.assertEqual(lower.call_args.kwargs["scale_alg"], expected)
            for dtype, alg in [(0, 1), (1, -1), (1, 2)]:
                with self.assertRaisesRegex(ValueError, "scale_alg"):
                    convert(None, None, None, y_dtype=dtype, scale_alg=alg)


if __name__ == "__main__":
    unittest.main()
