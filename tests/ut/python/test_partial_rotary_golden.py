# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
from pathlib import Path
import unittest

import torch


def load_golden(op):
    root = Path(__file__).parents[3]
    spec = importlib.util.spec_from_file_location(
        op, root / "posembedding" / op / "tests/assets/golden.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PartialRotaryGoldenTest(unittest.TestCase):
    def setUp(self):
        self.forward = load_golden("inplace_partial_rotary_mul")
        self.backward = load_golden("inplace_partial_rotary_mul_grad")

    def test_forward_route_adapters_preserve_input_and_slice(self):
        x = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
        c = torch.tensor([[[[2.0, 3.0]]]])
        s = torch.tensor([[[[4.0, 5.0]]]])
        before = x.clone()
        expected = torch.tensor([[[[1.0, -8.0, 19.0, 4.0]]]])
        aclnn = self.forward.AclnnInplacePartialRotaryMulTestSpec.golden(
            x, c, s, 1, [1, 3]
        )
        eager = self.forward.TorchInplacePartialRotaryMulTestSpec.golden(
            x, c, s, partial_slice=[1, 3]
        )
        torch.testing.assert_close(aclnn[0], expected)
        torch.testing.assert_close(eager[0], expected)
        torch.testing.assert_close(x, before)
        noop = self.forward.AclnnInplacePartialRotaryMulTestSpec.golden(
            x, c, s, 1, [0, 0]
        )
        torch.testing.assert_close(noop[0], x)
        self.assertNotEqual(noop[0].data_ptr(), x.data_ptr())

    def test_backward_void_api_has_single_real_output(self):
        dy = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
        c = torch.ones_like(dy)
        s = torch.full_like(dy, 2.0)
        expected = torch.tensor([[[[5.0, 0.0, 11.0, -2.0]]]])
        spec = self.backward.CannOpsInplacePartialRotaryMulBackwardTestSpec
        result = spec.golden(dy, c, s, partial_slice=[0, 4])
        third = spec.ThirdPartyImpl(dy)(dy, c, s, partial_slice=[0, 4])
        self.assertEqual(len(result), 1)
        self.assertEqual(len(third), 1)
        torch.testing.assert_close(result[0], expected)
        torch.testing.assert_close(third[0], expected)


if __name__ == "__main__":
    unittest.main()
