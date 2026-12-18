# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import unittest

import torch
import torch_npu

from cann_ops_transformer import block_attention_residuals


class TestBlockAttentionResiduals(unittest.TestCase):
    @staticmethod
    def _run(dtype, proj_shape):
        options = dict(device="npu", dtype=dtype, requires_grad=True)
        x = torch.ones((64, 2048), **options)
        residuals = torch.full((64, 2, 2048), 2, **options)
        proj = torch.zeros(proj_shape, **options)
        norm = torch.ones(2048, **options)
        hidden = block_attention_residuals(x, residuals, proj, norm)
        hidden.float().sum().backward()
        return x.grad, residuals.grad, proj.grad, norm.grad

    @unittest.skipUnless(torch_npu.npu.is_available(), "requires NPU")
    def test_proj_weight_grad_equivalence(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                vector = self._run(dtype, (2048,))
                matrix = self._run(dtype, (1, 2048))
                self.assertEqual(vector[2].shape, (2048,))
                self.assertEqual(matrix[2].shape, (1, 2048))
                torch.testing.assert_close(vector[0], torch.full_like(vector[0], 1 / 3))
                for actual, expected in zip(vector, matrix):
                    torch.testing.assert_close(actual, expected.squeeze(0))


if __name__ == "__main__":
    unittest.main()
