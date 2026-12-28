# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Device checks of the A4W4 packed descriptor, clamp and quantized return contract."""

from pathlib import Path
from runpy import run_path
import unittest

import numpy as np

import torch


class TestA4W4BridgeNpu(unittest.TestCase):
    def test_both_weight_directions_clamp_quantized(self):
        try:
            import torch_npu
        except ImportError:
            self.skipTest("Requires torch_npu and Ascend 950/960")
        if not torch.npu.is_available() or not any(
            chip in torch.npu.get_device_name() for chip in ("950", "960DT", "960dt")
        ):
            self.skipTest("Requires an available Ascend 950/960")
        import cann_ops_transformer

        e, m, k, n = 2, 17, 128, 384
        # Sparse activation rows make the CPU dot products exact. Both nibbles,
        # both experts and different K32 scale groups participate.
        fp4_values = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
        )

        def pack(codes):
            return (codes[..., ::2] | (codes[..., 1::2] << 4)).contiguous()

        row = torch.arange(m)
        x_codes = torch.zeros(m, k, dtype=torch.uint8)
        x_codes[row, (row * 7) % k] = (1 + row % 5).to(torch.uint8)
        element = torch.arange(k)[None, :, None]
        column = torch.arange(n)[None, None, :]
        expert = torch.arange(e)[:, None, None]
        w_codes = (
            (3 * element + 5 * column + 7 * expert + column // (n // 2)) % 16
        ).to(torch.uint8)
        x_exp = (row[:, None] + torch.arange(k // 32)) % 3 - 2
        w_exp = (expert + torch.arange(k // 32)[None, :, None] + column // 32) % 3 - 1
        x_ref = fp4_values[x_codes.long()] * torch.exp2(
            x_exp.repeat_interleave(32, dim=1)
        )
        w_ref = fp4_values[w_codes.long()] * torch.exp2(
            w_exp.repeat_interleave(32, dim=1)
        )
        acc = torch.cat((x_ref[:8] @ w_ref[0], x_ref[8:] @ w_ref[1]))
        glu, linear = acc.chunk(2, dim=-1)
        x = pack(x_codes).npu()
        xs = (x_exp + 127).to(torch.uint8).reshape(m, k // 64, 2).npu()
        ws_codes = (
            (w_exp + 127).to(torch.uint8).reshape(e, k // 64, 2, n).transpose(-1, -2)
        )
        groups = torch.tensor([8, 9], dtype=torch.int64).npu()
        root = Path(__file__).resolve().parents[4]
        reference = run_path(str(root / "gmm/common/tests/ttk/fused_spec.py"))
        for transpose in (False, True):
            source = w_codes.transpose(-1, -2) if transpose else w_codes
            weight = torch_npu.npu_format_cast(pack(source).npu(), 29)
            if transpose:
                weight = weight.transpose(-1, -2)
                ws = ws_codes.transpose(-3, -2).contiguous().npu().transpose(-3, -2)
            else:
                ws = ws_codes.contiguous().npu()
            for clamp, alpha, bias in (
                (0.5, 1.702, 1.0),
                (3.0, 0.5, -1.0),
                (7.0, 1.5, 0.0),
            ):
                with self.subTest(transpose=transpose, clamp=clamp):
                    y, scale = cann_ops_transformer.grouped_matmul_swiglu_quant(
                        x,
                        [weight],
                        [ws],
                        xs,
                        groups,
                        x_dtype=torch_npu.float4_e2m1fn_x2,
                        weight_dtype=torch_npu.float4_e2m1fn_x2,
                        quant_dtype=torch.float8_e4m3fn,
                        group_list_type=1,
                        swiglu_mode=2,
                        clamp_limit=clamp,
                        glu_alpha=alpha,
                        glu_bias=bias,
                    )
                    torch.npu.synchronize()
                    clipped_glu = glu.clamp(max=clamp)
                    expected = (
                        clipped_glu
                        * torch.sigmoid(alpha * clipped_glu)
                        * (linear.clamp(min=-clamp, max=clamp) + bias)
                    )
                    self.assertEqual(tuple(scale.shape), (m, (n + 127) // 128, 2))
                    self.assertEqual(y.dtype, torch.float8_e4m3fn)
                    self.assertEqual(tuple(y.shape), (m, n // 2))
                    expected_y, expected_scale = reference["quantize"](
                        expected.numpy(), "float8_e4m3fn", 0
                    )
                    np.testing.assert_allclose(
                        y.cpu().float().numpy(),
                        expected_y.astype(np.float32),
                        rtol=1e-3,
                        atol=1e-3,
                    )
                    np.testing.assert_array_equal(
                        reference["array"](scale.cpu(), "float8_e8m0"), expected_scale
                    )


if __name__ == "__main__":
    unittest.main()
