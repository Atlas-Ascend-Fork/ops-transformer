# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A6 HIF4 CPU contracts; these tests do not establish device support."""

from pathlib import Path
from runpy import run_path
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[5]
GMM = run_path(str(ROOT / "gmm/grouped_matmul/tests/assets/gmm_reference.py"))
FUSED = run_path(str(ROOT / "gmm/common/tests/ttk/fused_spec.py"))


def pack_nontrans_words(value):
    """Independent inverse of the device halfword permutation (E,q,N,1)."""
    words = np.ascontiguousarray(value).view(np.uint32)[..., 0]
    e, q, n = words.shape
    result = np.empty_like(words)
    for expert in range(e):
        nk = words[expert].T
        halves = np.stack((nk & 65535, nk >> 16), axis=-1)
        source = halves.reshape(n, 2 * q).T.reshape(q, n, 2)
        result[expert] = source[..., 0] | (source[..., 1] << 16)
    return result[..., None].view(np.float32)


class TestHif4Reference(unittest.TestCase):
    def test_multi_expert_bias_layouts(self):
        weights = [np.ones((128, 8), np.float32) for _ in range(3)]
        words = np.full((3, 2, 8, 1), 192, np.uint32).view(np.float32)
        scales = [pack_nontrans_words(words)]
        expert_bias = [np.full((1, 8), e + 1, np.float32) for e in range(3)]
        layouts = [
            (expert_bias, np.array([129, 130, 131])),
            ([np.concatenate(expert_bias)], np.array([129, 130, 131])),
            ([np.full((1, 8), 2, np.float32)], np.array([130, 130, 130])),
        ]
        for bias, expected in layouts:
            with self.subTest(bias_shapes=[b.shape for b in bias]):
                result = GMM["_hif4_grouped"](
                    [np.ones((3, 128), np.float32)],
                    weights,
                    bias,
                    scales,
                    None,
                    np.ones(3, np.int64),
                    x_type="float16",
                    transposed=False,
                    group_type=0,
                    group_list_type=1,
                    output_type="float16",
                )[0]
                np.testing.assert_array_equal(
                    result, np.repeat(expected[:, None], 8, axis=1)
                )

    def test_gmm_hierarchical_scales_and_empty_expert(self):
        k, n, m = 128, 16, 3
        for xtype in ("float16", "float8_e4m3fn", "hifloat4"):
            for trans in (False, True):
                x = np.full((m, k), 0.5, np.float32)
                w = np.full((3, k, n), 0.25, np.float32)
                # E6M2=192 means 1.0; subscale bit 8 doubles first 8 lanes.
                words = np.full((3, 2, n, 1), 192 | (1 << 8), np.uint32).view(
                    np.float32
                )
                ws = (
                    words.transpose(0, 2, 1, 3) if trans else pack_nontrans_words(words)
                )
                weights = w.swapaxes(-1, -2) if trans else w
                xs = None
                if xtype == "hifloat4":
                    xs = [np.full((m, 2, 1), 192, np.uint32).view(np.float32)]
                elif xtype.startswith("float8"):
                    xs = [np.ones((m, 2, 2), np.float32)]
                result = GMM["_hif4_grouped"](
                    [x],
                    [weights],
                    None,
                    [ws],
                    xs,
                    np.array([1, 0, 2]),
                    x_type=xtype,
                    transposed=trans,
                    group_type=0,
                    group_list_type=1,
                    output_type="float16",
                )[0]
                # 16 lanes of 128 are doubled; .5 * .25 * (128+16) = 18.
                np.testing.assert_array_equal(result, np.full((m, n), 18, np.float16))

    def test_gmm_kernel_aclnn_and_e2e_entry_paths(self):
        x = [np.full((3, 128), 0.5, np.float32)]
        w = [np.full((2, 128, 16), 0.25, np.float32)]
        scale = [
            pack_nontrans_words(np.full((2, 2, 16, 1), 192, np.uint32).view(np.float32))
        ]
        token = [np.full((3, 2, 1), 192, np.uint32).view(np.float32)]
        groups = np.array([1, 3])
        d = (
            "hifloat4",
            "hifloat4",
            "float32",
            "hifloat4_scale",
            "float32",
            "float32",
            "float32",
            "hifloat4_scale",
        )
        expected = np.full((3, 16), 16, np.float16)
        meta = dict(
            gmm_semantic=d,
            gmm_transpose_weight=False,
            gmm_nz_c0=0,
            gmm_weight_carrier="",
            gmm_k=128,
            gmm_n=16,
        )
        actual = GMM["_run"](
            x,
            w,
            None,
            scale,
            None,
            None,
            None,
            token,
            groups,
            0,
            0,
            0,
            [np.zeros((3, 16), np.float16)],
            meta,
        )[0]
        np.testing.assert_array_equal(actual, expected)
        types = (
            "hifloat4",
            "hifloat4",
            "float32",
            "hifloat4_scale",
            "float32",
            "float32",
            "float32",
            "int64",
            "hifloat4_scale",
        )
        actual = GMM["grouped_matmul_golden"](
            x,
            w,
            None,
            scale,
            None,
            None,
            None,
            groups,
            token,
            group_type=0,
            input_dtypes=types,
            output_dtypes=("float16",),
        )[0]
        np.testing.assert_array_equal(actual, expected)
        actual = GMM["TorchNpuGroupedMatmulTestSpec"].golden(
            [torch.full((3, 64), 0x22, dtype=torch.uint8)],
            [torch.full((2, 128, 8), 0x11, dtype=torch.uint8)],
            scale=[torch.from_numpy(scale[0].view(np.int32))],
            per_token_scale=[torch.from_numpy(token[0].view(np.int32))],
            group_list=torch.tensor([1, 3]),
            group_type=0,
            x_dtype=298,
            weight_dtype=298,
            scale_dtype=299,
            per_token_scale_dtype=299,
            output_dtype=torch.float16,
        )[0]
        np.testing.assert_array_equal(actual, expected)

    def test_hif4_scale_dense_three_dimensional_batch_and_transpose(self):
        canonical = np.full((2, 2, 16, 1), 192, np.uint32).view(np.float32)
        packed = pack_nontrans_words(canonical)
        np.testing.assert_array_equal(
            GMM["_hif4_scale_dense"](packed[0], 128, False), np.ones((128, 16))
        )
        for words in (canonical[0, ..., 0], canonical[0, ..., 0].T):
            np.testing.assert_array_equal(
                GMM["_hif4_scale_dense"](words, 128, True), np.ones((128, 16))
            )
        result = GMM["_hif4_grouped"](
            [np.ones((2, 128))],
            [np.ones((2, 128, 16))],
            None,
            [packed[..., 0]],
            None,
            np.array([1, 1]),
            x_type="float16",
            transposed=False,
            group_type=0,
            group_list_type=1,
            output_type="float16",
        )[0]
        np.testing.assert_array_equal(result, np.full((2, 16), 128))

    def test_word_carriers_preserve_nan_payloads(self):
        words = np.array([0x7FC040C0, 0x800080FE], np.uint32).reshape(1, 2, 1)
        for dtype in (np.int32, np.float32):
            value = words.view(dtype)
            actual = FUSED["array"](value, "hifloat4_scale")
            np.testing.assert_array_equal(actual.view(np.uint32), words)
            actual = GMM["_numeric"](value, "hifloat4_scale")
            np.testing.assert_array_equal(actual.view(np.uint32), words)

    def test_routing_hif4_three_routes_with_residual(self):
        for route in ("kernel", "aclnn", "e2e"):
            ports = FUSED["_PORTS"]["routing", route]
            names = FUSED["_NAMES"]["routing", "e2e"]
            args = [None] * (max(ports.values()) + 1)
            x = np.full((3, 64), 0.5, np.float32)
            w = np.full((2, 64, 16), 0.25, np.float32)
            if route == "e2e":
                w = torch.full((2, 64, 8), 0x11, dtype=torch.uint8)
            values = dict(
                x=x,
                w=w,
                ws=np.full((2, 1, 16, 1), 192, np.uint32).view(np.float32),
                xs=np.full((3, 1, 1), 192, np.uint32).view(np.float32),
                groups=np.array([1, 3]),
                residual=np.full((2, 16), 0.75, np.float32),
                logit=np.ones(3, np.float32),
                index=np.array([0, 1, 0]),
                bias=None,
            )
            for key, index in ports.items():
                args[index] = values[key]
            meta = dict(
                f_route=route,
                f_family="routing",
                f_ports=ports,
                f_types=("hifloat4", "hifloat4"),
                f_sd="hifloat4_scale",
                f_trans=False,
                f_format="ND",
                f_shape=(2, 64, 16),
                f_c0=64,
                f_counts=[1, 2],
                f_gltype=0,
                f_bs=2,
                f_out="float32",
                f_resweight=1,
                f_param_names=names,
                f_pos_names=names[:3],
            )
            if route == "e2e":
                meta.update(zip(names[3:], args[3:]))
                args = args[:3]
            result = FUSED["_hook_golden"](*args, **meta)[0]
            expected = np.full((2, 16), 8.75, np.float32)
            expected[0] = 16.75
            np.testing.assert_array_equal(result, expected)

    def test_torch_descriptor_and_packed_decode(self):
        self.assertEqual(GMM["_dtype"](None, 298), "hifloat4")
        raw = torch.full((2, 64), 0x22, dtype=torch.uint8)
        np.testing.assert_array_equal(
            GMM["_convert"]([raw], "hifloat4")[0], np.full((2, 128), 0.5)
        )


if __name__ == "__main__":
    unittest.main()
