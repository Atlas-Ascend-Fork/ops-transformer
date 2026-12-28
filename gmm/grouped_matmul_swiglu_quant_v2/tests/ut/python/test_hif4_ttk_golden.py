# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU contracts for the shared HIF4 TTK golden (no NPU required)."""

from pathlib import Path
from runpy import run_path
import re
import unittest

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[5]
_REF = run_path(str(_ROOT / "gmm/common/tests/ttk/fused_spec.py"))
_CODEC = _REF["_CODEC"]


def hif4_pre_compare(*values):
    return _REF["_hook_pre_compare"](*values, hif4_output=True)


class TestPreCompareSemantics(unittest.TestCase):
    def test_non_hif4_scale_words_remain_numeric(self):
        from types import SimpleNamespace

        actual = np.ones((2, 8), np.float32)
        expected = actual.copy()
        scale = np.ones((2, 1, 1), np.float32)
        changed = scale + np.float32(0.0001)
        for family in ("swiglu", "routing"):
            spec = _REF["make_spec"](family, "kernel")
            values = spec.pre_compare(actual, changed, expected, scale)
            np.testing.assert_array_equal(values[1], changed)
            np.testing.assert_array_equal(values[3], scale)
        context = SimpleNamespace(
            attributes={"ttk_reference": {"types": ("float8_e4m3fn", "float8_e4m3fn")}},
            csv_fields={
                "precision_tolerances": "((0.001,0.001),(0.001,0.001))",
                "absolute_precision": "(0.001,0.001)",
            },
        )
        spec = _REF["make_spec"]("swiglu", "kernel")
        self.assertTrue(spec.compare(*values, compare_context=context)["pass"])
        context.attributes["ttk_reference"] = {
            "types": ("float8_e4m3fn", "hifloat4"),
            "out": "float8_e4m3fn",
        }
        self.assertTrue(spec.compare(*values, compare_context=context)["pass"])


def scalar_scale(word, i):
    word = int(word)
    code = word & 255
    return (
        np.nan
        if code == 255
        else (1 + (code & 3) / 4)
        * 2.0 ** ((code >> 2) - 48)
        * 2 ** (((word >> (8 + i // 8)) & 1) + ((word >> (16 + i // 4)) & 1))
    )


def reference_split(words, k):
    # Literal halfword layout from the user's gmm_hif4.py reference.
    words = np.ascontiguousarray(words).view(np.uint32)
    e, kb, n, _ = words.shape
    out = np.empty((e, k, n), np.float32)
    for expert in range(e):
        if kb < 2:
            restored = words[expert, ..., 0].T
        else:
            flat = words[expert].reshape(2 * kb, n // 2).flatten()
            u16 = np.empty(flat.size * 2, np.uint16)
            u16[0::2], u16[1::2] = flat & 65535, flat >> 16
            u16 = u16.reshape(2 * kb, n).T
            restored = u16[:, ::2].astype(np.uint32) | (
                u16[:, 1::2].astype(np.uint32) << 16
            )
        for col in range(n):
            for row in range(k):
                out[expert, row, col] = scalar_scale(restored[col, row // 64], row % 64)
    return out


class TestSwigluClose(unittest.TestCase):
    def test_e8m0_scale_errors_are_exact_even_below_atol(self):
        from types import SimpleNamespace

        spec = _REF["make_spec"]("swiglu", "kernel")
        expected = np.ones((17, 64), np.float32)
        scale = np.full((17, 1, 2), 2**-11, np.float32)
        for mode_key in ("quant_mode", "quantMode"):
            context = SimpleNamespace(
                attributes={mode_key: 2},
                csv_fields={
                    "precision_tolerances": "((0.001,0.001),(0.001,0.001))",
                    "absolute_precision": "(0.001,0.001)",
                },
            )
            # The main output retains its absolute tolerance.
            self.assertTrue(
                spec.compare(
                    expected + 0.0005,
                    scale.copy(),
                    expected,
                    scale,
                    compare_context=context,
                )["pass"]
            )
            for changed_count in (1, scale.size):
                actual_scale = scale.copy()
                actual_scale.reshape(-1)[:changed_count] *= 2
                self.assertFalse(
                    spec.compare(
                        expected,
                        actual_scale,
                        expected,
                        scale,
                        compare_context=context,
                    )["pass"]
                )

    def compare(self, actual, expected, rtol=0.01, ptol=0.0, atol=0.001):
        from types import SimpleNamespace

        context = SimpleNamespace(
            attributes={
                "ttk_reference": {
                    "types": ("float4_e2m1", "float4_e2m1"),
                    "out": "float4_e2m1",
                }
            },
            csv_fields={
                "precision_tolerances": repr(((rtol, ptol),)),
                "absolute_precision": repr((atol,)),
            },
        )
        return _REF["_hook_compare_hif4_swiglu"](
            actual, expected, compare_context=context
        )

    def test_non_hif4_returns_result_and_rejects_bad_values(self):
        self.assertTrue(self.compare(np.array([1.005]), np.array([1.0]))["pass"])
        self.assertFalse(self.compare(np.array([1.1]), np.array([1.0]))["pass"])
        self.assertTrue(
            self.compare(np.array([1.0, 2.0]), np.array([1.0, 1.0]), ptol=0.5)["pass"]
        )

    def test_float8_tensor_conversion(self):
        value = torch.tensor([1.0, 2.0]).to(torch.float8_e4m3fn)
        self.assertTrue(self.compare(value, np.array([1.0, 2.0]))["pass"])

    def test_nonfinite_comparison(self):
        self.assertTrue(
            self.compare(np.array([np.nan, np.inf]), np.array([np.nan, np.inf]))["pass"]
        )
        self.assertFalse(self.compare(np.array([-np.inf]), np.array([np.inf]))["pass"])

    def test_packed_output_dtype_and_nibble_order(self):
        packed = torch.tensor([[0x21, 0xFA]], dtype=torch.uint8)
        decoded = _REF["_reconcile_packed"](packed, (1, 4), "float4_e2m1")
        np.testing.assert_array_equal(decoded, [[0.5, 1.0, -1.0, -6.0]])
        decoded = _REF["_reconcile_packed"](packed, (1, 4), "float4_e1m2")
        np.testing.assert_array_equal(decoded, [[0.25, 0.5, -0.5, -1.75]])
        self.assertTrue(
            self.compare(packed, np.array([[0.5, 1.0, -1.0, -6.0]]))["pass"]
        )
        with self.assertRaises(ValueError):
            _REF["_reconcile_packed"](packed, (1, 3), "float4_e2m1")


class TestHif4TtkGolden(unittest.TestCase):
    def test_hif4_torch_dtype_aliases(self):
        for dtype in (42, 298):
            self.assertEqual(
                _REF["_dtype_name"](dtype, _REF["_TORCH_DTYPES"]), "hifloat4"
            )
        for dtype in (43, 299):
            self.assertEqual(
                _REF["_dtype_name"](dtype, _REF["_TORCH_DTYPES"]), "hifloat4_scale"
            )

    def test_hif4_nibbles_and_transposed_torch_decode(self):
        raw = torch.tensor([[0x21, 0xFA], [0x84, 0x76]], dtype=torch.uint8)
        expected = np.array([[0.25, 0.5, -0.5, -1.75], [1, 0, 1.5, 1.75]], np.float32)
        np.testing.assert_array_equal(_REF["array"](raw, "hifloat4"), expected)
        np.testing.assert_array_equal(_CODEC["_decode"](raw.T, "hifloat4"), expected.T)
        self.assertEqual(_CODEC["nz_tile_width"]("hifloat4"), 64)

    def test_scale_per64_subexponents_and_nan(self):
        words = np.array([[[192 | (0xA5 << 8) | (0x6925 << 16)], [196]]], np.uint32)
        expected = [[scalar_scale(words[0, i // 64, 0], i % 64) for i in range(96)]]
        for carrier in (words, words.view(np.int32), words.view(np.float32)):
            np.testing.assert_array_equal(
                _CODEC["expand_hifloat4_scale"](carrier, 96, 1), expected
            )
        self.assertTrue(
            np.isnan(
                _CODEC["expand_hifloat4_scale"](np.array([[[255]]], np.uint32), 32, 1)
            ).all()
        )
        with self.assertRaises(ValueError):
            _CODEC["expand_hifloat4_scale"](words.astype(np.uint8), 32, 1)

    def test_prepack_matches_reference_and_inverse(self):
        rng = np.random.default_rng(9)
        for kb in (1, 2, 4, 8):
            words = rng.integers(0, 2**32, (2, kb, 6, 1), dtype=np.uint32)
            packed = _CODEC["reorder_hif4_scale"](words)
            np.testing.assert_array_equal(
                _CODEC["reorder_hif4_scale"](packed, inverse=True), words
            )
            if kb == 1:
                np.testing.assert_array_equal(packed, words)
            else:
                h = np.stack((words[..., 0] & 65535, words[..., 0] >> 16), -1)
                h = h.reshape(2, kb, 12).transpose(0, 2, 1)
                expected = (h[..., ::2] | (h[..., 1::2] << 16)).reshape(words.shape)
                np.testing.assert_array_equal(packed, expected)
        with self.assertRaisesRegex(ValueError, "paired"):
            _CODEC["reorder_hif4_scale"](np.zeros((1, 3, 8, 1), np.uint32))

    def test_transposed_hif4_scale_views_match_scalar_words(self):
        for k in (4, 32, 64, 66, 96, 128, 256):
            with self.subTest(k=k):
                e, n, q = 2, 8, (k + 63) // 64
                physical = _CODEC["hifloat4_scale_words"]((e, n, q, 1))
                expected = np.array(
                    [
                        [
                            [
                                scalar_scale(
                                    physical.view(np.uint32)[ex, col, kk // 64, 0],
                                    kk % 64,
                                )
                                for col in range(n)
                            ]
                            for kk in range(k)
                        ]
                        for ex in range(e)
                    ],
                    np.float32,
                )
                logical = physical.transpose(0, 2, 1, 3)
                for carrier in (
                    physical,
                    physical.view(np.int32),
                    physical.view(np.uint32),
                ):
                    np.testing.assert_array_equal(
                        _CODEC["expand_transposed_hif4_weight_scale"](
                            carrier, k, source_is_nk=True
                        ),
                        expected,
                    )
                np.testing.assert_array_equal(
                    _CODEC["expand_transposed_hif4_weight_scale"](logical, k), expected
                )
                np.testing.assert_array_equal(
                    _CODEC["expand_transposed_hif4_weight_scale"](
                        np.ascontiguousarray(logical), k
                    ),
                    expected,
                )

    def test_kernel_hook_uses_physical_hif4_scale_words(self):
        for dual in (False, True):
            for k, mode in ((k, mode) for k in (4, 64, 96, 130) for mode in (0, 2)):
                with self.subTest(dual=dual, k=k, mode=mode):
                    e, m, n, q = 2, 3, 128, (k + 63) // 64
                    x = np.full((m, k), 0.25, np.float32)
                    source = np.ones((e, n, q * 64), np.float32)
                    source[:, 1::2, :] = -0.5
                    weight = source.reshape(e, n // 16, 16, q, 64).transpose(
                        0, 3, 1, 2, 4
                    )
                    ws = _CODEC["hifloat4_scale_words"]((e, n, q, 1))
                    xs = (
                        np.full((m, q, 1), 192, np.int32)
                        if dual
                        else np.ones((m, q, 2), np.float32)
                    )
                    mm = np.empty((m, n), np.float32)
                    for row, ex in enumerate((0, 1, 1)):
                        for col in range(n):
                            mm[row, col] = sum(
                                np.float32(0.25)
                                * source[ex, col, kk]
                                * scalar_scale(
                                    ws.view(np.uint32)[ex, col, kk // 64, 0], kk % 64
                                )
                                for kk in range(k)
                            )
                    expected = _REF["swiglu"](mm, mode, 3.0, 1.5, 0.5)
                    expected = (
                        _REF["quantize_hifloat4"](expected)
                        if dual
                        else _REF["quantize"](expected, "float8_e4m3fn", 0, 0.0)
                    )
                    metadata = _REF["_reference_metadata"](
                        "swiglu",
                        "kernel",
                        dict(
                            counts=[1, 2],
                            types=("hifloat4" if dual else "float8_e4m3fn", "hifloat4"),
                            sd="hifloat4_scale",
                            out="hifloat4" if dual else "float8_e4m3fn",
                            trans=True,
                            format="FRACTAL_NZ",
                            c0=64,
                            shape=(e, k, n),
                            gltype=1,
                            mode=mode,
                            bs=0,
                            resweight=1,
                        ),
                    )
                    actual = _REF["_hook_golden"](
                        x,
                        xs,
                        np.array([1, 2]),
                        [weight],
                        [ws],
                        None,
                        None,
                        None,
                        **metadata,
                        swiglu_mode=mode,
                        clamp_limit=3.0,
                        glu_alpha=1.5,
                        glu_bias=0.5,
                    )
                    for got, want in zip(actual, expected):
                        np.testing.assert_array_equal(got, want)

    def test_transposed_hif4_scale_rejects_wrong_metadata(self):
        decode = _CODEC["expand_transposed_hif4_weight_scale"]
        for invalid in (
            np.zeros((2, 2, 8), np.int32),
            np.zeros((2, 2, 8, 1), np.uint8),
        ):
            with self.assertRaises(ValueError):
                decode(invalid, 96)
        with self.assertRaisesRegex(ValueError, "K64"):
            decode(np.zeros((2, 1, 8, 1), np.int32), 96)

    def test_device_split_matches_supplied_gmm_reference(self):
        for kb, k in ((1, 32), (1, 64), (2, 96), (4, 256)):
            words = _CODEC["hifloat4_scale_words"]((2, kb, 8, 1))
            packed = _CODEC["reorder_hif4_scale"](words)
            np.testing.assert_array_equal(
                np.stack(_CODEC["split_hif4_scale"](packed, k)),
                reference_split(packed, k),
            )

    def test_fixture_payload_bytes_never_ff(self):
        words = _CODEC["hifloat4_scale_words"]((2, 4, 8192, 1)).view(np.uint32)
        for shift in (0, 8, 16, 24):
            self.assertFalse(np.any(((words >> shift) & 255) == 255))
        packed = _CODEC["reorder_hif4_scale"](words)
        self.assertTrue(np.isfinite(np.stack(_CODEC["split_hif4_scale"](packed))).all())

    def test_transposed_nz_packed_weights_with_padding(self):
        # Deliberately nonsquare, K<64 and N not divisible by 16.
        e, k, n = 2, 32, 18
        codes = (np.arange(e * n * k).reshape(e, n, k) % 16).astype(np.uint8)
        source = np.pad(codes, ((0, 0), (0, 14), (0, 32)))
        nz = source.reshape(e, 2, 16, 1, 64).transpose(0, 3, 1, 2, 4)
        packed = nz[..., ::2] | (nz[..., 1::2] << 4)
        storage = torch.from_numpy(packed.copy().reshape(-1))
        view = storage.as_strided((e, k // 2, n), (n * (k // 2), 1, k // 2))
        actual = _CODEC["_weights"]([view], "hifloat4", True, 64, "", k, n)[0]
        np.testing.assert_array_equal(
            actual, _CODEC["_HIF4_VALUES"][codes].swapaxes(-1, -2)
        )

    def test_mixed_and_dual_matmul_group_types(self):
        rng = np.random.default_rng(5)
        for dual in (False, True):
            x = rng.choice([-0.5, 0.25, 1], (3, 96)).astype(np.float32)
            w = rng.choice([-0.25, 0.5, 1], (3, 96, 8)).astype(np.float32)
            ws = _CODEC["hifloat4_scale_words"]((3, 2, 8, 1))
            xs = (
                _CODEC["hifloat4_scale_words"]((3, 2, 1))
                if dual
                else np.array([[[0.5, 1], [2, 1]]] * 3, np.float32)
            )
            expected = np.empty((3, 8), np.float32)
            for row, expert in enumerate((0, 2, 2)):
                a = np.array(
                    [
                        scalar_scale(xs.view(np.uint32)[row, i // 64, 0], i % 64)
                        if dual
                        else xs[row, i // 64, (i // 32) % 2]
                        for i in range(96)
                    ]
                )
                b = np.array(
                    [
                        [
                            scalar_scale(
                                ws.view(np.uint32)[expert, i // 64, j, 0], i % 64
                            )
                            for j in range(8)
                        ]
                        for i in range(96)
                    ]
                )
                expected[row] = (x[row] * a) @ (w[expert] * b)
            for group_type, groups in ((1, [1, 0, 2]), (0, [1, 1, 3])):
                result = _REF["mm"](
                    x, w, xs, ws, groups, group_type, hif4_weight=True, hif4_x=dual
                )
                np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)

    def test_mode2_clamp_alpha_bias(self):
        value = np.array([[-10, 20, -20, 10]], np.float32)
        expected = np.array(
            [[-10 / (1 + np.exp(-5)) * (-2 + 3), 2 / (1 + np.exp(1)) * (2 + 3)]]
        )
        np.testing.assert_allclose(
            _REF["swiglu"](value, 2, 2, -0.5, 3), expected, rtol=1e-6
        )

    def test_dedicated_output_quant_constant_and_padding(self):
        for maximum, base_code, quant in ((7, 192, 1.75), (14, 196, 1.75)):
            y, scales = _REF["quantize_hifloat4"](np.full((2, 68), maximum, np.float32))
            self.assertEqual(scales.shape, (2, 2, 1))
            self.assertEqual(scales.dtype, np.float32)
            np.testing.assert_array_equal(y.astype(np.float32), quant)
            # Full block sets all per-8 and per-4 exponent bits.
            expected_word = base_code | (0xFFFFFF00 if maximum else 0)
            np.testing.assert_array_equal(
                scales[:, 0, 0].view(np.uint32), expected_word
            )
            if maximum:
                np.testing.assert_array_equal(
                    scales[:, 1, 0].view(np.uint32), base_code | (1 << 8) | (1 << 16)
                )

    def test_output_subgroup_thresholds_and_word_carrier_precompare(self):
        # max=7 -> E6M2 base=1. Exercise both GE boundaries and distinct
        # per-8 and per-4 bits, unlike a uniform block.
        block = np.zeros((1, 64), np.float32)
        block[0, :4], block[0, 4:8] = 2, 1
        block[0, 8:12], block[0, 12:16] = 4, 2
        block[0, 60:] = 7
        y, scale = _REF["quantize_hifloat4"](block)
        expected_word = 192 | (1 << 9) | (1 << 15) | (1 << 16) | (1 << 18) | (1 << 31)
        np.testing.assert_array_equal(scale.view(np.uint32), expected_word)
        expected_y = block.copy()
        expected_y[0, :4] /= 2
        expected_y[0, 8:12] /= 4
        expected_y[0, 12:16] /= 2
        expected_y[0, 60:] /= 4
        np.testing.assert_array_equal(y.astype(np.float32), expected_y)
        # A NaN as an IEEE FP32 number is still a valid HIF4 scale carrier.
        words = np.array([[[0xFFFFFFC0]]], np.uint32)
        result = hif4_pre_compare(
            np.ones(1), words.view(np.float32), np.ones(1), words.view(np.int32)
        )
        np.testing.assert_array_equal(result[1], 0)
        np.testing.assert_array_equal(result[3], 0)
        for dtype in (np.float32, np.int32):
            result = hif4_pre_compare(
                np.ones(1), words.view(np.int32), np.ones(1), words.view(dtype)
            )
            np.testing.assert_array_equal(result[1], 0)
            np.testing.assert_array_equal(result[3], 0)
            bad = words.copy()
            bad[..., 0] ^= 1
            result = hif4_pre_compare(
                np.ones(1), bad.view(np.float32), np.ones(1), words.view(dtype)
            )
            np.testing.assert_array_equal(result[1], 1)

    def test_hif4_e2e_flat_decoded_and_packed_outputs(self):
        import en_dtypes

        codes = np.arange(5120, dtype=np.uint8).reshape(16, 320) % 16
        expected = codes.view(en_dtypes.float4_e1m2)
        packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
        scale = np.full((16, 5, 1), 0xFFFFFFC0, np.uint32)
        for actual in (expected.astype(np.float32).ravel(), packed.ravel()):
            values = hif4_pre_compare(
                actual, scale.ravel().view(np.float32), expected, scale.view(np.float32)
            )
            self.assertEqual(values[0].shape, expected.shape)
            np.testing.assert_array_equal(
                values[0].astype(np.float32), expected.astype(np.float32)
            )
            np.testing.assert_array_equal(values[1], 0)
        # Same element count with a non-flat, incorrect shape is still invalid.
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            hif4_pre_compare(np.zeros((8, 640), np.float32), scale, expected, scale)
        with self.assertRaisesRegex(ValueError, "element count mismatch"):
            hif4_pre_compare(packed.ravel()[:-1], scale, expected, scale)
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            hif4_pre_compare(
                expected.astype(np.float32).ravel()[:-1], scale, expected, scale
            )
        bad = scale.copy()
        bad[3, 2, 0] ^= 1
        values = hif4_pre_compare(
            expected, bad.ravel().view(np.float32), expected, scale.view(np.float32)
        )
        self.assertEqual(np.count_nonzero(values[1]), 1)

    def test_output_e6m2_upper_midpoint_rounds_to_even_finite_code(self):
        # BF16(372736 * BF16(1/7)) == 53248: the upper E6M2 RINT
        # midpoint. RINT ties select even code 254 rather than odd code 255.
        block = np.zeros((2, 64), np.float32)
        block[0, 44:48] = 100352
        block[0, 48:56] = 372736
        block[1, 60:64] = 372736
        y, scale = _REF["quantize_hifloat4"](block)
        np.testing.assert_array_equal(
            scale[:, 0, 0].view(np.uint32), [0x380040FE, 0x800080FE]
        )
        self.assertTrue(np.isfinite(y.astype(np.float32)).all())
        for maximum in (368640, 372736):
            y, scale = _REF["quantize_hifloat4"](np.full((1, 64), maximum, np.float32))
            self.assertEqual(int(scale.view(np.uint32).item()), 0xFFFFFFFE)
            np.testing.assert_array_equal(y.astype(np.float32), np.float32(1.75))
        # Do not broaden this fix to finite overflow above the midpoint.
        for maximum in (376832, 1048576):
            _, scale = _REF["quantize_hifloat4"](np.full((1, 64), maximum, np.float32))
            self.assertEqual(int(scale.view(np.uint32).item()), 255)

    def test_output_invalid_scale_matches_existing_a6_reference(self):
        for value in (0, 2.0**-50, np.nan, np.inf):
            _, scales = _REF["quantize_hifloat4"](np.full((1, 64), value, np.float32))
            np.testing.assert_array_equal(scales.view(np.uint32), 255)

    def test_k130_odd_q_fixture_rejected_explicitly(self):
        # Production accepts even K=130; only the reference fixture layout
        # is unsupported. Do not infer a hardware/API restriction from this.
        k = 130
        words = np.full((2, (k + 63) // 64, 8, 1), 192, np.uint32)
        for operation in (_CODEC["reorder_hif4_scale"], _CODEC["split_hif4_scale"]):
            with self.assertRaisesRegex(ValueError, "Unsupported HIF4 TTK fixture Q=3"):
                operation(words)
        args = (
            torch.zeros((1, k // 2), dtype=torch.uint8),
            [torch.zeros((2, k // 2, 8), dtype=torch.uint8)],
            [torch.from_numpy(words.view(np.int32))],
            torch.full((1, 3, 1), 192, dtype=torch.int32),
            torch.tensor([0, 1]),
        )
        meta = dict(
            f_route="e2e",
            f_family="swiglu",
            f_ports=_REF["_PORTS"]["swiglu", "e2e"],
            f_param_names=_REF["_NAMES"]["swiglu", "e2e"],
            f_pos_names=_REF["_NAMES"]["swiglu", "e2e"][:5],
            f_sd="hifloat4_scale",
            f_types=("hifloat4", "hifloat4"),
            f_trans=False,
            f_format="ND",
            f_gltype=1,
            f_counts=[0, 1],
        )
        for hook in (_REF["_hook_customize"], _REF["_hook_golden"]):
            with self.assertRaisesRegex(ValueError, "Unsupported HIF4 TTK fixture Q=3"):
                hook(*args, **meta)

    def test_e2e_customize_returns_none_for_five_positional_inputs(self):
        for dual in (False, True):
            x = torch.zeros((2, 32))
            w = [torch.zeros((1, 32, 8))]
            ws = [torch.zeros((1, 1, 8, 1), dtype=torch.int32)]
            xs = torch.zeros(
                (2, 1, 1 if dual else 2), dtype=torch.int32 if dual else torch.uint8
            )
            groups = torch.zeros(1, dtype=torch.int64)
            ref = dict(
                counts=[2],
                types=("hifloat4" if dual else "float8_e4m3fn", "hifloat4"),
                sd="hifloat4_scale",
                out="hifloat4" if dual else "float8_e4m3fn",
                trans=True,
                format="FRACTAL_NZ",
                c0=64,
                shape=(1, 32, 8),
                gltype=1,
                mode=2,
                bs=0,
                resweight=1,
            )
            spec = _REF["make_spec"]("swiglu", "e2e")
            result = spec.customize_inputs(
                x,
                w,
                ws,
                xs,
                groups,
                smooth_scale=None,
                weight_assist_matrix=None,
                bias=None,
                ttk_reference=ref,
            )
            self.assertIsNone(result)
            self.assertEqual(groups.tolist(), [2])
            self.assertTrue(torch.count_nonzero(ws[0]) > 0)
            self.assertTrue(torch.count_nonzero(xs) > 0)

    def test_v2_transposed_hif4_odd_k64_input_generation(self):
        for route in ("kernel", "e2e", "aclnn"):
            for dual in (False, True):
                e, m, k, n = 2, 3, 130, 8
                q = (k + 63) // 64
                ws_shape = (e, n, q, 1) if route == "kernel" else (e, q, n, 1)
                ports = _REF["_PORTS"]["swiglu", route]
                args = [None] * (8 if route != "e2e" else 5)
                args[ports["x"]] = torch.zeros((m, k // 2) if dual else (m, k))
                args[ports["w"]] = [torch.zeros((e, k, n))]
                args[ports["ws"]] = [torch.zeros(ws_shape, dtype=torch.int32)]
                args[ports["xs"]] = torch.zeros(
                    (m, q, 1 if dual else 2), dtype=torch.int32 if dual else torch.uint8
                )
                args[ports["groups"]] = torch.zeros(e, dtype=torch.int64)
                ref = dict(
                    counts=[0, m],
                    types=("hifloat4" if dual else "float8_e4m3fn", "hifloat4"),
                    sd="hifloat4_scale",
                    out="hifloat4" if dual else "float8_e4m3fn",
                    trans=True,
                    format="FRACTAL_NZ",
                    c0=64,
                    shape=(e, k, n),
                    gltype=1,
                    mode=0,
                    bs=0,
                    resweight=1,
                )
                spec = _REF["make_spec"]("swiglu", route)
                result = spec.customize_inputs(*args, ttk_reference=ref)
                self.assertEqual(result is None, route != "kernel")
                np.testing.assert_array_equal(
                    args[ports["ws"]][0].numpy().view(np.uint32),
                    _CODEC["hifloat4_scale_words"](ws_shape).view(np.uint32),
                )
                self.assertEqual(args[ports["groups"]].tolist(), [0, m])

    def test_v2_hif4_mode0_compare_and_v3_dispatch_delegate(self):
        from types import SimpleNamespace

        ref = dict(types=("hifloat4", "hifloat4"), out="hifloat4", mode=0)
        context = SimpleNamespace(
            attributes={"ttk_reference": ref},
            csv_fields={"precision_tolerances": "((0.001,0.001),)"},
        )
        golden = _REF["quantize_hifloat4"](np.full((2, 64), 7.0, np.float32))
        spec = _REF["make_spec"]("swiglu", "kernel")
        dispatch = run_path(
            str(
                _ROOT
                / "gmm/grouped_matmul_swiglu_quant_v2/tests/assets/gmmsq_reference.py"
            )
        )["make_dispatch"](spec, "kernel")
        for owner in (spec, dispatch):
            values = owner.pre_compare(
                golden[0].astype(np.float32).ravel(), golden[1], *golden
            )
            self.assertTrue(owner.compare(*values, compare_context=context)["pass"])
            bad = golden[1].copy().view(np.uint32)
            bad[0, 0, 0] ^= 1
            values = owner.pre_compare(golden[0], bad.view(np.float32), *golden)
            self.assertFalse(owner.compare(*values, compare_context=context)["pass"])
        context.attributes.update(ttk_kind="hif4hif4", ttk_reference={**ref, "mode": 2})
        values = dispatch.pre_compare(
            golden[0].astype(np.float32).ravel(), golden[1], *golden
        )
        self.assertTrue(dispatch.compare(*values, compare_context=context)["pass"])
        other = SimpleNamespace(attributes={}, csv_fields={})
        self.assertTrue(spec.compare(*golden, *golden, compare_context=other)["pass"])

    def test_customize_mixed_xscale_and_kb1(self):
        for dual in (False, True):
            args = (
                torch.zeros((2, 32)),
                torch.zeros((1, 32, 8)),
                torch.zeros((1, 1, 8, 1), dtype=torch.int32),
                None,
                None,
                torch.zeros(
                    (2, 1, 1 if dual else 2), dtype=torch.int32 if dual else torch.uint8
                ),
                None,
                torch.zeros(1, dtype=torch.int64),
            )
            meta = dict(
                f_route="aclnn",
                f_family="swiglu",
                f_ports=_REF["_PORTS"]["swiglu", "aclnn"],
                f_sd="hifloat4_scale",
                f_types=("hifloat4" if dual else "float8_e4m3fn", "hifloat4"),
                f_counts=[2],
                f_gltype=1,
            )
            _REF["_hook_customize"](*args, **meta)
            self.assertEqual(args[7].tolist(), [2])
            if not dual:
                np.testing.assert_array_equal(
                    args[5].numpy(), [[[126, 127]], [[128, 126]]]
                )
            self.assertTrue(
                np.isfinite(
                    _CODEC["expand_hifloat4_scale"](args[2].numpy()[0], 32, 0)
                ).all()
            )

    def test_hook_mixed_and_dual_end_to_end(self):
        for dual in (False, True):
            k, n = 32, 128
            x = (
                torch.full((2, k // 2), 0x44, dtype=torch.uint8)
                if dual
                else torch.ones((2, k))
            )
            w = torch.full((1, n, k // 2), 0x44, dtype=torch.uint8).transpose(-1, -2)
            ws = torch.full((1, 1, n, 1), 192, dtype=torch.int32)
            xs = torch.full(
                (2, 1, 1 if dual else 2),
                192 if dual else 127,
                dtype=torch.int32 if dual else torch.uint8,
            )
            groups = torch.tensor([0, 2])
            # Two experts including an empty one; use identical scales and weights.
            w = w.repeat(2, 1, 1).transpose(-1, -2).contiguous().transpose(-1, -2)
            ws = ws.repeat(2, 1, 1, 1)
            meta = dict(
                f_route="e2e",
                f_family="swiglu",
                f_ports=_REF["_PORTS"]["swiglu", "e2e"],
                f_param_names=_REF["_NAMES"]["swiglu", "e2e"],
                f_pos_names=_REF["_NAMES"]["swiglu", "e2e"][:5],
                f_sd="hifloat4_scale",
                f_types=("hifloat4" if dual else "float8_e4m3fn", "hifloat4"),
                f_trans=True,
                f_shape=(2, k, n),
                f_format="FRACTAL_NZ",
                f_gltype=1,
                f_mode=2,
                f_out="hifloat4" if dual else "float8_e4m3fn",
                clamp_limit=3,
                glu_alpha=0,
                glu_bias=1,
            )
            y, scales = _REF["_hook_golden"](x, [w], [ws], xs, groups, **meta)
            activated = np.full((2, n // 2), 6, np.float32)
            expected = (
                _REF["quantize_hifloat4"](activated)
                if dual
                else _REF["quantize"](activated, "float8_e4m3fn")
            )
            np.testing.assert_array_equal(
                y.astype(np.float32), expected[0].astype(np.float32)
            )
            np.testing.assert_array_equal(scales, expected[1])

    def test_legacy_mx_matmul_and_mode0_unchanged(self):
        x, w = np.ones((2, 64), np.float32), np.ones((1, 64, 8), np.float32)
        result = _REF["mm"](
            x, w, np.full((2, 1, 2), 2), np.full((1, 1, 8, 2), 0.5), [2]
        )
        np.testing.assert_array_equal(result, 64)
        np.testing.assert_allclose(
            _REF["swiglu"](result), 64 * 64 / (1 + np.exp(-64)), rtol=1e-6
        )


class TestHif4AlignedTables(unittest.TestCase):
    def test_all_hif4_table_rows_have_aligned_logical_k(self):
        import ast
        import csv

        folder = _ROOT / "gmm/grouped_matmul_swiglu_quant_v2/tests/st/arch92"
        for table in folder.glob("*.csv"):
            with table.open() as handle:
                for row in csv.DictReader(handle):
                    ref = ast.literal_eval(row["attributes"]).get("ttk_reference", {})
                    if "hifloat4" in ref.get("types", ()):
                        k = ref["shape"][1]
                        if ref["mode"] == 2:
                            alignment = 2 if ref["types"][0] == "hifloat4" else 32
                            self.assertGreater(k, 2, row["testcase_name"])
                            self.assertEqual(k % alignment, 0, row["testcase_name"])
                        elif k < 64:
                            # ACLNN fuzz validated K60 HIF4 and K32 A8HIF4 tails.
                            self.assertEqual(table.name.split("_")[1], "aclnn")
                            self.assertEqual(
                                k, 60 if ref["types"][0] == "hifloat4" else 32
                            )
                            storage = ast.literal_eval(row["tensor_storage_shapes"])
                            shapes = ast.literal_eval(row["tensor_view_shapes"])
                            self.assertNotEqual(storage[2], shapes[2][0])
                        else:
                            self.assertEqual(k % 64, 0, row["testcase_name"])


class TestA6Hif4FormatContract(unittest.TestCase):
    def test_only_registered_hif4_pairs_and_formats(self):
        import ast
        import csv

        allowed = {
            ("hifloat4", "hifloat4"): "ND",
            ("float8_e4m3fn", "hifloat4"): "FRACTAL_NZ",
        }
        folder = _ROOT / "gmm/grouped_matmul_swiglu_quant_v2/tests/st/arch92"
        for table in folder.glob("*.csv"):
            route = table.name.split("_")[1]
            with table.open() as handle:
                for row in csv.DictReader(handle):
                    ref = ast.literal_eval(row["attributes"]).get("ttk_reference", {})
                    pair = tuple(ref.get("types", ()))
                    if "hifloat4" not in pair:
                        continue
                    self.assertIn(pair, allowed)
                    mode2 = ref["mode"] == 2
                    expected = "FRACTAL_NZ" if mode2 else allowed[pair]
                    self.assertEqual(ref["format"], expected)
                    formats = ast.literal_eval(
                        row["input_formats"]
                        if route == "kernel"
                        else row["tensor_formats"]
                    )
                    if route == "e2e" and mode2:
                        # The V3 Eager hook casts the ND carrier to NZ.
                        self.assertEqual(formats[1], "ND")
                    else:
                        slot = formats[3 if route == "kernel" else 1]
                        self.assertEqual(
                            slot[0] if isinstance(slot, (list, tuple)) else slot,
                            expected,
                        )
                    if route == "kernel" and expected == "ND":
                        physical = ast.literal_eval(row["input_shapes"])[3]
                        logical = ast.literal_eval(row["input_ori_shapes"])[3]
                        self.assertEqual(physical, logical)
                    if route == "aclnn":
                        api = (
                            "aclnnGroupedMatmulSwigluQuantWeightNzV3"
                            if mode2
                            else "aclnnGroupedMatmulSwigluQuantV2"
                            if expected == "ND"
                            else "aclnnGroupedMatmulSwigluQuantWeightNzV2"
                        )
                        self.assertEqual(row["api_name"], api)
                        if expected == "ND":
                            self.assertIsNone(
                                ast.literal_eval(row["tensor_storage_shapes"])[1]
                            )
                    if expected == "FRACTAL_NZ":
                        self.assertTrue(ref["trans"])


class TestHif4PositiveTables(unittest.TestCase):
    def test_each_route_retains_validated_aligned_positive_cases(self):
        import ast
        import csv

        folder = _ROOT / "gmm/grouped_matmul_swiglu_quant_v2/tests/st/arch92"
        for route in ("kernel", "aclnn", "e2e"):
            with (
                folder / f"ttk_{route}_grouped_matmul_swiglu_quant_v2_basic_st.csv"
            ).open() as handle:
                rows = [
                    r
                    for r in csv.DictReader(handle)
                    if "_positive_" in r["testcase_name"]
                    and (
                        "_k128_" in r["testcase_name"] or "_k256_" in r["testcase_name"]
                    )
                ]
            self.assertEqual(len(rows), 4)
            for kind in ("a8hif4", "hif4hif4"):
                expected = 2
                self.assertEqual(
                    sum(kind in r["testcase_name"] for r in rows), expected
                )
            for row in rows:
                attrs = ast.literal_eval(row["attributes"])
                ref = attrs["ttk_reference"]
                self.assertEqual(ref["shape"][1] % 64, 0)
                self.assertEqual(ref["shape"][2] % 128, 0)
                self.assertEqual(
                    sum(ref["counts"]),
                    int(row["testcase_name"].split("_m")[1].split("_")[0]),
                )
                self.assertTrue(ref["trans"])
                self.assertNotEqual(row.get("is_enabled"), "FALSE")
                if route == "e2e":
                    self.assertEqual(attrs["weight_dtype"], 298)
                    self.assertEqual(attrs["weight_scale_dtype"], 299)

    def test_generated_e2e_positive_rows_compute_nonzero_golden(self):
        import ast
        import csv

        table = (
            _ROOT
            / "gmm/grouped_matmul_swiglu_quant_v2/tests/st/arch92/ttk_e2e_grouped_matmul_swiglu_quant_v2_basic_st.csv"
        )
        with table.open() as handle:
            rows = [
                r for r in csv.DictReader(handle) if "_positive_" in r["testcase_name"]
            ]
        spec = _REF["make_spec"]("swiglu", "e2e")
        for row in rows:
            attrs = ast.literal_eval(row["attributes"])
            ref = attrs["ttk_reference"]
            e, k, n = ref["shape"]
            m = sum(ref["counts"])
            dual = ref["types"][0] == "hifloat4"
            x = torch.full(
                (m, k // 2 if dual else k),
                0x11 if dual else 0.25,
                dtype=torch.uint8 if dual else torch.float8_e4m3fn,
            )
            weights = [
                torch.full((e, n, k // 2), 0x11, dtype=torch.uint8).transpose(-1, -2)
            ]
            scales = [
                torch.zeros(e, n, k // 64, 1, dtype=torch.int32).transpose(-3, -2)
            ]
            xs = torch.zeros(
                m, k // 64, 1 if dual else 2, dtype=torch.int32 if dual else torch.uint8
            )
            groups = torch.zeros(e, dtype=torch.int64)
            args = (x, weights, scales, xs, groups)
            spec.customize_inputs(*args, **attrs)
            golden = spec.golden(*args, **attrs)
            self.assertEqual(golden[0].shape, (m, n // 2))
            self.assertTrue(np.isfinite(golden[0].astype(np.float32)).all())
            self.assertTrue(np.any(golden[0].astype(np.float32) != 0))

    def test_hif4_nz_preprocess_passes_semantic_dtype(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        calls = []

        def cast(source, fmt, **kwargs):
            calls.append((source.clone(), fmt, kwargs))
            return source

        weight = (
            torch.full((2, 64, 256), 0x21, dtype=torch.uint8)
            .transpose(-1, -2)
            .contiguous()
            .transpose(-1, -2)
        )
        scales = [torch.full((2, 2, 256, 1), 192, dtype=torch.int32)]
        meta = dict(
            f_route="e2e",
            f_family="swiglu",
            f_ports=_REF["_PORTS"]["swiglu", "e2e"],
            f_param_names=_REF["_NAMES"]["swiglu", "e2e"],
            f_pos_names=_REF["_NAMES"]["swiglu", "e2e"][:5],
            f_trans=True,
            f_format="FRACTAL_NZ",
            f_sd="hifloat4_scale",
            f_types=("float8_e4m3fn", "hifloat4"),
        )
        weights = [weight]
        with patch.dict(
            "sys.modules", {"torch_npu": SimpleNamespace(npu_format_cast=cast)}
        ):
            _REF["_hook_preprocess"](
                torch.zeros(2, 128),
                weights,
                scales,
                torch.ones(2, 2, 2),
                torch.tensor([1, 2]),
                **meta,
            )
        self.assertEqual(len(calls), 1)
        # e2e FRACTAL_NZ HIF4 weights hit torch_npu's "not support convert 51"
        # when cast as HIF4 (298); the 1-byte carrier is cast as FP8 (292) and
        # the operator still reads it as HIF4 via weight_dtype=298.
        self.assertEqual(calls[0][2]["input_dtype"], 292)
        self.assertTrue(torch.all(calls[0][0] == 0x21))


class Hif4NzWeightAddressTest(unittest.TestCase):
    """CPU address oracle, not execution of the AscendC DMA instructions."""

    def test_nz_stripes_experts_and_both_swiglu_halves(self):
        # The 25 A6 HIF4xHIF4 regression shapes: (E, K, N).
        shapes = [
            (1, 4, 128),
            (2, 6, 256),
            (3, 32, 384),
            (4, 64, 640),
            (8, 66, 768),
            (16, 96, 1024),
            (2, 98, 128),
            (3, 128, 384),
            (4, 194, 640),
            (8, 224, 1152),
            (16, 256, 1280),
            (1, 322, 1536),
            (2, 384, 2048),
            (3, 450, 384),
            (4, 512, 640),
            (8, 640, 768),
            (16, 768, 1024),
            (2, 1024, 1152),
            (3, 1152, 1536),
            (4, 1280, 2048),
            (8, 1536, 256),
            (16, 1664, 384),
            (32, 1792, 640),
            (64, 1920, 1024),
            (8, 2048, 4096),
        ]
        for experts, k, n in shapes:
            with self.subTest(experts=experts, k=k, n=n):
                aligned_n = (n + 15) // 16 * 16
                aligned_k = (k + 63) // 64 * 64
                stride = aligned_n * aligned_k
                old_mismatch = False
                for expert in {0, experts - 1}:
                    for half in (0, 1):
                        for col in {0, min(128, n // 2 - 1), n // 2 - 1}:
                            full_col = half * (n // 2) + col
                            for kk in {0, k - 1, min(64, k - 1), min(512, k - 1)}:
                                # Independent tensor-layout index [E,K1,N1,N0,K0].
                                expected = np.ravel_multi_index(
                                    (
                                        expert,
                                        kk // 64,
                                        full_col // 16,
                                        full_col % 16,
                                        kk % 64,
                                    ),
                                    (experts, aligned_k // 64, aligned_n // 16, 16, 64),
                                )
                                # NZ DMA: expert base, half/tile column base,
                                # then K stripe pitch and the stripe-local lane.
                                got = (
                                    expert * stride
                                    + half * (n // 2) * 64
                                    + col * 64
                                    + (kk // 64) * aligned_n * 64
                                    + kk % 64
                                )
                                self.assertEqual(got, expected)
                                self.assertLess(got, (expert + 1) * stride)
                                old_mismatch |= (
                                    expert * n * k + full_col * k + kk != expected
                                )
                # At K=64 a transposed ND row coincides with one NZ stripe.
                self.assertEqual(old_mismatch, k != 64)

    def test_actual_nz_copy_recovers_both_halves(self):
        for k in (4, 6, 32, 64, 66, 96, 128, 194, 640):
            e, n = 3, 384
            aligned_k = (k + 63) // 64 * 64
            dense = np.arange(e * n * k, dtype=np.int32).reshape(e, n, k)
            padded = np.full((e, n, aligned_k), -1, np.int32)
            padded[..., :k] = dense
            physical = padded.reshape(e, n // 16, 16, aligned_k // 64, 64)
            physical = physical.transpose(0, 3, 1, 2, 4).copy().reshape(-1)
            for expert in (0, 2):
                for half in (0, 1):
                    # A nonzero column offset inside each SwiGLU half.
                    col, width = 16, 128
                    base = expert * n * aligned_k + (half * (n // 2) + col) * 64
                    l1 = np.empty((aligned_k // 64, width, 64), np.int32)
                    for stripe in range(aligned_k // 64):
                        start = base + stripe * n * 64
                        l1[stripe] = physical[start : start + width * 64].reshape(
                            width, 64
                        )
                    got = l1.transpose(1, 0, 2).reshape(width, aligned_k)
                    np.testing.assert_array_equal(
                        got[:, :k],
                        dense[
                            expert,
                            half * (n // 2) + col : half * (n // 2) + col + width,
                        ],
                    )
                    np.testing.assert_array_equal(got[:, k:], -1)


class Hif4OpDefContractTest(unittest.TestCase):
    def test_dav9201_hif4_rows_register_nz_weight(self):
        path = (
            _ROOT
            / "gmm/grouped_matmul_swiglu_quant_v2/op_host/grouped_matmul_swiglu_quant_v2_def.cpp"
        )
        source = path.read_text(encoding="utf-8")
        source = source[source.index('config91096.Input("x")') :]
        rows = {}
        for match in re.finditer(
            r'config91096\.(?:Input|Output)\("([^"]+)"\)(.*?)(?=config91096\.|this->AICore|\Z)',
            source,
            re.S,
        ):
            columns = {}
            for field in ("DataType", "Format"):
                values = re.search(r"\." + field + r"\(\{(.*?)\}\)", match[2], re.S)
                self.assertIsNotNone(values, match[1])
                columns[field] = re.findall(
                    r"(?:ge|Ops::Transformer)::[A-Z_0-9]+", values[1]
                )
            rows[match[1]] = columns
        count = len(rows["x"]["DataType"])
        for name, columns in rows.items():
            for field, values in columns.items():
                self.assertEqual(len(values), count, (name, field))
        for dual in (False, True):
            expected = {
                "x": "Ops::Transformer::DT_HIFLOAT4"
                if dual
                else "ge::DT_FLOAT8_E4M3FN",
                "x_scale": "Ops::Transformer::DT_HIFLOAT4_SCALE"
                if dual
                else "ge::DT_FLOAT8_E8M0",
                "weight": "Ops::Transformer::DT_HIFLOAT4",
                "weight_scale": "Ops::Transformer::DT_HIFLOAT4_SCALE",
                "y": "Ops::Transformer::DT_HIFLOAT4"
                if dual
                else "ge::DT_FLOAT8_E4M3FN",
                "y_scale": "Ops::Transformer::DT_HIFLOAT4_SCALE"
                if dual
                else "ge::DT_FLOAT8_E8M0",
            }
            matches = [
                i
                for i in range(count)
                if all(rows[n]["DataType"][i] == t for n, t in expected.items())
            ]
            self.assertTrue(matches, expected)
            self.assertTrue(
                any(
                    rows["weight"]["Format"][i] == "ge::FORMAT_FRACTAL_NZ"
                    for i in matches
                ),
                expected,
            )


if __name__ == "__main__":
    unittest.main()
