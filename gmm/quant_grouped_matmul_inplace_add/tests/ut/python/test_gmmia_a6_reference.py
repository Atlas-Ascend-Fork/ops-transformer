#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Independent K-group/HIF4 oracle for GMMIA TTK hooks; no NPU required."""

import csv
from pathlib import Path
from runpy import run_path
import unittest

import numpy as np
import torch

_ASSETS = Path(__file__).resolve().parents[2] / "assets"
_REF = run_path(str(_ASSETS / "gmmia_reference.py"))
_ROUTES = {
    r: run_path(str(_ASSETS / f"gmmia_{r}_golden.py"))
    for r in ("kernel", "aclnn", "e2e")
}


def scalar_scale(scale, offset, k, column, hif4):
    if not hif4:
        return scale[offset + k // 64, column, k // 32 % 2]
    word = int(scale.view(np.uint32)[offset + k // 64, column, 0])
    code = word & 255
    base = np.ldexp(1.0 + (code & 3) / 4.0, (code >> 2) - 48)
    pos = k % 64
    return base * 2 ** (
        ((word >> (8 + pos // 8)) & 1) + ((word >> (16 + pos // 4)) & 1)
    )


def oracle(a, b, sx, sw, counts, y, hifx, hifw):
    out = y.astype(np.float64).copy()
    start = 0
    for e, count in enumerate(counts):
        offset = start // 64 + e
        blocks = (count + 63) // 64
        if not count:
            continue
        if hifw:
            # Non-transposed HIF4 weight scale uses the A6 paired halfword layout.
            weight_scale = _REF["_CODEC"]["split_hif4_scale"](
                sw[offset : offset + blocks][None, ...], count
            )[0]
        for k in range(count):
            left = np.array(
                [scalar_scale(sx, offset, k, m, hifx) for m in range(a.shape[1])]
            )
            right = (
                weight_scale[k]
                if hifw
                else np.array(
                    [scalar_scale(sw, offset, k, n, False) for n in range(b.shape[1])]
                )
            )
            out[e] += np.outer(a[start + k] * left, b[start + k] * right)
        start += count
    return out.astype(np.float32)


class TestGmmiaA6Reference(unittest.TestCase):
    def test_hierarchical_scales_and_routes(self):
        for hifx, hifw in ((False, False), (False, True), (True, True)):
            for counts in ([0, 65, 65], [63, 0, 67], [1, 64, 65]):
                for gltype in (0, 1):
                    with self.subTest(
                        hifx=hifx, hifw=hifw, counts=counts, gltype=gltype
                    ):
                        rng = np.random.default_rng(37)
                        a = rng.integers(-3, 4, (130, 4)).astype(np.float32) * 0.25
                        b = rng.integers(-3, 4, (130, 6)).astype(np.float32) * 0.25
                        scales = []
                        for width, hif in ((4, hifx), (6, hifw)):
                            if hif:
                                index = np.arange(5 * width, dtype=np.uint32).reshape(
                                    5, width, 1
                                )
                                word = (
                                    (192 + index % 4)
                                    | ((index * 17 % 255) << 8)
                                    | ((index * 137 % 65535) << 16)
                                )
                                scales.append(word.view(np.float32))
                            else:
                                scales.append(
                                    np.exp2(rng.integers(-1, 2, (5, width, 2))).astype(
                                        np.float32
                                    )
                                )
                        sx, sw = scales
                        y = rng.uniform(0.25, 0.75, (3, 4, 6)).astype(np.float32)
                        original = y.copy()
                        expected = oracle(a, b, sx, sw, counts, y, hifx, hifw)
                        groups = np.array(
                            counts if gltype else np.cumsum(counts), np.int64
                        )
                        types = (
                            "hifloat4" if hifx else "float8_e4m3fn",
                            "hifloat4" if hifw else "float8_e4m3fn",
                            "hifloat4_scale" if hifx else "float8_e8m0",
                            "hifloat4_scale" if hifw else "float8_e8m0",
                        )
                        meta = {"ttk_input_types": types}
                        results = [
                            _ROUTES["kernel"]["KernelSpec"].golden(
                                a, b, sw, groups, y, sx, group_list_type=gltype, **meta
                            )[0]
                        ]
                        api_sx = sx if hifx else sx.swapaxes(0, 1)
                        results.append(
                            _ROUTES["aclnn"]["AclnnSpec"].golden(
                                a.T, b, api_sx, sw, groups, y, gltype, 0, **meta
                            )[0]
                        )
                        results.append(
                            _ROUTES["e2e"]["E2eSpec"].golden(
                                y,
                                a.T,
                                b,
                                sw,
                                groups,
                                x1_scale=api_sx,
                                group_list_type=gltype,
                                **meta,
                            )[0]
                        )
                        for result in results:
                            np.testing.assert_allclose(
                                result, expected, rtol=1e-5, atol=1e-5
                            )
                        np.testing.assert_array_equal(y, original)
                        empty = np.flatnonzero(np.array(counts) == 0)
                        for e in empty:
                            np.testing.assert_array_equal(results[0][e], original[e])

    def test_packed_hif4_torch_transpose(self):
        raw = torch.tensor(
            [[0x10, 0x32], [0x54, 0x76], [0x98, 0xBA], [0xDC, 0xFE]], dtype=torch.uint8
        )
        expected = np.array(
            [
                [0, 0.25, 0.5, 0.75],
                [1, 1.25, 1.5, 1.75],
                [0, -0.25, -0.5, -0.75],
                [-1, -1.25, -1.5, -1.75],
            ],
            np.float32,
        )
        np.testing.assert_array_equal(_REF["as_array"](raw.T, "hifloat4"), expected.T)

    def test_packed_hif4_numpy_transpose(self):
        raw = np.array([[0x10, 0x32], [0x54, 0x76]], np.uint8)
        expected = np.array([[0, 0.25, 0.5, 0.75], [1, 1.25, 1.5, 1.75]], np.float32)
        np.testing.assert_array_equal(_REF["as_array"](raw.T, "hifloat4"), expected.T)

    def test_scale_payload_never_cast_numerically(self):
        bits = np.array([0x7FC040C0, 0x800080FE, 0x380040FE], np.uint32).reshape(
            3, 1, 1
        )
        result = _REF["as_array"](bits.view(np.float32), "hifloat4_scale")
        np.testing.assert_array_equal(result.view(np.uint32), bits)

    def test_signed_e8m0_carriers(self):
        codes = np.array([0, 126, 127, 128, 254, 255], np.uint8)
        result = _REF["as_array"](codes.view(np.int8), "float8_e8m0")
        self.assertTrue(np.isnan(result[-1]))
        np.testing.assert_allclose(
            result[:-1], np.exp2(codes[:-1].astype(np.int32) - 127).astype(np.float32)
        )

    def test_legacy_fp8_route_unchanged(self):
        a = np.ones((64, 4), np.float32)
        b = np.ones((64, 6), np.float32)
        sx = np.ones((2, 4, 2), np.float32)
        sw = np.ones((2, 6, 2), np.float32)
        y = np.full((1, 4, 6), 0.5, np.float32)
        out = _ROUTES["kernel"]["KernelSpec"].golden(a, b, sw, np.array([64]), y, sx)[0]
        np.testing.assert_array_equal(out, np.full_like(y, 64.5))

    def test_hif4_input_hook_preserves_words(self):
        hook = run_path(str(_ASSETS / "inputs.py"))["_prepare_gmmia_inputs"]
        a = np.ones((130, 4), np.float32)
        b = np.ones((130, 6), np.float32)
        sx = np.ones((5, 4, 1), np.float32)
        sw = np.ones((5, 6, 1), np.float32)
        groups = np.zeros(3, np.int64)
        hook(
            a,
            b,
            sx,
            sw,
            groups,
            1,
            input_types=("hifloat4", "hifloat4", "hifloat4_scale", "hifloat4_scale"),
        )
        self.assertTrue(np.any((sw.view(np.uint32) >> 8) != 0))
        self.assertTrue(
            np.isfinite(_REF["_CODEC"]["expand_hifloat4_scale"](sw, 130, 0)).all()
        )
        self.assertEqual(int(groups.sum()), 130)

    def test_hif4_input_word_carriers_match(self):
        hook = run_path(str(_ASSETS / "inputs.py"))["_prepare_gmmia_inputs"]
        shape = (2, 1, 1)
        expected = _REF["_CODEC"]["hifloat4_scale_words"](shape).view(np.uint32)
        for dtype in (np.float32, np.int32, torch.float32, torch.int32):
            is_torch = isinstance(dtype, torch.dtype)
            scale1 = (
                torch.zeros(shape, dtype=dtype) if is_torch else np.zeros(shape, dtype)
            )
            scale2 = (
                torch.zeros(shape, dtype=dtype) if is_torch else np.zeros(shape, dtype)
            )
            hook(
                np.ones((64, 1), np.float32),
                np.ones((64, 1), np.float32),
                scale1,
                scale2,
                np.zeros(1, np.int64),
                1,
                input_types=(
                    "hifloat4",
                    "hifloat4",
                    "hifloat4_scale",
                    "hifloat4_scale",
                ),
            )
            for value in (scale1, scale2):
                words = value.numpy() if is_torch else value
                np.testing.assert_array_equal(words.view(np.uint32), expected)
        with self.assertRaisesRegex(ValueError, "32-bit"):
            hook(
                np.ones((64, 1)),
                np.ones((64, 1)),
                np.zeros(shape, np.uint16),
                np.zeros(shape, np.uint16),
                np.zeros(1, np.int64),
                1,
                input_types=(
                    "hifloat4",
                    "hifloat4",
                    "hifloat4_scale",
                    "hifloat4_scale",
                ),
            )

    def test_invalid_groups_rejected(self):
        a = np.ones((2, 4), np.float32)
        b = np.ones((2, 6), np.float32)
        for groups in ([-1, 3], [1, 2]):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                _REF["inplace"](
                    a, b, None, np.ones(2), np.array(groups), np.ones((2, 4, 6)), 1
                )

    def test_hif8_pertensor_oracle_for_all_routes(self):
        # Analytical oracle with distinct scales per expert and nonzero old y.
        # This validates golden semantics, not the installed device kernel.
        counts = [64, 128, 192]
        groups = np.cumsum(counts).astype(np.int64)
        a = np.full((384, 4), 0.5, np.float32)
        b = np.full((384, 6), 0.25, np.float32)
        sx = np.array([[0.5], [0.25], [2.0]], np.float32)
        sw = np.array([[0.25], [2.0], [0.5]], np.float32)
        y = np.full((3, 4, 6), 0.75, np.float32)
        expected = np.stack(
            [
                np.full(
                    (4, 6), 0.75 + count * 0.5 * 0.25 * sx[i, 0] * sw[i, 0], np.float32
                )
                for i, count in enumerate(counts)
            ]
        )
        meta = {"ttk_input_types": ("hifloat8", "hifloat8", "float32", "float32")}
        results = [
            _ROUTES["kernel"]["KernelSpec"].golden(a, b, sw, groups, y, sx, **meta)[0],
            _ROUTES["aclnn"]["AclnnSpec"].golden(
                a.T, b, sx, sw, groups, y, 0, 0, **meta
            )[0],
            _ROUTES["e2e"]["E2eSpec"].golden(
                y, a.T, b, sw, groups, x1_scale=sx, **meta
            )[0],
        ]
        for actual in results:
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(y, np.full_like(y, 0.75))

    def test_hif4_table_partitions_and_scale_shapes_are_aligned(self):
        import ast

        for table in (_ASSETS.parent / "st/arch92").glob("*.csv"):
            with table.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertFalse(any("s0008_a6" in r["testcase_name"] for r in rows))
            hif4 = [r for r in rows if "hif4" in r["testcase_name"]]
            self.assertEqual(len(hif4), 2)
            route = table.name.split("_")[1]
            for row in hif4:
                attrs = ast.literal_eval(row["attributes"])
                groups = attrs["ttk_group_list"]
                gltype = attrs.get("groupListType", attrs.get("group_list_type"))
                counts = np.array(groups) if gltype else np.diff([0] + groups)
                k = int(counts.sum())
                self.assertEqual(k % 64, 0)
                self.assertTrue(np.all(counts % 64 == 0))
                self.assertEqual(row["is_enabled"], "TRUE")
                shapes = ast.literal_eval(
                    row["input_shapes"]
                    if route == "kernel"
                    else row["tensor_view_shapes"]
                )
                self.assertEqual(
                    shapes[0][0]
                    if route == "kernel"
                    else shapes[1][0]
                    if route == "aclnn"
                    else shapes[2][0],
                    k,
                )
                scale_shape = shapes[2] if route == "kernel" else shapes[3]
                self.assertEqual(scale_shape[0], k // 64 + len(groups))

    def test_arch92_case_counts_and_kernel_alias(self):
        folder = _ASSETS.parent / "st/arch92"
        for route in ("kernel", "aclnn", "e2e"):
            with (
                folder / f"ttk_{route}_quant_grouped_matmul_inplace_add_basic_st.csv"
            ).open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 9)
            self.assertEqual(len({r["testcase_name"] for r in rows}), 9)
            self.assertTrue(all(r["soc_series"] == "('Ascend960DT',)" for r in rows))
            if route == "kernel":
                self.assertTrue(
                    all(r["output_inplace_indexes"] == "(4,)" for r in rows)
                )


if __name__ == "__main__":
    unittest.main()
