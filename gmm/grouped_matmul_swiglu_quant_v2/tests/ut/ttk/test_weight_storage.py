# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

_REFERENCE = run_path(
    str(Path(__file__).resolve().parents[4] / "common/tests/ttk/fused_spec.py")
)


def test_transposed_storage_keeps_values_for_either_axis_order():
    original = torch.arange(24).reshape(2, 3, 4)
    for axes in ((-1, -2), (-2, -1)):
        view = _REFERENCE["_with_transposed_storage"](original, *axes)
        torch.testing.assert_close(view, original)
        assert view.stride(-2) == 1
        assert view.stride(-1) == 3
        assert _REFERENCE["_with_transposed_storage"](view, *axes) is view


def test_fp4_transposed_carrier_unpacks_k_axis():
    packed = torch.full((1, 2, 3), 0x21, dtype=torch.uint8)
    view = _REFERENCE["_with_transposed_storage"](packed, -1, -2)
    actual = _REFERENCE["_decode"](view, "float4_e2m1")
    expected = np.array([[[0.5] * 3, [1.0] * 3, [0.5] * 3, [1.0] * 3]])
    np.testing.assert_array_equal(actual, expected)


def _a8w4_kernel_case(dequant_mode, group_list_type, scale_dtype=np.uint64):
    # K=128, N=128, with one nonzero x element per 32-element K group.
    # NZ has N0=64; each INT32 contains eight signed INT4 values.
    x = np.zeros((3, 128), np.int8)
    x[:, ::32] = 1
    weight = np.zeros((3, 2, 8, 16, 8), np.int32)
    signs = (1, 1, 1, -1) if dequant_mode else (1, 0, 0, 0)
    for group, sign in enumerate(signs):
        weight[:, 0, group * 2, 0, :] = 0x11111111 if sign > 0 else -1 if sign else 0
        weight[:, 1, group * 2, 0, :4] = (
            0x22222222 if sign > 0 else -286331154 if sign else 0
        )
        weight[:, 1, group * 2, 0, 4:] = (
            0x44444444 if sign > 0 else -858993460 if sign else 0
        )
    scales = np.ones((3, 128), np.float32)
    if dequant_mode:
        scales = np.broadcast_to(
            np.array([1, 2, 3, 5], np.float32)[None, :, None], (3, 4, 128)
        ).copy()
    packed_scales = scales.view(np.uint32).astype(scale_dtype)
    groups = np.array([1, 1, 3] if group_list_type == 0 else [1, 0, 2], np.int64)
    args = (
        x,
        np.array([1, 2, 0], np.float32),
        groups,
        [weight],
        [packed_scales],
        [],
        None,
    )
    reference = dict(
        counts=(1, 0, 2),
        types=("int8", "int4"),
        sd=np.dtype(scale_dtype).name,
        out="int8",
        trans=False,
        format="FRACTAL_NZ",
        c0=64,
        shape=(3, 128, 128),
        gltype=group_list_type,
        mode=0,
        dequant_mode=dequant_mode,
        quant_mode=0,
    )
    return args, reference


def test_a8w4_perchannel_golden_decodes_fp32_scale_bits():
    spec = _REFERENCE["make_spec"]("swiglu", "kernel")
    for carrier in (np.uint64, np.int64):
        args, reference = _a8w4_kernel_case(0, 1, carrier)
        y, scale = spec.golden(
            *args, ttk_reference=reference, short_soc_version="Ascend950"
        )
        # Rows have matmul outputs [1, 2/4], [2, 4/8], and zero.
        expected = np.array([[64] * 32 + [127] * 32] * 2 + [[0] * 64], np.int8)
        np.testing.assert_array_equal(y, expected)
        np.testing.assert_allclose(
            scale, [0.023025467043464722, 0.11096656100508753, 0], rtol=2e-7
        )


def test_a8w4_pergroup_golden_scales_before_adding_k_groups():
    spec = _REFERENCE["make_spec"]("swiglu", "kernel")
    for group_list_type in (0, 1):
        args, reference = _a8w4_kernel_case(1, group_list_type)
        y, scale = spec.golden(
            *args, ttk_reference=reference, short_soc_version="Ascend950"
        )
        # Each column's weighted K-group sum is 1+2+3-5=1.
        expected = np.array([[64] * 32 + [127] * 32] * 2 + [[0] * 64], np.int8)
        np.testing.assert_array_equal(y, expected)
        np.testing.assert_allclose(
            scale, [0.023025467043464722, 0.11096656100508753, 0], rtol=2e-7
        )


def test_a8w4_customize_encodes_finite_scales_in_low_word_only():
    spec = _REFERENCE["make_spec"]("swiglu", "kernel")
    for carrier in (np.uint64, np.int64):
        args, reference = _a8w4_kernel_case(1, 0, carrier)
        args[4][0].fill(-1 if carrier == np.int64 else np.iinfo(np.uint64).max)
        original_x_scale = args[1].copy()
        spec.customize_inputs(
            *args, ttk_reference=reference, short_soc_version="Ascend950"
        )
        words = args[4][0].astype(np.uint64)
        assert np.all(words >> np.uint64(32) == 0)
        decoded = words.astype(np.uint32).view(np.float32)
        assert np.all(np.isfinite(decoded))
        assert np.any(decoded == 0)
        assert np.any(decoded > 0) and np.any(decoded < 0)
        assert np.any(np.abs(decoded) == np.float32(1e-30))
        magnitude = np.abs(decoded)
        assert np.any((magnitude > 0) & (magnitude < np.finfo(np.float32).tiny))
        np.testing.assert_array_equal(args[1], original_x_scale)
        np.testing.assert_array_equal(args[2], [1, 1, 3])


def _a8w4_gate_scale_case(route, dequant_mode, gate_scale):
    make_case = _a8w4_kernel_case if route == "kernel" else _a8w4_aclnn_case
    args, reference = make_case(dequant_mode, 1)
    args = list(args)
    port = 4 if route == "kernel" else 2
    values = np.ones(args[port][0].shape, np.float32)
    values[..., 64:] = np.float32(gate_scale)
    args[port] = [values.view(np.uint32).astype(np.uint64)]
    return args, reference


def test_a8w4_golden_keeps_zero_and_negative_gate_scales():
    for route in ("kernel", "aclnn"):
        spec = _REFERENCE["make_spec"]("swiglu", route)
        for mode in (0, 1):
            args, reference = _a8w4_gate_scale_case(route, mode, 1)
            positive_y, positive_scale = spec.golden(
                *args, ttk_reference=reference, short_soc_version="Ascend950"
            )
            args, reference = _a8w4_gate_scale_case(route, mode, 0)
            y, scale = spec.golden(
                *args, ttk_reference=reference, short_soc_version="Ascend950"
            )
            np.testing.assert_array_equal(y, np.zeros_like(y))
            np.testing.assert_array_equal(scale, np.zeros_like(scale))
            args, reference = _a8w4_gate_scale_case(route, mode, -1)
            y, scale = spec.golden(
                *args, ttk_reference=reference, short_soc_version="Ascend950"
            )
            np.testing.assert_array_equal(y, -positive_y)
            np.testing.assert_array_equal(scale, positive_scale)


def test_a8w4_golden_keeps_tiny_gate_scales_observable():
    for route in ("kernel", "aclnn"):
        spec = _REFERENCE["make_spec"]("swiglu", route)
        for mode in (0, 1):
            args, reference = _a8w4_gate_scale_case(route, mode, 1)
            normal_y, normal_scale = spec.golden(
                *args, ttk_reference=reference, short_soc_version="Ascend950"
            )
            for factor in (
                np.float32(1e-30),
                np.float32(np.finfo(np.float32).tiny / 2),
            ):
                args, reference = _a8w4_gate_scale_case(route, mode, factor)
                y, scale = spec.golden(
                    *args, ttk_reference=reference, short_soc_version="Ascend950"
                )
                assert np.max(np.abs(y.astype(np.int32))) == 127
                np.testing.assert_allclose(y, normal_y, rtol=0, atol=1)
                np.testing.assert_allclose(
                    scale,
                    normal_scale * factor,
                    rtol=1e-4,
                    atol=float(np.finfo(np.float32).smallest_subnormal) * 4,
                )


def test_a8w4_golden_keeps_nonzero_y_when_output_scale_underflows():
    for route in ("kernel", "aclnn"):
        spec = _REFERENCE["make_spec"]("swiglu", route)
        for mode in (0, 1):
            args, reference = _a8w4_gate_scale_case(
                route,
                mode,
                np.finfo(np.float32).smallest_subnormal,
            )
            y, scale = spec.golden(
                *args, ttk_reference=reference, short_soc_version="Ascend950"
            )
            np.testing.assert_array_equal(scale, np.zeros_like(scale))
            # The first two rows still have nonzero FP32 SwiGLU values.
            # Rounding their output scale to zero must not erase the INT8 signal.
            np.testing.assert_array_equal(
                np.max(np.abs(y[:2].astype(np.int32)), axis=1), [127, 127]
            )
            np.testing.assert_array_equal(y[2], np.zeros_like(y[2]))


def test_a8w4_customize_leaves_nd_e2e_and_a3_paths_unchanged():
    cases = (
        ("kernel", "ND", "Ascend950"),
        ("e2e", "FRACTAL_NZ", "Ascend950"),
        ("kernel", "FRACTAL_NZ", "Ascend910_93"),
    )
    for route, fmt, soc in cases:
        args, reference = _a8w4_kernel_case(0, 1)
        reference["format"] = fmt
        original = args[4][0].copy()
        scale = args[4]
        if route == "e2e":
            args = (args[0], args[3], args[4], args[1], args[2])
        spec = _REFERENCE["make_spec"]("swiglu", route)
        spec.customize_inputs(*args, ttk_reference=reference, short_soc_version=soc)
        np.testing.assert_array_equal(scale[0], original)


def test_a8w4_kernel_metadata_keeps_snake_and_camel_modes():
    args, _ = _a8w4_kernel_case(1, 1)
    fields = dict(
        input_dtypes=("int8", "float32", "int64", ["int4"], ["uint64"]),
        input_formats=("ND", "ND", "ND", ["FRACTAL_NZ"], ["ND"]),
        input_ori_shapes=((3, 128), (3,), (3,), [(3, 128, 128)], [(3, 4, 128)]),
        output_dtypes=("int8", "float32"),
        ttk_group_list=(1, 0, 2),
        group_list_type=1,
    )
    for modes in (dict(dequant_mode=1, quant_mode=0), dict(dequantMode=1, quantMode=0)):
        data = _REFERENCE["_case_reference"](
            "swiglu",
            "kernel",
            args,
            dict(fields, short_soc_version="Ascend950", **modes),
        )
        assert data.get("dequant_mode") == 1
        assert data.get("quant_mode") == 0


def _a8w4_aclnn_case(dequant_mode, group_list_type, scale_dtype=np.uint64):
    inputs, reference = _a8w4_kernel_case(dequant_mode, group_list_type, scale_dtype)
    x, xs, groups, weight, scale, assist, bias = inputs
    # The native API describes the same NZ allocation using a logical INT32 view.
    weight = torch.from_numpy(weight[0]).reshape(3, 128, 16)
    args = (
        x,
        [weight],
        scale,
        assist,
        bias,
        xs,
        None,
        groups,
        dequant_mode,
        0,
        0,
        group_list_type,
        None,
        torch.empty(3, 64, dtype=torch.int8),
        torch.empty(3),
    )
    return args, reference


def test_a8w4_aclnn_golden_reads_the_same_nz_allocation():
    spec = _REFERENCE["make_spec"]("swiglu", "aclnn")
    for mode in (0, 1):
        for group_list_type in (0, 1):
            for carrier in (np.uint64, np.int64):
                args, reference = _a8w4_aclnn_case(mode, group_list_type, carrier)
                y, scale = spec.golden(
                    *args, ttk_reference=reference, short_soc_version="Ascend950"
                )
                expected = np.array([[64] * 32 + [127] * 32] * 2 + [[0] * 64], np.int8)
                np.testing.assert_array_equal(y, expected)
                np.testing.assert_allclose(
                    scale, [0.023025467043464722, 0.11096656100508753, 0], rtol=2e-7
                )


def test_a8w4_aclnn_golden_accepts_ttk_numpy_int4_storage():
    import ml_dtypes

    spec = _REFERENCE["make_spec"]("swiglu", "aclnn")
    for mode in (0, 1):
        args, reference = _a8w4_aclnn_case(mode, 1)
        kernel_args, _ = _a8w4_kernel_case(mode, 1)
        # TTK keeps one signed INT4 per host byte before its device packing.
        storage = _REFERENCE["array"](kernel_args[3][0], "int4").astype(ml_dtypes.int4)
        args = list(args)
        args[1] = [storage.reshape(3, 128, 128)]
        y, scale = spec.golden(
            *args, ttk_reference=reference, short_soc_version="Ascend950"
        )
        expected = np.array([[64] * 32 + [127] * 32] * 2 + [[0] * 64], np.int8)
        np.testing.assert_array_equal(y, expected)
        np.testing.assert_allclose(
            scale, [0.023025467043464722, 0.11096656100508753, 0], rtol=2e-7
        )


def test_a8w4_aclnn_metadata_uses_interleaved_c_api_attributes():
    args, _ = _a8w4_aclnn_case(1, 1)
    fields = dict(
        tensor_dtypes=(
            "int8",
            ["int4"],
            ["uint64"],
            [],
            None,
            "float32",
            None,
            "int64",
            "int8",
            "float32",
        ),
        tensor_formats=(
            "ND",
            ["FRACTAL_NZ"],
            ["ND"],
            [],
            None,
            "ND",
            None,
            "ND",
            "ND",
            "ND",
        ),
        ttk_group_list=(1, 0, 2),
    )
    data = _REFERENCE["_case_reference"](
        "swiglu", "aclnn", args, dict(fields, short_soc_version="Ascend950")
    )
    assert data.get("dequant_mode") == 1
    assert data.get("quant_mode") == 0
    assert data["gltype"] == 1


def test_a8w4_multiweight_keeps_expert_and_scale_group_axes():
    for route in ("kernel", "aclnn"):
        make_case = _a8w4_kernel_case if route == "kernel" else _a8w4_aclnn_case
        spec = _REFERENCE["make_spec"]("swiglu", route)
        for mode in (0, 1):
            args, reference = make_case(mode, 1)
            args = list(args)
            weight_port, scale_port = (3, 4) if route == "kernel" else (1, 2)
            # Multi-weight inputs own independent NZ allocations, as in the API.
            args[weight_port] = [
                v.clone() if isinstance(v, torch.Tensor) else v.copy()
                for v in args[weight_port][0]
            ]
            args[scale_port] = [v.copy() for v in args[scale_port][0]]
            reference["shape"] = (128, 128)
            y, scale = spec.golden(
                *args, ttk_reference=reference, short_soc_version="Ascend950"
            )
            expected = np.array([[64] * 32 + [127] * 32] * 2 + [[0] * 64], np.int8)
            np.testing.assert_array_equal(y, expected)
            np.testing.assert_allclose(
                scale, [0.023025467043464722, 0.11096656100508753, 0], rtol=2e-7
            )


def test_a8w4_scale_preserves_sign_and_all_fp32_mantissa_bits():
    for carrier in (np.uint64, np.int64):
        words = np.array([0x3F801001, 0xBF801001, 0x3DCCCCCD, 0xBDCCCCCD], carrier)
        actual = _REFERENCE["_a8w4_scale"](words)
        np.testing.assert_array_equal(
            actual,
            np.array(
                [
                    1.0004884004592896,
                    -1.0004884004592896,
                    0.10000000149011612,
                    -0.10000000149011612,
                ],
                np.float32,
            ),
        )


def test_a8w4_golden_does_not_truncate_scale_mantissas():
    args, reference = _a8w4_kernel_case(0, 1)
    args[4][0].fill(0x3F801001)
    _, scale = _REFERENCE["make_spec"]("swiglu", "kernel").golden(
        *args, ttk_reference=reference, short_soc_version="Ascend950"
    )
    np.testing.assert_allclose(scale[0], 0.023050990867263633, rtol=2e-7)


def test_a8w4_golden_rejects_invalid_modes_partitions_and_carriers():
    spec = _REFERENCE["make_spec"]("swiglu", "kernel")
    for invalid in (dict(quant_mode=2), dict(dequant_mode=2), dict(trans=True)):
        args, reference = _a8w4_kernel_case(0, 1)
        reference.update(invalid)
        with np.testing.assert_raises(ValueError):
            spec.golden(*args, ttk_reference=reference, short_soc_version="Ascend950")
    args, reference = _a8w4_kernel_case(0, 1)
    args[2][2] = 1
    with np.testing.assert_raises_regex(ValueError, "sum to M"):
        spec.golden(*args, ttk_reference=reference, short_soc_version="Ascend950")
    args, reference = _a8w4_kernel_case(0, 1)
    args[4][0][0, 0] |= np.uint64(1) << np.uint64(32)
    with np.testing.assert_raises_regex(ValueError, "upper 32"):
        spec.golden(*args, ttk_reference=reference, short_soc_version="Ascend950")
    args, reference = _a8w4_kernel_case(0, 1)
    args = list(args)
    args[1] = None
    with np.testing.assert_raises_regex(ValueError, "xScale"):
        spec.golden(*args, ttk_reference=reference, short_soc_version="Ascend950")


def test_a8w8_matmul_keeps_per_token_and_channel_scaling():
    actual = _REFERENCE["mm"](
        np.array([[1, 2], [3, 4]], np.int8),
        np.array([[[1, -1], [2, 1]]], np.int8),
        np.array([0.5, 2], np.float32),
        np.array([[2, 3]], np.float32),
        [2],
    )
    np.testing.assert_array_equal(actual, [[5, 1.5], [44, 6]])


def test_mx_matmul_keeps_independent_32_element_scale_pairs():
    actual = _REFERENCE["mm"](
        np.ones((1, 64), np.float32),
        np.ones((1, 64, 2), np.float32),
        np.array([[[1, 2]]], np.float32),
        np.array([[[[1, 3], [2, 4]]]], np.float32),
        [1],
    )
    np.testing.assert_array_equal(actual, [[224, 320]])


def _swiglu_comparison(monkeypatch, route, integer_error, scale_error=0):
    from types import SimpleNamespace

    from ttk.core_modules.common.comparison import CompareHooks, compare_with_hooks
    from ttk.core_modules.common.comparison.resolve import resolve_tolerance
    from ttk.switches import SWITCHES

    switches = SWITCHES()
    switches.short_soc_version = "Ascend950"
    switches.compare_method = "close"
    monkeypatch.setattr(SWITCHES, "_active", switches)
    fields = dict(
        output_dtypes="('int8', 'float32')",
        input_dtypes="('int8', 'float32', 'int64', ('int4',), ('uint64',), (), None, None)",
        input_formats="('ND', 'ND', 'ND', ('FRACTAL_NZ',), ('ND',), (), None, None)",
        precision_tolerances="((0, 0), (0.0001, 0))",
        absolute_precision="(1, 1e-8)",
    )
    if route == "aclnn":
        fields.update(
            tensor_dtypes="('int8', ('int4',), ('uint64',), (), None, 'float32', None, 'int64', 'int8', 'float32')",
            tensor_formats="('ND', ('FRACTAL_NZ',), ('ND',), (), None, 'ND', None, 'ND', 'ND', 'ND')",
        )
    case = SimpleNamespace(
        testcase_name="a8w4_compare",
        op_name="GroupedMatmulSwigluQuantV2",
        input_arrays=(),
        attributes={},
        original_dict=fields,
    )
    spec = _REFERENCE["make_spec"]("swiglu", route)
    hooks = CompareHooks(
        output_dtypes=("int8", "float32"), custom_compare=getattr(spec, "compare", None)
    )
    standards = resolve_tolerance(
        None,
        ((0, 0), (1e-4, 0)),
        (1, 1e-8),
        ("int8", "float32"),
        "close",
        input_dtypes=("int8", "float32"),
    )
    expected = [np.zeros((1, 2), np.int8), np.ones(1, np.float32)]
    outputs = [
        np.full((1, 2), integer_error, np.int8),
        np.array([1 + scale_error], np.float32),
    ]
    return compare_with_hooks(case, outputs, expected, standards, hooks)[2]


def test_a8w4_comparison_allows_one_quantization_step_only(monkeypatch):
    for route in ("kernel", "aclnn"):
        assert _swiglu_comparison(monkeypatch, route, 1)
        assert not _swiglu_comparison(monkeypatch, route, 2)


def test_a8w4_comparison_keeps_scale_tolerance_independent(monkeypatch):
    for route in ("kernel", "aclnn"):
        assert _swiglu_comparison(monkeypatch, route, 0, scale_error=0.00005)
        assert not _swiglu_comparison(monkeypatch, route, 0, scale_error=0.0002)


def test_non_a8w4_comparison_delegates_to_mainline(monkeypatch):
    from types import SimpleNamespace
    from ttk.switches import SWITCHES

    switches = SWITCHES()
    monkeypatch.setattr(SWITCHES, "_active", switches)
    for route in ("kernel", "aclnn"):
        spec = _REFERENCE["make_spec"]("swiglu", route)
        ports = _REFERENCE["_PORTS"]["swiglu", route]
        prefix = "input" if route == "kernel" else "tensor"
        for soc, xd, wd, sd, fmt in (
            ("Ascend950", "int8", "int8", "float32", "FRACTAL_NZ"),
            (
                "Ascend950",
                "float8_e4m3fn",
                "float8_e4m3fn",
                "float8_e8m0",
                "FRACTAL_NZ",
            ),
            ("Ascend950", "int8", "int4", "uint64", "ND"),
            ("Ascend950", "int8", "int4", "float32", "FRACTAL_NZ"),
            ("Ascend910_93", "int8", "int4", "uint64", "FRACTAL_NZ"),
            (None, "int8", "int4", "uint64", "FRACTAL_NZ"),
            ("cpu", "int8", "int4", "uint64", "FRACTAL_NZ"),
        ):
            switches.short_soc_version = soc
            types = [None] * (ports["ws"] + 1)
            types[0], types[ports["w"]], types[ports["ws"]] = xd, [wd], [sd]
            outputs = (xd, sd if sd == "float8_e8m0" else "float32")
            fields = {
                prefix + "_dtypes": repr(
                    types if route == "kernel" else types + list(outputs)
                ),
                prefix + "_formats": repr((fmt,)),
                "precision_tolerances": "((0.001, 0),)",
                "absolute_precision": "(1, 0.001)",
            }
            if route == "kernel":
                fields["output_dtypes"] = repr(outputs)
            reference = dict(types=(xd, wd), sd=sd, format=fmt)
            for attrs in ({}, {"ttk_reference": reference}):
                ctx = SimpleNamespace(attributes=attrs, csv_fields=fields)
                # Check both a one-step integer difference and a decoded MX scale difference.
                for delta in (1, 2):
                    values = (
                        np.array([delta]),
                        np.array([np.nextafter(np.float32(1), np.float32(2))]),
                        np.array([0]),
                        np.ones(1),
                    )
                    baseline = _REFERENCE["_hook_compare_hif4_swiglu"](
                        *values, compare_context=ctx
                    )
                    assert spec.compare(*values, compare_context=ctx) == baseline


def _swiglu_dtype_context(route):
    from types import SimpleNamespace

    _, reference = _a8w4_kernel_case(0, 1)
    fields = dict(
        input_dtypes=("int8", "float32", "int64", ["int4"], ["uint64"], [], None, None),
        output_dtypes=("int8", "float32"),
        precision_tolerances=((0, 0), (1e-4, 0)),
        absolute_precision=(1, 1e-8),
    )
    if route == "aclnn":
        fields["tensor_dtypes"] = (
            "int8",
            ["int4"],
            ["uint64"],
            [],
            None,
            "float32",
            None,
            "int64",
            "int8",
            "float32",
        )
    return SimpleNamespace(
        testcase_name="swiglu_dtype_fields",
        csv_fields=fields,
        attributes={"ttk_reference": reference},
    )


def _compare_swiglu_dtype_context(monkeypatch, route, context):
    from ttk.switches import SWITCHES

    switches = SWITCHES()
    switches.short_soc_version = "Ascend950"
    switches.compare_method = "close"
    monkeypatch.setattr(SWITCHES, "_active", switches)
    expected = (np.zeros((1, 2), np.int8), np.ones(1, np.float32))
    return _REFERENCE["make_spec"]("swiglu", route).compare(
        *expected, *expected, compare_context=context
    )


def test_swiglu_comparison_reports_missing_dtype_fields(monkeypatch):
    cases = (
        ("kernel", "input_dtypes"),
        ("kernel", "output_dtypes"),
        ("aclnn", "tensor_dtypes"),
    )
    for route, name in cases:
        for value in (None, "", [], (), "None", "[]", "()"):
            context = _swiglu_dtype_context(route)
            context.csv_fields[name] = value
            with np.testing.assert_raises_regex(
                ValueError, f"swiglu_dtype_fields.*{name}"
            ):
                _compare_swiglu_dtype_context(monkeypatch, route, context)
        context = _swiglu_dtype_context(route)
        del context.csv_fields[name]
        with np.testing.assert_raises_regex(ValueError, f"swiglu_dtype_fields.*{name}"):
            _compare_swiglu_dtype_context(monkeypatch, route, context)


def test_swiglu_comparison_reports_incomplete_aclnn_dtype_fields(monkeypatch):
    context = _swiglu_dtype_context("aclnn")
    context.csv_fields["tensor_dtypes"] = ("int8",)
    with np.testing.assert_raises_regex(
        ValueError, "swiglu_dtype_fields.*tensor_dtypes"
    ):
        _compare_swiglu_dtype_context(monkeypatch, "aclnn", context)


def test_swiglu_comparison_preserves_csv_dtype_field_priority(monkeypatch):
    for route, name in (("kernel", "input_dtypes"), ("aclnn", "tensor_dtypes")):
        for value in (None, ""):
            context = _swiglu_dtype_context(route)
            context.attributes[name] = context.csv_fields[name]
            context.csv_fields[name] = value
            with np.testing.assert_raises_regex(
                ValueError, f"swiglu_dtype_fields.*{name}"
            ):
                _compare_swiglu_dtype_context(monkeypatch, route, context)


def test_swiglu_comparison_keeps_optional_dtype_placeholders(monkeypatch):
    for route in ("kernel", "aclnn"):
        results = _compare_swiglu_dtype_context(
            monkeypatch, route, _swiglu_dtype_context(route)
        )
        assert len(results) == 2 and all(result["pass"] for result in results)


def test_swiglu_comparison_keeps_attribute_dtype_fallback(monkeypatch):
    for route in ("kernel", "aclnn"):
        context = _swiglu_dtype_context(route)
        fields = (
            ("input_dtypes", "output_dtypes")
            if route == "kernel"
            else ("tensor_dtypes",)
        )
        for name in fields:
            context.attributes[name] = context.csv_fields.pop(name)
        results = _compare_swiglu_dtype_context(monkeypatch, route, context)
        assert len(results) == 2 and all(result["pass"] for result in results)


@pytest.mark.parametrize(
    "dtype", ["float4_e1m2", "float4_e2m1", "hifloat8", "float8_e8m0"]
)
def test_decoded_flat_output_keeps_semantic_elements(dtype):
    import en_dtypes

    expected = ((np.arange(16).reshape(2, 8) % 4 + 1) * 0.25).astype(
        getattr(en_dtypes, dtype)
    )
    actual, golden = _REFERENCE["_hook_pre_compare"](expected.ravel(), expected)
    np.testing.assert_array_equal(actual, golden)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int8, np.int32])
@pytest.mark.parametrize("shape", [(6, 128), (6, 256), (6, 512)])
def test_flat_native_output_preserves_shape_mismatch(dtype, shape):
    expected = np.ones(shape, dtype=dtype)
    actual, golden = _REFERENCE["_hook_pre_compare"](expected.ravel(), expected)
    assert actual.shape == (expected.size,)
    assert golden.shape == shape
    with pytest.raises(ValueError):
        _REFERENCE["_compare_close_swiglu"](
            actual,
            golden,
            compare_context=SimpleNamespace(attributes={}, csv_fields={}),
        )


def test_flat_fp4_normalization_does_not_hide_value_or_size_errors():
    import en_dtypes

    expected = np.ones((2, 8), dtype=en_dtypes.float4_e1m2)
    wrong = expected.ravel().copy()
    wrong[0] = 0
    actual, golden = _REFERENCE["_hook_pre_compare"](wrong, expected)
    result = _REFERENCE["_compare_close_swiglu"](
        actual,
        golden,
        compare_context=SimpleNamespace(attributes={}, csv_fields={}),
    )
    assert not result["pass"]
    assert result["metrics"]["outputs"][0]["bad_elements"] == 1
    short, _ = _REFERENCE["_hook_pre_compare"](wrong[:-1], expected)
    assert short.shape == (15,)
    with pytest.raises(ValueError):
        _REFERENCE["_compare_close_swiglu"](
            short,
            expected,
            compare_context=SimpleNamespace(attributes={}, csv_fields={}),
        )
    matrix, _ = _REFERENCE["_hook_pre_compare"](wrong.reshape(4, 4), expected)
    assert matrix.shape == (4, 4)
