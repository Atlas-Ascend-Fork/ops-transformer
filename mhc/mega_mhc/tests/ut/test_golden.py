# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU reference checks independent of MegaMhc device execution."""

import importlib.util
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
import torch

_SPEC = importlib.util.spec_from_file_location(
    "mega_mhc_golden", Path(__file__).parents[1] / "assets" / "golden.py"
)
golden = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(golden)


def test_fp32_fma_keeps_the_fused_rounding_residual():
    left = torch.full((128,), 1.0 + 2.0**-23, dtype=torch.float32)
    right = torch.full_like(left, 1.0 - 2.0**-23)
    initial = -torch.ones_like(left)
    assert torch.equal(
        golden._fp32_fma(initial, left, right), torch.full_like(left, -(2.0**-46))
    )
    assert torch.count_nonzero(initial + left * right) == 0


def test_fp32_fma_rounds_midpoints_using_the_lost_addend():
    ulp = 2.0**-23
    acc = torch.tensor([[-(2.0**-60)], [0.0], [2.0**-60]])
    left = torch.tensor([1.5, -1.5])
    right = torch.tensor(1.0 + ulp)
    lower, upper = 1.5 + ulp, 1.5 + 2 * ulp
    expected = torch.tensor([[lower, -upper], [upper, -upper], [upper, -lower]])
    assert torch.equal(golden._fp32_fma(acc, left, right), expected)


def test_vector_post_preserves_midpoint_rounding_after_cancellation():
    x = torch.zeros((1, 16), dtype=torch.bfloat16)
    residual = torch.tensor([-1.0, 1.5, -1.5, 0.0], dtype=x.dtype).view(1, 4, 1)
    comb = torch.tensor([2.0**-60, 1.0 + 2.0**-23, 1.0, 0.0]).view(1, 4, 1)
    actual = golden._vector_post(
        x, residual.expand(1, 4, 16), torch.zeros(1, 4, 1), comb.expand(1, 4, 4)
    )
    assert torch.equal(actual, torch.full((1, 4, 16), 2.0**-23, dtype=x.dtype))


def test_inverse_rms_refines_the_last_fp32_bit():
    squares = torch.tensor([2432.0], dtype=torch.float32)
    actual = golden._inverse_rms(squares, 128, 1e-6, refine=True)
    # Scalar fmaf reference after residual correction, one ULP above the Newton step.
    expected = torch.tensor([0.22941572964191437], dtype=torch.float32)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("length", [16, 48, 80, 96, 128, 144, 256])
@pytest.mark.parametrize("mode", ["rms", "h_in"])
def test_square_sum_masks_tails_and_keeps_rows_independent(length, mode):
    value = torch.ones((3, length), dtype=torch.float16)
    value[1, -1] = 2
    value[2] = -1
    expected = torch.tensor([[length], [length + 3], [length]], dtype=torch.float32)
    assert torch.equal(golden._squares(value, mode), expected)


def test_hf32_projection_ties_round_away_from_zero():
    value = torch.tensor([1.0 + 2.0**-11, -(1.0 + 2.0**-11), 0.0, float("inf")])
    expected = torch.tensor([1.0 + 2.0**-10, -(1.0 + 2.0**-10), 0.0, float("inf")])
    assert torch.equal(golden._hf32(value), expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quantization_encodings_rounding_saturation_and_scale_padding(dtype):
    value = torch.zeros((2, 48), dtype=dtype)
    value[0, 0] = 1
    value[0, 1] = 1.0625 / 256
    value[0, 2] = 1.1875 / 256
    value[0, 3] = -1.875
    value[0, 32] = 2
    quantized, scale = golden._mx_quant(value)
    assert torch.equal(
        scale.view(torch.uint8),
        torch.tensor([[[119, 120]], [[0, 0]]], dtype=torch.uint8),
    )
    assert torch.equal(
        quantized[0, :4].float(), torch.tensor([256.0, 1.0, 1.25, -448.0])
    )
    assert quantized[0, 32].float() == 256
    assert torch.count_nonzero(quantized[1].float()) == 0


def test_quantization_nan_group_and_unused_scale_slot():
    value = torch.ones((1, 16), dtype=torch.float16)
    value[0, 0] = float("nan")
    quantized, scale = golden._mx_quant(value)
    assert torch.count_nonzero(quantized.float()) == 0
    assert torch.equal(
        scale.view(torch.uint8), torch.tensor([[[255, 0]]], dtype=torch.uint8)
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("length", [16, 32, 48, 80, 144, 256, 272])
@pytest.mark.parametrize("special", [float("nan"), float("inf"), -float("inf")])
def test_quantization_invalid_group_preserves_finite_groups_and_scale_padding(
    dtype, length, special
):
    value = torch.ones((1, length), dtype=dtype)
    value[0, 0] = special
    quantized, scale = golden._mx_quant(value)
    assert torch.count_nonzero(quantized[0, : min(length, 32)].float()) == 0
    assert torch.isfinite(quantized[0, 32:].float()).all()
    expected = torch.zeros((1, (length + 63) // 64, 2), dtype=torch.uint8)
    expected.view(-1)[: (length + 31) // 32] = 119
    expected.view(-1)[0] = 255
    assert torch.equal(scale.view(torch.uint8), expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("length", [16, 32, 48, 80, 144, 256, 272])
def test_quantization_zero_groups_and_scale_padding(dtype, length):
    quantized, scale = golden._mx_quant(torch.zeros((1, length), dtype=dtype))
    assert torch.count_nonzero(quantized.float()) == 0
    assert torch.count_nonzero(scale.view(torch.uint8)) == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_optional", [False, True])
def test_constant_graph_modes_and_numpy_dtype_bridge(dtype, with_optional):
    rows, length, heads = 2, 32, 4
    x = torch.ones((rows, length), dtype=dtype)
    residual = torch.ones((rows, heads, length), dtype=dtype)
    post_mix = torch.ones((rows, heads, 1))
    fn = torch.zeros((24, heads * length))
    scales = torch.zeros(3)
    bases = torch.zeros(24)
    gamma = torch.ones(length)
    comb = torch.eye(heads).expand(rows, heads, heads).contiguous()
    external = None
    gamma0 = gamma_mid = None
    if with_optional:
        external = torch.zeros_like(post_mix)
        external[:, 0] = 1
        gamma0 = gamma
        gamma_mid = torch.ones(heads * length)
    inputs = (
        x,
        residual,
        post_mix,
        fn,
        scales,
        bases,
        gamma,
        comb,
        external,
        gamma0,
        gamma_mid,
    )
    attributes = {"golden_activation_dtype": str(dtype).removeprefix("torch.")}
    plain = golden.MegaMhcTestSpec.golden(*inputs, **attributes)
    quant = golden.MegaMhcTestSpec.golden(*inputs, output_mode=1, **attributes)
    np_dtype = np.float16 if dtype == torch.float16 else ml_dtypes.bfloat16
    assert plain[0].dtype == np.dtype(np_dtype)
    assert np.array_equal(plain[4], np.ones((rows, length), dtype=np_dtype))
    assert plain[5].size == plain[6].size == quant[4].size == 0
    for index in range(4):
        assert np.array_equal(plain[index], quant[index])
    assert quant[3].size == (rows * heads if with_optional else 0)
    assert np.array_equal(
        quant[6].view(np.uint8),
        np.tile(np.array([[[119, 0]]], dtype=np.uint8), (rows, 1, 1)),
    )
    promoted = [
        None if value is None else golden._numpy(value.float()) for value in inputs
    ]
    replay = golden.MegaMhcTestSpec.golden(*promoted, **attributes)
    assert all(
        np.array_equal(actual, expected) for actual, expected in zip(replay, plain)
    )


@pytest.mark.parametrize("rows", [1, 2, 15, 16, 17, 33])
@pytest.mark.parametrize("epsilon", [1e-6, 1e-3])
def test_sinkhorn_normalizes_only_the_res_branch(rows, epsilon):
    length = 32
    generator = torch.Generator().manual_seed(42)
    x = torch.ones((rows, length), dtype=torch.float16)
    heads = 4
    residual = torch.ones((rows, heads, length), dtype=torch.float16)
    post = torch.ones((rows, heads, 1))
    fn = torch.randn((24, heads * length), generator=generator) * 0.01
    scales = torch.ones(3)
    bases = torch.randn((24,), generator=generator) * 3
    gamma = torch.ones(length)
    comb = torch.eye(heads).expand(rows, heads, heads).contiguous()
    inputs = (x, residual, post, fn, scales, bases, gamma, comb)
    bypass = golden.MegaMhcTestSpec.golden(*inputs, num_sinkhorn_iters=0)
    actual = golden.MegaMhcTestSpec.golden(
        *inputs, sinkhorn_eps=epsilon, num_sinkhorn_iters=20
    )
    matrix = torch.from_numpy(bypass[2])
    expected = torch.softmax(matrix, dim=-1) + epsilon
    expected /= expected.sum(dim=-2, keepdim=True) + epsilon
    for _ in range(19):
        expected /= expected.sum(dim=-1, keepdim=True) + epsilon
        expected /= expected.sum(dim=-2, keepdim=True) + epsilon
    np.testing.assert_allclose(actual[2], expected.numpy(), rtol=1e-6, atol=1e-7)
    assert not np.allclose(actual[2], bypass[2])
    for index in (0, 1, 3, 4, 5, 6):
        np.testing.assert_array_equal(actual[index], bypass[index])
