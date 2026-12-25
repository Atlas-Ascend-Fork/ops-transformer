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


def test_streaming_post_keeps_third_bf16_term_after_cancellation():
    x = -torch.ones((5, 16), dtype=torch.bfloat16)
    residual = torch.ones((5, 4, 16), dtype=x.dtype)
    # The leading two BF16 terms cancel between the residual and x groups.
    post = torch.full((5, 4, 1), 1.0 + 2.0**-9)
    comb = torch.zeros((5, 4, 4))
    comb[:, 0, 1] = 1.0
    comb[:, 1, 1] = 1.0 + 2.0**-9 + 2.0**-23
    comb[:, 2, 1] = -1.0
    actual = golden._streaming_post(x, residual, post, comb)
    expected = -torch.ones_like(residual)
    expected[:, 1] = 2.0**-23
    assert torch.equal(actual, expected)


def test_streaming_post_keeps_infinities_local_to_their_token():
    x = torch.ones((2, 16), dtype=torch.bfloat16)
    x[0] = -torch.inf
    residual = torch.ones((2, 4, 16), dtype=x.dtype)
    post = torch.ones((2, 4, 1))
    comb = torch.eye(4).expand(2, 4, 4)
    actual = golden._streaming_post(x, residual, post, comb)
    assert torch.isneginf(actual[0]).all()
    assert (actual[1] == 2).all()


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


@pytest.mark.parametrize(
    "dtype,leading,mode",
    [
        (torch.float16, (3,), 0),
        (torch.bfloat16, (1, 2), 1),
    ],
)
@pytest.mark.parametrize(
    "with_shifted,with_rms", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("output_mode", [0, 1])
def test_api_goldens_match_kernel_slots_and_bits(
    dtype, leading, mode, with_shifted, with_rms, output_mode, monkeypatch
):
    # Catch accidental device probes even on a CPU-only build.
    monkeypatch.setattr(torch, "npu", object(), raising=False)
    generator = torch.Generator().manual_seed(7)

    def rand(*shape):
        return torch.randn(shape, generator=generator)

    length = 80  # Three MX groups and one unused scale slot.
    x = rand(*leading, length).to(dtype)
    residual = rand(*leading, 4, length).to(dtype)
    post = rand(*leading, 4, 1)
    inputs = (
        x,
        residual,
        post,
        rand(24, 4 * length) * 0.01,
        rand(3),
        rand(24),
        rand(length),
    )
    comb = rand(*leading, 4, 4)
    shifted = rand(*post.shape) if with_shifted else None
    gamma0 = rand(length) if with_rms else None
    gamma_mid = rand(4 * length) if with_rms else None
    optional = (comb, shifted, gamma0, gamma_mid)
    attrs = {
        "rms_norm_eps": 0.02,
        "hc_norm_eps": 0.03,
        "hc_pre_eps": 0.04,
        "hc_post_scale": 1.5,
        "sinkhorn_eps": 1e-4,
        "num_sinkhorn_iters": 20 if with_rms else 0,
        "output_mode": output_mode,
    }
    # Factories in the shared computation must follow the CPU inputs.
    with torch.device("meta"):
        expected = golden.MegaMhcTestSpec.golden(
            *inputs, *optional, op_impl_mode=mode, **attrs
        )
    slots = (
        torch.empty_like(residual),
        torch.empty_like(post),
        torch.empty_like(comb),
        torch.empty_like(post) if with_shifted else None,
        None if output_mode else torch.empty_like(x),
        torch.empty_like(x, dtype=torch.float8_e4m3fn) if output_mode else None,
        torch.empty((*leading, 2, 2), dtype=torch.float8_e8m0fnu)
        if output_mode
        else None,
    )
    # Promote changes ACLNN input metadata as well as the actual tensors.
    # E2E retains the original tensor_dtypes. Both must round at the same points.
    promoted = tuple(t.float() for t in inputs) if mode else inputs
    aclnn = getattr(golden, golden.__spec__["aclnnMegaMhc"])
    e2e = getattr(golden, golden.__spec__["torch.ops.cann_ops_transformer.mega_mhc"])
    aclnn_attrs = (
        0.02,
        0.03,
        0.04,
        mode,
        4,
        1.5,
        1e-4,
        attrs["num_sinkhorn_iters"],
        1.0,
        output_mode,
    )
    aclnn_result = aclnn.golden(
        *promoted,
        *optional,
        *aclnn_attrs,
        *slots,
        tensor_dtypes=tuple(t.dtype for t in promoted),
    )
    e2e_result = e2e.golden(
        *promoted,
        comb_res_mix=comb,
        shifted_prev_mix=shifted,
        rms_norm_0_weight=gamma0,
        rms_norm_mid_weight=gamma_mid,
        inner_precise=mode,
        tensor_dtypes=tuple(t.dtype for t in inputs),
        **attrs,
    )
    for actual in (aclnn_result, e2e_result):
        assert len(actual) == len(expected) == 7
        for result, ref, slot in zip(actual, expected, slots):
            if slot is None:
                assert result is None and ref.size == 0
                continue
            assert result.device.type == "cpu"
            assert result.dtype == slot.dtype and result.shape == slot.shape
            np.testing.assert_array_equal(
                golden._numpy(result).view(np.uint8), ref.view(np.uint8)
            )


def test_aclnn_numpy_and_e2e_defaults():
    x = torch.ones((1, 16), dtype=torch.bfloat16)
    residual = torch.ones((1, 4, 16), dtype=x.dtype)
    post = torch.ones((1, 4, 1))
    comb = torch.eye(4).unsqueeze(0)
    inputs = (
        x,
        residual,
        post,
        torch.zeros(24, 64),
        torch.ones(3),
        torch.zeros(24),
        torch.ones(16),
    )
    expected = golden.TorchMegaMhcTestSpec.golden(*inputs, comb_res_mix=comb)
    tensors = [golden._numpy(t) for t in (*inputs, comb)]
    slots = [None if t is None else np.empty_like(golden._numpy(t)) for t in expected]
    defaults = (1e-6, 1e-6, 1e-6, 0, 4, 2.0, 1e-6, 0, 1.0, 0)
    result = golden.AclnnMegaMhcTestSpec.golden(
        *tensors, None, None, None, *defaults, *slots, use_numpy=True
    )
    assert len(result) == 7
    for actual, ref in zip(result, expected):
        if ref is None:
            assert actual is None
        else:
            assert isinstance(actual, np.ndarray)
            np.testing.assert_array_equal(actual, golden._numpy(ref))


@pytest.mark.parametrize(
    "spec", [golden.AclnnMegaMhcTestSpec, golden.TorchMegaMhcTestSpec]
)
@pytest.mark.parametrize("kind", ["zero", "nan", "posinf", "neginf"])
def test_api_boundary_inputs_match_kernel(spec, kind):
    gamma = torch.full((16,), 2.0)
    args = (None,) * 6
    case = f"mx_boundary_{kind}_float16_d16_hf0_mode1"
    expected = golden.MegaMhcTestSpec.customize_inputs(
        *args, gamma.numpy(), testcase_name=case
    )[6]
    spec.customize_inputs(*args, gamma, testcase_name="ordinary")
    assert torch.all(gamma == 2.0)
    assert spec.customize_inputs(*args, gamma, testcase_name=case) is None
    np.testing.assert_array_equal(gamma.numpy(), expected)
