# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU Torch reference for MegaMhc, with NumPy conversion at the TTK boundary."""

import ml_dtypes
import numpy as np
import torch

__spec__ = {
    "mega_mhc": "MegaMhcTestSpec",
    "aclnnMegaMhc": "AclnnMegaMhcTestSpec",
    "torch.ops.cann_ops_transformer.mega_mhc": "TorchMegaMhcTestSpec",
}

_TOLERANCE = {
    "float8_e4m3fn": {"standard": "stat_rel_err"},
    "float8_e8m0": {"standard": "binary_equal"},
    "float8_e8m0fnu": {"standard": "binary_equal"},
}

_HEADS = 4
_LANES = 64
_PAIR_LANES = 2 * _LANES
_QUANT_GROUP = 32
_SCALE_PAIR = 2
_FP32_EXP_SHIFT = 23
_FP32_EXP_MASK = 255
_FP32_EXP_BIAS = 127
_FP8_MAX_EXP = 8
_FP8_MAX = 448.0
_HF32_MANTISSA_BITS = 10
_NEWTON_HALF = 0.5
_NEWTON_THREE_HALVES = 1.5
_POST_TERMS = 3


def _tensor(value, dtype=None):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        result = value.detach().cpu()
    elif value.dtype == np.dtype(ml_dtypes.bfloat16):
        result = torch.from_numpy(np.ascontiguousarray(value).view(np.uint16)).view(
            torch.bfloat16
        )
    else:
        result = torch.from_numpy(np.ascontiguousarray(value))
    return result if dtype is None else result.to(dtype)


def _numpy(value):
    value = value.contiguous()
    if value.dtype == torch.bfloat16:
        return value.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
    if value.dtype == torch.float8_e4m3fn:
        return value.view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
    if value.dtype == torch.float8_e8m0fnu:
        try:
            from en_dtypes import float8_e8m0
        except ImportError:
            # Keep the raw scale bytes on CPU builds without en_dtypes.
            from ml_dtypes import float8_e8m0fnu as float8_e8m0

        return value.view(torch.uint8).numpy().view(float8_e8m0)
    return value.numpy()


def _fp32_fma(acc, left, right):
    """Model arch35 MulAddDst without rounding the product to FP32 first."""
    # The product is exact in FP64. Only a sum at an FP32 midpoint can
    # double-round. Such midpoints have at least 52 - 23 - 1 low bits clear
    # in FP64, including at subnormal and overflow boundaries.
    total = torch.addcmul(acc.double(), left.double(), right.double())
    result = total.float()
    low_mask = (1 << (52 - _FP32_EXP_SHIFT - 1)) - 1
    candidates = ((total.view(torch.int64) & low_mask) == 0) & (total != result)
    if not candidates.any():
        return result

    # TwoSum recovers the exact residual of the FP64 addition. Move one
    # FP64 step toward the exact sum to break false ties, keeping true ties.
    high = total[candidates]
    addend = acc.expand_as(total)[candidates].double()
    product = (
        left.expand_as(total)[candidates].double()
        * right.expand_as(total)[candidates].double()
    )
    part = high - product
    error = (product - (high - part)) + (addend - part)
    direction = torch.where(error > 0, torch.inf, -torch.inf)
    adjusted = torch.nextafter(high, direction.double())
    result[candidates] = torch.where(error != 0, adjusted, high).float()
    return result


def _vector_post(x, residual, post_mix, comb):
    mapped = residual[..., 0, :].float().unsqueeze(-2) * comb[..., 0, :].unsqueeze(-1)
    for head in range(1, _HEADS):
        mapped = _fp32_fma(
            mapped,
            residual[..., head, :].float().unsqueeze(-2),
            comb[..., head, :].unsqueeze(-1),
        )
    return (mapped + post_mix * x.float().unsqueeze(-2)).to(x.dtype)


def _streaming_post_block(x, residual, post_mix, comb):
    """Accumulate the two K16 groups of each BF16 term in FP32 on CPU."""
    # Each token has four nonzero residual rows in the first group and one
    # x row in the second. Skip the padding and keep tokens independent.
    weights = torch.cat((comb.transpose(1, 2), post_mix), dim=-1)
    values = residual.float()
    source = x.float().unsqueeze(1)
    result = torch.zeros_like(values)
    for _ in range(_POST_TERMS):
        term = weights.bfloat16().float()
        weights = weights - term
        result.add_(torch.bmm(term[:, :, :_HEADS], values))
        result.addcmul_(term[:, :, _HEADS:], source)
    return result.bfloat16()


def _streaming_post(x, residual, post_mix, comb):
    # Splitting nonfinite coefficients would introduce Inf - Inf or 0 * Inf.
    if not all(torch.isfinite(t).all() for t in (x, residual, post_mix, comb)):
        return _vector_post(x, residual, post_mix, comb)

    length = x.shape[-1]
    flat = x.reshape(-1, length)
    res = residual.reshape(-1, _HEADS, length)
    post = post_mix.reshape(-1, _HEADS, 1)
    mix = comb.reshape(-1, _HEADS, _HEADS)
    # Bound the FP32 working set even for large token counts.
    step = max(1, min(32768, (1 << 20) // length))
    result = torch.empty_like(res)
    for start in range(0, len(flat), step):
        part = slice(start, start + step)
        result[part] = _streaming_post_block(
            flat[part], res[part], post[part], mix[part]
        )
    return result.reshape_as(residual)


def _tree_sum(values):
    """Adjacent binary-tree reduction used by the arch35 vector SUM instruction."""
    while values.shape[-1] > 1:
        values = values[..., ::2] + values[..., 1::2]
    return values[..., :1]


def _squares(value, mode="rms"):
    """Keep independent even/odd vector chains and each caller's tail placement."""
    source = value.float().reshape(-1, value.shape[-1])
    rows, length = source.shape
    padded = torch.nn.functional.pad(source, (0, (-length) % _PAIR_LANES))
    even = source.new_zeros((rows, _LANES))
    odd = torch.zeros_like(even)
    paired = length // _PAIR_LANES
    if mode == "h_in":
        paired = (length + _LANES - 1) // _LANES // 2
    for index in range(paired):
        start = index * _PAIR_LANES
        lo = padded[:, start : start + _LANES]
        hi = padded[:, start + _LANES : start + _PAIR_LANES]
        even = torch.addcmul(even, lo, lo)
        odd = torch.addcmul(odd, hi, hi)
    for start in range(paired * _PAIR_LANES, length, _LANES):
        part = padded[:, start : start + _LANES]
        even = torch.addcmul(even, part, part)
    return _tree_sum(even + odd)


def _post_squares(value):
    """Accumulate the rounded Post heads in the producer's 0/1 and 2/3 pairs."""
    rows, _, length = value.reshape(-1, _HEADS, value.shape[-1]).shape
    source = torch.nn.functional.pad(
        value.float().reshape(rows, _HEADS, length), (0, (-length) % _LANES)
    )
    first = source.new_zeros((rows, _LANES))
    second = torch.zeros_like(first)
    for start in range(0, length, _LANES):
        part = source[..., start : start + _LANES]
        pair01 = torch.addcmul(part[:, 0] * part[:, 0], part[:, 1], part[:, 1])
        pair23 = torch.addcmul(part[:, 2] * part[:, 2], part[:, 3], part[:, 3])
        first = first + pair01
        second = second + pair23
    return _tree_sum(first + second)


def _inverse_rms(squares, length, epsilon, refine=True):
    mean = squares * squares.new_tensor(1.0 / length) + squares.new_tensor(epsilon)
    if not refine:
        return 1.0 / torch.sqrt(mean)
    # Match InverseRmsRegister<false> in rms_norm_common.h. Round the
    # reciprocal and square root separately before the Newton correction.
    reciprocal = (1.0 / mean.double()).float()
    initial = torch.sqrt(reciprocal.double()).float()
    correction = _fp32_fma(
        torch.full_like(mean, _NEWTON_THREE_HALVES),
        (mean * -_NEWTON_HALF) * initial,
        initial,
    )
    inverse = initial * correction
    # Recover the residual of both the reciprocal and the squared inverse.
    error = _fp32_fma(torch.ones_like(mean), -mean, reciprocal)
    residual = _fp32_fma(reciprocal, -inverse, inverse)
    error = _fp32_fma(error, mean, residual)
    result = _fp32_fma(inverse, error * inverse, torch.full_like(mean, _NEWTON_HALF))
    return torch.where(mean <= torch.finfo(torch.float32).max, result, initial)


def _rms_norm(value, weight, epsilon, squares=None, mode="rms"):
    source = value.float()
    length = source.shape[-1]
    if squares is None:
        squares = _squares(value, mode)
    inverse = _inverse_rms(squares, length, epsilon).reshape(*source.shape[:-1], 1)
    return (source * inverse * weight.float()).to(value.dtype)


def _projection_squares(value):
    rows, length = value.shape
    source = torch.nn.functional.pad(value.float(), (0, (-length) % _LANES))
    partial = source.new_zeros((rows, _LANES))
    for start in range(0, length, _LANES):
        part = source[:, start : start + _LANES]
        partial = torch.addcmul(partial, part, part)
    return _tree_sum(partial)


def _hf32(value):
    """Match arch35's ten fraction bits and legacy NEAREST_ZERO (ties away) mode."""
    drop = _FP32_EXP_SHIFT - _HF32_MANTISSA_BITS
    bits = value.contiguous().view(torch.int32)
    rounded = (bits + (1 << (drop - 1))) & -(1 << drop)
    return torch.where(torch.isfinite(value), rounded.view(torch.float32), value)


def _mx_quant(value):
    """OCP scales and saturating RNE FP8 with the default NaN-to-zero mode."""
    length = value.shape[-1]
    padded = torch.nn.functional.pad(
        value.float(), (0, (-length) % (_QUANT_GROUP * _SCALE_PAIR))
    )
    blocks = padded.reshape(*value.shape[:-1], -1, _QUANT_GROUP)
    exponent = (
        blocks.contiguous().view(torch.int32) >> _FP32_EXP_SHIFT
    ) & _FP32_EXP_MASK
    maximum = exponent.amax(dim=-1)
    scales = (maximum - _FP8_MAX_EXP).clamp_min(0)
    scales = torch.where(maximum == _FP32_EXP_MASK, _FP32_EXP_MASK, scales)
    inverse = torch.ldexp(
        torch.ones_like(scales, dtype=torch.float32), _FP32_EXP_BIAS - scales
    )
    inverse = torch.where(scales == 0, 0.0, inverse)
    inverse = torch.where(scales == _FP32_EXP_MASK, float("nan"), inverse)
    scaled = blocks * inverse.unsqueeze(-1)
    if value.dtype == torch.bfloat16:
        scaled = scaled.to(torch.bfloat16).float()
    # Match the default saturated FP8 conversion used by the standalone MX quantizers.
    scaled = torch.where(torch.isnan(scaled), 0.0, scaled)
    quantized = scaled.clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    quantized = quantized.reshape(padded.shape)[..., :length].contiguous()
    scale = scales.to(torch.uint8).reshape(*value.shape[:-1], -1, _SCALE_PAIR)
    return quantized, scale.view(torch.float8_e8m0fnu)


def _mega_mhc_compute(
    x,
    residual,
    post_mix,
    fn,
    mix_scales,
    mix_bases,
    rms_norm_1_weight,
    *,
    comb_res_mix=None,
    shifted_prev_mix=None,
    rms_norm_0_weight=None,
    rms_norm_mid_weight=None,
    rms_norm_eps=1e-6,
    hc_norm_eps=1e-6,
    hc_pre_eps=1e-6,
    inner_precise=0,
    hc_mult=4,
    hc_post_scale=2.0,
    sinkhorn_eps=1e-6,
    num_sinkhorn_iters=0,
    rms_norm_scale=1.0,
    output_mode=0,
    **kwargs,
):
    """Use the Torch schema and keep all seven output slots, including inactive ones."""
    if hc_mult != _HEADS or rms_norm_scale != 1.0:
        raise ValueError("MegaMhc requires hc_mult=4 and rms_norm_scale=1.0")
    # TTK may promote x before calling the reference. Round at the original dtype.
    dtypes = kwargs.get("tensor_dtypes") or kwargs.get("input_dtypes")
    activation = kwargs.get("golden_activation_dtype") or (
        dtypes[0] if dtypes else x.dtype
    )
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[str(activation).removeprefix("torch.")]
    x = _tensor(x, dtype)
    residual = _tensor(residual, dtype)
    post_mix, fn, mix_scales, mix_bases, gamma1, comb = [
        _tensor(v, torch.float32)
        for v in (
            post_mix,
            fn,
            mix_scales,
            mix_bases,
            rms_norm_1_weight,
            comb_res_mix,
        )
    ]
    gamma0 = _tensor(rms_norm_0_weight, torch.float32)
    gamma_mid = _tensor(rms_norm_mid_weight, torch.float32)
    external = _tensor(shifted_prev_mix, torch.float32)
    leading, length = x.shape[:-1], x.shape[-1]
    x1 = x if gamma0 is None else _rms_norm(x, gamma0, rms_norm_eps)
    streaming = gamma0 is None and gamma_mid is None and external is not None
    post_fn = _streaming_post if streaming and dtype == torch.bfloat16 else _vector_post
    x2 = post_fn(x1, residual, post_mix, comb)
    if gamma_mid is not None:
        squares = _post_squares(x2)
        x2 = _rms_norm(
            x2.reshape(*leading, _HEADS * length), gamma_mid, rms_norm_eps, squares
        ).reshape(x2.shape)
    flat = x2.float().reshape(-1, _HEADS * length)
    inverse = _inverse_rms(
        _projection_squares(flat), flat.shape[-1], hc_norm_eps, refine=False
    )
    left, right = (_hf32(flat), _hf32(fn)) if inner_precise == 1 else (flat, fn)
    # One dot product per token, with a shared view of the transposed weights.
    weights_t = right.T.expand(left.shape[0], -1, -1)
    projected = torch.bmm(left.unsqueeze(1), weights_t).squeeze(1) * inverse
    scales = torch.repeat_interleave(
        mix_scales, torch.tensor((_HEADS, _HEADS, _HEADS * _HEADS), device="cpu")
    )
    logits = projected * scales + mix_bases
    gates = 1.0 / (1.0 + torch.exp(-logits[:, : 2 * _HEADS]))
    pre = (gates[:, :_HEADS] + hc_pre_eps).reshape(*leading, _HEADS, 1)
    post = (gates[:, _HEADS:] * hc_post_scale).reshape(*leading, _HEADS, 1)
    comb_output = logits[:, 2 * _HEADS :].reshape(*leading, _HEADS, _HEADS)
    if num_sinkhorn_iters > 0:
        comb_output = torch.softmax(comb_output, dim=-1) + sinkhorn_eps
        comb_output = comb_output / (
            comb_output.sum(dim=-2, keepdim=True) + sinkhorn_eps
        )
        for _ in range(1, num_sinkhorn_iters):
            comb_output = comb_output / (
                comb_output.sum(dim=-1, keepdim=True) + sinkhorn_eps
            )
            comb_output = comb_output / (
                comb_output.sum(dim=-2, keepdim=True) + sinkhorn_eps
            )
    weights = pre if external is None else external
    h_in = weights[..., 0, :] * x2[..., 0, :].float()
    for head in range(1, _HEADS):
        h_in = _fp32_fma(h_in, weights[..., head, :], x2[..., head, :].float())
    h_in = h_in.to(dtype)
    y = _rms_norm(h_in, gamma1, rms_norm_eps, mode="h_in")
    new_prev_mix = pre if external is not None else None
    if output_mode == 1:
        quantized, scale = _mx_quant(y)
        return x2, post, comb_output, new_prev_mix, None, quantized, scale
    return x2, post, comb_output, new_prev_mix, y, None, None


def _set_boundary_weight(gamma, case):
    """Inject MX boundary values into the input used by both the device and golden."""
    kind = case.split("_")[2]
    gamma[...] = 0.0 if kind == "zero" else 1.0
    if kind in ("nan", "posinf", "neginf"):
        gamma[0] = {"nan": np.nan, "posinf": np.inf, "neginf": -np.inf}[kind]
    elif kind != "zero":
        raise ValueError(f"Unknown MX boundary case: {case}")


def _customize_api_inputs(
    x, residual, post_mix, fn, mix_scales, mix_bases, rms_norm_1_weight, *args, **kwargs
):
    # ACLNN and E2E share the first seven tensors and support in-place updates.
    case = kwargs.get("testcase_name", "")
    if case.startswith("mx_boundary_"):
        _set_boundary_weight(rms_norm_1_weight, case)


class MegaMhcTestSpec:
    """Kernel: NumPy arrays with zero-length placeholders for inactive outputs."""

    tolerance = _TOLERANCE

    @staticmethod
    def customize_inputs(
        x,
        residual,
        post_mix,
        fn,
        mix_scales,
        mix_bases,
        rms_norm_1_weight,
        comb_res_mix=None,
        shifted_prev_mix=None,
        rms_norm_0_weight=None,
        rms_norm_mid_weight=None,
        **kwargs,
    ):
        """Inject quantization boundary values only for the named regression cases."""
        case = kwargs.get("testcase_name", "")
        gamma = rms_norm_1_weight
        if case.startswith("mx_boundary_"):
            gamma = gamma.copy()
            _set_boundary_weight(gamma, case)
        return (
            x,
            residual,
            post_mix,
            fn,
            mix_scales,
            mix_bases,
            gamma,
            comb_res_mix,
            shifted_prev_mix,
            rms_norm_0_weight,
            rms_norm_mid_weight,
        )

    @staticmethod
    def golden(
        x,
        residual,
        post_mix,
        fn,
        mix_scales,
        mix_bases,
        rms_norm_1_weight,
        comb_res_mix=None,
        shifted_prev_mix=None,
        rms_norm_0_weight=None,
        rms_norm_mid_weight=None,
        *,
        op_impl_mode=0,
        **kwargs,
    ):
        outputs = _mega_mhc_compute(
            x,
            residual,
            post_mix,
            fn,
            mix_scales,
            mix_bases,
            rms_norm_1_weight,
            comb_res_mix=comb_res_mix,
            shifted_prev_mix=shifted_prev_mix,
            rms_norm_0_weight=rms_norm_0_weight,
            rms_norm_mid_weight=rms_norm_mid_weight,
            inner_precise=op_impl_mode,
            **kwargs,
        )
        return [
            _numpy(v) if v is not None else np.empty(0, dtype=np.float32)
            for v in outputs
        ]


class AclnnMegaMhcTestSpec:
    """Match aclnnMegaMhcGetWorkspaceSize up to and including yScaleOut."""

    tolerance = _TOLERANCE
    customize_inputs = staticmethod(_customize_api_inputs)

    @staticmethod
    def golden(
        x,
        residual,
        postMix,
        fn,
        mixScales,
        mixBases,
        rmsNorm1Weight,
        combResMixOptional,
        shiftedPrevMixOptional,
        rmsNorm0WeightOptional,
        rmsNormMidWeightOptional,
        rmsNormEps,
        hcNormEps,
        hcPreEps,
        opImplMode,
        hcMult,
        hcPostScale,
        sinkhornEps,
        numSinkhornIters,
        rmsNormScale,
        outputMode,
        newResidualOut,
        newPostMixOut,
        newCombResMixOut,
        newPrevMixOut,
        yOut,
        yQuantOut,
        yScaleOut,
        **kwargs,
    ):
        # ACLNN promotes both inputs and their metadata, but leaves output slots intact.
        if newResidualOut is not None:
            kwargs.setdefault("golden_activation_dtype", newResidualOut.dtype)
        outputs = _mega_mhc_compute(
            x,
            residual,
            postMix,
            fn,
            mixScales,
            mixBases,
            rmsNorm1Weight,
            comb_res_mix=combResMixOptional,
            shifted_prev_mix=shiftedPrevMixOptional,
            rms_norm_0_weight=rmsNorm0WeightOptional,
            rms_norm_mid_weight=rmsNormMidWeightOptional,
            rms_norm_eps=rmsNormEps,
            hc_norm_eps=hcNormEps,
            hc_pre_eps=hcPreEps,
            inner_precise=opImplMode,
            hc_mult=hcMult,
            hc_post_scale=hcPostScale,
            sinkhorn_eps=sinkhornEps,
            num_sinkhorn_iters=numSinkhornIters,
            rms_norm_scale=rmsNormScale,
            output_mode=outputMode,
            **kwargs,
        )
        if kwargs.get("use_numpy", isinstance(x, np.ndarray)):
            return tuple(None if v is None else _numpy(v) for v in outputs)
        return outputs


class TorchMegaMhcTestSpec:
    """E2E: torch.ops.cann_ops_transformer.mega_mhc."""

    tolerance = _TOLERANCE
    customize_inputs = staticmethod(_customize_api_inputs)
    golden = staticmethod(_mega_mhc_compute)
