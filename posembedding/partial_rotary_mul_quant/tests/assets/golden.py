# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""TTK CPU Golden for PartialRotaryMulQuant (HiFloat8 and HiFloat4).

RoPE, scaling and HiFloat8 rounding use CPU Torch operations in FP32. The
standalone float32_to_hifloat8 function returns uint8 encoding bytes and supports
ROUND (TA) and HYBRID (TA/SSR). HiFloat4 uses BF16 group maxima and packed
scale bytes. Comparison is delegated to TTK's built-in criteria. GEIR and Torch
E2E adapters expose the same reference with their respective signatures.

Quarter/deepseek_interleave follow the local arch35 kernel. The TA/SSR encoding
follows attention/quant_sparse_flash_mla/tests/pytest/generate_hifloat8_data.py
in ops-transformer. SSR derives F14/T14 from the FP32 mantissa, so conversion is
deterministic for a fixed input; it does not draw independent random numbers.

Accepts NumPy arrays (TTK's HiFloat8 fallback) and CPU Torch tensors. No NPU
runtime, custom_ops, or TTK internal registration is needed by this file.
The reference assumes valid input shapes and checks the algorithm selection.
"""

import math

import numpy as np
import torch
from en_dtypes import hifloat8

__spec__ = {
    "partial_rotary_mul_quant": "PartialRotaryMulQuantTestSpec",
    "aclnnPartialRotaryMulQuant": "PartialRotaryMulQuantAclnnTestSpec",
    "aclnnPartialRotaryMulQuantV2": "PartialRotaryMulQuantV2AclnnTestSpec",
    "torch.ops.cann_ops_transformer.partial_rotary_mul_quant": "PartialRotaryMulQuantE2eTestSpec",
}

# Limit FP32 temporary arrays for the large prefill CSV. The final output still
# has the full declared shape; chunking does not change elementwise arithmetic.
_CHUNK_ELEMENTS = 4 * 1024 * 1024


def _float32_tensor(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", dtype=torch.float32)
    # Torch cannot import NumPy's extension BF16/HiFloat8 dtypes directly.
    # This conversion is only the input boundary; arithmetic stays in Torch.
    array = np.asarray(value, dtype=np.float32)
    if any(stride < 0 for stride in array.strides):
        array = array.copy()
    return torch.from_numpy(array)


def _hifloat8_fields(exponent):
    """Return retained fraction bits and the positive zero-fraction encoding."""
    magnitude = exponent.abs()
    negative = (exponent < 0).to(torch.int32)
    fraction_bits = torch.where(magnitude < 4, 3, torch.where(magnitude < 8, 2, 1)).to(
        torch.int32
    )
    fraction_bits = torch.where(exponent < -15, 0, fraction_bits)
    base = torch.where(
        magnitude < 8,
        64 + negative * 16 + (magnitude - 4) * 4,
        96 + negative * 16 + (magnitude - 8) * 2,
    )
    base = torch.where(magnitude < 4, 32 + negative * 16 + (magnitude - 2) * 8, base)
    base = torch.where(magnitude == 1, 16 + negative * 8, base)
    base = torch.where(exponent == 0, 8, base)
    base = torch.where(exponent < -15, exponent + 23, base)
    return fraction_bits, base


def float32_to_hifloat8(value, round_mode="round"):
    """Convert numeric input to CPU Torch uint8 HiFloat8 encoding bytes.

    ROUND uses TA (nearest, ties away from zero). HYBRID uses TA for |E| < 4
    and simplified stochastic rounding (SSR) elsewhere, with E the unbiased
    FP32 exponent. SSR compares the discarded mantissa's F14 and T14 fields;
    F14 >= T14 increments the retained fraction, including at exact values.

    Overflow uses Inf rather than saturation, matching the reference's
    over_mode=True: |x| >= 40960 maps to signed Inf. NaN maps to 0x80 and both
    signs of zero/underflow map to 0x00. The input shape is preserved.
    """
    round_mode = "round" if round_mode in (None, "") else round_mode
    x = _float32_tensor(value).contiguous()
    bits = x.view(torch.int32)
    sign = (bits >> 24) & 0x80
    raw_exponent = ((bits >> 23) & 0xFF) - 127
    # Subnormal FP32 values underflow to HiFloat8 zero. Clipping also makes
    # intermediate fields well-defined for zero, Inf and NaN before masking.
    exponent = raw_exponent.clamp(-23, 15)
    fraction = bits & 0x7FFFFF
    fraction_bits, _ = _hifloat8_fields(exponent)
    shift = 23 - fraction_bits
    retained = fraction >> shift

    # TA: inspect the guard bit and propagate a possible exponent carry.
    rounded = retained + ((fraction >> (shift - 1)) & 1)
    rounded = torch.where(exponent == -23, 1, rounded)
    if round_mode == "hybrid":
        discarded = fraction - (retained << shift)
        f14 = discarded >> (shift - 14)
        t14 = discarded & 0x3FFF
        # At E=-23 the implicit leading one participates in underflow rounding.
        f14 = torch.where(exponent == -23, (fraction >> 10) + 8192, f14)
        t14 = torch.where(exponent == -23, fraction & 0x3FFF, t14)
        ssr = retained + (f14 >= t14).to(torch.int32)
        rounded = torch.where(exponent.abs() < 4, rounded, ssr)

    carry = rounded >= (1 << fraction_bits)
    exponent = exponent + carry.to(torch.int32)
    rounded = torch.where(carry, 0, rounded)
    _, base = _hifloat8_fields(exponent)
    encoded = sign + base + rounded
    encoded = torch.where((raw_exponent < -23) | (exponent <= -23), 0, encoded)
    encoded = torch.where(x.abs() >= 40960, sign + 0x6F, encoded)
    encoded = torch.where(torch.isnan(x), 0x80, encoded)
    return encoded.to(torch.uint8)


def _trig_chunk(value, start, stop):
    return _float32_tensor(value if value.shape[0] == 1 else value[start:stop])


def _rope_chunk(x, cosine, sine, start, end, mode):
    result = _float32_tensor(x).clone()
    if start == end:
        return result
    tail = result[..., start:end]
    if mode == 1:
        rotated = torch.empty_like(tail)
        rotated[..., ::2] = -tail[..., 1::2]
        rotated[..., 1::2] = tail[..., ::2]
        rope_result = cosine * tail + rotated * sine
    elif mode in (0, 3):
        half = (end - start) // 2
        if mode == 3:
            # Deinterleave x, but keep cos/sin in contiguous halves. The
            # output is concatenated halves, unlike mode 1's even/odd output.
            x1, x2 = tail[..., ::2], tail[..., 1::2]
        else:
            x1, x2 = tail[..., :half], tail[..., half:]
        rope_result = torch.cat(
            (
                x1 * cosine[..., :half] - x2 * sine[..., :half],
                x2 * cosine[..., half:] + x1 * sine[..., half:],
            ),
            dim=-1,
        )
    elif mode == 2:
        # Two independent half rotations, one per half of the tail.
        quarter = (end - start) // 4
        rotated = torch.empty_like(tail)
        rotated[..., :quarter] = -tail[..., quarter : 2 * quarter]
        rotated[..., quarter : 2 * quarter] = tail[..., :quarter]
        rotated[..., 2 * quarter : 3 * quarter] = -tail[..., 3 * quarter :]
        rotated[..., 3 * quarter :] = tail[..., 2 * quarter : 3 * quarter]
        rope_result = cosine * tail + rotated * sine
    result[..., start:end] = rope_result
    return result


def _fp32_chunks(x, cos, sin, start, end, mode, scale):
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // math.prod(x.shape[1:]))
    for first in range(0, x.shape[0], rows_per_chunk):
        last = min(x.shape[0], first + rows_per_chunk)
        result = _rope_chunk(
            x[first:last],
            _trig_chunk(cos, first, last),
            _trig_chunk(sin, first, last),
            start,
            end,
            mode,
        )
        # Scale the entire D, including the non-RoPE prefix, in FP32.
        result.mul_(scale)
        yield first, last, result


def _ea_and_reciprocal(maximum):
    """Encode the group scale as E6M2, then use the rounded BF16 reciprocal.

    Follows moe_init_routing_v4/tests/assets/golden.py. The kernel multiplies
    by the BF16 bit pattern 0x3e12 before rounding to two fraction bits.
    """
    # 0x3e12 represents exactly 146 / 1024. Keep the multiplication in BF16.
    sf = (maximum * (146 / 1024)).float()
    # E6M2 has no zero. SAT maps zero and underflow to 0x00 (2^-48).
    sf = sf.clamp_min(2.0**-48)
    valid = sf < 1.625 * 2.0**15
    fraction, exponent = torch.frexp(torch.where(valid, sf, 1.0))
    # frexp returns [0.5, 1). Rounding to 8 carries into the next exponent.
    significand = torch.round(fraction * 8).int()
    code = ((exponent - 1 + 48) * 4 + significand - 4).byte()
    ea = torch.ldexp(significand.float(), exponent - 3)
    reciprocal = ea.reciprocal().bfloat16()
    return code.masked_fill(~valid, 0xFF), reciprocal.masked_fill(~valid, float("nan"))


def _quantize_hif4(result, alg):
    from en_dtypes import float4_e1m2

    eb_threshold, ec_threshold = (4.0, 2.0) if alg == 0 else (3.75, 1.875)
    groups = result.bfloat16().reshape(-1, 16, 4)
    max4 = groups.abs().amax(dim=-1)
    max8 = max4.reshape(-1, 8, 2).amax(dim=-1)
    ea, inv = _ea_and_reciprocal(max8.amax(dim=-1, keepdim=True))
    eb = max8 * inv >= eb_threshold
    inv8 = (inv * torch.where(eb, 0.5, 1.0)).bfloat16().repeat_interleave(2, dim=-1)
    ec = max4 * inv8 >= ec_threshold
    inv4 = (inv8 * torch.where(ec, 0.5, 1.0)).bfloat16()
    y = (groups * inv4.unsqueeze(-1)).float().numpy().astype(float4_e1m2)
    # Each group occupies four bytes, with the first subgroup in the low bit.
    scale = np.concatenate(
        (
            ea.numpy(),
            np.packbits(eb.numpy(), axis=-1, bitorder="little"),
            np.packbits(ec.numpy(), axis=-1, bitorder="little"),
        ),
        axis=-1,
    )
    return y.reshape(result.shape), scale.view(np.float32).reshape(
        *result.shape[:-1], -1, 1
    )


def _hif4_golden(x, cos, sin, bounds, mode, alg):
    from en_dtypes import float4_e1m2

    shape = tuple(x.shape)
    start, end = bounds
    if mode not in (0, 1):
        raise ValueError("HiFloat4 requires half or interleave rotary mode")
    if not 0 <= start < end == shape[-1]:
        raise ValueError("HiFloat4 requires a nonempty slice ending at D")
    if start % 64 or end % 64:
        raise ValueError("HiFloat4 requires 64-aligned slice boundaries")
    y = np.empty(shape, dtype=float4_e1m2)
    scales = np.empty((*shape[:-1], shape[-1] // 64, 1), dtype=np.float32)
    # The HiFloat4 kernel quantizes RoPE directly, without the HiFloat8 multiplier.
    for first, last, result in _fp32_chunks(x, cos, sin, start, end, mode, 1.0):
        y[first:last], scales[first:last] = _quantize_hif4(result, alg)
    return [y, scales]


class PartialRotaryMulQuantAclnnTestSpec:
    """Legacy ACLNN entry point. Keep both positional output arguments intact."""

    # Compare packed scale bits exactly, including payloads that look like FP32 NaNs.
    tolerance = {"float32": {"standard": "binary_equal"}}

    @staticmethod
    def golden(
        x,
        cos,
        sin,
        scaleOptional=None,
        yDtype=0,
        quantMode=0,
        roundModeOptional="round",
        axis=-1,
        rotaryMode=0,
        partialSliceOptional=None,
        yOut=None,
        yScaleOut=None,
        **kwargs,
    ):
        return PartialRotaryMulQuantV2AclnnTestSpec.golden(
            x,
            cos,
            sin,
            scaleOptional,
            yDtype,
            quantMode,
            roundModeOptional,
            axis,
            rotaryMode,
            partialSliceOptional,
            0,
            yOut,
            yScaleOut,
        )


class PartialRotaryMulQuantV2AclnnTestSpec:
    tolerance = PartialRotaryMulQuantAclnnTestSpec.tolerance

    @staticmethod
    def golden(
        x,
        cos,
        sin,
        scaleOptional=None,
        yDtype=0,
        quantMode=0,
        roundModeOptional="round",
        axis=-1,
        rotaryMode=0,
        partialSliceOptional=None,
        scaleAlg=0,
        yOut=None,
        yScaleOut=None,
        **kwargs,
    ):
        if scaleAlg not in (0, 1) or (yDtype == 0 and scaleAlg != 0):
            raise ValueError("scaleAlg must be 0 or 1, and must be 0 for HiFloat8")
        if yDtype == 1:
            if partialSliceOptional is None:
                raise ValueError("Pass an explicit nonempty ACLNN slice for HiFloat4")
            bounds = list(partialSliceOptional) or [0, x.shape[-1]]
            return _hif4_golden(x, cos, sin, bounds, rotaryMode, scaleAlg)
        if yDtype != 0:
            raise ValueError("yDtype must be 0 or 1")
        shape = tuple(x.shape)
        bounds = [] if partialSliceOptional is None else list(partialSliceOptional)
        start, end = bounds or (0, 0)
        scale = (
            torch.tensor(1.0, dtype=torch.float32)
            if scaleOptional is None
            else _float32_tensor(scaleOptional).reshape(())
        )
        output = torch.empty(shape, dtype=torch.uint8)
        for first, last, result in _fp32_chunks(
            x, cos, sin, start, end, rotaryMode, scale
        ):
            output[first:last] = float32_to_hifloat8(result, roundModeOptional)
        # Torch has no native HiFloat8 dtype. Reinterpret the encoding only;
        # astype(hifloat8) here would numerically convert the uint8 byte values.
        return [
            output.numpy().view(hifloat8),
            torch.empty(0, dtype=torch.float32).numpy(),
        ]


class PartialRotaryMulQuantTestSpec:
    """GEIR/Kernel adapter returning logical elements and scale storage."""

    tolerance = PartialRotaryMulQuantAclnnTestSpec.tolerance

    @staticmethod
    def golden(
        x,
        cos,
        sin,
        scale=None,
        y_dtype=0,
        quant_mode=0,
        round_mode="round",
        axis=-1,
        rotary_mode=0,
        partial_slice=None,
        scale_alg=0,
        **kwargs,
    ):
        if y_dtype == 1 and partial_slice is None:
            partial_slice = [0, x.shape[-1]]
        return PartialRotaryMulQuantV2AclnnTestSpec.golden(
            x,
            cos,
            sin,
            scale,
            yDtype=y_dtype,
            quantMode=quant_mode,
            roundModeOptional=round_mode,
            axis=axis,
            rotaryMode=rotary_mode,
            partialSliceOptional=partial_slice,
            scaleAlg=scale_alg,
        )


class PartialRotaryMulQuantE2eTestSpec:
    """Adapt the ACLNN reference to Torch's snake_case API and packed output bytes."""

    # uint8 encoding bytes use TTK's default binary comparison in the E2E path.
    tolerance = PartialRotaryMulQuantAclnnTestSpec.tolerance

    @staticmethod
    def golden(
        x,
        cos,
        sin,
        scale=None,
        y_dtype=0,
        quant_mode=0,
        round_mode="round",
        axis=-1,
        rotary_mode=0,
        partial_slice=None,
        scale_alg=0,
        **kwargs,
    ):
        if y_dtype == 1 and (partial_slice is None or len(partial_slice) == 0):
            partial_slice = [0, x.shape[-1]]
        y, y_scale = PartialRotaryMulQuantTestSpec.golden(
            x,
            cos,
            sin,
            scale,
            y_dtype,
            quant_mode,
            round_mode,
            axis,
            rotary_mode,
            partial_slice,
            scale_alg,
        )
        raw = y.view(np.uint8)
        if y_dtype == 1:
            raw = raw[..., ::2] | (raw[..., 1::2] << 4)
        return [raw, y_scale]
