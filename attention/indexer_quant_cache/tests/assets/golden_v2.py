#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Torch composition reference. NumPy is used only for TTK dtype/byte bridges.

HiFloat4 uses packed cache bytes and four encoded scale bytes per group.
UINT8 means HiFloat8 for the ACLNN Normal interface, but E4M3FN
for the Torch Normal interface. Both mutable outputs are always compared.
"""

import numpy as np
import torch

__spec__ = {
    "aclnnIndexerQuantCacheV2": "IndexerQuantCacheTestSpec",
    "torch.ops.cann_ops_transformer.indexer_quant_cache": "IndexerQuantCacheTorchTestSpec",
    "cann_ops_transformer.indexer_quant_cache": "IndexerQuantCacheTorchTestSpec",
}


def _ensure_dtypes():
    # Only the NumPy bridge needs these optional storage-type libraries.
    global BF16, FP4E2M1, FP4E1M2, F8E4M3, F8E5M2, HIF8
    import ml_dtypes
    import en_dtypes

    F8E4M3 = ml_dtypes.float8_e4m3fn
    F8E5M2 = ml_dtypes.float8_e5m2
    HIF8 = en_dtypes.hifloat8
    BF16 = ml_dtypes.bfloat16
    FP4E2M1 = ml_dtypes.float4_e2m1fn
    FP4E1M2 = en_dtypes.float4_e1m2


def _tensor(value, device="cpu", raw=False):
    if isinstance(value, torch.Tensor):
        value = value.detach().contiguous()
        if raw:
            value = value.view(torch.uint8)
        return value.to(device)
    array = np.ascontiguousarray(value)
    if raw:
        return torch.from_numpy(array.view(np.uint8)).to(device)
    if str(array.dtype) == "bfloat16":
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16).to(device)
    return torch.from_numpy(array).to(device)


def _numpy_output(value, original):
    # Reinterpret storage bytes; never numerically cast encoded FP4/FP8/E8M0.
    raw = value.contiguous().view(torch.uint8).cpu().numpy()
    if not isinstance(original, torch.Tensor):
        return raw.view(np.asarray(original).dtype).reshape(original.shape)
    names = {
        "torch.bfloat16": "bfloat16",
        "torch.float8_e4m3fn": "float8_e4m3fn",
        "torch.float8_e5m2": "float8_e5m2",
        "torch.float8_e8m0fnu": "float8_e8m0",
    }
    name = names.get(str(original.dtype))
    if name:
        import ml_dtypes
        import en_dtypes

        dtype = getattr(ml_dtypes, name, None) or getattr(en_dtypes, name)
    elif "float4" in str(original.dtype):
        # Native Torch FP4x2, like UINT8 carriers, has one byte per two values.
        dtype = np.uint8
    else:
        dtype = original.detach().cpu().numpy().dtype
    return raw.view(dtype).reshape(original.shape)


def _attrs(quant_mode, round_scale, x_scale, scale_alg, kwargs):
    mode = kwargs.get("quantMode", quant_mode)
    if isinstance(mode, str):
        mode = {"mxfp8": 0, "fp8": 1, "hifloat8": 2, "mxfp4": 3, "hifloat4": 4}[
            mode.strip().lower()
        ]
    mode = int(mode)
    alg = int(kwargs.get("scaleAlg", scale_alg))
    if alg not in (0, 1) or (alg == 1 and mode not in (3, 4)):
        raise ValueError(
            "scale_alg must be 0 or 1. Value 1 requires MXFP4 E2M1 or HiFloat4"
        )
    if mode not in (0, 1, 2, 3, 4):
        raise ValueError("quant_mode must be in [0, 4]")
    return (
        mode,
        bool(kwargs.get("roundScale", round_scale)),
        float(kwargs.get("xScale", x_scale)),
        alg,
    )


def _pow2_ceil(value):
    # frexp avoids log2 rounding at exact powers of two. Math is independent
    # of the kernel's exponent/mantissa implementation.
    mantissa, power = torch.frexp(value)
    power = power - (mantissa == 0.5).to(power.dtype)
    scale = torch.ldexp(torch.ones_like(value), power)
    scale = torch.where(value == 0, 0.0, scale)
    scale = torch.where(torch.isfinite(value), scale, torch.nan)
    code = torch.where(value == 0, 0, power + 127)
    code = torch.where(torch.isfinite(value), code, 255).to(torch.uint8)
    return scale, code


def _fp4_codes(values, e1m2=False):
    levels = torch.tensor(
        [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75]
        if e1m2
        else [0, 0.5, 1, 1.5, 2, 3, 4, 6],
        device=values.device,
    )
    order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=values.device)
    distances = (values.abs().unsqueeze(-1) - levels[order]).abs()
    codes = order[distances.argmin(dim=-1)].to(torch.uint8)
    return codes | (torch.signbit(values).to(torch.uint8) << 3)


def _fp4(values, alg, e1m2=False):
    if alg == 1 and e1m2:
        raise ValueError("scale_alg=1 requires E2M1")
    blocks = values.float().reshape(values.shape[0], -1, 32)
    bad = ~torch.isfinite(blocks).all(dim=-1)
    safe = torch.where(bad[..., None], 0.0, blocks)
    if alg == 1:
        maximum = safe.abs().amax(dim=-1).clamp_min(6 * 2.0**-126)
        scale, codes = _pow2_ceil(maximum * (1.0 / 6.0))
        normalized = safe / scale[..., None]
    else:
        # Legacy scale_alg=0 extracts exponents after FP16->BF16 truncation.
        exponent = ((blocks.contiguous().view(torch.int32) >> 23) & 255).amax(dim=-1)
        codes = (exponent - (0 if e1m2 else 2)).clamp_min(0).to(torch.uint8)
        inverse = torch.ldexp(
            torch.ones_like(exponent, dtype=torch.float32), 127 - codes.int()
        )
        inverse = torch.where(exponent == 0, 0.0, inverse)
        if values.dtype == torch.float16:
            bits = values.contiguous().view(torch.int16).int()
            low = bits & (127 if e1m2 else 255)
            bits = torch.where((low > 0) & (low < 8), bits | 8, bits)
            adjusted = bits.to(torch.int16).view(torch.float16).float()
            # Truncate to BF16, rather than Torch's default round-to-nearest.
            safe = (
                (adjusted.view(torch.int32) & -65536)
                .view(torch.float32)
                .reshape_as(blocks)
            )
            safe = torch.where(bad[..., None], 0.0, safe)
        normalized = (safe * inverse[..., None]).to(torch.bfloat16).float()
    data = _fp4_codes(normalized, e1m2)
    data = torch.where(bad[..., None], 0, data).reshape(values.shape)
    codes = torch.where(bad, 255, codes)
    return data, codes


def _hif8(values):
    # Decode the HiFloat8 positive codebook by its variable exponent/mantissa
    # widths. This constant table also works on GPU without en_dtypes.
    table = [0.0] + [2.0**e for e in range(-22, -15)]
    for exponents, mantissa_bits in (
        ((0, 1, -1, 2, 3, -2, -3), 3),
        ((4, 5, 6, 7, -4, -5, -6, -7), 2),
        (range(8, 16), 1),
        (range(-8, -16, -1), 1),
    ):
        table.extend(
            2.0**e * (1 + m / 2**mantissa_bits)
            for e in exponents
            for m in range(2**mantissa_bits)
        )
    table[111] = float("inf")
    levels, order = torch.tensor(table, device=values.device).sort()
    finite = torch.isfinite(levels)
    levels, order = levels[finite], order[finite]
    bounds = (levels[:-1] + levels[1:]) * 0.5
    safe = torch.nan_to_num(values, nan=0.0, posinf=32768.0, neginf=-32768.0).clamp(
        -32768.0, 32768.0
    )
    codes = order[torch.bucketize(safe.abs().contiguous(), bounds, right=True)].to(
        torch.uint8
    )
    # HiFloat8 has no negative zero (0x80 is NaN).
    return codes | ((torch.signbit(safe) & (codes != 0)).to(torch.uint8) << 7)


def _fp8(values, mode, round_scale, dtype_name):
    hi = dtype_name == "hifloat8"
    dtype = torch.float8_e5m2 if "e5m2" in dtype_name else torch.float8_e4m3fn
    maximum = 32768.0 if hi else (57344.0 if dtype == torch.float8_e5m2 else 448.0)
    blocks = values.float().reshape(
        values.shape[0], -1, 32 if mode == 0 else values.shape[-1]
    )
    if mode == 0:
        amax = blocks.abs().amax(dim=-1).clamp_min(1e-4)
    else:
        amax = torch.where(torch.isfinite(blocks), blocks.abs(), 0.0).amax(dim=-1)
    scales = amax * (1.0 / maximum)
    if mode == 0 or round_scale:
        # Legacy FP8 rounds the exponent field: positive subnormal scales
        # become the smallest normal FP32 value (confirmed on Ascend950).
        scales = torch.where((scales > 0) & (scales < 2.0**-126), 2.0**-126, scales)
        scales, codes = _pow2_ceil(scales)
    if mode == 0:
        data = (blocks / scales[..., None]).clamp(-maximum, maximum)
    else:
        inverse = torch.where(scales != 0, scales.reciprocal(), torch.inf)
        data = blocks * inverse[..., None]
        data = torch.where(torch.isfinite(data), data, blocks)
    data = _hif8(data) if hi else data.to(dtype).view(torch.uint8)
    return data.reshape(values.shape), codes if mode == 0 else scales


def _hifloat4(values, alg):
    """One E6M2 scale, eight Eb flags and sixteen Ec flags per 64 values."""
    rows, d = values.shape
    if d <= 0 or d > 8192 or d % 64:
        raise ValueError("HiFloat4 requires d in [64, 8192] aligned to 64")
    groups = values.bfloat16().reshape(-1, 16, 4)
    max4 = groups.abs().amax(dim=-1)
    max8 = max4.reshape(-1, 8, 2).amax(dim=-1)
    # Kernel constant 0x3e12 in BF16. Round the significand to two fractional bits.
    sf = (max8.amax(dim=-1, keepdim=True) * (146 / 1024)).float()
    # E6M2 has no zero. SAT maps zero and underflow to 0x00 (2^-48).
    sf = sf.clamp_min(2.0**-48)
    valid = sf < 1.625 * 2.0**15
    fraction, exponent = torch.frexp(torch.where(valid, sf, 1.0))
    sig = torch.round(fraction * 8).int()
    ea = ((exponent - 1 + 48) * 4 + sig - 4).byte().masked_fill(~valid, 255)
    inv = torch.ldexp(sig.float(), exponent - 3).reciprocal().bfloat16()
    inv = inv.masked_fill(~valid, float("nan"))
    eb = max8 * inv >= (3.75 if alg else 4.0)
    inv8 = (inv * torch.where(eb, 0.5, 1.0)).bfloat16().repeat_interleave(2, dim=-1)
    ec = max4 * inv8 >= (1.875 if alg else 2.0)
    inv4 = (inv8 * torch.where(ec, 0.5, 1.0)).bfloat16()
    # E1M2 has a constant step of 1/4. Ties round to even, with a separate sign bit.
    scaled = (groups * inv4.unsqueeze(-1)).float().nan_to_num(nan=0.0)
    codes = torch.round(scaled.abs() * 4).clamp(max=7).byte() | (
        scaled.signbit().byte() << 3
    )
    weights = 1 << torch.arange(8, device=values.device)
    flags = torch.cat((eb, ec), dim=1).reshape(-1, 3, 8)
    packed_flags = (flags * weights).sum(dim=-1).byte()
    scales = torch.cat((ea, packed_flags), dim=1).view(torch.float32)
    return codes.reshape(rows, d), scales.reshape(rows, d // 64)


def _reference(
    cache,
    cache_scale,
    x,
    slot_mapping,
    mode,
    round_scale,
    x_scale,
    alg,
    torch_api=False,
):
    cache_itemsize = (
        cache.element_size()
        if isinstance(cache, torch.Tensor)
        else cache.dtype.itemsize
    )
    if cache_itemsize != 1:
        raise ValueError(
            "Golden requires the original quantized cache dtype. "
            "TTK Promote loses its encoding; preserve encoded tensor dtypes for three-way comparison."
        )
    device = x.device if isinstance(x, torch.Tensor) else torch.device("cpu")
    values = _tensor(x, device).reshape(-1, x.shape[-1])
    slots = _tensor(slot_mapping, device).reshape(-1).long()
    cache_bytes = _tensor(cache, device, raw=True).clone()
    cache_rows = cache_bytes.reshape(-1, cache_bytes.shape[-1])
    scale_bytes = _tensor(cache_scale, device, raw=True).clone()
    scale_rows = scale_bytes.reshape(-1, scale_bytes.shape[-1])
    if bool(((slots < -1) | (slots >= len(cache_rows))).any()):
        raise ValueError("slot_mapping must be -1 or a valid cache slot")
    valid = slots >= 0
    if slots[valid].unique().numel() != slots[valid].numel():
        raise ValueError("Duplicate nonnegative slots have no deterministic reference")
    name = str(cache.dtype)
    if mode in (3, 4):
        if mode == 4:
            if cache.shape[:3] != cache_scale.shape[:3]:
                raise ValueError(
                    "HiFloat4 cache and cache_scale must have matching leading dimensions"
                )
            data, scales = _hifloat4(values, alg)
        else:
            data, scales = _fp4(values, alg, "e1m2" in name)
        logical_numpy_fp4 = not isinstance(cache, torch.Tensor) and "float4" in name
        if not logical_numpy_fp4:
            data = data[:, ::2] | (data[:, 1::2] << 4)
    elif mode == 2:
        data, scales = _hif8(values.float() * x_scale), None
    else:
        if "uint8" in name or "hifloat8" in name:
            name = "float8_e4m3fn" if torch_api else "hifloat8"
        data, scales = _fp8(values, mode, round_scale, name)
    cache_rows[slots[valid], : data.shape[-1]] = data[valid]
    if scales is not None:
        scale_itemsize = (
            cache_scale.element_size()
            if isinstance(cache_scale, torch.Tensor)
            else cache_scale.dtype.itemsize
        )
        if scales.element_size() != scale_itemsize:
            raise ValueError(
                "Golden requires the original cache scale dtype; TTK Promote changes its width."
            )
        encoded = scales.contiguous().view(torch.uint8).reshape(len(values), -1)
        scale_rows[slots[valid], : encoded.shape[-1]] = encoded[valid]
    if isinstance(cache, torch.Tensor):
        return [
            cache_bytes.view(cache.dtype).reshape(cache.shape),
            scale_bytes.view(cache_scale.dtype).reshape(cache_scale.shape),
        ]
    return [_numpy_output(cache_bytes, cache), _numpy_output(scale_bytes, cache_scale)]


def _indexer_core(
    cache,
    cache_scale,
    x,
    slot_mapping,
    quant_mode=1,
    round_scale=True,
    scale=1.0,
    scale_alg=0,
):
    return _reference(
        cache,
        cache_scale,
        x,
        slot_mapping,
        int(quant_mode),
        bool(round_scale),
        float(scale),
        int(scale_alg),
    )


def _encode_mxfp4_ceil_row(x_row, d):
    # Compatibility bridge for existing independent NPU regression scripts.
    data, scale = _fp4(_tensor(x_row).reshape(1, d), 1)
    packed = data[:, ::2] | (data[:, 1::2] << 4)
    return packed.reshape(-1).numpy(), scale.reshape(-1).numpy()


class IndexerQuantCacheReference:
    """GPU Torch composition, not a fused competitor. Supports modes 0 through 4."""

    torch_api = False

    def __call__(
        self,
        cache,
        cache_scale,
        x,
        slot_mapping,
        quant_mode=1,
        round_scale=True,
        x_scale=1.0,
        scale_alg=0,
        **kwargs,
    ):
        mode, rounding, scale, alg = _attrs(
            quant_mode, round_scale, x_scale, scale_alg, kwargs
        )
        return _reference(
            cache,
            cache_scale,
            x,
            slot_mapping,
            mode,
            rounding,
            scale,
            alg,
            self.torch_api,
        )


class IndexerQuantCacheTorchReference(IndexerQuantCacheReference):
    torch_api = True

    def __call__(
        self,
        cache,
        cache_scale,
        x,
        slot_mapping,
        *,
        quant_mode="fp8",
        round_scale=True,
        x_scale=1.0,
        scale_alg=0,
        **kwargs,
    ):
        mode, rounding, scale, alg = _attrs(
            quant_mode, round_scale, x_scale, scale_alg, kwargs
        )
        return [
            None,
            *_reference(
                cache,
                cache_scale,
                x,
                slot_mapping,
                mode,
                rounding,
                scale,
                alg,
                torch_api=True,
            ),
        ]


class IndexerQuantCacheTestSpec:
    third_party = {"torch": IndexerQuantCacheReference}

    @staticmethod
    def golden(
        cache,
        cache_scale,
        x,
        slot_mapping,
        quant_mode=1,
        round_scale=True,
        x_scale=1.0,
        scale_alg=0,
        **kwargs,
    ):
        mode, rounding, scale, alg = _attrs(
            quant_mode, round_scale, x_scale, scale_alg, kwargs
        )
        # Main Golden always computes on CPU; third_party preserves the GPU device.
        args = [
            v.detach().cpu() if isinstance(v, torch.Tensor) else v
            for v in (cache, cache_scale, x, slot_mapping)
        ]
        result = _reference(*args, mode, rounding, scale, alg)
        return [
            _numpy_output(out, original) if isinstance(out, torch.Tensor) else out
            for out, original in zip(result, (cache, cache_scale))
        ]

    @staticmethod
    def customize_inputs(cache, cache_scale, x, slot_mapping, *args, **kwargs):
        # ACLNN runners do not all support tensor values in attributes. Apply only
        # an explicit testcase value; otherwise preserve inputs, including negatives.
        values = kwargs.get("slot_mapping_values")
        if values is not None and slot_mapping is not None:
            if isinstance(slot_mapping, torch.Tensor):
                supplied = torch.as_tensor(
                    values, dtype=slot_mapping.dtype, device=slot_mapping.device
                )
            else:
                supplied = np.asarray(values, dtype=slot_mapping.dtype)
            if supplied.shape != slot_mapping.shape:
                raise ValueError(
                    "slot_mapping_values shape must match the testcase slot tensor"
                )
            slot_mapping[...] = supplied
        return cache, cache_scale, x, slot_mapping

    # Encoded caches need their original dtype; promoting them loses the format.
    # Row scales follow the FP32 amax/coefficient computation and power-of-two
    # rounding above. Compare their stored bits too, including untouched slots.
    tolerance = {
        "uint8": {"standard": "binary_equal"},
        "hifloat4": {"standard": "binary_equal"},
        "hifloat4_scale": {"standard": "binary_equal"},
        "float8_e4m3fn": {"standard": "binary_equal"},
        "float8_e5m2": {"standard": "binary_equal"},
        "float32": {"standard": "binary_equal"},
        "float4_e2m1": {"standard": "binary_equal"},
        "float4_e1m2": {"standard": "binary_equal"},
        "float8_e8m0": {"standard": "binary_equal"},
    }


class IndexerQuantCacheTorchTestSpec(IndexerQuantCacheTestSpec):
    third_party = {"torch": IndexerQuantCacheTorchReference}

    @staticmethod
    def golden(
        cache,
        cache_scale,
        x,
        slot_mapping,
        quant_mode="fp8",
        round_scale=True,
        x_scale=1.0,
        scale_alg=0,
        **kwargs,
    ):
        mode, rounding, scale, alg = _attrs(
            quant_mode, round_scale, x_scale, scale_alg, kwargs
        )
        args = [
            v.detach().cpu() if isinstance(v, torch.Tensor) else v
            for v in (cache, cache_scale, x, slot_mapping)
        ]
        result = _reference(*args, mode, rounding, scale, alg, torch_api=True)
        return [
            None,
            *[
                _numpy_output(out, original) if isinstance(out, torch.Tensor) else out
                for out, original in zip(result, (cache, cache_scale))
            ],
        ]
