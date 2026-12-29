#!/usr/bin/python
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy
import torch

__spec__ = {
    "moe_finalize_routing_v2": "MoeFinalizeRoutingV2TestSpec",
    "aclnnMoeFinalizeRoutingV2": "AclnnMoeFinalizeRoutingV2TestSpec",
    "aclnnMoeFinalizeRoutingV4": "AclnnMoeFinalizeRoutingV4TestSpec",
    "aclnnMoeFinalizeRoutingV5": "AclnnMoeFinalizeRoutingV5TestSpec",
    "cann_ops_transformer.moe_finalize_routing": "TorchMoeFinalizeRoutingTestSpec",
    "torch.ops.cann_ops_transformer.moe_finalize_routing": "TorchMoeFinalizeRoutingTestSpec",
}


def _tensor_numel(t):
    """Element count for both torch.Tensor (numel method) and numpy.ndarray (size property)."""
    if hasattr(t, "numel"):
        return t.numel()
    return t.size


def _to_byte_tensor(value):
    """Convert FP4/FP8/E8M0 payloads to a uint8 Torch tensor.

    Native torch.float4/float8/float8_e8m0 tensors have no NumPy equivalent
    and cannot pass through numpy.ascontiguousarray; reinterpret their bytes
    via view(torch.uint8) instead. NumPy payloads keep the existing byte-view
    path so the close-mode (NumPy) golden is unchanged.
    """
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().contiguous().view(torch.uint8)
    return torch.from_numpy(numpy.ascontiguousarray(value).view(numpy.uint8))


def _to_numpy(value):
    if hasattr(value, "cpu") and hasattr(value, "numpy"):
        value = value.detach().cpu()
        try:
            return value.numpy()
        except (TypeError, RuntimeError):
            import ml_dtypes

            elem = value.dtype
            if elem == torch.float8_e4m3fn:
                return value.view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
            if elem == torch.float8_e5m2:
                return value.view(torch.uint8).numpy().view(ml_dtypes.float8_e5m2)
            if elem == getattr(torch, "float8_e8m0fnu", None):
                # E8M0 is consumed as raw exponent bytes (see the MXFP4/MXFP8 golden
                # paths, which read scale storage via .view(numpy.uint8)); keep the
                # bytes instead of converting 2**x values to BF16 storage.
                return value.view(torch.uint8).numpy()
            return value.to(torch.float32).numpy().astype(ml_dtypes.bfloat16)
    return value


def _restore_type(value, template):
    if (
        template is not None
        and hasattr(template, "cpu")
        and hasattr(template, "numpy")
        and value is not None
    ):
        try:
            return torch.from_numpy(value)
        except TypeError:
            return torch.from_numpy(value.astype(numpy.float32)).to(torch.bfloat16)
    return value


# Default to local comparison; --compare cross_check selects the L2 preset.
_TOLERANCE = {
    "float16": {"standard": "stat_rel_err", "level": "L2"},
    "bfloat16": {"standard": "stat_rel_err", "level": "L2"},
    "float32": {"standard": "stat_rel_err", "level": "L2"},
}


_E2M1_CODE_MASK = 0xF
_E2M1_MAGNITUDE_MASK = 0x7
_E2M1_SIGN_MASK = 0x8
_E2M1_MANTISSA_BITS = 1
_E2M1_MANTISSA_MASK = 0x1
_E2M1_EXPONENT_BIAS = 1
_E2M1_MANTISSA_UNIT = 0.5
_E8M0_EXPONENT_BIAS = 127
_E8M0_NAN_CODE = 0xFF
_MXFP4_SCALE_GROUP_SIZE = 32
_FIRST_ROW_ROUTING_MODE = 2
_ROUTING_MODE_COUNT = 4
_EXPERT_RANGE_SIZE = 2
_DISABLED_EXPERT_RANGE = (-1, -1)
_MXFP4_TEST_SEED = 20261112
_MXFP4_TEST_SCALE_EXPONENT_RADIUS = 4
_MXFP4_TEST_MIN_SCALE_STRIDE = 97
_MXFP4_TEST_NEXT_SCALE_STRIDE = 101
_MXFP8_SCALE_GROUP_SIZE = 32
_MXFP8_TEST_SEED = 20261124
_MXFP8_TEST_SCALE_EXPONENT_RADIUS = 4
_MXFP8_TEST_MIN_SCALE_STRIDE = 97
_MXFP8_TEST_NEXT_SCALE_STRIDE = 101
_HIF4_SCALE_GROUP_SIZE = 64
_HIF4_TEST_SEED = 20261222
_HIF4_NIBBLE_LUT = numpy.array(
    [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75], dtype=numpy.float32
)
_HIF4_E6M2_BIAS = 48


def _dtype_name(value):
    if value is None:
        return ""
    return str(getattr(value, "dtype", value)).replace("torch.", "")


def _is_hif4_payload(expanded_x, expanded_x_scale):
    """HIFLOAT4 is either hifloat4/float4_e1m2 or uint8 + FLOAT32 scale."""
    ex_name = _dtype_name(expanded_x)
    if "hifloat4" in ex_name or "float4_e1m2" in ex_name:
        return True
    return "uint8" in ex_name and "float32" in _dtype_name(expanded_x_scale)


def _hif4_nibble_to_float(codes):
    codes = numpy.asarray(codes, dtype=numpy.uint8)
    value = _HIF4_NIBBLE_LUT[(codes & 0x07).astype(numpy.int64)]
    return numpy.where((codes & 0x08) != 0, -value, value).astype(numpy.float32)


def _hif4_decode_expanded_x(expanded_x, scale_blocks):
    """Decode HIFLOAT4 payload to logical float32 (R, H)."""
    arr = _to_numpy(expanded_x)
    ex_name = _dtype_name(arr)
    h = int(scale_blocks) * _HIF4_SCALE_GROUP_SIZE
    if "hifloat4" in ex_name or "float4_e1m2" in ex_name:
        # TTK kernel mode carries unpacked 4-bit values in one byte per element.
        raw = numpy.ascontiguousarray(arr).view(numpy.uint8)
        if raw.ndim not in (2, 3) or raw.shape[-1] != h:
            raise ValueError(f"invalid HIFLOAT4 expanded_x shape: {arr.shape}")
        rows = raw.shape[0] if raw.ndim == 2 else raw.shape[0] * raw.shape[1]
        codes = (raw.reshape(rows, h) & 0x0F).astype(numpy.uint8)
        return _hif4_nibble_to_float(codes)
    if "uint8" in ex_name:
        raw = numpy.ascontiguousarray(arr).view(numpy.uint8)
        if raw.ndim not in (2, 3):
            raise ValueError(f"invalid HIFLOAT4 expanded_x shape: {arr.shape}")
        rows = raw.shape[0] if raw.ndim == 2 else raw.shape[0] * raw.shape[1]
        if raw.shape[-1] * 2 == h:
            # Torch/API representation: two HIFLOAT4 nibbles per byte.
            raw2d = raw.reshape(rows, raw.shape[-1])
            lo = (raw2d & 0x0F).astype(numpy.uint8)
            hi = ((raw2d >> 4) & 0x0F).astype(numpy.uint8)
            decoded = numpy.empty((rows, h), dtype=numpy.float32)
            decoded[:, 0::2] = _hif4_nibble_to_float(lo)
            decoded[:, 1::2] = _hif4_nibble_to_float(hi)
            return decoded
        if raw.shape[-1] == h:
            return _hif4_nibble_to_float(
                (raw.reshape(rows, h) & 0x0F).astype(numpy.uint8)
            )
    raise ValueError(
        f"unsupported HIFLOAT4 expanded_x dtype/shape: {arr.dtype} {arr.shape}"
    )


def _hif4_scale_components(expanded_x_scale):
    """Return BF16 (Ea, 2^(Eb+Ec)) components matching kernel BF16 op order."""
    scale = numpy.ascontiguousarray(_to_numpy(expanded_x_scale), dtype=numpy.float32)
    if scale.ndim != 2:
        raise ValueError(f"HIFLOAT4 expanded_x_scale must be 2D, got {scale.shape}")
    rows, blocks = scale.shape
    bits = scale.view(numpy.uint32)
    codes = numpy.arange(256, dtype=numpy.uint32)
    exp = (codes >> 2) & 0x3F
    man = codes & 0x03
    sa_lut = (
        numpy.exp2(exp.astype(numpy.float64) - _HIF4_E6M2_BIAS)
        * (1.0 + man.astype(numpy.float64) / 4.0)
    ).astype(numpy.float32)
    sa_lut[0xFF] = numpy.float32(numpy.nan)
    sa = sa_lut[(bits & 0xFF).astype(numpy.int64)]
    eb = ((bits >> 8) & 0xFF).astype(numpy.uint32)
    ec = ((bits >> 16) & 0xFFFF).astype(numpy.uint32)
    pos = numpy.arange(_HIF4_SCALE_GROUP_SIZE, dtype=numpy.uint32)
    eb_bits = (eb[:, :, None] >> (pos // 8)) & 1
    ec_bits = (ec[:, :, None] >> (pos // 4)) & 1
    pow2 = numpy.exp2((eb_bits + ec_bits).astype(numpy.float32)).astype(numpy.float32)
    ea = numpy.repeat(sa, _HIF4_SCALE_GROUP_SIZE, axis=1).astype(numpy.float32)
    pow_flat = pow2.reshape(rows, blocks * _HIF4_SCALE_GROUP_SIZE).astype(numpy.float32)
    return (
        torch.from_numpy(ea).to(torch.bfloat16),
        torch.from_numpy(pow_flat).to(torch.bfloat16),
    )


def _hif4_scale_factor_code(value):
    value = float(value)
    if value <= 0.0:
        raise ValueError("E6M2 scale factor must be positive")
    exponent = int(numpy.floor(numpy.log2(value)))
    mantissa = int(round((value / (2.0**exponent) - 1.0) * 4.0))
    if mantissa == 4:
        exponent += 1
        mantissa = 0
    return ((exponent + _HIF4_E6M2_BIAS) << 2 | mantissa) & 0xFF


def _write_hif4_scale(scale_tensor, bits_u32):
    import torch

    raw = numpy.ascontiguousarray(bits_u32, dtype=numpy.uint32).view(numpy.uint8)
    if isinstance(scale_tensor, torch.Tensor):
        scale_tensor.view(torch.uint8).copy_(torch.from_numpy(raw))
    else:
        scale_tensor.view(numpy.uint8)[...] = raw


def _hif4_write_expanded_x(expanded_x, codes):
    import torch

    shape = tuple(expanded_x.shape)
    ex_name = _dtype_name(expanded_x)
    flat_codes = numpy.ascontiguousarray(codes, dtype=numpy.uint8)
    if "hifloat4" in ex_name or "float4_e1m2" in ex_name:
        reshaped = flat_codes.reshape(shape)
        if isinstance(expanded_x, torch.Tensor):
            expanded_x.view(torch.uint8).copy_(torch.from_numpy(reshaped))
        else:
            expanded_x.view(numpy.uint8)[...] = reshaped
        return
    rows, h = flat_codes.shape
    if len(shape) == 2 and shape[1] * 2 == h:
        packed = (flat_codes[:, 0::2] | (flat_codes[:, 1::2] << 4)).reshape(shape)
        _ttk_write_u8view(expanded_x, packed)
        return
    if len(shape) == 3 and shape[2] * 2 == h:
        packed = (flat_codes[:, 0::2] | (flat_codes[:, 1::2] << 4)).reshape(shape)
        _ttk_write_u8view(expanded_x, packed)
        return
    if shape[-1] == h:
        _ttk_write_u8view(expanded_x, flat_codes.reshape(shape))
        return
    raise ValueError(f"unsupported HIFLOAT4 expanded_x shape: {shape}")


def _resolve_k(scales, k):
    """Resolve K the same way as the operator does for every input type.

    K is scales.shape[1] when the routing weights are provided, otherwise it is the attribute k
    (default 1). An explicit k greater than 1 must equal scales.shape[1]. A negative k is rejected
    before any division or modulo that uses the resolved K.
    """
    k_val = 1 if k is None else int(k)
    if k_val < 0:
        raise ValueError("k must not be negative")
    if scales is None:
        if k_val <= 0:
            raise ValueError("k must be positive when scales is absent")
        return k_val
    if getattr(scales, "ndim", 0) != 2:
        raise ValueError("scales must be 2D")
    derived = int(scales.shape[1])
    if k_val > 1 and k_val != derived:
        raise ValueError("k must equal scales dim 1")
    if derived <= 0:
        raise ValueError("K derived from scales dim 1 must be positive")
    return derived


def _hif4_golden(
    expanded_x,
    expanded_row_idx,
    x1,
    x2,
    bias,
    scales,
    expert_idx,
    expanded_x_scale,
    drop_pad_mode,
    k,
):
    import ml_dtypes

    if expanded_x_scale is None:
        raise ValueError("HIFLOAT4 requires expanded_x_scale")
    scale_f32 = numpy.ascontiguousarray(
        _to_numpy(expanded_x_scale), dtype=numpy.float32
    )
    if scale_f32.ndim != 2:
        raise ValueError("HIFLOAT4 expanded_x_scale must be 2D")
    decoded = _hif4_decode_expanded_x(expanded_x, scale_f32.shape[1])
    ea_bf16, pow_bf16 = _hif4_scale_components(scale_f32)
    if decoded.shape != tuple(ea_bf16.shape):
        raise ValueError(
            f"HIFLOAT4 data/scale shape mismatch: {decoded.shape} vs {tuple(ea_bf16.shape)}"
        )
    rows, h = decoded.shape
    decoded_bf16 = torch.from_numpy(decoded).to(torch.bfloat16)
    deq = ((decoded_bf16 * pow_bf16).to(torch.bfloat16) * ea_bf16).to(torch.bfloat16)
    idx = numpy.ascontiguousarray(
        _to_numpy(expanded_row_idx), dtype=numpy.int64
    ).reshape(-1)
    scales_np = _to_numpy(scales)
    if scales_np is not None:
        scales_np = numpy.asarray(scales_np, dtype=numpy.float32)
    k_val = _resolve_k(scales_np, k)
    if idx.size % k_val != 0:
        raise ValueError("HIFLOAT4 expanded_row_idx length must be divisible by k")
    num_rows = idx.size // k_val
    routes = (
        idx.reshape(k_val, num_rows).T
        if drop_pad_mode < _FIRST_ROW_ROUTING_MODE
        else idx.reshape(num_rows, k_val)
    )
    out = torch.zeros((num_rows, h), dtype=torch.bfloat16)
    x1_np = _to_numpy(x1)
    x2_np = _to_numpy(x2)
    if x1_np is not None:
        out = (
            torch.from_numpy(numpy.asarray(x1_np, dtype=numpy.float32))
            .to(torch.bfloat16)
            .clone()
        )
    if x2_np is not None:
        out = (
            out
            + torch.from_numpy(numpy.asarray(x2_np, dtype=numpy.float32)).to(
                torch.bfloat16
            )
        ).to(torch.bfloat16)
    bias_np = _to_numpy(bias)
    bias_t = None
    if bias_np is not None:
        bias_t = torch.from_numpy(numpy.asarray(bias_np, dtype=numpy.float32)).to(
            torch.bfloat16
        )
    scales_t = None
    if scales_np is not None:
        scales_t = torch.from_numpy(numpy.asarray(scales_np, dtype=numpy.float32)).to(
            torch.bfloat16
        )
    expert_np = _to_numpy(expert_idx)
    if expert_np is not None:
        expert_np = numpy.asarray(expert_np, dtype=numpy.int64)
    for row in range(num_rows):
        for branch in range(k_val):
            physical = int(routes[row, branch])
            if physical < 0 or physical >= rows:
                continue
            value = deq[physical].clone()
            if bias_t is not None:
                if expert_np is None:
                    raise ValueError("HIFLOAT4 bias requires expert_idx")
                expert = int(expert_np[row, branch])
                if expert < 0 or expert >= bias_t.shape[0]:
                    continue
                value = (value + bias_t[expert]).to(torch.bfloat16)
            if scales_t is not None:
                value = (value * scales_t[row, branch]).to(torch.bfloat16)
            out[row] = (out[row] + value).to(torch.bfloat16)
    return [out.to(torch.float32).numpy().astype(ml_dtypes.bfloat16)]


def _hif4_customize_inputs(
    expanded_x,
    expanded_row_idx,
    x1,
    x2,
    bias,
    scales,
    expert_idx,
    x,
    alpha1,
    alpha2,
    v,
    expanded_x_scale,
    **kwargs,
):
    import torch

    scale_np = _to_numpy(expanded_x_scale)
    if scale_np is None or scale_np.ndim != 2:
        raise ValueError("HIFLOAT4 ST requires a 2D expanded_x_scale")
    rows, blocks = scale_np.shape
    h = blocks * _HIF4_SCALE_GROUP_SIZE
    rng = numpy.random.default_rng(_HIF4_TEST_SEED)
    codes = (
        (numpy.arange(rows * h, dtype=numpy.uint32) % 16)
        .reshape(rows, h)
        .astype(numpy.uint8)
    )
    _hif4_write_expanded_x(expanded_x, codes)
    factors = [1.0, 1.5, 0.5, 0.25, 1.25]
    sa_lut = numpy.array(
        [_hif4_scale_factor_code(f) for f in factors], dtype=numpy.uint32
    )
    row_idx = numpy.arange(rows, dtype=numpy.uint32)[:, None]
    col_idx = numpy.arange(blocks, dtype=numpy.uint32)[None, :]
    ea = sa_lut[(row_idx + col_idx) % len(factors)]
    eb = rng.integers(0, 256, size=(rows, blocks), dtype=numpy.uint32)
    ec = rng.integers(0, 0x10000, size=(rows, blocks), dtype=numpy.uint32)
    bits = (ea | (eb << 8) | (ec << 16)).astype(numpy.uint32)
    _write_hif4_scale(expanded_x_scale, bits)

    k_val = _resolve_k(_to_numpy(scales), kwargs.get("k", 1))
    n = _tensor_numel(expanded_row_idx) // k_val
    mode = kwargs.get("drop_pad_mode", kwargs.get("dropPadMode", 0))
    # 用例名含 tail2routes 时，每个 token 只有最后两路有效：不传路由权重时其余路由为 -1（整路跳过）；
    # 传入路由权重时其余各路的权重为 0。用于验证 K 分批处理时尾批读取的是最后几路路由。
    only_last_two_routes = "tail2routes" in str(kwargs.get("testcase_name", ""))
    routes = rng.integers(0, rows, size=(n, k_val), dtype=numpy.int32)
    if only_last_two_routes:
        if scales is None:
            routes[:, :-2] = -1
    elif n > 0:
        routes[0, -1] = -1
        routes[-1] = -1
        routes[0, 0] = rows - 1
    if n > 2 and not only_last_two_routes:
        routes[1, 0] = rows
        if k_val > 1:
            routes[1, 1] = 0
    _ttk_write_tensor(
        expanded_row_idx,
        (routes.T if mode < _FIRST_ROW_ROUTING_MODE else routes).reshape(-1),
    )
    for tensor in (x1, x2, bias):
        if tensor is not None:
            _ttk_write_tensor(
                tensor, rng.normal(size=tuple(tensor.shape)).astype(numpy.float32)
            )
    if scales is not None:
        weights = rng.uniform(0.5, 2.0, size=tuple(scales.shape)).astype(numpy.float32)
        if only_last_two_routes:
            weights[:, :-2] = 0.0
        _ttk_write_tensor(scales, weights)
    if expert_idx is not None:
        expert_rows = bias.shape[0] if bias is not None else max(rows, 1)
        _ttk_write_tensor(
            expert_idx,
            rng.integers(
                0, expert_rows, size=tuple(expert_idx.shape), dtype=numpy.int32
            ),
        )
    return (
        expanded_x,
        expanded_row_idx,
        x1,
        x2,
        bias,
        scales,
        expert_idx,
        x,
        alpha1,
        alpha2,
        v,
        expanded_x_scale,
    )


class _MoeFinalizeRoutingV2TorchImpl:
    """Independent Torch reference used by the remote GPU cross-check."""

    def __call__(
        self,
        expanded_x,
        expanded_row_idx,
        x1,
        x2,
        bias,
        scales,
        expert_idx,
        x=None,
        alpha1=None,
        alpha2=None,
        v=None,
        expanded_x_scale=None,
        *,
        drop_pad_mode=0,
        zero_expert_range=None,
        copy_expert_range=None,
        constant_expert_range=None,
        k=1,
        **kwargs,
    ):
        zero_expert_range = zero_expert_range or []
        copy_expert_range = copy_expert_range or []
        constant_expert_range = constant_expert_range or []
        if _is_hif4_payload(expanded_x, expanded_x_scale):
            return self._hif4(
                expanded_x,
                expanded_row_idx,
                x1,
                x2,
                bias,
                scales,
                expanded_x_scale,
                expert_idx,
                drop_pad_mode,
                k,
            )
        _ex_dtype = str(expanded_x.dtype).replace("torch.", "")
        # The XPU service can forward logical FP4 as raw bytes when its NumPy
        # environment cannot restore the custom dtype. MXFP4 has 3-D block scales.
        raw_fp4 = (
            isinstance(expanded_x, numpy.ndarray)
            and expanded_x.dtype == numpy.uint8
            and expanded_x_scale is not None
            and expanded_x_scale.ndim == 3
        )
        if _ex_dtype == "float4_e2m1" or raw_fp4:
            return self._mxfp4(
                expanded_x,
                expanded_row_idx,
                x1,
                x2,
                bias,
                scales,
                expanded_x_scale,
                expert_idx,
                drop_pad_mode,
                k,
                x,
                alpha1,
                alpha2,
                v,
                zero_expert_range,
                copy_expert_range,
                constant_expert_range,
            )
        if _ex_dtype in ("float8_e4m3fn", "float8_e5m2"):
            return self._mxfp8(
                expanded_x,
                expanded_row_idx,
                x1,
                x2,
                bias,
                scales,
                expanded_x_scale,
                expert_idx,
                drop_pad_mode,
                k,
            )
        output_dtype = expanded_x.dtype
        compute_dtype = (
            torch.float64 if output_dtype == torch.float32 else torch.float32
        )
        bsk = expanded_row_idx.shape[0]
        hidden_size = expanded_x.shape[-1]
        if hidden_size == 0:
            return [torch.empty((0,), dtype=output_dtype, device=expanded_x.device)]

        expanded_x_2d = expanded_x.reshape(-1, hidden_size)
        topk = scales.shape[1] if scales is not None else int(k)
        num_rows = bsk // topk
        routes = (
            expanded_row_idx.reshape(topk, num_rows).T
            if drop_pad_mode in (0, 1)
            else expanded_row_idx.reshape(num_rows, topk)
        )
        out = torch.zeros(
            (num_rows, hidden_size), dtype=compute_dtype, device=expanded_x.device
        )
        if x1 is not None:
            out += x1.to(compute_dtype)
        if x2 is not None:
            out += x2.to(compute_dtype)

        num_physical_rows = expanded_x_2d.shape[0]
        if num_physical_rows == 0:
            return [out.to(output_dtype)]

        has_constants = (
            constant_expert_range
            and constant_expert_range[0] < constant_expert_range[1]
            and all(t is not None for t in (alpha1, alpha2, v))
        )
        # Preserve the top-k accumulation order while gathering all tokens on-device.
        for topk_idx in range(topk):
            physical = routes[:, topk_idx].long()
            valid = (physical >= 0) & (physical < num_physical_rows)
            value = expanded_x_2d[physical.clamp(0, num_physical_rows - 1)].to(
                compute_dtype
            )
            if expert_idx is not None:
                expert = expert_idx[:, topk_idx].long()
                if x is not None:
                    if zero_expert_range:
                        start, end = zero_expert_range
                        valid = valid & ~((expert >= start) & (expert < end))
                    if has_constants:
                        start, end = constant_expert_range
                        constant = (expert >= start) & (expert < end)
                        ids = (expert - start).clamp(0, alpha1.shape[0] - 1)
                        constant_value = (alpha1[ids] * x + alpha2[ids] * v[ids]).to(
                            compute_dtype
                        )
                        value = torch.where(constant[:, None], constant_value, value)
                    if copy_expert_range:
                        start, end = copy_expert_range
                        copy = (expert >= start) & (expert < end)
                        value = torch.where(copy[:, None], x.to(compute_dtype), value)
                if bias is not None:
                    valid = valid & (expert >= 0) & (expert < bias.shape[0])
                    value = value + bias[expert.clamp(0, bias.shape[0] - 1)].to(
                        compute_dtype
                    )
            if scales is not None:
                value = value * scales[:, topk_idx, None].to(compute_dtype)
            out += torch.where(valid[:, None], value, 0)

        return [out.to(output_dtype)]

    @classmethod
    def _hif4(
        cls,
        expanded_x,
        expanded_row_idx,
        x1,
        x2,
        bias,
        scales,
        expanded_x_scale,
        expert_idx,
        drop_pad_mode,
        k,
    ):
        device = expanded_row_idx.device
        scale_blocks = expanded_x_scale.shape[-1]
        h = int(scale_blocks) * _HIF4_SCALE_GROUP_SIZE
        packed_bytes = _to_byte_tensor(expanded_x).to(device=device)
        if expanded_x.dtype == torch.uint8:
            raw = packed_bytes.reshape(-1, packed_bytes.shape[-1])
            lo = raw & 0x0F
            hi = (raw >> 4) & 0x0F
            lut = torch.tensor(_HIF4_NIBBLE_LUT, dtype=torch.float32, device=device)
            lo_val = torch.where(
                (lo & 0x08) != 0, -lut[(lo & 0x07).long()], lut[(lo & 0x07).long()]
            )
            hi_val = torch.where(
                (hi & 0x08) != 0, -lut[(hi & 0x07).long()], lut[(hi & 0x07).long()]
            )
            decoded = torch.empty((raw.shape[0], h), dtype=torch.float32, device=device)
            decoded[:, 0::2] = lo_val
            decoded[:, 1::2] = hi_val
        else:
            raw = packed_bytes.reshape(-1, h).long() & 0x0F
            lut = torch.tensor(_HIF4_NIBBLE_LUT, dtype=torch.float32, device=device)
            decoded = torch.where(
                (raw & 0x08) != 0, -lut[(raw & 0x07)], lut[(raw & 0x07)]
            )
        rows = decoded.shape[0]
        bits = expanded_x_scale.contiguous().view(torch.int32).long() & 0xFFFFFFFF
        codes = torch.arange(256, device=device, dtype=torch.int64)
        exp = (codes >> 2) & 0x3F
        man = codes & 0x03
        sa_lut = torch.pow(2.0, (exp - _HIF4_E6M2_BIAS).float()) * (
            1.0 + man.float() / 4.0
        )
        sa_lut[0xFF] = float("nan")
        sa = sa_lut[bits & 0xFF]
        eb = (bits >> 8) & 0xFF
        ec = (bits >> 16) & 0xFFFF
        pos = torch.arange(_HIF4_SCALE_GROUP_SIZE, device=device, dtype=torch.int64)
        eb_bits = (eb[:, :, None] >> (pos // 8)) & 1
        ec_bits = (ec[:, :, None] >> (pos // 4)) & 1
        decoded_bf16 = decoded.to(torch.bfloat16)
        ea_bf16 = (
            sa[:, :, None]
            .expand(rows, scale_blocks, _HIF4_SCALE_GROUP_SIZE)
            .reshape(rows, h)
            .to(torch.bfloat16)
        )
        pow_bf16 = (
            torch.pow(2.0, (eb_bits + ec_bits).float())
            .reshape(rows, h)
            .to(torch.bfloat16)
        )
        deq = ((decoded_bf16 * pow_bf16).to(torch.bfloat16) * ea_bf16).to(
            torch.bfloat16
        )
        idx = expanded_row_idx.to(device=device, dtype=torch.long).reshape(-1)
        scales_cpu = (
            None if scales is None else scales.detach().cpu().to(torch.float32).numpy()
        )
        k_val = _resolve_k(scales_cpu, k)
        num_rows = idx.numel() // k_val
        routes = (
            idx.reshape(k_val, num_rows).T
            if drop_pad_mode < _FIRST_ROW_ROUTING_MODE
            else idx.reshape(num_rows, k_val)
        )
        out = torch.zeros((num_rows, h), dtype=torch.bfloat16, device=device)
        x1_bf16 = None if x1 is None else x1.to(device=device, dtype=torch.bfloat16)
        x2_bf16 = None if x2 is None else x2.to(device=device, dtype=torch.bfloat16)
        if x1_bf16 is not None:
            out = x1_bf16.clone()
        if x2_bf16 is not None:
            out = (out + x2_bf16).to(torch.bfloat16)
        bias_bf16 = (
            None if bias is None else bias.to(device=device, dtype=torch.bfloat16)
        )
        scales_bf16 = (
            None if scales is None else scales.to(device=device, dtype=torch.bfloat16)
        )
        expert = (
            None
            if expert_idx is None
            else expert_idx.to(device=device, dtype=torch.long)
        )
        for branch in range(k_val):
            physical = routes[:, branch]
            valid = (physical >= 0) & (physical < rows)
            value = deq[physical.clamp(0, rows - 1)].clone()
            if bias_bf16 is not None:
                expert_branch = expert[:, branch]
                valid = (
                    valid & (expert_branch >= 0) & (expert_branch < bias_bf16.shape[0])
                )
                value = (
                    value + bias_bf16[expert_branch.clamp(0, bias_bf16.shape[0] - 1)]
                ).to(torch.bfloat16)
            if scales_bf16 is not None:
                value = (value * scales_bf16[:, branch, None]).to(torch.bfloat16)
            out = torch.where(valid[:, None], (out + value).to(torch.bfloat16), out)
        return [out.to(torch.bfloat16)]

    @staticmethod
    def _mxfp4(
        expanded_x,
        expanded_row_idx,
        x1,
        x2,
        bias,
        scales,
        expanded_x_scale,
        expert_idx,
        drop_pad_mode,
        k,
        x,
        alpha1,
        alpha2,
        v,
        zero_range,
        copy_range,
        constant_range,
    ):
        # The remote transport keeps custom FP4/E8M0 arrays as NumPy byte
        # storage. Decode and compute with independent Torch ops on the GPU.
        device = expanded_row_idx.device
        width = expanded_x.shape[-1]
        rows = _tensor_numel(expanded_x) // width
        num_rows = expanded_row_idx.numel() // int(k)
        codes = (
            _to_byte_tensor(expanded_x).to(device=device).reshape(rows, width).long()
            & _E2M1_CODE_MASK
        )
        # Decode sign/exponent/mantissa, independently of the CPU golden LUT.
        magnitude = codes & _E2M1_MAGNITUDE_MASK
        exponent = magnitude >> _E2M1_MANTISSA_BITS
        mantissa = (magnitude & _E2M1_MANTISSA_MASK).float()
        values = torch.where(
            exponent == 0,
            mantissa * _E2M1_MANTISSA_UNIT,
            torch.ldexp(
                1.0 + mantissa * _E2M1_MANTISSA_UNIT,
                exponent.int() - _E2M1_EXPONENT_BIAS,
            ),
        )
        values = torch.where((codes & _E2M1_SIGN_MASK) != 0, -values, values)
        scale_codes = (
            _to_byte_tensor(expanded_x_scale).to(device=device).reshape(rows, -1)
        )
        factors = torch.ldexp(
            torch.ones_like(scale_codes, dtype=torch.float32),
            scale_codes.int() - _E8M0_EXPONENT_BIAS,
        )
        factors = torch.where(scale_codes == _E8M0_NAN_CODE, float("nan"), factors)
        columns = torch.arange(width, device=device) // _MXFP4_SCALE_GROUP_SIZE
        decoded = values * factors[:, columns]
        routes = (
            expanded_row_idx.reshape(int(k), num_rows).T
            if drop_pad_mode < _FIRST_ROW_ROUTING_MODE
            else expanded_row_idx.reshape(num_rows, int(k))
        )
        out = torch.zeros((num_rows, width), dtype=torch.float32, device=device)
        for residual in (x1, x2):
            if residual is not None:
                out = out + residual.float()
        for branch in range(int(k)):
            physical = routes[:, branch].long()
            valid = (physical >= 0) & (physical < rows)
            value = decoded[physical.clamp(0, rows - 1)]
            if expert_idx is not None:
                expert = expert_idx[:, branch].long()
                for bounds, kind in (
                    (zero_range, "zero"),
                    (copy_range, "copy"),
                    (constant_range, "constant"),
                ):
                    if len(bounds) != _EXPERT_RANGE_SIZE or bounds[0] < 0:
                        continue
                    selected = (expert >= bounds[0]) & (expert < bounds[1])
                    if kind == "zero":
                        valid = valid & ~selected
                    elif x is not None and kind == "copy":
                        value = torch.where(selected[:, None], x.float(), value)
                    elif x is not None and all(
                        t is not None for t in (alpha1, alpha2, v)
                    ):
                        ids = (expert - bounds[0]).clamp(0, alpha1.shape[0] - 1)
                        constant = (
                            alpha1[ids].float() * x.float()
                            + alpha2[ids].float() * v[ids].float()
                        )
                        value = torch.where(selected[:, None], constant, value)
            if bias is not None:
                expert = expert_idx[:, branch].long()
                valid = valid & (expert >= 0) & (expert < bias.shape[0])
                value = value + bias[expert.clamp(0, bias.shape[0] - 1)].float()
            if scales is not None:
                value = value * scales[:, branch, None].float()
            out = out + torch.where(valid[:, None], value, 0.0)
        return [out.to(torch.bfloat16)]

    @staticmethod
    def _decode_mxfp8(codes, is_e5m2):
        """Decode FP8 bytes with independent Torch bit ops on the GPU."""
        codes = codes.int()
        sign = torch.where((codes & 0x80) != 0, -1.0, 1.0)
        if is_e5m2:
            exponent = (codes >> 2) & 0x1F
            mantissa = (codes & 0x3).float() / 4.0
            bias = 15
            special = exponent == 0x1F
            nan_mask = special & (mantissa != 0)
            inf_mask = special & (mantissa == 0)
        else:
            exponent = (codes >> 3) & 0xF
            mantissa = (codes & 0x7).float() / 8.0
            bias = 7
            nan_mask = (codes & 0x7F) == 0x7F
            inf_mask = torch.zeros_like(codes, dtype=torch.bool)
        value = torch.where(
            exponent != 0,
            torch.ldexp(1.0 + mantissa, exponent - bias),
            mantissa * (2.0 ** (1 - bias)),
        )
        value = value * sign
        value = torch.where(nan_mask, float("nan"), value)
        value = torch.where(inf_mask, sign * float("inf"), value)
        return value

    @classmethod
    def _mxfp8(
        cls,
        expanded_x,
        expanded_row_idx,
        x1,
        x2,
        bias,
        scales,
        expanded_x_scale,
        expert_idx,
        drop_pad_mode,
        k,
    ):
        # MXFP8 keeps a 32-element E8M0 block scale per physical expandedX row
        # (same row as the data, matching moe_init_routing_v3 output). Decode
        # and accumulate with independent Torch ops on the GPU.
        device = expanded_row_idx.device
        is_e5m2 = str(expanded_x.dtype).replace("torch.", "") == "float8_e5m2"
        width = expanded_x.shape[-1]
        rows = _tensor_numel(expanded_x) // width
        num_rows = expanded_row_idx.numel() // int(k)
        codes = _to_byte_tensor(expanded_x).to(device=device).reshape(rows, width)
        values = cls._decode_mxfp8(codes, is_e5m2)
        scale_codes = (
            _to_byte_tensor(expanded_x_scale).to(device=device).reshape(rows, -1)
        )
        factors = torch.ldexp(
            torch.ones_like(scale_codes, dtype=torch.float32),
            scale_codes.int() - _E8M0_EXPONENT_BIAS,
        )
        factors = torch.where(scale_codes == _E8M0_NAN_CODE, float("nan"), factors)
        columns = torch.arange(width, device=device) // _MXFP8_SCALE_GROUP_SIZE
        routes = (
            expanded_row_idx.reshape(int(k), num_rows).T
            if drop_pad_mode < _FIRST_ROW_ROUTING_MODE
            else expanded_row_idx.reshape(num_rows, int(k))
        )
        out = torch.zeros((num_rows, width), dtype=torch.float32, device=device)
        for residual in (x1, x2):
            if residual is not None:
                out = out + residual.float()
        for branch in range(int(k)):
            physical = routes[:, branch].long()
            valid = (physical >= 0) & (physical < rows)
            value = values[physical.clamp(0, rows - 1)]
            # expanded_x_scale shares physical rows with expanded_x
            factor_rows = factors[physical.clamp(0, rows - 1)]
            value = value * factor_rows[:, columns]
            if bias is not None:
                expert = expert_idx[:, branch].long()
                valid = valid & (expert >= 0) & (expert < bias.shape[0])
                value = value + bias[expert.clamp(0, bias.shape[0] - 1)].float()
            if scales is not None:
                value = value * scales[:, branch, None].float()
            out = out + torch.where(valid[:, None], value, 0.0)
        return [out.to(torch.bfloat16)]


class _AclnnMoeFinalizeRoutingV2TorchImpl(_MoeFinalizeRoutingV2TorchImpl):
    def __call__(
        self,
        expandedX,
        expandedRowIdx,
        x1Optional=None,
        x2Optional=None,
        biasOptional=None,
        scalesOptional=None,
        expertIdxOptional=None,
        out=None,
        *,
        xOptional=None,
        alpha1Optional=None,
        alpha2Optional=None,
        vOptional=None,
        expandedXScaleOptional=None,
        dropPadMode=0,
        zeroExpertRange=None,
        copyExpertRange=None,
        constantExpertRange=None,
        k=1,
        **kwargs,
    ):
        return super().__call__(
            expandedX,
            expandedRowIdx,
            x1Optional,
            x2Optional,
            biasOptional,
            scalesOptional,
            expertIdxOptional,
            xOptional,
            alpha1Optional,
            alpha2Optional,
            vOptional,
            expandedXScaleOptional,
            drop_pad_mode=dropPadMode,
            zero_expert_range=zeroExpertRange,
            copy_expert_range=copyExpertRange,
            constant_expert_range=constantExpertRange,
            k=k,
        )


class MoeFinalizeRoutingV2TestSpec:
    third_party = {"torch": _MoeFinalizeRoutingV2TorchImpl}
    tolerance = _TOLERANCE

    @staticmethod
    def golden(
        expanded_x,
        expanded_row_idx,
        x1,
        x2,
        bias,
        scales,
        expert_idx,
        x=None,
        alpha1=None,
        alpha2=None,
        v=None,
        expanded_x_scale=None,
        *,
        drop_pad_mode=0,
        zero_expert_range=None,
        copy_expert_range=None,
        constant_expert_range=None,
        k=1,
        **kwargs,
    ):
        # master TTK passes torch tensors; opstest passes numpy. Normalize to
        # numpy first so the dtype decode paths below always see numpy arrays.
        expanded_x = _to_numpy(expanded_x)
        expanded_row_idx = _to_numpy(expanded_row_idx)
        x1 = _to_numpy(x1)
        x2 = _to_numpy(x2)
        bias = _to_numpy(bias)
        scales = _to_numpy(scales)
        expert_idx = _to_numpy(expert_idx)
        x = _to_numpy(x)
        alpha1 = _to_numpy(alpha1)
        alpha2 = _to_numpy(alpha2)
        v = _to_numpy(v)
        expanded_x_scale = _to_numpy(expanded_x_scale)
        _ex_dtype = str(expanded_x.dtype).replace("torch.", "")
        if _is_hif4_payload(expanded_x, expanded_x_scale):
            return _hif4_golden(
                expanded_x,
                expanded_row_idx,
                x1,
                x2,
                bias,
                scales,
                expert_idx,
                expanded_x_scale,
                drop_pad_mode,
                k,
            )
        if _ex_dtype == "float4_e2m1":
            import ml_dtypes

            h = expanded_x.shape[-1]
            rows = _tensor_numel(expanded_x) // h
            k = _resolve_k(scales, k)
            n = _tensor_numel(expanded_row_idx) // k
            codes = expanded_x.view(numpy.uint8).reshape(rows, h) & _E2M1_CODE_MASK
            lut = numpy.array(
                [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
                numpy.float32,
            )
            # Each physical row has one E8M0 scale per 32 features.
            scale_bytes = expanded_x_scale.view(numpy.uint8).reshape(rows, -1)
            factors = numpy.exp2(
                scale_bytes.astype(numpy.float32) - numpy.float32(_E8M0_EXPONENT_BIAS)
            )
            factors[scale_bytes == _E8M0_NAN_CODE] = numpy.nan
            decoded = (
                lut[codes] * factors[:, numpy.arange(h) // _MXFP4_SCALE_GROUP_SIZE]
            )
            routes = (
                expanded_row_idx.reshape(k, n).T
                if drop_pad_mode < _FIRST_ROW_ROUTING_MODE
                else expanded_row_idx.reshape(n, k)
            )
            out = numpy.zeros((n, h), numpy.float32)
            for aux in (x1, x2):
                if aux is not None:
                    out += aux.astype(numpy.float32)
            for row in range(n):
                for branch in range(k):
                    physical = routes[row, branch]
                    if not 0 <= physical < rows:
                        continue
                    value = decoded[physical]
                    if expert_idx is not None:
                        expert = expert_idx[row, branch]
                        if (
                            zero_expert_range
                            and zero_expert_range[0] <= expert < zero_expert_range[1]
                        ):
                            continue
                        if (
                            x is not None
                            and copy_expert_range
                            and copy_expert_range[0] <= expert < copy_expert_range[1]
                        ):
                            value = x[row].astype(numpy.float32)
                        elif (
                            x is not None
                            and constant_expert_range
                            and constant_expert_range[0]
                            <= expert
                            < constant_expert_range[1]
                            and all(t is not None for t in (alpha1, alpha2, v))
                        ):
                            idx = expert - constant_expert_range[0]
                            value = alpha1[idx].astype(numpy.float32) * x[row].astype(
                                numpy.float32
                            ) + alpha2[idx].astype(numpy.float32) * v[idx].astype(
                                numpy.float32
                            )
                    if bias is not None:
                        expert = expert_idx[row, branch]
                        if not 0 <= expert < len(bias):
                            continue
                        value = value + bias[expert].astype(numpy.float32)
                    if scales is not None:
                        value = value * numpy.float32(scales[row, branch])
                    out[row] += value
            return [out.astype(ml_dtypes.bfloat16)]

        if _ex_dtype in ("float8_e4m3fn", "float8_e5m2"):
            import ml_dtypes

            is_e5m2 = _ex_dtype == "float8_e5m2"
            h = expanded_x.shape[-1]
            rows = _tensor_numel(expanded_x) // h
            k = _resolve_k(scales, k)
            n = _tensor_numel(expanded_row_idx) // k
            # Decode FP8 payloads through the dtype library, independent of the
            # kernel's decode path.
            values = (
                numpy.ascontiguousarray(expanded_x)
                .astype(numpy.float32)
                .reshape(rows, h)
            )
            # Each physical expandedX row owns one E8M0 scale per 32 features
            # (same row as the data, matching moe_init_routing_v3 output).
            scale_bytes = expanded_x_scale.view(numpy.uint8).reshape(rows, -1)
            factors = numpy.exp2(
                scale_bytes.astype(numpy.float32) - numpy.float32(_E8M0_EXPONENT_BIAS)
            )
            factors[scale_bytes == _E8M0_NAN_CODE] = numpy.nan
            column_blocks = numpy.arange(h) // _MXFP8_SCALE_GROUP_SIZE
            routes = (
                expanded_row_idx.reshape(k, n).T
                if drop_pad_mode < _FIRST_ROW_ROUTING_MODE
                else expanded_row_idx.reshape(n, k)
            )
            out = numpy.zeros((n, h), numpy.float32)
            for aux in (x1, x2):
                if aux is not None:
                    out += aux.astype(numpy.float32)
            for row in range(n):
                for branch in range(k):
                    physical = routes[row, branch]
                    if not 0 <= physical < rows:
                        continue
                    # The scale row shares the physical expandedX row with the data.
                    value = values[physical] * factors[physical, column_blocks]
                    if bias is not None:
                        expert = expert_idx[row, branch]
                        if not 0 <= expert < len(bias):
                            continue
                        value = value + bias[expert].astype(numpy.float32)
                    if scales is not None:
                        value = value * numpy.float32(scales[row, branch])
                    out[row] += value
            return [out.astype(ml_dtypes.bfloat16)]

        if zero_expert_range is None:
            zero_expert_range = []
        if copy_expert_range is None:
            copy_expert_range = []
        if constant_expert_range is None:
            constant_expert_range = []

        ori_dtype = expanded_x.dtype
        # Match the kernel's FP32 rounding after bias add, scale multiply, and accumulation.
        out_type = numpy.float32

        bsk = expanded_row_idx.shape[0]
        h = expanded_x.shape[-1]
        if h == 0:
            return [numpy.array([], dtype=out_type)]
        expanded_x = expanded_x.reshape(-1, h)
        K = k
        if scales is not None:
            K = scales.shape[1]
        num_rows = bsk // K

        out = numpy.zeros((num_rows, h), dtype=out_type)
        if x1 is not None:
            out = out + x1
        if x2 is not None:
            out = out + x2

        for i in range(num_rows):
            for kk in range(K):
                if drop_pad_mode == 0 or drop_pad_mode == 1:
                    expanded_row_idx_idx = kk * num_rows + i
                else:
                    expanded_row_idx_idx = i * K + kk
                expanded_row_idx_value = expanded_row_idx[expanded_row_idx_idx]
                if drop_pad_mode == 1 or drop_pad_mode == 3:
                    if expanded_row_idx_value == -1:
                        continue
                else:
                    if expanded_row_idx_value >= expanded_x.shape[0]:
                        continue

                if x is not None and expert_idx is not None:
                    zero_start, zero_end = zero_expert_range
                    copy_start, copy_end = copy_expert_range
                    const_start, const_end = constant_expert_range
                    expert_id = expert_idx[i, kk]
                    if zero_start <= expert_id < zero_end:
                        continue
                    elif copy_start <= expert_id < copy_end:
                        dst_row = x[i, :].astype(out_type)
                    elif (
                        x is not None
                        and v is not None
                        and alpha1 is not None
                        and alpha2 is not None
                        and const_start <= expert_id < const_end
                    ):
                        row_idx = expert_id - const_start
                        dst_row = (
                            alpha1[row_idx, :] * x[i, :]
                            + alpha2[row_idx, :] * v[row_idx, :]
                        ).astype(out_type)
                    else:
                        dst_row = expanded_x[
                            expanded_row_idx[expanded_row_idx_idx], :
                        ].astype(out_type)
                else:
                    dst_row = expanded_x[
                        expanded_row_idx[expanded_row_idx_idx], :
                    ].astype(out_type)
                if bias is not None and expert_idx is not None:
                    expert_id = expert_idx[i, kk]
                    if expert_id < 0 or expert_id >= bias.shape[0]:
                        continue
                    dst_row = dst_row + bias[expert_id, :].astype(out_type)
                if scales is not None:
                    dst_row = dst_row * scales[i, kk].astype(out_type)
                out[i, :] = out[i, :] + dst_row

        return [out.astype(ori_dtype)]

    @staticmethod
    def customize_inputs(
        expanded_x,
        expanded_row_idx,
        x1,
        x2,
        bias,
        scales,
        expert_idx,
        x=None,
        alpha1=None,
        alpha2=None,
        v=None,
        expanded_x_scale=None,
        **kwargs,
    ):
        _ex_dtype = str(expanded_x.dtype).replace("torch.", "")
        if _is_hif4_payload(expanded_x, expanded_x_scale):
            return _hif4_customize_inputs(
                expanded_x,
                expanded_row_idx,
                x1,
                x2,
                bias,
                scales,
                expert_idx,
                x,
                alpha1,
                alpha2,
                v,
                expanded_x_scale,
                **kwargs,
            )
        if _ex_dtype == "float4_e2m1":
            # Reproduce the shared 16 scenarios without external data files.
            profiles = ("resident", "kh_full", "k_batch", "h_partial")
            name = kwargs.get("testcase_name", "")
            mode = kwargs.get("drop_pad_mode", kwargs.get("dropPadMode", 0))
            profile = next(
                (
                    i
                    for i, label in enumerate(profiles)
                    if name.startswith("mx4_" + label + "_")
                ),
                0,
            )
            rng = numpy.random.default_rng(
                _MXFP4_TEST_SEED + profile * _ROUTING_MODE_COUNT + mode
            )
            h = expanded_x.shape[-1]
            rows = _tensor_numel(expanded_x) // h
            k = kwargs.get("k", 1)
            k = _resolve_k(_to_numpy(scales), k)
            n = _tensor_numel(expanded_row_idx) // k
            codes_e2m1 = (
                (
                    numpy.arange(_tensor_numel(expanded_x), dtype=numpy.uint32)
                    % (_E2M1_CODE_MASK + 1)
                )
                .astype(numpy.uint8)
                .reshape(expanded_x.shape)
            )
            _ttk_write_u8view(expanded_x, codes_e2m1)
            scale_bytes = rng.integers(
                _E8M0_EXPONENT_BIAS - _MXFP4_TEST_SCALE_EXPONENT_RADIUS,
                _E8M0_EXPONENT_BIAS + _MXFP4_TEST_SCALE_EXPONENT_RADIUS,
                expanded_x_scale.shape,
                dtype=numpy.uint8,
            )
            scale_bytes.flat[::_MXFP4_TEST_MIN_SCALE_STRIDE] = 0
            scale_bytes.flat[1::_MXFP4_TEST_NEXT_SCALE_STRIDE] = 1
            _ttk_write_u8view(expanded_x_scale, scale_bytes)
            routes = rng.integers(0, rows, (n, k), dtype=numpy.int32)
            if n > 0:
                routes[0, -1] = -1
                routes[-1] = -1
                # Keep a valid route even when the first and last tokens coincide.
                routes[0, 0] = rows - 1
            if n > 2:
                routes[1, 0] = rows
                if k > 1:
                    routes[1, 1] = 0
            _ttk_write_tensor(
                expanded_row_idx,
                (routes.T if mode < _FIRST_ROW_ROUTING_MODE else routes).reshape(-1),
            )
            for tensor in (x1, x2, bias, x, alpha1, alpha2, v):
                if tensor is not None:
                    _ttk_write_tensor(
                        tensor, rng.normal(size=tensor.shape).astype(numpy.float32)
                    )
            if expert_idx is not None and bias is not None:
                _ttk_write_tensor(
                    expert_idx,
                    rng.integers(0, bias.shape[0], expert_idx.shape, dtype=numpy.int32),
                )
                if n > 0 and k > 1:
                    expert_idx[0, 1] = -1
                    if k > 2:
                        expert_idx[0, 2] = bias.shape[0]
            if expert_idx is not None and (x is not None or bias is None):
                ranges = [
                    kwargs.get(name) or _DISABLED_EXPERT_RANGE
                    for name in (
                        "zero_expert_range",
                        "copy_expert_range",
                        "constant_expert_range",
                    )
                ]
                experts = max([bounds[1] for bounds in ranges] + [1])
                _ttk_write_tensor(
                    expert_idx,
                    numpy.arange(n * k, dtype=numpy.int32).reshape(n, k) % experts,
                )
            return (
                expanded_x,
                expanded_row_idx,
                x1,
                x2,
                bias,
                scales,
                expert_idx,
                x,
                alpha1,
                alpha2,
                v,
                expanded_x_scale,
            )

        if _ex_dtype in ("float8_e4m3fn", "float8_e5m2"):
            # Reproduce deterministic MXFP8 scenarios without external files.
            profiles = ("resident", "kh_full", "k_batch", "h_partial")
            name = kwargs.get("testcase_name", "")
            mode = kwargs.get("drop_pad_mode", kwargs.get("dropPadMode", 0))
            profile = next(
                (
                    i
                    for i, label in enumerate(profiles)
                    if name.startswith("mx8_" + label + "_")
                ),
                0,
            )
            rng = numpy.random.default_rng(
                _MXFP8_TEST_SEED + profile * _ROUTING_MODE_COUNT + mode
            )
            is_e5m2 = _ex_dtype == "float8_e5m2"
            h = expanded_x.shape[-1]
            rows = _tensor_numel(expanded_x) // h
            k = kwargs.get("k", 1)
            k = _resolve_k(_to_numpy(scales), k)
            n = _tensor_numel(expanded_row_idx) // k
            codes = rng.integers(0, 256, expanded_x.shape, dtype=numpy.uint8)
            if is_e5m2:
                # Avoid Inf/NaN exponents so accumulation stays finite.
                codes = numpy.where((codes & 0x7C) == 0x7C, 0x3C, codes).astype(
                    numpy.uint8
                )
            else:
                codes = numpy.where((codes & 0x7F) == 0x7F, 0x3F, codes).astype(
                    numpy.uint8
                )
            _ttk_write_u8view(expanded_x, codes)
            scale_bytes = rng.integers(
                _E8M0_EXPONENT_BIAS - _MXFP8_TEST_SCALE_EXPONENT_RADIUS,
                _E8M0_EXPONENT_BIAS + _MXFP8_TEST_SCALE_EXPONENT_RADIUS,
                expanded_x_scale.shape,
                dtype=numpy.uint8,
            )
            scale_bytes.flat[::_MXFP8_TEST_MIN_SCALE_STRIDE] = 0
            scale_bytes.flat[1::_MXFP8_TEST_NEXT_SCALE_STRIDE] = 1
            _ttk_write_u8view(expanded_x_scale, scale_bytes)
            routes = rng.integers(0, rows, (n, k), dtype=numpy.int32)
            if n > 0:
                routes[0, -1] = -1
                routes[-1] = -1
                # Keep a valid route even when the first and last tokens coincide.
                routes[0, 0] = rows - 1
            if n > 2:
                routes[1, 0] = rows
                if k > 1:
                    routes[1, 1] = 0
            _ttk_write_tensor(
                expanded_row_idx,
                (routes.T if mode < _FIRST_ROW_ROUTING_MODE else routes).reshape(-1),
            )
            for tensor in (x1, x2, bias):
                if tensor is not None:
                    _ttk_write_tensor(
                        tensor, rng.normal(size=tensor.shape).astype(numpy.float32)
                    )
            if expert_idx is not None and bias is not None:
                _ttk_write_tensor(
                    expert_idx,
                    rng.integers(0, bias.shape[0], expert_idx.shape, dtype=numpy.int32),
                )
                if n > 0 and k > 1:
                    expert_idx[0, 1] = -1
                    if k > 2:
                        expert_idx[0, 2] = bias.shape[0]
            if scales is not None:
                _ttk_write_tensor(
                    scales, rng.uniform(0.5, 2.0, scales.shape).astype(numpy.float32)
                )
            return (
                expanded_x,
                expanded_row_idx,
                x1,
                x2,
                bias,
                scales,
                expert_idx,
                x,
                alpha1,
                alpha2,
                v,
                expanded_x_scale,
            )

        drop_pad_mode = kwargs.get("drop_pad_mode", 0)
        expand_n = expanded_row_idx.shape[0]
        expanded_row_idx = numpy.random.choice(
            expand_n, expand_n, replace=False
        ).astype(numpy.int32)
        if drop_pad_mode == 1 or drop_pad_mode == 3:
            e = expanded_x.shape[0]
            c = expanded_x.shape[1] if len(expanded_x.shape) > 2 else expand_n
            expanded_row_idx[expanded_row_idx >= e * c] = -1
        if bias is not None:
            e = bias.shape[0]
            expert_idx = (
                numpy.random.randint(0, e, size=int(numpy.prod(expert_idx.shape)))
                .reshape(expert_idx.shape)
                .astype(numpy.int32)
            )
        return (
            expanded_x,
            expanded_row_idx,
            x1,
            x2,
            bias,
            scales,
            expert_idx,
            x,
            alpha1,
            alpha2,
            v,
            expanded_x_scale,
        )


class TorchMoeFinalizeRoutingTestSpec:
    """CPU reference for the Torch schema; preserve the CSV input ranges."""

    third_party = {"torch": _MoeFinalizeRoutingV2TorchImpl}
    tolerance = _TOLERANCE

    @staticmethod
    def golden(
        expanded_x,
        expanded_row_idx,
        x1=None,
        x2=None,
        bias=None,
        scales=None,
        expert_idx=None,
        x=None,
        alpha1=None,
        alpha2=None,
        v=None,
        drop_pad_mode=0,
        zero_expert_range=None,
        copy_expert_range=None,
        constant_expert_range=None,
        k=1,
        expanded_x_scale=None,
        **kwargs,
    ):
        return MoeFinalizeRoutingV2TestSpec.golden(
            *[
                _to_numpy(t)
                for t in (
                    expanded_x,
                    expanded_row_idx,
                    x1,
                    x2,
                    bias,
                    scales,
                    expert_idx,
                    x,
                    alpha1,
                    alpha2,
                    v,
                    expanded_x_scale,
                )
            ],
            drop_pad_mode=drop_pad_mode,
            k=k,
            zero_expert_range=zero_expert_range,
            copy_expert_range=copy_expert_range,
            constant_expert_range=constant_expert_range,
            **kwargs,
        )


class AclnnMoeFinalizeRoutingV2TestSpec:
    third_party = {"torch": _AclnnMoeFinalizeRoutingV2TorchImpl}
    tolerance = _TOLERANCE

    @staticmethod
    def golden(
        expandedX,
        expandedRowIdx,
        x1=None,
        x2=None,
        bias=None,
        scales=None,
        expertIdx=None,
        dropPadMode=0,
        out=None,
        *args,
        **kwargs,
    ):
        return MoeFinalizeRoutingV2TestSpec.golden(
            _to_numpy(expandedX),
            _to_numpy(expandedRowIdx),
            _to_numpy(x1),
            _to_numpy(x2),
            _to_numpy(bias),
            _to_numpy(scales),
            _to_numpy(expertIdx),
            x=_to_numpy(kwargs.get("x")),
            alpha1=_to_numpy(kwargs.get("alpha1")),
            alpha2=_to_numpy(kwargs.get("alpha2")),
            v=_to_numpy(kwargs.get("v")),
            drop_pad_mode=dropPadMode,
            zero_expert_range=kwargs.get("zeroExpertRange"),
            copy_expert_range=kwargs.get("copyExpertRange"),
            constant_expert_range=kwargs.get("constantExpertRange"),
            k=kwargs.get("k", 1),
        )

    @staticmethod
    def customize_inputs(
        expandedX,
        expandedRowIdx,
        x1=None,
        x2=None,
        bias=None,
        scales=None,
        expertIdx=None,
        dropPadMode=0,
        out=None,
        *args,
        **kwargs,
    ):
        templates = (expandedX, expandedRowIdx, x1, x2, bias, scales, expertIdx)
        results = MoeFinalizeRoutingV2TestSpec.customize_inputs(
            *[_to_numpy(t) for t in templates],
            x=None,
            alpha1=None,
            alpha2=None,
            v=None,
            **kwargs,
        )[:7]
        return tuple(
            _restore_type(value, template)
            for value, template in zip(results, templates)
        )


class AclnnMoeFinalizeRoutingV4TestSpec:
    third_party = {"torch": _AclnnMoeFinalizeRoutingV2TorchImpl}


class AclnnMoeFinalizeRoutingV5TestSpec:
    """Bind the V5 header parameters to the shared operator reference."""

    third_party = {"torch": _AclnnMoeFinalizeRoutingV2TorchImpl}

    @staticmethod
    def customize_inputs(
        expanded_x,
        expanded_row_idx,
        x1,
        x2,
        bias,
        scales,
        expert_idx,
        x,
        alpha1,
        alpha2,
        v,
        expanded_x_scale,
        drop_pad_mode,
        zero_expert_range,
        copy_expert_range,
        constant_expert_range,
        k,
        out,
        **kwargs,
    ):
        templates = (
            expanded_x,
            expanded_row_idx,
            x1,
            x2,
            bias,
            scales,
            expert_idx,
            x,
            alpha1,
            alpha2,
            v,
            expanded_x_scale,
        )
        results = MoeFinalizeRoutingV2TestSpec.customize_inputs(
            *[_to_numpy(t) for t in templates],
            drop_pad_mode=drop_pad_mode,
            k=k,
            zero_expert_range=zero_expert_range,
            copy_expert_range=copy_expert_range,
            constant_expert_range=constant_expert_range,
            **kwargs,
        )
        # TTK aclnn 模式在 torch 原生 dtype 下会把返回值 copy_ 进 torch 视图，必须还原为入参类型
        return tuple(
            _restore_type(value, template)
            for value, template in zip(results, templates)
        )

    @staticmethod
    def golden(
        expanded_x,
        expanded_row_idx,
        x1,
        x2,
        bias,
        scales,
        expert_idx,
        x,
        alpha1,
        alpha2,
        v,
        expanded_x_scale,
        drop_pad_mode,
        zero_expert_range,
        copy_expert_range,
        constant_expert_range,
        k,
        out,
        **kwargs,
    ):
        return MoeFinalizeRoutingV2TestSpec.golden(
            expanded_x,
            expanded_row_idx,
            x1,
            x2,
            bias,
            scales,
            expert_idx,
            x,
            alpha1,
            alpha2,
            v,
            expanded_x_scale,
            drop_pad_mode=drop_pad_mode,
            k=k,
            zero_expert_range=zero_expert_range,
            copy_expert_range=copy_expert_range,
            constant_expert_range=constant_expert_range,
            **kwargs,
        )

    tolerance = MoeFinalizeRoutingV2TestSpec.tolerance


# TTK plugin protocol: __golden__ maps op/api names to golden functions whose
# parameters follow the operator definition (inputs first, then attributes).
__golden__ = {
    "kernel": {
        "moe_finalize_routing_v2": "moe_finalize_routing_v2_golden",
    },
    "aclnn": {
        "aclnnMoeFinalizeRoutingV2": "aclnn_moe_finalize_routing_v2_golden",
        "aclnnMoeFinalizeRoutingV4": "aclnn_moe_finalize_routing_v4_golden",
        "aclnnMoeFinalizeRoutingV5": "aclnn_moe_finalize_routing_v5_golden",
    },
}


def _golden_shared(
    expanded_x,
    expanded_row_idx,
    x1,
    x2,
    bias,
    scales,
    expert_idx,
    x,
    alpha1,
    alpha2,
    v,
    expanded_x_scale,
    drop_pad_mode,
    zero_expert_range,
    copy_expert_range,
    constant_expert_range,
    k,
):
    result = MoeFinalizeRoutingV2TestSpec.golden(
        _to_numpy(expanded_x),
        _to_numpy(expanded_row_idx),
        _to_numpy(x1),
        _to_numpy(x2),
        _to_numpy(bias),
        _to_numpy(scales),
        _to_numpy(expert_idx),
        x=_to_numpy(x),
        alpha1=_to_numpy(alpha1),
        alpha2=_to_numpy(alpha2),
        v=_to_numpy(v),
        expanded_x_scale=_to_numpy(expanded_x_scale),
        drop_pad_mode=drop_pad_mode,
        zero_expert_range=zero_expert_range,
        copy_expert_range=copy_expert_range,
        constant_expert_range=constant_expert_range,
        k=k,
    )
    return result[0]


def moe_finalize_routing_v2_golden(
    expanded_x,
    expanded_row_idx,
    x1=None,
    x2=None,
    bias=None,
    scales=None,
    expert_idx=None,
    x=None,
    alpha1=None,
    alpha2=None,
    v=None,
    expanded_x_scale=None,
    **kwargs,
):
    """TTK kernel golden; inputs are numpy arrays, attributes arrive as kwargs."""
    return _golden_shared(
        expanded_x,
        expanded_row_idx,
        x1,
        x2,
        bias,
        scales,
        expert_idx,
        x,
        alpha1,
        alpha2,
        v,
        expanded_x_scale,
        kwargs.get("drop_pad_mode", 0),
        kwargs.get("zero_expert_range"),
        kwargs.get("copy_expert_range"),
        kwargs.get("constant_expert_range"),
        kwargs.get("k", 1),
    )


def _to_torch_result(result, use_torch):
    """Convert the golden result to a torch tensor when the testcase feeds
    torch tensors: TTK's mixed torch/numpy compare path cannot call .numpy()
    on bfloat16, so both sides must be torch or both numpy."""
    if not use_torch or result is None:
        return result
    import torch

    name = getattr(result.dtype, "name", str(result.dtype))
    try:
        contiguous = numpy.ascontiguousarray(result)
        if "bfloat16" in name:
            return torch.from_numpy(contiguous.view(numpy.int16)).view(torch.bfloat16)
        if name == "float8_e4m3fn":
            return torch.from_numpy(contiguous.view(numpy.uint8)).view(
                torch.float8_e4m3fn
            )
        if name == "float8_e5m2":
            return torch.from_numpy(contiguous.view(numpy.uint8)).view(
                torch.float8_e5m2
            )
        return torch.from_numpy(contiguous)
    except (TypeError, ValueError):
        return result


def aclnn_moe_finalize_routing_v2_golden(
    expandedX,
    expandedRowIdx,
    x1Optional=None,
    x2Optional=None,
    biasOptional=None,
    scalesOptional=None,
    expertIdxOptional=None,
    dropPadMode=0,
    out=None,
    **kwargs,
):
    """TTK aclnn golden for aclnnMoeFinalizeRoutingV2; parameters follow the API."""
    result = _golden_shared(
        expandedX,
        expandedRowIdx,
        x1Optional,
        x2Optional,
        biasOptional,
        scalesOptional,
        expertIdxOptional,
        None,
        None,
        None,
        None,
        None,
        dropPadMode,
        None,
        None,
        None,
        1,
    )
    return _to_torch_result(result, kwargs.get("use_torch"))


def aclnn_moe_finalize_routing_v4_golden(
    expandedX,
    expandedRowIdx,
    x1Optional=None,
    x2Optional=None,
    biasOptional=None,
    scalesOptional=None,
    expertIdxOptional=None,
    xOptional=None,
    alpha1Optional=None,
    alpha2Optional=None,
    vOptional=None,
    dropPadMode=0,
    zeroExpertRange=None,
    copyExpertRange=None,
    constantExpertRange=None,
    k=1,
    out=None,
    **kwargs,
):
    """TTK aclnn golden for aclnnMoeFinalizeRoutingV4; parameters follow the API."""
    result = _golden_shared(
        expandedX,
        expandedRowIdx,
        x1Optional,
        x2Optional,
        biasOptional,
        scalesOptional,
        expertIdxOptional,
        xOptional,
        alpha1Optional,
        alpha2Optional,
        vOptional,
        None,
        dropPadMode,
        zeroExpertRange,
        copyExpertRange,
        constantExpertRange,
        k,
    )
    return _to_torch_result(result, kwargs.get("use_torch"))


def aclnn_moe_finalize_routing_v5_golden(
    expandedX,
    expandedRowIdx,
    x1Optional=None,
    x2Optional=None,
    biasOptional=None,
    scalesOptional=None,
    expertIdxOptional=None,
    xOptional=None,
    alpha1Optional=None,
    alpha2Optional=None,
    vOptional=None,
    expandedXScaleOptional=None,
    dropPadMode=0,
    zeroExpertRange=None,
    copyExpertRange=None,
    constantExpertRange=None,
    k=1,
    out=None,
    **kwargs,
):
    """TTK aclnn golden for aclnnMoeFinalizeRoutingV5; parameters follow the API."""
    result = _golden_shared(
        expandedX,
        expandedRowIdx,
        x1Optional,
        x2Optional,
        biasOptional,
        scalesOptional,
        expertIdxOptional,
        xOptional,
        alpha1Optional,
        alpha2Optional,
        vOptional,
        expandedXScaleOptional,
        dropPadMode,
        zeroExpertRange,
        copyExpertRange,
        constantExpertRange,
        k,
    )
    return _to_torch_result(result, kwargs.get("use_torch"))


# TTK kernel input plugin. The builtin TTK input function for this operator
# predates the expanded_x_scale input and returns the wrong arity; the custom
# plugin has the highest priority, and the CSV input_data_ranges already
# produce valid data for every scenario, so a passthrough suffices.
__input__ = {
    "kernel": {
        "moe_finalize_routing_v2": "moe_finalize_routing_v2_input",
    },
    "aclnn": {
        "aclnnMoeFinalizeRoutingV2": "aclnn_moe_finalize_routing_v2_input",
        "aclnnMoeFinalizeRoutingV4": "aclnn_moe_finalize_routing_v4_input",
        "aclnnMoeFinalizeRoutingV5": "aclnn_moe_finalize_routing_v5_input",
    },
}


def moe_finalize_routing_v2_input(*arrays, **kwargs):
    return arrays


def _ttk_write_u8view(tensor, values):
    """Bit-exact uint8-storage write for torch.Tensor or numpy.ndarray inputs."""
    import torch

    if tensor is None:
        return
    data = numpy.ascontiguousarray(values, dtype=numpy.uint8).reshape(tensor.shape)
    if isinstance(tensor, torch.Tensor):
        tensor.view(torch.uint8).copy_(torch.from_numpy(data))
    else:
        tensor.view(numpy.uint8)[...] = data


def _ttk_write_tensor(tensor, values):
    """Overwrite a TTK input tensor (torch or numpy as_strided) in place."""
    import torch

    if tensor is None:
        return
    if isinstance(tensor, torch.Tensor):
        if not isinstance(values, torch.Tensor):
            if tensor.dtype in (
                torch.float8_e4m3fn,
                torch.float8_e5m2,
                getattr(torch, "float8_e8m0fnu", None),
            ):
                # FP8/E8M0 payloads and E8M0 exponent bytes are bit patterns:
                # reinterpret instead of numeric conversion so scale bytes such as
                # 130 (2**3) survive uint8 -> E8M0 writes.
                values = torch.from_numpy(numpy.ascontiguousarray(values)).view(
                    tensor.dtype
                )
            else:
                values = torch.from_numpy(numpy.ascontiguousarray(values)).to(
                    tensor.dtype
                )
        tensor.copy_(values.reshape(tensor.shape))
    else:
        tensor[...] = values.reshape(tensor.shape).astype(tensor.dtype)


def _ttk_row_idx(tensor, rows, drop_pad_mode):
    if tensor is None or rows <= 0:
        return
    numel = int(numpy.prod(tensor.shape))
    values = numpy.random.randint(0, rows, numel)
    values = values.astype(numpy.int32).reshape(tensor.shape)
    if drop_pad_mode in (1, 3) and values.size > 0:
        values.reshape(-1)[0] = -1
    _ttk_write_tensor(tensor, values)


def _ttk_expert_idx(tensor, bias):
    if tensor is None or bias is None:
        return
    bias_rows = bias.shape[0]
    if bias_rows <= 0:
        return
    numel = int(numpy.prod(tensor.shape))
    values = numpy.random.randint(0, bias_rows, numel).astype(numpy.int32)
    _ttk_write_tensor(tensor, values)


def _ttk_physical_rows(expanded_x, drop_pad_mode):
    shape = expanded_x.shape if hasattr(expanded_x, "shape") else expanded_x.size
    if drop_pad_mode in (1, 3):
        return int(shape[0]) * int(shape[1])
    return int(shape[0])


def aclnn_moe_finalize_routing_v2_input(
    expandedX,
    expandedRowIdx,
    x1Optional=None,
    x2Optional=None,
    biasOptional=None,
    scalesOptional=None,
    expertIdxOptional=None,
    dropPadMode=0,
    out=None,
    **kwargs,
):
    """TTK aclnn input plugin for V2: default (-2, 2) ranges yield negative
    expert indexes and out-of-range routes, so regenerate valid ones."""
    rows = _ttk_physical_rows(expandedX, dropPadMode)
    _ttk_row_idx(expandedRowIdx, rows, dropPadMode)
    _ttk_expert_idx(expertIdxOptional, biasOptional)
    return None


def aclnn_moe_finalize_routing_v4_input(
    expandedX,
    expandedRowIdx,
    x1Optional=None,
    x2Optional=None,
    biasOptional=None,
    scalesOptional=None,
    expertIdxOptional=None,
    xOptional=None,
    alpha1Optional=None,
    alpha2Optional=None,
    vOptional=None,
    dropPadMode=0,
    zeroExpertRange=None,
    copyExpertRange=None,
    constantExpertRange=None,
    k=1,
    out=None,
    **kwargs,
):
    """TTK aclnn input plugin for V4: regenerate valid routes and expert indexes."""
    rows = _ttk_physical_rows(expandedX, dropPadMode)
    _ttk_row_idx(expandedRowIdx, rows, dropPadMode)
    _ttk_expert_idx(expertIdxOptional, biasOptional)
    return None


def aclnn_moe_finalize_routing_v5_input(
    expandedX,
    expandedRowIdx,
    x1Optional=None,
    x2Optional=None,
    biasOptional=None,
    scalesOptional=None,
    expertIdxOptional=None,
    xOptional=None,
    alpha1Optional=None,
    alpha2Optional=None,
    vOptional=None,
    expandedXScaleOptional=None,
    dropPadMode=0,
    zeroExpertRange=None,
    copyExpertRange=None,
    constantExpertRange=None,
    k=1,
    out=None,
    **kwargs,
):
    """TTK aclnn input plugin for V5: regenerate valid routes and expert
    indexes. The E8M0 scale stays as generated — golden and kernel read the
    same buffer, so any valid exponent bytes are consistent on both sides."""
    rows = _ttk_physical_rows(expandedX, dropPadMode)
    _ttk_row_idx(expandedRowIdx, rows, dropPadMode)
    _ttk_expert_idx(expertIdxOptional, biasOptional)
    return None
