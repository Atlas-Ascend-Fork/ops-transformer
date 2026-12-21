# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared TTK support for GMM FinalizeRouting and SwiGLU quantization."""

from ast import literal_eval
import math
from pathlib import Path
from runpy import run_path

import numpy as np
import torch


_CODEC = run_path(str(Path(__file__).with_name("tensor_codec.py")))


_nd, _cast, _numpy, _decode, _weights = (
    _CODEC[name] for name in ("_nd", "_cast", "_numpy", "_decode", "_weights")
)

_first_tensor, _is_transposed, _nz_tile_width, _torch_case_format = (
    _CODEC[name]
    for name in ("first_tensor", "is_transposed", "nz_tile_width", "torch_case_format")
)

_restore_tensor_views = _CODEC["restore_tensor_views"]
_expand_hif4_scale = _CODEC["expand_hifloat4_scale"]
_reorder_hif4_scale = _CODEC["reorder_hif4_scale"]
_hif4_scale_words = _CODEC["hifloat4_scale_words"]


_TORCH_DTYPES = {
    1: "int8",
    5: "float16",
    6: "float32",
    15: "bfloat16",
    290: "hifloat8",
    291: "float8_e5m2",
    292: "float8_e4m3fn",
    293: "float8_e8m0",
    296: "float4_e2m1",
    297: "float4_e1m2",
    42: "hifloat4",
    43: "hifloat4_scale",
    298: "hifloat4",
    299: "hifloat4_scale",
}
_ACL_DTYPES = {
    2: "float16",
    3: "int8",
    34: "hifloat8",
    35: "float8_e5m2",
    36: "float8_e4m3fn",
    40: "float4_e2m1",
    41: "float4_e1m2",
    42: "hifloat4",
    43: "hifloat4_scale",
}
_DTYPE_NAMES = {
    "float8_e8m0fnu": "float8_e8m0",
    "float4_e2m1fn_x2": "float4_e2m1",
    "float4_e1m2fn_x2": "float4_e1m2",
}


def _dtype_name(value, mapping=None):
    if mapping is not None and value in mapping:
        return mapping[value]
    name = str(value).rsplit(".", 1)[-1]
    return _DTYPE_NAMES.get(name, name)


try:
    import ml_dtypes
except ModuleNotFoundError:
    ml_dtypes = None


MXFP_GROUP_SIZE = 64
MXFP_SCALE_PAIR = 2
FLOAT_EPS = 1e-6
MXFP_SCALE_ELEMENT_NUM = 32
N_ALIGN_SIZE = 64
FP8_E4M3_MAX = 448.0
FP8_E5M2_MAX = 57344.0
FP4_E2M1_MAX = 6.0
FP4_E1M2_MAX = 1.75
QUANT_DTYPE_E5M2 = 35
QUANT_DTYPE_E4M3FN = 36
QUANT_DTYPE_E2M1 = 40
QUANT_DTYPE_E1M2 = 41
SCALE_ALG_OCP = 0
SCALE_ALG_DYNAMIC_DTYPE_RANGE = 2
BF16_EXP_MASK = 0x7F80
BF16_EXP_BIAS = 0x7F00
FP8_E4M3_MAX_EXP = 0x0400
FP8_E5M2_MAX_EXP = 0x0780
FP4_E2M1_MAX_EXP = 0x0100
FP4_E1M2_MAX_EXP = 0x0000
MAX_EXP_FOR_FP8 = 0x00FF
NAN_CUSTOMIZATION = 0x7F81
SPECIAL_EXP_THRESHOLD = 0x0040
GELU_TANH_NEG_SQRT_EIGHT_OVER_PI = -1.595769121 * 0.044715
GELU_TANH_APPROX_FACTOR = 1.0 / 0.044715


def _to_bfloat16_float32(x):
    return (
        torch.from_numpy(x.astype(np.float32))
        .to(torch.bfloat16)
        .to(torch.float32)
        .numpy()
    )


def _dynamic_quant_mx(x, y_dtype, dst_type_max=0.0):
    dtype_max = dst_type_max if dst_type_max != 0.0 else _get_dtype_max(y_dtype)
    m, n = x.shape
    scale_block_n = int(np.ceil(n / MXFP_GROUP_SIZE))
    scale_n = scale_block_n * MXFP_SCALE_PAIR
    y = np.zeros_like(x, dtype=np.float32)
    y_scale = np.ones((m, scale_n), dtype=np.float32)
    for row_idx in range(m):
        for scale_idx in range(scale_n):
            col_start = scale_idx * MXFP_SCALE_ELEMENT_NUM
            col_end = col_start + MXFP_SCALE_ELEMENT_NUM
            block = x[row_idx, col_start:col_end]
            max_abs = np.max(np.abs(block)) if block.size > 0 else 0.0
            if max_abs == 0.0:
                y_scale[row_idx, scale_idx] = _e8m0_byte_to_float(0)
                continue
            scale = max_abs / dtype_max
            scale = _ceil_power_of_two(scale)
            y_scale[row_idx, scale_idx] = scale
            y[row_idx, col_start:col_end] = block / scale
    return y, y_scale.reshape(m, scale_block_n, MXFP_SCALE_PAIR)


def _dynamic_quant_mx_ocp(x, y_dtype):
    dtype_max_exp = _get_dtype_max_exp(y_dtype)
    m, n = x.shape
    scale_block_n = int(np.ceil(n / MXFP_GROUP_SIZE))
    scale_n = scale_block_n * MXFP_SCALE_PAIR
    y = np.zeros_like(x, dtype=np.float32)
    y_scale = np.zeros((m, scale_n), dtype=np.float32)
    for row_idx in range(m):
        for scale_idx in range(scale_n):
            col_start = scale_idx * MXFP_SCALE_ELEMENT_NUM
            col_end = min(col_start + MXFP_SCALE_ELEMENT_NUM, n)
            block = x[row_idx, col_start:col_end]
            if block.size == 0:
                continue
            max_exp = int(np.max(_bf16_exp_bits(block)))
            scale_byte, half_scale = _compute_ocp_scale(max_exp, dtype_max_exp)
            y_scale[row_idx, scale_idx] = _e8m0_byte_to_float(scale_byte)
            y[row_idx, col_start:col_end] = _bf16_mul_float32(block, half_scale)
    return y, y_scale.reshape(m, scale_block_n, MXFP_SCALE_PAIR)


def _dynamic_quant_mx_dynamic_dtype_range(x, dst_type_max):
    """scaleAlg=2 for FLOAT4_E2M1."""
    if abs(dst_type_max) <= FLOAT_EPS:
        dst_type_max = 0.0
    if dst_type_max not in (0.0, 6.0, 7.0):
        return _dynamic_quant_mx(x, "float4_e2m1", dst_type_max)

    add_value = 0x001F if dst_type_max == 7.0 else 0x003F
    m, n = x.shape
    scale_block_n = int(np.ceil(n / MXFP_GROUP_SIZE))
    scale_n = scale_block_n * MXFP_SCALE_PAIR
    y = np.zeros_like(x, dtype=np.float32)
    y_scale = np.zeros((m, scale_n), dtype=np.float32)
    for row_idx in range(m):
        for scale_idx in range(scale_n):
            col_start = scale_idx * MXFP_SCALE_ELEMENT_NUM
            col_end = min(col_start + MXFP_SCALE_ELEMENT_NUM, n)
            block = x[row_idx, col_start:col_end]
            if block.size == 0:
                continue
            bf16_bits = np.asarray(block, dtype=np.float32).view(np.uint32) >> 16
            max_value = int(np.max(bf16_bits & 0x7FFF))
            max_exp_only = max_value & BF16_EXP_MASK
            if max_exp_only == BF16_EXP_MASK:
                scale_byte = MAX_EXP_FOR_FP8
                half_scale = _bf16_bits_to_float32(NAN_CUSTOMIZATION)
            else:
                rounded_max_exp = (max_value + add_value) & BF16_EXP_MASK
                rounded_max_exp = max(rounded_max_exp, FP4_E2M1_MAX_EXP)
                shared_exp = (rounded_max_exp - FP4_E2M1_MAX_EXP) & 0xFFFF
                scale_byte = (shared_exp >> 7) & 0xFF
                if shared_exp == 0:
                    half_scale_bits = 0
                elif shared_exp == BF16_EXP_BIAS:
                    half_scale_bits = SPECIAL_EXP_THRESHOLD
                else:
                    half_scale_bits = (BF16_EXP_BIAS - shared_exp) & 0xFFFF
                half_scale = _bf16_bits_to_float32(half_scale_bits)
            y_scale[row_idx, scale_idx] = _e8m0_byte_to_float(scale_byte)
            y[row_idx, col_start:col_end] = _bf16_mul_float32(block, half_scale)
    return y, y_scale.reshape(m, scale_block_n, MXFP_SCALE_PAIR)


def _bf16_exp_bits(x):
    x_f32 = np.asarray(x, dtype=np.float32)
    bf16_bits = x_f32.view(np.uint32) >> 16
    return (bf16_bits & BF16_EXP_MASK).astype(np.uint16)


def _compute_ocp_scale(max_exp, fp8_max_exp):
    max_exp = max(fp8_max_exp, max_exp)
    shared_exp = (max_exp - fp8_max_exp) & 0xFFFF
    if max_exp == BF16_EXP_MASK:
        scale_byte = MAX_EXP_FOR_FP8
        half_scale_bits = NAN_CUSTOMIZATION
    else:
        scale_byte = (shared_exp >> 7) & 0xFF
        if shared_exp == 0:
            half_scale_bits = 0
        elif shared_exp == BF16_EXP_BIAS:
            half_scale_bits = SPECIAL_EXP_THRESHOLD
        else:
            half_scale_bits = (BF16_EXP_BIAS - shared_exp) & 0xFFFF
    return scale_byte, _bf16_bits_to_float32(half_scale_bits)


def _bf16_bits_to_float32(bits):
    return np.array([np.uint32(bits) << 16], dtype=np.uint32).view(np.float32)[0]


def _e8m0_byte_to_float(scale_byte):
    if scale_byte == MAX_EXP_FOR_FP8:
        return np.nan
    return float(np.exp2(np.int32(scale_byte) - 127))


def _bf16_mul_float32(x, value):
    x_torch = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(torch.bfloat16)
    scale_torch = torch.tensor(value, dtype=torch.float32).to(torch.bfloat16)
    return (x_torch * scale_torch).to(torch.float32).numpy()


def _ceil_power_of_two(value):
    if not np.isfinite(value) or value <= 0:
        return 1.0
    return float(np.exp2(np.ceil(np.log2(value))))


def _get_dtype_max(dtype_name):
    dtype_max = {
        "float8_e5m2": FP8_E5M2_MAX,
        "float8_e4m3fn": FP8_E4M3_MAX,
        "float4_e2m1": FP4_E2M1_MAX,
        "float4_e1m2": FP4_E1M2_MAX,
    }
    if dtype_name not in dtype_max:
        raise ValueError(f"unsupported y dtype: {dtype_name}")
    return dtype_max[dtype_name]


def _get_dtype_max_exp(dtype_name):
    dtype_max_exp = {
        "float8_e5m2": FP8_E5M2_MAX_EXP,
        "float8_e4m3fn": FP8_E4M3_MAX_EXP,
        "float4_e2m1": FP4_E2M1_MAX_EXP,
        "float4_e1m2": FP4_E1M2_MAX_EXP,
    }
    if dtype_name not in dtype_max_exp:
        raise ValueError(f"unsupported y dtype: {dtype_name}")
    return dtype_max_exp[dtype_name]


def _cast_mx(x, dtype_name):
    dtype_name = _normalize_dtype_name(dtype_name)
    if dtype_name in ("float4_e2m1", "float4_e1m2"):
        return _cast_fp4(x, dtype_name)
    return _cast_fp8(x, dtype_name)


def _cast_fp4(x, dtype_name):
    positive_values = {
        "float4_e2m1": np.array(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32
        ),
        "float4_e1m2": np.array(
            [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75], dtype=np.float32
        ),
    }[dtype_name]
    x = np.asarray(x, dtype=np.float32)
    absolute = np.nan_to_num(
        np.abs(x), nan=positive_values[-1], posinf=positive_values[-1]
    )
    distances = np.abs(absolute[..., None] - positive_values)
    min_distance = np.min(distances, axis=-1, keepdims=True)
    candidates = distances == min_distance
    even_codes = (np.arange(positive_values.size) & 1) == 0
    even_candidates = candidates & even_codes
    indices = np.argmax(
        np.where(
            np.any(even_candidates, axis=-1, keepdims=True), even_candidates, candidates
        ),
        axis=-1,
    )
    quantized = positive_values[indices]
    quantized = np.copysign(quantized, x).astype(np.float32)
    dtype = _get_ml_dtype(dtype_name)
    return quantized.astype(dtype) if dtype is not None else quantized


def _cast_fp8(x, dtype_name):
    maximum = _get_dtype_max(dtype_name)
    return np.clip(np.asarray(x, np.float32), -maximum, maximum).astype(
        _get_ml_dtype(dtype_name)
    )


def _astype(x, dtype_name):
    dtype_name = _normalize_dtype_name(dtype_name)
    try:
        return x.astype(dtype_name)
    except (TypeError, ValueError):
        dtype = _get_ml_dtype(dtype_name)
        if dtype is not None:
            return x.astype(dtype)
    return x.astype(np.float32)


def _normalize_dtype_name(dtype_name):
    if not isinstance(dtype_name, str):
        return str(dtype_name)
    dtype_name = dtype_name.lower()
    if dtype_name == "float8_e4m3fnuz":
        return "float8_e4m3fn"
    return dtype_name


def _get_ml_dtype(dtype_name):
    try:
        import en_dtypes
    except ModuleNotFoundError:
        en_dtypes = None

    native = getattr(en_dtypes, dtype_name, None)
    if native is not None:
        return native
    if ml_dtypes is None:
        return None
    candidates = [dtype_name]
    if dtype_name == "float8_e8m0":
        candidates.extend(["float8_e8m0fnu", "float8_e8m0"])
    if dtype_name == "float4_e2m1":
        candidates.extend(["float4_e2m1fn", "float4_e2m1"])
    for candidate in candidates:
        dtype = getattr(ml_dtypes, candidate, None)
        if dtype is not None:
            return dtype
    return None


def array(value, dtype=None):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [array(v, dtype) for v in value]
    if hasattr(value, "detach"):
        if "float8_e8m0" in str(value.dtype):
            return value.detach().float().cpu().numpy()
        value = _numpy(value)
    a = np.asarray(value)
    if dtype == "hifloat4_scale":
        if a.dtype.itemsize != 4:
            raise ValueError("HIF4 scale requires 32-bit carrier words")
        return np.ascontiguousarray(a).view(np.float32)
    if dtype == "hifloat4" and a.dtype in (np.int8, np.uint8):
        return _CODEC["decode_hifloat4"](a)
    if dtype in ("float8_e8m0", "hifloat8") and a.dtype in (np.int8, np.uint8):
        try:
            import en_dtypes
        except ModuleNotFoundError:
            if dtype != "float8_e8m0":
                raise
            raw = np.ascontiguousarray(a).view(np.uint8)
            return np.where(raw == 255, np.nan, np.exp2(raw.astype(np.float32) - 127))
        a = np.ascontiguousarray(a).view(getattr(en_dtypes, dtype))
    elif dtype and dtype.startswith("float4") and a.dtype in (np.uint8, np.int8):
        import en_dtypes

        codes = np.stack((a.astype(np.uint8) & 15, a.astype(np.uint8) >> 4), -1)
        a = codes.reshape(a.shape[:-1] + (a.shape[-1] * 2,)).view(
            getattr(en_dtypes, dtype)
        )
    elif dtype == "int4" and a.dtype == np.int32:
        bits = np.ascontiguousarray(a).view(np.uint32)
        codes = (
            bits[..., None].astype(np.uint64) >> (np.arange(8, dtype=np.uint64) * 4)
        ) & 15
        a = np.where(codes >= 8, codes.astype(np.int32) - 16, codes).reshape(
            a.shape[:-1] + (a.shape[-1] * 8,)
        )
    return a


def matrix(weight, fmt, trans, shape, dtype):
    if isinstance(weight, (list, tuple)):
        if len(weight) != 1:
            matrices = []
            source_shape = (shape[2], shape[1]) if trans else shape[1:]
            for tensor in weight:
                decoded = _nd(
                    array(tensor, dtype),
                    "FRACTAL_NZ" if fmt == "FRACTAL_NZ_C0_32" else fmt,
                    source_shape,
                )
                matrices.append(decoded.swapaxes(-1, -2) if trans else decoded)
            return np.stack(matrices)
        weight = weight[0]
    a = array(weight, dtype)
    if fmt in ("FRACTAL_NZ", "FRACTAL_NZ_C0_32"):
        if a.ndim < 5:
            # ACLNN exposes a logical view backed by a padded NZ allocation.
            raw = _numpy(
                weight.as_strided(
                    (weight.untyped_storage().nbytes() // weight.element_size(),),
                    (1,),
                    0,
                )
            )
            e, k, n = shape
            rows, cols = (n, k) if trans else (k, n)
            c0 = (
                64
                if dtype.startswith("float4") or dtype in ("int4", "hifloat4")
                else 32
            )
            a = array(raw, dtype).reshape(
                e, math.ceil(cols / c0), math.ceil(rows / 16), 16, c0
            )
        source = (shape[0], shape[2], shape[1]) if trans else shape
        a = _nd(a, "FRACTAL_NZ" if fmt == "FRACTAL_NZ_C0_32" else fmt, source)
    return a.swapaxes(-1, -2) if trans else a


def mm(x, w, xs, ws, groups, group_type=1, *, hif4_weight=False, hif4_x=False):
    x = np.asarray(x).astype(np.float32)
    w = np.asarray(w).astype(np.float32)
    counts = (
        np.asarray(groups, np.int64) if group_type == 1 else np.diff(np.r_[0, groups])
    )
    result = np.zeros((x.shape[0], w.shape[-1]), np.float32)
    start = 0
    for e, count in enumerate(counts):
        stop = start + int(count)
        if count == 0:
            continue
        if np.asarray(xs).ndim == 3:
            left_scale = (
                _expand_hif4_scale(xs[start:stop], x.shape[1], 1)
                if hif4_x
                else np.repeat(xs[start:stop].reshape(int(count), -1), 32, axis=1)[
                    :, : x.shape[1]
                ]
            )
            if hif4_weight:
                right_scale = (
                    ws[e]
                    if np.asarray(ws).ndim == 3
                    else _expand_hif4_scale(ws[e], w.shape[1], 0)
                )
            else:
                right_scale = ws[e].transpose(0, 2, 1).reshape(-1, w.shape[-1])
                right_scale = np.repeat(right_scale, 32, axis=0)[: w.shape[1]]
            left = x[start:stop] * left_scale
            right = w[e] * right_scale
            result[start:stop] = left @ right
        else:
            result[start:stop] = (
                (x[start:stop] @ w[e]) * np.asarray(xs)[start:stop, None] * ws[e]
            )
        start = stop
    return result


def _is_swiglu_a8w4(meta):
    soc = meta.get("short_soc_version")
    return (
        meta["f_family"] == "swiglu"
        and meta["f_route"] in ("kernel", "aclnn")
        and meta.get("f_format") in ("FRACTAL_NZ", "FRACTAL_NZ_C0_32")
        and tuple(meta["f_types"]) == ("int8", "int4")
        and meta.get("f_sd") in ("uint64", "int64")
        and str(soc).lower().startswith("ascend950")
    )


def _a8w4_dequant_mode(meta):
    dequant_mode = attr(
        meta, "dequant_mode", "dequantMode", meta.get("f_dequant_mode", 0)
    )
    quant_mode = attr(meta, "quant_mode", "quantMode", meta.get("f_quant_mode", 0))
    if (
        dequant_mode not in (0, 1)
        or quant_mode != 0
        or meta["f_trans"]
        or meta["f_out"] != "int8"
        or meta["f_mode"] != 0
    ):
        raise ValueError(
            "A8W4 SwiGLU requires WeightNZ, no transpose, dequantMode in {0,1}, "
            "quantMode=0, swigluMode=0 and INT8 output"
        )
    return dequant_mode


def _a8w4_scale(value):
    """Decode the complete FP32 low word; the upper word is reserved."""
    value = np.asarray(value)
    if value.dtype not in (np.dtype("uint64"), np.dtype("int64")):
        raise ValueError("A8W4 weight scale requires a UINT64 or INT64 bit carrier")
    words = value.astype(np.uint64)
    if np.any(words >> np.uint64(32)):
        raise ValueError("A8W4 weight scale requires zero upper 32 bits")
    decoded = words.astype(np.uint32).view(np.float32)
    if not np.all(np.isfinite(decoded)):
        raise ValueError("A8W4 weight scale must encode finite FP32 values")
    return decoded


def _a8w4_mm(x, w, xs, ws, groups, group_type, dequant_mode):
    """Integer group dots, FP32 weight dequantization, then per-token scale."""
    x, w = np.asarray(x, np.int32), np.asarray(w, np.int32)
    if w.ndim == 2:
        w = w[None]
    if x.ndim != 2 or w.ndim != 3 or x.shape[1] != w.shape[1]:
        raise ValueError("A8W4 expects x=[M,K] and weight=[E,K,N]")
    e, k, n = w.shape
    xs, ws, groups = np.asarray(xs, np.float32), np.asarray(ws), np.asarray(groups)
    if e == 1 and ws.ndim == 1 + dequant_mode:
        ws = ws[None]
    if (
        xs.shape != (x.shape[0],)
        or ws.ndim != 2 + dequant_mode
        or ws.shape[0] != e
        or ws.shape[-1] != n
        or group_type not in (0, 1)
        or groups.shape != (e,)
        or not np.issubdtype(groups.dtype, np.integer)
    ):
        raise ValueError("A8W4 scale and group-list shapes do not match x/weight")
    counts = groups if group_type == 1 else np.diff(np.r_[0, groups])
    if x.shape[0] == 0 or np.any(counts < 0) or np.sum(counts) != x.shape[0]:
        raise ValueError("A8W4 group counts must be nonnegative and sum to M > 0")
    scales = ws[:, None, :] if dequant_mode == 0 else ws
    q = scales.shape[1]
    if q == 0 or k % q:
        raise ValueError("A8W4 K must be divisible by the weight-scale group count")
    result = np.zeros((x.shape[0], n), np.float32)
    start, group_k = 0, k // q
    for expert, count in enumerate(counts):
        stop = start + int(count)
        if count == 0:
            continue
        for group in range(q):
            section = slice(group * group_k, (group + 1) * group_k)
            dot = x[start:stop, section] @ w[expert, section]
            result[start:stop] += dot.astype(np.float32) * scales[expert, group]
        start = stop
    return result * xs[:, None]


def quantize(value, dtype, scale_alg=0, dst_type_max=0):
    value = _to_bfloat16_float32(value)
    if scale_alg == 0:
        y, scales = _dynamic_quant_mx_ocp(value, dtype)
    elif scale_alg == 1:
        y, scales = _dynamic_quant_mx(value, dtype)
    elif scale_alg == 2 and dtype == "float4_e2m1":
        y, scales = _dynamic_quant_mx_dynamic_dtype_range(value, dst_type_max)
    else:
        raise ValueError("Unsupported MX quantization output/scale algorithm")
    return [_cast_mx(y, dtype), _astype(scales, "float8_e8m0")]


def quantize_hifloat4(value):
    """HiFloat4 quantization over groups of 64, with 8/4-element subgroups.

    Reused from the existing GMM A6 TTK golden at ae22294541ab.
    Return scale words as FP32 bit carriers, matching TTK HIFLOAT4_SCALE
    host storage. This is a view, not a numeric conversion of integer codes.
    """
    n = value.shape[-1]
    blocks = (n + 63) // 64
    value = _to_bfloat16_float32(value)
    padded = np.pad(value, ((0, 0), (0, blocks * 64 - n)))
    grouped = padded.reshape(value.shape[0], blocks, 8, 2, 4)
    abs_value = np.abs(grouped)
    max4 = abs_value.max(axis=-1)
    max8 = max4.max(axis=-1)
    # 0x3e12 is the BF16 reciprocal of the maximum HiFloat4 block value.
    scale = _to_bfloat16_float32(max8.max(axis=-1) * np.float32(0.142578125))
    # 53248 is the upper RINT midpoint. Ties select even code 254
    # (49152), not odd code 255. Values above it retain overflow handling.
    valid = np.isfinite(scale) & (scale >= 2.0**-48) & (scale <= 1.625 * 2**15)
    safe = np.where(valid, scale, np.float32(1))
    _, exponent = np.frexp(safe)
    exponent -= 1
    mantissa = np.rint(np.ldexp(safe, 2 - exponent)).astype(np.int32)
    ea = np.where(valid, (exponent + 48) * 4 + mantissa - 4, 255).astype(np.uint32)
    reciprocal = _to_bfloat16_float32(
        1 / np.ldexp(mantissa.astype(np.float32), exponent - 2)
    )
    reciprocal = np.where(valid, reciprocal, np.float32(np.nan))
    eb = _to_bfloat16_float32(max8 * reciprocal[..., None]) >= 4
    ec = (
        _to_bfloat16_float32(max4 * reciprocal[..., None, None])
        * np.where(eb[..., None], 0.5, 1)
        >= 2
    )
    offsets = eb[..., None].astype(np.int32) + ec.astype(np.int32)
    inverse_scale = np.ldexp(reciprocal[..., None, None], -offsets)
    q = _to_bfloat16_float32(grouped * inverse_scale[..., None])
    words = ea | np.sum(
        eb.astype(np.uint32) << np.arange(8, 16, dtype=np.uint32),
        axis=-1,
        dtype=np.uint32,
    )
    words |= np.sum(
        ec.reshape(*ea.shape, 16).astype(np.uint32)
        << np.arange(16, 32, dtype=np.uint32),
        axis=-1,
        dtype=np.uint32,
    )
    q = q.reshape(value.shape[0], blocks * 64)[:, :n]
    dtype = _get_ml_dtype("float4_e1m2")
    # Preserve numerical CPU inspection on hosts without en_dtypes. Native
    # semantic conversion remains the reference's path when it is installed.
    y = (
        q.astype(dtype)
        if dtype is not None
        else np.where(np.isnan(q), np.nan, _cast_fp4(q, "float4_e1m2"))
    )
    return [
        y,
        words.view(np.float32)[..., None],
    ]


def swiglu(value, mode=0, clamp=7, alpha=1.702, bias=1):
    left, right = np.split(value.astype(np.float32), 2, axis=1)
    if mode == 2:
        left = np.minimum(left, clamp)
        right = np.clip(right, -clamp, clamp) + bias
    elif mode != 0:
        raise ValueError("Only standard SwiGLU and the mode-2 interface are covered")
    else:
        alpha = 1
    z = np.exp(-np.abs(alpha * left))
    sigmoid = np.where(alpha * left >= 0, 1 / (1 + z), z / (1 + z))
    return left * sigmoid * right


def routing(
    result, logits, indices, batch_size, dtype, residual=None, residual_weight=1
):
    """Preserve the BF16 multiply and atomic-add rounding boundaries."""
    output = np.zeros((batch_size, result.shape[1]), np.float32)
    if residual is not None:
        output += np.asarray(residual, np.float32) * np.float32(residual_weight)
    if dtype == "bfloat16":
        bf = _to_bfloat16_float32
        output = bf(output)
        weighted = bf(bf(result) * bf(logits)[:, None])
        for index, value in zip(indices, weighted):
            output[index] = bf(output[index] + value)
    else:
        np.add.at(output, indices, result * logits[:, None])
    return _cast(output, dtype)


def routing_order_matches(actual, trace, residual_weight, rtol, atol):
    """Each value must match a legal BF16 atomic accumulation order."""
    import itertools

    bf = _to_bfloat16_float32
    weighted = bf(bf(trace["result"]) * bf(trace["logits"])[:, None])
    residual = (
        None
        if trace["residual"] is None
        else bf(trace["residual"] * np.float32(residual_weight))
    )
    valid = np.zeros(actual.shape, dtype=bool)
    for row in range(actual.shape[0]):
        terms = list(weighted[trace["indices"] == row])
        if residual is not None:
            terms.append(residual[row])
        if len(terms) > 6:
            raise ValueError(
                "Exhaustive BF16 atomic-order reference supports up to six terms per row"
            )
        for permutation in itertools.permutations(terms):
            value = np.zeros(actual.shape[1], np.float32)
            for term in permutation:
                value = bf(value + term)
            valid[row] |= np.isclose(
                actual[row], value, rtol=rtol, atol=atol, equal_nan=True
            )
    return valid


def _copy(target, value):
    if hasattr(target, "copy_"):
        import torch

        target.copy_(torch.as_tensor(value).to(target.dtype))
    else:
        target[...] = value


def tensor_args(args, meta):
    """Hooks receive the real API call, including keyword-only tensors."""
    if meta["f_route"] != "e2e":
        return args
    values = dict(zip(meta["f_pos_names"], args))
    values.update(
        {name: meta.get(name) for name in meta["f_param_names"] if name not in values}
    )
    return tuple(values[name] for name in meta["f_param_names"])


def _hook_customize(*args, **meta):
    """Generate legal expert partitions, MX encodings and routing permutations."""
    args = tensor_args(args, meta)
    route, family = meta["f_route"], meta["f_family"]
    ports = meta["f_ports"]
    a8w4 = _is_swiglu_a8w4(meta)
    if a8w4:
        _a8w4_dequant_mode(meta)
    for key in ("xs", "ws"):
        if key not in ports:
            continue
        seq = args[ports[key]]
        if seq is None:
            continue
        seq = seq if isinstance(seq, (list, tuple)) else [seq]
        for scale_index, value in enumerate(seq):
            if a8w4 and key == "ws":
                count = value.numel() if hasattr(value, "numel") else value.size
                limits = np.finfo(np.float32)
                scale_values = np.array(
                    [
                        0,
                        1 / 257,
                        -1 / 257,
                        2 / 257,
                        -2 / 257,
                        3 / 257,
                        -3 / 257,
                        7 / 257,
                        -7 / 257,
                        17 / 257,
                        -17 / 257,
                        1e-30,
                        -1e-30,
                        limits.tiny,
                        -limits.tiny,
                        limits.tiny / 2,
                        -limits.tiny / 2,
                        limits.smallest_subnormal,
                        -limits.smallest_subnormal,
                    ],
                    dtype=np.float32,
                )
                data = scale_values[
                    (np.arange(count) + scale_index) % scale_values.size
                ]
                data = data.reshape(value.shape)
                _copy(value, data.view(np.uint32).astype(np.uint64))
                continue
            scale_dtype = meta["f_sd"]
            if key == "xs" and meta["f_types"][1] == "hifloat4":
                scale_dtype = (
                    "hifloat4_scale"
                    if meta["f_types"][0] == "hifloat4"
                    else "float8_e8m0"
                )
            if scale_dtype == "hifloat4_scale":
                data = _hif4_scale_words(tuple(value.shape))
                if value.ndim == 4 and not (family == "swiglu" and meta.get("f_trans")):
                    data = _reorder_hif4_scale(data)
                # int32 is a bit carrier, not a numeric conversion of FP32.
                if str(value.dtype).endswith("int32"):
                    data = data.view(np.int32)
                _copy(value, data)
            elif scale_dtype == "float8_e8m0":
                exponents = (
                    (
                        np.arange(
                            value.numel() if hasattr(value, "numel") else value.size
                        )
                        + scale_index
                    )
                    % 3
                    - 1
                ).reshape(tuple(value.shape))
                data = np.exp2(exponents).astype(np.float32)
                if str(value.dtype).endswith(("uint8", "int8")):
                    data = (exponents + 127).astype(np.uint8)
                _copy(value, data)
    if route == "e2e" and meta["f_types"][0] == "hifloat8":
        import en_dtypes

        for key in ("x", "w"):
            values = args[ports[key]]
            for value in values if isinstance(values, (list, tuple)) else [values]:
                count = value.numel() if hasattr(value, "numel") else value.size
                codes = (np.arange(count) % 9 - 4).reshape(tuple(value.shape)).astype(
                    np.float32
                ) * 0.25
                _copy(value, codes.astype(en_dtypes.hifloat8).view(np.uint8))
    counts = np.array(meta["f_counts"], np.int64)
    if meta["f_gltype"] == 0:
        counts = np.cumsum(counts)
    _copy(args[ports["groups"]], counts)
    if family == "routing":
        _copy(
            args[ports["index"]],
            (
                np.arange(sum(meta["f_counts"]), dtype=np.int64)[::-1] % meta["f_bs"]
            ).copy(),
        )
    # E2E/ACLNN share input storage and consume None for in-place hooks.
    # Kernel input generation still requires the complete tensor list.
    return args if route == "kernel" else None


def _with_transposed_storage(tensor, dim0, dim1):
    """Give a dense CSV tensor transposed strides without changing logical values."""
    import torch

    first, second = sorted((dim0 % tensor.ndim, dim1 % tensor.ndim))
    if tensor.stride(first) < tensor.stride(second):
        return tensor
    source = tensor.transpose(dim0, dim1).clone(memory_format=torch.contiguous_format)
    return source.transpose(dim0, dim1)


def _hook_preprocess(*args, **meta):
    routing_graph = (
        meta["f_family"] == "routing"
        and meta.get("f_graph_source")
        and meta["f_trans"]
        and meta["f_format"] == "FRACTAL_NZ_C0_32"
        and meta["f_types"][0] == "float8_e4m3fn"
        and meta["f_types"][1] == "float4_e2m1"
    )
    trans = meta["f_trans"] and (routing_graph or not meta.get("f_graph_source"))
    nd = meta["f_format"] == "ND"
    swiglu_trans = trans and meta["f_family"] == "swiglu"
    if nd and not swiglu_trans:
        return
    import torch
    import torch_npu

    args = tensor_args(args, meta)
    if swiglu_trans and meta["f_sd"] in ("float8_e8m0", "hifloat4_scale"):
        scales = args[meta["f_ports"]["ws"]]
        for i, scale in enumerate(scales):
            scales[i] = _with_transposed_storage(scale, -3, -2)
    if routing_graph:
        # Graph CSVs carry the packed source layout; eager needs API views.
        scale = args[meta["f_ports"]["ws"]]
        scale.data = scale.transpose(-3, -2)
    port = meta["f_ports"]["w"]
    value = args[port]
    listed = isinstance(value, (list, tuple))
    tensors = value if listed else [value]
    results = []
    wd = meta["f_types"][1]
    for tensor in tensors:
        if nd:
            results.append(_with_transposed_storage(tensor, -1, -2))
            continue
        source = (
            tensor.transpose(-1, -2).contiguous()
            if trans and not routing_graph
            else tensor
        )
        if wd == "hifloat4":
            # A byte carrier stores two HIF4 values. Preserve its bits while
            # requesting the logical dtype from the format-cast implementation.
            # For e2e the weight already carries the packed FRACTAL_NZ layout.
            # torch_npu cannot format-cast a HIF4 tensor whose source format is
            # FRACTAL_NZ_C0_32 ("not support convert 51", since the 4-bit HIF4
            # path only maps FRACTAL_NZ/C0_16). Treat the 1-byte carrier as FP8
            # so the cast lands in FRACTAL_NZ (29); the operator still reads it
            # as HIF4 via the weight_dtype=298 hint.
            if meta.get("f_route") == "e2e" and meta["f_format"] != "ND":
                converted = torch_npu.npu_format_cast(
                    source, 29, customize_dtype=torch.float8_e4m3fn, input_dtype=292
                )
            else:
                converted = torch_npu.npu_format_cast(
                    source, 29, customize_dtype=torch.float8_e4m3fn, input_dtype=298
                )
        elif wd.startswith("float4") and meta["f_format"] == "FRACTAL_NZ_C0_32":
            hint = 296 if wd == "float4_e2m1" else 297
            converted = torch_npu.npu_format_cast(
                source, 29, customize_dtype=torch.float8_e4m3fn, input_dtype=hint
            )
        elif wd == "int4":
            decoded = torch.from_numpy(
                np.ascontiguousarray(_decode(tensor.cpu(), "int4"))
            ).to(tensor.device)
            source = decoded.transpose(-1, -2).contiguous() if trans else decoded
            converted = torch_npu.npu_convert_weight_to_int4pack(
                torch_npu.npu_format_cast(source, 29, customize_dtype=torch.int8)
            )
        else:
            converted = torch_npu.npu_format_cast(source, 29)
        results.append(converted.transpose(-1, -2) if trans else converted)
    if listed:
        for i, tensor in enumerate(results):
            value[i] = tensor
        return
    value.data = results[0]
    return


def attr(meta, snake, camel, default):
    value = meta.get(snake, meta.get(camel))
    return default if value is None else value


def _hook_golden(*args, _routing_trace=None, **meta):
    args = tensor_args(args, meta)
    ports, route = meta["f_ports"], meta["f_route"]
    family = meta["f_family"]
    xd, wd = meta["f_types"]
    a8w4 = _is_swiglu_a8w4(meta)
    if a8w4:
        dequant_mode = _a8w4_dequant_mode(meta)
        optional_ports = (5, 6, 7) if route == "kernel" else (3, 4, 6)
        for port in optional_ports:
            value = args[port] if port < len(args) else None
            values = value if isinstance(value, (list, tuple)) else [value]
            if any(v is not None and np.asarray(array(v)).size for v in values):
                raise ValueError(
                    "A8W4 SwiGLU requires empty assist, bias and smooth-scale inputs"
                )
    x = array(args[ports["x"]], xd)
    if isinstance(x, list):
        x = x[0]
    groups = array(args[ports["groups"]])
    ws = array(args[ports["ws"]], meta["f_sd"])
    xsd = (
        ("hifloat4_scale" if xd == "hifloat4" else "float8_e8m0")
        if wd == "hifloat4"
        else meta["f_sd"]
    )
    xs = array(args[ports["xs"]], xsd) if "xs" in ports else None
    if isinstance(ws, list):
        ws = np.stack(ws) if len(ws) > 1 else ws[0]
    if a8w4:
        ws = _a8w4_scale(ws)
    value = args[ports["w"]]
    if route == "e2e":
        if family == "swiglu" and meta["f_trans"] and not meta.get("f_graph_source"):
            value = [_with_transposed_storage(v, -1, -2) for v in value]
        if isinstance(value, (list, tuple)):
            w = (
                np.stack([_decode(v, wd) for v in value])
                if len(value) > 1
                else _decode(value[0], wd)
            )
        else:
            w = _decode(value, wd)
    elif route == "aclnn":
        values = value if isinstance(value, (list, tuple)) else [value]
        if family == "routing" and meta["f_trans"]:
            values = [v.swapaxes(-1, -2) for v in values]
        c0 = meta["f_c0"] if meta["f_format"] != "ND" else 0
        carrier = "int4" if wd == "int4" else ""
        if a8w4 and str(array(values[0]).dtype) == "int4":
            # TTK's NumPy INT4 stores one logical value per host byte.
            # Native Torch INT32 carriers retain the eight-values-per-word path.
            carrier = ""
        decoded = _weights(
            values,
            wd,
            meta["f_trans"],
            c0,
            carrier,
            meta["f_shape"][-2],
            meta["f_shape"][-1],
        )
        w = np.stack(decoded) if len(decoded) > 1 else decoded[0]
    elif a8w4 and len(meta["f_shape"]) == 2:
        w = np.stack(
            [
                _nd(array(tensor, wd), meta["f_format"], meta["f_shape"])
                for tensor in value
            ]
        )
    else:
        w = matrix(value, meta["f_format"], meta["f_trans"], tuple(meta["f_shape"]), wd)
    if meta.get("f_graph_source"):
        w = w.swapaxes(-1, -2)
        ws = ws.swapaxes(-3, -2)
    if (
        meta["f_trans"]
        and wd != "hifloat4"
        and np.asarray(ws).ndim == 4
        and (route == "kernel" or route == "aclnn" and family == "routing")
    ):
        ws = ws.transpose(0, 2, 1, 3)
    if xs is None:
        if a8w4:
            raise ValueError("A8W4 SwiGLU requires a per-token xScale input")
        xs = np.ones(x.shape[0], np.float32)
    if wd == "hifloat4" and np.asarray(ws).ndim == 4:
        if meta["f_trans"]:
            ws = _CODEC["expand_transposed_hif4_weight_scale"](
                ws, x.shape[1], source_is_nk=route == "kernel"
            )
        else:
            ws = np.stack(_CODEC["split_hif4_scale"](ws, x.shape[1]))
    if a8w4:
        result = _a8w4_mm(x, w, xs, ws, groups, meta["f_gltype"], dequant_mode)
    else:
        result = mm(
            x,
            w,
            xs,
            ws,
            groups,
            meta["f_gltype"],
            hif4_weight=wd == "hifloat4",
            hif4_x=xd == "hifloat4",
        )
    if family == "swiglu":
        activated = swiglu(
            result,
            attr(meta, "swiglu_mode", "swigluMode", meta.get("f_mode", 0)),
            clamp=attr(meta, "clamp_limit", "clampLimit", 7.0),
            alpha=attr(meta, "glu_alpha", "gluAlpha", 1.702),
            bias=attr(meta, "glu_bias", "gluBias", 1.0),
        )
        if meta["f_out"] == "hifloat4":
            if attr(meta, "scale_alg", "scaleAlg", 0) != 0:
                raise ValueError("HIF4 output requires scale_alg=0")
            return quantize_hifloat4(activated)
        if meta["f_sd"] not in ("float8_e8m0", "hifloat4_scale"):
            dequant_dtype = _dtype_name(meta.get("dequant_dtype"), _TORCH_DTYPES)
            if dequant_dtype == "float16":
                activated = activated.astype(np.float16).astype(np.float32)
            elif dequant_dtype == "bfloat16":
                activated = _to_bfloat16_float32(activated)
            limits = {
                "int8": 127,
                "float8_e4m3fn": 448,
                "float8_e5m2": 57344,
                "hifloat8": 32768,
            }
            limit = limits[meta["f_out"]]
            maxabs = np.max(np.abs(activated), axis=1)
            scale = maxabs / np.float32(limit)
            safe = np.where(scale == 0, 1, scale)
            y = activated / safe[:, None]
            if a8w4:
                # A nonzero row can have an FP32 output scale rounded to zero.
                underflow = (scale == 0) & (maxabs != 0)
                if np.any(underflow):
                    y[underflow] = (
                        activated[underflow]
                        / maxabs[underflow, None]
                        * np.float32(limit)
                    )
            y = (
                np.clip(np.rint(y), -128, 127).astype(np.int8)
                if meta["f_out"] == "int8"
                else _cast(y, meta["f_out"])
            )
            return [y, scale.astype(np.float32)]
        return quantize(
            activated,
            meta["f_out"],
            attr(meta, "scale_alg", "scaleAlg", meta.get("f_alg", 0)),
            attr(meta, "dst_type_max", "dstTypeMax", meta.get("f_dstmax", 0)),
        )
    if "bias" in ports and args[ports["bias"]] is not None:
        b = array(args[ports["bias"]])
        counts = np.asarray(meta["f_counts"])
        result += np.repeat(b, counts, axis=0)
    logits = array(args[ports["logit"]]).astype(np.float32)
    indices = array(args[ports["index"]]).astype(np.int64)
    residual = (
        array(args[ports["residual"]]).astype(np.float32)
        if "residual" in ports and args[ports["residual"]] is not None
        else None
    )
    if _routing_trace is not None:
        _routing_trace.update(
            result=result, logits=logits, indices=indices, residual=residual
        )
    return [
        routing(
            result,
            logits,
            indices,
            meta["f_bs"],
            meta["f_out"],
            residual,
            meta.get("f_resweight", 1),
        )
    ]


def _hook_pre_compare(*outputs, hif4_output=False):
    """Decode byte carriers using the independent golden's semantic dtype."""
    count = len(outputs) // 2
    values = list(outputs)
    for i, golden_value in enumerate(outputs[count:]):
        actual = outputs[i]
        if (
            hif4_output
            and count == 2
            and i == 0
            and isinstance(actual, np.ndarray)
            and outputs[count + 1].dtype.itemsize == 4
            and outputs[count + 1].ndim == 3
            and outputs[count + 1].shape[-1] == 1
        ):
            if actual.dtype in (np.dtype("int8"), np.dtype("uint8")):
                if actual.size * 2 != golden_value.size:
                    raise ValueError("HIF4 packed output element count mismatch")
                actual = _CODEC["decode_hifloat4"](actual)
            if actual.ndim == 1 and actual.size == golden_value.size:
                actual = actual.reshape(golden_value.shape)
            if actual.shape != golden_value.shape:
                raise ValueError("HIF4 output shape mismatch")
            values[i] = actual
        if (
            hif4_output
            and count == 2
            and i == 1
            and golden_value.dtype.itemsize == 4
            and golden_value.ndim == 3
            and golden_value.shape[-1] == 1
            and isinstance(actual, np.ndarray)
            and actual.dtype.itemsize == 4
        ):
            # HIF4 scale is opaque 32-bit payload; a valid word may look like
            # IEEE NaN. Compare words exactly before generic float comparison.
            got = np.ascontiguousarray(actual).view(np.uint32)
            expected = np.ascontiguousarray(golden_value).view(np.uint32)
            if got.ndim == 1 and got.size == expected.size:
                got = got.reshape(expected.shape)
            if got.shape != expected.shape:
                raise ValueError("HIF4 outputScale shape mismatch")
            values[i] = (got != expected).astype(np.float32)
            values[count + i] = np.zeros(expected.shape, np.float32)
            continue
        if not isinstance(actual, np.ndarray) or actual.dtype not in (
            np.dtype("int8"),
            np.dtype("uint8"),
        ):
            continue
        name = str(golden_value.dtype)
        if name.startswith("float4_"):
            import en_dtypes

            codes = np.ascontiguousarray(actual).view(np.uint8)
            if actual.shape != golden_value.shape:
                codes = np.stack((codes & 15, codes >> 4), axis=-1).reshape(
                    golden_value.shape
                )
            values[i] = codes.view(getattr(en_dtypes, name))
        elif name in ("hifloat8", "float8_e8m0"):
            import en_dtypes

            values[i] = (
                np.ascontiguousarray(actual)
                .view(np.uint8)
                .view(getattr(en_dtypes, name))
            )
    # TTK may return decoded private-dtype outputs as flat host arrays (in
    # particular unpacked FP4). Their elements are already semantic values;
    # restore only the shape, rather than treating them as packed bytes again.
    for i, expected in enumerate(values[count:]):
        actual = values[i]
        if (
            isinstance(actual, np.ndarray)
            and actual.ndim == 1
            and str(expected.dtype)
            in ("float4_e1m2", "float4_e2m1", "hifloat8", "float8_e8m0")
            and actual.dtype == expected.dtype
            and actual.size == expected.size
        ):
            values[i] = actual.reshape(expected.shape)
    return values


def _as_float32_array(value):
    """Convert Torch private dtypes without NumPy's unsupported dtype path."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().float().numpy()
    return np.asarray(value).astype(np.float32)


def _carrier_codes(value):
    """Read the raw bytes of a packed sub-byte tensor."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().contiguous().view(torch.uint8).numpy()
    return np.ascontiguousarray(np.asarray(value)).view(np.uint8)


def _reconcile_packed(value, golden_shape, dtype_name):
    """Decode FP4 bytes using the declared output dtype."""
    import en_dtypes

    if dtype_name not in ("float4_e1m2", "float4_e2m1"):
        raise ValueError("SwiGLU comparison shape mismatch for non-FP4 output")
    codes = _carrier_codes(value)
    size = math.prod(golden_shape)
    if codes.size * 2 != size:
        raise ValueError("SwiGLU comparison cannot reconcile packed carrier shape")
    pairs = np.stack((codes & 15, codes >> 4), axis=-1)
    return (
        pairs.reshape(golden_shape)
        .view(getattr(en_dtypes, dtype_name))
        .astype(np.float32)
    )


def _compare_close_swiglu(*values, compare_context):
    """Return a valid close result for every non-HIF4 SwiGLU output pair."""
    fields = compare_context.csv_fields
    tolerances = literal_eval(fields.get("precision_tolerances") or "((0.001, 0.001),)")
    absolute = literal_eval(fields.get("absolute_precision") or "(0.001,)")
    if isinstance(absolute, (int, float)):
        absolute = (float(absolute),)
    count = len(values) // 2
    if count == 0 or len(values) != 2 * count:
        raise ValueError("SwiGLU comparison requires paired outputs and goldens")
    reference = compare_context.attributes.get("ttk_reference") or {}
    dtype_name = reference.get("out")
    quant_mode = compare_context.attributes.get(
        "quant_mode", compare_context.attributes.get("quantMode")
    )
    metrics = []
    for i in range(count):
        expected = _as_float32_array(values[i + count])
        try:
            actual = _as_float32_array(values[i])
        except (TypeError, RuntimeError):
            actual = _reconcile_packed(values[i], expected.shape, dtype_name)
        if actual.shape != expected.shape:
            actual = _reconcile_packed(values[i], expected.shape, dtype_name)
        rtol, ptol = tolerances[min(i, len(tolerances) - 1)]
        atol = absolute[min(i, len(absolute) - 1)] if absolute else 0.0
        with np.errstate(invalid="ignore", over="ignore"):
            finite = np.isfinite(actual) & np.isfinite(expected)
            within = np.abs(actual - expected) <= atol + rtol * np.abs(expected)
            if i == 1 and (
                quant_mode == 2 or str(values[i + count].dtype) == "float8_e8m0"
            ):
                # Each E8M0 exponent is a distinct scale, including tiny values.
                within = actual == expected
                ptol = 0
            nonfinite_eq = (actual == expected) | (
                np.isnan(actual) & np.isnan(expected)
            )
        bad = int(np.count_nonzero(~np.where(finite, within, nonfinite_eq)))
        metrics.append(
            dict(
                pass_=bad <= ptol * actual.size,
                bad_elements=bad,
                elements=int(actual.size),
            )
        )
    return {
        "pass": bool(all(item["pass_"] for item in metrics)),
        "precision": min(
            100 * (1 - x["bad_elements"] / max(1, x["elements"])) for x in metrics
        ),
        "error_info": "; ".join(
            f"output {i}: {x['bad_elements']}/{x['elements']} mismatches"
            for i, x in enumerate(metrics)
            if not x["pass_"]
        ),
        "metrics": {"outputs": metrics},
    }


def _hook_compare_hif4_swiglu(*values, compare_context):
    """Use numerical FP4 comparison and exact opaque scale words for HIF4."""
    reference = compare_context.attributes.get("ttk_reference") or {}
    output_dtype = reference.get("out") or _dtype_name(
        compare_context.attributes.get("quant_dtype"), _TORCH_DTYPES
    )
    if output_dtype != "hifloat4":
        return _compare_close_swiglu(*values, compare_context=compare_context)
    if len(values) != 4:
        raise ValueError("HIF4 SwiGLU comparison requires two outputs and goldens")
    values = _hook_pre_compare(*values, hif4_output=True)
    tolerances = literal_eval(
        compare_context.csv_fields.get("precision_tolerances") or "((0.001,0.001),)"
    )
    metrics = []
    for i in range(2):
        actual, expected = np.asarray(values[i]), np.asarray(values[i + 2])
        if actual.shape != expected.shape:
            raise ValueError("HIF4 comparison shape mismatch")
        rtol, ptol = tolerances[min(i, len(tolerances) - 1)]
        actual, expected = actual.astype(np.float32), expected.astype(np.float32)
        finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
        if i == 1:
            bad = int(np.count_nonzero(actual != expected))
        else:
            error = np.abs(actual - expected) / np.maximum(
                np.maximum(np.abs(actual), np.abs(expected)), 1e-12
            )
            bad = int(np.count_nonzero(error > rtol))
        metrics.append(
            dict(
                pass_=finite and bad <= (0 if i == 1 else ptol * actual.size),
                bad_elements=bad,
                elements=int(actual.size),
            )
        )
    return {
        "pass": all(item["pass_"] for item in metrics),
        "precision": min(
            100 * (1 - x["bad_elements"] / max(1, x["elements"])) for x in metrics
        ),
        "error_info": "; ".join(
            f"output {i}: {x['bad_elements']}/{x['elements']} mismatches"
            for i, x in enumerate(metrics)
            if not x["pass_"]
        ),
        "metrics": {"outputs": metrics},
    }


def _hook_compare_routing(output, expected, *, compare_context):
    """Validate BF16 atomic orders explicitly; keep the configured tolerances."""
    import ast

    meta = dict(compare_context.attributes)
    fields = compare_context.csv_fields
    rtol, ptol = ast.literal_eval(
        fields.get("precision_tolerances") or "((0.001,0.001),)"
    )[0]
    atol = ast.literal_eval(fields.get("absolute_precision") or "(0.001,)")[0]
    if output.shape != expected.shape:
        return {
            "pass": False,
            "precision": 0,
            "error_info": "routing output shape mismatch",
        }
    actual = array(output).astype(np.float32)
    if meta["f_out"] != "bfloat16":
        valid = np.isclose(
            actual,
            array(expected).astype(np.float32),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
    else:
        tensors = compare_context.input_tensors
        if meta["f_route"] == "e2e":
            meta.update(zip(meta["f_param_names"], tensors))
            args = tuple(meta[name] for name in meta["f_pos_names"])
        else:
            args = tuple(tensors)
        trace = {}
        _hook_golden(*args, _routing_trace=trace, **meta)
        valid = routing_order_matches(
            actual, trace, meta.get("f_resweight", 1), rtol, atol
        )
    bad = int(np.count_nonzero(~valid))
    return {
        "pass": bad <= valid.size * ptol,
        "precision": (1 - bad / max(1, valid.size)) * 100,
        "metrics": {
            "bad_elements": bad,
            "total_elements": int(valid.size),
            "bf16_atomic_orders": meta["f_out"] == "bfloat16",
        },
    }


def _swiglu_compare_field(context, name):
    value = context.csv_fields.get(name, context.attributes.get(name))
    return literal_eval(value) if isinstance(value, str) and value else value


def _is_a8w4_comparison(route, context):
    reference = context.attributes.get("ttk_reference")
    if reference is None:
        prefix = "input" if route == "kernel" else "tensor"
        ports = _PORTS["swiglu", route]
        types = _swiglu_compare_field(context, prefix + "_dtypes")
        if not isinstance(types, (list, tuple)) or len(types) <= ports["ws"]:
            return False
        xd, wd, sd = (
            _dtype_name(_first_tensor(types[ports[key]])) for key in ("x", "w", "ws")
        )
        if (xd, wd) != ("int8", "int4"):
            return False
        formats = _swiglu_compare_field(context, prefix + "_formats")
        if not isinstance(formats, (list, tuple)) or not formats:
            return False
        index = 0 if len(formats) == 1 else ports["w"]
        if index >= len(formats):
            return False
        reference = dict(
            types=(xd, wd),
            sd=sd,
            format=_torch_case_format(_first_tensor(formats[index])),
        )
    if tuple(reference.get("types") or ()) != ("int8", "int4"):
        return False

    from ttk.switches import get_global_storage

    meta = _reference_metadata("swiglu", route, reference)
    meta["short_soc_version"] = get_global_storage().short_soc_version
    return _is_swiglu_a8w4(meta)


def _hook_compare_a8w4(outputs, expected, route, context):
    """Allow one INT8 quantization step and compare the FP32 scale independently."""
    from ttk.core_modules.common.comparison import get_comparison
    from ttk.core_modules.common.comparison.resolve import resolve_tolerance
    from ttk.core_modules.common.testcase.base import TestcaseBase
    from ttk.switches import get_global_storage

    def dtype_field(name, minimum=1):
        value = _swiglu_compare_field(context, name)
        if not isinstance(value, (list, tuple)) or len(value) < minimum:
            raise ValueError(
                f"SwiGLU comparison '{context.testcase_name}': "
                f"{name} requires at least {minimum} dtype entries"
            )
        return value

    declared = dtype_field(
        "input_dtypes" if route == "kernel" else "tensor_dtypes",
        1 if route == "kernel" else 2,
    )
    declared_outputs = (
        dtype_field("output_dtypes") if route == "kernel" else declared[-2:]
    )
    declared_inputs = declared if route == "kernel" else declared[:-2]
    output_dtypes = tuple(
        _dtype_name(_first_tensor(value)) for value in declared_outputs
    )
    input_dtypes = tuple(
        _dtype_name(_first_tensor(value))
        for value in declared_inputs
        if value is not None and (not isinstance(value, (list, tuple)) or value)
    )
    switches = get_global_storage()
    tolerance = {"int8": {"standard": "quant", "ptol": 0}}
    legacy = TestcaseBase()
    legacy.testcase_name = context.testcase_name
    for name in ("precision_tolerances", "absolute_precision"):
        value = context.csv_fields.get(name, context.attributes.get(name))
        if value is not None and value != "":
            setattr(
                legacy,
                name,
                legacy.get_header_func(name)(value)
                if isinstance(value, str)
                else value,
            )
    # Each SwiGLU output is one tensor; CSV may broadcast one tolerance to both.
    output_dist = (0,) * len(output_dtypes)
    legacy._normalize_range_field_by_dist("precision_tolerances", output_dist)
    legacy._normalize_scalar_field_by_dist("absolute_precision", output_dist)
    if not legacy.is_valid:
        raise ValueError("SwiGLU comparison has invalid per-output tolerances")
    standards = resolve_tolerance(
        tolerance,
        legacy.precision_tolerances,
        legacy.absolute_precision,
        output_dtypes,
        switches.compare_method,
        input_dtypes=input_dtypes,
    )
    if not len(outputs) == len(expected) == len(output_dtypes) == len(standards):
        raise ValueError("SwiGLU comparison requires matching output and dtype counts")
    results = []
    for index, (actual, golden, dtype, standard) in enumerate(
        zip(outputs, expected, output_dtypes, standards)
    ):
        if golden is None:
            results.append({"pass": True, "precision": "SUPPRESSED"})
            continue
        comparator = get_comparison(standard.token)(
            actual, golden, index, dtype, standard.params
        )
        precision, log, passed, metrics = comparator.compare()
        results.append(
            {
                "pass": passed,
                "precision": precision,
                "error_info": log if not passed else "",
                "metrics": metrics,
            }
        )
    return results


_NAMES = {
    ("routing", "aclnn"): (
        "x1",
        "x2",
        "scale",
        "bias",
        "offsetOptional",
        "antiquantScaleOptional",
        "antiquantOffsetOptional",
        "pertokenScaleOptional",
        "groupList",
        "sharedInput",
        "logit",
        "rowIndex",
        "out",
    ),
    ("routing", "e2e"): (
        "x",
        "w",
        "group_list",
        "scale",
        "bias",
        "offset",
        "pertoken_scale",
        "shared_input",
        "logit",
        "row_index",
    ),
    ("swiglu", "aclnn"): (
        "x",
        "weight",
        "weightScale",
        "weightAssistMatrix",
        "bias",
        "xScale",
        "smoothScale",
        "groupList",
        "output",
        "outputScale",
    ),
    ("swiglu", "e2e"): (
        "x",
        "weight",
        "weight_scale",
        "x_scale",
        "group_list",
        "smooth_scale",
        "weight_assist_matrix",
        "bias",
    ),
}
_PORTS = {
    ("routing", "kernel"): dict(
        x=0, w=1, ws=2, bias=3, xs=4, groups=5, residual=6, logit=7, index=8
    ),
    ("routing", "aclnn"): dict(
        x=0, w=1, ws=2, bias=3, xs=7, groups=8, residual=9, logit=10, index=11
    ),
    ("routing", "e2e"): dict(
        x=0, w=1, groups=2, ws=3, bias=4, xs=6, residual=7, logit=8, index=9
    ),
    ("swiglu", "kernel"): dict(x=0, xs=1, groups=2, w=3, ws=4, bias=6),
    ("swiglu", "aclnn"): dict(x=0, w=1, ws=2, bias=4, xs=5, groups=7),
    ("swiglu", "e2e"): dict(x=0, w=1, ws=2, xs=3, groups=4, bias=7),
}


def _case_reference(family, route, args, meta):
    ports = _PORTS[family, route]
    names = _NAMES[family, "e2e"]
    pos_names = names[: 3 if family == "routing" else 5]
    tensors = tensor_args(
        args, dict(meta, f_route=route, f_pos_names=pos_names, f_param_names=names)
    )
    x = _first_tensor(tensors[ports["x"]])
    weight = _first_tensor(tensors[ports["w"]])
    types = meta["input_dtypes" if route == "kernel" else "tensor_dtypes"]
    formats = meta["input_formats" if route == "kernel" else "tensor_formats"]
    fmt = _torch_case_format(_first_tensor(formats[ports["w"]]))
    xd, wd, sd = (
        _dtype_name(_first_tensor(types[ports[key]])) for key in ("x", "w", "ws")
    )
    mode = attr(meta, "swiglu_mode", "swigluMode", 0)
    gltype = attr(meta, "group_list_type", "groupListType", 0)
    bs, resweight = 0, 1
    if route == "kernel":
        trans = attr(meta, "transpose_weight", "transpose_w", False)
        shape = meta["input_ori_shapes"][ports["w"]]
        if isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        shape = (*shape[:-2], shape[-1], shape[-2]) if trans else tuple(shape)
        out = _dtype_name(_first_tensor(meta["output_dtypes"][0]))
    elif route == "aclnn":
        if family == "routing":
            # The ACLNN routing API takes source matrices and explicit transpose flags.
            resweight, trans, gltype = args[13], args[16], args[17]
            output = args[-1]
            bs = output.shape[-2]
            shape = (
                (*weight.shape[:-2], weight.shape[-1], weight.shape[-2])
                if trans
                else tuple(weight.shape)
            )
            out = _dtype_name(_first_tensor(types[-1]))
        else:
            gltype = args[11]
            trans = _is_transposed(weight)
            shape = tuple(weight.shape)
            out = _dtype_name(_first_tensor(types[8]))
            if len(args) == 22:
                mode = args[13]
    else:
        trans = _is_transposed(weight)
        shape = (*weight.shape[:-2], x.shape[-1], weight.shape[-1])
        x_hint, w_hint = (
            "x_dtype",
            "w_dtype" if family == "routing" else "weight_dtype",
        )
        sd_hint = "scale_dtype" if family == "routing" else "weight_scale_dtype"
        xd = _dtype_name(meta.get(x_hint) or xd, _TORCH_DTYPES)
        wd = _dtype_name(meta.get(w_hint) or wd, _TORCH_DTYPES)
        sd = _dtype_name(meta.get(sd_hint) or sd, _TORCH_DTYPES)
        if family == "swiglu":
            out = _dtype_name(
                meta["quant_dtype"], _ACL_DTYPES if mode == 2 else _TORCH_DTYPES
            )
        else:
            out = _dtype_name(meta["dtype"], _TORCH_DTYPES)
        if fmt == "FRACTAL_NZ" and xd == "float8_e4m3fn" and wd.startswith("float4"):
            fmt = "FRACTAL_NZ_C0_32"
    if wd == "hifloat4" and route == "e2e":
        weight_scale = _first_tensor(tensors[ports["ws"]])
        shape = (
            weight.shape[0],
            x.shape[-1] * (2 if xd == "hifloat4" else 1),
            weight_scale.shape[-2],
        )
    if family == "routing" and route != "aclnn":
        bs = meta["output_bs"]
        resweight = meta.get("shared_input_weight", 1)
    group_values = meta["ttk_group_list"]
    counts = np.diff(group_values, prepend=0) if gltype == 0 else tuple(group_values)
    data = dict(
        counts=counts,
        types=(xd, wd),
        sd=sd,
        out=out,
        trans=trans,
        format=fmt,
        c0=_nz_tile_width(wd),
        shape=shape,
        gltype=gltype,
        mode=mode,
        bs=bs,
        resweight=resweight,
    )
    if _is_swiglu_a8w4(
        {
            **_reference_metadata(family, route, data),
            "short_soc_version": meta.get("short_soc_version"),
        }
    ):
        data.update(
            dequant_mode=args[8]
            if route == "aclnn"
            else attr(meta, "dequant_mode", "dequantMode", 0),
            quant_mode=args[10]
            if route == "aclnn"
            else attr(meta, "quant_mode", "quantMode", 0),
        )
    return data


def _reference_metadata(family, route, data):
    names = _NAMES[family, "e2e"]
    return {
        **{f"f_{key}": value for key, value in data.items()},
        "f_family": family,
        "f_route": route,
        "f_ports": _PORTS[family, route],
        "f_param_names": names,
        "f_pos_names": names[: 3 if family == "routing" else 5],
    }


def _routing_case_reference(route, context):
    fields = context.csv_fields
    data = dict(context.attributes)
    for key in (
        "input_dtypes",
        "output_dtypes",
        "input_formats",
        "input_ori_shapes",
        "tensor_dtypes",
        "tensor_formats",
    ):
        if fields.get(key):
            data[key] = literal_eval(fields[key])
    args = tuple(context.input_tensors)
    if route == "aclnn":
        # CompareContext provides tensor slots only; assemble the routing API suffix.
        args = (
            *args[:12],
            data["dtype"],
            data["sharedInputWeight"],
            data["sharedInputOffset"],
            data["transposeX1"],
            data["transposeX2"],
            data["groupListType"],
            data.get("tuningConfigOptional"),
            args[-1],
        )
    elif route == "e2e":
        data.update(zip(_NAMES["routing", route], args))
    return _case_reference("routing", route, args, data)


def make_spec(family, route):
    def reference(args, attrs, legacy, *, restore_views=False):
        if restore_views and attrs.get("ttk_view_strides"):
            names = _NAMES[family, route]
            pos_count = 3 if family == "routing" else 5
            tensors = {**attrs, **dict(zip(names[:pos_count], args))}
            strides = tensors.pop("ttk_view_strides")
            _restore_tensor_views(strides, **tensors)
        data = _case_reference(family, route, args, attrs) if legacy is None else legacy
        return _reference_metadata(family, route, data)

    def customize(*args, ttk_reference=None, **kwargs):
        meta = reference(args, kwargs, ttk_reference)
        return _hook_customize(*args, **kwargs, **meta)

    def golden(*args, ttk_reference=None, **kwargs):
        meta = reference(args, kwargs, ttk_reference, restore_views=True)
        if route == "aclnn" and family == "swiglu" and meta["f_mode"] == 2:
            names = (
                "swigluMode",
                "clampLimit",
                "gluAlpha",
                "gluBias",
                "roundMode",
                "scaleAlg",
                "dstTypeMax",
            )
            values = args[13:20]
            if len(values) != len(names):
                raise ValueError(
                    "SwiGLU V3 golden requires all seven SwiGLU and quantization attributes"
                )
            kwargs.update(zip(names, values))
        return _hook_golden(*args, **kwargs, **meta)

    def preprocess(*args, ttk_reference=None, **kwargs):
        meta = reference(args, kwargs, ttk_reference, restore_views=True)
        return _hook_preprocess(*args, **kwargs, **meta)

    def compare(output, expected, *, compare_context):
        from dataclasses import replace

        meta = _reference_metadata(
            family,
            route,
            compare_context.attributes.get("ttk_reference")
            or _routing_case_reference(route, compare_context),
        )
        comparison = replace(
            compare_context, attributes={**compare_context.attributes, **meta}
        )
        return _hook_compare_routing(output, expected, compare_context=comparison)

    def compare_swiglu(*values, compare_context):
        if not _is_a8w4_comparison(route, compare_context):
            return _hook_compare_hif4_swiglu(*values, compare_context=compare_context)
        return _hook_compare_a8w4(values[:2], values[2:], route, compare_context)

    members = dict(
        golden=staticmethod(golden),
        customize_inputs=staticmethod(customize),
        pre_compare=staticmethod(_hook_pre_compare),
    )
    if route == "e2e":
        members["npu_preprocess"] = staticmethod(preprocess)
    if family == "routing":
        members["compare"] = staticmethod(compare)
    elif family == "swiglu" and route in ("kernel", "aclnn"):
        members["compare"] = staticmethod(compare_swiglu)
    elif family == "swiglu":
        members["compare"] = staticmethod(_hook_compare_hif4_swiglu)
    return type("FusedSpec", (), members)
