# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU conversions for TTK tensor formats and packed dtypes."""

import numpy as np
import torch


def first_tensor(value):
    """Read one descriptor or tensor from a TensorList."""
    return value[0] if isinstance(value, (list, tuple)) and value else value


def is_transposed(tensor):
    if tensor is None or tensor.ndim < 2:
        return False
    strides = tensor.stride() if isinstance(tensor, torch.Tensor) else tensor.strides
    return strides[-2] < strides[-1]


def restore_tensor_views(view_strides, **tensors):
    """Rebuild dense permutation views described by plugin attributes."""
    for name, strides in view_strides.items():
        values = tensors[name]
        for index, value in enumerate(values):
            if value.stride() == strides:
                continue
            order = sorted(range(value.ndim), key=strides.__getitem__, reverse=True)
            inverse = tuple(order.index(axis) for axis in range(value.ndim))
            source = value.permute(order).clone(memory_format=torch.contiguous_format)
            values[index] = source.permute(inverse)
            if values[index].stride() != strides:
                raise ValueError(
                    f"{name} stride {strides} does not describe a dense transpose"
                )


def nz_tile_width(dtype):
    if dtype.startswith("float4") or dtype in ("int4", "hifloat4"):
        return 64
    if dtype in ("float16", "bfloat16"):
        return 16
    return 32


def torch_case_format(fmt):
    # The ACL spelling leaves the host-to-device tensor dense. The operator
    # hook casts its source matrix before restoring transposed API views.
    return "FRACTAL_NZ" if fmt == "ACL_FORMAT_FRACTAL_NZ" else fmt


def _nd(value, fmt, ori_shape):
    if value is None:
        return None
    if fmt != "FRACTAL_NZ":
        return value
    shape = tuple(ori_shape)
    # [..., N1, M1, M0, N0] -> [..., M1, M0, N1, N0].
    d = value.ndim
    order = list(range(d - 4)) + [d - 3, d - 2, d - 4, d - 1]
    dense = value.transpose(order).reshape(
        value.shape[:-4]
        + (value.shape[-3] * value.shape[-2], value.shape[-4] * value.shape[-1])
    )
    return dense[tuple(slice(0, n) for n in shape)]


def _cast(value, dtype):
    if dtype == "bfloat16":
        return value.astype(_resolve_bf16_dtype())
    if dtype in ("int8", "uint8"):
        info = np.iinfo(dtype)
        return np.clip(np.rint(value), info.min, info.max).astype(dtype)
    return value.astype(dtype)


def _resolve_bf16_dtype():
    import ml_dtypes

    return ml_dtypes.bfloat16


def _numpy(tensor):
    if tensor is None:
        return None
    if tensor.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2):
        return tensor.detach().float().cpu().numpy()
    return tensor.detach().cpu().numpy()


def _decode(tensor, semantic):
    a = _numpy(tensor)
    if a is None:
        return None
    if semantic in ("hifloat8", "float8_e8m0"):
        import en_dtypes

        return (
            np.ascontiguousarray(a)
            .view(getattr(en_dtypes, semantic))
            .astype(np.float32)
        )
    if semantic in ("int4", "hifloat4") or semantic.startswith("float4"):
        trans = tensor.ndim >= 2 and tensor.stride(-2) == 1 and tensor.stride(-1) > 1
        if trans:
            a = a.swapaxes(-1, -2)
        bits = a.dtype.itemsize * 8
        raw = np.ascontiguousarray(a).view(np.dtype(f"uint{bits}"))
        codes = (
            raw[..., None].astype(np.uint64)
            >> (np.arange(bits // 4, dtype=np.uint64) * 4)
        ) & 15
        codes = codes.astype(np.uint8).reshape(
            a.shape[:-1] + (a.shape[-1] * (bits // 4),)
        )
        if semantic == "int4":
            values = np.where(
                codes >= 8, codes.astype(np.int32) - 16, codes.astype(np.int32)
            )
        elif semantic == "hifloat4":
            values = _HIF4_VALUES[codes]
        else:
            import en_dtypes

            values = codes.view(getattr(en_dtypes, semantic)).astype(np.float32)
        return values.swapaxes(-1, -2) if trans else values
    return a


def _np(t):
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        if "float8" in str(t.dtype) or t.dtype == torch.bfloat16:
            return t.detach().float().cpu().numpy()
        return t.detach().cpu().numpy()
    return np.asarray(t)


def _whole(t):
    if isinstance(t, torch.Tensor):
        size = t.untyped_storage().nbytes() // t.element_size()
        return _np(t.as_strided((size,), (1,), 0))
    a = t
    storage = t
    while getattr(a, "base", None) is not None:
        a = a.base
        if isinstance(a, np.ndarray):
            storage = a
    return np.asarray(storage).reshape(-1)


def _numeric(t, semantic, carrier=""):
    a = _np(t)
    if semantic == "hifloat4_scale":
        if a.dtype.itemsize != 4:
            raise ValueError("HIF4 scale requires 32-bit carrier words")
        return np.ascontiguousarray(a).view(np.float32)
    if carrier:
        bits = np.ascontiguousarray(a).view(np.uint32)
        codes = (
            (bits[..., None].astype(np.uint64) >> (np.arange(8, dtype=np.uint64) * 4))
            & 15
        ).astype(np.uint8)
        codes = codes.reshape(a.shape[:-1] + (a.shape[-1] * 8,))
        if carrier == "int4":
            return np.where(codes >= 8, codes.astype(np.int32) - 16, codes)
        import en_dtypes

        return codes.view(en_dtypes.float4_e2m1).astype(np.float32)
    if semantic == "hifloat4" and a.dtype in (np.uint8, np.int8):
        return decode_hifloat4(a)
    return (
        a.astype(np.float32)
        if semantic not in ("int64", "uint64", "int32", "int8")
        else a
    )


def _weights(weight, semantic, trans, c0, carrier, k, n):
    values = []
    for t in weight:
        if c0:
            # Each TensorList element may have its own K/N and no expert axis.
            tk, tn = t.shape[-2:]
            if carrier:
                tk, tn = (tk * 8, tn) if trans else (tk, tn * 8)
            sr, sc = (tn, tk) if trans else (tk, tn)
            batch = tuple(t.shape[:-2])
            packed_hif4 = semantic == "hifloat4" and _np(t).dtype in (np.uint8, np.int8)
            if packed_hif4:
                tk, tn = (tk * 2, tn) if trans else (tk, tn * 2)
                sr, sc = (tn, tk) if trans else (tk, tn)
            last = c0 // 8 if carrier else c0 // 2 if packed_hif4 else c0
            raw = _whole(t).reshape(
                batch + ((sc + c0 - 1) // c0, (sr + 15) // 16, 16, last)
            )
            decoded = _numeric(raw, semantic, carrier)
            dense = _nd(decoded, "FRACTAL_NZ", batch + (sr, sc))
            values.append(dense.swapaxes(-1, -2) if trans else dense)
        else:
            if semantic == "hifloat4" and _np(t).dtype in (np.int8, np.uint8):
                if isinstance(t, torch.Tensor):
                    values.append(_decode(t, semantic))
                else:
                    raw = _np(t)
                    decoded = decode_hifloat4(raw.swapaxes(-1, -2) if trans else raw)
                    values.append(decoded.swapaxes(-1, -2) if trans else decoded)
            else:
                values.append(_numeric(t, semantic, carrier))
    return values


# HIF4 uses the E1M2 value table, with a separate 32-bit hierarchical scale.
_HIF4_VALUES = np.array(
    [
        0,
        0.25,
        0.5,
        0.75,
        1,
        1.25,
        1.5,
        1.75,
        0,
        -0.25,
        -0.5,
        -0.75,
        -1,
        -1.25,
        -1.5,
        -1.75,
    ],
    np.float32,
)


def decode_hifloat4(value):
    raw = np.ascontiguousarray(value).view(np.uint8)
    codes = np.stack((raw & 15, raw >> 4), axis=-1)
    return _HIF4_VALUES[codes].reshape(raw.shape[:-1] + (raw.shape[-1] * 2,))


def decode_e6m2(code):
    code = np.asarray(code, dtype=np.uint8)
    base = np.ldexp(
        1 + (code & 3).astype(np.float32) / 4, (code >> 2).astype(np.int32) - 48
    )
    return np.where(code == 255, np.float32(np.nan), base).astype(np.float32)


def expand_hifloat4_scale(value, k, axis):
    """Expand one word per 64 K, preserving the FP32/int32 carrier bits."""
    words = np.asarray(value)
    if words.dtype.itemsize != 4 or words.shape[-1] != 1:
        raise ValueError("HIF4 scale requires 32-bit words with a final singleton axis")
    words = np.ascontiguousarray(np.moveaxis(words[..., 0], axis, -1)).view(np.uint32)
    base = decode_e6m2(words & 255)
    positions = np.arange(64, dtype=np.uint32)
    eb = (words[..., None] >> (8 + positions // 8)) & 1
    ec = (words[..., None] >> (16 + positions // 4)) & 1
    dense = np.ldexp(base[..., None], (eb + ec).astype(np.int32))
    dense = dense.reshape(words.shape[:-1] + (words.shape[-1] * 64,))
    if k > dense.shape[-1]:
        raise ValueError("HIF4 scale has insufficient K blocks")
    return np.moveaxis(dense[..., :k], -1, axis)


def hifloat4_scale_words(shape):
    """Finite fixtures even when prepacking promotes payload bytes to E6M2."""
    index = np.arange(np.prod(shape), dtype=np.uint32).reshape(shape)
    lane = index % 255
    upper = (index % 32768) & np.uint32(0xFFFFFF00)
    words = (188 + index % 9) | (lane << 8) | ((upper | lane) << 16)
    return words.astype(np.uint32).view(np.float32)


def reorder_hif4_scale(value, *, inverse=False):
    """A6 4D low/high16 prepack; inverse restores [E,K64,N,1] words.

    Kb=1 is an unpaired direct layout. Larger Kb must be even, as in
    the GMM reference supplied with the HIF4 format specification.
    """
    words = np.ascontiguousarray(value)
    if words.dtype.itemsize != 4 or words.ndim != 4 or words.shape[-1] != 1:
        raise ValueError("HIF4 prepack requires 32-bit [E,K64,N,1] words")
    e, kb, n, _ = words.shape
    bits = words.view(np.uint32)
    if kb < 2:
        return bits.copy().view(words.dtype)
    if kb % 2:
        raise ValueError(
            f"Unsupported HIF4 TTK fixture Q={kb}: 4D prepack requires paired K64 blocks or Q=1; odd Q device layout is not defined by the reference"
        )
    halves = np.stack((bits[..., 0] & 65535, bits[..., 0] >> 16), -1)
    if inverse:
        halves = halves.reshape(e, n, 2, kb).transpose(0, 3, 1, 2)
    else:
        halves = halves.transpose(0, 2, 3, 1).reshape(e, kb, n, 2)
    packed = (halves[..., 0] | (halves[..., 1] << 16)).astype(np.uint32)
    return packed[..., None].view(words.dtype)


def split_hif4_scale(value, k=None):
    """GMM golden's device-layout split, distinct from undoing fixture prepack.

    Follow the supplied gmm_hif4.py halfword transpose before expanding K.
    Kb=1 has no paired layout and is decoded directly.
    """
    words = np.ascontiguousarray(value).view(np.uint32)
    e, kb, n, _ = words.shape
    k = kb * 64 if k is None else k
    if kb < 2:
        return list(expand_hifloat4_scale(words, k, 1))
    if kb % 2 or n % 2:
        raise ValueError(
            f"Unsupported HIF4 TTK fixture Q={kb}, N={n}: device scale split requires paired K64 blocks and even N; odd Q device layout is not defined by the reference"
        )
    halves = np.stack((words[..., 0] & 65535, words[..., 0] >> 16), -1)
    halves = halves.reshape(e, 2 * kb, n).transpose(0, 2, 1)
    restored = (halves[..., 0::2] | (halves[..., 1::2] << 16)).astype(np.uint32)
    return list(expand_hifloat4_scale(restored[..., None], k, 2).swapaxes(1, 2))


def expand_transposed_hif4_weight_scale(value, k, *, source_is_nk=False):
    """Expand scale words for transposed HIF4 weight, without halfword reordering.

    Torch/ACLNN expose logical [E,K64,N,1] views; kernel cases carry the
    physical source [E,N,K64,1]. ASW and CGMCT preserve each 32-bit word
    during their B16 GM-to-L1 copy.
    """
    words = np.asarray(value)
    if words.ndim != 4 or words.dtype.itemsize != 4 or words.shape[-1] != 1:
        raise ValueError("Transposed HIF4 weightScale requires 4D 32-bit words")
    axis = 2 if source_is_nk else 1
    if words.shape[axis] != (k + 63) // 64:
        raise ValueError("HIF4 weightScale K64 dimension does not match logical K")
    dense = expand_hifloat4_scale(words, k, axis)
    return dense.swapaxes(1, 2) if source_is_nk else dense
