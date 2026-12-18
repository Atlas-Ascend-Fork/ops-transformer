# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Quantized output views shared by the three TTK legs."""

from functools import lru_cache

import numpy as np
import torch

import mla_prolog_v4_ttk_ops as adapter


class HiF8Output:
    """Expose packed bytes as HiF8 when TTK collects host results after graph replay."""

    def __init__(self, codes):
        self.codes = codes

    def __array__(self, dtype=None, copy=None):
        from ttk.utilities.dtypes import resolve_numpy_dtype

        raw = self.codes.detach().cpu().contiguous().numpy()
        if raw.dtype != np.uint8:
            raise TypeError("expected uint8 HiF8 storage")
        values = raw.view(resolve_numpy_dtype("hifloat8"))
        if copy is False and dtype is not None and values.dtype != dtype:
            raise ValueError("dtype conversion requires a copy")
        return values.astype(
            values.dtype if dtype is None else dtype, copy=copy is True
        )


@lru_cache(maxsize=1)
def hif8_table():
    codes = torch.arange(256, dtype=torch.int64, device="cpu")
    return adapter._transport().reference()._decode_hif8_values(codes)


def encode_hif8(values):
    # Find the nearest finite positive code. An exact midpoint rounds away from zero.
    codes = torch.arange(128, device="cpu")
    codes = codes[codes != 111]
    levels, order = hif8_table()[codes].sort()
    levels, codes = levels.to(values.device), codes[order].to(values.device)
    magnitude = values.abs().nan_to_num(nan=0.0, posinf=32768.0).clamp(max=32768.0)
    upper = torch.searchsorted(levels, magnitude.contiguous()).clamp_max(len(codes) - 1)
    lower = (upper - 1).clamp_min(0)
    selected = torch.where(
        magnitude - levels[lower] >= levels[upper] - magnitude,
        codes[upper],
        codes[lower],
    )
    signed = selected | (torch.signbit(values).long() << 7)
    return torch.where(selected == 0, 0, signed).to(torch.uint8)


def cache_offsets(index, width, block_size, page_stride, offset, nz):
    """Physical element offsets within the original view, including its page gaps."""
    slot = index.clamp_min(0)
    row = slot.remainder(block_size)[:, None]
    # ACLGraph can reuse a column temporary for an in-place add with a [1, width] result.
    col = torch.arange(width, device=index.device).view(1, width)
    if nz:
        # All positions are bytes. NZ lanes contain 32 bytes, including for BF16.
        within_page = (col // 32 * block_size + row) * 32 + col % 32
    else:
        within_page = row * width + col
    return offset + (slot // block_size * page_stride)[:, None] + within_page


def mask_rows(value, index):
    # An integer zero preserves the uint8 storage of HiF8 codes.
    return torch.where(index[:, None] >= 0, value, 0)


def comparison_outputs(mode, q, descale, qr, ckv, kr, groups):
    """Use the same six comparison slots for the DUT, Golden and XPU."""
    if mode == 3:
        q, ckv, kr = HiF8Output(q), HiF8Output(ckv), HiF8Output(kr)
    return q, descale, qr, ckv, kr, groups


def empty_cache_views(tokens, mode, dr, device):
    dtype = torch.uint8 if mode == 3 else torch.float32
    ckv = torch.empty((tokens, 512), dtype=dtype, device=device)
    kr = ckv.new_empty((tokens, dr), dtype=torch.bfloat16 if mode == 1 else dtype)
    groups = ckv.new_empty((tokens, 4) if mode == 1 else (0,), dtype=torch.float32)
    return ckv, kr, groups


def numeric_cache(rows, index, mode, dr, quant_scale_kv):
    """Keep HiF8 codes for requant and decode FP8 rows for L2."""
    if mode in (2, 3) and rows.device.type == "cpu":
        adapter.validate_cache_scale(quant_scale_kv, mode)
    if mode == 1:
        scales = rows[:, 512 + 2 * dr :].contiguous().view(torch.float32)
        compressed = rows[:, :512].contiguous().view(torch.float8_e4m3fn).float()
        compressed = (compressed.unflatten(-1, (4, 128)) * scales[..., None]).flatten(1)
        # KR is stored directly as BF16. TTK selects the L2 preset by DUT dtype.
        kr = rows[:, 512 : 512 + 2 * dr].contiguous().view(torch.bfloat16)
    else:
        scales = rows.new_empty((0,), dtype=torch.float32)
        if mode == 3:
            compressed, kr = mask_rows(rows, index).split((512, dr), dim=-1)
            return compressed, kr, scales
        kv = rows.view(torch.float8_e4m3fn).float()
        # The stored value represents KV * quant_scale_kv. At zero scale the
        # reference is zero, so retain the decoded value to expose a bad write.
        divisor = torch.where(
            quant_scale_kv == 0, torch.ones_like(quant_scale_kv), quant_scale_kv
        )
        kv = kv / divisor
        compressed, kr = kv[:, :512], kv[:, 512:]
    if mode == 1:
        scales = mask_rows(scales, index)
    return mask_rows(compressed, index), mask_rows(kr, index), scales


# At most 2**20 int64 offsets (8 MiB) per gather, independent of T.
_POSITION_LIMIT = 1 << 20


def _read_cache(before, after, cache, index, layout, mode, dr, scale, offset):
    size = cache.element_size()
    width = cache.shape[-1] * size
    stride = cache.stride(0) * size
    raw = after.view(torch.uint8)
    if mode:
        ckv, kr, groups = empty_cache_views(len(index), mode, dr, raw.device)
    else:
        # Only BF16 eager checks untouched bytes before returning the full cache.
        changed = torch.cat(
            (before.view(torch.uint8) != raw, raw.new_zeros(1, dtype=torch.bool))
        )
    chunk = max(1, _POSITION_LIMIT // width)
    for start in range(0, len(index), chunk):
        section = slice(start, start + chunk)
        slots = index[section]
        pos = cache_offsets(
            slots, width, cache.shape[1], stride, offset * size, layout == 1
        )
        if mode:
            latent, rotary, factors = numeric_cache(raw[pos], slots, mode, dr, scale)
            ckv[section], kr[section] = latent, rotary
            if mode == 1:
                groups[section] = factors
        else:
            # Skipped rows map to a sentinel outside the real backing storage.
            allowed = torch.where(slots[:, None] >= 0, pos, raw.numel())
            changed.index_fill_(0, allowed.flatten(), False)
    return (ckv, kr, groups) if mode else ((~changed.any()).reshape(1),)


def _project(
    result,
    before,
    after,
    cache,
    cache_index,
    mode,
    layout,
    offset,
    tokens,
    heads,
    rank,
    dr,
    return_qr,
    scale,
):
    q, descale, qr = result
    expected = (torch.bfloat16, torch.bfloat16, torch.float8_e4m3fn, torch.uint8)[mode]
    if (
        q.dtype != expected
        or descale.dtype != torch.float32
        or qr.dtype != torch.bfloat16
    ):
        raise ValueError("unexpected public Q, descale_q or QR dtype")
    scale_shape = (
        (tokens, heads, 1) if mode == 2 else (1,) if mode == 3 and tokens else (0,)
    )
    qr_shape = (tokens, rank) if return_qr else (0,)
    if (
        q.shape != (tokens, heads, 512 + dr)
        or descale.shape != scale_shape
        or qr.shape != qr_shape
    ):
        raise ValueError("unexpected public Q, descale_q or QR shape")
    views = _read_cache(
        before, after, cache, cache_index, layout, mode, dr, scale, offset
    )
    if mode == 0:
        # Eager only. Keep the existing four slots and check physical padding too.
        if not views[0].item():
            raise ValueError("BF16 Cache changed outside the requested slots")
        return q, descale, qr, cache
    if mode == 2:
        q = q.float().mul_(descale)
    return comparison_outputs(mode, q, descale, qr, *views)


def eager_outputs(result, args, kwargs, original):
    """Read the last public call without recomputing it or using either reference."""
    cache = args[7]
    mode = args[9] if len(args) == 10 else kwargs["qkv_quant_mode"]
    layout = adapter._mode_int("cache_mode", kwargs.get("cache_mode", 0))
    nbytes = original.untyped_storage().nbytes()
    offset = original.storage_offset()
    if (
        cache.data_ptr() == original.data_ptr()
        or cache.dtype != original.dtype
        or cache.untyped_storage().nbytes() != nbytes
        or cache.storage_offset() != offset
        or cache.shape != original.shape
        or cache.stride() != original.stride()
    ):
        raise ValueError(
            "TTK must preserve the complete original Cache and clone inplace_input_indexes=(7,)"
        )
    count = nbytes // cache.element_size()
    before = original.as_strided((count,), (1,), 0)
    after = cache.as_strided((count,), (1,), 0)
    return _project(
        result,
        before,
        after,
        cache,
        args[8],
        mode,
        layout,
        offset,
        len(args[0]),
        len(args[4]),
        args[5].numel(),
        0 if args[4].shape[1] == 256 else 64,
        kwargs.get("return_qr", False),
        kwargs.get("quant_scale_kv"),
    )


def run_views(
    op,
    x,
    wqa,
    wqb,
    wkva,
    wkb,
    norm_weight_qa,
    norm_weight_kva,
    kv_cache,
    cache_index,
    qkv_quant_mode,
    *,
    cache_mode,
    storage_size,
    offset,
    cache_storage=None,
    **options,
):
    # Clone the whole backing store so every graph replay starts with
    # the same bytes. Preserve page stride, prefix, gaps and suffix for the DUT.
    if qkv_quant_mode not in (1, 2, 3):
        raise ValueError("quantized numerical views require mode 1, 2 or 3")
    cache_dtype = torch.uint8 if qkv_quant_mode == 3 else torch.float8_e4m3fn
    if kv_cache.dtype != cache_dtype:
        raise ValueError("unexpected public quantized cache dtype")
    if cache_storage is None:
        # TTK fixes the layout before capture. A direct replacement can have
        # different padding even if the shape and page stride are unchanged.
        if not torch.compiler.is_compiling():
            storage_size = kv_cache.untyped_storage().nbytes()
            offset = kv_cache.storage_offset()
        cache_storage = kv_cache.as_strided(
            (storage_size // kv_cache.element_size(),), (1,), 0
        )
    before = cache_storage.view(torch.uint8)
    after = before.clone()
    cache = after.view(cache_dtype).as_strided(
        kv_cache.shape, kv_cache.stride(), offset
    )
    q, descale, qr = op(
        x,
        wqa,
        wqb,
        wkva,
        wkb,
        norm_weight_qa,
        norm_weight_kva,
        cache,
        cache_index,
        qkv_quant_mode,
        cache_mode=cache_mode,
        **options,
    )
    return _project(
        (q, descale, qr),
        before,
        after,
        cache,
        cache_index,
        qkv_quant_mode,
        cache_mode,
        offset,
        x.shape[0],
        wkb.shape[0],
        norm_weight_qa.numel(),
        0 if wkb.shape[1] == 256 else 64,
        options.get("return_qr", False),
        options.get("quant_scale_kv"),
    )
