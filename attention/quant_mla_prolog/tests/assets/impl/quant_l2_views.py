# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""TTK numerical output slots for the public quantized MLA operator."""

from functools import lru_cache

import numpy as np
import torch

import quant_mla_ttk_ops as adapter


class HiF8Output:
    """Expose raw codes as HiF8 when TTK collects host results after graph replay."""

    def __init__(self, codes):
        self.codes = codes

    def _host_codes(self):
        raw = self.codes.detach().cpu().contiguous().numpy()
        if raw.dtype != np.uint8:
            raise TypeError("expected uint8 requant storage")
        return raw

    def __array__(self, dtype=None, copy=None):
        from ttk.utilities.dtypes import resolve_numpy_dtype

        values = self._host_codes().view(resolve_numpy_dtype("hifloat8"))
        if copy is False and dtype is not None and values.dtype != dtype:
            raise ValueError("dtype conversion requires a copy")
        return values.astype(
            values.dtype if dtype is None else dtype, copy=copy is True
        )


@lru_cache(maxsize=1)
def _hif4_requant_table():
    # TTK HiFloat8 requant measures signed byte distances. Map each native
    # step from [-7, 7] to [1, 15] so all carriers are finite, including zero.
    packed = torch.arange(256, dtype=torch.uint8, device="cpu")
    steps = adapter._transport().reference()._hif4_steps(packed, scale=False)
    return (steps.reshape(256, 2) + 8).byte().numpy()


class HiF4Output(HiF8Output):
    """Unpack two independent QR steps per byte only on TTK host readback."""

    def _host_codes(self):
        packed = super()._host_codes()
        return _hif4_requant_table()[packed].reshape(
            *packed.shape[:-1], packed.shape[-1] * 2
        )


@lru_cache(maxsize=1)
def hif8_table():
    codes = torch.arange(256, dtype=torch.uint8, device="cpu")
    return adapter._transport().reference()._hif8_decode_raw(codes)


def cache_offsets(index, width, block_size, page_stride, offset, nz):
    """Physical element offsets within the original view, including its page gaps."""
    slot = index.clamp_min(0)
    row = slot.remainder(block_size)[:, None]
    # Keep column arithmetic 2-D. For a single slot ACLGraph may reuse a
    # [width] temporary for an in-place add whose result is [1, width].
    col = torch.arange(width, device=index.device).view(1, width)
    if nz:
        # Offsets are bytes for all public cache dtypes, including BF16.
        within_page = (col // 32 * block_size + row) * 32 + col % 32
    else:
        within_page = row * width + col
    return offset + (slot // block_size * page_stride)[:, None] + within_page


def mask_rows(value, index):
    return torch.where(index[:, None] >= 0, value, 0.0)


@lru_cache(maxsize=1)
def _hif4_scale_masks():
    # Align each mask with the original word before capture. Bit 31 is signed in int32.
    return torch.tensor(
        [[1 << (16 + i) for i in range(16)], [1 << (8 + i // 2) for i in range(16)]],
        dtype=torch.int64,
        device="cpu",
    ).to(torch.int32)


def qr_decode_table(weight_mode, device, return_qr):
    if weight_mode == 3 and return_qr:
        return _hif4_scale_masks().to(device)
    return None


def _decode_hif4_qr(packed, scales, masks=None):
    width = packed.shape[-1] * 2 if packed.ndim == 2 else 0
    if not width:
        return packed.new_empty(packed.shape, dtype=torch.float32)
    result = packed.new_empty((packed.shape[0], width), dtype=torch.float32)
    if not packed.numel():
        return result

    # Interpret scale carriers as bits even when their FP32 encoding is NaN.
    if masks is None:
        if packed.device.type != "cpu":
            raise ValueError(
                "HiF4 QR decode masks must be prepared before device execution"
            )
        masks = _hif4_scale_masks()
    quad_bits, octet_bits = masks.unbind(0)
    chunk = max(1, (4 << 20) // width)
    for start in range(0, len(packed), chunk):
        part = slice(start, start + chunk)
        data = packed[part].int()
        low = (data & 7).float() * 0.25
        high = (data & 0x70).float() * (1.0 / 64)
        values = torch.stack(
            (
                torch.where((data & 8) != 0, -low, low),
                torch.where((data & 0x80) != 0, -high, high),
            ),
            dim=-1,
        ).flatten(-2)

        word = scales[part].contiguous().view(torch.int32)
        code = word & 255
        # E6M2 exponent and mantissa bits are adjacent in the FP32 representation.
        bits = 79 * 0x00800000 + code * 0x00200000
        base = torch.where(code == 0xFF, 0x7FC00000, bits).view(torch.float32)
        b8 = (word.unsqueeze(-1) & octet_bits) != 0
        b16 = (word.unsqueeze(-1) & quad_bits) != 0
        factor = base.unsqueeze(-1) * (1 + b8.float()) * (1 + b16.float())
        result[part] = (
            values.reshape(-1, width // 64, 16, 4) * factor.unsqueeze(-1)
        ).flatten(1)
    return result


def numeric_query(q, descale, qr, qr_scale, mode, weight_mode, table):
    """Keep HiF8 payloads for requant and expose real-domain views for L2."""
    if weight_mode == 1:
        # E8M0 stores a biased binary exponent. Code 0 is 2^-127 and 255 is NaN.
        code = qr_scale.view(torch.uint8).int()
        # Avoid aclnnLeftShifts on dynamic shapes. Even 255 * 2**23 fits int32.
        bits = torch.where(
            code == 0,
            0x00400000,
            torch.where(code == 255, 0x7FC00000, code * 0x00800000),
        )
        qr_scale = bits.view(torch.float32)
        qr = qr.float()
        if qr.numel():
            qr.unflatten(-1, (-1, 32)).mul_(qr_scale.unsqueeze(-1))
    elif weight_mode == 2:
        # Enabled QR keeps shape (0, rank) at zero tokens. Disabled QR is (0,).
        qr = HiF8Output(qr) if qr.ndim == 2 else qr.float()
    elif weight_mode == 3:
        # Slot 2 measures native payload steps. Slot 3 keeps the real-domain L2.
        qr_scale = _decode_hif4_qr(qr, qr_scale, table).to(torch.bfloat16)
        qr = HiF4Output(qr) if qr.numel() else qr_scale

    if mode == 2:
        q = q.float().mul_(descale)
    elif mode == 3:
        q = HiF8Output(q)
    return q, descale, qr, qr_scale


def numeric_cache(rows, index, mode, dr, static_scale):
    # Direct CPU readback also handles dumped rows outside the reference hook.
    # Device inputs are validated before profiling and graph capture.
    if rows.device.type == "cpu" and not torch.compiler.is_compiling():
        adapter.validate_cache_scale(static_scale, mode)
    groups = rows.new_empty(0, dtype=torch.float32)
    if mode == 0:
        kv, kr = rows.view(torch.bfloat16).split((512, dr), dim=-1)
    elif mode == 1:
        groups = rows[:, 512 + 2 * dr :].contiguous().view(torch.float32)
        kv = rows[:, :512].contiguous().view(torch.float8_e4m3fn).float()
        kv = (kv.unflatten(-1, (4, 128)) * groups.unsqueeze(-1)).flatten(-2)
        kr = rows[:, 512 : 512 + 2 * dr].contiguous().view(torch.bfloat16)
        groups = mask_rows(groups, index)
    elif mode == 3:
        # Mask invalid rows with the HiF8 zero code, without promoting to FP32.
        kv, kr = torch.where(index[:, None] >= 0, rows, 0).split((512, dr), dim=-1)
        return kv, kr, groups
    else:
        decoded = rows.view(torch.float8_e4m3fn).float()
        divisor = torch.where(
            static_scale == 0, torch.ones_like(static_scale), static_scale
        )
        kv, kr = (decoded / divisor).split((512, dr), dim=-1)
    return mask_rows(kv, index), mask_rows(kr, index), groups


def check_outputs(outputs, tokens, heads, width, rank, mode, weight_mode, return_qr):
    if len(outputs) != 4:
        raise ValueError("expected exactly four public outputs")
    scale_shape = (
        (tokens, heads, 1) if mode == 2 else (int(tokens != 0),) if mode == 3 else (0,)
    )
    qr_width = rank // 2 if weight_mode == 3 else rank
    if weight_mode == 3:
        qr_scale_shape = (tokens, rank // 64)
    else:
        qr_scale_shape = (
            (tokens, rank // 32) if weight_mode == 1 else (int(tokens != 0),)
        )
    q_dtype = (torch.bfloat16, torch.bfloat16, torch.float8_e4m3fn, torch.uint8)[mode]
    qr_dtype = torch.float8_e4m3fn if weight_mode == 1 else torch.uint8
    scale_dtype = torch.float8_e8m0fnu if weight_mode == 1 else torch.float32
    expected = (
        ((tokens, heads, width), q_dtype),
        (scale_shape, torch.float32),
        ((tokens, qr_width) if return_qr else (0,), qr_dtype),
        (qr_scale_shape if return_qr else (0,), scale_dtype),
    )
    for name, tensor, (shape, dtype) in zip(
        ("q", "descale_q", "qr", "descale_qr"), outputs, expected
    ):
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(
                f"{name}: expected {shape} {dtype}, got {tuple(tensor.shape)} {tensor.dtype}"
            )


def run_views(
    op,
    x,
    wqa,
    wqb,
    wkva,
    wkb,
    descale_x,
    descale_wqa,
    descale_wqb,
    descale_wkva,
    norm_weight_qa,
    norm_weight_kva,
    kv_cache,
    cache_index,
    *,
    storage_size,
    offset,
    table,
    w_qr_quant_mode,
    qkv_quant_mode,
    cache_mode,
    cache_storage=None,
    **options,
):
    # Only the operator sees the gapped view. The graph works on the full
    # storage, including the prefix, suffix and all gaps between pages.
    flat = cache_storage
    if flat is None:
        flat = kv_cache.as_strided((storage_size // kv_cache.element_size(),), (1,), 0)
    after = flat.view(torch.uint8).clone()
    cache = after.view(kv_cache.dtype).as_strided(
        kv_cache.shape, kv_cache.stride(), offset
    )
    outputs = op(
        x,
        wqa,
        wqb,
        wkva,
        wkb,
        descale_x,
        descale_wqa,
        descale_wqb,
        descale_wkva,
        norm_weight_qa,
        norm_weight_kva,
        cache,
        cache_index,
        w_qr_quant_mode=w_qr_quant_mode,
        qkv_quant_mode=qkv_quant_mode,
        cache_mode=cache_mode,
        **options,
    )
    return _project_outputs(
        outputs,
        after,
        cache,
        offset,
        cache_index,
        wkb,
        norm_weight_qa,
        qkv_quant_mode,
        w_qr_quant_mode,
        cache_mode,
        options["return_qr"],
        options["quant_scale_kv"],
        table,
    )


def _project_outputs(
    outputs,
    after,
    cache,
    offset,
    index,
    wkb,
    gamma,
    mode,
    weight_mode,
    layout,
    return_qr,
    scale,
    table,
):
    dr = 0 if wkb.shape[1] == 256 else 64
    check_outputs(
        outputs,
        len(index),
        len(wkb),
        512 + dr,
        gamma.numel(),
        mode,
        weight_mode,
        return_qr,
    )
    size = cache.element_size()
    width = cache.shape[-1] * size
    chunk = max(1, (1 << 20) // width)
    cache_dtype = (torch.bfloat16, torch.float32, torch.float32, torch.uint8)[mode]
    kv = after.new_empty((len(index), 512), dtype=cache_dtype)
    kr = after.new_empty(
        (len(index), dr), dtype=torch.bfloat16 if mode == 1 else cache_dtype
    )
    groups = after.new_empty(
        (len(index), 4) if mode == 1 else (0,), dtype=torch.float32
    )
    for start in range(0, len(index), chunk):
        section = slice(start, start + chunk)
        slots = index[section]
        positions = cache_offsets(
            slots,
            width,
            cache.shape[1],
            cache.stride(0) * size,
            offset * size,
            layout == 1,
        )
        latent, rotary, factors = numeric_cache(
            after[positions], slots, mode, dr, scale
        )
        kv[section], kr[section] = latent, rotary
        if mode == 1:
            groups[section] = factors
    if mode == 3:
        kv, kr = HiF8Output(kv), HiF8Output(kr)
    return (*numeric_query(*outputs, mode, weight_mode, table), kv, kr, groups)


def eager_outputs(result, args, kwargs, original):
    """Read the last public call. The original Cache is owned by TTK."""
    cache, index = args[11:13]
    mode = adapter._mode_int(
        "qkv_quant_mode", args[14] if len(args) > 14 else kwargs["qkv_quant_mode"]
    )
    weight_mode = adapter._mode_int(
        "w_qr_quant_mode", args[13] if len(args) > 13 else kwargs["w_qr_quant_mode"]
    )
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
            "TTK must clone inplace_input_indexes=(11,) with the full Cache storage"
        )
    count = nbytes // cache.element_size()
    after = cache.as_strided((count,), (1,), 0).view(torch.uint8)
    table = qr_decode_table(weight_mode, cache.device, kwargs.get("return_qr", False))
    return _project_outputs(
        result,
        after,
        cache,
        offset,
        index,
        args[4],
        args[9],
        mode,
        weight_mode,
        layout,
        kwargs.get("return_qr", False),
        kwargs.get("quant_scale_kv"),
        table,
    )
