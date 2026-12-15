# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Mathematical Golden and ordinary-precision torch peer for TTK cross_check."""

import os
import struct

import torch

import quant_mla_ttk_ops as adapter
from quant_l2_views import (
    HiF4Output,
    HiF8Output,
    hif8_table,
    mask_rows,
    numeric_cache,
    numeric_query,
)


def _hif8_input(value, table):
    # Golden promotion supplies decoded numbers. The public byte carrier retains
    # its code; the projection's input conversion saturates infinities and NaNs.
    if value.element_size() == 1:
        value = table[value.view(torch.uint8).long()]
    return value.float().nan_to_num(nan=0.0, posinf=32768.0, neginf=-32768.0)


def _mx_real(value, scale):
    if value.dtype == torch.uint8:
        value = value.view(torch.float8_e4m3fn)
    if scale.element_size() == 1:
        scale = scale.view(torch.uint8).view(torch.float8_e8m0fnu)
    # Dequantize in FP64 too: a finite E4 value times its E8M0 scale can exceed FP32.
    grouping = (value.shape[0], value.shape[1] // 32, 1)
    return (
        value.double().unflatten(-1, (-1, 32)) * scale.double().reshape(grouping)
    ).flatten(1)


def _mx_qb_parts(rows, width, rank, cores):
    """Single M16 tile of arch92 MX WQB. Other schedules keep the ordinary reference."""
    if not cores or not 0 < rows <= 16 or width >= 64 * cores:
        return 1
    # Match _qb_tiling's task and byte costs for one tile, with K256 alignment
    # and a 64 KiB FP32 partial-row budget. No device tensors are used.
    best = None
    for columns in (32, 64, 96, 128):
        if width % columns:
            continue
        for parts in range(1, min(16384 // width, rank // 256) + 1):
            if parts > 1 and rank % (256 * parts):
                continue
            tasks = width // columns * parts
            waves = (tasks + cores - 1) // cores
            k = rank // parts
            cost = (
                waves * (k * (rows + columns) + 4 * rows * columns)
                + 4 * (parts - 1) * width
            )
            score = (-min(tasks, cores), cost, parts, -columns)
            if best is None or score < best:
                best = score
    return best[2] if best else 1


def _mx_qb_overflow(x, w, sx, sw, projected, parts):
    """Replay FP32 overflow across independent WQB partials, retaining ordinary finite dots."""
    ref = adapter._transport().reference()
    peak = ref._e8m0_decode(sx).amax().item() * ref._e8m0_decode(sw).amax().item()
    if peak * ref.E4M3FN_QMAX**2 * x.shape[1] <= torch.finfo(torch.float32).max:
        return projected
    left, right = _mx_real(x, sx), _mx_real(w, sw)
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        return projected
    total = _mx_grouped_dot(left, right, parts)
    return torch.where(
        torch.isfinite(projected) & torch.isfinite(total),
        projected,
        ref._mxfp8_projection_result(total),
    )


def _mx_grouped_dot(left, right, parts):
    """Accumulate consecutive MX32 groups in FP32 within each K partition."""
    partials = []
    for lhs, rhs in zip(left.chunk(parts, 1), right.chunk(parts, 1)):
        acc = 0.0
        for k in range(0, lhs.shape[1], 32):
            dot = lhs[:, k : k + 32] @ rhs[:, k : k + 32].T
            acc = (acc + dot).float()
        partials.append(acc)
    if parts == 1:
        return partials[0]
    total = partials[0] + partials[1]
    for i in range(2, parts, 2):
        total = total + (
            partials[i] if i + 1 == parts else partials[i] + partials[i + 1]
        )
    return total


def _mx_kv_parts(tokens, heads, shape):
    # arch92 MIX64 MX_PREFILL_SHAPES: the 1024-row window splits WKVA in two.
    # Larger full windows and split-M use a single K partition.
    if shape not in ((7168, 1536, 128, 64), (6144, 2048, 192, 64)):
        return 0
    if tokens < 1024 or tokens % 1024 or 32 < heads < 64:
        return 0
    return 2 if tokens == 1024 or heads <= 32 else 1


def _project(
    x, w, sx, sw, weight_mode, high, table, *, preserve_overflow=False, kv_parts=0
):
    ref = adapter._transport().reference()
    dtype = torch.float64 if high else torch.float32
    out = torch.empty((len(x), len(w)), device=x.device, dtype=dtype)
    if not len(x):
        return out
    if weight_mode == 2:
        left = _hif8_input(x, table).to(dtype) if sx is not None else x
    elif high:
        left = _mx_real(x, sx) if sx is not None else x
    else:
        # The activation is shared by every output tile. Decode it once.
        left = ref._dequant_mxfp8_activation(x.contiguous(), sx.contiguous())
        overflow = torch.isinf(left).any()
    # Decode output-channel tiles while retaining the full reduction dimension.
    tile = max(1, (2**21) // w.shape[1])
    for start in range(0, len(w), tile):
        part = slice(start, start + tile)
        weight = w[part]
        if weight_mode == 2:
            right = _hif8_input(weight, table).to(dtype)
            values = (left @ right.T) * sw.flatten()[part].to(dtype)
            out[:, part] = values * sx.to(dtype) if sx is not None else values
        elif high:
            out[:, part] = left @ _mx_real(weight, sw[part]).T
        else:
            right = ref._dequant_mxfp8_weight(
                weight.contiguous(), sw[part].contiguous(), "ND"
            )
            if overflow or torch.isinf(right).any():
                # Preserve finite products even when a dequantized operand overflows FP32.
                values = ref._mxfp8_matmul(
                    x.contiguous(),
                    weight.contiguous(),
                    sx.contiguous(),
                    sw[part].contiguous(),
                    "ND",
                    preserve_group_overflow=preserve_overflow,
                )
            else:
                values = left @ right.T
                if kv_parts and start < 512:
                    # Keep the original KR columns and exceptional-value path.
                    kv = right[: 512 - start]
                    bound = (
                        left.abs().amax().item()
                        * kv.abs().amax().item()
                        * left.shape[1]
                    )
                    if bound <= torch.finfo(torch.float32).max:
                        values[:, : len(kv)] = _mx_grouped_dot(left, kv, kv_parts)
                if preserve_overflow:
                    values = ref._mxfp8_group_overflow(left, right, values)
                values = ref._mxfp8_projection_result(values)
            out[:, part] = values
    return out


def _rope(value, sin, cos, mode, high, *, cache=False):
    if not high:
        return (
            adapter._transport()
            .reference()
            ._apply_rope(value, sin, cos, mode, cache_sat=cache)
        )
    if mode == 0 or not value.shape[-1]:
        return value
    sin, cos = sin.double(), cos.double()
    if value.ndim == 3:
        sin, cos = sin[:, None], cos[:, None]
    if mode == 1:
        even, odd = value[..., ::2], value[..., 1::2]
        half = value.shape[-1] // 2
        return torch.cat(
            (
                cos[..., :half] * even - sin[..., :half] * odd,
                sin[..., half:] * even + cos[..., half:] * odd,
            ),
            dim=-1,
        )
    first, second = value.chunk(2, dim=-1)
    return value * cos + torch.cat((-second, first), dim=-1) * sin


def _normalize(value, gamma, eps, scale):
    root = (value.square().mean(dim=-1, keepdim=True) + eps).sqrt()
    if value.dtype == torch.float32:
        overflow = root.isinf().flatten()
        if overflow.any():
            # A finite row can overflow the FP32 sum long before its RMS
            # overflows. Only recompute the affected rows on the ordinary leg.
            rows = value[overflow] * 2.0**-72
            root[overflow] = (
                rows.square().mean(-1, keepdim=True) + eps * 2.0**-144
            ).sqrt() * 2.0**72
    return value / root * gamma * scale


def _group_scales(value):
    peaks = value.unflatten(-1, (-1, 32)).abs().amax(-1)
    _, exponent = torch.frexp(peaks)
    code = (exponent + 118).clamp(0, 254)
    code = torch.where(peaks < torch.finfo(torch.bfloat16).tiny, 0, code)
    powers = torch.ldexp(torch.ones_like(peaks), code - 127)
    return torch.where(torch.isfinite(peaks), powers, float("nan"))


def _global_scale(value):
    return (
        (value.abs().amax() / 32768.0).reshape(1)
        if value.numel()
        else value.new_empty(0)
    )


def _hif8_codes(value, scale):
    ref = adapter._transport().reference()
    result = torch.empty_like(value, dtype=torch.uint8)
    flat = value.reshape(-1)
    for start in range(0, flat.numel(), 1 << 20):
        part = slice(start, start + (1 << 20))
        result.view(-1)[part] = ref._hif8_encode_raw(
            ref._normalize_dynamic(flat[part], scale)
        )
    return result


def _flush_subnormal(value):
    return torch.where(value.abs() < torch.finfo(torch.float32).tiny, 0.0, value)


def _arch92_wkb(left, right, result):
    """Replay only tiny BF16 dots at the K16 FP32 accumulation boundaries."""
    # Match the BF16 WKB stage of MLA v4. The earlier HiF8 projections have
    # a different dequantization order and never use this BF16 dot model.
    rows = left.abs().amax(-1).double()
    cols = right.abs().amax(1).double()
    smallest_row = torch.where(rows > 0, rows, torch.inf).amin()
    smallest_col = torch.where(cols > 0, cols, torch.inf).amin()
    if smallest_row * smallest_col >= 2.0**-111:
        return result
    for head in range(len(right)):
        bounds = rows[:, head, None] * cols[head]
        tiny = (bounds > 0) & (bounds < 2.0**-111)
        ri = tiny.any(1).nonzero().flatten()
        if not len(ri):
            continue
        ci = tiny.any(0).nonzero().flatten()
        lhs = left[ri, head].double()
        rhs = right[head, :, ci].double()
        acc = 0.0
        for start in range(0, lhs.shape[1], 16):
            group = slice(start, start + 16)
            acc = _flush_subnormal((acc + lhs[:, group] @ rhs[group]).float())
        view = result[:, head, :]
        idx = (ri[:, None], ci)
        view[idx] = torch.where(tiny[idx], acc, view[idx])
    return result


def _normalized_qa(
    x, weights, scales, gamma, weight_mode, high, table, opts, arch92_codes
):
    qa = _project(x, weights[0], scales[0], scales[1], weight_mode, high, table)
    # arch92 vector division flushes a subnormal numerator. Multiplication
    # by gamma follows the division and can itself produce a subnormal.
    return _normalize(
        _flush_subnormal(qa) if arch92_codes else qa, gamma, opts[0], opts[1]
    )


def _query(
    x,
    weights,
    scales,
    wkb,
    gamma,
    sin,
    cos,
    weight_mode,
    mode,
    high,
    table,
    opts,
    qr_global=None,
    q_global=None,
    peak_only=False,
    arch92_codes=False,
):
    wqb, sqb = weights[1], scales[2]
    rope_mode, return_qr, qb_parts = opts[3:]
    ref = adapter._transport().reference()
    cq = _normalized_qa(
        x, weights, scales, gamma, weight_mode, high, table, opts, arch92_codes
    )
    empty = cq.new_empty(0)
    if high:
        qr = cq if return_qr else empty
        qr_scale_out = empty
        if return_qr:
            qr_scale_out = _group_scales(cq) if weight_mode == 1 else _global_scale(cq)
        qb = _project(cq, wqb, None, sqb, weight_mode, True, table)
    else:
        if weight_mode == 1 and len(x):
            qr, qr_scale_out, _ = ref._mxfp8_dynamic_quant(cq)
        elif weight_mode == 1:
            qr = cq.to(torch.float8_e4m3fn)
            qr_scale_out = cq.new_empty((0, cq.shape[1] // 32), dtype=torch.uint8).view(
                torch.float8_e8m0fnu
            )
        else:
            qr_scale_out = _global_scale(cq) if qr_global is None else qr_global
            qr = _hif8_codes(cq, qr_scale_out)
        qb = _project(
            qr,
            wqb,
            qr_scale_out,
            sqb,
            weight_mode,
            False,
            table,
            preserve_overflow=True,
        )
        if qb_parts > 1:
            qb = _mx_qb_overflow(qr, wqb, qr_scale_out, sqb, qb, qb_parts)
        if not return_qr:
            qr = qr.new_empty(0)
            qr_scale_out = qr_scale_out.new_empty(0)
    t, heads, dn = len(x), len(wkb), wkb.shape[1]
    dr = weights[2].shape[0] - 512
    qb = qb.reshape(t, heads, dn + dr)
    # Bound scratch for WKB, RoPE and the final cast. HiF8 uses a single Q scale
    # across *all* tokens; only its mathematical scale is needed in the high leg.
    width = 512 + dr
    only_scale = mode == 3 and (high or peak_only)
    q_dtype = torch.bfloat16 if mode < 2 and not high else cq.dtype
    if mode == 2 and not high:
        q_dtype = torch.float8_e4m3fn
    q = None if only_scale else cq.new_empty((t, heads, width), dtype=q_dtype)
    ds = cq.new_zeros(
        (t, heads, 1) if mode == 2 else (int(t != 0),) if mode == 3 else (0,)
    )
    chunk = max(1, (1 << 20) // (heads * width))
    wkb = wkb.to(cq.dtype)
    for start in range(0, t, chunk):
        part = slice(start, start + chunk)
        nope = qb[part, :, :dn]
        if not high:
            nope = nope.bfloat16().float()
            projected = ref._bf16_wkb(
                nope, wkb, saturate=weight_mode == 2 and mode == 0
            )
            nope = _arch92_wkb(nope, wkb, projected) if arch92_codes else projected
        else:
            nope = torch.einsum("tnd,ndk->tnk", nope, wkb)
        if weight_mode == 2 and mode == 0:
            limit = torch.finfo(torch.bfloat16).max
            nope = nope.nan_to_num(nan=0.0, posinf=limit, neginf=-limit).clamp(
                -limit, limit
            )
        rope = _rope(
            qb[part, :, dn:],
            sin[part] if sin is not None else None,
            cos[part] if cos is not None else None,
            rope_mode,
            high,
        )
        values = torch.cat((nope if high else nope.bfloat16().float(), rope), dim=-1)
        if mode == 3:
            # The encoder lifts small operands before Div. Keep representable
            # RoPE subnormals here, after modeling the WKB accumulation above.
            ds = torch.maximum(ds, _global_scale(values))
        elif mode == 2:
            if high:
                ds[part] = values.abs().amax(-1, keepdim=True) / ref.E4M3FN_QMAX
            else:
                values, row_scale = ref._e4_per_row_quant(values)
                ds[part] = row_scale
        if not only_scale:
            q[part] = values
    if mode == 3 and not only_scale:
        if q_global is not None:
            ds = q_global
        q = _hif8_codes(q, ds)
    return q, ds, qr, qr_scale_out


def _cache_rows(kva, gamma, sin, cos, static_scale, mode, high, opts):
    eps, _, kvr_scale, rope_mode = opts[:4]
    ref = adapter._transport().reference()
    kv = _normalize(kva[:, :512], gamma, eps, kvr_scale)
    kr = _rope(kva[:, 512:], sin, cos, rope_mode, high, cache=True)
    if high:
        groups = kva.new_empty(0)
        if mode == 1:
            peaks = kv.unflatten(-1, (4, 128)).abs().amax(-1)
            groups = peaks.clamp_min(ref.CACHE_TILE_AMAX_FLOOR) / ref.E4M3FN_QMAX
        if mode < 2:
            limit = torch.finfo(torch.bfloat16).max
            kr = kr.nan_to_num(nan=0.0, posinf=limit, neginf=-limit).clamp(
                -limit, limit
            )
            if mode == 0:
                kv = kv.nan_to_num(nan=0.0, posinf=limit, neginf=-limit).clamp(
                    -limit, limit
                )
        else:
            kv = torch.where(static_scale == 0, 0.0, kv)
            kr = torch.where(static_scale == 0, 0.0, kr)
        return kv, kr, groups
    if mode == 1:
        # Avoid ambiguous reshapes of an empty token dimension in quantization.
        if not len(kv):
            return kva.new_empty((0, 528 + 2 * kr.shape[-1]), dtype=torch.uint8)
        codes, groups = ref._e4_per_cache_group_quant(kv)
        return torch.cat(
            (
                codes.view(torch.uint8),
                kr.bfloat16().contiguous().view(torch.uint8),
                groups.contiguous().view(torch.uint8),
            ),
            dim=1,
        )
    rows = torch.cat((kv, kr), dim=-1)
    if mode == 0:
        return ref._bf16_sat_input(rows).bfloat16().view(torch.uint8)
    quantize = ref._e4m3fn_quantize if mode == 2 else ref._hif8_encode_raw
    return quantize(rows * static_scale).view(torch.uint8)


# Bound the activation, QB, WKB and codec workspaces independently of sequence length.
_CHUNK_ELEMENTS = 4 << 20


def _query_blocks(
    x,
    weights,
    scales,
    wkb,
    gamma,
    sin,
    cos,
    weight_mode,
    mode,
    high,
    table,
    opts,
    parts,
    arch92_codes,
):
    """Keep HiF8 QR and Q scales global even when their peaks are in different blocks."""

    def inputs(part):
        sx = scales[0][part] if weight_mode == 1 else scales[0]
        return x[part], weights, (sx, *scales[1:])

    qr_global = q_global = None
    if not high and weight_mode == 2 and len(parts) > 1:
        qr_global = gamma.new_zeros(1)
        for part in parts:
            cq = _normalized_qa(
                *inputs(part), gamma, weight_mode, False, table, opts, arch92_codes
            )
            qr_global = torch.maximum(qr_global, _global_scale(cq))

    def query(part, peak_only=False):
        return _query(
            *inputs(part),
            wkb,
            gamma,
            sin[part] if sin is not None else None,
            cos[part] if cos is not None else None,
            weight_mode,
            mode,
            high,
            table,
            opts,
            qr_global,
            q_global,
            peak_only,
            arch92_codes,
        )

    if not high and mode == 3 and len(parts) > 1:
        q_global = gamma.new_zeros(1)
        for part in parts:
            q_global = torch.maximum(q_global, query(part, peak_only=True)[1])
    for part in parts:
        yield part, query(part)


def _assemble(
    x,
    weights,
    scales,
    wkb,
    gamma,
    gamma_kv,
    sin,
    cos,
    index,
    static_scale,
    weight_mode,
    mode,
    high,
    table,
    opts,
    arch92,
    kv_parts=0,
):
    t, heads, width = len(x), len(wkb), len(weights[2])
    chunk = max(1, _CHUNK_ELEMENTS // max(heads * width, x.shape[1], len(gamma)))
    # Keep the zero-token part to validate the empty shapes of every output.
    parts = [slice(i, i + chunk) for i in range(0, max(1, t), chunk)]
    device = x.device if len(parts) == 1 else torch.device("cpu")
    result = [None] * 7

    def save(slot, part, value):
        if slot in (1, 3) and weight_mode == 2 and value.numel():
            # High-precision scales as well as ordinary ones span all tokens.
            value = value.to(device)
            result[slot] = (
                value if result[slot] is None else torch.maximum(result[slot], value)
            )
        elif value.shape == (0,) or len(parts) == 1:
            result[slot] = value
        else:
            if result[slot] is None:
                result[slot] = torch.empty(
                    (t, *value.shape[1:]), dtype=value.dtype, device=device
                )
            result[slot][part].copy_(value)

    def queries(promote):
        return _query_blocks(
            x,
            weights,
            scales,
            wkb,
            gamma,
            sin,
            cos,
            weight_mode,
            mode,
            promote,
            table,
            opts,
            parts,
            arch92_codes=arch92 and high and not promote and mode == 3,
        )

    for part, outputs in queries(high):
        if not high:
            outputs = numeric_query(*outputs, mode, weight_mode, table)
        for slot, value in enumerate(outputs):
            if value is not None:
                save(
                    slot, part, value.codes if isinstance(value, HiF8Output) else value
                )
        sx = scales[0][part] if weight_mode == 1 else scales[0]
        kva = _project(
            x[part],
            weights[2],
            sx,
            scales[3],
            weight_mode,
            high,
            table,
            preserve_overflow=True,
            kv_parts=kv_parts,
        )
        rows = _cache_rows(
            kva,
            gamma_kv,
            sin[part] if sin is not None else None,
            cos[part] if cos is not None else None,
            static_scale,
            mode,
            high,
            opts,
        )
        slots = index[part]
        if high:
            views = tuple(mask_rows(v, slots) if v.ndim == 2 else v for v in rows)
        else:
            views = numeric_cache(rows, slots, mode, width - 512, table, static_scale)
        for slot, value in enumerate(views, start=4):
            save(slot, part, value)

    if mode == 3:
        if high:
            # Requant compares encoded Q, independently of the FP64 L2 descale.
            for part, outputs in queries(False):
                save(0, part, outputs[0])
        result[0] = HiF8Output(result[0])
    return (*result, torch.ones(1, device=device, dtype=torch.bool))


@torch.no_grad()
def _hif4_l2_reference_block(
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
    high,
    qkv_quant_mode,
    cache_mode,
    quant_scale_kv,
    **options,
):
    from golden import quant_mla_prolog_golden

    transport = adapter._transport()
    if high:
        # TTK Promote widens ordinary FP32 tensors before calling Golden.
        # Restore the public norm-weight dtype without touching packed HiF4 scales.
        norm_weight_qa = transport.to_torch(norm_weight_qa)
        norm_weight_kva = transport.to_torch(norm_weight_kva)
        if norm_weight_qa.dtype == torch.float64:
            norm_weight_qa = norm_weight_qa.float()
        if norm_weight_kva.dtype == torch.float64:
            norm_weight_kva = norm_weight_kva.float()
    if quant_scale_kv is not None:
        quant_scale_kv = transport.to_torch(quant_scale_kv).float()
    index = transport.to_torch(cache_index)
    q, descale_q, qr, qr_scale, cache = quant_mla_prolog_golden(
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
        w_qr_quant_mode=3,
        qkv_quant_mode=qkv_quant_mode,
        cache_mode=cache_mode,
        quant_scale_kv=quant_scale_kv,
        _action_type="bm_output_gold" if high else "bm_output",
        **options,
    )
    mode = adapter._mode_int("qkv_quant_mode", qkv_quant_mode)
    cache_layout = adapter._mode_int("cache_mode", cache_mode)
    cache = transport.reference().cache_to_logical(cache, cache_layout)
    if not high:
        # CPU advanced indexing does not support FP8. Gather the packed bytes
        # after restoring logical row order, before decoding the cache.
        cache = cache.view(torch.uint8)
    rows = cache.reshape(-1, cache.shape[-1])[index.clamp_min(0)]
    static_scale = transport.to_torch(quant_scale_kv)
    guard = index.new_ones((1,), dtype=torch.bool)
    if high:
        if mode == 2 and static_scale.item() == 0:
            rows = torch.zeros_like(rows)
        kv, kr = rows.split((512, q.shape[-1] - 512), dim=-1)
        target = qr
        if qr.numel():
            # Use the original group scales, including those of replayed exceptional groups.
            ref = transport.reference()
            factors = ref._hif4_scale_dequant(qr_scale).flatten(1)
            target = HiF4Output(
                ref._pack_hif4_payload(ref._fp4_e1m2_encode(qr / factors))
            )
        return (
            q,
            descale_q,
            target,
            qr,
            mask_rows(kv, index),
            mask_rows(kr, index),
            descale_q.new_empty(0),
            guard,
        )
    query = numeric_query(q, descale_q, qr, qr_scale, mode, 3, None)
    cache_outputs = numeric_cache(
        rows.contiguous(), index, mode, q.shape[-1] - 512, None, static_scale
    )
    return (*query, *cache_outputs, guard)


def _hif4_l2_reference(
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
    high,
    qkv_quant_mode,
    cache_mode,
    quant_scale_kv,
    rope_sin=None,
    rope_cos=None,
    **options,
):
    transport = adapter._transport()
    tokens = len(x)
    adapter.validate_cache_index(cache_index, kv_cache, tokens)
    # HiF4 activations contain two logical elements per byte after transport.
    query_width = 512 if wkb.shape[1] == 256 else 576
    dim = transport.to_torch(x[:1]).shape[1] * 2
    work_width = max(dim, norm_weight_qa.shape[0], wkb.shape[0] * query_width)
    chunk = max(1, _CHUNK_ELEMENTS // work_width)
    index = transport.to_torch(cache_index)
    cache = transport.to_torch(kv_cache)
    block_size = cache.shape[1]
    assembled = None
    for start in range(0, max(1, tokens), chunk):
        part = slice(start, min(start + chunk, tokens))
        count = part.stop - part.start
        # Return only the written rows. Compact the private Cache shadow and
        # preserve the negative-index mask, without changing the public Cache.
        if tokens > chunk:
            slots = torch.where(
                index[part] >= 0, torch.arange(count, device=index.device), -1
            )
            pages = (count + block_size - 1) // block_size
            block_cache = cache.new_zeros((pages, *cache.shape[1:]))
        else:
            slots = index
            block_cache = cache
        values = _hif4_l2_reference_block(
            x[part],
            wqa,
            wqb,
            wkva,
            wkb,
            descale_x[part],
            descale_wqa,
            descale_wqb,
            descale_wkva,
            norm_weight_qa,
            norm_weight_kva,
            block_cache,
            slots,
            high=high,
            qkv_quant_mode=qkv_quant_mode,
            cache_mode=cache_mode,
            quant_scale_kv=quant_scale_kv,
            rope_sin=rope_sin[part] if rope_sin is not None else None,
            rope_cos=rope_cos[part] if rope_cos is not None else None,
            _hif4_total_tokens=tokens,
            **options,
        )
        if tokens <= chunk:
            return values
        block = [
            value.codes if isinstance(value, HiF4Output) else value
            for value in values[:-1]
        ]
        if assembled is None:
            assembled = [
                value
                if value.shape == (0,)
                else value.new_empty((tokens, *value.shape[1:]))
                for value in block
            ]
            guard = values[-1]
        for dest, value in zip(assembled, block):
            if value.shape != (0,):
                dest[part].copy_(value)
    if assembled[2].numel():
        assembled[2] = HiF4Output(assembled[2])
    return (*assembled, guard)


def reference(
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
    quant_scale_kv=None,
    rope_sin=None,
    rope_cos=None,
    *,
    high,
    w_qr_quant_mode,
    qkv_quant_mode,
    cache_mode=0,
    norm_eps=1e-5,
    qr_scale=1.0,
    kvr_scale=1.0,
    rope_mode=1,
    return_qr=False,
    weight_format=None,
    _mx_qb_cores=None,
    **context,
):
    adapter._validate_unknown_attributes(context)
    adapter._validate_scalars(norm_eps, qr_scale, kvr_scale)
    adapter._validate_modes(
        qkv_quant_mode, w_qr_quant_mode, cache_mode, rope_mode, return_qr
    )
    mode = adapter._mode_int("qkv_quant_mode", qkv_quant_mode)
    adapter.validate_cache_scale(quant_scale_kv, mode, promoted=high)
    weight_mode = adapter._mode_int("w_qr_quant_mode", w_qr_quant_mode)
    if weight_mode == 3:
        return _hif4_l2_reference(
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
            high=high,
            qkv_quant_mode=qkv_quant_mode,
            cache_mode=cache_mode,
            quant_scale_kv=quant_scale_kv,
            rope_sin=rope_sin,
            rope_cos=rope_cos,
            norm_eps=norm_eps,
            qr_scale=qr_scale,
            kvr_scale=kvr_scale,
            rope_mode=rope_mode,
            return_qr=return_qr,
            weight_format=weight_format,
            tensor_formats=context.get("tensor_formats"),
        )
    # The endpoint can deliver semantic HiF8/E8M0 as NumPy alongside torch tensors.
    wkb = adapter._ensure_torch(wkb)
    device = wkb.device
    if device.type == "cpu":
        torch.set_num_threads(int(os.environ.get("MLA_PROLOG_CPU_THREADS", "8")))

    def tensor(v):
        return adapter._ensure_torch(v).to(device) if v is not None else None

    x = tensor(x)
    weights = tuple(map(tensor, (wqa, wqb, wkva)))
    sx, *sw = map(tensor, (descale_x, descale_wqa, descale_wqb, descale_wkva))
    # K >= 1024 and WKVA's output is 512 or 576, including when WQA is square.
    nz = weights[2].shape[0] == x.shape[1]
    if weight_format is not None or context.get("tensor_formats") is not None:
        fmt = adapter._resolve_weight_format(
            weights, context.get("tensor_formats"), weight_format
        )
        if nz != adapter._is_nz(fmt):
            raise ValueError("WKVA shape conflicts with declared weight format")
    if nz:
        weights = tuple(w.T for w in weights)
        if weight_mode == 1:
            sw = [s.transpose(0, 1) for s in sw]
    rank, dim = norm_weight_qa.shape[0], x.shape[1]
    heads, dn, kv_width = wkb.shape
    dr = weights[2].shape[0] - kv_width
    if (
        kv_width != 512
        or (dn, dr) not in ((128, 64), (192, 64), (256, 0))
        or weights[2].shape[1] != dim
        or weights[0].shape != (rank, dim)
        or weights[1].shape != (heads * (dn + dr), rank)
    ):
        raise ValueError("inconsistent logical WQA/WQB/WKVA/WKB shapes")
    adapter.validate_cache_index(cache_index, kv_cache, len(x))
    index = tensor(cache_index)
    gamma, gamma_kv = tensor(norm_weight_qa).float(), tensor(norm_weight_kva).float()
    static_scale, sin, cos = map(tensor, (quant_scale_kv, rope_sin, rope_cos))
    static_scale = static_scale.float() if static_scale is not None else None
    # The public kernel receives these attributes as FP32, including on the FP64 leg.
    scalars = struct.unpack("3f", struct.pack("3f", norm_eps, qr_scale, kvr_scale))
    rope = adapter._mode_int("rope_mode", rope_mode)
    qb_parts = 1
    if not high and _mx_qb_cores and (weight_mode, mode, rope) == (1, 1, 2):
        qb_parts = _mx_qb_parts(len(x), heads * (dn + dr), rank, _mx_qb_cores)
    kv_parts = 0
    if (
        not high
        and _mx_qb_cores == 64
        and nz
        and (weight_mode, mode, rope) == (1, 0, 1)
    ):
        kv_parts = _mx_kv_parts(len(x), heads, (dim, rank, dn, dr))
    opts = (*scalars, rope, return_qr, qb_parts)
    table = hif8_table().to(device) if weight_mode == 2 else None
    scales = (sx, *sw)
    soc = str(context.get("short_soc_version", "")).lower()
    arch92 = soc.startswith(("ascend960", "dav-9201", "arch92", "9201"))
    return _assemble(
        x,
        weights,
        scales,
        wkb,
        gamma,
        gamma_kv,
        sin,
        cos,
        index,
        static_scale,
        weight_mode,
        mode,
        high,
        table,
        opts,
        arch92,
        kv_parts,
    )
