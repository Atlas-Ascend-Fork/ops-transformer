# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""PyTorch peer executed on the endpoint's device, with BF16 projection boundaries."""

import os
from functools import partial, wraps

import torch

import mla_prolog_v4_ttk_ops as adapter
from .golden import _arch92_dot, _arch92_qa_norm, _cube_ftz, _ftz, _k16_dot
from .numerics import arch92_cpu_environment, front_parts_64, qa_parts_64, rms_norm
from .l2_views import (
    cache_offsets,
    comparison_outputs,
    empty_cache_views,
    encode_hif8,
    numeric_cache,
)


def logical_weights(x, wqa, wqb, wkva, wkb, norm_weight_qa, weight_format=None):
    # TTK sends logical matrices but does not send tensor_formats to the XPU.
    # K >= 1024, whereas the KV output width is 512 or 576: WKVA is unambiguous
    # even if WQA or WQB is square. Check the complete triplet.
    dim = x.shape[1]
    if wkva.ndim != 2:
        raise ValueError("expected logical 2D WKVA on the XPU")
    nz = wkva.shape[0] == dim and wkva.shape[1] in (512, 576)
    if (
        weight_format is not None
        and adapter._validate_weight_format(weight_format) != nz
    ):
        raise ValueError("weight_format disagrees with the logical WKVA shape")
    if nz:
        wqa, wqb, wkva = wqa.T, wqb.T, wkva.T
    rank = norm_weight_qa.numel()
    heads, dn, width = wkb.shape
    dr = wkva.shape[0] - 512
    if (
        width != 512
        or (dn, dr) not in ((128, 64), (192, 64), (256, 0))
        or wkva.shape[1] != dim
        or wqa.shape != (rank, dim)
        or wqb.shape != (heads * (dn + dr), rank)
    ):
        raise ValueError("inconsistent WQA/WQB/WKVA logical shapes")
    return wqa, wqb, wkva


def quantize_q(value, mode, ref, peak=None):
    if mode < 2:
        return value.bfloat16(), value.new_empty(0)
    if mode == 2:
        amax = value.abs().amax(dim=-1, keepdim=True)
        limit = ref._FP8_MAX
    else:
        amax = value.abs().amax().reshape(1) if peak is None else peak
        limit = ref._HIF8_MAX
    scale = amax / limit
    normalized = torch.where(amax == 0, 0.0, value / torch.where(amax == 0, 1.0, scale))
    tiny = (amax > 0) & (amax < torch.finfo(torch.float32).tiny * limit)
    if tiny.any():
        normalized = torch.where(
            tiny, (value / torch.where(tiny, amax, 1.0)) * limit, normalized
        )
        # Compute subnormal outputs on the host for peers with flush-to-zero.
        scale = (amax.cpu() / limit).to(value.device)
    return (ref._fp8(normalized) if mode == 2 else encode_hif8(normalized)), scale


# Keep projection and quantization workspaces proportional to a token slice.
# The remote executor serializes the results on the host after the hook returns.
_CHUNK_ELEMENTS = 4 * 1024**2


def _cpu_peer_environment(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        x = args[0] if args else kwargs["x"]
        if not kwargs.get("_arch92_mix64") or x.device.type != "cpu":
            return fn(*args, **kwargs)
        with arch92_cpu_environment():
            torch.set_num_threads(int(os.environ.get("MLA_PROLOG_CPU_THREADS", "8")))
            return fn(*args, **kwargs)

    return run


def _wide_round(value, dtype=torch.float32):
    """Keep the ordinary significand and FTZ boundary, extending only the exponent range."""
    mantissa, exponent = torch.frexp(value)
    return _ftz(torch.ldexp(mantissa.to(dtype).double(), exponent))


def _arch92_norm(x, weight, projected, gamma, epsilon, parts):
    """Recover overflow of a finite projection before its RMS normalization."""
    norm = _arch92_qa_norm(projected, gamma, epsilon)
    bad = ~projected.isfinite().all(dim=1)
    if not bad.any() or not weight.isfinite().all():
        return norm

    # A single row scale can erase a finite residual or underflow epsilon.
    # Replay the same reduction with a wide exponent only for finite inputs.
    indices = (bad & x.isfinite().all(dim=1)).nonzero().flatten()
    if indices.numel():
        replay = _cube_ftz(x[indices], weight.T, parts, round_acc=_wide_round, rows=2)
        replay = _wide_round(replay, torch.bfloat16)
        root = (replay.square().mean(-1, keepdim=True) + epsilon).sqrt()
        norm[indices] = (replay / root).float() * gamma.float()
    return norm


def _front_projection(x, weight):
    return (x.float() @ weight.T).bfloat16()


def _arch92_cpu_projection(x, weight, *, rows):
    return _arch92_dot(x, weight.T, rows=rows).bfloat16()


def _arch35_cpu_projection(x, weight):
    from .golden import _cube_ftz

    # Round each group of 16 products into the FP32 accumulator.
    return _cube_ftz(x, weight.T).bfloat16()


def _arch35_qa_sqrt(value):
    """Approximate arch35 FP32 vsqrt for ordinary HiF8 QA, without a lookup table."""

    mantissa, exponent = torch.frexp(value.double())
    x = 2 * mantissa
    narrow = x < 1.25
    width = torch.where(narrow, 1 / 64, 1 / 32).double()
    mid = ((x / width).floor() + 0.5) * width
    # Interpolate sqrt at the midpoint and two symmetric nodes. On the
    # wider intervals use Chebyshev nodes to bound the interpolation error.
    radius = torch.where(narrow, width / 2, width * (3**0.5 / 4))
    t = (x - mid) / radius
    lo, hi = (mid - radius).sqrt(), (mid + radius).sqrt()
    # Approximate the fixed-point stages with Q25 endpoints and a Q28 result.
    lo = torch.where(narrow, (lo * 2**25).floor() / 2**25, lo)
    hi = torch.where(narrow, (hi * 2**25).floor() / 2**25, hi)
    center = mid.sqrt()
    root = center + t * ((hi - lo) + t * (hi + lo - 2 * center)) / 2
    root = (root * 2**28).floor() / 2**28
    root = torch.where(exponent % 2 == 0, root * 2**0.5, root)
    result = torch.ldexp(root, (exponent - 1) // 2).float()
    normal = (value >= torch.finfo(value.dtype).tiny) & value.isfinite()
    return torch.where(normal, result, value.sqrt())


def _query(
    ref,
    x,
    weights,
    gamma,
    norm_eps,
    qr_scale,
    sin,
    cos,
    rope_mode,
    *,
    front=_front_projection,
    arch35_hif8=False,
    arch92_rows=0,
    cq=None,
):
    wqa, wqb, wkb = weights
    heads, dn = wkb.shape[:2]
    if cq is None:
        qa = front(x, wqa)
        sqrt_fn = _arch35_qa_sqrt if arch35_hif8 else torch.sqrt
        norm = rms_norm(qa, gamma, norm_eps, arch35_qa=arch35_hif8, sqrt_fn=sqrt_fn)
        cq = (norm * qr_scale).bfloat16()
    activation = cq.float()
    qb_dot = _k16_dot if arch35_hif8 else torch.matmul
    if arch92_rows:
        qb_dot = partial(_arch92_dot, rows=arch92_rows)
    qb = qb_dot(activation, wqb.T)
    qb = qb.bfloat16().float()
    # Only replay finite dots at risk of FP32 overflow. A BLAS reduction
    # can otherwise cancel infinities from separate partial sums into NaN.
    qb = ref._preserve_bf16_cube_overflow(activation, wqb, qb).reshape(
        len(x), heads, -1
    )
    latent = qb[..., :dn]
    if arch92_rows:
        nope = qb_dot(latent.transpose(0, 1), wkb).transpose(0, 1)
    else:
        nope = torch.einsum("tnd,ndk->tnk", latent, wkb)
    nope = ref._wkb_projection(latent, wkb, nope)
    qrope = ref._rope(qb[..., dn:], sin, cos, rope_mode)
    return torch.cat((nope, qrope), dim=-1), cq


def _payload(
    ref,
    x,
    wkva,
    gamma,
    norm_eps,
    kvr_scale,
    sin,
    cos,
    rope_mode,
    mode,
    scale,
    *,
    front=_front_projection,
    kva_parts=None,
    arch92_rows=0,
):
    if kva_parts is None:
        kva = front(x, wkva).float()
        ckv = rms_norm(kva[:, :512], gamma, norm_eps)
    else:
        kva = _cube_ftz(x, wkva.T, kva_parts, rows=arch92_rows).bfloat16().float()
        ckv = _arch92_norm(x, wkva[:512], kva[:, :512], gamma, norm_eps, kva_parts)
    ckv = ckv * kvr_scale
    kr = ref._rope(kva[:, 512:], sin, cos, rope_mode)
    if kva_parts is not None and rope_mode:
        # The BF16 cache restores the exponent after RoPE. An overflow in
        # one pair must not change finite components elsewhere in the row.
        rows = ~kva[:, 512:].isfinite().all(1)
        if rows.any():
            down = 2.0**-72
            scaled = (x[rows].float() * down) @ (wkva[512:] * down).T
            rotated = ref._rope(scaled, sin[rows], cos[rows], rope_mode)
            old = kr[rows]
            repair = ~old.isfinite() & rotated.isfinite()
            kr[rows] = torch.where(repair, (rotated / down) / down, old)
    if mode < 2:
        return ref._cache_payload(ckv, kr, mode, None)
    scaled = torch.cat((ckv, kr), dim=-1) * scale
    return ref._fp8(scaled) if mode == 2 else encode_hif8(scaled)


def _cache_views(raw, index, positions, slices, mode, dr, scale, device):
    compressed, kr, groups = empty_cache_views(len(index), mode, dr, device)
    for section in slices:
        slots = index[section]
        pos = positions(slots)
        kv_chunk, kr_chunk, group_chunk = numeric_cache(
            raw[pos], slots, mode, dr, scale
        )
        compressed[section] = kv_chunk
        kr[section] = kr_chunk
        if mode == 1:
            groups[section] = group_chunk
    return compressed, kr, groups


@torch.no_grad()
@_cpu_peer_environment
def xpu_reference(
    x,
    wqa,
    wqb,
    wkva,
    wkb,
    norm_weight_qa,
    norm_weight_kva,
    kv_cache,
    cache_index,
    quant_scale_kv=None,
    rope_sin=None,
    rope_cos=None,
    *,
    qkv_quant_mode,
    norm_eps=1e-5,
    cache_mode="PA_BSND",
    qr_scale=1.0,
    kvr_scale=1.0,
    rope_mode=1,
    return_qr=False,
    numeric_views=False,
    weight_format=None,
    _a5_reference=False,
    _arch92_mix64=False,
    **context,
):
    adapter._validate_unknown_attributes(context)
    arch35_cpu = _a5_reference and x.device.type == "cpu"
    front = _arch35_cpu_projection if arch35_cpu else _front_projection
    norm_eps, qr_scale, kvr_scale, mode, layout, rope_mode = (
        adapter._validate_attributes(
            norm_eps,
            qr_scale,
            kvr_scale,
            qkv_quant_mode,
            cache_mode,
            rope_mode,
            return_qr,
        )
    )
    adapter.validate_cache_scale(quant_scale_kv, mode)
    adapter.validate_cache_index(cache_index, kv_cache)
    transport = adapter._transport()
    ref = transport.reference()
    nz = wkva.ndim == 2 and wkva.shape[0] == x.shape[1]
    wqa, wqb, wkva = logical_weights(
        x, wqa, wqb, wkva, wkb, norm_weight_qa, weight_format
    )
    tokens, heads, width = len(x), len(wkb), len(wkva)
    chunk = max(1, _CHUNK_ELEMENTS // max(heads * width, x.shape[1], len(wqa)))
    slices = [slice(start, start + chunk) for start in range(0, tokens, chunk)]
    device = x.device if tokens <= chunk else torch.device("cpu")
    scale_only = _arch92_mix64 and numeric_views and mode == 3
    if not scale_only:
        cache = transport.to_torch(kv_cache).to(x.device).contiguous().clone()
        raw = cache.view(torch.uint8).reshape(-1)
        qtype = (torch.bfloat16, torch.bfloat16, torch.float8_e4m3fn, torch.uint8)[mode]
        if numeric_views and mode == 2:
            qtype = torch.float32
        q = torch.empty((tokens, heads, width), dtype=qtype, device=device)
        wkva = wkva.float()
    qr = torch.empty(
        (tokens, len(wqa)) if return_qr else (0,), dtype=torch.bfloat16, device=device
    )
    shape = (tokens, heads, 1) if mode == 2 else (1,) if mode == 3 and tokens else (0,)
    descale = torch.empty(shape, dtype=torch.float32, device=device)
    weights = wqa.float(), wqb.float(), wkb.float()
    arch92_cpu = _arch92_mix64 and x.device.type == "cpu"
    arch92_rows = min(tokens, chunk) if arch92_cpu else 0
    if arch92_cpu:
        front = partial(_arch92_cpu_projection, rows=arch92_rows)
    # Plan once from the complete sequence, independent of CPU chunk size.
    qa_parts = None
    kva_parts = None
    if arch92_cpu and tokens and mode == 3:
        qa_parts = qa_parts_64(tokens, x.shape[1], len(wqa), heads, nz, return_qr)
    if arch92_cpu and tokens and mode == 0:
        kva_parts = front_parts_64(x.shape[1], width, tokens)

    def positions(slots):
        return cache_offsets(
            slots,
            cache.shape[-1] * cache.element_size(),
            cache.shape[1],
            cache.stride(0) * cache.element_size(),
            0,
            layout == 1,
        )

    def trig(section):
        return (
            rope_sin[section] if rope_sin is not None else None,
            rope_cos[section] if rope_cos is not None else None,
        )

    def project(section, cq=None):
        if qa_parts is not None and cq is None:
            qa = (
                _cube_ftz(x[section], weights[0].T, qa_parts, rows=arch92_rows)
                .bfloat16()
                .float()
            )
            norm = _arch92_norm(
                x[section], weights[0], qa, norm_weight_qa, norm_eps, qa_parts
            )
            cq = (norm * qr_scale).bfloat16()
        return _query(
            ref,
            x[section],
            weights,
            norm_weight_qa,
            norm_eps,
            qr_scale,
            *trig(section),
            rope_mode,
            front=front,
            arch35_hif8=arch35_cpu and mode == 3,
            arch92_rows=arch92_rows,
            cq=cq,
        )

    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        if scale_only:
            # Requant uses DUT and Golden only. TTK preserves None slots on
            # the wire and in manual replay. Only descale_q and QR need a peer.
            peak = x.new_zeros((1,), dtype=torch.float32)
            for section in slices:
                values, cq = project(section)
                if arch92_cpu:
                    values = _ftz(values)
                peak = torch.maximum(peak, values.abs().amax())
                if return_qr:
                    qr[section] = cq
                del values, cq
            if tokens:
                descale.copy_(peak.cpu() / ref._HIF8_MAX)
            return None, descale, qr, None, None, descale.new_empty(0)

        peak = None
        # Reuse the existing QR output for arch35's second HiF8 pass only.
        reuse_qr = arch35_cpu and return_qr and mode == 3 and tokens > chunk
        if mode == 3 and tokens > chunk:
            # All heads and tokens share one scale, including across chunks.
            peak = x.new_zeros((1,), dtype=torch.float32)
            for section in slices:
                values, cq = project(section)
                peak = torch.maximum(peak, values.abs().amax())
                if reuse_qr:
                    qr[section] = cq
                del values, cq
        for section in slices:
            values, cq = project(section, qr[section] if reuse_qr else None)
            encoded, scales = quantize_q(values, mode, ref, peak)
            if mode == 2:
                descale[section] = scales
                if numeric_views:
                    encoded = encoded.float().mul_(scales)
            elif mode == 3:
                descale.copy_(scales)
            q[section] = encoded
            if return_qr and not reuse_qr:
                qr[section] = cq
            payload = _payload(
                ref,
                x[section],
                wkva,
                norm_weight_kva,
                norm_eps,
                kvr_scale,
                *trig(section),
                rope_mode,
                mode,
                quant_scale_kv,
                front=front,
                kva_parts=kva_parts,
                arch92_rows=arch92_rows,
            )
            slots = cache_index[section]
            valid = slots >= 0
            raw[positions(slots[valid]).reshape(-1)] = (
                payload.contiguous().view(torch.uint8)[valid].reshape(-1)
            )
    finally:
        torch.set_float32_matmul_precision(previous)
    if numeric_views:
        views = _cache_views(
            raw,
            cache_index,
            positions,
            slices,
            mode,
            width - 512,
            quant_scale_kv,
            device,
        )
        return comparison_outputs(mode, q, descale, qr, *views)
    return q, descale, qr, cache
