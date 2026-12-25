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

"""MLA v4 的独立 CPU Golden 适配。

L2 使用 FP64 数学参考。HiF8 Q、CKV 和 KR 的两方比较使用普通精度参考的量化字节。
两者均在 Cache 的独立副本或暂存区上计算。
"""

import importlib.util
import math
import os
import sys
from functools import partial, wraps

import torch

# 参考实现固定在当前 assets 目录，不依赖 pytest 侧源码。
_IMPL_DIR = os.path.dirname(os.path.abspath(__file__))
_ASSETS_DIR = os.path.dirname(_IMPL_DIR)
_REFERENCE_PATH = os.path.join(_IMPL_DIR, "golden_reference.py")
_REFERENCE_MODULE = "mla_prolog_v4_golden_reference"
_REQUIRED_ATTRS = ("CacheMode", "mla_prolog_v4")


def _load_reference():
    """每个进程仅加载一次本地双方比较参考。"""
    # 在计算大形状 CPU Golden 前设置 CPU 线程数。
    torch.set_num_threads(int(os.environ.get("MLA_PROLOG_CPU_THREADS", "8")))
    module = sys.modules.get(_REFERENCE_MODULE)
    if module is None:
        if not os.path.isfile(_REFERENCE_PATH):
            raise ImportError(f"golden reference not found: {_REFERENCE_PATH}")
        spec = importlib.util.spec_from_file_location(
            _REFERENCE_MODULE, _REFERENCE_PATH
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[_REFERENCE_MODULE] = module
        spec.loader.exec_module(module)
    missing = [name for name in _REQUIRED_ATTRS if not hasattr(module, name)]
    if missing:
        raise ImportError(
            f"golden reference {_REFERENCE_PATH!r} is not the expected mla_prolog_v4 "
            f"golden (missing {missing}); sync impl/golden_reference.py and keep the repository reference layout"
        )
    return module


def _as_bf16(tensor):
    """还原可选的 Golden 类型提升。

    提升到 FP32/FP64 不损失 BF16 值，转回可恢复原始 BF16 位模式；已有 BF16 输入直接传递。
    """
    if tensor is None or not torch.is_tensor(tensor):
        return tensor
    if tensor.dtype in (torch.float32, torch.float64):
        return tensor.to(torch.bfloat16)
    return tensor


def _golden_cache_mode(reference, cache_mode):
    """将 CSV 的 cache_mode 映射为参考模块的 CacheMode 枚举。

    PA_BSND 和 PA_NZ 均按算子的原地写入布局处理，使 CPU 与设备 Cache 保持对应。
    """
    if isinstance(cache_mode, str):
        key = cache_mode.strip().upper()
        if key == "PA_BSND":
            return reference.CacheMode.PA_BSND
        if key == "PA_NZ":
            return reference.CacheMode.PA_NZ
        return reference.CacheMode(int(key))
    if isinstance(cache_mode, bool):
        raise ValueError("cache_mode must be 0(PA_BSND) or 1(PA_NZ)")
    # 参考 CacheMode 是字符串枚举，因此通过名称映射整数模式。
    return (reference.CacheMode.PA_BSND, reference.CacheMode.PA_NZ)[int(cache_mode)]


def reference_weights(weights, weight_format):
    """将公开接口的 NZ (K,O) 权重映射为 CPU 参考使用的 (O,K)。"""
    if str(weight_format).strip().upper() in ("NZ", "FRACTAL_NZ", "29"):
        return tuple(weight.t().contiguous() for weight in weights)
    return tuple(weights)


_MATH_CHUNK_BYTES = 64 * 1024**2


def _ftz(value):
    """Round a subnormal FP32 instruction result to zero, retaining NaN and Inf."""
    return torch.where(value.abs() < torch.finfo(torch.float32).tiny, 0.0, value)


def _suspect_dots(left, right, result):
    """Gather cancellation/underflow candidates in bounded batches, also for batched WKB."""

    def peak(value):
        lo, hi = value.aminmax(dim=-1)
        return torch.maximum(lo.abs(), hi.abs()).double()

    k = left.shape[-1]
    columns = right.transpose(-1, -2)
    bound = peak(left).unsqueeze(-1) * peak(columns).unsqueeze(-2)
    # First exclude well-conditioned dots without materialising all K products.
    eps = torch.finfo(result.dtype).eps
    if result.dtype == torch.float64:
        limit = bound * (k * k * eps)
    else:
        limit = (bound * (k * eps)).clamp_min_(k * 2.0**-111)
    mask = (bound > 0) & bound.isfinite() & (result.abs() <= limit)
    for pairs in mask.nonzero().split(max(1, (1 << 20) // k)):
        if not pairs.numel():
            continue
        *batch, row, col = pairs.unbind(1)
        index = (*batch, row, col)
        a, b = left[(*batch, row)], columns[(*batch, col)]
        # Use actual products. A large coefficient multiplying zero must neither
        # hide a subnormal dot nor trigger a different reduction on its own.
        magnitude = (a.double() * b.double()).abs_()
        total = magnitude.sum(-1)
        residual = result[index].abs()
        if result.dtype == torch.float64:
            risky = residual <= k * eps * total
        else:
            risky = (residual <= eps * total) | (magnitude.amax(-1) < 2.0**-111)
        keep = (total > 0) & risky
        if keep.any():
            yield tuple(axis[keep] for axis in index), a[keep], b[keep]


def _matrix_rows(left, rows):
    """Keep the same GEMM shape for a short last chunk. Only pad the token axis."""
    missing = rows - left.shape[-2]
    return torch.nn.functional.pad(left, (0, 0, 0, missing)) if missing > 0 else left


def _math_dot(left, right, *, rows=0):
    """Full-K FP64 Golden. Recover residuals lost by a BLAS reduction, without a device plan."""
    result = (_matrix_rows(left, rows) @ right)[..., : left.shape[-2], :]
    for index, a, b in _suspect_dots(left, right, result):
        sums = [math.fsum(row) for row in (a * b).tolist()]
        result[index] = result.new_tensor(sums)
    return result


def _arch92_dot(left, right, parts=1, *, rows=0):
    """Ordinary reference. Replay suspect dots at the K16/FP32 instruction boundaries."""
    result = (_matrix_rows(left.float(), rows) @ right)[..., : left.shape[-2], :]
    for index, a, b in _suspect_dots(left, right, result):
        values = _cube_ftz(a.unsqueeze(1), b.unsqueeze(2), parts)
        result[index] = values.flatten()
    return result


def _replay_tiny(left, right, projected, parts=None):
    """Replay only suspect dots, independently of neighbouring tokens and heads."""

    def peaks(value, axis):
        lo, hi = value.aminmax(dim=axis)
        return torch.maximum(lo.abs(), hi.abs()).double()

    rows = peaks(left, -1)
    cols = peaks(right, -2)
    # The bound is evaluated in FP64 so even a subnormal product is visible.
    # Avoid allocating a token x head x output mask for ordinary GEMMs.
    if left.ndim == 3:
        for head in range(len(left)):
            _repair_dots(
                left[head], right[head], projected[head], rows[head], cols[head], parts
            )
    else:
        _repair_dots(left, right, projected, rows, cols, parts)


def _repair_dots(left, right, projected, rows, cols, parts):
    def smallest(peaks):
        return torch.where(peaks > 0, peaks, torch.inf).amin()

    if (
        not rows.numel()
        or not cols.numel()
        or smallest(rows) * smallest(cols) >= 2.0**-111
    ):
        return
    bounds = rows[:, None] * cols
    tiny = (bounds > 0) & (bounds < 2.0**-111)
    ri = tiny.any(1).nonzero().flatten()
    ci = tiny.any(0).nonzero().flatten()
    if ri.numel():
        repaired = _cube_ftz(left[ri], right[:, ci], 1 if parts is None else parts())
        idx = (ri[:, None], ci)
        projected[idx] = torch.where(tiny[idx], repaired, projected[idx])


def _arch92_cores():
    # Explicit MIX64 specs already supply the quota, including on offline CPUs.
    import cannbotdsl

    info = cannbotdsl.get_platform_info(
        force_refresh=True, stream=torch.npu.current_stream()
    )
    cores = min(int(info.cube_core_num), int(info.vector_core_num))
    if not info.available or cores <= 0:
        raise RuntimeError("Cannot determine the arch92 MIX core count for HiF8")
    return cores


def _qa_partitions(tokens, dim, rank, options, heads=0):
    from .numerics import front_parts, qa_parts_64

    cores = 64 if options.get("mix64") else _arch92_cores()
    if cores == 64:
        return qa_parts_64(
            tokens,
            dim,
            rank,
            heads,
            options["weight_format"] == "NZ",
            options["return_qr"],
        )
    short = options["weight_format"] == "ND" and options["return_qr"] and tokens >= 128
    return front_parts(dim, rank, tokens, cores, short)


def _round_acc(value):
    return _ftz(value.float())


def _k16_dot(left, right, round_acc=_round_acc):
    """Round each group of 16 BF16 products into the FP32 accumulator."""
    acc = 0.0
    for k in range(0, left.shape[-1], 16):
        group = slice(k, k + 16)
        dot = left[..., group].double() @ right[..., group, :].double()
        acc = round_acc(dot.add_(acc))
    return acc


def _cube_ftz(left, right, parts=1, *, round_acc=_round_acc, rows=0):
    """Arch92 BF16 dot products with FP32 K=16 updates and split-K pair reduction."""
    count = left.shape[-2]
    if rows:
        left = _matrix_rows(left, rows)
    partials = []
    for lhs, rhs in zip(left.chunk(parts, -1), right.chunk(parts, -2)):
        partials.append(_k16_dot(lhs, rhs, round_acc))
    result = 0.0
    for j in range(0, len(partials), 2):
        pair = partials[j]
        if j + 1 < len(partials):
            pair = round_acc(pair + partials[j + 1])
        result = round_acc(result + pair)
    return result[..., :count, :] if rows else result


def _arch92_qa_norm(qa, gamma, epsilon):
    from .numerics import qa_mean_square

    mean = qa_mean_square(qa) + epsilon
    root = mean.sqrt()
    large = (mean > 2.0**126).flatten()
    if large.any():
        scaled = qa_mean_square(qa[large] * 2.0**-72)
        root[large] = (scaled + epsilon * 2.0**-144).sqrt() * 2.0**72
    return _ftz(qa) / root * gamma.float()


def _recover_hif8_qa(x, wqa, qa, norm, gamma, epsilon, parts):
    """Retry only overflowing projections, retaining the original finite-input contract."""
    bad = ~qa.isfinite().all(dim=1)
    if not bad.any() or not wqa.isfinite().all():
        return None
    indices = (bad & x.isfinite().all(dim=1)).nonzero().flatten()
    if not indices.numel():
        return None
    # Rescale *before* K16 accumulation. Never restore an out-of-range BF16
    # exponent before normalization. The squared scale also applies to epsilon.
    scale = 2.0**-16
    replay = _cube_ftz(x[indices].float() * scale, wqa.T, parts).bfloat16().float()
    restored = _arch92_qa_norm(replay, gamma, epsilon * scale**2)
    valid = replay.isfinite().all(dim=1) & restored.isfinite().all(dim=1)
    indices = indices[valid]
    if not indices.numel():
        return None
    norm[indices] = restored[valid]
    return indices


def _ordinary_query(ref, x, weights, gamma, sin, cos, options, arch92, parts, rows=0):
    from .numerics import rms_norm

    wqa, wqb, wkb = weights
    heads, dn = wkb.shape[:2]
    arch35 = options.get("arch35", False)
    if arch92:
        dot = partial(_arch92_dot, rows=rows)
        qa = _cube_ftz(x, wqa.T, parts, rows=rows)
    else:
        dot = _k16_dot if arch35 else torch.matmul
        qa = dot(x.float(), wqa.T)
    qa = qa.bfloat16().float()
    # Div flushes subnormal inputs. The following multiplication by gamma
    # can produce a representable BF16 subnormal and must preserve it.
    recovered = None
    if arch92:
        cq = _arch92_qa_norm(qa, gamma, options["norm_eps"])
        if options.get("mix64") and options["weight_format"] == "NZ" and rows <= 8:
            recovered = _recover_hif8_qa(
                x, wqa, qa, cq, gamma, options["norm_eps"], parts
            )
    else:
        cq = rms_norm(qa, gamma, options["norm_eps"], arch35_qa=arch35)
    cq = (cq * options["qr_scale"]).bfloat16().float()
    qb = dot(cq, wqb.T)
    qb = ref._preserve_bf16_cube_overflow(cq, wqb, qb.bfloat16().float())
    qb = qb.reshape(len(x), heads, -1)
    latent, rotary = qb[..., :dn], qb[..., dn:]
    if arch92:
        nope = dot(latent.transpose(0, 1), wkb).transpose(0, 1)
        if recovered is not None:
            # A small WKB residual can straddle a HiF8 boundary after recovery.
            nope[recovered] = _cube_ftz(
                latent[recovered].transpose(0, 1), wkb
            ).transpose(0, 1)
    else:
        nope = torch.einsum("tnd,ndk->tnk", latent, wkb)
    if arch35:
        _replay_tiny(latent.transpose(0, 1), wkb, nope.transpose(0, 1))
    nope = ref._wkb_projection(latent, wkb, nope)
    rope = ref._rope(rotary, sin, cos, options["rope_mode"])
    values = torch.cat((nope, rope), dim=-1)
    return _ftz(values) if arch92 else values


def _hif8_query(ref, x, wqa, wqb, wkb, gamma, sin, cos, options, *, arch92=False):
    """Ordinary Golden Q with one global scale and bounded HiF8 encoding scratch."""
    tokens, heads, dn = len(x), len(wkb), wkb.shape[1]
    dr = wqb.shape[0] // heads - dn
    codes = torch.empty((tokens, heads, 512 + dr), dtype=torch.uint8)
    if not tokens:
        return codes
    weights = wqa.float(), wqb.float(), wkb.float()
    chunk = max(1, (1 << 20) // max(x.shape[1], heads * (512 + dr)))
    # Use the same K16 arithmetic on both sides of T=128. Plan K once
    # for the entire sequence, including all chunks of both passes.
    parts = (
        _qa_partitions(tokens, x.shape[1], len(wqa), options, heads) if arch92 else 1
    )

    def project(section):
        return _ordinary_query(
            ref,
            x[section],
            weights,
            gamma,
            sin[section] if sin is not None else None,
            cos[section] if cos is not None else None,
            options,
            arch92,
            parts,
            rows=min(tokens, chunk),
        )

    # Multi-chunk queries require one global peak, including NaN propagation.
    peak = torch.zeros(())
    for start in range(0, tokens, chunk):
        values = project(slice(start, start + chunk))
        peak = torch.maximum(peak, values.abs().amax())
    if arch92:
        denominator = torch.where(peak == 0, 1.0, peak)
        gain = ref._HIF8_MAX
    else:
        denominator = torch.where(
            peak == 0, 1.0, ref._dynamic_descale(peak, ref._HIF8_MAX)
        )
        if options.get("arch35"):
            denominator = _ftz(denominator)
        gain = 1.0
    for start in range(0, tokens, chunk):
        section = slice(start, start + chunk)
        if tokens > chunk:
            values = project(section)
        codes[section] = ref._hif8((values / denominator) * gain)
    return codes


def _hif8_cache(
    ref,
    x,
    wkva,
    gamma,
    scale,
    sin,
    cos,
    options,
    arch92,
    tokens,
    *,
    mix64=False,
    block_rows=0,
):
    """Encode ordinary KVA after the public BF16 projection and static scaling."""
    from .numerics import rms_norm

    if arch92:
        from .numerics import front_parts

        cores = 64 if mix64 else _arch92_cores()
        parts = front_parts(x.shape[1], len(wkva), tokens, cores)
        kva = _arch92_dot(x, wkva.T, parts, rows=block_rows)
    else:
        kva = x.float() @ wkva.T
    kva = kva.bfloat16().float()
    latent = kva[:, :512]
    ckv = rms_norm(_ftz(latent) if arch92 else latent, gamma, options["norm_eps"])
    ckv = ckv * options["kvr_scale"]
    rotary = kva[:, 512:]
    if arch92:
        # Adding opposite infinities from separate K partitions produces NaN.
        # Only replace the non-finite dots. A different RoPE pair in the
        # same row must retain its original FP32 accumulation and rounding.
        overflow = ~torch.isfinite(rotary)
        rows = overflow.any(dim=1)
        if rows.any():
            replay = _cube_ftz(x[rows], wkva[512:].T, parts, rows=2).bfloat16().float()
            rotary[rows] = torch.where(overflow[rows], replay, rotary[rows])
    else:
        rotary = ref._kr_projection(x, wkva[512:], rotary)
    kr = ref._rope(rotary, sin, cos, options["rope_mode"])
    return ref._cache_payload(ckv, kr, 3, scale)


def _store_reference(target, section, values, protect_bf16):
    # TTK subtracts before accumulating errors in FP64. A finite reference can
    # overflow on conversion to FP32 or when subtracting an opposite-sign BF16.
    if protect_bf16:
        headroom = torch.finfo(torch.float32).max - torch.finfo(torch.bfloat16).max
        needs_wide = values.abs() > headroom
        if target.dtype == torch.float32 and needs_wide.any():
            wide = torch.empty_like(target, dtype=torch.float64)
            wide[: section.start].copy_(target[: section.start])
            target = wide
        if target.dtype == torch.float64:
            # Preserve extra range only where needed. Ordinary values on
            # either side of the promotion keep the same FP32 rounding.
            values = torch.where(needs_wide, values, values.float())
    target[section] = values
    return target


def _math_outputs(
    ref,
    x,
    weights,
    gamma_q,
    gamma_kv,
    scale,
    sin,
    cos,
    options,
    numeric_views,
    *,
    arch92,
    mix64=False,
):
    """Evaluate the mathematical reference in bounded FP64 token chunks."""
    wqa, wqb, wkva, wkb = weights
    tokens, heads, width, rank = len(x), len(wkb), len(wkva), len(wqa)
    mode = options["qkv_quant_mode"]
    protect_bf16 = arch92 and mode == 0
    if options["rope_mode"] and width > 512:
        for trig in (sin, cos):
            if trig is None or trig.shape != (tokens, width - 512):
                raise ValueError("expected one sine and cosine row per token")
    # The numerical comparator selects its L2 preset by DUT dtype. Keep its
    # reference in FP64 so a finite projection cannot become Inf on publication.
    dtype = torch.float64 if numeric_views else torch.float32
    q = None if mode == 3 else torch.empty((tokens, heads, width), dtype=dtype)
    qr = torch.empty((tokens, rank) if options["return_qr"] else (0,), dtype=dtype)
    hif8_cache = numeric_views and mode == 3
    rows = torch.empty((tokens, width), dtype=torch.uint8 if hif8_cache else dtype)
    if hif8_cache:
        wkva_fp32 = wkva.float()
    groups = torch.empty(
        (tokens, 4) if numeric_views and mode == 1 else (0,), dtype=dtype
    )
    scale_shape = (
        (tokens, heads, 1) if mode == 2 else (1,) if mode == 3 and tokens else (0,)
    )
    descale = torch.zeros(scale_shape, dtype=dtype)
    zero_static_scale = numeric_views and mode == 2 and scale.item() == 0
    # Limit each FP64 token-dependent intermediate to 64 MiB, including wide Q.
    widest = max(x.shape[1], rank, wqb.shape[0], heads * width)
    chunk = max(1, _MATH_CHUNK_BYTES // (8 * widest))
    block_rows = min(tokens, chunk)
    math_dot = partial(_math_dot, rows=block_rows) if arch92 else None
    for start in range(0, max(tokens, 1), chunk):
        stop = min(tokens, start + chunk)
        count = stop - start
        scratch = torch.empty(
            (max(1, (count + 15) // 16), 16, 1, width), dtype=torch.float64
        )
        section = slice(start, stop)
        sin_part = sin[section] if sin is not None else None
        cos_part = cos[section] if cos is not None else None
        high_q, high_descale, high_qr = ref.mla_prolog_v4(
            x[section],
            wqa,
            wqb,
            wkva,
            wkb,
            gamma_q,
            gamma_kv,
            scratch,
            torch.arange(count),
            scale,
            sin_part,
            cos_part,
            cache_mode=ref.CacheMode.PA_BSND,
            action_type="bm_output_gold",
            math_dot=math_dot,
            **options,
        )
        if q is not None:
            q = _store_reference(q, section, high_q, protect_bf16)
        if options["return_qr"]:
            qr = _store_reference(qr, section, high_qr, protect_bf16)
        if mode == 2:
            descale[section] = high_descale
        elif mode == 3 and count:
            descale = torch.maximum(descale, high_descale.to(descale.dtype))
        if hif8_cache:
            # Keep FP64 descale_q and QR above. Only the two cache slots use codes.
            if count:
                rows[section] = _hif8_cache(
                    ref,
                    x[section],
                    wkva_fp32,
                    gamma_kv,
                    scale,
                    sin_part,
                    cos_part,
                    options,
                    arch92,
                    tokens,
                    mix64=mix64,
                    block_rows=block_rows,
                )
            continue
        payload = scratch.reshape(-1, width)[:count]
        if mode in (0, 1):
            # These modes store KR with a saturating BF16 cast. Apply its range
            # in FP64 so that publishing the FP32 reference cannot overflow first.
            kr = payload[:, 512:]
            limit = torch.finfo(torch.bfloat16).max
            kr.nan_to_num_(nan=0.0, posinf=limit, neginf=-limit).clamp_(-limit, limit)
        if numeric_views and mode == 1:
            maxima = payload[:, :512].reshape(count, 4, 128).abs().amax(-1)
            groups[section] = maxima.clamp_min(ref._GROUP_AMAX_FLOOR) / ref._FP8_MAX
        if zero_static_scale:
            # A zero static scale defines a zero decoded Cache, even for a
            # non-finite mathematical projection. Preserve the independent DUT check.
            payload = torch.zeros_like(payload)
        rows = _store_reference(rows, section, payload, protect_bf16)
    return q, descale, qr, rows, groups


def _is_arch92(soc, mix64):
    return soc.startswith(("ascend960", "dav-9201", "arch92", "9201")) or (
        mix64 and soc in ("", "none", "cpu")
    )


def _arch92_environment(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        soc = str(kwargs.get("short_soc_version", "")).lower()
        if not _is_arch92(soc, kwargs.get("_arch92_mix64", False)):
            return fn(*args, **kwargs)

        from .numerics import arch92_cpu_environment

        with arch92_cpu_environment():
            return fn(*args, **kwargs)

    return run


def _validate_arch92_inputs(cache, index, tokens, dr, mode, sin, cos, rope_mode):
    # The mathematical path substitutes dense scratch and arange. Validate
    # the original metadata before it can be lost or broadcast by mask_rows.
    if (
        index is None
        or index.dtype != torch.int64
        or index.shape != (tokens,)
        or not index.is_contiguous()
    ):
        raise ValueError(f"cache_index must be contiguous int64 with shape ({tokens},)")
    width = 528 + 2 * dr if mode == 1 else 512 + dr
    dtype = (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e4m3fn, torch.uint8)[
        mode
    ]
    # TTK Promote supplies FP32 for BF16, E4M3FN and semantic HiF8 caches.
    if (
        cache is None
        or cache.ndim != 4
        or cache.shape[0] <= 0
        or not 16 <= cache.shape[1] <= 1024
        or cache.shape[1] % 16
        or cache.shape[2:] != (1, width)
        or cache.dtype not in (dtype, torch.float32)
    ):
        raise ValueError(
            f"invalid kv_cache shape or dtype for mode {mode}, width {width}"
        )
    if (
        cache.stride()[1:] != (width, width, 1)
        or cache.stride(0) < cache.shape[1] * width
    ):
        raise ValueError("kv_cache must have dense inner axes and nonoverlapping pages")
    if (sin is None) != (cos is None) or (rope_mode and sin is None):
        raise ValueError("rope_sin and rope_cos must be provided together for RoPE")
    if sin is not None and any(
        table.shape != (tokens, dr)
        or table.dtype != torch.bfloat16
        or not table.is_contiguous()
        for table in (sin, cos)
    ):
        raise ValueError(
            f"rope_sin and rope_cos must be contiguous BF16 with shape ({tokens}, {dr})"
        )


@_arch92_environment
def mla_prolog_v4_golden(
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
    norm_eps=1e-5,
    qkv_quant_mode=0,
    cache_mode="PA_BSND",
    qr_scale=1.0,
    kvr_scale=1.0,
    rope_mode=1,
    return_qr=False,
    weight_format=None,
    numeric_views=False,
    _arch92_mix64=False,
    **kwargs,
):
    """使用与设备调用相同的参数规划执行 CPU Golden。"""
    # 遵循公开属性契约，拒绝布尔模式、非法标量及模式 1 与 PA_NZ 的组合，不静默强制转换。

    import mla_prolog_v4_ttk_ops as _adapter

    _adapter._validate_unknown_attributes(kwargs)
    weight_format = _adapter._resolve_weight_format(
        (wqa, wqb, wkva), kwargs.get("tensor_formats"), weight_format
    )
    _adapter._validate_weight_format(weight_format)
    norm_eps, qr_scale, kvr_scale, qkv_mode, cache_mode_id, rope_mode = (
        _adapter._validate_attributes(
            norm_eps,
            qr_scale,
            kvr_scale,
            qkv_quant_mode,
            cache_mode,
            rope_mode,
            return_qr,
        )
    )
    (
        x,
        wqa,
        wqb,
        wkva,
        wkb,
        norm_weight_qa,
        norm_weight_kva,
        kv_cache,
        cache_index,
        quant_scale_kv,
        rope_sin,
        rope_cos,
    ) = [
        _adapter._transport().to_torch(v)
        for v in (
            x,
            wqa,
            wqb,
            wkva,
            wkb,
            norm_weight_qa,
            norm_weight_kva,
            kv_cache,
            cache_index,
            quant_scale_kv,
            rope_sin,
            rope_cos,
        )
    ]
    reference = _load_reference()
    # 还原 TTK 可选的 BF16 类型提升，使参考计算使用声明的输入类型。

    x, wqa, wqb, wkva, wkb = (_as_bf16(t) for t in (x, wqa, wqb, wkva, wkb))
    wqa, wqb, wkva = reference_weights((wqa, wqb, wkva), weight_format)
    rope_sin, rope_cos = (_as_bf16(t) for t in (rope_sin, rope_cos))
    soc = str(kwargs.get("short_soc_version", "")).lower()
    arch92 = _is_arch92(soc, _arch92_mix64)
    if arch92:
        for name, weight in (
            ("norm_weight_qa", norm_weight_qa),
            ("norm_weight_kva", norm_weight_kva),
        ):
            if weight is None or weight.dtype not in (torch.float32, torch.float64):
                raise ValueError(f"{name} must be FP32 or TTK-promoted FP64")
        _validate_arch92_inputs(
            kv_cache,
            cache_index,
            len(x),
            len(wkva) - 512,
            qkv_mode,
            rope_sin,
            rope_cos,
            rope_mode,
        )
    norm_weight_qa, norm_weight_kva = norm_weight_qa.float(), norm_weight_kva.float()
    # TTK promotes FP32 to FP64 for Golden. Preserve other dtypes for validation.
    if quant_scale_kv is not None and quant_scale_kv.dtype == torch.float64:
        quant_scale_kv = quant_scale_kv.float()
    cache_mode_enum = _golden_cache_mode(reference, cache_mode_id)
    _adapter.validate_cache_scale(quant_scale_kv, qkv_mode)
    _adapter.validate_cache_index(cache_index, kv_cache)
    valid = cache_index[cache_index >= 0]
    # A compact BSND scratch gives each token one independent high-precision row,
    # even when the public input skips that token or stores the page in NZ order.
    width = wkva.shape[0]
    options = dict(
        norm_eps=norm_eps,
        qkv_quant_mode=qkv_mode,
        qr_scale=qr_scale,
        kvr_scale=kvr_scale,
        rope_mode=rope_mode,
        return_qr=return_qr,
    )
    q_ref, descale_q_ref, qr_ref, rows, groups = _math_outputs(
        reference,
        x,
        (wqa, wqb, wkva, wkb),
        norm_weight_qa,
        norm_weight_kva,
        quant_scale_kv,
        rope_sin,
        rope_cos,
        options,
        numeric_views,
        arch92=arch92,
        mix64=_arch92_mix64,
    )
    if numeric_views:
        from .l2_views import comparison_outputs, mask_rows
        from .numerics import is_arch35

        if qkv_mode == 1:
            groups = mask_rows(groups, cache_index)
        elif qkv_mode == 3:
            code_options = dict(
                options,
                weight_format=weight_format,
                arch35=is_arch35(soc),
                mix64=_arch92_mix64,
            )
            q_ref = _hif8_query(
                reference,
                x,
                wqa,
                wqb,
                wkb,
                norm_weight_qa,
                rope_sin,
                rope_cos,
                code_options,
                arch92=arch92,
            )
        elif qkv_mode != 2:
            raise ValueError("quantized numerical views require mode 1, 2 or 3")
        outputs = comparison_outputs(
            qkv_mode,
            q_ref,
            descale_q_ref,
            qr_ref,
            mask_rows(rows[:, :512], cache_index),
            mask_rows(rows[:, 512:], cache_index),
            groups,
        )
        return list(outputs)

    if qkv_mode == 0:
        # Keep the original BF16 layout (16 elements per NZ lane).
        cache = kv_cache.to(
            dtype=rows.dtype, memory_format=torch.contiguous_format, copy=True
        )
        keep = cache_index >= 0
        if cache_mode_id == 0:
            cache.reshape(-1, width)[valid] = rows[keep]
        else:
            blocks, size = cache.shape[:2]
            lanes = cache.reshape(blocks, width // 16, size, 16).transpose(1, 2)
            lanes[valid // size, valid % size] = rows[keep].reshape(-1, width // 16, 16)
        return [q_ref, descale_q_ref, qr_ref, cache]

    # The public ABI regression also checks the exact mixed/encoded cache layout.
    if qkv_mode == 3 and kv_cache.dtype != torch.uint8:
        kv_cache = reference._hif8(kv_cache)
    elif qkv_mode in (1, 2):
        kv_cache = kv_cache.to(torch.float8_e4m3fn)
    cache = kv_cache.contiguous().clone()
    packed_q, _, _ = reference.mla_prolog_v4(
        x,
        wqa,
        wqb,
        wkva,
        wkb,
        norm_weight_qa,
        norm_weight_kva,
        cache,
        cache_index,
        quant_scale_kv,
        rope_sin,
        rope_cos,
        cache_mode=cache_mode_enum,
        **options,
    )
    return [q_ref if qkv_mode == 1 else packed_q, descale_q_ref, qr_ref, cache]
