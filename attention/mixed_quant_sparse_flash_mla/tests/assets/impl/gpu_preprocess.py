# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""FlashMLA input preparation for MQSMLA."""

import math

import torch


def _segments(x, layout, prefix, used):
    if layout == "TND":
        if prefix is None or x.ndim != 3:
            raise ValueError("TND requires cumulative lengths")
        bounds = prefix.tolist()
        if not bounds or bounds[0] != 0 or bounds[-1] != len(x):
            raise ValueError("cumulative lengths must span TND storage")
        starts = bounds[:-1]
        capacity = [end - start for start, end in zip(starts, bounds[1:])]
    elif layout == "BSND" and x.ndim == 4:
        starts = [b * x.shape[1] for b in range(len(x))]
        capacity = [x.shape[1]] * len(x)
    else:
        raise NotImplementedError("FlashMLA expects TND or BSND")
    lengths = capacity if used is None else used.tolist()
    if len(lengths) != len(capacity) or any(
        not 0 <= n <= c for n, c in zip(lengths, capacity)
    ):
        raise ValueError("invalid effective sequence lengths")
    return starts, lengths


def _logical_tokens(raw, pages, page_size):
    """Recover logical positions for windowing physical TopK (mode 2)."""
    if raw.numel() == 0:
        return raw
    sorted_pages, order = pages.sort()
    blocks = raw // page_size
    pos = torch.searchsorted(sorted_pages, blocks)
    if (pos >= len(pages)).any() or (sorted_pages[pos] != blocks).any():
        raise ValueError("TopK refers to a page outside this request")
    if (
        (pos + 1 < len(pages))
        & (sorted_pages[(pos + 1).clamp_max(len(pages) - 1)] == blocks)
    ).any():
        raise NotImplementedError("ambiguous physical TopK page")
    return order[pos] * page_size + raw % page_size


def _row_windows(side, kn, n, mode, batch, inputs, device):
    """Compute exclusive bounds for all active queries in one sequence."""
    offset = torch.arange(1 - n, 1, device=device)
    left = torch.zeros_like(offset)
    if mode == 0:
        return left, torch.full_like(offset, kn)
    if side == "cmp" and mode == 3:
        ratio = inputs.get("cmp_ratio", 1)
        residual = inputs.get("cmp_residual_kv")
        if ratio < 1 or (ratio > 1 and residual is None):
            raise ValueError("causal compressed KV requires its ratio and residual")
        rest = residual[batch] if ratio > 1 else 0
        return left, (kn + (rest + offset) // ratio).clamp(0, kn)
    if mode == 3:
        return left, (kn + offset).clamp_min(0)
    if side == "ori" and mode == 4:
        win_left = inputs.get("ori_win_left", -1)
        win_right = inputs.get("ori_win_right", -1)
        if win_left != -1:
            left = (kn + offset - win_left - 1).clamp_min(0)
        right = (
            torch.full_like(offset, kn)
            if win_right == -1
            else (kn + offset + win_right).clamp(0, kn)
        )
        return left, right
    raise NotImplementedError(f"unsupported {side} mask {mode}")


def _filter_topk(raw, slots, left, right, limits, kn, physical_pages, page_size):
    # Only the first -1 in the original input terminates a row. Masking a
    # token outside the window must not discard later tokens or duplicates.
    cap = right if limits is None else torch.minimum(right, limits[:, None])
    active = (slots < cap) & ((raw == -1).cumsum(-1, dtype=torch.int32) == 0)
    if (active & (raw < 0)).any():
        raise ValueError("invalid negative token")
    if physical_pages is not None:
        logical = _logical_tokens(raw[active].long(), physical_pages, page_size)
        raw = torch.zeros_like(raw).masked_scatter_(active, logical.int())
    if (active & (raw >= kn)).any():
        raise ValueError("invalid logical token")
    valid = active & (raw >= left) & (raw < right)
    return raw[valid].long(), valid.sum(1, dtype=torch.int32)


def _physical_rows(q, cache, side, starts, qlens, inputs):
    """Return per-query counts and chunks of physical token IDs in source order."""
    layout = inputs.get("layout_kv", "BSND")
    table = inputs.get(f"{side}_block_table")
    used = inputs.get(f"seqused_{side}_kv")
    sparse = inputs.get(f"{side}_sparse_indices")
    limits = inputs.get(f"{side}_topk_length")
    mask = inputs.get(f"{side}_mask_mode", 0)
    address = inputs.get("topk_value_mode", 1)
    paged = layout == "PA_BBND"
    page_size = None
    if paged:
        if (
            cache.ndim != 4
            or table is None
            or table.ndim != 2
            or table.shape[0] != len(qlens)
        ):
            raise ValueError(f"invalid {side} paged KV")
        page_size = cache.shape[1]
        capacity = page_size * table.shape[1]
        if used is None and not (
            mask == 0 and sparse is not None and limits is not None
        ):
            raise ValueError(f"missing {side} KV lengths")
        klens = [capacity] * len(qlens) if used is None else used.tolist()
        if any(not 0 <= n <= capacity for n in klens):
            raise ValueError("KV lengths exceed page table")
    else:
        offsets, klens = _segments(
            cache, layout, inputs.get(f"cu_seqlens_{side}_kv"), used
        )
    if (
        len(klens) != len(qlens)
        or not 0 < cache.numel() // cache.shape[-1] <= 2**31 - 1
    ):
        raise ValueError("FlashMLA needs an int32-addressable KV pool")
    if sparse is not None:
        if address not in (1, 2) or (address == 2 and not paged):
            raise NotImplementedError("physical TopK requires paged KV")
        if sparse.shape[:-1] != (*q.shape[:-2], 1) or sparse.dtype != torch.int32:
            raise ValueError("expected int32 sparse indices for one KV head")
        if (mask == 0) != (limits is not None):
            raise ValueError("TopK length required only for unmasked sparse KV")
        if limits is not None:
            if limits.shape != sparse.shape[:-1] or limits.dtype != torch.int32:
                raise ValueError("expected an int32 TopK length per query")
            limits = limits.reshape(-1)
        sparse = sparse.flatten(0, -3).squeeze(1)

    def physical_ids(b, tokens):
        if not paged:
            return (tokens + offsets[b]).int()
        pages = table[b, tokens // page_size].long()
        if ((pages < 0) | (pages >= len(cache))).any():
            raise ValueError("invalid active KV page")
        return (pages * page_size + tokens % page_size).int()

    counts = q.new_zeros((math.prod(q.shape[:-2]),), dtype=torch.int32)
    chunks = []
    for b, (start, n, kn) in enumerate(zip(starts, qlens, klens)):
        if not n or not kn:
            continue
        left, right = _row_windows(side, kn, n, mask, b, inputs, q.device)
        if sparse is None:
            # Consecutive windows advance by at most one token. Store their
            # union once, with each Q's offset into that physical ID vector.
            span = slice(start, start + n)
            counts[span] = right - left
            first, stop = int(left[0]), int(right[-1])
            tokens = torch.arange(first, stop, device=q.device)
            chunks.append((span, physical_ids(b, tokens), left - first))
            continue
        width = min(kn, sparse.shape[-1])
        if width <= 0:
            continue
        physical = None
        if address == 2:
            physical = table[b, : (kn + page_size - 1) // page_size].long()
        slots = torch.arange(width, device=q.device)
        step = max(1, (1 << 20) // width)
        for i in range(0, n, step):
            end = min(i + step, n)
            span = slice(start + i, start + end)
            lo, hi = left[i:end, None], right[i:end, None]
            limit = None if limits is None else limits[span]
            if limit is not None and (limit < 0).any():
                raise ValueError("negative TopK length")
            tokens, valid_counts = _filter_topk(
                sparse[span, :width], slots, lo, hi, limit, kn, physical, page_size
            )
            counts[span] = valid_counts
            chunks.append((span, physical_ids(b, tokens), None))
    return (counts, chunks), klens


def _index_rows(q, ori, cmp, inputs):
    if q.dtype != torch.bfloat16 or q.shape[-1] != 512 or not 1 <= q.shape[-2] <= 128:
        raise NotImplementedError("FlashMLA needs BF16 Q, D=512 and 1-128 heads")
    if (
        inputs.get("batch_consistency")
        or inputs.get("batch_deterministic_level") == 3
        or all(
            inputs.get(k) is not None
            for k in ("batch_axis", "batch_slice_info", "batch_seed")
        )
    ):
        raise NotImplementedError("batch consistency is outside this comparison")
    starts, qlens = _segments(
        q,
        inputs.get("layout_q", "BSND"),
        inputs.get("cu_seqlens_q"),
        inputs.get("seqused_q"),
    )
    if not any(qlens):
        raise NotImplementedError("FlashMLA needs active queries")
    original, kn = _physical_rows(q, ori, "ori", starts, qlens, inputs)
    if cmp is None:
        if inputs.get("cmp_sparse_indices") is not None:
            raise ValueError("missing CMP cache")
        return original, None
    compressed, cn = _physical_rows(q, cmp, "cmp", starts, qlens, inputs)
    if inputs.get("ori_sparse_indices") is None and any(
        n and not k and c for n, k, c in zip(qlens, kn, cn)
    ):
        raise NotImplementedError(
            "empty ORI with active CMP requires an A5/A6 contract decision"
        )
    return original, compressed


def _index_width(rows):
    if rows is None:
        return 0
    width = max(1, int(rows[0].max().item()))
    return ((width + 127) // 128) * 128


def _pack_indices(q, rows, start, stop, width):
    """Pack only this Q slice, keeping each stream's full padded stride."""
    if rows is None:
        return None
    lengths, chunks = rows
    indices = q.new_full((stop - start, 1, width), -1, dtype=torch.int32)
    slots = torch.arange(width, device=q.device)
    step = max(1, (1 << 20) // width)
    for span, tokens, offsets in chunks:
        lo, hi = max(start, span.start), min(stop, span.stop)
        if lo >= hi or not tokens.numel():
            continue
        if offsets is None:
            # Explicit TopK is already compacted in the original row order.
            skip = int(lengths[span.start : lo].sum()) if lo > span.start else 0
            target = indices[lo - start : hi - start, 0]
            target.masked_scatter_(slots < lengths[lo:hi, None], tokens[skip:])
            continue
        for i in range(lo, hi, step):
            end = min(i + step, hi)
            base = offsets[i - span.start : end - span.start, None]
            valid = slots < lengths[i:end, None]
            pos = (base + slots).masked_fill_(~valid, 0)
            indices[i - start : end - start, 0] = tokens[pos].masked_fill_(~valid, -1)
    return indices


def _decode_batch_size(n, width, extra_width, capability):
    # FlashMLA uses (5 * batch + 1) int32s in 227 KiB for split-KV.
    # SM100 without split-KV uses grid.y. Both page streams address rows
    # with signed int batch_idx * stride_indices_b in the decode kernels.
    if width + extra_width > 2**31 - 1:
        raise NotImplementedError("FlashMLA needs int32 TopK widths")
    split_kv = capability == (9, 0) or width + extra_width > 640
    limit = (227 * 1024 // 4 - 1) // 5 if split_kv else 65_535
    stride = max(width, extra_width)
    if (min(n, limit) - 1) * stride > 2**31 - 1:
        # Only overflowing calls need smaller batches. Bound each index
        # matrix to 1 GiB unless a single row already exceeds that size.
        return max(1, (1 << 28) // stride)
    return limit


def _v4_pages(cache):
    """Preserve both planes and align page starts to 576 bytes for SM100 TMA."""
    raw = cache.view(torch.uint8)
    page_bytes = raw.shape[1] * 584
    # V4 stores all the 576B feature rows, then the 8B scale rows. As in
    # FlashMLA tests/quant.py, pad only *after* the scale plane of each page.
    pitch = (page_bytes + 575) // 576 * 576
    if (
        raw.stride(0) == pitch
        and raw.stride(1) == 584
        and raw.stride(-1) == 1
        and raw.data_ptr() % 16 == 0
    ):
        return raw
    storage = raw.new_empty((len(raw), pitch))
    pages = storage.as_strided(raw.shape, (pitch, 584, 584, 1))
    return pages.copy_(raw)


def _mode1_v4_pages(cache, rows):
    """Repack 608B records only when every referenced BF16 scale is exact in E8M0."""
    raw = cache.view(torch.uint8)
    blocks, size = raw.shape[:2]
    # Physical IDs already account for the window, TopK and per-batch page table.
    # Unused pages and the tail of the last page may contain zero scales.
    used = raw.new_zeros((blocks * size,), dtype=torch.bool)
    for _, tokens, _ in rows[1]:
        used.index_fill_(0, tokens.long(), True)

    # BF16 and E8M0 have the same exponent bias. Check the bitwise round trip
    # before copying any exponent. Neither zero nor non-finite scales are valid.
    bits = (
        raw[..., 576:590].clone(memory_format=torch.contiguous_format).view(torch.int16)
    )
    codes = (bits >> 7).to(torch.uint8)
    invalid = (bits != (codes.short() << 7)) | (codes == 0) | (codes == 255)
    if (invalid.any(-1).reshape(-1) & used).any():
        raise NotImplementedError(
            "FlashMLA V4 requires exact positive normal E8M0 scales for mode 1"
        )

    # Keep original token IDs, E4M3 NoPE and BF16 RoPE bytes. FlashMLA reads
    # all 576B feature rows before the 8B scale plane, with page-end padding.
    pitch = (size * 584 + 575) // 576 * 576
    storage = raw.new_empty((blocks, pitch))
    features = storage[:, : size * 576].view(blocks, size, 1, 576)
    features[..., :448] = raw[..., 128:576]
    features[..., 448:] = raw[..., :128]
    scales = storage[:, size * 576 : size * 584].view(blocks, size, 1, 8)
    scales[..., :7] = codes
    scales[..., 7] = 0
    return storage.as_strided((blocks, size, 1, 584), (pitch, 584, 584, 1))


def prepare_decode(q, quant_mode, *, ori_kv=None, cmp_kv=None, **kwargs):
    """Prepare native FlashMLA V4 pages without requantizing the KV features."""
    if (
        quant_mode not in (1, 2)
        or kwargs.get("layout_kv") != "PA_BBND"
        or ori_kv is None
    ):
        raise NotImplementedError("FlashMLA V4 requires mode 1 or 2 with paged ORI KV")
    width = 608 if quant_mode == 1 else 584
    if (
        kwargs.get("rope_head_dim", 64) != 64
        or kwargs.get("tile_size", 64) != 64
        or any(kwargs.get(k) is not None for k in ("key_dtype", "value_dtype"))
        or any(
            cache is not None
            and (cache.shape[-2:] != (1, width) or cache.dtype != torch.float8_e4m3fn)
            for cache in (ori_kv, cmp_kv)
        )
    ):
        raise NotImplementedError(
            f"expected {width}B E4M3 pages with 64-channel groups and BF16 RoPE"
        )
    rows, extra = _index_rows(q, ori_kv, cmp_kv, kwargs)
    query = q.reshape(-1, 1, *q.shape[-2:]).contiguous()
    # Keep the two page sizes and their physical address spaces independent.
    if quant_mode == 1:
        ori = _mode1_v4_pages(ori_kv, rows)
        cmp = _mode1_v4_pages(cmp_kv, extra) if cmp_kv is not None else None
    else:
        ori = _v4_pages(ori_kv)
        cmp = _v4_pages(cmp_kv) if cmp_kv is not None else None
    return query, ori, rows, cmp, extra


def _pad_heads(query, sink):
    """DeepInfer attention_backend._pad_attention_heads, for one shared KV head."""
    heads = query.shape[-2]
    if heads in (64, 128):
        return query, sink
    extra = (64 if heads < 64 else 128) - heads
    padding = query.new_zeros((*query.shape[:-2], extra, query.shape[-1]))
    query = torch.cat((query, padding), dim=-2)
    if sink is not None:
        sink = torch.cat((sink, sink.new_zeros(extra)))
    return query, sink


def prepare_heads(query, kwargs):
    sink = kwargs.get("sinks")
    if sink is not None:
        if sink.dtype != torch.float32 or sink.shape != (query.shape[-2],):
            raise ValueError("FlashMLA expects one FP32 sink per query head")
        sink = sink.contiguous()
    scale = kwargs.get("softmax_scale")
    if scale is None:
        raise NotImplementedError("MQSMLA comparison requires explicit softmax_scale")
    capability = torch.cuda.get_device_capability(query.device)
    if capability not in ((9, 0), (10, 0), (10, 3)):
        raise NotImplementedError(f"unsupported FlashMLA CUDA capability {capability}")
    with_lse = kwargs.get("return_softmax_lse", False)
    # Keep the original heads for the LSE conversion, before padding for FlashMLA.
    lse_sink = None
    if with_lse and sink is not None and not torch.isneginf(sink).all():
        if not torch.isfinite(sink).all():
            raise NotImplementedError("FlashMLA LSE conversion requires finite sinks")
        lse_sink = sink
    query, sink = _pad_heads(query, sink)
    return query, sink, scale, lse_sink, capability


def prepare_batches(query, original, extra, capability):
    width, extra_width = _index_width(original), _index_width(extra)
    batch_limit = _decode_batch_size(len(query), width, extra_width, capability)
    total = original[0] if extra is None else original[0] + extra[0]
    batches = _decode_batches(query, original, extra, width, extra_width, batch_limit)
    return batches, width, total


def _decode_batches(query, original, extra, width, extra_width, batch_limit):
    lengths = original[0]
    extra_lengths = None if extra is None else extra[0]
    for start in range(0, len(query), batch_limit):
        stop = min(start + batch_limit, len(query))
        rows = slice(start, stop)
        part = query[rows]
        yield (
            part,
            _pack_indices(query, original, start, stop, width),
            lengths[rows],
            _pack_indices(query, extra, start, stop, extra_width),
            None if extra_lengths is None else extra_lengths[rows],
        )
