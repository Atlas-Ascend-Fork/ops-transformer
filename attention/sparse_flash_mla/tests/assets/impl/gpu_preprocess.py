# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""FlashMLA input preparation for SMLA."""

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
    # Leave padding queries with no indices. Build in bounded chunks, avoiding
    # a host synchronization and separate page lookup for every Q token.
    counts = q.new_zeros((math.prod(q.shape[:-2]),), dtype=torch.int32)
    chunks = []
    for b, (start, n, kn) in enumerate(zip(starts, qlens, klens)):
        if not n or not kn:
            continue
        left, right = _row_windows(side, kn, n, mask, b, inputs, q.device)
        if sparse is None:
            width = int((right - left).max().item())
        else:
            width = min(kn, sparse.shape[-1])
        if width <= 0:
            continue
        physical = None
        if sparse is not None and address == 2:
            physical = table[b, : (kn + page_size - 1) // page_size].long()
        slots = torch.arange(width, device=q.device)
        # Bound the temporary masks to about one million entries per chunk.
        step = max(1, (1 << 20) // width)
        for i in range(0, n, step):
            end = min(i + step, n)
            span = slice(start + i, start + end)
            lo, hi = left[i:end, None], right[i:end, None]
            if sparse is None:
                ids = lo + slots
                tokens = ids[ids < hi]
                counts[span] = (hi - lo).flatten()
            else:
                limit = None if limits is None else limits[span]
                if limit is not None and (limit < 0).any():
                    raise ValueError("negative TopK length")
                tokens, valid_counts = _filter_topk(
                    sparse[span, :width], slots, lo, hi, limit, kn, physical, page_size
                )
                counts[span] = valid_counts
            if paged:
                pages = table[b, tokens // page_size].long()
                if ((pages < 0) | (pages >= len(cache))).any():
                    raise ValueError("invalid active KV page")
                tokens = pages * page_size + tokens % page_size
            else:
                tokens = tokens + offsets[b]
            chunks.append((span, tokens.int()))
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


def _slice_rows(rows, start, stop):
    """Clip physical chunks at Q boundaries without reapplying a sequence mask."""
    counts, chunks = rows
    if start == 0 and stop == len(counts):
        return rows
    result = []
    for span, tokens in chunks:
        left, right = max(start, span.start), min(stop, span.stop)
        if left >= right:
            continue
        if left > span.start:
            tokens = tokens[int(counts[span.start : left].sum()) :]
        if right < span.stop:
            tokens = tokens[: int(counts[left:right].sum())]
        result.append((slice(left - start, right - start), tokens))
    return counts[start:stop], result


def _pack_indices(rows, extra, offset, width):
    """Pack ORI then CMP into a single valid prefix for each query."""
    lengths, chunks = rows
    total = lengths if extra is None else lengths + extra[0]
    aligned = ((width + 127) // 128) * 128
    indices = lengths.new_full((len(total), 1, aligned), -1)
    slots = torch.arange(width, device=lengths.device)
    for span, tokens in chunks:
        indices[span, 0, :width].masked_scatter_(slots < lengths[span, None], tokens)
    if extra is not None:
        for span, tokens in extra[1]:
            take = (slots >= lengths[span, None]) & (slots < total[span, None])
            indices[span, 0, :width].masked_scatter_(take, tokens + offset)
    return indices


def _prefill_batch_size(n, width):
    # FlashMLA SM90 and SM100 compute row * indices.stride(0) as signed int.
    # Only split overflowing inputs. Bound each temporary int32 matrix to 1 GiB.
    stride = ((width + 127) // 128) * 128
    if stride > 2**31 - 1:
        raise NotImplementedError("FlashMLA requires int32 index strides")
    if (n - 1) * stride <= 2**31 - 1:
        return n
    return max(1, (1 << 28) // stride)


def prefill_batches(q, *, ori_kv=None, cmp_kv=None, **kwargs):
    if ori_kv is None or any(
        cache is not None
        and (cache.dtype != torch.bfloat16 or cache.shape[-2:] != (1, 512))
        for cache in (ori_kv, cmp_kv)
    ):
        raise NotImplementedError("FlashMLA requires a single shared BF16 KV head")
    rows, extra = _index_rows(q, ori_kv, cmp_kv, kwargs)
    query = q.flatten(0, -3).contiguous()
    kv = ori_kv.reshape(-1, 1, 512).contiguous()
    offset = len(kv)
    if cmp_kv is not None:
        cmp = cmp_kv.reshape(-1, 1, 512)
        if offset + len(cmp) > 2**31 - 1:
            raise NotImplementedError("combined pool exceeds int32 addressing")
        kv = torch.cat((kv, cmp))

    lengths = rows[0] if extra is None else rows[0] + extra[0]
    # Use the original batch width even if a slice has shorter rows. SM100
    # selects a different kernel for small TopK.
    width = max(1, int(lengths.max().item()))
    step = _prefill_batch_size(len(query), width)
    for start in range(0, len(query), step):
        stop = min(start + step, len(query))
        ids = _pack_indices(
            _slice_rows(rows, start, stop),
            None if extra is None else _slice_rows(extra, start, stop),
            offset,
            width,
        )
        if stop == len(query):
            del rows, extra
        yield query[start:stop], kv, ids
        del ids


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


def prepare_prefill(q, indices, kwargs):
    sink = kwargs.get("sinks")
    if sink is not None:
        if sink.dtype != torch.float32 or sink.shape != (q.shape[-2],):
            raise ValueError("FlashMLA expects one FP32 sink per query head")
        sink = sink.contiguous()
    scale = kwargs.get("softmax_scale", 1.0)
    capability = torch.cuda.get_device_capability(q.device)
    if capability not in ((9, 0), (10, 0), (10, 3)):
        raise NotImplementedError(f"unsupported FlashMLA CUDA capability {capability}")
    with_lse = kwargs.get("return_softmax_lse", False)
    # Keep the original heads for the LSE conversion, before padding for FlashMLA.
    lse_sink = None
    if with_lse and sink is not None and not torch.isneginf(sink).all():
        if not torch.isfinite(sink).all():
            raise NotImplementedError("FlashMLA LSE conversion requires finite sinks")
        lse_sink = sink
    lengths = (indices >= 0).sum((1, 2), dtype=torch.int32)
    query, sink = _pad_heads(q, sink)
    return query, sink, scale, lengths, lse_sink
