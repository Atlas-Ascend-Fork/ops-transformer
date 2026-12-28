# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""FlashMLA input preparation for SFA."""

import torch

from .golden import integer_vector, sequence_layout


def _sparse_indices(
    query,
    key,
    indices,
    *,
    layout_query="BSND",
    layout_kv="BSND",
    actual_seq_lengths_query=None,
    actual_seq_lengths_kv=None,
    block_table=None,
    sparse_mode=3,
    sparse_block_size=1,
    attention_mode=0,
    **kwargs,
):
    """Map token IDs into the flattened KV pool. Keep duplicates and row order."""
    if attention_mode != 2 or sparse_block_size != 1 or sparse_mode not in (0, 3):
        raise NotImplementedError(
            "FlashMLA requires token indices, shared KV and sparse mode 0/3"
        )
    if any(
        kwargs.get(name, 2**63 - 1) != 2**63 - 1
        for name in ("pre_tokens", "next_tokens")
    ):
        raise NotImplementedError("finite pre_tokens/next_tokens are unsupported")
    if indices.dtype != torch.int32 or indices.shape[:-1] != (*query.shape[:-2], 1):
        raise ValueError("expected int32 sparse indices for one KV head")
    lengths, starts = sequence_layout(
        query, layout_query, actual_seq_lengths_query, "query"
    )
    if layout_kv == "PA_BSND":
        kv_lengths = integer_vector(actual_seq_lengths_kv, "KV lengths", len(lengths))
        if (
            kv_lengths is None
            or block_table is None
            or key.ndim != 4
            or block_table.ndim != 2
            or block_table.shape[0] != len(lengths)
            or any(
                not 0 <= n <= block_table.shape[1] * key.shape[1] for n in kv_lengths
            )
        ):
            raise ValueError("invalid paged KV lengths or page table")
    else:
        kv_lengths, offsets = sequence_layout(
            key, layout_kv, actual_seq_lengths_kv, "KV", len(lengths)
        )
    pool_size = key.numel() // key.shape[-1]
    if not 0 < pool_size <= torch.iinfo(torch.int32).max or not any(lengths):
        raise NotImplementedError(
            "FlashMLA needs active queries and an int32-addressable KV pool"
        )
    flat = indices.flatten(0, -3).squeeze(1)
    width = min(flat.shape[-1], max(kv_lengths))
    # Hopper processes two 64-token tiles. Inactive query rows have no token IDs.
    aligned = max(1, (width + 127) // 128) * 128
    result = indices.new_full((len(flat), 1, aligned), -1)
    slots = torch.arange(width, device=query.device)
    for b, (start, n, kn) in enumerate(zip(starts, lengths, kv_lengths)):
        if not n or not kn:
            continue
        # The kernel caps the number of index slots per batch, even in mode 0.
        count = min(width, kn)
        ids = flat[start : start + n, :count]
        valid = (ids == -1).cumsum(-1) == 0
        if sparse_mode == 3:
            end = kn - n + torch.arange(1, n + 1, device=query.device)[:, None]
            valid &= slots[:count] < end
        if (valid & ((ids < 0) | (ids >= kn))).any():
            raise ValueError("sparse token outside the effective KV cache")
        if sparse_mode == 3:
            valid &= ids < end
        if kwargs.get("return_softmax_lse", False):
            # Distinguish skipped rows from empty TopK in an active window.
            first = max(0, n - kn) if sparse_mode == 3 else 0
            if not valid[first:].any(dim=-1).all():
                raise NotImplementedError("empty TopK inside a visible SFA window")
        tokens = ids[valid].long()
        if layout_kv == "PA_BSND":
            page = block_table[b, tokens // key.shape[1]].long()
            if ((page < 0) | (page >= len(key))).any():
                raise ValueError("invalid physical KV page")
            tokens = page * key.shape[1] + tokens % key.shape[1]
        else:
            tokens = tokens + offsets[b]
        target = result[start : start + n, 0, :count]
        target[valid] = tokens.int()
    return result


def _flashmla_inputs(query, key, value, sparse_indices, scale_value, **kwargs):
    if query.dtype not in (torch.bfloat16, torch.float16) or (
        not 1 <= query.shape[-2] <= 128 or query.shape[-1] != 512
    ):
        raise NotImplementedError(
            "FlashMLA requires BF16 or FP16, 1-128 query heads and DV=512"
        )
    if (
        key.shape[-2:] != (1, 512)
        or key.dtype != query.dtype
        or (
            value is not None
            and (value.dtype != key.dtype or not torch.equal(key, value))
        )
    ):
        raise NotImplementedError(
            "FlashMLA requires one shared KV head matching Q dtype"
        )
    indices = _sparse_indices(query, key, sparse_indices, **kwargs)
    qr, kr = kwargs.get("query_rope"), kwargs.get("key_rope")
    if qr is not None or kr is not None:
        if (
            qr is None
            or kr is None
            or qr.shape != (*query.shape[:-1], 64)
            or kr.shape != (*key.shape[:-1], 64)
            or qr.dtype != query.dtype
            or kr.dtype != key.dtype
        ):
            raise NotImplementedError(
                "FlashMLA expects a matching pair of RoPE tensors of width 64"
            )
        query = torch.cat((query, qr), dim=-1)
        key = torch.cat((key, kr), dim=-1)
    return query.flatten(0, -3).contiguous(), key.flatten(0, -3).contiguous(), indices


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


def _dense_pages(kv, indices):
    """Give each query its visible KV sequence, preserving order and duplicates."""
    ids = indices[:, 0]
    valid = ids >= 0
    lengths = valid.sum(dim=1, dtype=torch.int32)
    # SM90 dense decode uses 64-token pages, including one for a zero length.
    pages_per_row = max(1, (int(lengths.max().item()) + 63) // 64)
    width = pages_per_row * 64
    pages = kv.new_zeros((len(ids), width, 1, 576))
    visible = torch.arange(width, device=kv.device) < lengths[:, None]
    pages[..., : kv.shape[-1]][visible] = kv.index_select(0, ids[valid].long())
    table = torch.arange(
        len(ids) * pages_per_row, device=kv.device, dtype=torch.int32
    ).view(len(ids), pages_per_row)
    return pages.view(-1, 64, 1, 576), table, lengths


def prepare_dense_query(q, indices):
    # FlashMLA's SM90 dense kernel requires D=576. Zero-extend both operands
    # for D=512 without changing the input scale or the 512 value channels.
    if q.shape[-1] == 512:
        q = torch.nn.functional.pad(q, (0, 64))
    # Bound replicated KV storage to about 144 MiB per call, or one long row.
    # Never split a single softmax or combine partial attention results.
    batch_size = max(1, 131072 // indices.shape[-1])
    return q, batch_size


def dense_batch(q, kv, indices, rows):
    part = q[rows].unsqueeze(1)
    cache, table, lengths = _dense_pages(kv, indices[rows])
    return part, cache, table, lengths


def prepare_inputs(query, key, value, sparse_indices, scale_value, **kwargs):
    sink = kwargs.get("sinks")
    if sink is not None and (
        sink.dtype != torch.float32 or sink.shape != (query.shape[-2],)
    ):
        raise ValueError("FlashMLA requires a per-head FP32 sink")
    # Reject unsupported dense requests before materializing the sparse index pool.
    with_stats = kwargs.get("return_softmax_lse", False)
    if query.dtype == torch.float16:
        if sink is not None and not torch.isneginf(sink).all():
            raise NotImplementedError("FlashMLA dense decode has no attention sink")
        if with_stats:
            raise NotImplementedError("FlashMLA dense decode lacks softmax max/sum")
        if torch.cuda.get_device_capability(query.device) != (9, 0):
            raise NotImplementedError("FlashMLA FP16 dense decode requires SM90a")
    q, kv, indices = _flashmla_inputs(
        query, key, value, sparse_indices, scale_value, **kwargs
    )
    if query.dtype == torch.float16:
        return q, kv, indices, None
    if with_stats and sink is not None and not torch.isfinite(sink).all():
        raise NotImplementedError("FlashMLA statistics require finite sinks")
    capability = torch.cuda.get_device_capability(query.device)
    if capability not in ((9, 0), (10, 0), (10, 3)):
        raise NotImplementedError(
            f"FlashMLA sparse prefill does not support CUDA capability {capability}"
        )
    q, padded_sink = _pad_heads(q, sink)
    if padded_sink is not None:
        padded_sink = padded_sink.contiguous()
    return q, kv, indices, padded_sink
