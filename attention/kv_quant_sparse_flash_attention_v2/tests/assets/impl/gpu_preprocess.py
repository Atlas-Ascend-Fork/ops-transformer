# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FlashMLA input preparation for QSFAV2."""

import torch

from .golden import integer_vector


def _sequence_layout(tensor, layout, lengths, name, batch=None):
    values = integer_vector(lengths, name)
    if layout == "BSND":
        if tensor.ndim != 4 or (batch is not None and tensor.shape[0] != batch):
            raise ValueError(f"{name} BSND shape mismatch")
        values = [tensor.shape[1]] * tensor.shape[0] if values is None else values
        if len(values) != tensor.shape[0] or any(
            x < 0 or x > tensor.shape[1] for x in values
        ):
            raise ValueError(f"{name} lengths exceed BSND capacity")
        return values, [b * tensor.shape[1] for b in range(tensor.shape[0])]
    if layout != "TND" or tensor.ndim != 3 or values is None:
        raise ValueError(f"{name} TND requires cumulative lengths")
    if (
        not values
        or values[-1] != tensor.shape[0]
        or (batch is not None and len(values) != batch)
    ):
        raise ValueError(f"{name} cumulative lengths must span the tensor")
    starts = [0] + values[:-1]
    sizes = [end - start for start, end in zip(starts, values)]
    if any(x < 0 for x in sizes):
        raise ValueError(f"{name} cumulative lengths must be nondecreasing")
    return sizes, starts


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
    lengths, starts = _sequence_layout(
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
        kv_lengths, offsets = _sequence_layout(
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
        # Keep rejecting an empty selection inside an active window.
        if kwargs.get("return_softmax_lse", False):
            first = max(0, n - kn) if sparse_mode == 3 else 0
            if not valid[first:].any(dim=-1).all():
                raise NotImplementedError("empty TopK inside a visible QSFAV2 window")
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


def _flashmla_inputs(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    key_quant_mode,
    value_quant_mode,
    **kwargs,
):
    """Preserve all 656 bytes per token, including the original FP32 scales."""
    if (
        query.dtype != torch.bfloat16
        or (not 1 <= query.shape[-2] <= 128 or query.shape[-1] != 576)
        or (key_quant_mode, value_quant_mode) != (2, 2)
        or kwargs.get("quant_scale_repo_mode", 1) != 1
        or kwargs.get("tile_size", 128) != 128
        or kwargs.get("rope_head_dim", 64) != 64
        or any(
            kwargs.get(k) is not None
            for k in (
                "key_dequant_scale",
                "value_dequant_scale",
                "key_dtype",
                "value_dtype",
            )
        )
    ):
        raise NotImplementedError(
            "FlashMLA V3.2 requires BF16 D576 Q and packed per-128 scales"
        )
    if (
        key.dtype != torch.float8_e4m3fn
        or key.shape[-2:] != (1, 656)
        or value is None
        or value.dtype != key.dtype
        or not torch.equal(key.view(torch.uint8), value.view(torch.uint8))
    ):
        raise NotImplementedError("FlashMLA requires byte-identical 656-byte E4M3 KV")
    indices = _sparse_indices(query, key, sparse_indices, **kwargs)
    if kwargs.get("return_softmax_lse", False):
        # Check after masking and page mapping, before copying the full cache.
        # Even two identical IDs count twice in the normalization.
        visible = (indices >= 0).sum(dim=-1)
        if (visible > 1).any():
            raise NotImplementedError(
                "FlashMLA decode LSE alone cannot determine max/sum for multiple visible KV"
            )
    # CANN stores [512 E4M3, 64 BF16 RoPE, 4 FP32 scales].
    # FlashMLA V3.2 stores [512 E4M3, 4 FP32 scales, 64 BF16 RoPE].
    # Move whole byte ranges. Never re-quantize KV or round the scales here.
    raw = key.contiguous().view(torch.uint8)
    cache = torch.cat((raw[..., :512], raw[..., 640:], raw[..., 512:640]), dim=-1)
    if cache.ndim == 3:
        cache = cache.unsqueeze(0)
    # Physical offsets already include the batch or page base. This also
    # represents variable-length TND as one query per request.
    q = query.reshape(-1, 1, *query.shape[-2:]).contiguous()
    return q, cache, indices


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


def prepare_inputs(query, key, value, sparse_indices, scale_value, **kwargs):
    q, kv, indices = _flashmla_inputs(
        query, key, value, sparse_indices, scale_value, **kwargs
    )
    sink = kwargs.get("sinks")
    if sink is not None and (
        sink.dtype != torch.float32 or sink.shape != (q.shape[-2],)
    ):
        raise ValueError("FlashMLA requires a per-head FP32 sink")
    with_stats = kwargs.get("return_softmax_lse", False)
    if with_stats and sink is not None and not torch.isfinite(sink).all():
        raise NotImplementedError("FlashMLA statistics require finite sinks")
    capability = torch.cuda.get_device_capability(query.device)
    if capability not in ((9, 0), (10, 0), (10, 3)):
        raise NotImplementedError(
            f"FlashMLA V3.2 sparse decode does not support CUDA capability {capability}"
        )
    q, padded_sink = _pad_heads(q, sink)
    if padded_sink is not None:
        padded_sink = padded_sink.contiguous()
    return q, kv, indices, padded_sink, capability


def decode_batches(q, indices, capability):
    # FlashMLA split-KV scheduling uses (5 * batch + 1) int32s
    # in one block (227 KiB). Each row already has absolute KV indices.
    # Without split-KV, SM100 uses the request count as grid.y.
    split_kv = capability == (9, 0) or indices.shape[-1] > 640
    batch_limit = (227 * 1024 // 4 - 1) // 5 if split_kv else 65_535
    for start in range(0, len(q), batch_limit):
        rows = slice(start, start + batch_limit)
        yield q[rows], indices[rows]
