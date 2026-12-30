# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Input validation for the packed sparse flash attention DSL entry."""

import math
from dataclasses import dataclass
from typing import Any

import torch


N2 = 1  # KV heads.
PACKED_DIM = 576
PACKED_OUTPUT_DIM = 512
SUPPORTED_QUERY_HEADS = (64, 96, 128)
_TENSOR_RANK_2D = 2
_PA_BLOCK_ALIGNMENT = 16
_MAX_PA_BLOCK_SIZE = 1024
_INT64_MAX = (1 << 63) - 1


def _tensor_metadata(tensor):
    if tensor is None:
        return "None"
    if not isinstance(tensor, torch.Tensor):
        return type(tensor).__name__
    return f"shape={tuple(tensor.shape)}, dtype={tensor.dtype}, device={tensor.device}"


def _require_contiguous(name, tensor):
    if tensor is not None and not tensor.is_contiguous():
        raise ValueError(
            f"{name[:1].upper()}{name[1:]} must be contiguous, got shape={tuple(tensor.shape)}, strides={tensor.stride()}"
        )


def _validate_dsl_contract(query, key, value, layout_kv, attention_mode):
    """Validate packed tensor metadata and attributes used by eager and Meta."""
    dtype_error = (
        "Packed DSL requires matching FP16/BF16 query and key dtypes, "
        f"got query.dtype={query.dtype}, key.dtype={key.dtype}"
    )
    if query.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(dtype_error)
    if key.dtype != query.dtype:
        raise ValueError(dtype_error)
    _require_contiguous("query", query)
    if tuple(key.shape[-2:]) != (N2, PACKED_DIM):
        raise ValueError(
            "Packed DSL requires one KV head and "
            f"{PACKED_DIM}-dimensional key (key.shape[-2:] must be ({N2}, {PACKED_DIM})), "
            f"got {tuple(key.shape[-2:])}"
        )
    if attention_mode != 2:
        raise ValueError(f"Attention_mode only supports 2, got {attention_mode}")
    if layout_kv == "PA_BSND":
        block_size = key.shape[1]
        if not 0 < block_size <= _MAX_PA_BLOCK_SIZE or block_size % _PA_BLOCK_ALIGNMENT:
            raise ValueError(
                f"PA block size key.shape[1] must be a multiple of {_PA_BLOCK_ALIGNMENT} "
                f"in {_PA_BLOCK_ALIGNMENT}..{_MAX_PA_BLOCK_SIZE}, got {block_size}"
            )
    # A5 ASC accepts independent Value storage and uses Key's first 512 channels
    # for MM2. The packed DSL keeps the same 576-channel shape for Q, K and V.
    if value is not None:
        value_matches_key = (
            value.shape == key.shape
            and value.dtype == key.dtype
            and value.device == key.device
        )
        if not value_matches_key:
            raise ValueError(
                f"Value must match key's shape, dtype and device with {PACKED_DIM} channels: "
                f"expected {_tensor_metadata(key)}, got {_tensor_metadata(value)}"
            )


def _validate_pa_side(key, block_table):
    if not isinstance(block_table, torch.Tensor):
        raise TypeError(
            f"Block_table must be a torch.Tensor, got {_tensor_metadata(block_table)}"
        )
    if key.shape[0] <= 0:
        raise ValueError(f"PA key.shape[0] must be positive, got {key.shape[0]}")
    block_table_error = (
        "The block_table must be a torch.int32 tensor with shape [batch, num_blocks] "
        "and both dimensions greater than 0, "
        f"got {_tensor_metadata(block_table)}"
    )
    if block_table.dtype != torch.int32:
        raise ValueError(block_table_error)
    if block_table.dim() != _TENSOR_RANK_2D:
        raise ValueError(block_table_error)
    if block_table.shape[0] <= 0:
        raise ValueError(block_table_error)
    if block_table.shape[1] <= 0:
        raise ValueError(block_table_error)
    # Key rank, dtype, head count and page size are checked before this helper.
    # Work in Key elements because the byte view is created only after validation.
    row_elements = key.shape[-1]
    token_elements = N2 * row_elements
    strides = key.stride()
    if strides[1:] != (token_elements, row_elements, 1):
        raise ValueError(
            "Key page dimensions must be contiguous: "
            f"expected key.stride()[1:]=({token_elements}, {row_elements}, 1), got {strides[1:]} "
            f"(full strides {strides})"
        )
    page_elements = key.shape[1] * token_elements
    if strides[0] < page_elements:
        raise ValueError(
            f"Key page stride must be at least {page_elements} elements "
            f"(positive, non-overlapping pages), got key.stride(0)={strides[0]}"
        )
    if strides[0] % token_elements:
        raise ValueError(
            f"Key page stride must be a multiple of {token_elements} elements, "
            f"got key.stride(0)={strides[0]}"
        )
    page_pitch = strides[0] // token_elements
    if page_pitch >= 1 << 32:
        raise ValueError(f"Key page pitch must fit uint32, got {page_pitch} tokens")
    _require_contiguous("block_table", block_table)


def _validate_indices(sparse_indices, expected_prefix):
    if (
        not isinstance(sparse_indices, torch.Tensor)
        or sparse_indices.dtype != torch.int32
    ):
        raise ValueError(
            f"Sparse_indices must be an int32 torch.Tensor, got {_tensor_metadata(sparse_indices)}"
        )
    if sparse_indices.numel() == 0:
        raise ValueError(
            f"The shape size of sparse_indices should be greater than 0, got shape={tuple(sparse_indices.shape)}"
        )
    if sparse_indices.shape[:-1] != expected_prefix:
        raise ValueError(
            f"Invalid sparse_indices shape: expected prefix {tuple(expected_prefix)} "
            f"followed by an index dimension, got shape={tuple(sparse_indices.shape)}"
        )
    _require_contiguous("sparse_indices", sparse_indices)


@dataclass(frozen=True)
class SfaInputInfo:
    is_pa: bool
    num_query_heads: int
    device: Any
    batch_size: int
    query_s1: int
    kv_s2: int
    total_query_rows: int


def _validate_static_inputs(
    layout_query, layout_kv, sparse_block_size, sparse_mode, pre_tokens, next_tokens,
    scale_value,
):  # fmt: skip
    if (layout_query, layout_kv) not in {
        ("BSND", "PA_BSND"),
        ("TND", "PA_BSND"),
        ("BSND", "BSND"),
        ("TND", "TND"),
    }:
        raise ValueError(
            "Layout_query must be BSND or TND and layout_kv must match layout_query or be PA_BSND, "
            f"got layout_query={layout_query!r}, layout_kv={layout_kv!r}"
        )
    if sparse_block_size != 1:
        raise ValueError(f"Sparse_block_size must be 1, got {sparse_block_size}")
    if sparse_mode not in (0, 3):
        raise ValueError(f"Sparse_mode must be 0 or 3, got {sparse_mode}")
    if pre_tokens != _INT64_MAX:
        raise ValueError(
            f"Pre_tokens must be INT64_MAX ({_INT64_MAX}), got {pre_tokens}"
        )
    if next_tokens != _INT64_MAX:
        raise ValueError(
            f"Next_tokens must be INT64_MAX ({_INT64_MAX}), got {next_tokens}"
        )
    if not math.isfinite(scale_value) or scale_value <= 0:
        raise ValueError(f"Scale_value must be finite and positive, got {scale_value}")
    return layout_kv == "PA_BSND"


def _validate_query_key(
    query, key, value, layout_query, layout_kv, query_rope, key_rope, attention_mode,
):  # fmt: skip
    query_rank = 4 if layout_query == "BSND" else 3
    if query.ndim != query_rank or query.shape[-1] != PACKED_DIM:
        raise ValueError(
            f"Query requires its layout rank ({query_rank} for {layout_query}) and {PACKED_DIM} packed dimensions, "
            f"got shape={tuple(query.shape)}"
        )
    num_query_heads = query.shape[-2]
    if num_query_heads not in SUPPORTED_QUERY_HEADS:
        supported = f"{SUPPORTED_QUERY_HEADS[0]}, {SUPPORTED_QUERY_HEADS[1]} or {SUPPORTED_QUERY_HEADS[2]}"
        raise ValueError(f"Query.shape[-2] must be {supported}, got {num_query_heads}")
    if query.numel() == 0:
        raise ValueError(
            f"The shape size of query should be greater than 0, got shape={tuple(query.shape)}"
        )
    if query_rope is not None:
        raise ValueError(
            f"Query_rope must be None for packed query, got {_tensor_metadata(query_rope)}"
        )
    key_rank = 4 if layout_kv != "TND" else 3
    if key.ndim != key_rank:
        raise ValueError(
            f"Key rank must be {key_rank} for {layout_kv}, got shape={tuple(key.shape)}"
        )
    if key_rope is not None:
        raise ValueError(
            f"Key_rope must be None for packed key, got {_tensor_metadata(key_rope)}"
        )
    _validate_dsl_contract(query, key, value, layout_kv, attention_mode)
    return num_query_heads, query.device


def _validate_batch_inputs(
    query, key, block_table, actual_seq_lengths_query, actual_seq_lengths_kv, layout_query,
    layout_kv, is_pa,
):  # fmt: skip
    if is_pa:
        _validate_pa_side(key, block_table)
        batch_size = block_table.shape[0]
    else:
        if block_table is not None:
            raise ValueError(
                f"Block_table must be None for continuous KV, got {_tensor_metadata(block_table)}"
            )
        if not key.is_contiguous() or key.numel() == 0:
            raise ValueError(
                "Continuous KV requires a contiguous key (last stride 1) with a shape size greater than 0, "
                f"got shape={tuple(key.shape)}, strides={key.stride()}"
            )
        if layout_kv == "BSND":
            batch_size = key.shape[0]
        else:
            if actual_seq_lengths_query is None or actual_seq_lengths_kv is None:
                raise ValueError(
                    "TND requires cumulative actual_seq_lengths_query and actual_seq_lengths_kv "
                    f"as int32[B] tensors, got actual_seq_lengths_query={_tensor_metadata(actual_seq_lengths_query)}, "
                    f"actual_seq_lengths_kv={_tensor_metadata(actual_seq_lengths_kv)}"
                )
            if actual_seq_lengths_query.ndim != 1:
                raise ValueError(
                    "Actual_seq_lengths_query must be a rank-1 int32[B] tensor, "
                    f"got {_tensor_metadata(actual_seq_lengths_query)}"
                )
            batch_size = actual_seq_lengths_query.shape[0]
    if batch_size <= 0:
        raise ValueError(f"Batch count must be positive, got {batch_size}")
    return batch_size


def _validate_lengths_and_devices(
    query, key, value, sparse_indices, block_table, sinks, actual_seq_lengths_query,
    actual_seq_lengths_kv, batch_size, num_query_heads, device, layout_query, layout_kv, is_pa,
):  # fmt: skip
    query_s1 = query.shape[1] if layout_query == "BSND" else 0
    kv_s2 = key.shape[1] if layout_kv == "BSND" else 0
    if layout_query == "BSND" and query.shape[0] != batch_size:
        batch_source = "block_table" if is_pa else "key"
        raise ValueError(
            f"BSND query.shape[0] must match {batch_source}.shape[0]={batch_size}, "
            f"got {query.shape[0]}"
        )
    total_query_rows = query.numel() // (num_query_heads * PACKED_DIM)
    _validate_indices(sparse_indices, query.shape[:-2] + (N2,))
    if is_pa and actual_seq_lengths_kv is None:
        raise ValueError(
            "PA requires actual_seq_lengths_kv as an int32[B] tensor, got None"
        )
    if layout_query == "TND" and actual_seq_lengths_query is None:
        raise ValueError(
            "TND requires actual_seq_lengths_query as a cumulative int32[B] tensor, got None"
        )
    for name, lengths in (
        ("actual_seq_lengths_query", actual_seq_lengths_query),
        ("actual_seq_lengths_kv", actual_seq_lengths_kv),
    ):
        if lengths is not None:
            lengths_match_expected = (
                lengths.dtype == torch.int32
                and tuple(lengths.shape) == (batch_size,)
                and lengths.device == device
            )
            if not lengths_match_expected:
                raise ValueError(
                    f"{name[:1].upper()}{name[1:]} must have shape=({batch_size},), dtype=torch.int32, device={device}, "
                    f"got {_tensor_metadata(lengths)}"
                )
            _require_contiguous(name, lengths)
    if sinks is not None and (
        sinks.dtype != torch.float32 or tuple(sinks.shape) != (num_query_heads,)
    ):
        raise ValueError(
            f"Sinks must have shape=({num_query_heads},), dtype=torch.float32, got {_tensor_metadata(sinks)}"
        )
    _require_contiguous("sinks", sinks)
    for name, tensor in (
        ("key", key),
        ("value", value),
        ("sparse_indices", sparse_indices),
        ("block_table", block_table),
        ("sinks", sinks),
    ):
        if tensor is not None and tensor.device != device:
            raise ValueError(
                f"{name[:1].upper()}{name[1:]}.device must match query.device={device}, got {tensor.device}"
            )
    return query_s1, kv_s2, total_query_rows


def _validate_inputs(
    query, key, value, sparse_indices, scale_value, *, block_table, actual_seq_lengths_query,
    actual_seq_lengths_kv, query_rope, key_rope, sinks, sparse_block_size, layout_query,
    layout_kv, sparse_mode, pre_tokens, next_tokens, attention_mode,
):  # fmt: skip
    """Validate packed inputs and return the launch dimensions."""
    is_pa = _validate_static_inputs(
        layout_query,
        layout_kv,
        sparse_block_size,
        sparse_mode,
        pre_tokens,
        next_tokens,
        scale_value,
    )
    num_query_heads, device = _validate_query_key(
        query,
        key,
        value,
        layout_query,
        layout_kv,
        query_rope,
        key_rope,
        attention_mode,
    )
    batch_size = _validate_batch_inputs(
        query,
        key,
        block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        layout_query,
        layout_kv,
        is_pa,
    )
    query_s1, kv_s2, total_query_rows = _validate_lengths_and_devices(
        query,
        key,
        value,
        sparse_indices,
        block_table,
        sinks,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        batch_size,
        num_query_heads,
        device,
        layout_query,
        layout_kv,
        is_pa,
    )
    return SfaInputInfo(
        is_pa,
        num_query_heads,
        device,
        batch_size,
        query_s1,
        kv_s2,
        total_query_rows,
    )
