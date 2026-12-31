#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""TTK TestSpec for the KeyPool three-party cross-check (NPU / CPU golden / GPU third party).

The reference computation is a port of the ST asset
``tests/st/aclnnKeyPool/executor_aclnnKeyPool.py::golden`` (the ATK ST reference of key_pool).
Only torch/numpy are imported at module level so that the remote xpu_server can import this
file after the client syncs it.
"""

import numpy
import torch

__spec__ = {
    "key_pool": "KeyPoolTestSpec",
    "aclnnKeyPool": "AclnnKeyPoolTestSpec",
    "cann_ops_transformer.key_pool": "TorchKeyPoolTestSpec",
}

CROSS_CHECK_LEVEL = "L1"


def _compute_dtype(*tensors):
    if any(item is not None and item.dtype == torch.float64 for item in tensors):
        return torch.float64
    return torch.float32


def _project(chunk, wk, gate_weight, norm_weight, norm_bias, norm_eps, compute_dtype):
    """K / gate projection rounded to the activation dtype, then optional LayerNorm."""
    hidden_dtype = chunk.dtype
    key = (
        (chunk.to(compute_dtype) @ wk.to(compute_dtype).T)
        .to(hidden_dtype)
        .to(compute_dtype)
    )
    gate = (
        (chunk.to(compute_dtype) @ gate_weight.to(compute_dtype).T)
        .to(hidden_dtype)
        .to(compute_dtype)
    )
    if norm_weight is not None:
        mean = key.mean(dim=-1, keepdim=True)
        variance = (key - mean).square().mean(dim=-1, keepdim=True)
        key = (key - mean) / torch.sqrt(variance + norm_eps)
        key = key * norm_weight.to(compute_dtype) + norm_bias.to(compute_dtype)
    return key, gate


def key_pool_reference(
    hidden_states,
    wk,
    gate_weight,
    ape,
    state_cache,
    cache_block_table,
    start_pos,
    norm_weight=None,
    norm_bias=None,
    cos=None,
    sin=None,
    cu_seqlens=None,
    seqused=None,
    *,
    cmp_ratio=4,
    norm_eps=1e-6,
    rotary_mode=1,
    state_cache_stride_dim0=0,
    **kwargs,
):
    """Project, optionally normalize, pool complete groups and update the tail state.

    Returns ``(pooled_key, updated_state_cache)``. ``state_cache`` itself is not modified:
    the update lands on a clone. Rows of ``pooled_key`` outside the valid compression
    result stay zero.
    """
    compute_dtype = _compute_dtype(
        hidden_states, wk, gate_weight, ape, state_cache, norm_weight, norm_bias
    )
    cache = state_cache.to(compute_dtype).clone()
    ape = ape.to(compute_dtype)
    batch = cache_block_table.shape[0]
    ratio, d = cmp_ratio, wk.shape[0]
    if hidden_states.ndim == 3:
        chunks = list(hidden_states.unbind(0))
        capacity = (hidden_states.shape[1] + ratio - 1) // ratio
        shape = (batch, capacity, d)
    else:
        ends = cu_seqlens.tolist()
        chunks = [hidden_states[ends[b] : ends[b + 1]] for b in range(batch)]
        capacity = min(hidden_states.shape[0], hidden_states.shape[0] // ratio + batch)
        shape = (capacity, d)
    pooled = torch.zeros(shape, dtype=hidden_states.dtype, device=hidden_states.device)
    output_offset = 0
    for b, chunk in enumerate(chunks):
        key, gate = _project(
            chunk, wk, gate_weight, norm_weight, norm_bias, norm_eps, compute_dtype
        )
        start = int(start_pos[b])
        end = start + chunk.shape[0]
        first = start // ratio
        count = end // ratio - first
        for group in range(first, end // ratio):
            keys, gates = [], []
            for r in range(ratio):
                position = group * ratio + r
                if position >= start:
                    keys.append(key[position - start])
                    gates.append(gate[position - start])
                else:
                    logical, offset = divmod(position, cache.shape[1])
                    physical = int(cache_block_table[b, logical])
                    keys.append(cache[physical, offset, :d])
                    gates.append(cache[physical, offset, d:])
            probability = (torch.stack(gates) + ape).softmax(dim=0)
            probability = probability.to(hidden_states.dtype).to(compute_dtype)
            index = (
                (b, group - first)
                if hidden_states.ndim == 3
                else output_offset + group - first
            )
            pooled[index] = (
                (probability * torch.stack(keys)).sum(dim=0).to(hidden_states.dtype)
            )
        # Only the unfinished compression group is written back to stateCacheRef.
        for position in range(max(start, end - end % ratio), end):
            logical, offset = divmod(position, cache.shape[1])
            physical = int(cache_block_table[b, logical])
            cache[physical, offset, :d] = key[position - start]
            cache[physical, offset, d:] = gate[position - start]
        output_offset += count
    return pooled, cache


def key_pool_reference_vectorized(
    hidden_states,
    wk,
    gate_weight,
    ape,
    state_cache,
    cache_block_table,
    start_pos,
    norm_weight=None,
    norm_bias=None,
    cos=None,
    sin=None,
    cu_seqlens=None,
    seqused=None,
    *,
    cmp_ratio=4,
    norm_eps=1e-6,
    **kwargs,
):
    """Same computation as :func:`key_pool_reference` with the per-group Python loops removed.

    Used as the third-party implementation on the remote GPU: the loop form launches
    hundreds of thousands of tiny kernels for large token counts and small ``cmp_ratio``,
    which keeps the single-device XPU server busy for minutes per request.
    """
    compute_dtype = _compute_dtype(
        hidden_states, wk, gate_weight, ape, state_cache, norm_weight, norm_bias
    )
    hidden_dtype = hidden_states.dtype
    device = hidden_states.device
    cache = state_cache.to(compute_dtype).clone()
    ape = ape.to(compute_dtype)
    batch, block_size = cache_block_table.shape[0], cache.shape[1]
    ratio, d = cmp_ratio, wk.shape[0]
    if hidden_states.ndim == 3:
        lengths = [hidden_states.shape[1]] * batch
        chunks = list(hidden_states.unbind(0))
        capacity = (hidden_states.shape[1] + ratio - 1) // ratio
        shape = (batch, capacity, d)
    else:
        ends = cu_seqlens.tolist()
        lengths = [ends[b + 1] - ends[b] for b in range(batch)]
        chunks = [hidden_states[ends[b] : ends[b + 1]] for b in range(batch)]
        capacity = min(hidden_states.shape[0], hidden_states.shape[0] // ratio + batch)
        shape = (capacity, d)
    pooled = torch.zeros(shape, dtype=hidden_dtype, device=device)
    table = cache_block_table.to(torch.long)
    output_offset = 0
    for b, chunk in enumerate(chunks):
        key, gate = _project(
            chunk, wk, gate_weight, norm_weight, norm_bias, norm_eps, compute_dtype
        )
        start = int(start_pos[b])
        end = start + chunk.shape[0]
        first = start // ratio
        count = end // ratio - first
        if count > 0:
            # (count, ratio) logical positions of every element of the completed groups.
            positions = (first + torch.arange(count, device=device))[
                :, None
            ] * ratio + torch.arange(ratio, device=device)
            current = positions >= start
            index = (positions - start).clamp(min=0, max=max(chunk.shape[0] - 1, 0))
            keys, gates = key[index], gate[index]
            if not bool(current.all()):
                logical = positions.clamp(max=table.shape[1] * block_size - 1)
                history = cache[table[b, logical // block_size], logical % block_size]
                current = current[..., None]
                keys = torch.where(current, keys, history[..., :d])
                gates = torch.where(current, gates, history[..., d:])
            probability = (gates + ape.unsqueeze(0)).softmax(dim=1)
            probability = probability.to(hidden_dtype).to(compute_dtype)
            rows = (probability * keys).sum(dim=1).to(hidden_dtype)
            if hidden_states.ndim == 3:
                pooled[b, :count] = rows
            else:
                pooled[output_offset : output_offset + count] = rows
        # Only the unfinished compression group is written back to stateCacheRef.
        tail_start = max(start, end - end % ratio)
        if end > tail_start:
            positions = torch.arange(tail_start, end, device=device)
            index = (positions - start).clamp(min=0, max=max(chunk.shape[0] - 1, 0))
            targets = (
                table[
                    b,
                    positions.clamp(max=table.shape[1] * block_size - 1) // block_size,
                ],
                positions % block_size,
            )
            cache[targets[0], targets[1], :d] = key[index]
            cache[targets[0], targets[1], d:] = gate[index]
        output_offset += count
    return pooled, cache


_INPUT_ALIASES = {
    "hidden_states": ("hidden_states", "hiddenStates"),
    "wk": ("wk",),
    "gate_weight": ("gate_weight", "gateWeight"),
    "ape": ("ape",),
    "state_cache": ("state_cache", "stateCacheRef", "stateCache"),
    "cache_block_table": ("cache_block_table", "cacheBlockTable"),
    "start_pos": ("start_pos", "startPos"),
    "norm_weight": ("norm_weight", "normWeightOptional", "normWeight"),
    "norm_bias": ("norm_bias", "normBiasOptional", "normBias"),
    "cos": ("cos", "cosOptional"),
    "sin": ("sin", "sinOptional"),
    "cu_seqlens": ("cu_seqlens", "cuSeqlensOptional", "cuSeqlens"),
    "seqused": ("seqused", "sequsedOptional"),
}
_ATTRIBUTE_ALIASES = {
    "cmp_ratio": ("cmp_ratio", "cmpRatio"),
    "norm_eps": ("norm_eps", "normEps"),
    "rotary_mode": ("rotary_mode", "rotaryMode"),
}
_OPTIONAL_INPUTS = ("norm_weight", "norm_bias", "cos", "sin", "cu_seqlens", "seqused")


def _reference_from_bound(*args, **kwargs):
    """Call the reference with inputs in operator order.

    The remote server may deliver inputs positionally, by parameter name, or both; the
    parameter names differ per path (snake_case for kernel / torch, aclnn header names
    for aclnn). A keyword channel, when present, carries every input slot (``None``
    included); otherwise the positional channel must carry all slots in order.
    """
    count = len(_INPUT_ALIASES)
    inputs = [None] * count
    by_keyword = False
    for index, name in enumerate(_INPUT_ALIASES):
        for alias in _INPUT_ALIASES[name]:
            if alias in kwargs:
                inputs[index] = kwargs.pop(alias)
                by_keyword = True
                break
    if not by_keyword:
        if len(args) != count:
            raise ValueError(
                f"third_party received {len(args)} positional inputs, expected {count}"
            )
        inputs = list(args)
    missing = [
        name
        for name, value in zip(_INPUT_ALIASES, inputs)
        if value is None and name not in _OPTIONAL_INPUTS
    ]
    if missing:
        raise ValueError(
            f"third_party missing required inputs {missing}; keyword names received: {sorted(kwargs)}"
        )
    resolved = {}
    for name, names in _ATTRIBUTE_ALIASES.items():
        for alias in names:
            if alias in kwargs:
                resolved[name] = kwargs[alias]
                break
    return key_pool_reference_vectorized(*inputs, **resolved)


def third_party_pooled(*args, **kwargs):
    """Third-party reference for the kernel / GEIR path: only ``pooled_key`` is an output."""
    pooled, _ = _reference_from_bound(*args, **kwargs)
    return [pooled]


def third_party_cache_and_pooled(*args, **kwargs):
    """Third-party reference for the aclnn path: outputs are ``[state_cache, pooled_key]``."""
    pooled, cache = _reference_from_bound(*args, **kwargs)
    return [cache, pooled]


def third_party_pooled_and_cache(*args, **kwargs):
    """Third-party reference for the torch path: the return value first, then the in-place input."""
    pooled, cache = _reference_from_bound(*args, **kwargs)
    return [pooled, cache]


def _as_numpy(value):
    if isinstance(value, numpy.ndarray):
        return value
    if isinstance(value, torch.Tensor):
        return _torch_to_numpy(value)
    return numpy.asarray(value)


def _zero_undefined_rows(output, golden):
    """Zero the rows of the output that the interface leaves undefined.

    The reference keeps every row outside the valid compression result at exactly zero,
    so an all-zero golden row marks an undefined output row. Inputs keep their type
    (numpy arrays on most paths, torch tensors on the aclnn path).
    """
    if isinstance(output, torch.Tensor):
        if isinstance(golden, torch.Tensor):
            undefined = ~(golden != 0).any(dim=-1)
        else:
            undefined = torch.from_numpy(~numpy.any(_as_numpy(golden) != 0, axis=-1))
        if not undefined.any():
            return output
        masked = output.clone()
        masked[undefined] = 0
        return masked
    undefined = ~numpy.any(_as_numpy(golden) != 0, axis=-1)
    if not undefined.any():
        return output
    masked = output.copy()
    masked[undefined] = 0
    return masked


def pre_compare_pooled(pooled_output, pooled_golden):
    return [_zero_undefined_rows(pooled_output, pooled_golden), pooled_golden]


def pre_compare_cache_and_pooled(
    cache_output, pooled_output, cache_golden, pooled_golden
):
    return [
        cache_output,
        _zero_undefined_rows(pooled_output, pooled_golden),
        cache_golden,
        pooled_golden,
    ]


def pre_compare_pooled_and_cache(
    pooled_output, cache_output, pooled_golden, cache_golden
):
    return [
        _zero_undefined_rows(pooled_output, pooled_golden),
        cache_output,
        pooled_golden,
        cache_golden,
    ]


def _numpy_to_torch(array):
    if array is None:
        return None
    from ttk.utilities import numpy_to_torch_tensor

    return numpy_to_torch_tensor(array)


def _torch_to_numpy(tensor):
    from ttk.utilities import torch_to_numpy_tensor

    return torch_to_numpy_tensor(tensor)


def _kernel_golden(
    hidden_states,
    wk,
    gate_weight,
    ape,
    state_cache,
    cache_block_table,
    start_pos,
    norm_weight=None,
    norm_bias=None,
    cos=None,
    sin=None,
    cu_seqlens=None,
    seqused=None,
    **kwargs,
):
    tensors = [
        _numpy_to_torch(item)
        for item in (
            hidden_states,
            wk,
            gate_weight,
            ape,
            state_cache,
            cache_block_table,
            start_pos,
            norm_weight,
            norm_bias,
            cos,
            sin,
            cu_seqlens,
            seqused,
        )
    ]
    pooled, _ = key_pool_reference(*tensors, **kwargs)
    return [_torch_to_numpy(pooled)]


ACLNN_INPUT_COUNT = 13
ACLNN_ATTR_ORDER = ("cmp_ratio", "norm_eps", "rotary_mode", "state_cache_stride_dim0")


def _aclnn_golden(*args, **kwargs):
    """aclnn golden: inputs, then the attributes in header order, then the output tensor."""
    tensors = args[:ACLNN_INPUT_COUNT]
    attributes = dict(
        zip(
            ACLNN_ATTR_ORDER,
            args[ACLNN_INPUT_COUNT : ACLNN_INPUT_COUNT + len(ACLNN_ATTR_ORDER)],
        )
    )
    attributes.update(
        {name: kwargs[name] for name in ACLNN_ATTR_ORDER if name in kwargs}
    )
    pooled, cache = key_pool_reference(*tensors, **attributes)
    return [cache, pooled]


def _e2e_golden(*args, **kwargs):
    """torch e2e golden: the return value comes first, then the in-place ``state_cache``."""
    pooled, cache = key_pool_reference(*args, **kwargs)
    return [pooled, cache]


def _split_tokens(tokens, capacities):
    """Split ``tokens`` evenly over the batches while keeping each length within its capacity.

    Returns the lengths, or ``None`` when the capacities cannot hold all tokens.
    """
    batch = len(capacities)
    if min(capacities) < 0 or sum(capacities) < tokens:
        return None
    lengths = [
        tokens // batch + (1 if index < tokens % batch else 0) for index in range(batch)
    ]
    for index in range(batch):
        surplus = lengths[index] - capacities[index]
        if surplus <= 0:
            continue
        lengths[index] = capacities[index]
        for other in range(batch):
            if surplus <= 0:
                break
            room = capacities[other] - lengths[other]
            if room > 0:
                moved = min(room, surplus)
                lengths[other] += moved
                surplus -= moved
    return lengths if sum(lengths) == tokens else None


def _aclnn_customize_inputs(
    hidden_states,
    wk,
    gate_weight,
    ape,
    state_cache,
    cache_block_table,
    start_pos,
    norm_weight=None,
    norm_bias=None,
    cos=None,
    sin=None,
    cu_seqlens=None,
    seqused=None,
    *trailing,
    **kwargs,
):
    """Bind the values that the aclnn CSV declares only as data ranges.

    Same conventions as the ST executor (``executor_aclnnKeyPool.py::prepare_inputs``):
    the TH layout gets a ``cu_seqlens`` prefix sum that splits the tokens evenly, and every
    used logical block gets its own physical block. A random table can map several batches
    to one physical block, which makes the updated ``state_cache`` depend on the order in
    which the batches overwrite each other. Unused table entries are set to 0 (the reserved
    block).

    The split keeps ``start_pos[b] + length[b]`` within the block-table capacity; a batch
    over capacity hands its surplus to the others. Inputs that no split can make valid
    (negative ``start_pos``, too little capacity, too few physical blocks) are left as
    generated, so the operator sees them unchanged.

    The framework passes scalars and output tensors after the inputs; ``trailing`` absorbs them.
    """
    batch, table_width = cache_block_table.shape
    block_num, block_size = state_cache.shape[0], state_cache.shape[1]
    capacity = table_width * block_size
    starts = [int(value) for value in start_pos.tolist()]
    if batch == 0 or any(start < 0 or start > capacity for start in starts):
        return None
    if hidden_states.dim() == 2:
        if cu_seqlens is None:
            return None
        lengths = _split_tokens(
            hidden_states.shape[0], [capacity - start for start in starts]
        )
        if lengths is None:
            return None
        boundaries, total = [0], 0
        for length in lengths:
            total += length
            boundaries.append(total)
        cu_seqlens.copy_(torch.tensor(boundaries, dtype=cu_seqlens.dtype))
    else:
        lengths = [hidden_states.shape[1]] * batch
        if any(start + length > capacity for start, length in zip(starts, lengths)):
            return None
    table = torch.zeros_like(cache_block_table)
    next_block = 1
    for index in range(batch):
        start = starts[index]
        end = start + int(lengths[index])
        for logical in range(start // block_size, (end - 1) // block_size + 1):
            if next_block >= block_num:
                return None
            table[index, logical] = next_block
            next_block += 1
    cache_block_table.copy_(table)
    return None


_CROSS_CHECK_TOLERANCE = {
    dtype: {"standard": "cross_check", "level": CROSS_CHECK_LEVEL}
    for dtype in ("float16", "bfloat16", "float32")
}


class KeyPoolTestSpec:
    """kernel / GEIR path (``op_name=key_pool``): numpy inputs, single output ``pooled_key``."""

    golden = _kernel_golden
    third_party = {"torch": third_party_pooled}
    pre_compare = pre_compare_pooled
    tolerance = _CROSS_CHECK_TOLERANCE


class AclnnKeyPoolTestSpec:
    """aclnn path (``api_name=aclnnKeyPool``): outputs ``[state_cache, pooled_key]``."""

    golden = _aclnn_golden
    third_party = {"torch": third_party_cache_and_pooled}
    pre_compare = pre_compare_cache_and_pooled
    customize_inputs = _aclnn_customize_inputs
    tolerance = _CROSS_CHECK_TOLERANCE


class TorchKeyPoolTestSpec:
    """torch e2e path (``api_name=cann_ops_transformer.key_pool``): outputs ``[pooled_key, state_cache]``."""

    golden = _e2e_golden
    third_party = {"torch": third_party_pooled_and_cache}
    pre_compare = pre_compare_pooled_and_cache
    tolerance = _CROSS_CHECK_TOLERANCE
