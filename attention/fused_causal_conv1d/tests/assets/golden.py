#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""FusedCausalConv1d TestSpec: kernel/GEIR (numpy) + aclnn (torch).

通路注册:
  - Kernel / GEIR: fused_causal_conv1d / FusedCausalConv1d -> FusedCausalConv1dKernelSpec
  - ACLNN:         aclnnFusedCausalConv1d                  -> AclnnFusedCausalConv1dTestSpec
"""

__spec__ = {
    "fused_causal_conv1d": "FusedCausalConv1dKernelSpec",
    "FusedCausalConv1d": "FusedCausalConv1dKernelSpec",
    "aclnnFusedCausalConv1d": "AclnnFusedCausalConv1dTestSpec",
    "torch_npu.npu_fused_causal_conv1d": "E2eFusedCausalConv1dTestSpec",
    "torch.ops.cann_ops_transformer.fused_causal_conv1d": "CannOpsFusedCausalConv1dTestSpec",
}

import random
from typing import Optional

import numpy

try:  # 注册 numpy 的 bfloat16 dtype，供 astype("bfloat16") 使用
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    ml_dtypes = None

import torch
import torch.nn.functional as F


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    max_query_len: int = -1,
    pad_slot_id: int = -1,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    num_computed_tokens: Optional[torch.Tensor] = None,
    block_idx_first_scheduled_token: Optional[torch.Tensor] = None,
    block_idx_last_scheduled_token: Optional[torch.Tensor] = None,
    initial_state_idx: Optional[torch.Tensor] = None,
    B_size: int = 0,
    conv_mode: int = 0,
    inplace: bool = False,
    residual: bool = False,
):
    if x.ndim == 3:
        flattened = True
        bsz, seq_len, dim = x.shape
        x = x.view(-1, dim)
        if query_start_loc is None:
            query_start_loc = torch.arange(
                start=0,
                end=(bsz + 1) * seq_len,
                step=seq_len,
                dtype=torch.int32,
                device=x.device,
            )
    else:
        flattened = False

    cu_seq_len, dim = x.shape
    batch_size = query_start_loc.shape[0] - 1

    width = weight.size(0)
    assert conv_states.size(1) >= width - 1

    apc_enabled = block_idx_last_scheduled_token is not None

    out = torch.ones_like(x)

    for batch_idx in range(batch_size):
        start_idx = query_start_loc[batch_idx].item()
        end_idx = query_start_loc[batch_idx + 1].item()
        seq_len = end_idx - start_idx
        seq_x = x[start_idx:end_idx]

        if apc_enabled:
            seq_completed_offset_token = num_computed_tokens[batch_idx].item() % B_size
            seq_completed_offset = B_size - seq_completed_offset_token
            seq_end_offset = (seq_len - seq_completed_offset) % B_size
            last_full_block_token_index = seq_len - seq_end_offset
            if seq_end_offset == 0:
                last_full_block_token_index -= B_size
            idx_first = block_idx_first_scheduled_token[batch_idx].item()
            idx_last = block_idx_last_scheduled_token[batch_idx].item()
            n_block_to_fill = idx_last - idx_first

            assert cache_indices is not None and cache_indices.ndim == 2
            read_cache_line = cache_indices[
                batch_idx, initial_state_idx[batch_idx]
            ].item()
            write_cache_line = cache_indices[batch_idx, idx_last].item()
        else:
            if cache_indices is not None:
                read_cache_line = cache_indices[batch_idx].item()
                write_cache_line = cache_indices[batch_idx].item()
            else:
                read_cache_line = batch_idx
                write_cache_line = batch_idx

        if read_cache_line == pad_slot_id:
            continue

        # Step 1: read cache
        if num_computed_tokens is not None and num_computed_tokens[batch_idx] == 0:
            cached_state = torch.zeros((width - 1, dim), device=x.device, dtype=x.dtype)
            offset = 0
        else:
            if num_accepted_tokens is not None:
                accepted_tokens = num_accepted_tokens[batch_idx].item()
                assert 1 <= accepted_tokens <= seq_len
                offset = accepted_tokens - 1
            else:
                offset = conv_states.size(1) - (width - 1)
            cached_state = conv_states[read_cache_line][: offset + width - 1]

        padded_input = torch.cat([cached_state, seq_x], dim=0)

        # Step 2: write cache
        cache_len = min(conv_states.size(1), padded_input.size(0))
        conv_states[write_cache_line][-cache_len:] = padded_input[-cache_len:]

        padded_input = padded_input[offset:]

        if apc_enabled:
            for chunk in range(n_block_to_fill):
                boundary_idx = (
                    last_full_block_token_index - (n_block_to_fill - chunk - 1) * B_size
                )
                assert boundary_idx > 0, (
                    "Sequence length, block_idx_first/last_scheduled_token mismatched. "
                )
                write_cache_line = cache_indices[batch_idx, idx_first + chunk]
                conv_states[write_cache_line][-(width - 1) :] = padded_input[
                    boundary_idx : boundary_idx + width - 1
                ]

        # Step 3: Perform the convolution
        result = F.conv1d(
            padded_input.transpose(0, 1).unsqueeze(0),
            weight.transpose(0, 1).unsqueeze(1),
            bias=None,
            stride=1,
            padding=0,
            groups=dim,
        )
        result = result.squeeze(0).transpose(0, 1)

        if conv_mode == 1:
            assert num_computed_tokens is not None
            last_reset_idx = width - 1 - num_computed_tokens[batch_idx].item()
            last_reset_idx = min(max(last_reset_idx, 0), seq_len)
            result[:last_reset_idx] = 0

        out[start_idx:end_idx] = result + seq_x if residual else result
        if inplace:
            seq_x = out[start_idx:end_idx]
            x[start_idx:end_idx] = seq_x

    if inplace:
        return x if not flattened else x.view(bsz, -1, dim), conv_states
    return out if not flattened else out.view(bsz, -1, dim), conv_states


def _to_torch_float(arr) -> Optional[torch.Tensor]:
    if arr is None:
        return None
    return torch.from_numpy(numpy.asarray(arr).astype(numpy.float32))


def _to_torch_int(arr) -> Optional[torch.Tensor]:
    if arr is None:
        return None
    return torch.from_numpy(numpy.asarray(arr).astype(numpy.int32))


_DECLARED_OUTPUT_DTYPES: dict = {}


def _remember_declared_output_dtypes(kwargs):
    name, dtypes = kwargs.get("testcase_name"), kwargs.get("output_dtypes")
    if name is None or not dtypes:
        return
    _DECLARED_OUTPUT_DTYPES[str(name)] = tuple(dtypes)


def _output_dtype(x, kwargs, output_idx: int = 0) -> numpy.dtype:
    declared = _DECLARED_OUTPUT_DTYPES.get(str(kwargs.get("testcase_name")))
    if declared and output_idx < len(declared):
        try:
            return numpy.dtype(declared[output_idx])
        except TypeError:
            pass
    dtypes = kwargs.get("input_dtypes")
    if dtypes is not None:
        first = dtypes[0] if not isinstance(dtypes[0], (list, tuple)) else dtypes[0][0]
        try:
            return numpy.dtype(first)
        except TypeError:
            pass
    return numpy.asarray(x).dtype


def _to_numpy(tensor: torch.Tensor, dtype: numpy.dtype) -> numpy.ndarray:
    return tensor.detach().cpu().numpy().astype(dtype, copy=False)


def _kernel_customize_inputs(
    x,
    weight,
    conv_states,
    query_start_loc,
    cache_indices,
    initial_state_mode,
    bias,
    num_accepted_tokens,
    num_computed_tokens,
    block_idx_first_scheduled_token,
    block_idx_last_scheduled_token,
    initial_state_idx,
    activation_mode=0,
    pad_slot_id=-1,
    run_mode=0,
    max_query_len=-1,
    residual_connection=1,
    block_size=128,
    conv_mode=1,
    max_draft_tokens=7,
    **kwargs,
):
    random.seed(2026)
    numpy.random.seed(2026)
    _remember_declared_output_dtypes(kwargs)

    apc_enable = cache_indices is not None and cache_indices.ndim == 2
    batch_size = int(query_start_loc.shape[0]) - 1 if x.ndim == 2 else x.shape[0]
    cu_seq_len = x.shape[0]

    if x.ndim == 2:
        if run_mode == 0:
            query_start_loc = (
                generate_query_start_loc_fn(
                    batch_size=batch_size,
                    total_tokens=cu_seq_len,
                    max_query_len=max_query_len,
                )
                .numpy()
                .astype(numpy.int32)
            )
        else:
            query_start_loc = generate_query_start_loc(
                cu_seq_len, batch_size, max_query_len
            )
        seqlens = numpy.diff(query_start_loc)
    else:
        seqlens = numpy.full((batch_size,), fill_value=x.shape[1], dtype=numpy.int32)

    if cache_indices is not None and cache_indices.ndim == 1:
        conv_states_shape0 = conv_states.shape[0]
        cache_indices = numpy.array(
            random.sample(list(range(conv_states_shape0)), batch_size),
            dtype=numpy.int32,
        )
    elif cache_indices is not None and cache_indices.ndim == 2:
        total_block_num = cache_indices.shape[0] * cache_indices.shape[1]
        cache_indices = (
            numpy.random.permutation(total_block_num)
            .astype(numpy.int32)
            .reshape(batch_size, -1)
        )

    if num_accepted_tokens is not None:
        num_accepted_tokens = numpy.minimum(seqlens, num_accepted_tokens)

    if apc_enable:
        block_idx_first_scheduled_token = num_computed_tokens // block_size
        block_idx_last_scheduled_token = (
            num_computed_tokens + seqlens - 1
        ) // block_size
        initial_state_index = []
        for batch_idx in range(batch_size):
            block_idx_first = block_idx_first_scheduled_token[batch_idx] + 1
            initial_state_index.append(numpy.random.randint(0, block_idx_first))
        initial_state_idx = numpy.minimum(
            numpy.array(initial_state_index, dtype=numpy.int32),
            block_idx_last_scheduled_token,
        )

    return (
        x,
        weight,
        conv_states,
        query_start_loc,
        cache_indices,
        initial_state_mode,
        bias,
        num_accepted_tokens,
        num_computed_tokens,
        block_idx_first_scheduled_token,
        block_idx_last_scheduled_token,
        initial_state_idx,
    )


def _kernel_golden(
    x,
    weight,
    conv_states,
    query_start_loc,
    cache_indices,
    initial_state_mode,
    bias,
    num_accepted_tokens,
    num_computed_tokens,
    block_idx_first_scheduled_token,
    block_idx_last_scheduled_token,
    initial_state_idx,
    activation_mode=0,
    pad_slot_id=-1,
    run_mode=0,
    max_query_len=-1,
    residual_connection=1,
    block_size=128,
    conv_mode=1,
    max_draft_tokens=7,
    **kwargs,
):
    out_dtypes = [_output_dtype(x, kwargs, i) for i in range(2)]
    conv_states = numpy.array(conv_states, copy=True)

    out, conv_states_res = causal_conv1d(
        x=_to_torch_float(x),
        weight=_to_torch_float(weight),
        conv_states=_to_torch_float(conv_states),
        query_start_loc=_to_torch_int(query_start_loc),
        cache_indices=_to_torch_int(cache_indices),
        max_query_len=max_query_len,
        pad_slot_id=pad_slot_id,
        num_accepted_tokens=_to_torch_int(num_accepted_tokens),
        num_computed_tokens=_to_torch_int(num_computed_tokens),
        block_idx_first_scheduled_token=_to_torch_int(block_idx_first_scheduled_token),
        block_idx_last_scheduled_token=_to_torch_int(block_idx_last_scheduled_token),
        initial_state_idx=_to_torch_int(initial_state_idx),
        B_size=block_size,
        conv_mode=conv_mode,
        inplace=False,
        residual=bool(residual_connection),
    )
    return [_to_numpy(conv_states_res, out_dtypes[0]), _to_numpy(out, out_dtypes[1])]


def _aclnn_derive(x, qsl):
    b = int(qsl.shape[0]) - 1
    total = int(x.shape[0])
    seq = total // b
    qsl_t = torch.arange(b + 1, dtype=torch.int32) * seq
    ci = torch.arange(b, dtype=torch.int32)
    ism = torch.ones(b, dtype=torch.int32)
    nc = torch.zeros(b, dtype=torch.int32)
    return qsl_t, ci, ism, nc


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def generate_query_start_loc(
    cu_seq_len: int, batch: int, max_query_len: int
) -> numpy.ndarray:
    assert batch >= 1, f"batch={batch} 必须 >= 1"
    assert cu_seq_len >= batch, (
        f"cu_seq_len={cu_seq_len} < batch={batch}，无法保证每个 seq_len >= 1"
    )
    assert cu_seq_len <= batch * max_query_len, (
        f"cu_seq_len={cu_seq_len} > batch*max_query_len={batch * max_query_len}，无法满足 seq_len <= max_query_len"
    )

    seq_lens = numpy.ones(batch, dtype=numpy.int64)
    remaining = cu_seq_len - batch

    for i in range(batch):
        can_add = max_query_len - 1
        future_capacity = (batch - 1 - i) * (max_query_len - 1)
        max_add = min(can_add, remaining)
        min_add = max(0, remaining - future_capacity)
        add = numpy.random.randint(min_add, max_add + 1)
        seq_lens[i] += add
        remaining -= add

    assert remaining == 0, f"分配后 remaining={remaining}，逻辑有误"
    assert int(seq_lens.max()) <= max_query_len, (
        f"存在 seq_len={seq_lens.max()} > max_query_len={max_query_len}"
    )
    assert int(seq_lens.min()) >= 1, f"存在 seq_len={seq_lens.min()} < 1"
    assert int(seq_lens.sum()) == cu_seq_len, (
        f"sum(seq_lens)={seq_lens.sum()} != cu_seq_len={cu_seq_len}"
    )

    query_start_loc = numpy.zeros(batch + 1, dtype=numpy.int32)
    numpy.cumsum(seq_lens, out=query_start_loc[1:])
    return query_start_loc


def generate_query_start_loc_fn(batch_size, total_tokens, max_query_len):
    assert batch_size >= 1
    assert max_query_len <= total_tokens
    assert total_tokens <= batch_size * max_query_len

    lengths = torch.zeros(batch_size, dtype=torch.int32)
    idx = torch.randint(0, batch_size, (1,)).item()
    lengths[idx] = max_query_len
    remaining = total_tokens - max_query_len

    for i in range(batch_size):
        if i == idx:
            continue
        if remaining > 0:
            lengths[i] = 1
            remaining -= 1

    while remaining > 0:
        candidates = torch.where(
            (lengths < max_query_len) & (torch.arange(batch_size) != idx)
        )[0]
        i = candidates[torch.randint(0, len(candidates), (1,)).item()].item()
        max_add = min(max_query_len - lengths[i].item(), remaining)
        add = torch.randint(1, max_add + 1, (1,)).item()
        lengths[i] += add
        remaining -= add

    query_start_loc = torch.zeros(batch_size + 1, dtype=torch.int32)
    query_start_loc[1:] = torch.cumsum(lengths, dim=0)
    return query_start_loc


class FusedCausalConv1dKernelSpec:
    """Kernel / GEIR 通路 — 输出顺序对齐 def.cpp: [conv_states, y]。"""

    golden = staticmethod(_kernel_golden)
    customize_inputs = staticmethod(_kernel_customize_inputs)


class AclnnFusedCausalConv1dTestSpec:
    """ACLNN 通路 — aclnnFusedCausalConv1d，输出顺序对应 output_tensor_indexes=(2, 12): [convStates, y]。"""

    @staticmethod
    def customize_inputs(
        x,
        weight,
        convStates,
        queryStartLoc,
        cacheIndices,
        initialStateMode,
        bias,
        numAcceptedTokens,
        numComputedTokens,
        blockIdxFirstScheduledToken,
        blockIdxLastScheduledToken,
        initialStateIdx,
        activationMode=0,
        padSlotId=-1,
        runMode=0,
        maxQueryLen=-1,
        residualConnection=0,
        blockSize=0,
        convMode=0,
        out=None,
        **kwargs,
    ):
        qsl, ci, ism, nc = _aclnn_derive(x, queryStartLoc)
        return (x, weight, convStates, qsl, ci, ism, None, None, nc, None, None, None)

    @staticmethod
    def golden(
        x,
        weight,
        convStates,
        queryStartLoc,
        cacheIndices,
        initialStateMode,
        bias,
        numAcceptedTokens,
        numComputedTokens,
        blockIdxFirstScheduledToken,
        blockIdxLastScheduledToken,
        initialStateIdx,
        activationMode=0,
        padSlotId=-1,
        runMode=0,
        maxQueryLen=-1,
        residualConnection=0,
        blockSize=0,
        convMode=0,
        y=None,
        **kwargs,
    ):
        out, cs = causal_conv1d(
            x=x.float(),
            weight=weight.float(),
            conv_states=convStates.clone().float(),
            query_start_loc=queryStartLoc,
            cache_indices=cacheIndices,
            max_query_len=int(maxQueryLen),
            pad_slot_id=int(padSlotId),
            num_accepted_tokens=None,
            num_computed_tokens=numComputedTokens,
            B_size=int(blockSize),
            conv_mode=int(convMode),
            inplace=False,
            residual=bool(residualConnection),
        )
        return [cs.to(convStates.dtype), out.to(x.dtype)]


class E2eFusedCausalConv1dTestSpec:
    """E2E (torch_npu.npu_fused_causal_conv1d) 通路 — 返回 [y]（conv_states 为原地更新）。"""

    @staticmethod
    def customize_inputs(
        x,
        weight,
        conv_states,
        query_start_loc=None,
        cache_indices=None,
        initial_state_mode=None,
        bias=None,
        num_accepted_tokens=None,
        num_computed_tokens=None,
        block_idx_first_scheduled_token=None,
        block_idx_last_scheduled_token=None,
        initial_state_idx=None,
        **kwargs,
    ):
        qsl, ci, ism, nc = _aclnn_derive(x, query_start_loc)
        return (
            x,
            weight,
            conv_states,
            qsl,
            ci,
            ism,
            None,
            None,
            nc,
            None,
            None,
            None,
        )

    @staticmethod
    def golden(
        x,
        weight,
        conv_states,
        query_start_loc=None,
        cache_indices=None,
        initial_state_mode=None,
        bias=None,
        num_accepted_tokens=None,
        num_computed_tokens=None,
        block_idx_first_scheduled_token=None,
        block_idx_last_scheduled_token=None,
        initial_state_idx=None,
        activation="None",
        pad_slot_id=-1,
        run_mode=0,
        residual_connection=0,
        max_query_len=-1,
        block_size=128,
        conv_mode="default",
        **kwargs,
    ):
        cm = 1 if str(conv_mode).lower() in ("1", "pangu", "pangu_v2") else 0
        out, _cs = causal_conv1d(
            x=x.float(),
            weight=weight.float(),
            conv_states=conv_states.clone().float(),
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            max_query_len=int(max_query_len),
            pad_slot_id=int(pad_slot_id),
            num_accepted_tokens=None,
            num_computed_tokens=num_computed_tokens,
            B_size=int(block_size),
            conv_mode=cm,
            inplace=False,
            residual=bool(residual_connection),
        )
        return [out.to(x.dtype)]


class CannOpsFusedCausalConv1dTestSpec:
    """E2E (torch.ops.cann_ops_transformer.fused_causal_conv1d) 通路 — 返回 [y]。"""

    @staticmethod
    def customize_inputs(
        x,
        weight,
        conv_states,
        query_start_loc=None,
        cache_indices=None,
        initial_state_mode=None,
        bias=None,
        num_accepted_tokens=None,
        num_computed_tokens=None,
        block_idx_first_scheduled_token=None,
        block_idx_last_scheduled_token=None,
        initial_state_idx=None,
        **kwargs,
    ):
        qsl, ci, ism, nc = _aclnn_derive(x, query_start_loc)
        if bias is None:
            bias = torch.zeros((x.shape[-1],), dtype=x.dtype, device=x.device)
        else:
            bias.zero_()
        return (
            x,
            weight,
            conv_states,
            qsl,
            ci,
            ism,
            bias,
            None,
            nc,
            None,
            None,
            None,
        )

    @staticmethod
    def golden(
        x,
        weight,
        conv_states,
        query_start_loc=None,
        cache_indices=None,
        initial_state_mode=None,
        bias=None,
        num_accepted_tokens=None,
        num_computed_tokens=None,
        block_idx_first_scheduled_token=None,
        block_idx_last_scheduled_token=None,
        initial_state_idx=None,
        activation="None",
        pad_slot_id=-1,
        max_query_len=-1,
        residual_connection=1,
        block_size=128,
        conv_mode=1,
        max_draft_tokens=7,
        **kwargs,
    ):
        cm = 1 if str(conv_mode).lower() in ("1", "pangu", "pangu_v2") else 0
        out, _cs = causal_conv1d(
            x=x.float(),
            weight=weight.float(),
            conv_states=conv_states.clone().float(),
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            max_query_len=int(max_query_len),
            pad_slot_id=int(pad_slot_id),
            num_accepted_tokens=None,
            num_computed_tokens=num_computed_tokens,
            B_size=int(block_size),
            conv_mode=cm,
            inplace=False,
            residual=bool(residual_connection),
        )
        return [out.to(x.dtype)]
