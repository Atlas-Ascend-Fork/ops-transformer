#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""aclnnNsaSelectedAttentionGrad ATK executor.

CPU golden (``executor_nsa_selected_attention_grad``) and pyaclnn adapter
(``executor_aclnn_nsa_selected_attention_grad``) for the NSA selected
attention backward operator.

The operator is TND only.  For every batch the selected KV tokens come from
the batch-local key/value range:

* sparseMode == 0: topkIndices holds arbitrary block ids.  Duplicate block
  ids are accumulated by the kernel's atomic add.
* sparseMode == 2: the kernel keeps the left-up causal prefix.  The diagonal
  block is masked beyond the current query token and every later block is
  masked out; topkIndices must be sequential (0, 1, ...), otherwise the
  gather positions and the scatter positions disagree.

attentionOut / softmaxMax / softmaxSum are formal inputs but must come from
the matching forward pass.  Both executors rebuild them from query / key /
value / topkIndices (ATK seeds inputs by case id, so CPU and NPU see the
same inputs).  P and dS are rounded to the input dtype before the dV and
dQ/dK matmuls, matching the operator, and dQ/dK receive scaleValue only
after the fp32 accumulation.
"""

import ctypes
from contextlib import contextmanager

import numpy as np
import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclTensor

_SOFTMAX_TAIL = 8
_ACLNN_SIGNATURE = (
    "aclnnStatus aclnnNsaSelectedAttentionGradGetWorkspaceSize("
    "const aclTensor *query, const aclTensor *key, const aclTensor *value, "
    "const aclTensor *attentionOut, const aclTensor *attentionOutGrad, "
    "const aclTensor *softmaxMax, const aclTensor *softmaxSum, const aclTensor *topkIndices, "
    "const aclIntArray *actualSeqQLenOptional, const aclIntArray *actualSeqKvLenOptional, "
    "const aclTensor *attenMaskOptional, double scaleValue, int64_t selectedBlockSize, "
    "int64_t selectedBlockCount, int64_t headNum, char *inputLayout, int64_t sparseMode, "
    "const aclTensor *dqOut, const aclTensor *dkOut, const aclTensor *dvOut, "
    "uint64_t *workspaceSize, aclOpExecutor **executor)"
)


def _to_cpu(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        return value.detach().cpu()
    return torch.as_tensor(value)


def _to_int_list(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    if torch.is_tensor(value):
        return [int(item) for item in value.reshape(-1).tolist()]
    if isinstance(value, np.ndarray):
        return [int(item) for item in value.reshape(-1).tolist()]
    return [int(value)]


@contextmanager
def _single_thread():
    """Keep tiny CPU golden matmuls off the OpenMP thread pool.

    The golden does many very small matmuls.  With the default thread count
    (dozens of cores on the CI hosts) OpenMP barrier overhead dominates and
    a single case can take minutes instead of milliseconds.
    """
    previous = torch.get_num_threads()
    if previous != 1:
        torch.set_num_threads(1)
    try:
        yield
    finally:
        if previous != 1:
            torch.set_num_threads(previous)


def _mm(left, right):
    """Contiguous 2-D matmul.

    Some CPU BLAS builds (observed on aarch64 OpenBLAS) fall into a path that
    is hundreds of milliseconds per call when the right operand is a
    transpose view, even for tiny matrices.  The golden issues thousands of
    such calls, so force both operands contiguous first.
    """
    if not left.is_contiguous():
        left = left.contiguous()
    if not right.is_contiguous():
        right = right.contiguous()
    return torch.matmul(left, right)


def _case_seed(task_result):
    case_config = getattr(task_result, "case_config", None)
    seed = getattr(case_config, "default_seed", None)
    if seed is None:
        seed = getattr(case_config, "id", 0)
    return int(seed or 0)


def _make_topk(
    seed, query_lens, kv_lens, num_kv_heads, block_size, block_count, sparse_mode
):
    """Build topkIndices deterministically from the case seed.

    sparseMode=2 needs sequential block ids so that gather and scatter agree;
    sparseMode=0 samples valid ids per batch (duplicates are allowed).
    """
    total_q = sum(query_lens)
    topk = torch.zeros((total_q, num_kv_heads, block_count), dtype=torch.int32)
    q_offset = 0
    for batch_idx, q_len in enumerate(query_lens):
        num_blocks = kv_lens[batch_idx] // block_size
        if num_blocks <= 0:
            raise ValueError(
                f"batch {batch_idx} kv_len {kv_lens[batch_idx]} is smaller than selectedBlockSize {block_size}"
            )
        if sparse_mode == 2:
            if block_count > num_blocks:
                raise ValueError(
                    f"sparseMode=2 requires selectedBlockCount <= kv blocks, got {block_count} > {num_blocks}"
                )
            topk[q_offset : q_offset + q_len] = torch.arange(
                block_count, dtype=torch.int32
            ).reshape(1, 1, -1)
        else:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed * 131 + batch_idx * 17 + 7)
            topk[q_offset : q_offset + q_len] = torch.randint(
                0,
                num_blocks,
                (q_len, num_kv_heads, block_count),
                generator=generator,
                dtype=torch.int32,
            )
        q_offset += q_len
    return topk


def _selected_layout(topk_row, block_size, block_count, sparse_mode, query_index):
    """Return (gather_positions, scatter_positions) inside one batch.

    gather_positions indexes the batch-local KV range used for QK^T / dV.
    scatter_positions maps every gathered slot to its batch-local destination
    row in dK/dV.  For sparseMode=2 before the causal prefix is complete the
    kernel gathers 0..query_index and scatters through topkIndices.
    """
    block_ids = topk_row.reshape(-1).to(torch.int64)
    offsets = torch.arange(block_size, dtype=torch.int64)
    full_scatter = (block_ids.unsqueeze(1) * block_size + offsets.unsqueeze(0)).reshape(
        -1
    )
    if sparse_mode == 2 and query_index + 1 < block_count * block_size:
        gather = torch.arange(0, query_index + 1)
        scatter = full_scatter[: query_index + 1]
    else:
        gather = full_scatter
        scatter = full_scatter
    return gather, scatter


def _run_golden(
    query,
    key,
    value,
    attention_out,
    attention_out_grad,
    topk,
    query_lens,
    kv_lens,
    scale_value,
    block_size,
    block_count,
    num_heads,
    num_kv_heads,
    sparse_mode,
    need_out,
    need_grad,
):
    with _single_thread(), torch.no_grad():
        return _run_golden_impl(
            query,
            key,
            value,
            attention_out,
            attention_out_grad,
            topk,
            query_lens,
            kv_lens,
            scale_value,
            block_size,
            block_count,
            num_heads,
            num_kv_heads,
            sparse_mode,
            need_out,
            need_grad,
        )


def _run_golden_impl(
    query,
    key,
    value,
    attention_out,
    attention_out_grad,
    topk,
    query_lens,
    kv_lens,
    scale_value,
    block_size,
    block_count,
    num_heads,
    num_kv_heads,
    sparse_mode,
    need_out,
    need_grad,
):
    """Reference forward and/or backward for one case.

    Returns (attention_out, softmax_max, softmax_sum, dq, dk, dv); entries not
    requested are None.  attention_out has the input dtype, dq/dk/dv have the
    input dtype, softmax_max/sum are fp32.
    """
    origin_dtype = query.dtype
    calc_dtype = torch.float64 if origin_dtype == torch.float32 else torch.float32
    group = num_heads // num_kv_heads
    total_q = query.shape[0]
    total_kv = key.shape[0]
    head_dim = query.shape[2]
    value_dim = value.shape[2]

    out = (
        torch.zeros((total_q, num_heads, value_dim), dtype=origin_dtype)
        if need_out
        else None
    )
    softmax_max = (
        torch.zeros((total_q, num_heads, _SOFTMAX_TAIL), dtype=torch.float32)
        if need_out
        else None
    )
    softmax_sum = (
        torch.zeros((total_q, num_heads, _SOFTMAX_TAIL), dtype=torch.float32)
        if need_out
        else None
    )
    # For the promoted fp32 golden run calc_dtype is fp64, so the gradient
    # accumulators must use the same type and only round at the very end.
    dq = (
        torch.zeros((total_q, num_heads, head_dim), dtype=calc_dtype)
        if need_grad
        else None
    )
    dk = (
        torch.zeros((total_kv, num_kv_heads, head_dim), dtype=calc_dtype)
        if need_grad
        else None
    )
    dv = (
        torch.zeros((total_kv, num_kv_heads, value_dim), dtype=calc_dtype)
        if need_grad
        else None
    )
    dk_flat = dk.view(total_kv * num_kv_heads, head_dim) if need_grad else None
    dv_flat = dv.view(total_kv * num_kv_heads, value_dim) if need_grad else None

    q_offset = 0
    kv_offset = 0
    for batch_idx, q_len in enumerate(query_lens):
        kv_len = kv_lens[batch_idx]
        for token_idx in range(q_len):
            row = q_offset + token_idx
            for kv_head in range(num_kv_heads):
                topk_row = topk[row, kv_head]
                gather, scatter = _selected_layout(
                    topk_row, block_size, block_count, sparse_mode, token_idx
                )
                k_sel = key[kv_offset + gather, kv_head, :].to(calc_dtype)
                v_sel = value[kv_offset + gather, kv_head, :].to(calc_dtype)
                head_slice = slice(kv_head * group, (kv_head + 1) * group)
                q_tile = query[row, head_slice, :].to(calc_dtype)

                logits = _mm(q_tile, k_sel.transpose(0, 1)) * scale_value
                row_max = logits.max(dim=-1, keepdim=True).values
                row_exp = torch.exp(logits - row_max)
                row_sum = row_exp.sum(dim=-1, keepdim=True)
                prob = row_exp / row_sum
                prob_op = prob.to(origin_dtype).to(calc_dtype)

                if need_out:
                    out[row, head_slice, :] = _mm(prob_op, v_sel).to(origin_dtype)
                    softmax_max[row, head_slice, :] = row_max.to(torch.float32).repeat(
                        1, _SOFTMAX_TAIL
                    )
                    softmax_sum[row, head_slice, :] = row_sum.to(torch.float32).repeat(
                        1, _SOFTMAX_TAIL
                    )

                if not need_grad:
                    continue

                dy_tile = attention_out_grad[row, head_slice, :].to(calc_dtype)
                d_prob = _mm(dy_tile, v_sel.transpose(0, 1))
                row_dot = (
                    dy_tile * attention_out[row, head_slice, :].to(calc_dtype)
                ).sum(dim=-1, keepdim=True)
                d_logits = prob * (d_prob - row_dot)
                d_logits_op = d_logits.to(origin_dtype).to(calc_dtype)
                dq[row, head_slice, :] += _mm(d_logits_op, k_sel) * scale_value
                contrib_dk = _mm(d_logits_op.transpose(0, 1), q_tile) * scale_value
                contrib_dv = _mm(prob_op.transpose(0, 1), dy_tile)
                flat_index = (kv_offset + scatter) * num_kv_heads + kv_head
                dk_flat.index_add_(0, flat_index, contrib_dk)
                dv_flat.index_add_(0, flat_index, contrib_dv)
        q_offset += q_len
        kv_offset += kv_len

    if need_grad:
        dq = dq.to(origin_dtype)
        dk = dk.to(origin_dtype)
        dv = dv.to(origin_dtype)
    return out, softmax_max, softmax_sum, dq, dk, dv


def _prepare(input_data, task_result):
    """Rebuild forward-derived inputs and write them back into the dataset."""
    kwargs = input_data.kwargs
    query = _to_cpu(kwargs["query"])
    key = _to_cpu(kwargs["key"])
    value = _to_cpu(kwargs["value"])
    query_cum = _to_int_list(kwargs.get("actualQSeqLenOptional"))
    kv_cum = _to_int_list(kwargs.get("actualKvSeqLenOptional"))
    if query_cum is None or kv_cum is None:
        raise ValueError(
            "TND layout requires actualQSeqLenOptional and actualKvSeqLenOptional"
        )
    if len(query_cum) != len(kv_cum):
        raise ValueError(
            f"actual seq len size mismatch: {len(query_cum)} vs {len(kv_cum)}"
        )
    if query_cum[-1] != query.shape[0]:
        raise ValueError(
            f"actualQSeqLen last value {query_cum[-1]} != query T {query.shape[0]}"
        )
    if kv_cum[-1] != key.shape[0]:
        raise ValueError(
            f"actualKvSeqLen last value {kv_cum[-1]} != key T {key.shape[0]}"
        )
    # TND actual seq tensors are cumulative; the kernel uses per-batch lengths.
    query_lens = [query_cum[0]] + [
        query_cum[i] - query_cum[i - 1] for i in range(1, len(query_cum))
    ]
    kv_lens = [kv_cum[0]] + [kv_cum[i] - kv_cum[i - 1] for i in range(1, len(kv_cum))]

    num_heads = int(kwargs["headNum"])
    num_kv_heads = int(key.shape[1])
    block_size = int(kwargs["selectedBlockSize"])
    block_count = int(kwargs["selectedBlockCount"])
    sparse_mode = int(kwargs["sparseMode"])
    scale_value = float(kwargs["scaleValue"])
    if num_heads != int(query.shape[1]):
        raise ValueError(f"headNum {num_heads} != query N {query.shape[1]}")
    if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        raise ValueError(
            f"headNum {num_heads} is not a positive multiple of key N {num_kv_heads}"
        )
    if str(kwargs.get("inputLayout", "TND")).upper() != "TND":
        raise ValueError(f"inputLayout must be TND, got {kwargs.get('inputLayout')}")
    if sparse_mode not in (0, 2):
        raise ValueError(f"sparseMode must be 0 or 2, got {sparse_mode}")
    if block_size < 16 or block_size > 128 or block_size % 16 != 0:
        raise ValueError(
            f"selectedBlockSize must be in [16, 128] and aligned to 16, got {block_size}"
        )
    if block_count < 1 or block_count > 128:
        raise ValueError(f"selectedBlockCount must be in [1, 128], got {block_count}")
    if any(length <= 0 for length in query_lens + kv_lens):
        raise ValueError("actual seq lengths must all be positive")

    topk = _make_topk(
        _case_seed(task_result),
        query_lens,
        kv_lens,
        num_kv_heads,
        block_size,
        block_count,
        sparse_mode,
    )
    out, softmax_max, softmax_sum, _, _, _ = _run_golden(
        query,
        key,
        value,
        None,
        None,
        topk,
        query_lens,
        kv_lens,
        scale_value,
        block_size,
        block_count,
        num_heads,
        num_kv_heads,
        sparse_mode,
        need_out=True,
        need_grad=False,
    )
    kwargs["attentionOut"] = out
    kwargs["softmaxMax"] = softmax_max
    kwargs["softmaxSum"] = softmax_sum
    kwargs["topkIndices"] = topk
    return {
        "case_id": _case_seed(task_result),
        "query": query,
        "key": key,
        "value": value,
        "topk": topk,
        "query_lens": query_lens,
        "kv_lens": kv_lens,
        "scale_value": scale_value,
        "block_size": block_size,
        "block_count": block_count,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "sparse_mode": sparse_mode,
        "attention_out": out,
    }


def _backward(prepared, attention_out_grad):
    _, _, _, dq, dk, dv = _run_golden(
        prepared["query"],
        prepared["key"],
        prepared["value"],
        prepared["attention_out"],
        attention_out_grad,
        prepared["topk"],
        prepared["query_lens"],
        prepared["kv_lens"],
        prepared["scale_value"],
        prepared["block_size"],
        prepared["block_count"],
        prepared["num_heads"],
        prepared["num_kv_heads"],
        prepared["sparse_mode"],
        need_out=False,
        need_grad=True,
    )
    return dq.contiguous(), dk.contiguous(), dv.contiguous()


@register("executor_nsa_selected_attention_grad")
class NsaSelectedAttentionGradApi(BaseApi):
    """CPU golden executor for aclnnNsaSelectedAttentionGrad."""

    def init_by_input_data(self, input_data: InputDataset):
        self._prepared = _prepare(input_data, self.task_result)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        prepared = getattr(self, "_prepared", None)
        current_query = _to_cpu(input_data.kwargs["query"])
        current_key = _to_cpu(input_data.kwargs["key"])
        current_value = _to_cpu(input_data.kwargs["value"])
        if (
            prepared is None
            or prepared["case_id"] != _case_seed(self.task_result)
            or not torch.equal(prepared["query"], current_query)
            or not torch.equal(prepared["key"], current_key)
            or not torch.equal(prepared["value"], current_value)
        ):
            prepared = _prepare(input_data, self.task_result)
        return _backward(prepared, _to_cpu(input_data.kwargs["attentionOutGrad"]))


@register("executor_aclnn_nsa_selected_attention_grad")
class NsaSelectedAttentionGradAclnnApi(AclnnBaseApi):
    """pyaclnn adapter for aclnnNsaSelectedAttentionGrad.

    The generic two-phase argument builder is reused; the optional attention
    mask is replaced with a typed null pointer when the case declares None,
    matching the forward NSA infer executor.
    """

    def init_by_input_data(self, input_data: InputDataset):
        _prepare(input_data, self.task_result)

        input_args = []
        name_to_idx = {}
        for index, arg in enumerate(input_data.args):
            data = self.backend.convert_input_data(arg, index=index)
            input_args.extend(data)
        for name, kwarg in input_data.kwargs.items():
            start = len(input_args)
            data = self.backend.convert_input_data(kwarg, name=name)
            input_args.extend(data)
            if data:
                name_to_idx[name] = start

        output_info = self.task_result.output_info_list
        if output_info is None:
            output_info = []
        elif not isinstance(output_info, list):
            output_info = [output_info]
        output_packages = []
        for index, output_data in enumerate(output_info):
            output = self.backend.convert_output_data(output_data, index)
            output_packages.extend(output)
        input_args.extend(output_packages)

        if (
            name_to_idx.get("attenMaskOptional") is not None
            and input_data.kwargs.get("attenMaskOptional") is None
        ):
            null_void_ptr = ctypes.c_void_p(None)
            input_args[name_to_idx["attenMaskOptional"]] = ctypes.cast(
                null_void_ptr, ctypes.POINTER(AclTensor)
            )
        return input_args, output_packages

    def get_cpp_func_signature_type(self):
        return _ACLNN_SIGNATURE
