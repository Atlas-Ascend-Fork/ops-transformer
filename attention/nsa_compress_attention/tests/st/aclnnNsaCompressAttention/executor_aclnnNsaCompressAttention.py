# ------------------------------------------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ------------------------------------------------------------------------------------------------------------

"""High-precision and native-dtype benchmarks for NSA compress attention.

ATK runs the high-precision golden on its benchmark task (-bd cpu). The
ordinary reference node computes the native-dtype benchmark on CPU or GPU.
Both use FP32 QK and softmax. The native-dtype benchmark rounds probabilities
before PV, as in the supplied GPU reference.

Softmax statistics use the native TN8 view of concatenated batch-local
N1,Sq,8 storage. The four outputs follow the ACLNN argument order.
"""

import ctypes

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclTensor


SIGNATURE = (
    "aclnnStatus aclnnNsaCompressAttentionGetWorkspaceSize("
    "const aclTensor *query, const aclTensor *key, const aclTensor *value, "
    "const aclTensor *attenMaskOptional, const aclTensor *topkMaskOptional, "
    "const aclIntArray *actualSeqQLenOptional, "
    "const aclIntArray *actualCmpSeqKvLenOptional, "
    "const aclIntArray *actualSelSeqKvLenOptional, double scaleValue, "
    "int64_t headNum, char *inputLayout, int64_t sparseMode, "
    "int64_t compressBlockSize, int64_t compressStride, int64_t selectBlockSize, "
    "int64_t selectBlockCount, const aclTensor *softmaxMaxOut, "
    "const aclTensor *softmaxSumOut, const aclTensor *attentionOutOut, "
    "const aclTensor *topkIndicesOut, uint64_t *workspaceSize, aclOpExecutor **executor)"
)


def _lengths(endpoints):
    ends = [int(x) for x in endpoints]
    return [end - start for start, end in zip([0] + ends[:-1], ends)]


def _prepare(data, *, cpu=False):
    """Deterministic rank-separated inputs and paper-style optional masks.

    Small random components remain in Q/K/V. The first two Q/K components
    provide an exactly representable monotone key bias, avoiding accidental
    low-precision ties at the selected/unselected boundary. Both backends use
    the same transformation. No reference output is used to pick indices.
    """
    qlens = _lengths(data["actualSeqQLenOptional"])
    klens = _lengths(data["actualCmpSeqKvLenOptional"])
    slens = _lengths(data["actualSelSeqKvLenOptional"])
    q, k, v = data["query"], data["key"], data["value"]
    n1, n2, dim = q.shape[1], k.shape[1], q.shape[-1]
    block, stride, select = (
        int(data[name])
        for name in ("compressBlockSize", "compressStride", "selectBlockSize")
    )
    count = int(data["selectBlockCount"])
    assert data["inputLayout"] == "TND" and data["sparseMode"] in (0, 1)
    allowed_dtypes = (
        (torch.float16, torch.bfloat16, torch.float32)
        if cpu
        else (torch.float16, torch.bfloat16)
    )
    assert q.dtype == k.dtype == v.dtype and q.dtype in allowed_dtypes
    assert 0 < v.shape[-1] <= dim <= 768 and k.shape[-1] == dim
    assert n1 == int(data["headNum"]) and n1 % n2 == 0
    assert n1 // n2 < 128 and 128 % (n1 // n2) == 0
    assert len(qlens) == len(klens) == len(slens)
    assert sum(qlens) == q.shape[0] and sum(klens) == k.shape[0] == v.shape[0]
    assert all(x > 0 for x in qlens + klens + slens)
    assert block % 16 == stride % 16 == select % 16 == 0
    assert 0 < stride <= 64 and stride <= block <= 128 and block <= select <= 128
    assert select % stride == 0 and 1 <= count <= min(32, min(slens))
    assert slens == [
        (length + select // stride - 1) // (select // stride) for length in klens
    ]
    q = q.clone()
    k = k.clone()
    q[..., :2] = 1
    start = 0
    for length in klens:
        position = torch.arange(length, device=k.device)
        k[start : start + length, :, 0] = (position // 2)[:, None].to(k.dtype)
        k[start : start + length, :, 1] = ((position % 2) * 0.5)[:, None].to(k.dtype)
        start += length
    data["query"], data["key"] = q, k
    if data["attenMaskOptional"] is not None:
        # A suffix query chunk against its compressed context: every row has
        # visible keys, and different rows have different causal frontiers.
        row = torch.arange(max(qlens), device=q.device)[:, None]
        column = torch.arange(max(klens), device=q.device)[None, :]
        data["attenMaskOptional"] = column > row + max(klens) - max(qlens)
    if data["topkMaskOptional"] is not None:
        mask = torch.zeros(max(qlens), max(slens), dtype=torch.bool, device=q.device)
        mask[:, 0] = True
        local = torch.arange(max(qlens), device=q.device) // select
        valid = local < min(slens)
        rows = torch.arange(max(qlens), device=q.device)[valid]
        mask[rows, local[valid]] = True
        assert count >= int(mask.sum(dim=-1).max().item())
        data["topkMaskOptional"] = mask


def _importance(probability, n2, group, m, n, select_length, mask):
    """Accumulate the reference's weighted sliding-window scores in FP32."""
    heads, qlen, klen = probability.shape
    score = torch.zeros(
        heads, qlen, select_length, dtype=torch.float32, device=probability.device
    )
    width = m + n - 1
    for selected in range(select_length):
        for offset in range(width):
            source = (selected + 1) * m - offset
            if 0 <= source < klen:
                weight = min(offset + 1, n, width - offset)
                score[..., selected] += probability[..., source] * weight
    score = score.reshape(n2, group, qlen, select_length).sum(dim=1)
    if mask is not None:
        score = score.masked_fill(
            mask[:qlen, :select_length][None], torch.finfo(torch.float32).max
        )
    return score


@register("executor_aclnn_nsa_compress_attention_double")
class NsaCompressAttention(BaseApi):
    def __call__(self, input_data: InputDataset, with_output=False):
        data = input_data.kwargs
        _prepare(data, cpu=self.device == "cpu")
        native_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[
            self.task_result.case_config.inputs[0].dtype
        ]
        high_precision = self.task_result.is_benchmark_task
        reference_dtype = torch.float32 if high_precision else native_dtype
        q, k, v = (data[name].float() for name in ("query", "key", "value"))
        qlens = _lengths(data["actualSeqQLenOptional"])
        klens = _lengths(data["actualCmpSeqKvLenOptional"])
        slens = _lengths(data["actualSelSeqKvLenOptional"])
        n1, n2 = q.shape[1], k.shape[1]
        group = n1 // n2
        attention, indices, maxima, sums = [], [], [], []
        count = int(data["selectBlockCount"])
        qs = ks = 0
        for qlen, klen, slen in zip(qlens, klens, slens):
            qi = q[qs : qs + qlen].transpose(0, 1)
            ki = k[ks : ks + klen].transpose(0, 1).repeat_interleave(group, dim=0)
            vi = v[ks : ks + klen].transpose(0, 1).repeat_interleave(group, dim=0)
            logits = (qi @ ki.transpose(-1, -2)) * float(data["scaleValue"])
            mask = data["attenMaskOptional"]
            if mask is not None:
                logits = logits.masked_fill(
                    mask[:qlen, :klen][None], -torch.finfo(torch.float32).max
                )
            maximum = logits.max(dim=-1, keepdim=True).values
            exponential = (logits - maximum).exp()
            total = exponential.sum(dim=-1, keepdim=True)
            probability = (exponential / total).to(reference_dtype)
            # Round the operands at reference_dtype, then accumulate PV in FP32.
            attention.append((probability.float() @ vi).transpose(0, 1))
            topk_mask = data["topkMaskOptional"]
            score = _importance(
                probability,
                n2,
                group,
                data["selectBlockSize"] // data["compressStride"],
                data["compressBlockSize"] // data["compressStride"],
                slen,
                topk_mask,
            )
            ranking = torch.argsort(score, dim=-1, descending=True, stable=True)
            selected = ranking[..., :count].sort(dim=-1).values
            indices.append(selected.transpose(0, 1).to(torch.int32))
            maxima.append(maximum.expand(n1, qlen, 8).contiguous().reshape(-1))
            sums.append(total.expand(n1, qlen, 8).contiguous().reshape(-1))
            qs, ks = qs + qlen, ks + klen
        stats_shape = (q.shape[0], n1, 8)
        return (
            torch.cat(maxima).reshape(stats_shape),
            torch.cat(sums).reshape(stats_shape),
            torch.cat(attention).to(reference_dtype),
            torch.cat(indices),
        )

    def get_cpp_func_signature_type(self):
        return SIGNATURE


@register("aclnn_nsa_compress_attention_double")
class AclnnNsaCompressAttention(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        _prepare(input_data.kwargs)
        inputs, packages = super().init_by_input_data(input_data)
        for index, name in ((3, "attenMaskOptional"), (4, "topkMaskOptional")):
            if input_data.kwargs[name] is None:
                inputs[index] = ctypes.POINTER(AclTensor)()
        return inputs, packages

    def get_cpp_func_signature_type(self):
        return SIGNATURE

    def after_call(self, output_packages):
        outputs = [self.acl_tensor_to_torch(package) for package in output_packages]
        assert len(outputs) == 4
        assert outputs[3].dtype == torch.int32
        outputs[3] = outputs[3].sort(dim=-1).values
        return outputs
