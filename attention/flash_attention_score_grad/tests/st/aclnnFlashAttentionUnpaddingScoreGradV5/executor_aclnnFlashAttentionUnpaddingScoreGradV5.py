#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""ATK reference and ACLNN adapter for packed TND attention gradients."""

import ctypes
from itertools import pairwise

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclIntArray, TensorPtr


SIGNATURE = (
    "aclnnStatus aclnnFlashAttentionUnpaddingScoreGradV5GetWorkspaceSize("
    "const aclTensor *query, const aclTensor *queryRope, const aclTensor *keyIn, "
    "const aclTensor *keyInRope, const aclTensor *value, const aclTensor *dy, "
    "const aclTensor *pseShiftOptional, const aclTensor *dropMaskOptional, "
    "const aclTensor *paddingMaskOptional, const aclTensor *attenMaskOptional, "
    "const aclTensor *softmaxMaxOptional, const aclTensor *softmaxSumOptional, "
    "const aclTensor *softmaxInOptional, const aclTensor *attentionInOptional, "
    "const aclTensor *sinkInOptional, const aclIntArray *prefixOptional, "
    "const aclIntArray *actualSeqQLenOptional, const aclIntArray *actualSeqKvLenOptional, "
    "const aclIntArray *qStartIdxOptional, const aclIntArray *kvStartIdxOptional, "
    "double scaleValue, double keepProb, int64_t preTokens, int64_t nextTokens, "
    "int64_t headNum, char *inputLayout, int64_t innerPrecise, int64_t sparseMode, "
    "int64_t pseType, char *softmaxInLayout, const aclTensor *dqOut, "
    "const aclTensor *dqRopeOut, const aclTensor *dkOut, const aclTensor *dkRopeOut, "
    "const aclTensor *dvOut, const aclTensor *dpseOut, const aclTensor *dsinkOut, "
    "uint64_t *workspaceSize, aclOpExecutor **executor)"
)
INPUT_COUNT = 30
OPTIONAL_TENSORS = (
    (1, "queryRope"),
    (3, "keyInRope"),
    (6, "pseShiftOptional"),
    (7, "dropMaskOptional"),
    (8, "paddingMaskOptional"),
    (9, "attenMaskOptional"),
    (12, "softmaxInOptional"),
    (14, "sinkInOptional"),
)


def declared_dtype(case_config):
    return {"fp16": torch.float16, "bf16": torch.bfloat16}[case_config.inputs[0].dtype]


def present(tensor):
    return tensor is not None and tensor.numel() != 0


def sequence_slices(ends):
    return (slice(start, end) for start, end in pairwise((0, *ends)))


def dense_mask(rows, columns, device):
    q_idx = torch.arange(rows, device=device)[:, None]
    k_idx = torch.arange(columns, device=device)[None, :]
    return ((3 * q_idx + k_idx) % 7 == 3) & (k_idx != 0)


def blocks(args, dtype, device):
    """Unpack each batch independently and map query heads to their KV groups."""
    q, k, v, dy = (
        args[name].to(device=device, dtype=dtype).transpose(0, 1)
        for name in ("query", "keyIn", "value", "dy")
    )
    group = q.size(0) // k.size(0)
    sink = args["sinkInOptional"]
    sink = (
        sink.to(device=device, dtype=torch.float32)[:, None, None]
        if present(sink)
        else None
    )
    qr, kr = args["queryRope"], args["keyInRope"]
    if present(qr):
        qr = qr.to(device=device, dtype=dtype).transpose(0, 1)
        kr = kr.to(device=device, dtype=dtype).transpose(0, 1)
    mask = args["attenMaskOptional"]
    for qs, ks in zip(
        sequence_slices(args["actualSeqQLenOptional"]),
        sequence_slices(args["actualSeqKvLenOptional"]),
        strict=True,
    ):
        sq, sk = qs.stop - qs.start, ks.stop - ks.start
        local_mask = None
        if present(mask):
            if args["sparseMode"] == 3:
                # Compressed right-down causal mask is aligned per sequence pair.
                rows = torch.arange(sq, device=device)[:, None]
                cols = torch.arange(sk, device=device)[None, :]
                local_mask = cols > rows + sk - sq
            else:
                local_mask = dense_mask(sq, sk, device)
        yield (
            q[:, qs],
            k[:, ks].repeat_interleave(group, dim=0),
            v[:, ks].repeat_interleave(group, dim=0),
            dy[:, qs],
            qr[:, qs] if present(qr) else None,
            kr[:, ks].repeat_interleave(group, dim=0) if present(kr) else None,
            local_mask,
            sink,
            group,
        )


def matmul(left, right, input_dtype, compute_dtype, device):
    if device.type == "npu":
        return torch.bmm(
            left.to(input_dtype).contiguous(),
            right.to(input_dtype).contiguous(),
            out_dtype=torch.float32,
        )
    return torch.bmm(left.to(compute_dtype), right.to(compute_dtype))


def score(block, scale, mm):
    q, k, _, _, qr, kr, mask, _, _ = block
    logits = mm(q, k.transpose(1, 2))
    if qr is not None:
        logits = logits + mm(qr, kr.transpose(1, 2))
    logits = logits * scale
    return logits if mask is None else logits.masked_fill(mask, -torch.inf)


def prepare_forward(args, dtype, pack_cache=False):
    """Build matching forward caches from the exact quantized inputs on the host."""
    maxima, sums, outputs = [], [], []
    cpu = torch.device("cpu")

    def mm(left, right):
        return matmul(left, right, dtype, torch.float32, cpu)

    for block in blocks(args, dtype, cpu):
        _, _, v, _, _, _, _, sink, _ = block
        logits = score(block, args["scaleValue"], mm)
        maximum = logits.amax(dim=-1, keepdim=True)
        if sink is not None:
            maximum = torch.maximum(maximum, sink)
        numerator = (logits - maximum).exp()
        denominator = numerator.sum(dim=-1, keepdim=True)
        if sink is not None:
            denominator = denominator + (sink - maximum).exp()
        probabilities = (numerator / denominator).to(dtype)
        maxima.append(maximum.transpose(0, 1))
        sums.append(denominator.transpose(0, 1))
        outputs.append(mm(probabilities, v).to(dtype).transpose(0, 1))

    device = args["query"].device
    mask = args["attenMaskOptional"]
    if present(mask):
        if args["sparseMode"] == 3:
            mask = torch.ones(mask.shape, dtype=torch.bool).triu(1)
        else:
            mask = dense_mask(*mask.shape, cpu)
        args["attenMaskOptional"] = mask.to(device)
    args["attentionInOptional"] = torch.cat(outputs).contiguous().to(device)
    for name, pieces in (("softmaxMaxOptional", maxima), ("softmaxSumOptional", sums)):
        if pack_cache:
            # The default TND ACLNN cache is declared as [T,N,8], with
            # each batch stored in head-major order (N,Sq_i,8).
            packed = torch.cat(
                [piece.transpose(0, 1).reshape(-1, 1) for piece in pieces]
            )
            cache = packed.reshape(*args["query"].shape[:2], 1).expand(-1, -1, 8)
        else:
            cache = torch.cat(pieces).expand(-1, -1, 8)
        args[name] = cache.contiguous().to(device)


def gradients(args, dtype, device, high_precision):
    """Compare NPU primitive composition against an independent FP64 softmax."""
    compute_dtype = torch.float64 if high_precision else torch.float32
    scale = args["scaleValue"]
    dq, dk, dv, dqr, dkr, dsink = [], [], [], [], [], []

    def mm(left, right):
        return matmul(left, right, dtype, compute_dtype, device)

    offset = 0
    for block in blocks(args, dtype, device):
        q, k, v, dy, qr, kr, _, sink, group = block
        logits = score(block, scale, mm)
        dp = mm(dy, v.transpose(1, 2))
        token_slice = slice(offset, offset + q.size(1))
        offset += q.size(1)
        if high_precision:
            if sink is None:
                p = logits.softmax(dim=-1)
                p_sink = None
            else:
                joint = torch.cat(
                    (logits, sink.expand(-1, q.size(1), 1)), dim=-1
                ).softmax(dim=-1)
                p, p_sink = joint[..., :-1], joint[..., -1:]
            center = (dp * p).sum(dim=-1, keepdim=True)
        else:
            cache_max = args["softmaxMaxOptional"]
            cache_sum = args["softmaxSumOptional"]
            maximum = cache_max[token_slice, :, :1].to(device).transpose(0, 1)
            denominator = cache_sum[token_slice, :, :1].to(device).transpose(0, 1)
            p = (logits - maximum).exp() / denominator
            p_sink = (sink - maximum).exp() / denominator if sink is not None else None
            out = args["attentionInOptional"][token_slice].to(device).transpose(0, 1)
            center = (dy.float() * out.float()).sum(dim=-1, keepdim=True)
        ds = p * (dp - center)

        def reduce_groups(gradient):
            return gradient.unflatten(0, (-1, group)).sum(dim=1).transpose(0, 1)

        dq.append((mm(ds, k) * scale).transpose(0, 1))
        dk.append(reduce_groups(mm(ds.transpose(1, 2), q) * scale))
        dv.append(reduce_groups(mm(p.transpose(1, 2), dy)))
        if qr is not None:
            dqr.append((mm(ds, kr) * scale).transpose(0, 1))
            dkr.append(reduce_groups(mm(ds.transpose(1, 2), qr) * scale))
        if p_sink is not None:
            dsink.append(-(p_sink * (p * dp).sum(dim=-1, keepdim=True)).sum(dim=(1, 2)))

    output_dtype = torch.float64 if high_precision else dtype
    outputs = tuple(
        torch.cat(parts).to(output_dtype).contiguous()
        for parts in (dq, dqr, dk, dkr, dv)
        if parts
    )
    if dsink:
        outputs += (torch.stack(dsink).sum(dim=0).to(compute_dtype),)
    return outputs


@register("executor_flash_attention_unpadding_score_grad_v5")
class FlashAttentionUnpaddingScoreGradV5Reference(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        if self.device != "cpu":
            prepare_forward(
                input_data.kwargs, declared_dtype(self.task_result.case_config)
            )

    def __call__(self, input_data: InputDataset, with_output=False):
        high_precision = self.device == "cpu"
        device = torch.device("cpu" if high_precision else f"npu:{self.device_id}")
        return gradients(
            input_data.kwargs,
            declared_dtype(self.task_result.case_config),
            device,
            high_precision,
        )


@register("aclnn_flash_attention_unpadding_score_grad_v5")
class FlashAttentionUnpaddingScoreGradV5Aclnn(AclnnBaseApi):
    @classmethod
    def get_cpp_func_signature_type(cls):
        return SIGNATURE

    def init_by_input_data(self, input_data: InputDataset):
        args = input_data.kwargs
        prepare_forward(
            args, declared_dtype(self.task_result.case_config), pack_cache=True
        )
        has_rope = present(args["queryRope"])
        has_sink = present(args["sinkInOptional"])
        bound, outputs = super().init_by_input_data(input_data)
        bound = list(bound)
        for index, name in OPTIONAL_TENSORS:
            if not present(args[name]):
                bound[index] = TensorPtr()
        # The case suite does not use prefix or global sequence offsets.
        for index in (15, 18, 19):
            bound[index] = ctypes.POINTER(AclIntArray)()
        bound[20] = ctypes.c_double(args["scaleValue"])
        bound[21] = ctypes.c_double(args["keepProb"])

        # ATK allocates just the outputs returned by the reference. Restore
        # the positions of the optional outputs in the ACLNN C signature.
        active = (True, has_rope, True, has_rope, True, False, has_sink)
        if len(bound) != INPUT_COUNT + sum(active):
            raise ValueError("Unexpected number of bound V5 inputs or outputs")
        compact = iter(bound[INPUT_COUNT:])
        return bound[:INPUT_COUNT] + [
            next(compact) if used else TensorPtr() for used in active
        ], outputs
