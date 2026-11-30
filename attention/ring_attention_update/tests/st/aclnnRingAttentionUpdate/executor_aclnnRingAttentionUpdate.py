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

"""ATK comparison for both softmax layouts of aclnnRingAttentionUpdateV2."""

import numpy as np
import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr


SIGNATURE = (
    "aclnnStatus aclnnRingAttentionUpdateV2GetWorkspaceSize("
    "const aclTensor *prevAttnOut, const aclTensor *prevSoftmaxMax, "
    "const aclTensor *prevSoftmaxSum, const aclTensor *curAttnOut, "
    "const aclTensor *curSoftmaxMax, const aclTensor *curSoftmaxSum, "
    "const aclTensor *actualSeqQlenOptional, char *inputLayoutOptional, "
    "char *inputSoftmaxLayoutOptional, const aclTensor *attnOutOut, "
    "const aclTensor *softmaxMaxOut, const aclTensor *softmaxSumOut, "
    "uint64_t *workspaceSize, aclOpExecutor **executor)"
)
SOFTMAX_INPUTS = (
    "prev_softmax_max",
    "prev_softmax_sum",
    "cur_softmax_max",
    "cur_softmax_sum",
)


def prepare_inputs(args):
    for name in SOFTMAX_INPUTS:
        tensor = args[name]
        # A FlashAttention row has one max and sum, repeated across eight lanes.
        tensor.copy_(tensor[..., :1].expand_as(tensor).clone())

    if args["input_layout"] == "TND":
        seq = args["actual_seq_qlen"]
        total = args["prev_attn_out"].size(0)
        # Retain the original V1 suite's sequence partitions with a local RNG.
        random = np.random.RandomState(33)
        interior = sorted(
            random.choice(range(1, total), seq.numel() - 2, replace=False)
        )
        seq.copy_(
            torch.tensor([0, *interior, total], dtype=seq.dtype, device=seq.device)
        )


def unpack_softmax(tensor, lengths):
    """Read the legacy per-batch [N,S_i,8] packing from a [T,N,8] tensor."""
    heads, lanes = tensor.shape[1:]
    pieces = tensor.reshape(-1, lanes).split([n * heads for n in lengths])
    return torch.cat(
        [
            part.reshape(heads, n, lanes).transpose(0, 1)
            for part, n in zip(pieces, lengths, strict=True)
        ]
    )


def pack_softmax(tensor, lengths):
    """Write updated statistics in the legacy physical order."""
    pieces = tensor.split(lengths)
    return torch.cat(
        [part.transpose(0, 1).reshape(-1, tensor.size(-1)) for part in pieces]
    ).reshape_as(tensor)


def ring_attention_update(args):
    prev = args["prev_attn_out"]
    cur = args["cur_attn_out"]
    layout = args["input_layout"]
    legacy = layout == "TND" and args["input_softmax_layout"] != "TND"
    stats = [args[name] for name in SOFTMAX_INPUTS]
    if legacy:
        lengths = args["actual_seq_qlen"].diff().tolist()
        stats = [unpack_softmax(tensor, lengths) for tensor in stats]

    prev_max, prev_sum, cur_max, cur_sum = stats
    maximum = torch.maximum(prev_max, cur_max)
    prev_sum = prev_sum * (prev_max - maximum).exp()
    cur_sum = cur_sum * (cur_max - maximum).exp()
    denominator = prev_sum + cur_sum
    prev_weight = prev_sum[..., :1] / denominator[..., :1]
    cur_weight = cur_sum[..., :1] / denominator[..., :1]

    if layout == "SBH":
        # [B,N,S,1] -> [S,B,N,1], matching a view of the hidden axis as N,D.
        heads = prev_weight.size(1)
        prev_weight = prev_weight.permute(2, 0, 1, 3)
        cur_weight = cur_weight.permute(2, 0, 1, 3)
        prev = prev.unflatten(-1, (heads, -1))
        cur = cur.unflatten(-1, (heads, -1))

    attn = (prev.float() * prev_weight + cur.float() * cur_weight).to(prev.dtype)
    if layout == "SBH":
        attn = attn.flatten(-2)
    if legacy:
        maximum = pack_softmax(maximum, lengths)
        denominator = pack_softmax(denominator, lengths)
    return attn, maximum, denominator


@register("executor_ring_attention_update_v2")
class RingAttentionUpdateV2Reference(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        prepare_inputs(input_data.kwargs)

    def __call__(self, input_data: InputDataset, with_output=False):
        return ring_attention_update(input_data.kwargs)


@register("aclnn_ring_attention_update_v2")
class RingAttentionUpdateV2Aclnn(AclnnBaseApi):
    @classmethod
    def get_cpp_func_signature_type(cls):
        return SIGNATURE

    def init_by_input_data(self, input_data: InputDataset):
        prepare_inputs(input_data.kwargs)
        arguments, outputs = super().init_by_input_data(input_data)
        if input_data.kwargs["input_layout"] == "SBH":
            arguments[6] = TensorPtr()
        return arguments, outputs
