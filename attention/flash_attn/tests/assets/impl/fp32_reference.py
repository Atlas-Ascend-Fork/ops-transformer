#!/usr/bin/python
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent FP32 arithmetic for FlashAttn three-way comparison."""

import torch
from .golden import FlashAttnGolden


class FP32Reference(FlashAttnGolden):
    def forward_golden(self, q, k, v, **kwargs):
        kwargs["compute_mode"] = "full"
        return super().forward_golden(q.float(), k.float(), v.float(), **kwargs)

    def _attention(self, q, k, v, scale, tile_size, mask_fn, sink, dropout=None):
        # Each sequence/head uses the complete score matrix, without online softmax.
        rows, length = q.shape[0], k.shape[0]
        scores = torch.mm(q.float(), k.float().T) * scale
        mask = mask_fn(0, rows, 0, length)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        if sink is not None:
            scores = torch.cat((scores, sink.float().expand(rows, 1)), dim=-1)
        lse = torch.logsumexp(scores, dim=-1)
        empty = torch.isneginf(lse)
        # Avoid softmax(-inf, ..., -inf); these rows have zero attention.
        probabilities = torch.softmax(scores.masked_fill(empty[:, None], 0.0), dim=-1)
        probabilities = probabilities.masked_fill(empty[:, None], 0.0)
        probabilities = probabilities[:, :length]
        if dropout is not None:
            probabilities = dropout(probabilities, 0, rows, 0, length)
        output = torch.mm(probabilities, v.float())
        return output, lse.masked_fill(empty, float("inf"))
