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

import math

import torch
import torch_npu
import cann_ops_transformer_custom


def main():
    ops = torch.ops.cann_ops_transformer
    batch, rows, heads, dim, topk = 1, 2, 64, 512, 128
    q = torch.zeros((batch, rows, heads, dim), dtype=torch.uint8, device="npu")
    kv = torch.zeros((batch, topk, 1, dim), dtype=torch.uint8, device="npu")
    indices = torch.arange(topk, dtype=torch.int32).repeat(batch, rows, 1, 1).npu()
    descale = torch.ones(1, dtype=torch.float32, device="npu")
    common = dict(
        quant_mode=1,
        layout_q="BSND",
        layout_kv="BSND",
        seqused_q=torch.tensor([rows], dtype=torch.int32).npu(),
        seqused_ori_kv=torch.tensor([topk], dtype=torch.int32).npu(),
        ori_topk_length=torch.full((batch, rows, 1), topk, dtype=torch.int32).npu(),
    )

    metadata = ops.quant_sparse_flash_mla_metadata_v2(
        num_heads_q=heads,
        num_heads_kv=1,
        head_dim=dim,
        batch_size=batch,
        max_seqlen_q=rows,
        max_seqlen_ori_kv=topk,
        ori_topk=topk,
        has_ori_kv=True,
        has_cmp_kv=False,
        **common,
    )
    output, lse = ops.quant_sparse_flash_mla_v2(
        q=q,
        ori_kv=kv,
        q_descale=descale,
        ori_kv_descale=descale,
        ori_sparse_indices=indices,
        metadata=metadata,
        softmax_scale=dim**-0.5,
        return_softmax_lse=True,
        **common,
    )
    torch.testing.assert_close(output.cpu(), torch.zeros(q.shape, dtype=torch.bfloat16))
    torch.testing.assert_close(
        lse.cpu(), torch.full((batch, 1, rows, heads), math.log(topk))
    )
    print("Metadata, output and LSE shapes", metadata.shape, output.shape, lse.shape)


if __name__ == "__main__":
    main()
