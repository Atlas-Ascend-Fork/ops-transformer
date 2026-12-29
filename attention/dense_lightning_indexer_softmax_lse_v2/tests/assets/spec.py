# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Single-sequence dense Lightning Indexer LSE for the arch35 V2 kernel."""

import torch


def _lengths(x):
    if x.ndim == 3:
        return torch.tensor([0, x.shape[0]], dtype=torch.int32)
    if x.shape[0] != 1:
        raise ValueError("Expected a single sequence")
    return None


def _visible(q, k, mask_mode, cmp_ratio, residual):
    sq, sk = q.shape[-3], k.shape[-3]
    if mask_mode == 0:
        return torch.ones(sq, sk, dtype=torch.bool)
    # Compressed key j becomes visible once its last original token is visible.
    end = sk * cmp_ratio + residual - sq + torch.arange(1, sq + 1)
    return torch.arange(1, sk + 1) * cmp_ratio <= end[:, None]


class DenseLightningIndexerSoftmaxLseV2Spec:
    @staticmethod
    def customize_inputs(
        query_index, key_index, weight, *, cmp_ratio, residual, **kwargs
    ):
        residual_k = (
            torch.tensor([residual], dtype=torch.int32) if cmp_ratio > 1 else None
        )
        return (
            query_index,
            key_index,
            weight,
            _lengths(query_index),
            _lengths(key_index),
            None,
            None,
            residual_k,
            None,
        )

    @staticmethod
    def golden(
        query_index,
        key_index,
        weight,
        *,
        mask_mode,
        cmp_ratio,
        cmp_residual_k=None,
        **kwargs,
    ):
        q, k = query_index, key_index
        keys = k.double().reshape(-1, k.shape[-1])
        score = (q.double() @ keys.T).relu()
        logits = (score * weight.double().unsqueeze(-1)).sum(dim=-2)
        residual = 0 if cmp_residual_k is None else cmp_residual_k.item()
        visible = _visible(q, k, mask_mode, cmp_ratio, residual)
        return torch.logsumexp(
            logits.masked_fill(~visible, -torch.inf), dim=-1
        ).unsqueeze(-2)

    @staticmethod
    def npu_preprocess(
        query_index,
        key_index,
        *args,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        cmp_residual_k=None,
        layout_q,
        layout_k,
        mask_mode,
        cmp_ratio,
        **kwargs,
    ):
        metadata = (
            torch.ops.cann_ops_transformer.dense_lightning_indexer_softmax_lse_metadata(
                query_index.shape[-2],
                key_index.shape[-2],
                query_index.shape[-1],
                batch_size=1,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                cmp_residual_k=cmp_residual_k,
                max_seqlen_q=query_index.shape[-3],
                max_seqlen_k=key_index.shape[-3],
                layout_q=layout_q,
                layout_k=layout_k,
                mask_mode=mask_mode,
                cmp_ratio=cmp_ratio,
            )
        )
        return {"metadata": metadata}


__spec__ = {
    "torch.ops.cann_ops_transformer.dense_lightning_indexer_softmax_lse": "DenseLightningIndexerSoftmaxLseV2Spec"
}
