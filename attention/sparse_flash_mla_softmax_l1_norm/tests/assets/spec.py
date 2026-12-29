# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Sparse and dense MLA softmax L1 norm for single-sequence arch35 cases."""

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


def _scores(q, k, scale, mask_mode, cmp_ratio, residual, indices):
    query = q.double().reshape(-1, *q.shape[-2:])
    keys = k.double().reshape(-1, k.shape[-1])
    visible = _visible(q, k, mask_mode, cmp_ratio, residual)
    scores = query @ keys.T * scale
    if indices is not None:
        ids = indices.reshape(len(query), -1).long()
        visible = visible.gather(1, ids)
        scores = scores.gather(2, ids[:, None, :].expand(-1, query.shape[1], -1))
    return scores.masked_fill(~visible[:, None, :], -torch.inf)


class SparseFlashMlaSoftmaxL1NormSpec:
    @staticmethod
    def customize_inputs(
        q,
        k,
        softmax_lse,
        *,
        softmax_scale,
        mask_mode,
        cmp_ratio,
        residual,
        sparse_indices=None,
        **kwargs,
    ):
        if sparse_indices is not None:
            # Choose distinct keys out of order, within the earliest query's causal prefix.
            count = int(_visible(q, k, mask_mode, cmp_ratio, residual)[0].sum())
            topk = sparse_indices.shape[-1]
            if count < topk:
                raise ValueError("The first query needs at least topk visible keys")
            indices = torch.randperm(
                count, generator=torch.Generator().manual_seed(42)
            )[:topk]
            sparse_indices.copy_(indices)
        scores = _scores(
            q, k, softmax_scale, mask_mode, cmp_ratio, residual, sparse_indices
        )
        lse = torch.logsumexp(scores, dim=-1).reshape_as(softmax_lse).float()
        residual_k = (
            torch.tensor([residual], dtype=torch.int32) if cmp_ratio > 1 else None
        )
        return (
            q,
            k,
            lse,
            sparse_indices,
            _lengths(q),
            _lengths(k),
            None,
            None,
            residual_k,
            None,
            None,
        )

    @staticmethod
    def golden(
        q,
        k,
        softmax_lse,
        *,
        softmax_scale,
        mask_mode,
        cmp_ratio,
        cmp_residual_k=None,
        sparse_indices=None,
        **kwargs,
    ):
        residual = 0 if cmp_residual_k is None else cmp_residual_k.item()
        scores = _scores(
            q, k, softmax_scale, mask_mode, cmp_ratio, residual, sparse_indices
        )
        lse = softmax_lse.double().reshape(*scores.shape[:2], 1)
        prob = torch.exp(scores - lse)
        return prob.mean(dim=1).reshape(*q.shape[:-2], 1, scores.shape[-1])

    @staticmethod
    def npu_preprocess(
        q,
        k,
        *args,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        cmp_residual_k=None,
        layout_q,
        layout_k,
        mask_mode,
        cmp_ratio,
        sparse_indices=None,
        topk_length=None,
        **kwargs,
    ):
        metadata = (
            torch.ops.cann_ops_transformer.sparse_flash_mla_softmax_l1_norm_metadata(
                q.shape[-2],
                k.shape[-2],
                q.shape[-1],
                batch_size=1,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                cmp_residual_k=cmp_residual_k,
                max_seqlen_q=q.shape[-3],
                max_seqlen_k=k.shape[-3],
                topk=0 if sparse_indices is None else sparse_indices.shape[-1],
                topk_length=topk_length,
                layout_q=layout_q,
                layout_k=layout_k,
                mask_mode=mask_mode,
                cmp_ratio=cmp_ratio,
            )
        )
        return {"metadata": metadata}


__spec__ = {
    "torch.ops.cann_ops_transformer.sparse_flash_mla_softmax_l1_norm": "SparseFlashMlaSoftmaxL1NormSpec"
}
