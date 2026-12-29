# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""TTK E2E reference for sparse Lightning Indexer KL loss backward on Ascend 950."""

import torch


def _prefix(lengths):
    return torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32)


def _masked_softmax(logits, valid):
    # A query before the first complete compression group has no visible key.
    masked = logits.masked_fill(~valid, -torch.inf)
    masked = masked.masked_fill(~valid.any(dim=-1, keepdim=True), 0)
    return masked.softmax(dim=-1).masked_fill(~valid, 0)


def _backward(
    q,
    k,
    w,
    sparse_indices,
    attn_softmax_l1_norm,
    *,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    low_precision=False,
    **kwargs,
):
    dtype = torch.float32 if low_precision else torch.float64
    mm_dtype = q.dtype if low_precision else dtype
    query = q.to(mm_dtype).reshape(-1, *q.shape[-2:])
    key = k.to(mm_dtype).reshape(-1, k.shape[-1])
    weight = w.to(dtype).reshape(-1, w.shape[-1])
    ids = sparse_indices.long().reshape(len(query), -1)
    target = attn_softmax_l1_norm.to(dtype).reshape_as(ids)
    valid = ids >= 0

    # Indices are local to each batch. Convert to packed offsets for gather and scatter-add.
    if q.ndim == 4:
        offsets = torch.arange(q.shape[0]).repeat_interleave(q.shape[1]) * k.shape[1]
    else:
        offsets = cu_seqlens_k[:-1].repeat_interleave(cu_seqlens_q.diff())
    absolute = (ids + offsets[:, None]).masked_fill(~valid, 0)
    selected = key[absolute]
    score = torch.bmm(query, selected.transpose(1, 2)).relu()
    logits = (score * weight.unsqueeze(-1)).sum(1)
    # Round the head reduction in the low-precision reference, as in the ATK benchmark.
    prob = _masked_softmax(logits.to(mm_dtype).to(dtype), valid)
    # Sparse attention can carry less than unit mass across the selected keys.
    grad = prob * target.sum(-1, keepdim=True) - target
    dw = torch.bmm(score, grad.to(mm_dtype).unsqueeze(-1)).to(dtype)
    ds = (grad[:, None, :] * weight.unsqueeze(-1) * (score > 0)).to(mm_dtype)
    dq = torch.bmm(ds, selected)
    dk = torch.zeros_like(key, dtype=dtype)
    contributions = torch.bmm(ds.transpose(1, 2), query).to(dtype)
    dk.index_add_(0, absolute[valid], contributions[valid])
    return (
        dq.reshape_as(q),
        dk.to(mm_dtype).reshape_as(k),
        dw.reshape_as(w),
        prob.reshape_as(attn_softmax_l1_norm),
    )


class SparseLightningIndexerKLLossGradSpec:
    golden = staticmethod(_backward)

    @staticmethod
    def customize_inputs(
        q,
        k,
        w,
        sparse_indices,
        attn_softmax_l1_norm,
        *,
        layout_q,
        layout_k,
        mask_mode,
        cmp_ratio,
        q_lengths,
        k_lengths,
        residuals,
        target_mass=1.0,
        **kwargs,
    ):
        batch = len(q_lengths)
        if (
            layout_q != layout_k
            or k.shape[-2] != 1
            or not (batch == len(k_lengths) == len(residuals))
        ):
            raise ValueError(
                "Expected matching layouts, one KV head and one length per batch"
            )
        if layout_q == "TND":
            if sum(q_lengths) != q.shape[0] or sum(k_lengths) != k.shape[0]:
                raise ValueError("Packed lengths must match the Q and K token counts")
            cu_q, cu_k = _prefix(q_lengths), _prefix(k_lengths)
        else:
            if (
                list(q_lengths) != [q.shape[1]] * q.shape[0]
                or list(k_lengths) != [k.shape[1]] * k.shape[0]
            ):
                raise ValueError("BSND cases use the full allocated lengths")
            cu_q = cu_k = None

        topk = sparse_indices.shape[-1]
        ids = torch.full_like(sparse_indices, -1).view(-1, topk)
        generator = torch.Generator().manual_seed(42)
        start = 0
        for sq, sk, residual in zip(q_lengths, k_lengths, residuals):
            if not 0 <= residual < cmp_ratio:
                raise ValueError("Compression residual must be smaller than cmp_ratio")
            for i in range(sq):
                visible = sk
                if mask_mode == 3:
                    visible = max(
                        0, (sk * cmp_ratio + residual - sq + i + 1) // cmp_ratio
                    )
                count = min(visible, topk)
                ids[start + i, :count] = torch.randperm(visible, generator=generator)[
                    :count
                ]
            start += sq
        indices = ids.view_as(sparse_indices)
        target = _masked_softmax(attn_softmax_l1_norm, indices >= 0) * target_mass
        residual_k = (
            torch.tensor(residuals, dtype=torch.int32) if cmp_ratio > 1 else None
        )
        return q, k, w, indices, target, cu_q, cu_k, None, None, residual_k, None

    @staticmethod
    def npu_preprocess(
        q,
        k,
        w,
        sparse_indices,
        attn_softmax_l1_norm,
        *,
        q_lengths,
        k_lengths,
        layout_q,
        layout_k,
        mask_mode,
        cmp_ratio,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        cmp_residual_k=None,
        **kwargs,
    ):
        metadata = torch.ops.cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad_metadata(
            q.shape[-2],
            k.shape[-2],
            q.shape[-1],
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            cmp_residual_k=cmp_residual_k,
            batch_size=len(q_lengths),
            max_seqlen_q=max(q_lengths),
            max_seqlen_k=max(k_lengths),
            topk=sparse_indices.shape[-1],
            layout_q=layout_q,
            layout_k=layout_k,
            mask_mode=mask_mode,
            cmp_ratio=cmp_ratio,
        )
        return {"metadata": metadata}

    @staticmethod
    def compare(*outputs, compare_context=None, **kwargs):
        from ttk.core_modules.common.comparison import get_comparison
        from ttk.core_modules.common.comparison.resolve import resolve_tolerance
        from ttk.utilities.dtypes import numpy_to_torch_tensor

        if len(outputs) != 8:
            raise ValueError("Expected four actual and four golden outputs")
        inputs = [
            v if v is None or torch.is_tensor(v) else numpy_to_torch_tensor(v)
            for v in compare_context.input_tensors
        ]
        reference = _backward(
            *inputs[:5],
            cu_seqlens_q=inputs[5],
            cu_seqlens_k=inputs[6],
            low_precision=True,
        )
        # Match the ATK double benchmark limits for all outputs (max RE 2, mean RE 1.2, RMSE 1.2).
        results = []
        for i, (actual, golden) in enumerate(zip(outputs[:4], outputs[4:])):
            if actual.shape != golden.shape:
                raise ValueError(
                    f"Output {i} shape mismatch: {actual.shape} vs {golden.shape}"
                )
            dtype = str(reference[i].dtype).split(".")[-1]
            policy = {dtype: {"standard": "cross_check", "level": "L2"}}
            params = resolve_tolerance(policy, None, None, [dtype], "cross_check")[
                0
            ].params
            check = get_comparison("cross_check")(
                actual, golden, i, dtype, params, third_party=reference[i]
            )
            precision, log, passed, metrics = check.compare()
            results.append(
                {
                    "pass": passed,
                    "precision": precision,
                    "metrics": metrics,
                    "error_info": None if passed else log,
                }
            )
        return results


__spec__ = {
    "torch.ops.cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad": "SparseLightningIndexerKLLossGradSpec"
}
