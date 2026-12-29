# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Single-sequence sparse indexer gradients and KL loss for torch_npu."""

import torch


def _indices(sq, sk, template, mode):
    # Each row contains distinct visible keys followed by -1 padding.
    ids = torch.full_like(template, -1).view(sq, -1)
    generator = torch.Generator().manual_seed(42)
    for i in range(sq):
        visible = sk if mode == 0 else sk - sq + i + 1
        if visible < 1:
            raise ValueError("Expected at least one visible key per row")
        count = min(visible, ids.shape[-1])
        ids[i, :count] = torch.randperm(visible, generator=generator)[:count]
    return ids.reshape_as(template)


def _scores(query, key, indices, scale, query_rope, key_rope):
    q = query.double().reshape(-1, *query.shape[-2:])
    k = key.double().reshape(-1, key.shape[-1])
    if query_rope is not None:
        q = torch.cat((q, query_rope.double().reshape(*q.shape[:2], -1)), dim=-1)
        k = torch.cat((k, key_rope.double().reshape(len(k), -1)), dim=-1)
    ids = indices.long().reshape(len(q), -1)
    logits = torch.bmm(q, k[ids.clamp_min(0)].transpose(1, 2)) * scale
    return logits.masked_fill(ids[:, None, :] < 0, -torch.inf)


def _backward(
    query,
    key,
    query_index,
    key_index,
    weights,
    sparse_indices,
    softmax_max,
    softmax_sum,
    scale_value,
    *,
    query_rope=None,
    key_rope=None,
    low_precision=False,
    **kwargs,
):
    scores = _scores(query, key, sparse_indices, scale_value, query_rope, key_rope)
    maximum = softmax_max.reshape(*scores.shape[:2], 1)
    denom = softmax_sum.reshape_as(maximum)
    target = (torch.exp(scores - maximum) / denom).mean(1)

    dtype = query_index.dtype if low_precision else torch.float64
    q = query_index.to(dtype).reshape(len(scores), *query_index.shape[-2:])
    k = key_index.to(dtype).reshape(-1, key_index.shape[-1])
    ids = sparse_indices.long().reshape(len(q), -1)
    valid = ids >= 0
    selected = k[ids.clamp_min(0)]
    score = torch.bmm(q, selected.transpose(1, 2)).relu()
    w = weights.to(dtype).reshape(len(q), -1, 1)
    logits = (score * w).sum(1).masked_fill(~valid, -torch.inf)
    prob = logits.softmax(-1)
    loss = (
        target * (target.clamp_min(1e-8).log() - prob.double().clamp_min(1e-8).log())
    ).sum()
    grad = (prob - target).to(dtype)
    dw = torch.bmm(score, grad.unsqueeze(-1))
    ds = grad[:, None, :] * w * (score > 0)
    dq = torch.bmm(ds, selected)
    dk = torch.zeros_like(k)
    dk.index_add_(0, ids[valid], torch.bmm(ds.transpose(1, 2), q)[valid])
    return (
        dq.reshape_as(query_index),
        dk.reshape_as(key_index),
        dw.reshape_as(weights),
        loss.reshape(1),
    )


class SparseLightningIndexerGradKLLossSpec:
    golden = staticmethod(_backward)

    @staticmethod
    def customize_inputs(
        query,
        key,
        query_index,
        key_index,
        weights,
        sparse_indices,
        softmax_max,
        softmax_sum,
        scale_value,
        *,
        query_rope=None,
        key_rope=None,
        sparse_mode,
        **kwargs,
    ):
        sq, sk = query.shape[-3], key.shape[-3]
        indices = _indices(sq, sk, sparse_indices, sparse_mode)
        scores = _scores(query, key, indices, scale_value, query_rope, key_rope)
        maximum = scores.amax(-1, keepdim=True)
        denom = torch.exp(scores - maximum).sum(-1)
        return (
            query,
            key,
            query_index,
            key_index,
            weights,
            indices,
            maximum.reshape_as(softmax_max).float(),
            denom.reshape_as(softmax_sum).float(),
            query_rope,
            key_rope,
        )

    @staticmethod
    def compare(*outputs, compare_context=None, **kwargs):
        from ttk.core_modules.common.comparison import get_comparison
        from ttk.core_modules.common.comparison.resolve import resolve_tolerance
        from ttk.utilities.dtypes import numpy_to_torch_tensor

        if len(outputs) != 8:
            raise ValueError("Expected 4 actual and 4 golden outputs")
        inputs = [
            v if v is None or torch.is_tensor(v) else numpy_to_torch_tensor(v)
            for v in compare_context.input_tensors
        ]
        reference = _backward(
            *inputs[:8],
            query_rope=inputs[8],
            key_rope=inputs[9],
            low_precision=True,
            **compare_context.attributes,
        )
        results = []
        for i, (actual, golden) in enumerate(zip(outputs[:4], outputs[4:])):
            if actual.shape != golden.shape:
                raise ValueError(
                    f"Output {i} shape mismatch: {actual.shape} vs {golden.shape}"
                )
            if i < 3:
                dtype = str(reference[i].dtype).split(".")[-1]
                policy = {dtype: {"standard": "cross_check", "level": "L0"}}
                params = resolve_tolerance(policy, None, None, [dtype], "cross_check")[
                    0
                ].params
                check = get_comparison("cross_check")(
                    actual, golden, i, dtype, params, third_party=reference[i]
                )
            else:
                check = get_comparison("isclose")(actual, golden, i, "float32")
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
    "torch_npu.npu_sparse_lightning_indexer_grad_kl_loss": "SparseLightningIndexerGradKLLossSpec"
}
