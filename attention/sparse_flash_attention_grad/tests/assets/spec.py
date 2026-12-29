# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Sparse attention backward with per-query token indices and saved forward statistics."""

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
    value,
    sparse_indices,
    d_out,
    out,
    softmax_max,
    softmax_sum,
    scale_value,
    sparse_block_size,
    *,
    query_rope=None,
    key_rope=None,
    low_precision=False,
    **kwargs,
):
    if sparse_block_size != 1:
        raise ValueError("Expected token indices")
    scores = _scores(query, key, sparse_indices, scale_value, query_rope, key_rope)
    sq, h, _ = scores.shape
    sk = key.shape[-3]
    ids = sparse_indices.long().reshape(sq, -1)
    valid = ids >= 0
    idx = ids.clamp_min(0)
    prob = torch.exp(scores - softmax_max.reshape(sq, h, 1)) / softmax_sum.reshape(
        sq, h, 1
    )
    dy = d_out.double().reshape(sq, h, -1)
    delta = (dy * out.double().reshape_as(dy)).sum(-1, keepdim=True)
    dp = torch.bmm(dy, value.double().reshape(sk, -1)[idx].transpose(1, 2))
    ds = prob * (dp - delta)
    dtype = query.dtype if low_precision else torch.float64
    ds = ds.to(dtype)

    def scatter(grad, base):
        result = torch.zeros((sk, grad.shape[-1]), dtype=torch.float64)
        result.index_add_(0, ids[valid], grad[valid].double())
        return result.reshape_as(base)

    def gradients(q, k):
        dq = torch.bmm(ds, k.to(dtype).reshape(sk, -1)[idx]).double() * scale_value
        dk = torch.bmm(ds.transpose(1, 2), q.to(dtype).reshape(sq, h, -1))
        return dq.reshape_as(q).to(dtype), (scatter(dk, k) * scale_value).to(dtype)

    dq, dk = gradients(query, key)
    dv = scatter(torch.bmm(prob.to(dtype).transpose(1, 2), dy.to(dtype)), value).to(
        dtype
    )
    dqr, dkr = gradients(query_rope, key_rope)
    return dq, dk, dv, dqr, dkr


class SparseFlashAttentionGradSpec:
    # ACLNN keeps the saved forward "out" tensor in its original input position.
    @staticmethod
    def golden(
        query,
        key,
        value,
        indices,
        dout,
        out,
        maximum,
        denom,
        seq_q,
        seq_k,
        query_rope,
        key_rope,
        scale,
        block_size,
        *args,
        **kwargs,
    ):
        return _backward(
            query,
            key,
            value,
            indices,
            dout,
            out,
            maximum,
            denom,
            scale,
            block_size,
            query_rope=query_rope,
            key_rope=key_rope,
        )

    @staticmethod
    def customize_inputs(
        query,
        key,
        value,
        sparse_indices,
        d_out,
        out,
        softmax_max,
        softmax_sum,
        seq_q,
        seq_k,
        query_rope,
        key_rope,
        scale_value,
        sparse_block_size,
        layout,
        sparse_mode,
        *args,
        **kwargs,
    ):
        # The arch35 MLA path uses the same data for K and V, with separate gradients.
        value = key.clone()
        sq, sk = query.shape[-3], key.shape[-3]
        indices = _indices(sq, sk, sparse_indices, sparse_mode)
        scores = _scores(query, key, indices, scale_value, query_rope, key_rope)
        maximum = scores.amax(-1, keepdim=True)
        exp = torch.exp(scores - maximum)
        denom = exp.sum(-1, keepdim=True)
        ids = indices.long().reshape(sq, -1).clamp_min(0)
        saved = torch.bmm(exp / denom, value.double().reshape(sk, -1)[ids])
        seq_q = torch.tensor([sq], dtype=torch.int32) if layout == "TND" else None
        seq_k = torch.tensor([sk], dtype=torch.int32) if layout == "TND" else None
        return (
            query,
            key,
            value,
            indices,
            d_out,
            saved.reshape_as(out).to(out.dtype),
            maximum.reshape_as(softmax_max).float(),
            denom.reshape_as(softmax_sum).float(),
            seq_q,
            seq_k,
            query_rope,
            key_rope,
        )

    @staticmethod
    def compare(*outputs, compare_context=None, **kwargs):
        from ttk.core_modules.common.comparison import get_comparison
        from ttk.core_modules.common.comparison.resolve import resolve_tolerance
        from ttk.utilities.dtypes import numpy_to_torch_tensor

        if len(outputs) != 10:
            raise ValueError("Expected 5 actual and 5 golden outputs")
        inputs = [
            v if v is None or torch.is_tensor(v) else numpy_to_torch_tensor(v)
            for v in compare_context.input_tensors
        ]
        reference = _backward(
            *inputs[:8],
            compare_context.attributes["scaleValue"],
            compare_context.attributes["sparseBlockSize"],
            query_rope=inputs[10],
            key_rope=inputs[11],
            low_precision=True,
        )
        results = []
        for i, (actual, golden) in enumerate(zip(outputs[:5], outputs[5:])):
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


__spec__ = {"aclnnSparseFlashAttentionGrad": "SparseFlashAttentionGradSpec"}
