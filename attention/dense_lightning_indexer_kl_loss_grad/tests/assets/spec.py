# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Dense Lightning Indexer KL loss backward for unmasked BSND inputs."""

import torch


def _scores(q, k, w, low_precision=False):
    dtype = q.dtype if low_precision else torch.float64
    keys = k.to(dtype).transpose(1, 2).transpose(-1, -2)
    score = (q.to(dtype) @ keys).relu()
    logits = (score * w.unsqueeze(-1)).sum(-2)
    return score, logits


def _backward(
    q, k, w, attn_softmax_l1_norm, softmax_lse, *, low_precision=False, **kwargs
):
    score, logits = _scores(q, k, w, low_precision)
    prob = torch.exp(logits - softmax_lse.transpose(1, 2))
    grad = prob - attn_softmax_l1_norm.squeeze(-2)
    dw = (score * grad.unsqueeze(-2)).sum(-1)
    ds = (grad.unsqueeze(-2) * w.unsqueeze(-1) * (score > 0)).to(score.dtype)
    dq = ds @ k.to(score.dtype).transpose(1, 2)
    dk = ds.flatten(1, 2).transpose(1, 2) @ q.to(score.dtype).flatten(1, 2)
    return dq, dk.reshape_as(k), dw, prob.reshape_as(attn_softmax_l1_norm)


class DenseLightningIndexerKLLossGradSpec:
    golden = staticmethod(_backward)

    @staticmethod
    def customize_inputs(
        q,
        k,
        w,
        attn_softmax_l1_norm,
        softmax_lse,
        *,
        layout_q,
        layout_k,
        mask_mode,
        cmp_ratio,
        **kwargs,
    ):
        if layout_q != "BSND" or layout_k != "BSND" or mask_mode != 0 or cmp_ratio != 1:
            raise ValueError("Expected uncompressed BSND inputs without masking")
        _, logits = _scores(q, k, w)
        lse = torch.logsumexp(logits, -1).reshape_as(softmax_lse).float()
        target = attn_softmax_l1_norm.softmax(-1)
        return q, k, w, target, lse, None, None, None, None, None, None

    @staticmethod
    def npu_preprocess(q, k, *args, layout_q, layout_k, mask_mode, cmp_ratio, **kwargs):
        metadata = torch.ops.cann_ops_transformer.dense_lightning_indexer_kl_loss_grad_metadata(
            q.shape[-2],
            k.shape[-2],
            q.shape[-1],
            batch_size=q.shape[0],
            max_seqlen_q=q.shape[1],
            max_seqlen_k=k.shape[1],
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
            raise ValueError("Expected 4 actual and 4 golden outputs")
        inputs = [
            v if v is None or torch.is_tensor(v) else numpy_to_torch_tensor(v)
            for v in compare_context.input_tensors
        ]
        reference = _backward(*inputs[:5], low_precision=True)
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
    "torch.ops.cann_ops_transformer.dense_lightning_indexer_kl_loss_grad": "DenseLightningIndexerKLLossGradSpec"
}
