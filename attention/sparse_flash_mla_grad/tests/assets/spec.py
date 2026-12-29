# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""TTK reference for single-sequence SWA, CFA and SCFA on Ascend 950."""

import torch


class _Case:
    def __init__(
        self,
        q,
        dout,
        attn_out,
        softmax_lse,
        ori_kv,
        cmp_kv=None,
        ori_sparse_indices=None,
        cmp_sparse_indices=None,
        cu_seqlens_q=None,
        cu_seqlens_ori_kv=None,
        cu_seqlens_cmp_kv=None,
        seqused_q=None,
        seqused_ori_kv=None,
        seqused_cmp_kv=None,
        cmp_residual_kv=None,
        ori_topk_length=None,
        cmp_topk_length=None,
        sinks=None,
        metadata=None,
        softmax_scale=None,
        cmp_ratio=1,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="BSND",
        layout_kv="BSND",
        **kwargs,
    ):
        self.q, self.dout = q, dout
        self.out, self.lse = attn_out, softmax_lse
        self.ori, self.cmp, self.sinks = ori_kv, cmp_kv, sinks
        self.indices = cmp_sparse_indices
        self.cu_q, self.cu_ori, self.cu_cmp = (
            cu_seqlens_q,
            cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv,
        )
        self.residual = cmp_residual_kv
        self.sq, self.heads, self.dim = q.shape[-3:]
        self.sk = ori_kv.shape[-3]
        self.sc = 0 if cmp_kv is None else cmp_kv.shape[-3]
        self.scale, self.ratio = softmax_scale, cmp_ratio
        self.left, self.right = ori_win_left, ori_win_right
        self.ori_mode, self.cmp_mode = ori_mask_mode, cmp_mask_mode
        self.layout = layout_q
        if (
            layout_q != layout_kv
            or (layout_q == "BSND" and q.shape[0] != 1)
            or (layout_q == "TND" and cu_seqlens_q.numel() != 2)
        ):
            raise ValueError("Expected one sequence with matching Q and KV layouts")
        if any(
            v is not None
            for v in (
                ori_sparse_indices,
                seqused_q,
                seqused_ori_kv,
                seqused_cmp_kv,
                ori_topk_length,
                cmp_topk_length,
            )
        ):
            raise ValueError(
                "Expected full-length sequences without original sparsity or variable top-k"
            )
        if ori_mask_mode != 4 or (cmp_kv is not None and cmp_mask_mode != 3):
            raise ValueError(
                "Expected sliding-window original KV and causal compressed KV"
            )

    def metadata(self):
        return torch.ops.cann_ops_transformer.sparse_flash_mla_grad_metadata(
            self.heads,
            1,
            self.dim,
            cu_seqlens_q=self.cu_q,
            cu_seqlens_ori_kv=self.cu_ori,
            cu_seqlens_cmp_kv=self.cu_cmp,
            cmp_residual_kv=self.residual,
            batch_size=1,
            max_seqlen_q=self.sq,
            max_seqlen_ori_kv=self.sk,
            max_seqlen_cmp_kv=self.sc,
            ori_topk=0,
            cmp_topk=0 if self.indices is None else self.indices.shape[-1],
            cmp_ratio=self.ratio,
            ori_mask_mode=self.ori_mode,
            cmp_mask_mode=self.cmp_mode,
            ori_win_left=self.left,
            ori_win_right=self.right,
            layout_q=self.layout,
            layout_kv=self.layout,
            has_ori_kv=True,
            has_cmp_kv=self.cmp is not None,
        )

    def scores(self, dtype=torch.float64):
        q = self.q.to(dtype).reshape(-1, self.dim)
        kv = self.ori.to(dtype).reshape(self.sk, self.dim)
        # Align query positions to the right edge of the original sequence.
        pos = torch.arange(self.sq)[:, None] + self.sk - self.sq
        keys = torch.arange(self.sk)
        visible = ((self.left == -1) | (keys >= pos - self.left)) & (
            (self.right == -1) | (keys <= pos + self.right)
        )
        if self.cmp is not None:
            kv = torch.cat((kv, self.cmp.to(dtype).reshape(self.sc, self.dim)))
            compressed = (torch.arange(self.sc) + 1) * self.ratio <= pos + 1
            if self.indices is not None:
                idx = self.indices.reshape(self.sq, -1).long()
                compressed &= torch.zeros_like(compressed).scatter_(1, idx, True)
            visible = torch.cat((visible, compressed), dim=1)
        logits = (q @ kv.T * self.scale).view(self.sq, self.heads, -1)
        return q, kv, logits.masked_fill(~visible[:, None, :], -torch.inf)

    def inputs(self):
        if self.cu_q is not None:
            self.cu_q[:] = torch.tensor([0, self.sq])
            self.cu_ori[:] = torch.tensor([0, self.sk])
            if self.cu_cmp is not None:
                self.cu_cmp[:] = torch.tensor([0, self.sc])
        if self.residual is not None:
            self.residual.fill_(self.sk % self.ratio)
        if self.indices is not None:
            # Select distinct, non-contiguous keys visible to every query.
            topk = self.indices.shape[-1]
            if (2 * topk - 1) * self.ratio > self.sk - self.sq + 1:
                raise ValueError(
                    "Not enough visible compressed keys for sparse selection"
                )
            self.indices.copy_(2 * torch.arange(topk))
        _, kv, scores = self.scores()
        lse = torch.logsumexp(scores, dim=-1)
        if self.sinks is not None:
            lse = torch.logaddexp(lse, self.sinks.double())
        out = torch.exp(scores - lse.unsqueeze(-1)) @ kv
        return (
            self.q,
            self.dout,
            out.reshape_as(self.q).to(self.q.dtype),
            lse.reshape_as(self.lse).float(),
            self.ori,
            self.cmp,
            None,
            self.indices,
            self.cu_q,
            self.cu_ori,
            self.cu_cmp,
            None,
            None,
            None,
            self.residual,
            None,
            None,
            self.sinks,
            None,
        )

    def backward(self, *, low_precision=False):
        dtype = torch.float32 if low_precision else torch.float64
        q, kv, scores = self.scores(dtype)
        dout = self.dout.to(dtype).reshape_as(q)
        lse = self.lse.to(dtype).reshape(self.sq, self.heads)
        prob = torch.exp(scores - lse.unsqueeze(-1)).flatten(0, 1)
        dp = dout @ kv.T
        delta = (dout * self.out.to(dtype).reshape_as(q)).sum(dim=-1, keepdim=True)
        ds = prob * (dp - delta)
        if low_precision:
            # Cube matmuls read P and dS in the input dtype and accumulate in FP32.
            prob = prob.to(self.q.dtype).float()
            ds = ds.to(self.q.dtype).float()
        dq = ((ds @ kv) * self.scale).reshape_as(self.q)
        # The same KV tensor contributes to both the key and value gradients.
        dkv = (ds.T @ q) * self.scale + prob.T @ dout
        dori = dkv[: self.sk].reshape_as(self.ori)
        dcmp = (
            self.q.new_empty(0)
            if self.cmp is None
            else dkv[self.sk :].reshape_as(self.cmp)
        )
        if low_precision:
            return dq.to(self.q.dtype), dori.to(self.q.dtype), dcmp.to(self.q.dtype)
        dsinks = torch.empty(0)
        if self.sinks is not None:
            sink_prob = torch.exp(self.sinks.double() - lse)
            dsinks = -(sink_prob * (prob * dp).sum(dim=-1).view_as(lse)).sum(dim=0)
        cmp_l1 = torch.empty(0)
        if self.indices is not None:
            mean_prob = prob.view(self.sq, self.heads, -1).mean(dim=1)
            idx = self.indices.reshape(self.sq, -1).long()
            cmp_l1 = mean_prob[:, self.sk :].gather(1, idx).reshape_as(self.indices)
        return dq, dori, dcmp, dsinks, torch.empty(0), cmp_l1


class SparseFlashMlaGradSpec:
    @staticmethod
    def customize_inputs(*args, **kwargs):
        return _Case(*args, **kwargs).inputs()

    @staticmethod
    def golden(*args, **kwargs):
        return _Case(*args, **kwargs).backward()

    @staticmethod
    def npu_preprocess(*args, **kwargs):
        return {"metadata": _Case(*args, **kwargs).metadata()}

    @staticmethod
    def compare(*outputs, compare_context=None, **kwargs):
        from ttk.core_modules.common.comparison import get_comparison
        from ttk.core_modules.common.comparison.resolve import resolve_tolerance
        from ttk.utilities.dtypes import numpy_to_torch_tensor

        if len(outputs) != 12:
            raise ValueError("Expected six actual and six golden outputs")
        inputs = [
            v if v is None or torch.is_tensor(v) else numpy_to_torch_tensor(v)
            for v in compare_context.input_tensors
        ]
        case = _Case(*inputs, **compare_context.attributes)
        reference = case.backward(low_precision=True)
        dtype = str(case.q.dtype).split(".")[-1]
        # Match SMLAG's ATK double benchmark (max RE 2, mean RE 1.2, RMSE 1.2).
        policy = {dtype: {"standard": "cross_check", "level": "L2"}}
        params = resolve_tolerance(policy, None, None, [dtype], "cross_check")[0].params
        results = []
        for i, (actual, golden) in enumerate(zip(outputs[:6], outputs[6:])):
            if actual.shape != golden.shape:
                raise ValueError(
                    f"Output {i} shape mismatch: {actual.shape} vs {golden.shape}"
                )
            if i < 3:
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
    "torch.ops.cann_ops_transformer.sparse_flash_mla_grad": "SparseFlashMlaGradSpec"
}
