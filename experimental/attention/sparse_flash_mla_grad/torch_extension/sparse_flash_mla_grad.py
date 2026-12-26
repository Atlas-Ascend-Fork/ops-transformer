# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from typing import NamedTuple

import torch
from torch.library import impl
from cann_ops_transformer.op_builder import OpBuilder, get_as_library


class SparseFlashMlaGradScfaRopeResult(NamedTuple):
    dq: torch.Tensor
    dori_kv: torch.Tensor
    dcmp_kv: torch.Tensor
    dsinks: torch.Tensor
    ori_softmax_l1_norm: torch.Tensor
    cmp_softmax_l1_norm: torch.Tensor
    dq_rope: torch.Tensor
    dori_k_rope: torch.Tensor
    dcmp_k_rope: torch.Tensor


class SparseFlashMlaGradOpBuilder(OpBuilder):
    def __init__(self):
        super(SparseFlashMlaGradOpBuilder, self).__init__(
            "sparse_flash_mla_grad", category="attention"
        )

    def sources(self):
        """Path to C++ source code."""
        return ["csrc/attention/sparse_flash_mla_grad.cpp"]

    def schema(self) -> list[str]:
        """PyTorch operator signature."""
        return [
            "sparse_flash_mla_grad(Tensor q, Tensor dout, Tensor attn_out, Tensor softmax_lse,"
            "Tensor? ori_kv=None, Tensor? cmp_kv=None, Tensor? ori_sparse_indices=None, "
            "Tensor? cmp_sparse_indices=None, Tensor? cu_seqlens_q=None,"
            "Tensor? cu_seqlens_ori_kv=None, Tensor? cu_seqlens_cmp_kv=None, Tensor? seqused_q=None,"
            "Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, Tensor? cmp_residual_kv=None,"
            "Tensor? ori_topk_length=None, Tensor? cmp_topk_length=None, Tensor? sinks=None,"
            "Tensor? metadata=None,"
            "float? softmax_scale=None, int? cmp_ratio=None, int ori_mask_mode=0, int cmp_mask_mode=0,"
            "int ori_win_left=-1, int ori_win_right=-1,"
            'str layout_q="BSND", str layout_kv="BSND")->'
            "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
        ]

    def register_meta(self):
        """
        Registers the Meta implementation (Shape/Dtype inference).
        Essential for Autograd and FakeTensor support.
        """

        @impl(get_as_library(), self.name, "Meta")
        def sparse_flash_mla_grad_meta(
            q,
            dout,
            attn_out,
            softmax_lse,
            ori_kv=None,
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
            cmp_ratio=None,
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=-1,
            ori_win_right=-1,
            layout_q="BSND",
            layout_kv="BSND",
        ):
            dq = q.new_empty(q.shape, dtype=q.dtype, device="meta")
            dori_kv = (
                ori_kv.new_empty(ori_kv.shape, dtype=ori_kv.dtype, device="meta")
                if ori_kv is not None
                else q.new_empty((0,), dtype=q.dtype)
            )
            dcmp_kv = (
                cmp_kv.new_empty(cmp_kv.shape, dtype=cmp_kv.dtype, device="meta")
                if cmp_kv is not None
                else q.new_empty((0,), dtype=q.dtype)
            )
            dsinks = (
                sinks.new_empty(sinks.shape, dtype=sinks.dtype, device="meta")
                if sinks is not None
                else q.new_empty((0,), dtype=torch.float32)
            )
            ori_softmax_l1_norm = q.new_empty((0,), dtype=torch.float32)
            cmp_softmax_l1_norm = (
                cmp_sparse_indices.new_empty(
                    cmp_sparse_indices.shape,
                    dtype=torch.float32,
                    device="meta",
                )
                if cmp_sparse_indices is not None
                else q.new_empty((0,), dtype=torch.float32)
            )

            return (
                dq,
                dori_kv,
                dcmp_kv,
                dsinks,
                ori_softmax_l1_norm,
                cmp_softmax_l1_norm,
            )


# Instantiate the builder
smlag_op_builder = SparseFlashMlaGradOpBuilder()
smlag_op_builder._ensure_initialized()


@impl(get_as_library(), smlag_op_builder.name, "PrivateUse1")
def sparse_flash_mla_grad(
    q,
    dout,
    attn_out,
    softmax_lse,
    ori_kv=None,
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
    cmp_ratio=None,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="BSND",
    layout_kv="BSND",
):
    """
    dispatcher implementation for NPU.
    'PrivateUse1' is the combine key for custom NPU backends.
    """
    op_module = smlag_op_builder.load()
    return op_module.sparse_flash_mla_grad(
        q,
        dout,
        attn_out,
        softmax_lse,
        ori_kv,
        cmp_kv,
        ori_sparse_indices,
        cmp_sparse_indices,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        seqused_q,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_residual_kv,
        ori_topk_length,
        cmp_topk_length,
        sinks,
        metadata,
        softmax_scale,
        cmp_ratio,
        ori_mask_mode,
        cmp_mask_mode,
        ori_win_left,
        ori_win_right,
        layout_q,
        layout_kv,
    )


def sparse_flash_mla_grad_scfa_rope(
    q: torch.Tensor,
    dout: torch.Tensor,
    attn_out: torch.Tensor,
    softmax_lse: torch.Tensor,
    *,
    ori_kv: torch.Tensor,
    cmp_kv: torch.Tensor,
    q_rope: torch.Tensor,
    ori_k_rope: torch.Tensor,
    cmp_k_rope: torch.Tensor,
    cmp_sparse_indices: torch.Tensor,
    cmp_residual_kv: torch.Tensor,
    softmax_scale: float,
    cmp_ratio: int,
    **kwargs,
) -> SparseFlashMlaGradScfaRopeResult:
    """Run arch22 SCFA backward with 512 content and 64 Q/K RoPE channels."""
    fixed_params = {
        "ori_mask_mode": 4,
        "cmp_mask_mode": 3,
        "ori_win_left": 127,
        "ori_win_right": 0,
    }
    for name, expected in fixed_params.items():
        if kwargs.get(name, expected) != expected:
            raise ValueError(f"SCFA RoPE requires {name}={expected}")
    kwargs.update(fixed_params)

    if q.dtype not in (torch.float16, torch.bfloat16) or any(
        x.dtype != q.dtype or x.device != q.device for x in (dout, attn_out)
    ):
        raise ValueError("SCFA requires matching float16 or bfloat16 inputs")
    layout = kwargs.get("layout_q", "BSND")
    if layout not in ("BSND", "TND") or kwargs.get("layout_kv", "BSND") != layout:
        raise ValueError("Use matching BSND or TND layouts")
    if q.ndim != len(layout) or not 1 <= q.shape[-2] <= 128:
        raise ValueError("Invalid query rank or head count")
    if layout == "TND" and any(
        kwargs.get("cu_seqlens_" + name) is None for name in ("q", "ori_kv", "cmp_kv")
    ):
        raise ValueError(
            "TND requires cumulative sequence lengths for Q and both KV banks"
        )
    if (
        cmp_sparse_indices is None
        or cmp_residual_kv is None
        or not 1 <= cmp_ratio <= 128
    ):
        raise ValueError(
            "SCFA requires compressed indices, a residual per batch and cmp_ratio in [1, 128]"
        )
    if dout.shape != q.shape or attn_out.shape != q.shape:
        raise ValueError(
            "SCFA RoPE needs out and d_out with the 512-channel query shape"
        )

    packed_inputs = []
    for content, rope in ((q, q_rope), (ori_kv, ori_k_rope), (cmp_kv, cmp_k_rope)):
        if (
            content is None
            or rope is None
            or content.ndim != len(layout)
            or content.shape[-1] != 512
            or rope.shape != (*content.shape[:-1], 64)
            or content.dtype != q.dtype
            or content.device != q.device
            or rope.dtype != content.dtype
            or rope.device != content.device
        ):
            raise ValueError(
                "SCFA RoPE needs matching 512-channel content and 64-channel RoPE tensors"
            )
        packed_inputs.append(torch.cat((content, rope), dim=-1))

    packed_q, packed_ori_kv, packed_cmp_kv = packed_inputs
    dq, dori, dcmp, dsinks, ori_l1, cmp_l1 = (
        torch.ops.cann_ops_transformer.sparse_flash_mla_grad(
            packed_q,
            dout,
            attn_out,
            softmax_lse,
            ori_kv=packed_ori_kv,
            cmp_kv=packed_cmp_kv,
            cmp_sparse_indices=cmp_sparse_indices,
            cmp_residual_kv=cmp_residual_kv,
            softmax_scale=softmax_scale,
            cmp_ratio=cmp_ratio,
            **kwargs,
        )
    )
    dq, dq_rope = dq.split((512, 64), dim=-1)
    dori, dori_rope = dori.split((512, 64), dim=-1)
    dcmp, dcmp_rope = dcmp.split((512, 64), dim=-1)
    return SparseFlashMlaGradScfaRopeResult(
        dq, dori, dcmp, dsinks, ori_l1, cmp_l1, dq_rope, dori_rope, dcmp_rope
    )
