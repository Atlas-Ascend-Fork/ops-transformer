# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch
from torch.library import impl

from cann_ops_transformer.op_builder import OpBuilder, get_as_library


_ATTENTION = "mixed_quant_sparse_flash_mla_v2"
_METADATA = "mixed_quant_sparse_flash_mla_metadata_v2"
_METADATA_WORDS = 2048
_CMP_ROW_BYTES = 320


class MixedQuantSparseFlashMlaV2OpBuilder(OpBuilder):
    def __init__(self):
        super().__init__(_ATTENTION, category="attention")

    def sources(self):
        return []

    def schema(self):
        return [
            (
                f"{_METADATA}(Tensor ori_topk_length, Tensor cmp_topk_length, *, "
                "Tensor? cu_seqlens_q=None, "
                "Tensor? seqused_q=None, "
                "Tensor? seqused_ori_kv=None, "
                "Tensor? seqused_cmp_kv=None, "
                "int? batch_size=None, "
                "int? max_seqlen_q=None, "
                "int? max_seqlen_ori_kv=None, "
                "int? max_seqlen_cmp_kv=None, "
                "int num_heads_q, int num_heads_kv, int head_dim, int quant_mode, "
                'str layout_q="TND", str layout_kv="PA_BBND", '
                "bool has_ori_kv=True, bool has_cmp_kv=True) -> Tensor"
            ),
            (
                f"{_ATTENTION}(Tensor q, *, "
                "Tensor? ori_kv=None, Tensor? cmp_kv=None, "
                "Tensor? ori_sparse_indices=None, Tensor? cmp_sparse_indices=None, "
                "Tensor? ori_block_table=None, Tensor? cmp_block_table=None, "
                "Tensor? cu_seqlens_q=None, "
                "Tensor? cu_seqlens_ori_kv=None, Tensor? cu_seqlens_cmp_kv=None, "
                "Tensor? seqused_q=None, "
                "Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, "
                "Tensor? cmp_residual_kv=None, "
                "Tensor? ori_topk_length=None, Tensor? cmp_topk_length=None, "
                "Tensor? sinks=None, Tensor? metadata=None, "
                "int quant_mode, int? rope_head_dim=None, float? softmax_scale=None, "
                "int cmp_ratio=1, int ori_mask_mode=0, int cmp_mask_mode=0, "
                "int ori_win_left=-1, int ori_win_right=-1, "
                'str layout_q="TND", str layout_kv="PA_BBND", '
                "int topk_value_mode=1, bool return_softmax_lse=False, "
                "int? key_dtype=None, int? value_dtype=None, "
                "bool return_gathered_cmp_kv=False) -> "
                "(Tensor out, Tensor softmax_lse, Tensor gathered_cmp_kv, Tensor seqused_gathered_cmp_kv)"
            ),
        ]

    def register_meta(self):
        @torch.library.register_fake(f"cann_ops_transformer::{_METADATA}")
        def metadata_fake(ori_topk_length, cmp_topk_length, **kwargs):
            return ori_topk_length.new_empty((_METADATA_WORDS,), dtype=torch.int32)

        @impl(get_as_library(), _ATTENTION, "Meta")
        def attention_meta(
            q,
            *,
            cmp_kv=None,
            cmp_sparse_indices=None,
            layout_q="TND",
            return_softmax_lse=False,
            return_gathered_cmp_kv=False,
            **kwargs,
        ):
            layout_q = layout_q.upper()
            if layout_q not in ("TND", "BSND"):
                raise ValueError("layout_q must be BSND or TND")

            lse_shape = (0,)
            if return_softmax_lse:
                lse_shape = (
                    (1, q.shape[0], q.shape[-2])
                    if layout_q == "TND"
                    else (q.shape[0], 1, q.shape[1], q.shape[-2])
                )

            gathered_shape = lengths_shape = (0,)
            if return_gathered_cmp_kv:
                if layout_q != "TND" or cmp_kv is None or cmp_sparse_indices is None:
                    raise ValueError(
                        "Gathered CMP output requires TND Q and CMP inputs"
                    )
                gathered_shape = (*cmp_sparse_indices.shape, _CMP_ROW_BYTES)
                lengths_shape = (q.shape[0],)

            return (
                torch.empty_like(q),
                q.new_empty(lse_shape, dtype=torch.float32),
                q.new_empty(gathered_shape, dtype=torch.uint8),
                q.new_empty(lengths_shape, dtype=torch.int32),
            )


_builder = MixedQuantSparseFlashMlaV2OpBuilder()
_builder.ensure_initialized()


@impl(get_as_library(), _METADATA, "PrivateUse1")
def _metadata_npu(ori_topk_length, cmp_topk_length, **kwargs):
    from .op_dsl.mixed_quant_sparse_flash_mla_metadata_v2 import (
        mixed_quant_sparse_flash_mla_metadata_v2,
    )

    return mixed_quant_sparse_flash_mla_metadata_v2(
        ori_topk_length, cmp_topk_length, **kwargs
    )


@impl(get_as_library(), _ATTENTION, "PrivateUse1")
def _attention_npu(
    q, *, layout_q="TND", layout_kv="PA_BBND", return_gathered_cmp_kv=False, **kwargs
):
    from .op_dsl.mixed_quant_sparse_flash_mla_v2 import mixed_quant_sparse_flash_mla_v2

    # An explicit boolean selects the DSL's four-output form in both modes.
    return mixed_quant_sparse_flash_mla_v2(
        q,
        layout_q=layout_q,
        layout_kv=layout_kv,
        return_gathered_cmp_kv=return_gathered_cmp_kv,
        **kwargs,
    )
