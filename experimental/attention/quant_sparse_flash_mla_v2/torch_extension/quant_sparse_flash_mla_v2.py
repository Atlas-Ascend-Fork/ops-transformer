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

QSMLA_METADATA_OP_NAME = "quant_sparse_flash_mla_metadata_v2"


def _get_metadata_device(*tensors):
    return next(
        (tensor.device for tensor in tensors if isinstance(tensor, torch.Tensor)),
        torch.device("npu"),
    )


def _get_available_core_counts(device):
    # Meta tensors carry no NPU index. Use the current device in shape-only execution.
    if device is None or torch.device(device).type != "npu":
        device = torch.device("npu")
    try:
        limits = torch.npu.get_stream_limit(torch.npu.current_stream(device))
    except (AttributeError, RuntimeError):
        # Older runtimes can report only the physical core counts.
        limits = {}
    cubes = limits.get("cube_core_num", 0)
    vectors = limits.get("vector_core_num", 0)
    if cubes > 0 and vectors > 0:
        return cubes, vectors
    properties = torch.npu.get_device_properties(device)
    return (
        cubes if cubes > 0 else properties.cube_core_num,
        vectors if vectors > 0 else properties.vector_core_num,
    )


def _get_qsmla_metadata_size(cubes, vectors):
    return ((9 * cubes + 8 * vectors + 1023) // 1024) * 1024


class QuantSparseFlashMlaV2OpBuilder(OpBuilder):
    def __init__(self):
        super(QuantSparseFlashMlaV2OpBuilder, self).__init__(
            "quant_sparse_flash_mla_v2", category="attention"
        )

    def sources(self):
        """Path to the C++ metadata binding."""
        return ["csrc/attention/quant_sparse_flash_mla_v2.cpp"]

    def schema(self):
        """PyTorch operator signature."""
        return [
            "quant_sparse_flash_mla_metadata_v2(int num_heads_q, int num_heads_kv, int head_dim,"
            "int quant_mode, *, Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None,"
            "Tensor? cu_seqlens_cmp_kv=None, Tensor? seqused_q=None, Tensor? seqused_ori_kv=None,"
            "Tensor? seqused_cmp_kv=None, Tensor? cmp_residual_kv=None, Tensor? ori_topk_length=None,"
            "Tensor? cmp_topk_length=None, int? batch_size=None, int? max_seqlen_q=None, int? max_seqlen_ori_kv=None,"
            "int? max_seqlen_cmp_kv=None, int? ori_topk=None, int? cmp_topk=None,"
            "int? cmp_ratio=None, int? ori_mask_mode=None, int? cmp_mask_mode=None, int? ori_win_left=None,"
            "int? ori_win_right=None, str? layout_q=None, str? layout_kv=None, bool? has_ori_kv=None,"
            "bool? has_cmp_kv=None) -> Tensor",
            "quant_sparse_flash_mla_v2(Tensor q, int quant_mode, *,"
            "Tensor? ori_kv=None, Tensor? cmp_kv=None, "
            "Tensor? q_descale=None, "
            "Tensor? ori_kv_descale=None, Tensor? cmp_kv_descale=None, "
            "Tensor? ori_sparse_indices=None, Tensor? cmp_sparse_indices=None, "
            "Tensor? ori_block_table=None, Tensor? cmp_block_table=None, "
            "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None, "
            "Tensor? cu_seqlens_cmp_kv=None, Tensor? seqused_q=None, "
            "Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, "
            "Tensor? cmp_residual_kv=None, "
            "Tensor? ori_topk_length=None, Tensor? cmp_topk_length=None, "
            "Tensor? sinks=None, Tensor? metadata=None, "
            "float softmax_scale=None, int cmp_ratio=1, "
            "int ori_mask_mode=0, int cmp_mask_mode=0, "
            "int ori_win_left=-1, int ori_win_right=-1, "
            'str layout_q="BSND", str layout_kv="BSND", '
            "int topk_value_mode=1, bool return_softmax_lse=False) -> (Tensor, Tensor)",
        ]

    def register_meta(self):
        @torch.library.register_fake("cann_ops_transformer::" + QSMLA_METADATA_OP_NAME)
        def metadata_meta(num_heads_q, num_heads_kv, head_dim, quant_mode, **kwargs):
            device = _get_metadata_device(*kwargs.values())
            size = _get_qsmla_metadata_size(*_get_available_core_counts(device))
            return torch.empty((size,), dtype=torch.int32, device=device)

        @impl(get_as_library(), self.name, "Meta")
        def attention_meta(
            q, quant_mode, *, layout_q="BSND", return_softmax_lse=False, **kwargs
        ):
            if layout_q not in ("BSND", "TND") or q.ndim != (
                4 if layout_q == "BSND" else 3
            ):
                raise ValueError("Expected BSND or TND query with matching rank")
            if quant_mode != 1 or kwargs.get("topk_value_mode", 1) != 1:
                raise ValueError("quant_mode and topk_value_mode must be 1")
            if (
                q.dtype != torch.uint8
                or q.shape[-1] != 512
                or not 1 <= q.shape[-2] <= 64
            ):
                raise ValueError(
                    "Expected packed HiFloat8 query with D=512 and 1..64 heads"
                )
            lse_shape = (0,)
            if return_softmax_lse:
                lse_shape = (
                    (1, q.shape[0], q.shape[1])
                    if layout_q == "TND"
                    else (q.shape[0], 1, q.shape[1], q.shape[2])
                )
            return q.new_empty(q.shape, dtype=torch.bfloat16), q.new_empty(
                lse_shape, dtype=torch.float32
            )


_builder = QuantSparseFlashMlaV2OpBuilder()
_builder.ensure_initialized()


@impl(get_as_library(), QSMLA_METADATA_OP_NAME, "PrivateUse1")
def quant_sparse_flash_mla_metadata_v2(
    num_heads_q,
    num_heads_kv,
    head_dim,
    quant_mode,
    *,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    batch_size=None,
    max_seqlen_q=None,
    max_seqlen_ori_kv=None,
    max_seqlen_cmp_kv=None,
    ori_topk=None,
    cmp_topk=None,
    cmp_ratio=None,
    ori_mask_mode=None,
    cmp_mask_mode=None,
    ori_win_left=None,
    ori_win_right=None,
    layout_q=None,
    layout_kv=None,
    has_ori_kv=None,
    has_cmp_kv=None,
):
    """
    Dispatcher implementation: NPU.
    'PrivateUse1' is dispatch key for custom NPU backends.
    """
    batch_size = 0 if batch_size is None else batch_size
    max_seqlen_q = 0 if max_seqlen_q is None else max_seqlen_q
    max_seqlen_ori_kv = 0 if max_seqlen_ori_kv is None else max_seqlen_ori_kv
    max_seqlen_cmp_kv = 0 if max_seqlen_cmp_kv is None else max_seqlen_cmp_kv
    ori_topk = 0 if ori_topk is None else ori_topk
    cmp_topk = 0 if cmp_topk is None else cmp_topk
    cmp_ratio = 1 if cmp_ratio is None else cmp_ratio
    ori_mask_mode = 0 if ori_mask_mode is None else ori_mask_mode
    cmp_mask_mode = 0 if cmp_mask_mode is None else cmp_mask_mode
    ori_win_left = -1 if ori_win_left is None else ori_win_left
    ori_win_right = -1 if ori_win_right is None else ori_win_right
    layout_q = "BSND" if layout_q is None else layout_q
    layout_kv = "BSND" if layout_kv is None else layout_kv
    has_ori_kv = True if has_ori_kv is None else has_ori_kv
    has_cmp_kv = True if has_cmp_kv is None else has_cmp_kv

    device = _get_metadata_device(
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        seqused_q,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_residual_kv,
        ori_topk_length,
        cmp_topk_length,
    )
    op_module = _builder.load()
    return op_module.quant_sparse_flash_mla_metadata_v2(
        num_heads_q,
        num_heads_kv,
        head_dim,
        quant_mode,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        seqused_q,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_residual_kv,
        ori_topk_length,
        cmp_topk_length,
        batch_size,
        max_seqlen_q,
        max_seqlen_ori_kv,
        max_seqlen_cmp_kv,
        ori_topk,
        cmp_topk,
        cmp_ratio,
        ori_mask_mode,
        cmp_mask_mode,
        ori_win_left,
        ori_win_right,
        layout_q,
        layout_kv,
        has_ori_kv,
        has_cmp_kv,
        _get_qsmla_metadata_size(*_get_available_core_counts(device)),
    )


# Calls without any tensor arguments have no dispatch key.
torch.library.register_kernel(
    "cann_ops_transformer::" + QSMLA_METADATA_OP_NAME,
    None,
    quant_sparse_flash_mla_metadata_v2,
)


@impl(get_as_library(), _builder.name, "PrivateUse1")
def quant_sparse_flash_mla_v2(q, quant_mode, **kwargs):
    from .op_dsl.quant_sparse_flash_mla_v2 import quant_sparse_flash_mla_v2 as run_dsl

    return run_dsl(q, quant_mode, **kwargs)
